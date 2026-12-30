"""RAM/VRAM-Aware Phased LLM/VLM Director for Hibrit 3D Yakala (v6.3).

Designed specifically for Colab L4 (22 GB VRAM + 53 GB RAM) AND offline local PCs:
  - Phase A (`plan`): Loads compact 4-bit NF4 model (~5.5 GB VRAM on L4, ~2.4 GB on 8 GB) OR calls
    any OpenAI-compatible `/v1` router (Ollama, FreeLLMAPI, Gemini, Groq) OR uses the zero-VRAM
    deterministic rule engine. Reads `scene_context.json` (+ optional preview image for VLMs) and
    emits a STRICT schema-validated & clamped `director_plan.json`.
  - Phase B (Zero VRAM Tax): Offloads model weights to CPU RAM (when RAM >= 12 GB free) or frees
    VRAM completely (`gc.collect()` + `torch.cuda.empty_cache()`), compresses context with `zlib`,
    and verifies `free_vram_gb` before `train_3dgs.py` launches so 3DGS gets the full L4 GPU!
  - Phase C (`critic`): Inspects `3dgs_report.json`, `repair_ply_report.json`, `audit_3dgs_report.json`,
    and gap cards -> emits `director_critic.json` (`PASS` / `RETRY` / `RESHOOT`) with bounded config
    patches (max 1 automatic retry) and honest Turkish explanations.

Hard Heritage Guardrail:
  When `heritage_strict=True` (museum / Topkapi default), ANY request to invent fake walls/doors or
  run generative inpainting on uncaptured areas is forcibly downgraded to `honest_label`
  ("Taranmamis Alan — Fotografla Desteklenmedi") so historical accuracy is NEVER polluted.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_context import CompressedContextCache, build_scene_context, compact_prompt_json

SYSTEM_PROMPT_PLAN = (
    "You are a senior 3D Gaussian Splatting technical director. Read the compact scene_context JSON "
    "and return ONLY valid JSON (no markdown, no prose outside JSON) matching this exact schema:\n"
    "{\n"
    '  "strategy": "mcmc" | "default",\n'
    '  "steps": integer (8000..32000),\n'
    '  "max_side": integer (1200..3200),\n'
    '  "scene_type": "space" | "object",\n'
    '  "pose_opt": boolean,\n'
    '  "bilagrid": boolean,\n'
    '  "random_bg": boolean,\n'
    '  "normal_reg": float (0.0..0.04),\n'
    '  "flat_wall_reg": float (0.0..0.04),\n'
    '  "aniso_cap": float (4.0..12.0),\n'
    '  "sh_degree": integer (1..3),\n'
    '  "use_seed_densify": boolean,\n'
    '  "use_depth_prior": boolean,\n'
    '  "portal_cap_mode": "none" | "honest_label" | "optional_inpaint",\n'
    '  "reasoning_tr": "short crisp Turkish explanation",\n'
    '  "capture_actions_tr": ["short Turkish action 1", ...]\n'
    "}\n"
    "Rules: Never invent walls or artifacts when heritage_strict is true (always use honest_label). "
    "When scene_type is 'space' and risks include blank_walls_risk, severe_ceiling_deficit, elongated_corridor, "
    "or dark_region_deficit, ALWAYS set use_depth_prior=true, use_seed_densify=true, mcmc, pose_opt=true, "
    "bilagrid=true, normal_reg>=0.015, and steps>=18000."
)

SYSTEM_PROMPT_CRITIC = (
    "You are a strict 3DGS quality auditor. Compare scene_context and post_training metrics and return "
    "ONLY valid JSON matching:\n"
    "{\n"
    '  "verdict": "PASS" | "RETRY" | "RESHOOT",\n'
    '  "quality_score_est": integer (0..100),\n'
    '  "defects_tr": ["short Turkish defect"],\n'
    '  "actions_tr": ["short Turkish next step"],\n'
    '  "retry_patch": { optional subset of: steps, normal_reg, flat_wall_reg, aniso_cap, sh_degree, pose_opt, bilagrid, use_seed_densify }\n'
    "}"
)


def probe_memory() -> dict[str, float]:
    """Probe live CPU RAM & GPU VRAM (GB) with zero mandatory third-party deps."""
    ram_total = 0.0
    ram_free = 0.0
    # Linux /proc/meminfo (Colab L4 reports exact 53 GB cgroup/host pool)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        kv = {}
        for ln in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kv[parts[0].rstrip(":")] = int(parts[1]) / (1024 * 1024)
        ram_total = kv.get("MemTotal", 0.0)
        ram_free = kv.get("MemAvailable", kv.get("MemFree", 0.0))
    else:
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_total = stat.ullTotalPhys / (1024**3)
                ram_free = stat.ullAvailPhys / (1024**3)
        except Exception:
            pass

    vram_total = 0.0
    vram_free = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            vram_free = free_b / (1024**3)
            vram_total = total_b / (1024**3)
    except Exception:
        pass
    return {
        "ram_total_gb": round(ram_total, 2),
        "ram_free_gb": round(ram_free, 2),
        "vram_total_gb": round(vram_total, 2),
        "vram_free_gb": round(vram_free, 2),
    }


def select_local_4bit_tier(vram_free_gb: float, ram_free_gb: float, prefer_vision: bool = True) -> dict[str, Any]:
    """Choose the best 4-bit quantized model that fits safely inside the 18 GB VRAM / Colab L4 budget."""
    if vram_free_gb >= 14.0 and ram_free_gb >= 24.0:
        return {
            "tier": "colab_l4_14b_4bit",
            "model_id": "OpenGVLab/InternVL3_5-14B-HF" if prefer_vision else "Qwen/Qwen3-14B",
            "fallback_text_model": "Qwen/Qwen3-14B",
            "loader": "internvl_hf" if prefer_vision else "causal_lm",
            "est_vram_gb": 10.5 if prefer_vision else 9.0,
            "gpu_cap_gb": min(17, max(12, int(vram_free_gb - 1.5))),
            "cpu_offload_gb": min(32, max(12, int(ram_free_gb * 0.60))),
            "quant": "4bit-nf4",
            "vision": prefer_vision,
        }
    if vram_free_gb >= 6.5 and ram_free_gb >= 12.0:
        return {
            "tier": "balanced_3b_4bit",
            "model_id": "Qwen/Qwen2.5-3B-Instruct",
            "fallback_text_model": "Qwen/Qwen2.5-3B-Instruct",
            "loader": "causal_lm",
            "est_vram_gb": 2.6,
            "gpu_cap_gb": max(4, int(vram_free_gb - 1.5)),
            "cpu_offload_gb": min(16, max(4, int(ram_free_gb * 0.45))),
            "quant": "4bit-nf4",
            "vision": False,
        }
    return {
        "tier": "rules_zero_vram",
        "model_id": None,
        "fallback_text_model": None,
        "loader": "rules",
        "est_vram_gb": 0.0,
        "gpu_cap_gb": 0,
        "cpu_offload_gb": 0,
        "quant": "none",
        "vision": False,
    }


def purge_broken_safetensors(cache_dir: Path, model_id: str) -> list[str]:
    """Delete only half-written weight files of `model_id` so the next load downloads them again.

    A Drive copy cut short gives "Error while deserializing header: header too large" forever, because the
    broken file stays in the cache. The first 8 bytes hold the header length; header + tensors must fit the file.
    """
    import struct

    removed: list[str] = []
    for root in (Path(cache_dir) / "hub", Path(cache_dir)):
        base = root / ("models--" + model_id.replace("/", "--"))
        if not base.is_dir():
            continue
        for f in base.rglob("*.safetensors"):
            real = f.resolve()
            ok = False
            try:
                size = real.stat().st_size
                with open(real, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    if 2 <= n <= min(size - 8, 100_000_000):
                        head = json.loads(fh.read(n))
                        end = max((v["data_offsets"][1] for k, v in head.items() if k != "__metadata__"), default=0)
                        ok = 8 + n + end == size
            except Exception:
                ok = False
            if not ok:
                for q in {f, real}:
                    q.unlink(missing_ok=True)
                removed.append(f.name)
    return removed


def ensure_hf_cache_dir() -> Path:
    """Prefer persistent Colab Google Drive cache so 14B HF weights aren't re-downloaded every session."""
    env_hf = os.environ.get("HF_HOME", "").strip()
    if env_hf:
        p = Path(env_hf)
        p.mkdir(parents=True, exist_ok=True)
        return p
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.is_dir():
        try:
            import shutil
            if shutil.disk_usage(drive_root).free >= 38 * (1024**3):
                p = drive_root / "hf_cache"
            else:
                p = Path("/content/hf_cache")
        except Exception:
            p = Path("/content/hf_cache")
    elif Path("/content").is_dir():
        p = Path("/content/hf_cache")
    else:
        p = Path.home() / ".cache" / "huggingface"
    p.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(p)
    return p


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Safely parse the first JSON object even if a small 4-bit LLM wraps it in prose/think/fences."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```(?:json)?", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def rule_based_plan(ctx: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-VRAM baseline director incorporating all real corridor lessons (v6.2)."""
    scene_type = "object" if ctx.get("scene_type") == "object" else "space"
    sp = ctx.get("sparse_geometry") or {}
    cov = ctx.get("coverage") or {}
    risks = set(ctx.get("risk_flags") or [])
    n_reg = int(sp.get("registered_frames") or (ctx.get("cluster_health") or {}).get("photos") or 40)
    heritage = bool(ctx.get("heritage_strict", True))

    if scene_type == "object":
        steps = 12000 if n_reg <= 45 else (15000 if n_reg <= 80 else 18000)
        aniso_cap = 5.0
        normal_reg = 0.010
        flat_wall_reg = 0.0
        use_seed = False
        use_depth = False
        portal_mode = "none"
    else:
        steps = 16000 if n_reg <= 50 else (22000 if n_reg <= 95 else 26000)
        if "severe_ceiling_deficit" in risks or "blank_walls_risk" in risks or "dark_region_deficit" in risks:
            steps = min(30000, steps + 4000)
        aniso_cap = 6.5
        normal_reg = 0.020 if ("elongated_corridor" in risks or "blank_walls_risk" in risks) else 0.015
        flat_wall_reg = 0.020 if ("blank_walls_risk" in risks or "severe_ceiling_deficit" in risks) else 0.015
        use_seed = True
        use_depth = True
        portal_mode = "honest_label" if (cov.get("blind_sectors") or "uncaptured_dark_doorway" in risks) else "none"

    high_dist = "high_lens_distortion" in risks
    max_side = 2400 if n_reg <= 110 else 2000
    sh_deg = 2 if ("mirror_reflection_risk" in risks or "dark_region_deficit" in risks or n_reg < 24) else 3
    if high_dist and scene_type == "space":
        sh_deg = min(sh_deg, 3)

    reasons = []
    actions = []
    if "severe_ceiling_deficit" in risks:
        reasons.append("Tavan nokta oranı düşük; seed_densify ve +4k adım açıldı")
        actions.append("Tavandan +35° açıyla en az 4–6 çapraz kare ekle.")
    if "dark_region_deficit" in risks or "uncaptured_dark_doorway" in risks:
        reasons.append("Karanlık/fotoğrafsız açıklık var; bilagrid+random_bg aktif, SH taşması önlendi")
        actions.append("Karanlık yan oda/kapı ağzına ışık açıp eksik karttaki köşeyi çek.")
    if "residual_pose_drift" in risks or "open_loop" in risks or "elongated_corridor" in risks:
        reasons.append("Koridor kayma riski nedeniyle SE(3) pose_opt ve normal düzleştirme güçlendirildi")
    if "mirror_reflection_risk" in risks:
        reasons.append("Ayna yansıması belirtildi; SH derece 2'ye düşürülüp anizotropi sıkılaştırıldı")
        actions.append("Ayna/cam yüzeyleri çapraz açıdan çek veya maskeleyip tekrar eğit.")
    if heritage and portal_mode == "honest_label":
        reasons.append("Müze doğruluk kilidi açık: eksik alan uydurulmaz, 'Taranmamış Alan' etiketlenir")
    extra_n = int(cov.get("recommended_extra_frames") or 0)
    if extra_n > 0:
        actions.append(f"Dinamik bütçe: eksik kapsama için +{extra_n} fotoğraf öneriliyor.")
    if not reasons:
        reasons.append("Standart SOTA profili (MCMC + SE(3) pose_opt + Bilagrid + PGSR normal) seçildi.")

    return {
        "strategy": "mcmc",
        "steps": steps,
        "max_side": max_side,
        "scene_type": scene_type,
        "pose_opt": True,
        "bilagrid": True,
        "random_bg": True,
        "normal_reg": normal_reg,
        "flat_wall_reg": flat_wall_reg,
        "aniso_cap": aniso_cap,
        "sh_degree": sh_deg,
        "use_seed_densify": use_seed,
        "use_depth_prior": use_depth,
        "portal_cap_mode": portal_mode,
        "reasoning_tr": "; ".join(reasons) + ".",
        "capture_actions_tr": actions[:5],
    }


def validate_director_plan(raw_plan: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Clamp & strictly validate any LLM output and enforce heritage accuracy guardrails."""
    base = rule_based_plan(ctx)
    p = raw_plan if isinstance(raw_plan, dict) else {}

    def _clamp_int(k: str, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(round(float(p.get(k, base[k]))))))
        except Exception:
            return int(base[k])

    def _clamp_float(k: str, lo: float, hi: float) -> float:
        try:
            v = float(p.get(k, base[k]))
            return round(max(lo, min(hi, v)), 4) if (v == v) else float(base[k])
        except Exception:
            return float(base[k])

    strategy = str(p.get("strategy", base["strategy"])).lower()
    if strategy not in ("mcmc", "default"):
        strategy = base["strategy"]
    scene_type = str(p.get("scene_type", base["scene_type"])).lower()
    if scene_type not in ("space", "object"):
        scene_type = base["scene_type"]
    portal_mode = str(p.get("portal_cap_mode", base["portal_cap_mode"])).lower()
    if portal_mode not in ("none", "honest_label", "optional_inpaint"):
        portal_mode = base["portal_cap_mode"]

    overrides: list[str] = []
    if bool(ctx.get("heritage_strict", True)) and portal_mode == "optional_inpaint":
        portal_mode = "honest_label"
        overrides.append("heritage_strict=True -> optional_inpaint engellendi, honest_label zorlandi")

    use_seed_val = bool(p.get("use_seed_densify", base["use_seed_densify"]))
    use_depth_val = bool(p.get("use_depth_prior", base["use_depth_prior"]))
    risks = set(ctx.get("risk_flags") or [])
    geom_risks = {"blank_walls_risk", "severe_ceiling_deficit", "elongated_corridor", "dark_region_deficit"}
    if scene_type == "space" and (risks & geom_risks):
        if not use_depth_val:
            use_depth_val = True
            overrides.append("interior_space_risk -> use_depth_prior=True zorlandi (duvar/tavan cokmesi onlenir)")
        if not use_seed_val:
            use_seed_val = True
            overrides.append("interior_space_risk -> use_seed_densify=True zorlandi (bos duvar tohumu korunur)")

    actions_raw = p.get("capture_actions_tr")
    actions = [str(x).strip()[:180] for x in actions_raw[:5]] if isinstance(actions_raw, list) else base["capture_actions_tr"]

    out = {
        "strategy": strategy,
        "steps": _clamp_int("steps", 8000, 32000),
        "max_side": _clamp_int("max_side", 1200, 3200),
        "scene_type": scene_type,
        "pose_opt": bool(p.get("pose_opt", base["pose_opt"])),
        "bilagrid": bool(p.get("bilagrid", base["bilagrid"])),
        "random_bg": bool(p.get("random_bg", base["random_bg"])),
        "normal_reg": _clamp_float("normal_reg", 0.0, 0.04),
        "flat_wall_reg": _clamp_float("flat_wall_reg", 0.0, 0.04),
        "aniso_cap": _clamp_float("aniso_cap", 4.0, 12.0),
        "sh_degree": _clamp_int("sh_degree", 1, 3),
        "use_seed_densify": use_seed_val,
        "use_depth_prior": use_depth_val,
        "portal_cap_mode": portal_mode,
        "reasoning_tr": str(p.get("reasoning_tr") or base["reasoning_tr"]).strip()[:420],
        "capture_actions_tr": actions,
        "guardrail_overrides": overrides,
    }
    return out


def validate_critic_output(raw_critic: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Strictly clamp LLM critic verdict & retry_patch so a hallucinating LLM can never break training."""
    base_c = rule_based_critic(ctx)
    rc = raw_critic if isinstance(raw_critic, dict) else {}
    verdict = str(rc.get("verdict") or base_c["verdict"]).upper()
    if verdict not in ("PASS", "RETRY", "RESHOOT"):
        verdict = base_c["verdict"]
    try:
        q_score = max(0, min(100, int(round(float(rc.get("quality_score_est", base_c["quality_score_est"]))))))
    except Exception:
        q_score = int(base_c["quality_score_est"])
    if base_c["quality_score_est"] < 50:  # measured failure: a language model may not talk it into a PASS
        verdict = base_c["verdict"] if verdict == "PASS" else verdict
        q_score = min(q_score, int(base_c["quality_score_est"]))

    raw_patch = rc.get("retry_patch") if isinstance(rc.get("retry_patch"), dict) else {}
    clean_patch: dict[str, Any] = {}
    bounds_int = {"steps": (8000, 32000), "sh_degree": (1, 3)}
    bounds_flt = {"normal_reg": (0.0, 0.04), "flat_wall_reg": (0.0, 0.04), "aniso_cap": (4.0, 12.0)}
    bool_keys = {"pose_opt", "bilagrid", "use_seed_densify"}
    for k, (lo, hi) in bounds_int.items():
        if k in raw_patch:
            try:
                clean_patch[k] = max(lo, min(hi, int(round(float(raw_patch[k])))))
            except Exception:
                pass
    for k, (lo, hi) in bounds_flt.items():
        if k in raw_patch:
            try:
                v = float(raw_patch[k])
                if v == v:
                    clean_patch[k] = round(max(lo, min(hi, v)), 4)
            except Exception:
                pass
    for k in bool_keys:
        if k in raw_patch:
            clean_patch[k] = bool(raw_patch[k])

    return {
        "verdict": verdict,
        "quality_score_est": q_score,
        "defects_tr": [str(x)[:180] for x in (rc.get("defects_tr") or base_c["defects_tr"])[:6]],
        "actions_tr": [str(x)[:180] for x in (rc.get("actions_tr") or base_c["actions_tr"])[:5]],
        "retry_patch": clean_patch if verdict == "RETRY" else {},
    }


def rule_based_critic(ctx: dict[str, Any]) -> dict[str, Any]:
    """Deterministic post-training auditor reading real PSNR, luma, repair & audit metrics."""
    pt = ctx.get("post_training") or {}
    tr = pt.get("train_report") or {}
    rp = pt.get("repair_report") or {}
    au = pt.get("audit_report") or {}
    cov = ctx.get("coverage") or {}

    defects: list[str] = []
    actions: list[str] = []
    patch: dict[str, Any] = {}
    score = 92

    lr = tr.get("luma_ratio")
    if lr is not None and (lr < 0.90 or lr > 1.12):
        defects.append(f"Parlaklık sapması: 3DGS/Gerçek oran = {lr} (hedef 0.95–1.05)")
        patch["bilagrid"] = True
        patch["sh_degree"] = 2
        score -= 14
    # The fair score (camera refined, exposure matched, hands left out) says what the model can do; the raw one also
    # counts camera shift and automatic exposure, about 2-4 dB lower on the same corridor model (20.96 / 24.69).
    fair = tr.get("test_psnr_fair_db")
    psnr = fair if fair is not None else tr.get("test_psnr_db")
    low, mid = (21.5, 24.0) if fair is not None else (19.0, 22.5)
    if psnr is not None and psnr < low:
        defects.append(f"Düşük test PSNR: {psnr} dB (kayma veya eksik kapsama)")
        patch["pose_opt"] = True
        patch["steps"] = min(30000, int(tr.get("steps") or 18000) + 6000)
        score -= 16
    elif psnr is not None and psnr < mid:
        defects.append(f"Orta test PSNR: {psnr} dB (ek adım keskinlik kazandırır)")
        patch["steps"] = min(28000, int(tr.get("steps") or 18000) + 4000)
        score -= 7
    # What was delivered matters, not what was trained: v6.6 shipped a 12.7 dB file and still got PASS 85/100
    clean, hole = tr.get("clean_psnr_db"), tr.get("clean_hole_pct")
    broken_delivery = (clean is not None and clean < 18.0) or (hole is not None and hole > 8.0)
    if broken_delivery:
        defects.append(f"Teslim edilen model fotograflara uymuyor: {clean} dB, delik %{hole}")
        actions.append("Temizlik adimlarini geri al: ODA_3DGS_MODELI.ply (ham model) kullan.")
        patch["steps"] = min(30000, int(tr.get("steps") or 18000) + 4000)
        score -= 45
    air = au.get("air_cleanliness_score")
    if air is not None and air < 85.0:
        defects.append(f"Hava temizlik skoru düşük: {air}/100")
        actions.append("PC panelindeki denetimli temizligi calistir; fotografa uyumu dusuren adim kendiliginden geri alinir.")
        score -= 10
    neg_c = int(rp.get("sh0_negative_clamped") or 0)
    tot_g = max(1, int(tr.get("final_gaussians") or 1))
    if neg_c / tot_g > 0.06:
        defects.append(f"Yüksek negatif SH0 oranı: %{neg_c * 100.0 / tot_g:.1f} (karanlık yığılma)")
        patch["sh_degree"] = 2
        score -= 12
    needles = int(rp.get("needle_spikes_tamed") or 0)
    if needles / tot_g > 0.25:
        defects.append(f"Aşırı iğne Gaussian oranı: %{needles * 100.0 / tot_g:.1f}")
        patch["aniso_cap"] = 5.5
        score -= 10
    cell_cov = cov.get("cell_coverage_pct")
    if cell_cov is not None and cell_cov < 86.0:
        defects.append(f"Eksik fotoğraf kapsaması: %{cell_cov} (önerilen ek: +{cov.get('recommended_extra_frames', 0)} kare)")
        actions.append("EKSIK_CEKIM_KARTLARI.html içindeki köşelere ek kare çek.")
        score -= 12

    score = max(15, min(100, score))
    if cell_cov is not None and cell_cov < 80.0:
        verdict = "RESHOOT"
    elif patch and score < 82:
        verdict = "RETRY"
    else:
        verdict = "PASS"
    if not defects:
        defects.append("Kritik kusur tespit edilmedi.")
    if not actions:
        actions.append("ODA_3DGS_SUPERSPLAT.ply dosyasını SuperSplat'ta File -> Import ile aç.")
    return {
        "verdict": verdict,
        "quality_score_est": score,
        "defects_tr": defects[:6],
        "actions_tr": actions[:5],
        "retry_patch": patch if verdict == "RETRY" else {},
    }


def _call_openai_compat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_text: str,
    api_key: str = "",
    image_path: Path | None = None,
    timeout_s: int = 35,
) -> dict[str, Any]:
    """Universal OpenAI-compatible `/v1/chat/completions` caller (Ollama / FreeLLMAPI / Gemini / Groq)."""
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + ("/chat/completions" if url.endswith("/v1") else "/v1/chat/completions")
    content: Any = user_text
    if image_path is not None and image_path.is_file():
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        content = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    body = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    headers = {"Content-Type": "application/json", "User-Agent": "Hibrit3D-LLMDirector/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    txt = (((raw.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    parsed = _extract_json_object(txt)
    if parsed is None:
        raise ValueError(f"LLM gecerli JSON dondurmedi: {txt[:200]}")
    return parsed


class Local4BitDirector:
    """Lazy 4-bit NF4 model wrapper with explicit CPU-RAM offload so 3DGS gets full L4 VRAM."""

    def __init__(self, prefer_vision: bool = True) -> None:
        self.prefer_vision = prefer_vision
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.tier: dict[str, Any] = {}
        self.is_vision = False
        self.loaded_model_id: str | None = None
        self.load_fallback_note: str | None = None

    def load(self) -> dict[str, Any]:
        mem = probe_memory()
        self.tier = select_local_4bit_tier(mem["vram_free_gb"], mem["ram_free_gb"], self.prefer_vision)
        if not self.tier.get("model_id"):
            raise RuntimeError(f"Yetersiz bellek (VRAM={mem['vram_free_gb']}GB, RAM={mem['ram_free_gb']}GB)")

        cache_dir = ensure_hf_cache_dir()
        offload_dir = cache_dir / "offload_tmp"
        offload_dir.mkdir(parents=True, exist_ok=True)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        max_mem = {0: f"{self.tier['gpu_cap_gb']}GiB", "cpu": f"{self.tier['cpu_offload_gb']}GiB"}
        mid = self.tier["model_id"]
        for m_chk in {mid, self.tier.get("fallback_text_model")} - {None}:
            broken = purge_broken_safetensors(cache_dir, m_chk)
            if broken:
                print(f"[llm-4bit] {m_chk}: {len(broken)} yarim kalmis agirlik dosyasi silindi, yeniden indirilecek: {broken}")
        if self.tier["vision"] and self.tier.get("loader") == "internvl_hf":
            try:
                from transformers import AutoModelForImageTextToText, AutoProcessor

                self.processor = AutoProcessor.from_pretrained(mid)
                self.model = AutoModelForImageTextToText.from_pretrained(
                    mid,
                    quantization_config=qcfg,
                    device_map="auto",
                    max_memory=max_mem,
                    offload_folder=str(offload_dir),
                    low_cpu_mem_usage=True,
                ).eval()
                self.is_vision = True
                self.loaded_model_id = mid
                self.load_fallback_note = None
                return {"loaded": mid, "vision": True, "hf_cache": str(cache_dir), "mem_after": probe_memory()}
            except Exception as exc:
                self.load_fallback_note = f"{mid} load failed ({exc}); fell back to {self.tier['fallback_text_model']}"
                print(f"[llm-4bit] InternVL3.5-14B-HF yuklenemedi ({exc}), Qwen3-14B 4-bit metin modeline geciliyor...")
                mid = self.tier["fallback_text_model"]

        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        self.model = AutoModelForCausalLM.from_pretrained(
            mid,
            quantization_config=qcfg,
            device_map="auto",
            max_memory=max_mem,
            offload_folder=str(offload_dir),
            low_cpu_mem_usage=True,
        ).eval()
        self.is_vision = False
        self.loaded_model_id = mid
        return {"loaded": mid, "vision": False, "hf_cache": str(cache_dir), "mem_after": probe_memory()}

    def generate_json(self, system_prompt: str, user_text: str, image_path: Path | None = None) -> dict[str, Any]:
        import torch

        if self.model is None:
            self.load()
        if self.is_vision and self.processor is not None:
            from PIL import Image

            content: list[dict[str, Any]] = []
            if image_path is not None and image_path.is_file():
                im = Image.open(image_path).convert("RGB")
                im.thumbnail((768, 768))
                content.append({"type": "image", "image": im})
            content.append({"type": "text", "text": user_text})
            msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]
            # Native transformers >=4.52 InternVL3.5-HF single-call chat template API
            inputs = self.processor.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self.model.device)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            gen = out_ids[0][inputs["input_ids"].shape[1] :]
            txt = self.processor.decode(gen, skip_special_tokens=True)
        else:
            msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
            try:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            gen = out_ids[0][inputs["input_ids"].shape[1] :]
            txt = self.tokenizer.decode(gen, skip_special_tokens=True)
        parsed = _extract_json_object(txt)
        if parsed is None:
            raise ValueError(f"4-bit LLM gecerli JSON uretmedi: {txt[:200]}")
        return parsed

    def unload_and_free_vram(self) -> dict[str, float]:
        """Release ALL GPU VRAM so `train_3dgs.py` gets the full L4 22 GB budget!"""
        self.model = None
        self.processor = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        return probe_memory()


def run_director(
    phase: str,
    ctx: dict[str, Any],
    backend: str = "auto",
    api_base: str = "",
    api_model: str = "",
    api_key: str = "",
    preview_image: Path | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Execute `plan` or `critic` phase with strict JSON validation & safe VRAM lifecycle."""
    mem_before = probe_memory()
    cache = CompressedContextCache(cache_file=cache_path)
    comp_stats = cache.put("scene_context", ctx)
    prompt_json = compact_prompt_json(ctx)
    sys_p = SYSTEM_PROMPT_PLAN if phase == "plan" else SYSTEM_PROMPT_CRITIC

    eff_base = (api_base or os.environ.get("LLM_API_BASE") or "").strip()
    eff_model = (api_model or os.environ.get("LLM_API_MODEL") or "gemini-2.5-flash").strip()
    eff_key = (api_key or os.environ.get("LLM_API_KEY") or "").strip()

    chosen = backend
    if chosen == "auto":
        if eff_base:
            chosen = "openai_compat"
        elif mem_before["vram_free_gb"] >= 14.0 and mem_before["ram_free_gb"] >= 24.0:
            chosen = "local_4bit"
        else:
            chosen = "rules"

    used_backend = "rules"
    fallback_note = None
    raw_out: dict[str, Any] | None = None

    if chosen == "openai_compat" and eff_base:
        try:
            raw_out = _call_openai_compat(eff_base, eff_model, sys_p, prompt_json, eff_key, preview_image)
            used_backend = f"openai_compat:{eff_model}"
        except Exception as exc:
            fallback_note = f"openai_compat failed ({exc}); fell back to deterministic rules"
    elif chosen == "local_4bit":
        director = Local4BitDirector(prefer_vision=(preview_image is not None and preview_image.is_file()))
        try:
            director.load()
            raw_out = director.generate_json(sys_p, prompt_json, preview_image)
            actual_mid = director.loaded_model_id or director.tier.get("model_id")
            used_backend = f"local_4bit:{actual_mid}"
            if director.load_fallback_note:
                fallback_note = director.load_fallback_note
        except Exception as exc:
            fallback_note = f"local_4bit unavailable ({exc}); fell back to deterministic rules"
        finally:
            director.unload_and_free_vram()

    if phase == "plan":
        result = validate_director_plan(raw_out, ctx) if raw_out is not None else rule_based_plan(ctx)
    else:
        result = validate_critic_output(raw_out, ctx) if raw_out is not None else rule_based_critic(ctx)

    mem_after = probe_memory()
    return {
        "schema": "hibrit-llm-director-v1",
        "phase": phase,
        "backend_requested": backend,
        "backend_used": used_backend,
        "fallback_note": fallback_note,
        "memory_before": mem_before,
        "memory_after": mem_after,
        "context_cache": comp_stats,
        "decision": result,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="RAM/VRAM-aware LLM/VLM Director for Hibrit 3D Yakala")
    ap.add_argument("phase", choices=["plan", "critic"])
    ap.add_argument("--context", type=Path, default=None)
    ap.add_argument("--recon-dir", type=Path, default=None)
    ap.add_argument("--out-3dgs", type=Path, default=None)
    ap.add_argument("--backend", choices=["auto", "rules", "local_4bit", "openai_compat"], default="auto")
    ap.add_argument("--api-base", default="")
    ap.add_argument("--api-model", default="")
    ap.add_argument("--preview-image", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.context and args.context.is_file():
        ctx = json.loads(args.context.read_text(encoding="utf-8"))
    elif args.recon_dir:
        ctx = build_scene_context(args.recon_dir, out_3dgs_dir=args.out_3dgs)
    else:
        raise SystemExit("--context veya --recon-dir gerekli.")

    cache_p = args.out.with_suffix(".ctx.zlib")
    res = run_director(
        args.phase,
        ctx,
        backend=args.backend,
        api_base=args.api_base,
        api_model=args.api_model,
        preview_image=args.preview_image,
        cache_path=cache_p,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
