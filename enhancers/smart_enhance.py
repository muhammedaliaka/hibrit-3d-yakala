"""Dedicated Adaptive Post-COLMAP Restoration, Denoise, Harmonization & Super-Resolution Engine.

Unlike blind one-size-fits-all sharpening scripts, SmartEnhanceEngine analyzes EVERY frame
individually and routes it to the exact optimal restoration pipeline:

  1. Per-Frame Forensic Diagnostics:
     - Laplacian sharpness variance (focus/detail score)
     - Donoho-Johnstone robust MAD noise sigma (high-ISO indoor grain estimator)
     - Structure-tensor directional anisotropy (separates motion blur vs soft defocus!)
     - Sobel texture energy (protects blank white walls/ceilings from AI hallucination!)
     - Exposure clipping & LAB white-balance drift

  2. Automatic Intelligent Routing:
     - BLANK_LOW_TEX  -> bit-exact lossless copy (0 ms, zero fake grain on blank drywall!)
     - CLEAN_SHARP    -> bit-exact lossless copy (preserves authentic real pixels!)
     - HIGH_ISO_NOISY -> chroma-safe bilateral/NL-means denoise + halo-clamped unsharp
     - MOTION_BLURRED -> GPU Restormer tiled motion deblur (graceful fallback if no GPU/weights)
     - SOFT_DEFOCUS   -> edge-aware, halo-clamped adaptive unsharp mask (zero ringing!)
     - Optional --sr2x -> tiled Real-ESRGAN x2 ONLY on textured hero frames (skips blank ceilings!)

  3. Cross-Frame Exposure & White-Balance Harmonizer (--harmonize):
     - With --sparse: per-photo gain solved from shared 3D points (track_gains.py). Preferred: it lowers the
       colour spread of the same wall point between photos, the LAB averages below were measured to raise it.
     - Without --sparse: old bounded LAB averages (only sensible when no 3D points exist).

3D RULE: Always run COLMAP / FUSED alignment on ORIGINAL frames first!
Run this engine strictly AFTER sparse/0 is solved (before 3DGS training).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def analyze_frame_metrics(bgr: np.ndarray) -> dict[str, float]:
    """Fast forensic quality metrics on a working proxy for zero-bottleneck routing."""
    h, w = bgr.shape[:2]
    sc = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(bgr, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1.0 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    # Donoho-Johnstone MAD high-pass noise sigma estimator (robust to scene edges!)
    resp = cv2.filter2D(gray, cv2.CV_32F, _NOISE_KERNEL)
    noise_sigma = float(np.median(np.abs(resp)) * (np.sqrt(0.5 * np.pi) / 6.0))

    # Gradient structure-tensor + directional Laplacian ratio (separates true hand-pan blur
    # from straight corridor door frames & baseboards, which naturally have high anisotropy!)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    texture_energy = float(np.percentile(gmag, 75))
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    tr = jxx + jyy
    disc = np.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    l1, l2 = 0.5 * (tr + disc), max(0.0, 0.5 * (tr - disc))
    motion_aniso = float((l1 - l2) / max(l1 + l2, 1e-6))

    d2x = cv2.filter2D(gray, cv2.CV_32F, np.array([[1, -2, 1]], dtype=np.float32))
    d2y = cv2.filter2D(gray, cv2.CV_32F, np.array([[1], [-2], [1]], dtype=np.float32))
    lx_var = float(d2x.var())
    ly_var = float(d2y.var())
    dir_blur_ratio = float(min(lx_var, ly_var) / max(lx_var, ly_var, 1e-6))

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    return {
        "sharpness": round(lap_var, 2),
        "noise_sigma": round(noise_sigma, 2),
        "motion_aniso": round(motion_aniso, 3),
        "dir_blur_ratio": round(dir_blur_ratio, 3),
        "texture": round(texture_energy, 2),
        "luma_mean": round(float(l_ch.mean()), 2),
        "a_mean": round(float(a_ch.mean()), 2),
        "b_mean": round(float(b_ch.mean()), 2),
        "shadow_clip_pct": round(float((gray < 10).mean() * 100.0), 2),
        "highlight_clip_pct": round(float((gray > 246).mean() * 100.0), 2),
    }


def halo_clamped_unsharp(bgr: np.ndarray, strength: float = 0.75, sigma: float = 1.15) -> np.ndarray:
    """Luminance unsharp mask clamped to local 3x3 min/max envelope -> crisp edges with ZERO white halos!"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    lf = l_ch.astype(np.float32)
    blur = cv2.GaussianBlur(lf, (0, 0), sigmaX=sigma)
    detail = lf - blur

    # Suppress sensor grain amplification on flat walls via soft noise coring
    abs_d = np.abs(detail)
    coring = np.clip((abs_d - 1.5) / 4.0, 0.0, 1.0)
    cand = lf + strength * detail * coring

    # Clamp strictly within relaxed local 3x3 min/max to eliminate ringing halos on door frames
    k3 = np.ones((3, 3), np.uint8)
    l_min = cv2.erode(l_ch, k3).astype(np.float32)
    l_max = cv2.dilate(l_ch, k3).astype(np.float32)
    l_out = np.clip(cand, l_min - 2.0, l_max + 2.0)
    l_out = np.clip(l_out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l_out, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def denoise_and_recover(bgr: np.ndarray, noise_sigma: float) -> np.ndarray:
    """Chroma-safe denoising tuned dynamically to measured Donoho noise sigma."""
    d = 5 if noise_sigma < 5.0 else 7
    sig_c = min(45.0, max(18.0, noise_sigma * 6.0))
    den = cv2.bilateralFilter(bgr, d=d, sigmaColor=sig_c, sigmaSpace=sig_c)
    return halo_clamped_unsharp(den, strength=0.55, sigma=1.1)


def recover_shadows_highlights(bgr: np.ndarray) -> np.ndarray:
    """Gentle HDR-like soft tone recovery for bright window clips and dark indoor corners."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    p5, p95 = float(np.percentile(l_ch, 5)), float(np.percentile(l_ch, 95))
    # Only engage if image genuinely suffers strong shadow crush or blown highlights
    if p5 > 35 and p95 < 232:
        return bgr
    lf = l_ch.astype(np.float32) / 255.0
    # Smooth S-curve lift in deep shadows + gentle roll-off near highlights (preserves midtone realism!)
    l_adj = np.where(lf < 0.25, lf + 0.08 * (1.0 - lf / 0.25) * np.sqrt(np.maximum(lf, 1e-6)), lf)
    l_adj = np.where(l_adj > 0.80, l_adj - 0.04 * ((l_adj - 0.80) / 0.20) ** 2, l_adj)
    l_out = np.clip(l_adj * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l_out, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def harmonize_lab(bgr: np.ndarray, target_l: float, target_a: float, target_b: float) -> np.ndarray:
    """Gentle bounded exposure & white-balance leveling across views for cleaner 3DGS walls."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cur_l = max(10.0, float(lab[:, :, 0].mean()))
    cur_a = float(lab[:, :, 1].mean())
    cur_b = float(lab[:, :, 2].mean())

    # Bounded 35% blend toward global median prevents over-correcting naturally dark corners or bright windows
    gain = float(np.clip(1.0 + 0.35 * ((target_l / cur_l) - 1.0), 0.88, 1.14))
    da = float(np.clip(0.45 * (target_a - cur_a), -5.0, 5.0))
    db = float(np.clip(0.45 * (target_b - cur_b), -5.0, 5.0))
    lab[:, :, 0] = np.clip(lab[:, :, 0] * gain, 0, 255)
    lab[:, :, 1] = np.clip(lab[:, :, 1] + da, 0, 255)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + db, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def run_smart_enhance(
    input_dir: Path,
    output_dir: Path,
    use_ai_deblur: bool = True,
    use_sr2x: bool = False,
    harmonize: bool = True,
    tile: int = 384,
    limit: int = 0,
    preview_path: Path | None = None,
    sparse_dir: Path | None = None,
) -> dict:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("input_dir ve output_dir ayni klasor olamaz (ham gorsellerin uzerine yazilmasini onler).")
    imgs = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit > 0:
        imgs = imgs[:limit]
    if not imgs:
        raise FileNotFoundError(f"Gorsel bulunamadi: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gains, gain_rep = None, None
    if sparse_dir is not None and harmonize:
        import pycolmap as pc
        from track_gains import apply_gain, solve_track_gains

        gains, gain_rep = solve_track_gains(pc.Reconstruction(str(sparse_dir)), input_dir)
        harmonize = False
        print(f"[isik] ortak 3B noktalarla esitleme: {gain_rep}")

    # Pass 1: Fast forensic profiling of all frames (computes adaptive dataset percentiles!)
    profiles: list[tuple[Path, dict[str, float]]] = []
    for p in imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        profiles.append((p, analyze_frame_metrics(bgr)))

    if not profiles:
        raise RuntimeError(f"Okunabilir gorsel bulunamadi: {input_dir}")

    sharp_all = np.array([m["sharpness"] for _, m in profiles])
    tex_all = np.array([m["texture"] for _, m in profiles])
    noise_all = np.array([m["noise_sigma"] for _, m in profiles])

    p_blank_tex = float(np.percentile(tex_all, 12)) if len(tex_all) >= 8 else 12.0
    p_low_sharp = float(np.percentile(sharp_all, 35))
    p_high_sharp = float(np.percentile(sharp_all, 75))
    noise_thresh = max(2.6, float(np.percentile(noise_all, 75)))

    tex_prof = [m for _, m in profiles if m["texture"] >= p_blank_tex] or [m for _, m in profiles]
    target_l = float(np.median([m["luma_mean"] for m in tex_prof]))
    target_a = float(np.median([m["a_mean"] for m in tex_prof]))
    target_b = float(np.median([m["b_mean"] for m in tex_prof]))

    # Lazy-load GPU AI engines only when at least one frame routes to them
    deblur_net = None
    sr_net = None
    torch_mod = None
    device = None
    half = False

    def _ensure_torch():
        nonlocal torch_mod, device, half
        if torch_mod is None:
            import torch
            torch_mod = torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            half = device.type == "cuda"
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

    def _run_restormer(bgr_in: np.ndarray) -> np.ndarray:
        nonlocal deblur_net
        _ensure_torch()
        from ai_restore import load_restormer, run_tiled
        if deblur_net is None:
            deblur_net = load_restormer(device)
            if half:
                deblur_net = deblur_net.half()
        x = torch_mod.from_numpy(cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(device)
        if half:
            x = x.half()
        x = run_tiled(deblur_net, x, 1, tile, 32, multiple=8).clamp(0, 1)
        res = (x[0].float().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)

    def _run_sr2x(bgr_in: np.ndarray) -> np.ndarray:
        nonlocal sr_net
        _ensure_torch()
        from ai_restore import load_esrgan_x2, run_tiled
        if sr_net is None:
            sr_net = load_esrgan_x2(device)
            if half:
                sr_net = sr_net.half()
        x = torch_mod.from_numpy(cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(device)
        if half:
            x = x.half()
        x = run_tiled(sr_net, x, 2, max(128, tile // 2), 16, multiple=2).clamp(0, 1)
        res = (x[0].float().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)

    route_counts: Counter[str] = Counter()
    sr_errors: list[str] = []
    sharp_before, sharp_after, noise_before, noise_after = [], [], [], []
    per_frame: list[dict] = []
    preview_cols = []
    sample_pick = set(np.linspace(0, len(profiles) - 1, min(6, len(profiles)), dtype=int).tolist())

    for idx, (p, m) in enumerate(profiles):
        is_blank = m["texture"] < min(14.0, p_blank_tex)
        is_noisy = m["noise_sigma"] >= noise_thresh
        # Corridor-safe motion-blur gate: requires BOTH strong anisotropy AND collapsed orthogonal Laplacian
        is_motion = (
            (m["sharpness"] < p_low_sharp)
            and (m["motion_aniso"] >= 0.42)
            and (m.get("dir_blur_ratio", 1.0) < 0.55)
            and not is_blank
        )
        is_soft = (m["sharpness"] < p_high_sharp) and not is_blank and not is_motion

        if is_blank:
            route = "BLANK_LOW_TEX"
        elif is_motion:
            route = "MOTION_BLURRED"
        elif is_noisy:
            route = "HIGH_ISO_NOISY"
        elif is_soft:
            route = "SOFT_DEFOCUS"
        else:
            route = "CLEAN_SHARP"

        sharp_before.append(m["sharpness"])
        noise_before.append(m["noise_sigma"])
        dst_p = output_dir / p.name

        # Fast-path bit-exact copy if no modification AND no harmonization AND no SR requested
        if route in ("BLANK_LOW_TEX", "CLEAN_SHARP") and not harmonize and gains is None and not (use_sr2x and not is_blank):
            shutil.copy2(p, dst_p)
            route_counts[route] += 1
            sharp_after.append(m["sharpness"])
            noise_after.append(m["noise_sigma"])
            per_frame.append({"file": p.name, "route": route, "before": m["sharpness"], "after": m["sharpness"], "train_weight": 0.5 if route == "BLANK_LOW_TEX" else 1.0})
            continue

        bgr = cv2.imread(str(p))
        out = bgr
        used_route = route
        if route == "MOTION_BLURRED":
            if use_ai_deblur:
                try:
                    out = _run_restormer(out)
                except Exception as exc:
                    out = halo_clamped_unsharp(out, strength=0.85, sigma=1.1)
                    used_route = f"MOTION_FALLBACK({type(exc).__name__})"
            else:
                out = halo_clamped_unsharp(out, strength=0.85, sigma=1.1)
        elif route == "HIGH_ISO_NOISY":
            out = denoise_and_recover(out, m["noise_sigma"])
        elif route == "SOFT_DEFOCUS":
            out = halo_clamped_unsharp(out, strength=0.72, sigma=1.15)

        if gains is not None and p.name in gains:
            out = apply_gain(out, gains[p.name])
        if harmonize and not is_blank:
            out = recover_shadows_highlights(out)
            out = harmonize_lab(out, target_l, target_a, target_b)

        if use_sr2x and not is_blank:
            try:
                out = _run_sr2x(out)
                used_route += "+SR2X"
            except Exception as exc:
                sr_errors.append(f"{p.name}: {type(exc).__name__}: {exc}")

        cv2.imwrite(str(dst_p), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cmp = cv2.resize(out, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA) if out.shape[:2] != bgr.shape[:2] else out
        m_after = analyze_frame_metrics(cmp)
        sharp_after.append(m_after["sharpness"])
        noise_after.append(m_after["noise_sigma"])
        route_counts[used_route] += 1
        frame_w = round(float(np.clip(0.35 + 0.65 * (m_after["sharpness"] / max(p_high_sharp, 1.0)), 0.35, 1.0)), 3)
        if is_blank:
            frame_w = round(min(frame_w, 0.55), 3)
        per_frame.append({"file": p.name, "route": used_route, "before": m["sharpness"], "after": m_after["sharpness"], "noise_after": m_after["noise_sigma"], "train_weight": frame_w})

        if preview_path is not None and idx in sample_pick:
            h, w = bgr.shape[:2]
            cy, cx = h // 2, w // 2
            hs = min(h, w) // 4
            bc = cv2.resize(bgr[cy - hs : cy + hs, cx - hs : cx + hs], (280, 280))
            ac = cv2.resize(cmp[cy - hs : cy + hs, cx - hs : cx + hs], (280, 280))
            cv2.putText(bc, f"ONCE {m['sharpness']:.1f} N:{m['noise_sigma']:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 2)
            cv2.putText(ac, f"{used_route[:16]} {m_after['sharpness']:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 2)
            preview_cols.append(np.vstack([bc, ac]))

    if preview_path is not None and preview_cols:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), np.hstack(preview_cols), [cv2.IMWRITE_JPEG_QUALITY, 92])

    peak_vram = round(torch_mod.cuda.max_memory_allocated() / 1024**3, 2) if (torch_mod is not None and device.type == "cuda") else 0.0
    rep = {
        "frames": len(profiles),
        "routes": dict(route_counts),
        "thresholds": {
            "blank_texture": round(p_blank_tex, 2),
            "low_sharpness_p35": round(p_low_sharp, 2),
            "high_sharpness_p75": round(p_high_sharp, 2),
            "noise_sigma_thresh": round(noise_thresh, 2),
        },
        "harmonize": bool(harmonize),
        "track_gains": gain_rep,
        "sr2x": bool(use_sr2x),
        "sr_scale_factor": 2 if use_sr2x else 1,
        "sr_errors": sr_errors[:10],
        "median_sharp_before": round(float(np.median(sharp_before)), 2),
        "median_sharp_after": round(float(np.median(sharp_after)), 2),
        "sharpness_gain_x": round(float(np.median(sharp_after) / max(1e-6, np.median(sharp_before))), 2),
        "median_noise_before": round(float(np.median(noise_before)), 2),
        "median_noise_after": round(float(np.median(noise_after)), 2),
        "noise_change_pct": round(float((np.median(noise_after) / max(1e-6, np.median(noise_before)) - 1.0) * 100.0), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gib": peak_vram,
        "frames_detail": per_frame[:20],
    }
    # Write per-frame training confidence weights JSON for train_3dgs.py --weights-json!
    weights_map = {item["file"]: item.get("train_weight", 1.0) for item in per_frame}
    weights_path = output_dir / "frame_weights.json"
    weights_path.write_text(json.dumps(weights_map, indent=2), encoding="utf-8")

    (output_dir / "smart_enhance_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Adaptive per-frame restoration, denoise, harmonization & SR engine")
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--no-ai-deblur", action="store_true", help="Restormer yerine yalnizca hizli halo-suz adaptive filtre kullan")
    ap.add_argument("--sr2x", action="store_true", help="Dokulu karelerde Real-ESRGAN x2 super-cozunurluk uygula")
    ap.add_argument("--no-harmonize", action="store_true", help="Kareler arasi LAB pozlama/beyaz dengesi esitlemeyi kapat")
    ap.add_argument("--sparse", type=Path, default=None, help="COLMAP modeli: isik/beyaz dengesini ortak 3B noktalarla esitle (onerilen)")
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()
    rep = run_smart_enhance(
        args.input_dir.resolve(),
        args.output_dir.resolve(),
        use_ai_deblur=not args.no_ai_deblur,
        use_sr2x=args.sr2x,
        harmonize=not args.no_harmonize,
        tile=args.tile,
        limit=args.limit,
        preview_path=args.preview,
        sparse_dir=args.sparse,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
