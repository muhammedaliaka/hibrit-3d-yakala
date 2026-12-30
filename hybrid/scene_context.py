"""Structured Scene Measurement & Knowledge Pool ("Küme Bilgi Havuzu").

Aggregates ALL objective telemetry from a capture session and reconstruction folder plus
optional human-provided real-world measurements & notes into one compact, zlib-cacheable
`scene_context.json` document so an LLM/VLM Director (or deterministic rule engine) never
flies blind — even without seeing the 3D scene directly!

Inputs (all optional except recon_dir or session_dir):
  - session_manifest.json (sceneType, deviceProfile, referenceScaleM, user sceneNotes, clusters)
  - scene_notes.json (user overrides from PC /pc dashboard or Colab form)
  - cluster_report.json (blurry count, weak cluster bridges)
  - sparse/0 (cameras, distortion model, point counts, ceiling/floor vertical ratio, reproj errors)
  - completeness_report.json (blind/weak sectors, loop_gap_ratio, dropped frames)
  - visual_gap_cards/gap_cards_report.json (3x3 cell coverage, dark cells, top gap reasons)
  - 3dgs_report.json, audit_3dgs_report.json, repair_ply_report.json (post-training feedback)
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path
from typing import Any

import numpy as np


def _read_json(p: Path) -> dict[str, Any]:
    if not p.is_file():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _find_sparse(recon_dir: Path) -> Path | None:
    for c in (recon_dir / "sparse" / "0", recon_dir / "sparse", recon_dir):
        if (c / "cameras.bin").is_file() or (c / "cameras.txt").is_file():
            return c
    return None


def normalize_user_notes(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Sanitize and bound user-entered real-world measurements & scene notes."""
    src = raw if isinstance(raw, dict) else {}

    def _opt_float(key: str, lo: float = 0.05, hi: float = 200.0) -> float | None:
        v = src.get(key)
        if v is None or v == "":
            return None
        try:
            fv = float(str(v).replace(",", "."))
            if math.isfinite(fv) and lo <= fv <= hi:
                return round(fv, 3)
        except Exception:
            pass
        return None

    free_note = str(src.get("free_note") or src.get("sceneNote") or "").strip()[:600]
    room_type = str(src.get("room_type") or "").strip().lower()
    if room_type not in {"", "corridor", "room", "museum_hall", "outdoor", "object"}:
        room_type = ""
    dark_doors = str(src.get("dark_doorways") or "").strip()[:240]
    return {
        "ceiling_height_m": _opt_float("ceiling_height_m") or _opt_float("referenceScaleM"),
        "max_wall_span_m": _opt_float("max_wall_span_m") or _opt_float("maxWallSpanM"),
        "room_type": room_type or None,
        "has_mirror": bool(src.get("has_mirror") or src.get("hasMirror")),
        "has_blank_walls": bool(src.get("has_blank_walls") or src.get("hasBlankWalls")),
        "dark_doorways": dark_doors or None,
        "heritage_strict": True if src.get("heritage_strict") is None and src.get("heritageStrict") is None else bool(src.get("heritage_strict", src.get("heritageStrict", True))),
        "free_note": free_note or None,
    }


def save_user_notes(session_dir: Path, notes: dict[str, Any]) -> dict[str, Any]:
    clean = normalize_user_notes(notes)
    out_p = session_dir / "scene_notes.json"
    tmp_p = session_dir / "scene_notes.json.tmp"
    tmp_p.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_p.replace(out_p)
    return clean


def _extract_sparse_metrics(sparse_dir: Path) -> dict[str, Any]:
    try:
        import pycolmap as pc
    except Exception:
        return {}
    try:
        rec = pc.Reconstruction(str(sparse_dir))
    except Exception:
        return {}

    reg_ids = list(rec.reg_image_ids())
    if not reg_ids:
        return {}
    cam_counts: dict[int, int] = {}
    for iid in reg_ids:
        cid = rec.image(iid).camera_id
        cam_counts[cid] = cam_counts.get(cid, 0) + 1
    dom_cid = max(cam_counts, key=cam_counts.get)
    cam = rec.camera(dom_cid)
    model_name = str(cam.model).split(".")[-1]
    dist_params = [round(float(x), 4) for x in cam.params[4:]] if len(cam.params) > 4 else []
    high_distortion = bool(dist_params and max(abs(x) for x in dist_params[:2]) >= 0.45)

    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64) if rec.num_points3D() else np.zeros((0, 3))
    errs = np.array([p.error for p in rec.points3D.values()], dtype=np.float64) if rec.num_points3D() else np.zeros((0,))
    centers = []
    ups = []
    rights = []
    for iid in reg_ids:
        im = rec.image(iid)
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = cfw.matrix()
        R, t = M[:3, :3], M[:3, 3]
        centers.append(-R.T @ t)
        ups.append(-R.T @ np.array([0.0, 1.0, 0.0]))
        rights.append(R.T @ np.array([1.0, 0.0, 0.0]))
    centers_arr = np.asarray(centers, dtype=np.float64)
    ups_arr = np.asarray(ups, dtype=np.float64)
    rights_arr = np.asarray(rights, dtype=np.float64)
    mean_up = ups_arr.mean(axis=0)
    up_norm = float(np.linalg.norm(mean_up))
    up_unit = (mean_up / up_norm) if up_norm > 1e-6 else np.array([0.0, -1.0, 0.0])

    # Check corridor elongation & vertical height spread in raw units
    raw_height_span = None
    raw_max_horiz_span = None
    ceil_floor_ratio = None
    if len(pts) >= 50:
        med = np.median(pts, axis=0)
        h_proj = (pts - med) @ up_unit
        raw_height_span = round(float(np.percentile(h_proj, 98) - np.percentile(h_proj, 2)), 3)
        horiz = (pts - med) - np.outer(h_proj, up_unit)
        cov = np.cov(horiz.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        span_1 = float(np.percentile(horiz @ eigvecs[:, -1], 95) - np.percentile(horiz @ eigvecs[:, -1], 5))
        span_2 = float(np.percentile(horiz @ eigvecs[:, -2], 95) - np.percentile(horiz @ eigvecs[:, -2], 5))
        raw_max_horiz_span = round(max(span_1, span_2), 3)
        elongation = round(max(span_1, span_2) / max(min(span_1, span_2), 1e-3), 2)
        n_ceil = int((h_proj > float(np.percentile(h_proj, 70))).sum())
        n_floor = int((h_proj < float(np.percentile(h_proj, 30))).sum())
        ceil_floor_ratio = round(n_ceil / max(1, n_floor), 3)
    else:
        elongation = None

    # Count TRUE sideways image-plane roll outliers (|dot(cam_right, up_unit)| > sin(45 deg)),
    # NOT legitimate ceiling/floor pitch shots (p_0062.jpg is ~90 deg sideways!).
    roll_outliers = int((np.abs(rights_arr @ up_unit) > math.sin(math.radians(45.0))).sum())

    return {
        "camera_model": model_name,
        "width": int(cam.width),
        "height": int(cam.height),
        "distortion_params": dist_params[:6],
        "high_distortion": high_distortion,
        "registered_frames": len(reg_ids),
        "total_images_in_model": int(rec.num_images()),
        "points3d": int(rec.num_points3D()),
        "mean_reproj_px": round(float(errs.mean()), 4) if len(errs) else None,
        "p95_reproj_px": round(float(np.percentile(errs, 95)), 4) if len(errs) else None,
        "raw_height_span": raw_height_span,
        "raw_max_horiz_span": raw_max_horiz_span,
        "elongation_ratio": elongation,
        "ceil_floor_pts_ratio": ceil_floor_ratio,
        "cam_roll_outliers_gt45deg": roll_outliers,
        "cam_span_units": round(float(np.linalg.norm(centers_arr.max(0) - centers_arr.min(0))), 3) if len(centers_arr) >= 2 else 0.0,
    }


def build_scene_context(
    recon_dir: Path,
    session_dir: Path | None = None,
    out_3dgs_dir: Path | None = None,
    user_notes_override: dict[str, Any] | None = None,
    write_path: Path | None = None,
) -> dict[str, Any]:
    """Build the unified structured `scene_context.json` knowledge pool."""
    recon_dir = recon_dir.resolve()
    sdir = session_dir.resolve() if session_dir else recon_dir.parent

    manifest = _read_json(sdir / "session_manifest.json")
    cluster_rep = _read_json(sdir / "cluster_report.json")
    disk_notes = _read_json(sdir / "scene_notes.json")
    comp = _read_json(recon_dir / "completeness_report.json")
    gap_rep = _read_json(recon_dir / "visual_gap_cards" / "gap_cards_report.json")
    d_3dgs = out_3dgs_dir.resolve() if out_3dgs_dir else recon_dir
    train_rep = _read_json(d_3dgs / "3dgs_report.json")
    audit_rep = _read_json(d_3dgs / "audit_3dgs_report.json")
    repair_rep = _read_json(d_3dgs / "repair_ply_report.json")

    merged_raw_notes = {
        **(manifest.get("sceneNotes") if isinstance(manifest.get("sceneNotes"), dict) else {}),
        "referenceScaleM": manifest.get("referenceScaleM"),
        **disk_notes,
        **(user_notes_override or {}),
    }
    user_notes = normalize_user_notes(merged_raw_notes)

    sp_dir = _find_sparse(recon_dir)
    sparse_metrics = _extract_sparse_metrics(sp_dir) if sp_dir else {}
    # Derive real-world metric estimates when ceiling height OR wall span is provided!
    est_scale_m_per_unit = None
    if user_notes["ceiling_height_m"] and sparse_metrics.get("raw_height_span"):
        est_scale_m_per_unit = round(user_notes["ceiling_height_m"] / max(sparse_metrics["raw_height_span"], 1e-4), 4)
    elif user_notes["max_wall_span_m"] and sparse_metrics.get("raw_max_horiz_span"):
        est_scale_m_per_unit = round(user_notes["max_wall_span_m"] / max(sparse_metrics["raw_max_horiz_span"], 1e-4), 4)

    # Override ceiling/floor ratio with exact vertical band counts when completeness_report exists
    vb = comp.get("vertical_bands") or {}
    if vb.get("floor_lt_m20_deg"):
        sparse_metrics["ceil_floor_pts_ratio"] = round(
            float(vb.get("ceiling_gt_p20_deg", 0)) / max(1.0, float(vb["floor_lt_m20_deg"])), 3
        )

    scene_type = "object" if manifest.get("sceneType") == "object" or user_notes.get("room_type") == "object" else "space"
    # Detect photo brightness & blank-wall ratios cheaply from gap_rep cards
    db = gap_rep.get("dynamic_budget") or {}
    cards = gap_rep.get("cards") or []
    top_gaps = [
        {
            "photo": c.get("photo_number"),
            "region": c.get("region_tr"),
            "pts": c.get("cell_3d_pts"),
            "luma": c.get("cell_luma"),
            "tex": c.get("cell_texture"),
            "priority": c.get("priority"),
        }
        for c in cards[:6]
    ]

    # Automatic risk flags derived strictly from measured numbers + user notes
    risks: list[str] = []
    if sparse_metrics.get("high_distortion"):
        risks.append("high_lens_distortion")
    if (sparse_metrics.get("ceil_floor_pts_ratio") or 1.0) < 0.25 and scene_type == "space":
        risks.append("severe_ceiling_deficit")
    if (sparse_metrics.get("p95_reproj_px") or 0.0) >= 1.5:
        risks.append("residual_pose_drift")
    if (sparse_metrics.get("elongation_ratio") or 1.0) >= 2.1 and scene_type == "space":
        risks.append("elongated_corridor")
    if (comp.get("camera_stats") or {}).get("loop_gap_ratio", 0.0) >= 0.5:
        risks.append("open_loop")
    if comp.get("blind_sectors"):
        risks.append("blind_sectors_present")
    if (db.get("dark_cells") or 0) > 0:
        risks.append("dark_region_deficit")
    if sparse_metrics.get("cam_roll_outliers_gt45deg", 0) > 0:
        risks.append("sideways_shot_present")
    if user_notes["has_mirror"]:
        risks.append("mirror_reflection_risk")
    if user_notes["has_blank_walls"]:
        risks.append("blank_walls_risk")
    if user_notes["dark_doorways"]:
        risks.append("uncaptured_dark_doorway")

    ctx: dict[str, Any] = {
        "schema": "hibrit-scene-context-v1",
        "session_id": sdir.name,
        "scene_type": scene_type,
        "heritage_strict": bool(user_notes["heritage_strict"]),
        "device_profile": {
            "tier": (manifest.get("deviceProfile") or {}).get("tier"),
            "has_depth": bool((manifest.get("deviceProfile") or {}).get("hasHardwareDepth")),
            "lens_locked": bool(manifest.get("clusters") and any((ph.get("intrinsics") or {}).get("locked") for cl in manifest["clusters"] for ph in (cl.get("photos") or [])[:5])),
        },
        "user_notes": user_notes,
        "est_scale_m_per_unit": est_scale_m_per_unit,
        "cluster_health": {
            "photos": cluster_rep.get("photos") or (comp.get("camera_stats") or {}).get("total_keyframes"),
            "blurry": cluster_rep.get("blurry", 0),
            "weak_clusters": (cluster_rep.get("weak_clusters") or [])[:5],
        },
        "sparse_geometry": sparse_metrics,
        "coverage": {
            "overall_score": comp.get("overall_score"),
            "blind_sectors": comp.get("blind_sectors") or [],
            "weak_sectors": comp.get("weak_sectors") or [],
            "loop_gap_ratio": (comp.get("camera_stats") or {}).get("loop_gap_ratio"),
            "cell_coverage_pct": db.get("cell_coverage_pct"),
            "dark_cells": db.get("dark_cells", 0),
            "recommended_extra_frames": db.get("recommended_extra_frames", comp.get("ideal_extra_photos_needed", 0)),
            "top_gaps": top_gaps,
        },
        "post_training": {
            "train_report": {
                k: train_rep.get(k)
                for k in ("strategy", "steps", "resolution", "train_psnr_db", "test_psnr_db", "test_psnr_fair_db", "test_ssim", "clean_psnr_db", "clean_hole_pct", "opacity_p50", "luma_ratio", "pose_rot_max_deg", "final_gaussians", "bilagrid", "pose_opt")
                if k in train_rep
            },
            "repair_report": {
                k: repair_rep.get(k)
                for k in ("quats_normalized", "sh0_negative_clamped", "sh_rest_spikes_capped", "bloated_scales_capped", "needle_spikes_tamed", "target_frame", "tilt_corrected_deg")
                if k in repair_rep
            },
            "audit_report": {
                k: audit_rep.get(k)
                for k in ("air_cleanliness_score", "needles_gt35_pct", "detached_pct", "near_camera_pct")
                if k in audit_rep
            },
        },
        "risk_flags": risks,
    }

    if write_path is not None:
        write_path.parent.mkdir(parents=True, exist_ok=True)
        write_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
    return ctx


def compact_prompt_json(ctx: dict[str, Any], max_chars: int = 3800) -> str:
    """Serialize `scene_context.json` tightly for small 4-bit 3B/7B context windows."""
    txt = json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))
    if len(txt) <= max_chars:
        return txt
    slim = dict(ctx)
    if isinstance(slim.get("coverage"), dict):
        slim["coverage"] = {**slim["coverage"], "top_gaps": (slim["coverage"].get("top_gaps") or [])[:3]}
    txt = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
    return txt[:max_chars]


class CompressedContextCache:
    """zlib-compressed RAM/disk cache for context & LLM outputs (saves RAM inside long Colab runs)."""

    def __init__(self, cache_file: Path | None = None, level: int = 6) -> None:
        self._store: dict[str, bytes] = {}
        self._raw_bytes: dict[str, int] = {}
        self._level = int(level)
        self._cache_file = cache_file

    def put(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        comp = zlib.compress(raw, level=self._level)
        self._store[key] = comp
        self._raw_bytes[key] = len(raw)
        if self._cache_file is not None:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            self._cache_file.write_bytes(comp)
        return {
            "key": key,
            "raw_bytes": len(raw),
            "compressed_bytes": len(comp),
            "ratio_x": round(len(raw) / max(1, len(comp)), 2),
        }

    def get(self, key: str) -> dict[str, Any] | None:
        comp = self._store.get(key)
        if comp is None and self._cache_file is not None and self._cache_file.is_file():
            comp = self._cache_file.read_bytes()
        if comp is None:
            return None
        return json.loads(zlib.decompress(comp).decode("utf-8"))

    def stats(self) -> dict[str, Any]:
        raw_sum = sum(self._raw_bytes.values())
        comp_sum = sum(len(v) for v in self._store.values())
        return {
            "entries": len(self._store),
            "raw_bytes": raw_sum,
            "compressed_bytes": comp_sum,
            "ratio_x": round(raw_sum / max(1, comp_sum), 2) if comp_sum else 1.0,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build structured scene_context.json Knowledge Pool")
    ap.add_argument("--recon-dir", type=Path, required=True)
    ap.add_argument("--session-dir", type=Path, default=None)
    ap.add_argument("--out-3dgs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ceiling-m", type=float, default=0.0)
    ap.add_argument("--max-span-m", type=float, default=0.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--has-mirror", action="store_true")
    ap.add_argument("--non-heritage", action="store_true", help="Muzecilik disi kozmetik doldurma izni")
    args = ap.parse_args()

    ovr: dict[str, Any] = {}
    if args.ceiling_m > 0:
        ovr["ceiling_height_m"] = args.ceiling_m
    if args.max_span_m > 0:
        ovr["max_wall_span_m"] = args.max_span_m
    if args.note.strip():
        ovr["free_note"] = args.note.strip()
    if args.has_mirror:
        ovr["has_mirror"] = True
    if args.non_heritage:
        ovr["heritage_strict"] = False

    out_p = args.out or (args.recon_dir / "scene_context.json")
    ctx = build_scene_context(args.recon_dir, args.session_dir, args.out_3dgs, ovr or None, write_path=out_p)
    print(json.dumps(ctx, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
