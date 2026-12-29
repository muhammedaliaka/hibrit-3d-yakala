"""Multi-View Consistency Verifier & Safe Alpha-Blender (Post-COLMAP / Pre-3DGS).

Uses real COLMAP 3D sparse point tracks (covisible projections across >= 3 frames) to measure
whether an enhancement / deblur / SR pass improves or breaks cross-view photometric consistency!
If an enhanced frame diverges from neighboring views at shared 3D landmarks, it can optionally
be gently alpha-blended back toward the original frame so 3DGS never learns double-edge ghosts.

Usage:
  python enhancers/multiview_check.py --sparse <sparse/0> --before <raw_imgs> --after <enh_imgs>
  python enhancers/multiview_check.py --sparse <sparse/0> --before <raw_imgs> --after <enh_imgs> --blend-out <safe_imgs>
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc


def _sample_patch(gray: np.ndarray, gmag: np.ndarray, x: float, y: float, r: int = 1) -> tuple[float, float] | None:
    h, w = gray.shape
    ix, iy = int(round(x)), int(round(y))
    if ix - r < 0 or iy - r < 0 or ix + r >= w or iy + r >= h:
        return None
    luma = float(np.mean(gray[iy - r : iy + r + 1, ix - r : ix + r + 1]))
    grad = float(np.mean(gmag[iy - r : iy + r + 1, ix - r : ix + r + 1]))
    return luma, grad


def _load_gray_and_grad(img_dir: Path, name: str, cache: dict[str, tuple[np.ndarray, np.ndarray, int, int]]) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    if name in cache:
        return cache[name]
    p = img_dir / name
    if not p.is_file():
        return None
    bgr = cv2.imread(str(p))
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    h, w = gray.shape
    cache[name] = (gray, gmag, w, h)
    return cache[name]


def evaluate_tracks(
    rec: pc.Reconstruction,
    img_dir: Path,
    max_points: int = 1200,
    max_err_px: float = 1.5,
) -> tuple[dict[str, float], dict[str, list[float]], dict[str, list[float]]]:
    """Compute cross-view photometric & gradient inconsistency across shared COLMAP 3D tracks."""
    pids = [
        pid
        for pid, p3d in rec.points3D.items()
        if p3d.error <= max_err_px and p3d.track.length() >= 3
    ]
    if not pids:
        raise RuntimeError("Cok-acili kontrol icin yeterli 3D track (>=3 kare, err<=1.5px) bulunamadi.")
    if len(pids) > max_points:
        step = np.linspace(0, len(pids) - 1, max_points, dtype=int)
        pids = [pids[i] for i in step]

    cache: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {}
    luma_stds_pct: list[float] = []
    grad_cvs: list[float] = []
    per_frame_devs: dict[str, list[float]] = {}
    per_frame_gdevs: dict[str, list[float]] = {}

    for pid in pids:
        p3d = rec.point3D(pid)
        obs_l: list[tuple[str, float]] = []
        obs_g: list[tuple[str, float]] = []
        for el in p3d.track.elements:
            im = rec.image(el.image_id)
            cam = rec.camera(im.camera_id)
            loaded = _load_gray_and_grad(img_dir, im.name, cache)
            if loaded is None:
                continue
            gray, gmag, w, h = loaded
            p2d = im.point2D(el.point2D_idx)
            sx, sy = w / cam.width, h / cam.height
            samp = _sample_patch(gray, gmag, float(p2d.xy[0]) * sx, float(p2d.xy[1]) * sy, r=1)
            if samp is None:
                continue
            obs_l.append((im.name, samp[0]))
            obs_g.append((im.name, samp[1]))

        if len(obs_l) < 3:
            continue
        vals_l = np.array([v for _, v in obs_l], dtype=np.float32)
        med_l = float(np.median(vals_l))
        denom_l = max(med_l, 25.0)
        luma_stds_pct.append(float(np.std(vals_l) / denom_l * 100.0))

        vals_g = np.array([v for _, v in obs_g], dtype=np.float32)
        med_g = float(np.median(vals_g))
        if med_g > 8.0:
            grad_cvs.append(float(np.std(vals_g) / med_g * 100.0))
            for nm, vg in obs_g:
                per_frame_gdevs.setdefault(nm, []).append(abs(vg - med_g) / med_g * 100.0)

        for nm, vl in obs_l:
            per_frame_devs.setdefault(nm, []).append(abs(vl - med_l) / denom_l * 100.0)

    if not luma_stds_pct:
        raise RuntimeError("Gorseller ve COLMAP track'leri eslesmedi.")

    stats = {
        "sampled_tracks": len(luma_stds_pct),
        "median_luma_flicker_pct": round(float(np.median(luma_stds_pct)), 3),
        "p90_luma_flicker_pct": round(float(np.percentile(luma_stds_pct, 90)), 3),
        "median_grad_cv_pct": round(float(np.median(grad_cvs)), 3) if grad_cvs else 0.0,
    }
    return stats, per_frame_devs, per_frame_gdevs


def check_multiview_consistency(
    sparse_dir: Path,
    before_dir: Path,
    after_dir: Path,
    blend_out: Path | None = None,
    max_points: int = 1200,
    frame_delta_limit_pct: float = 2.0,
) -> dict:
    rec = pc.Reconstruction(str(sparse_dir))
    bef_stats, bef_devs, bef_gdevs = evaluate_tracks(rec, before_dir, max_points=max_points)
    aft_stats, aft_devs, aft_gdevs = evaluate_tracks(rec, after_dir, max_points=max_points)

    flagged: dict[str, float] = {}
    for nm, a_list in aft_devs.items():
        b_list = bef_devs.get(nm)
        if not b_list:
            continue
        delta_l = float(np.median(a_list)) - float(np.median(b_list))
        bg = bef_gdevs.get(nm)
        ag = aft_gdevs.get(nm)
        # Detect ringing/double-edge sharpening artifacts even when brightness didn't shift!
        delta_g = (float(np.median(ag)) - float(np.median(bg))) if (bg and ag) else 0.0
        eff_delta = max(delta_l, delta_g * 0.35)
        if eff_delta > frame_delta_limit_pct:
            flagged[nm] = round(eff_delta, 3)

    blended_count = 0
    if blend_out is not None:
        blend_out.mkdir(parents=True, exist_ok=True)
        for p_aft in sorted(after_dir.iterdir()):
            if p_aft.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            dst = blend_out / p_aft.name
            if p_aft.name in flagged and (before_dir / p_aft.name).is_file():
                # Gentle fallback alpha based on divergence excess (never exceeds 70% revert)
                excess = flagged[p_aft.name] - frame_delta_limit_pct
                alpha_orig = float(np.clip(0.25 + 0.10 * excess, 0.25, 0.70))
                im_b = cv2.imread(str(before_dir / p_aft.name))
                im_a = cv2.imread(str(p_aft))
                if im_b is not None and im_a is not None:
                    if im_b.shape[:2] != im_a.shape[:2]:
                        im_b = cv2.resize(im_b, (im_a.shape[1], im_a.shape[0]), interpolation=cv2.INTER_CUBIC)
                    bl = cv2.addWeighted(im_b, alpha_orig, im_a, 1.0 - alpha_orig, 0.0)
                    cv2.imwrite(str(dst), bl, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    blended_count += 1
                    continue
            shutil.copy2(p_aft, dst)

    delta_flicker = round(aft_stats["median_luma_flicker_pct"] - bef_stats["median_luma_flicker_pct"], 3)
    delta_grad = round(aft_stats["median_grad_cv_pct"] - bef_stats["median_grad_cv_pct"], 3)
    return {
        "before": bef_stats,
        "after": aft_stats,
        "delta_luma_flicker_pct": delta_flicker,
        "delta_grad_cv_pct": delta_grad,
        "flagged_frames": flagged,
        "flagged_count": len(flagged),
        "blended_count": blended_count,
        "consistent_pass": delta_flicker <= 2.0 and delta_grad <= 8.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-view consistency verifier using COLMAP sparse 3D tracks")
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--blend-out", type=Path, default=None)
    ap.add_argument("--max-points", type=int, default=1200)
    ap.add_argument("--delta-limit", type=float, default=2.0)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    rep = check_multiview_consistency(
        args.sparse, args.before, args.after, args.blend_out, args.max_points, args.delta_limit
    )
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
