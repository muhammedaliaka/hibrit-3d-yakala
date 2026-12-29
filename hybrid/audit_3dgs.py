"""Permanent 3DGS Room-Interior Floater & Geometry Cleanliness Auditor.

Quantifies whether a trained 3DGS .ply has real solid walls with clean empty room air OR
suffers from floating wall pieces, near-camera blobs, detached islands, and needle spikes.

Metrics produced:
  - air_cleanliness_score (0..100): composite grade (100 = zero floaters/islands/needles)
  - near_camera_floaters (< 0.45 m or < 0.055 * scene_scale from any camera center)
  - detached_islands (10 cm voxel 26-connected components outside the main room shell)
  - needles_gt35_pct (longest / middle axis > 35; thin flat wall disks are not needles)
  - photo match and wall holes seen from the real cameras (--data). Without it the score only says
    "no floaters", NOT "good model": a wall that was deleted by mistake also has no floaters.
  - optional orthographic X-Z (chest height) + X-Y cross-section proof image (--preview)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric_scale import _read_ply_vertices
from prune_ply import _connected_component_keep_mask


def audit_ply(
    ply_path: Path,
    cam_centers: np.ndarray | None = None,
    free_space_radius: float = 0.0,
    preview_path: Path | None = None,
    render_eval: dict | None = None,
) -> dict:
    props, n_verts, arr = _read_ply_vertices(ply_path)
    idx = {p: i for i, p in enumerate(props)}
    xyz = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)
    op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]].astype(np.float64), -25, 25)))
    sc = np.exp(np.clip(arr[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]].astype(np.float64), -15, 8))
    max_sc = sc.max(axis=1)
    aniso = max_sc / np.maximum(np.median(sc, axis=1), 1e-7)

    solid = np.all(np.isfinite(xyz), axis=1) & (op >= 0.15)
    xyz_s = xyz[solid]
    if len(xyz_s) < 50:
        raise RuntimeError(f"Gecerli kati Gaussian sayisi cok az: {len(xyz_s)}")

    med = np.median(xyz_s, axis=0)
    span = float(np.percentile(np.linalg.norm(xyz_s - med, axis=1), 90)) or 1.0
    vox = max(1e-3, span * 0.045)
    _, isl_info = _connected_component_keep_mask(xyz_s, voxel_size=vox)

    needles_35 = int((aniso[solid] > 35.0).sum())
    needles_pct = round(100.0 * needles_35 / len(xyz_s), 2)
    haze_cnt = int(((op >= 0.05) & (op < 0.15)).sum())

    near_cam = None
    near_cam_pct = 0.0
    if cam_centers is not None and len(cam_centers) > 0:
        r_chk = free_space_radius if free_space_radius > 0 else span * 0.16
        min_d2 = np.full(len(xyz_s), np.inf, dtype=np.float64)
        for c in np.asarray(cam_centers, dtype=np.float64):
            dc = xyz_s - c[None, :]
            min_d2 = np.minimum(min_d2, np.einsum("ij,ij->i", dc, dc))
        near_cam = int((min_d2 < (r_chk ** 2)).sum())
        near_cam_pct = round(100.0 * near_cam / len(xyz_s), 2)

    isl_pct = round(100.0 * isl_info["island_gaussians_removed"] / len(xyz_s), 2)
    # Honest penalty score: 100 - near-camera floaters (heavy) - detached islands - needles
    score = 100.0 - min(45.0, near_cam_pct * 8.0) - min(25.0, isl_pct * 4.0) - min(30.0, needles_pct * 0.8)
    score = round(max(0.0, min(100.0, score)), 1)
    fidelity = None
    if render_eval is not None:
        # 28 dB and no holes = 100; 16 dB or 20% holes = 0. The final grade is the weaker of the two.
        fidelity = min((render_eval["psnr_db"] - 16.0) / 12.0, 1.0 - render_eval["hole_pct"] / 20.0)
        fidelity = round(100.0 * max(0.0, min(1.0, fidelity)), 1)

    if preview_path is not None:
        import cv2
        dc = arr[solid][:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]].astype(np.float64)
        rgb = np.clip(0.5 + 0.28209479177387814 * dc, 0.0, 1.0)
        W = 480
        lim_r = span * 1.45

        def _proj(ax0: int, ax1: int, mask: np.ndarray, title: str):
            im = np.full((W, W, 3), 14, dtype=np.uint8)
            p_sub, c_sub = xyz_s[mask], rgb[mask]
            c0, c1 = float(med[ax0]), float(med[ax1])
            u = ((p_sub[:, ax0] - (c0 - lim_r)) / (2 * lim_r) * (W - 1)).astype(np.int32)
            v = ((1.0 - (p_sub[:, ax1] - (c1 - lim_r)) / (2 * lim_r)) * (W - 1)).astype(np.int32)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < W)
            im[v[ok], u[ok]] = (c_sub[ok][:, ::-1] * 255.0).clip(0, 255).astype(np.uint8)
            if cam_centers is not None and len(cam_centers):
                cc = np.asarray(cam_centers, dtype=np.float64)
                cu = ((cc[:, ax0] - (c0 - lim_r)) / (2 * lim_r) * (W - 1)).astype(np.int32)
                cv_ = ((1.0 - (cc[:, ax1] - (c1 - lim_r)) / (2 * lim_r)) * (W - 1)).astype(np.int32)
                for x_, y_ in zip(cu, cv_):
                    if 0 <= x_ < W and 0 <= y_ < W:
                        cv2.circle(im, (int(x_), int(y_)), 3, (255, 230, 0), -1)
            cv2.rectangle(im, (0, 0), (W, 30), (10, 14, 22), -1)
            cv2.putText(im, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 240, 255), 1, cv2.LINE_AA)
            return im

        y_lo, y_hi = float(np.percentile(xyz_s[:, 1], 30)), float(np.percentile(xyz_s[:, 1], 78))
        mid_m = (xyz_s[:, 1] >= y_lo) & (xyz_s[:, 1] <= y_hi)
        p_top = _proj(0, 2, mid_m, f"KUS BAKISI (ORTA HAVA) | Skor: {score}/100")
        p_side = _proj(0, 1, np.ones(len(xyz_s), dtype=bool), f"YAN KESIT X-Y | Ada:{isl_info['islands_removed']} Igne:{needles_pct}%")
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), np.hstack([p_top, p_side]))

    return {
        "ply": str(ply_path),
        "total_gaussians": int(n_verts),
        "solid_gaussians": int(len(xyz_s)),
        "size_mb": round(ply_path.stat().st_size / 1048576, 2),
        "air_cleanliness_score": score,
        "photo_fidelity_score": fidelity,
        "overall_score": score if fidelity is None else min(score, fidelity),
        "render_eval": render_eval,
        "opacity_p50": round(float(np.median(op)), 3),
        "solid_pct": round(100.0 * float((op >= 0.5).mean()), 1),
        "near_camera_floaters": near_cam,
        "near_camera_pct": near_cam_pct,
        "detached_islands": int(isl_info["islands_removed"]),
        "detached_gaussians": int(isl_info["island_gaussians_removed"]),
        "detached_pct": isl_pct,
        "needles_gt35": needles_35,
        "needles_gt35_pct": needles_pct,
        "semi_transparent_haze": haze_cnt,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit 3DGS .ply interior air cleanliness & floater count")
    ap.add_argument("ply", type=Path)
    ap.add_argument("--sparse", type=Path, default=None, help="Ayni koordinattaki COLMAP sparse/0")
    ap.add_argument("--free-space-radius", type=float, default=0.0)
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None, help="images/ + sparse/0: gercek kameralardan foto uyumu ve delik olcumu")
    args = ap.parse_args()

    cam_c = None
    if args.sparse is not None:
        import pycolmap as pc
        rec = pc.Reconstruction(str(args.sparse))
        cam_c = np.array([rec.image(i).projection_center() for i in sorted(rec.reg_image_ids())], dtype=np.float64)

    r_ev = None
    if args.data is not None:
        from splat_render import evaluate, load_splat, load_views

        r_ev = evaluate(load_splat(args.ply), load_views(args.data))
    rep = audit_ply(args.ply, cam_centers=cam_c, free_space_radius=args.free_space_radius, preview_path=args.preview, render_eval=r_ev)
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
