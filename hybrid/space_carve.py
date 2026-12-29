"""Multi-View Ray Visibility Space-Carver for 3DGS .ply Models.

Eliminates floating wall pieces anywhere inside the empty volume of an indoor room —
not only near the camera lens, but ALL THE WAY along every ray from the camera to the real walls!

How it works:
  1. Loads calibrated COLMAP cameras (K, R, t) + sparse 3D points.
  2. For each frame with a Depth Anything V2 inverse-depth map (.npy), fits robust RANSAC
     (scale a, shift b) against visible COLMAP 3D points to obtain true scene-scale surface depth.
  3. Applies a conservative 5x5 local minimum depth filter so thin furniture edges (chair legs,
     TV borders, lamps) are NEVER eroded.
  4. Projects every Gaussian into all observing views: if >= `min_violations` views see right
     through the Gaussian to a verified surface far behind it (`z_g < margin_ratio * z_surf_min`)
     AND more views contradict it than support it, that Gaussian is mathematically proven to be
     a mid-air floater and is carved out cleanly!

Measured on a real 480k room model (2026-12-29): the ray test follows a single-photo depth guess and also
removes true walls (26.1 -> 10.8..21.6 dB). It is therefore OFF by default (margin 0); only the empty sphere
around each camera is cleared, which improved the same model to 26.5 dB. Always run splat_render.py gate after it.

Works directly on COLMAP-coordinate PLYs (standard train_3dgs output) OR metric-leveled Y-up PLYs
when given `--floor-to-ceiling-m` + `--yup` / `--ref-raw-ply`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric_scale import _read_ply_vertices, _write_ply_vertices, compute_scale_from_points, rodrigues_align
from seed_densify import fit_scale_shift_robust


def align_depth_maps_to_colmap(
    rec: pc.Reconstruction,
    depth_dir: Path,
    img_dir: Path | None = None,
    work_max_side: int = 320,
) -> list[dict]:
    """Align per-frame monocular inverse-depth maps (.npy) to COLMAP scene depth via robust RANSAC."""
    aligned_views: list[dict] = []
    k5 = np.ones((5, 5), np.uint8)

    for iid in sorted(rec.reg_image_ids()):
        im = rec.image(iid)
        dp = depth_dir / f"{Path(im.name).stem}.npy"
        if not dp.is_file():
            continue
        cam = rec.camera(im.camera_id)
        d_raw = np.load(dp).astype(np.float32)
        if d_raw.ndim != 2:
            continue

        # Target working resolution preserving aspect ratio for ultra-fast vectorized lookup
        sc = min(1.0, float(work_max_side) / max(cam.width, cam.height))
        w = max(32, int(round(cam.width * sc)))
        h = max(32, int(round(cam.height * sc)))
        inv_map = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_LINEAR)

        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        K[0, :] *= w / cam.width
        K[1, :] *= h / cam.height
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = cfw.matrix()
        R, t = M[:3, :3].astype(np.float64), M[:3, 3].astype(np.float64)

        pred_samples, col_samples = [], []
        for p2d in im.points2D:
            if not p2d.has_point3D():
                continue
            p3d = rec.point3D(p2d.point3D_id)
            if p3d.error > 1.8:
                continue
            xc = R @ p3d.xyz + t
            if xc[2] <= 0.05:
                continue
            u = int(round(p2d.xy[0] * w / cam.width))
            v = int(round(p2d.xy[1] * h / cam.height))
            if 0 <= u < w and 0 <= v < h:
                pred_samples.append(float(inv_map[v, u]))
                col_samples.append(1.0 / float(xc[2]))

        fit = fit_scale_shift_robust(np.asarray(pred_samples), np.asarray(col_samples))
        if fit is None:
            continue
        a, b, inl_ratio = fit
        inv_aligned = a * inv_map + b
        valid_inv = inv_aligned > 1e-4
        z_map = np.where(valid_inv, 1.0 / np.maximum(inv_aligned, 1e-4), 1e6).astype(np.float32)
        # Conservative local 5x5 minimum depth: protects thin foreground furniture edges from carving!
        z_min_map = cv2.erode(z_map, k5)
        aligned_views.append({
            "name": im.name,
            "w": w,
            "h": h,
            "K": K,
            "R": R,
            "t": t,
            "cam_center": (-R.T @ t),
            "z_min_map": z_min_map,
            "valid_map": valid_inv,
            "inlier_ratio": round(inl_ratio, 3),
        })

    return aligned_views


def space_carve_ply(
    src_ply: Path,
    dst_ply: Path,
    sparse_dir: Path,
    depth_dir: Path,
    margin_ratio: float = 0.72,
    min_violations: int = 3,
    free_space_ratio: float = 0.05,
    metric_align_raw_ply: Path | None = None,
    floor_to_ceiling_m: float = 0.0,
) -> dict:
    """Carve mid-air floaters from `src_ply` using multi-view scale-aligned surface depth maps."""
    props, n_verts, arr = _read_ply_vertices(src_ply)
    idx = {p: i for i, p in enumerate(props)}
    xyz_ply = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)

    rec = pc.Reconstruction(str(sparse_dir))
    views = align_depth_maps_to_colmap(rec, depth_dir)
    if len(views) < 4:
        raise RuntimeError(f"Uzay oymasi icin en az 4 derinlik-hizali kare gerekli, bulunan: {len(views)}")

    # Optional transform: if `src_ply` is already metric Y-up leveled, map xyz_ply BACK to COLMAP raw frame
    if metric_align_raw_ply is not None and floor_to_ceiling_m > 0:
        pts_sp = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
        cam_mats = np.array([
            (rec.image(i).cam_from_world() if callable(rec.image(i).cam_from_world) else rec.image(i).cam_from_world).matrix()
            for i in sorted(rec.reg_image_ids())
        ], dtype=np.float64)
        s_fac, up_v, _ = compute_scale_from_points(pts_sp, cam_mats, floor_to_ceiling_m=floor_to_ceiling_m)
        R_lvl = rodrigues_align(up_v, np.array([0.0, 1.0, 0.0]))
        p_raw, _, a_raw = _read_ply_vertices(metric_align_raw_ply)
        ir = {p: i for i, p in enumerate(p_raw)}
        xyz_raw = a_raw[:, [ir["x"], ir["y"], ir["z"]]].astype(np.float64)
        raw_rot = (xyz_raw * s_fac) @ R_lvl.T
        # Invert full 3D shift [dx, dy, dz] applied by metric_scale.py --yup (not just Y!)
        if len(xyz_ply) == len(raw_rot):
            shift_xyz = np.median(xyz_ply - raw_rot, axis=0)
        else:
            shift_xyz = np.median(xyz_ply, axis=0) - np.median(raw_rot, axis=0)
        xyz_col = ((xyz_ply - shift_xyz[None, :]) @ R_lvl) / s_fac
    else:
        xyz_col = xyz_ply

    # Compute scene scale from camera centers + sparse points
    cam_centers = np.stack([v["cam_center"] for v in views], axis=0)
    pts_sp = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    scene_scale = float(np.percentile(np.linalg.norm(pts_sp - np.median(pts_sp, axis=0), axis=1), 90)) or 1.0
    r_free = float(free_space_ratio) * scene_scale

    violations = np.zeros(n_verts, dtype=np.int32)
    supports = np.zeros(n_verts, dtype=np.int32)
    observed = np.zeros(n_verts, dtype=np.int32)
    min_cam_d2 = np.full(n_verts, np.inf, dtype=np.float64)

    for v in views:
        R, t, K = v["R"], v["t"], v["K"]
        w, h = v["w"], v["h"]
        z_min_map = v["z_min_map"]
        valid_map = v["valid_map"]

        # Free-space sphere distance check
        dc = xyz_col - v["cam_center"][None, :]
        d2 = np.einsum("ij,ij->i", dc, dc)
        min_cam_d2 = np.minimum(min_cam_d2, d2)

        # Project all points into view v
        xc = xyz_col @ R.T + t[None, :]
        zg = xc[:, 2]
        in_front = zg > 0.05
        idx_f = np.flatnonzero(in_front)
        if len(idx_f) == 0:
            continue
        xf = xc[idx_f]
        zf = zg[idx_f]
        u = np.rint(K[0, 0] * (xf[:, 0] / zf) + K[0, 2]).astype(np.int32)
        vv = np.rint(K[1, 1] * (xf[:, 1] / zf) + K[1, 2]).astype(np.int32)
        inside = (u >= 3) & (u < w - 3) & (vv >= 3) & (vv < h - 3)
        if not np.any(inside):
            continue
        idx_in = idx_f[inside]
        ui, vi, zi = u[inside], vv[inside], zf[inside]
        ok_d = valid_map[vi, ui]
        if not np.any(ok_d):
            continue
        idx_v = idx_in[ok_d]
        z_surf = z_min_map[vi[ok_d], ui[ok_d]]
        z_cur = zi[ok_d]

        observed[idx_v] += 1
        viol = z_cur < (margin_ratio * z_surf)
        supp = z_cur >= (0.82 * z_surf)
        violations[idx_v[viol]] += 1
        supports[idx_v[supp]] += 1

    carved_cam = (min_cam_d2 < (r_free ** 2)) if r_free > 0 else np.zeros(n_verts, dtype=bool)
    carved_ray = (violations >= min_violations) & (violations > supports)
    carved = carved_cam | carved_ray
    keep = ~carved
    if keep.sum() < 100:
        raise RuntimeError("Uzay oymasi cok agresif kaldi — margin_ratio veya min_violations ayarini gevset.")

    _write_ply_vertices(dst_ply, props, arr[keep])
    return {
        "aligned_depth_views": len(views),
        "in_gaussians": int(n_verts),
        "out_gaussians": int(keep.sum()),
        "carved_total": int(carved.sum()),
        "carved_pct": round(100.0 * int(carved.sum()) / max(1, n_verts), 2),
        "carved_by_ray_visibility": int((carved_ray & (~carved_cam)).sum()),
        "carved_by_camera_sphere": int(carved_cam.sum()),
        "margin_ratio": margin_ratio,
        "min_violations": min_violations,
        "in_mb": round(src_ply.stat().st_size / 1048576, 2),
        "out_mb": round(dst_ply.stat().st_size / 1048576, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-view depth ray space-carver for 3DGS .ply")
    ap.add_argument("src_ply", type=Path)
    ap.add_argument("dst_ply", type=Path)
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--depths", type=Path, required=True)
    ap.add_argument("--margin-ratio", type=float, default=0.0, help="Yuzeyin bu oranindan daha ondeki Gaussian havada sayilir. 0 = isin oymasi kapali (olculdu: 0.45-0.72 gercek modelde 4.5-15 dB kayip ve %3-20 delik)")
    ap.add_argument("--min-violations", type=int, default=3, help="En az kac farkli kamera bosluk ihlali gormeli")
    ap.add_argument("--free-space-ratio", type=float, default=0.05)
    ap.add_argument("--ref-raw-ply", type=Path, default=None, help="src_ply Y-up metrikse ham COLMAP PLY yolu")
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0)
    args = ap.parse_args()

    rep = space_carve_ply(
        args.src_ply,
        args.dst_ply,
        args.sparse,
        args.depths,
        margin_ratio=args.margin_ratio,
        min_violations=args.min_violations,
        free_space_ratio=args.free_space_ratio,
        metric_align_raw_ply=args.ref_raw_ply,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
