"""Scale-Aligned Dense Seed Cloud Generator (COLMAP sparse/0 + Depth Anything V2 priors).

Fills featureless flat white walls and ceilings BEFORE 3DGS training by robustly fitting
(scale, shift) between each frame's monocular inverse-depth `.npy` prior and the real
COLMAP sparse 3D points visible in that frame (Huber/median-residual RANSAC!).

Then back-projects evenly spaced pixels into the world coordinate frame, merges into a
voxel-deduplicated colored seed cloud (`dense_seeds.ply` + updated report).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc


def fit_scale_shift_robust(inv_pred: np.ndarray, inv_colmap: np.ndarray) -> tuple[float, float, float] | None:
    """Robustly fit inv_colmap ≈ a * inv_pred + b using median-based RANSAC (handles outliers cleanly)."""
    if len(inv_pred) < 15:
        return None
    rng = np.random.default_rng(7)
    best_inliers = 0
    best_ab = None
    mad = float(np.median(np.abs(inv_colmap - np.median(inv_colmap))))
    tol = max(1e-3, mad * 0.35)
    for _ in range(80):
        i, j = rng.choice(len(inv_pred), 2, replace=False)
        dx = float(inv_pred[j] - inv_pred[i])
        if abs(dx) < 1e-4:
            continue
        a = float(inv_colmap[j] - inv_colmap[i]) / dx
        if a <= 0:
            continue
        b = float(inv_colmap[i] - a * inv_pred[i])
        inl = int(np.sum(np.abs(a * inv_pred + b - inv_colmap) <= tol))
        if inl > best_inliers:
            best_inliers = inl
            best_ab = (a, b)
    if best_ab is None or best_inliers < max(10, int(0.35 * len(inv_pred))):
        return None
    a0, b0 = best_ab
    mask = np.abs(a0 * inv_pred + b0 - inv_colmap) <= tol
    A = np.stack([inv_pred[mask], np.ones(mask.sum())], axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, inv_colmap[mask], rcond=None)
    a, b = float(sol[0]), float(sol[1])
    if a <= 0 or not np.isfinite(a) or not np.isfinite(b):
        return None
    return a, b, float(mask.mean())


def write_colored_ply(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    rec = np.empty(
        len(xyz),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")],
    )
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def generate_dense_seeds(
    sparse_dir: Path,
    img_dir: Path,
    depth_dir: Path,
    out_ply: Path,
    stride: int = 16,
    max_points: int = 80_000,
    mask_dir: Path | None = None,
) -> dict:
    rec = pc.Reconstruction(str(sparse_dir))
    all_xyz = []
    all_rgb = []
    aligned_views = 0

    for iid in sorted(rec.reg_image_ids()):
        im = rec.image(iid)
        dp = depth_dir / f"{Path(im.name).stem}.npy"
        ip = img_dir / im.name
        if not dp.is_file() or not ip.is_file():
            continue
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        d_raw = np.load(dp).astype(np.float32)
        inv_map = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_LINEAR)

        cam = rec.camera(im.camera_id)
        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        K[0, :] *= w / cam.width
        K[1, :] *= h / cam.height
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = cfw.matrix()
        R, t = M[:3, :3], M[:3, 3]

        # Collect COLMAP sparse points seen by this frame
        pred_samples, col_samples = [], []
        for p2d in im.points2D:
            if not p2d.has_point3D():
                continue
            p3d = rec.point3D(p2d.point3D_id)
            if p3d.error > 1.8:
                continue
            xc = R @ p3d.xyz + t
            if xc[2] <= 0.1:
                continue
            u = int(round(p2d.xy[0] * w / cam.width))
            v = int(round(p2d.xy[1] * h / cam.height))
            if 0 <= u < w and 0 <= v < h:
                pred_samples.append(float(inv_map[v, u]))
                col_samples.append(1.0 / float(xc[2]))

        fit = fit_scale_shift_robust(np.asarray(pred_samples), np.asarray(col_samples))
        if fit is None:
            continue
        a, b, _ = fit
        aligned_views += 1

        # Optional finger/arm mask filter
        m_valid = np.ones((h, w), dtype=bool)
        if mask_dir is not None:
            mp = mask_dir / f"{Path(im.name).stem}.png"
            if mp.is_file():
                m_raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m_raw is not None:
                    m_valid = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST) > 127

        ys, xs = np.mgrid[stride // 2 : h : stride, stride // 2 : w : stride]
        inv_s = a * inv_map[ys, xs] + b
        ok = (inv_s > 0.05) & (inv_s < 5.0) & m_valid[ys, xs]
        xs, ys, inv_s = xs[ok], ys[ok], inv_s[ok]
        if len(xs) == 0:
            continue
        z_c = 1.0 / inv_s
        x_c = (xs - K[0, 2]) * z_c / K[0, 0]
        y_c = (ys - K[1, 2]) * z_c / K[1, 1]
        pts_c = np.stack([x_c, y_c, z_c], axis=1)
        pts_w = (pts_c - t[None, :]) @ R  # R^T (pts_c - t)
        rgb = cv2.cvtColor(bgr[ys, xs][None], cv2.COLOR_BGR2RGB)[0]
        all_xyz.append(pts_w.astype(np.float32))
        all_rgb.append(rgb.astype(np.uint8))

    if not all_xyz:
        raise RuntimeError("Hicbir karede COLMAP + derinlik eslesmesi kurulamadi.")

    xyz = np.concatenate(all_xyz, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)

    # Spatial voxel deduplication (~1% of robust scene span)
    span = float(np.percentile(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1), 90)) or 1.0
    vox = max(1e-4, span * 0.012)
    keys = np.floor(xyz / vox).astype(np.int64)
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    xyz, rgb = xyz[uniq_idx], rgb[uniq_idx]
    if len(xyz) > max_points:
        pick = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[pick], rgb[pick]

    write_colored_ply(out_ply, xyz, rgb)
    return {
        "aligned_views": aligned_views,
        "dense_seed_points": int(len(xyz)),
        "voxel_size": round(vox, 5),
        "out_ply": str(out_ply),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate scale-aligned dense seed cloud from Depth Anything V2 + COLMAP")
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--depths", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--max-points", type=int, default=80_000)
    ap.add_argument("--masks", type=Path, default=None)
    args = ap.parse_args()
    rep = generate_dense_seeds(args.sparse, args.images, args.depths, args.out, args.stride, args.max_points, args.masks)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
