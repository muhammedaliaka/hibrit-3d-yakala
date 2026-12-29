"""Calibrates COLMAP sparse/0 and/or INRIA 3DGS .ply into real-world meters.

Supports:
  1. --floor-to-ceiling-m <H> : auto-estimates room vertical UP axis from camera poses,
                                measures robust p2..p98 sparse point height band, and scales
                                both cameras and 3DGS Gaussians (xyz * s, log_scale += log(s)).
  2. --known-span-m <D>       : scales robust p5..p95 dominant horizontal span to D meters.
  3. --scale-factor <S>       : applies explicit uniform multiplier S.

Zero heavy dependencies: uses pure NumPy for .ply and pycolmap only when --sparse-in is passed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _read_ply_vertices(path: Path) -> tuple[list[str], int, np.ndarray]:
    with open(path, "rb") as f:
        header_lines = []
        n_verts = 0
        while True:
            line = f.readline().decode("ascii")
            if not line:
                raise ValueError(f"PLY yarim kalmis, baslik bitmiyor: {path}")
            header_lines.append(line)
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
            elif line.strip() == "end_header":
                break
        prop_names = [
            ln.split()[2]
            for ln in header_lines
            if ln.startswith("property float ")
        ]
        if not prop_names or n_verts <= 0:
            raise ValueError(f"Gecersiz binary float 3DGS PLY: {path}")
        raw = np.frombuffer(f.read(), dtype="<f4")
        expected = n_verts * len(prop_names)
        if raw.size != expected:
            raise ValueError(f"PLY boyutu uyusmuyor: {raw.size} != {expected}")
        arr = raw.reshape(n_verts, len(prop_names)).copy()
    return prop_names, n_verts, arr


def _write_ply_vertices(path: Path, prop_names: list[str], arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {arr.shape[0]}\n"
        + "".join(f"property float {nm}\n" for nm in prop_names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.astype("<f4", copy=False).tobytes())


def estimate_up_from_rotations(cam_from_world_mats: np.ndarray) -> np.ndarray:
    """In OpenCV/COLMAP, camera +Y points down; so -Y in world space is approximate UP."""
    if len(cam_from_world_mats) == 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ups = np.array([-(M[:3, :3].T @ np.array([0.0, 1.0, 0.0])) for M in cam_from_world_mats], dtype=np.float64)
    mean_up = ups.mean(axis=0)
    norm = float(np.linalg.norm(mean_up))
    return mean_up / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def compute_scale_from_points(
    pts: np.ndarray,
    cam_mats: np.ndarray,
    floor_to_ceiling_m: float = 0.0,
    known_span_m: float = 0.0,
    scale_factor: float = 0.0,
) -> tuple[float, np.ndarray, float]:
    up = estimate_up_from_rotations(cam_mats)
    if scale_factor > 0:
        proj = pts @ up
        h_before = float(np.percentile(proj, 98) - np.percentile(proj, 2))
        return float(scale_factor), up, h_before
    if floor_to_ceiling_m > 0:
        proj = pts @ up
        h_before = float(np.percentile(proj, 98) - np.percentile(proj, 2))
        if h_before < 1e-5:
            raise ValueError("Yukseklik bandi cok kucuk; olcek hesaplanamadi.")
        return float(floor_to_ceiling_m / h_before), up, h_before
    if known_span_m > 0:
        # Remove UP component and measure largest horizontal spread (p5..p95)
        centered = pts - np.median(pts, axis=0)
        horiz = centered - np.outer(centered @ up, up)
        cov = np.cov(horiz.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, -1]
        proj_h = horiz @ axis
        span_before = float(np.percentile(proj_h, 95) - np.percentile(proj_h, 5))
        if span_before < 1e-5:
            raise ValueError("Yatay aciklik cok kucuk; olcek hesaplanamadi.")
        return float(known_span_m / span_before), up, span_before
    raise ValueError("--floor-to-ceiling-m, --known-span-m veya --scale-factor belirtilmeli.")


def rodrigues_align(src_vec: np.ndarray, dst_vec: np.ndarray) -> np.ndarray:
    """Compute minimal proper 3x3 rotation matrix R such that R @ src_vec == dst_vec."""
    a = src_vec / max(float(np.linalg.norm(src_vec)), 1e-12)
    b = dst_vec / max(float(np.linalg.norm(dst_vec)), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        # 180-degree flip around any orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s], dtype=np.float64)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s], dtype=np.float64)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s], dtype=np.float64)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_left_mul_wxyz(q_rot: np.ndarray, q_batch: np.ndarray) -> np.ndarray:
    """Left-multiply an (N, 4) array of [w,x,y,z] quaternions by a single unit [w,x,y,z] quaternion."""
    w0, x0, y0, z0 = q_rot
    w1, x1, y1, z1 = q_batch[:, 0], q_batch[:, 1], q_batch[:, 2], q_batch[:, 3]
    out = np.stack([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ], axis=1)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(norms, 1e-12)).astype(np.float32)


def ransac_floor_plane_y(xyz_yup: np.ndarray, iters: int = 240, tol: float = 0.04) -> tuple[float, float, int]:
    """Fit dominant horizontal floor plane in bottom 38% of Y-up points using vectorized RANSAC.
    Returns (floor_y_m, plane_rmse_cm, inlier_count)."""
    if len(xyz_yup) < 50:
        return float(np.percentile(xyz_yup[:, 1], 2)), 0.0, 0
    y_lo = float(np.percentile(xyz_yup[:, 1], 1))
    y_cut = float(np.percentile(xyz_yup[:, 1], 22))
    cand = xyz_yup[(xyz_yup[:, 1] >= y_lo) & (xyz_yup[:, 1] <= y_cut)]
    if len(cand) < 50:
        return float(np.percentile(xyz_yup[:, 1], 2)), 0.0, 0
    rng = np.random.default_rng(42)
    # Subsample candidate pool for blazing speed on 500k+ Gaussians
    if len(cand) > 8000:
        cand = cand[rng.choice(len(cand), 8000, replace=False)]
    best_inl = 0
    best_y = float(np.percentile(cand[:, 1], 8))
    ys = cand[:, 1]
    # Pure horizontal RANSAC plane hypotheses (fast & immune to tilted walls!)
    idxs = rng.integers(0, len(cand), size=iters)
    for ii in idxs:
        y0 = float(ys[ii])
        cnt = int(np.sum(np.abs(ys - y0) <= tol))
        if cnt > best_inl:
            best_inl = cnt
            best_y = y0
    inliers = ys[np.abs(ys - best_y) <= tol]
    if len(inliers) >= 20:
        floor_y = float(np.median(inliers))
        rmse_cm = float(np.sqrt(np.mean((inliers - floor_y) ** 2)) * 100.0)
        return floor_y, round(rmse_cm, 2), int(len(inliers))
    return best_y, 0.0, best_inl


def scale_ply(ply_in: Path, ply_out: Path, s: float, R: np.ndarray | None = None, shift: np.ndarray | None = None, ransac_floor: bool = False) -> dict:
    if s <= 0 or not math.isfinite(s):
        raise ValueError(f"Gecersiz olcek katsayisi: {s}")
    prop_names, n_verts, arr = _read_ply_vertices(ply_in)
    idx_map = {nm: i for i, nm in enumerate(prop_names)}
    ix = [idx_map["x"], idx_map["y"], idx_map["z"]]
    xyz = arr[:, ix].astype(np.float64) * s
    if R is not None:
        xyz = xyz @ R.T
        q_cols = [idx_map.get(k) for k in ("rot_0", "rot_1", "rot_2", "rot_3")]
        if all(c is not None for c in q_cols):
            q_batch = arr[:, q_cols].astype(np.float64)
            q_rot = rotmat_to_quat_wxyz(R)
            arr[:, q_cols] = quat_left_mul_wxyz(q_rot, q_batch)
        rest_cols = [idx_map[nm] for nm in prop_names if nm.startswith("f_rest_")]
        if rest_cols:
            from splat_render import rotate_sh_rest

            arr[:, rest_cols] = rotate_sh_rest(arr[:, rest_cols], R)
    if shift is not None:
        xyz = xyz + shift.reshape(1, 3)

    floor_info = None
    if ransac_floor and "opacity" in idx_map:
        op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx_map["opacity"]], -30.0, 30.0)))
        solid = xyz[op >= 0.35]
        if len(solid) >= 100:
            fy, rmse_cm, n_inl = ransac_floor_plane_y(solid)
            xyz[:, 1] -= fy
            floor_info = {"ransac_shift_y_m": round(-fy, 4), "plane_rmse_cm": rmse_cm, "inliers": n_inl, "floor_after_p2_m": round(float(np.percentile(solid[:, 1] - fy, 2)), 4)}

    arr[:, ix] = xyz.astype(np.float32)
    log_s = math.log(s)
    for sc in ("scale_0", "scale_1", "scale_2"):
        if sc in idx_map:
            arr[:, idx_map[sc]] += log_s
    _write_ply_vertices(ply_out, prop_names, arr)
    return {
        "vertices": n_verts,
        "ply_out": str(ply_out),
        "log_scale_shift": round(log_s, 6),
        "leveled": bool(R is not None),
        "ransac_floor": floor_info,
    }


def scale_colmap(sparse_in: Path, sparse_out: Path, s: float, R: np.ndarray | None = None, shift: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    import pycolmap as pc

    rec = pc.Reconstruction(str(sparse_in))
    rot = pc.Rotation3d(np.asarray(R, dtype=np.float64)) if R is not None else pc.Rotation3d()
    tr = np.asarray(shift, dtype=np.float64) if shift is not None else np.zeros(3, dtype=np.float64)
    rec.transform(pc.Sim3d(float(s), rot, tr))
    sparse_out.mkdir(parents=True, exist_ok=True)
    rec.write(str(sparse_out))
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    mats = np.array([
        (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
        for im in (rec.image(i) for i in rec.reg_image_ids())
    ], dtype=np.float64)
    return pts, mats


def main() -> None:
    ap = argparse.ArgumentParser(description="Scale COLMAP sparse/0 and/or 3DGS .ply into real meters")
    ap.add_argument("--sparse-in", type=Path, default=None)
    ap.add_argument("--sparse-out", type=Path, default=None)
    ap.add_argument("--ply-in", type=Path, default=None)
    ap.add_argument("--ply-out", type=Path, default=None)
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0)
    ap.add_argument("--known-span-m", type=float, default=0.0)
    ap.add_argument("--scale-factor", type=float, default=0.0)
    ap.add_argument("--level-gravity", action="store_true", help="Odayi yatay duzleme hizala ve tabani Y=0'a oturt")
    ap.add_argument("--yup", action="store_true", help="SuperSplat/PlayCanvas/Three.js Y-up yonu (up -> [0,+1,0], tavan +Y, taban Y=0)")
    ap.add_argument("--ransac-floor", action="store_true", help="Yogun PLY tabanini RANSAC ile Y=0.000m duzlemine milimetrik oturt")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    if args.sparse_in is None and args.ply_in is None:
        raise SystemExit("En az --sparse-in veya --ply-in verilmeli.")

    cam_mats = np.zeros((0, 3, 4), dtype=np.float64)
    if args.sparse_in is not None:
        import pycolmap as pc
        rec = pc.Reconstruction(str(args.sparse_in))
        pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
        cam_mats = np.array([
            (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
            for im in (rec.image(i) for i in rec.reg_image_ids())
        ], dtype=np.float64)
    else:
        prop_names, _, arr = _read_ply_vertices(args.ply_in)
        ix = [prop_names.index(a) for a in ("x", "y", "z")]
        pts = arr[:, ix].astype(np.float64)

    s, up, span_before = compute_scale_from_points(
        pts, cam_mats,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
        known_span_m=args.known_span_m,
        scale_factor=args.scale_factor,
    )

    R_lvl = None
    shift = None
    tilt_deg = 0.0
    if (args.level_gravity or args.yup) and len(cam_mats) > 0:
        target_up = np.array([0.0, 1.0, 0.0], dtype=np.float64) if args.yup else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(up, target_up))))))
        R_lvl = rodrigues_align(up, target_up)
        pts_lvl = (pts * s) @ R_lvl.T
        # Floor is at p2(Y) in Y-up (SuperSplat) and at p98(Y) in OpenCV Y-down!
        floor_y = float(np.percentile(pts_lvl[:, 1], 2)) if args.yup else float(np.percentile(pts_lvl[:, 1], 98))
        shift = np.array([
            -float(np.median(pts_lvl[:, 0])),
            -floor_y,
            -float(np.median(pts_lvl[:, 2])),
        ], dtype=np.float64)

    rep: dict = {
        "scale_factor": round(s, 6),
        "up_vec": [round(float(x), 4) for x in up],
        "tilt_corrected_deg": round(tilt_deg, 2),
        "leveled": bool(R_lvl is not None),
        "yup": bool(args.yup),
        "span_before": round(span_before, 4),
        "floor_to_ceiling_m": args.floor_to_ceiling_m or None,
        "known_span_m": args.known_span_m or None,
    }
    if args.sparse_in is not None:
        sout = args.sparse_out or (args.sparse_in.parent / f"{args.sparse_in.name}_metric")
        scale_colmap(args.sparse_in, sout, s, R_lvl, shift)
        rep["sparse_out"] = str(sout)
    if args.ply_in is not None:
        pout = args.ply_out or args.ply_in.with_name(f"{args.ply_in.stem}_METRIK.ply")
        rep["ply"] = scale_ply(args.ply_in, pout, s, R_lvl, shift, ransac_floor=(args.ransac_floor and args.yup))

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
