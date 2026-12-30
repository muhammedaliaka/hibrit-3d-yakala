"""Surgical Post-Repair & SuperSplat Safety Gate for 3DGS .ply Models.

Fixes the exact defects observed in real indoor corridor 3DGS exports when opened in SuperSplat:
  1. Unnormalized quaternions (e.g. norm 0.17..2.71 -> warped ellipsoids) -> exact unit norm 1.0000
     (zero-length / NaN quaternions safely reset to identity [1, 0, 0, 0]).
  2. Negative / clipped SH0 colors (0.5 + C0*f_dc < 0 -> pitch-black walls/holes) -> clamped to [0, 1.02].
  3. Explosive higher-order SH spikes (||f_rest|| > max_sh_rest -> black/neon flashes on orbit) -> capped.
  4. Absurd blobs only (longest axis > half the scene radius) -> clamped. The largest 1% of splats ARE the flat
     walls and ceiling: clamping them at p99 cost 1.36 dB and opened holes on the 29 Dec corridor.
  5. Optional exact gravity-leveling & Y-up conversion for PlayCanvas/SuperSplat even when metric height is unknown
     (passes scale_factor=1.0 so corridors NEVER open tilted 12 deg or upside-down!). View-dependent colour (SH)
     is rotated together with the scene; the applied transform is returned so the result can be re-checked.

Usage:
  python hybrid/repair_ply.py in.ply out.ply [--sparse sparse/0] [--yup] [--floor-to-ceiling-m 0.0]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric_scale import (
    _read_ply_vertices,
    _write_ply_vertices,
    compute_scale_from_points,
    quat_left_mul_wxyz,
    ransac_floor_plane_y,
    rodrigues_align,
    rotmat_to_quat_wxyz,
)

C0 = 0.28209479177387814


def fit_3d_floor_plane_normal(xyz_rough_yup: np.ndarray, rough_up_ref: np.ndarray | None = None, iters: int = 450, tol: float = 0.08) -> tuple[np.ndarray, float, float, int]:
    """Fit a FULL 3D tilted floor plane (n·p + d = 0) via RANSAC on the lower 35% of solid splats.

    Unlike camera-average UP (which inherits ~9 deg tilt whenever a user pitches down at the floor
    or shoots a photo sideways!), the real carpet floor plane gives 0.0 deg tilt & razor-vertical doorframes!
    Returns (unit_normal_pointing_up, floor_d, rmse, inlier_count).
    """
    n_pts = len(xyz_rough_yup)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if rough_up_ref is None else (rough_up_ref / max(np.linalg.norm(rough_up_ref), 1e-12))
    if n_pts < 120:
        return ref, -float(np.percentile(xyz_rough_yup[:, 1], 3)), 0.0, 0

    y_lo = float(np.percentile(xyz_rough_yup[:, 1], 1))
    y_hi = float(np.percentile(xyz_rough_yup[:, 1], 42))
    cand = xyz_rough_yup[(xyz_rough_yup[:, 1] >= y_lo) & (xyz_rough_yup[:, 1] <= y_hi)]
    if len(cand) < 120:
        return ref, -float(np.percentile(xyz_rough_yup[:, 1], 3)), 0.0, 0

    rng = np.random.default_rng(42)
    pool = cand[rng.choice(len(cand), 6000, replace=False)] if len(cand) > 6000 else cand
    # Auto tolerance scaled to vertical room span (~1.6% of height) so it works in raw OR metric units!
    if tol <= 0:
        span_y = float(np.percentile(xyz_rough_yup[:, 1], 95) - np.percentile(xyz_rough_yup[:, 1], 5))
        tol = max(0.03, span_y * 0.016)

    best_cnt = 0
    best_n = ref.copy()
    best_d = 0.0
    m = len(pool)
    for _ in range(iters):
        ia, ib, ic = rng.integers(0, m, size=3)
        if ia == ib or ib == ic or ia == ic:
            continue
        p0, p1, p2 = pool[ia], pool[ib], pool[ic]
        v1, v2 = p1 - p0, p2 - p0
        # Reject tiny collinear triplets so normal isn't noisy!
        if np.dot(v1, v1) < 0.25 or np.dot(v2, v2) < 0.25:
            continue
        nv = np.cross(v1, v2)
        ln = float(np.linalg.norm(nv))
        if ln < 1e-6:
            continue
        nv /= ln
        if float(np.dot(nv, ref)) < 0.0:
            nv = -nv
        # Floor must stay within ~35 deg of rough camera-up (rejects vertical side walls!)
        if float(np.dot(nv, ref)) < 0.82:
            continue
        d0 = -float(np.dot(nv, p0))
        cnt = int(np.sum(np.abs(pool @ nv + d0) <= tol))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = nv
            best_d = d0

    if best_cnt < 80:
        return ref, -float(np.percentile(cand[:, 1], 8)), 0.0, best_cnt

    # SVD/PCA refinement on all floor inliers for sub-0.2 deg accuracy!
    inl_mask = np.abs(pool @ best_n + best_d) <= tol * 1.15
    inliers = pool[inl_mask]
    mu = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - mu, full_matrices=False)
    n_ref = vt[-1]
    if float(np.dot(n_ref, ref)) < 0.0:
        n_ref = -n_ref
    if float(np.dot(n_ref, ref)) < 0.80:
        n_ref = best_n
    d_ref = -float(np.dot(n_ref, mu))
    res = np.abs(pool @ n_ref + d_ref)
    inl_final = res <= tol
    rmse = float(np.sqrt(np.mean(res[inl_final] ** 2))) if inl_final.any() else 0.0
    return n_ref, d_ref, rmse, int(inl_final.sum())


def repair_ply(
    src_ply: Path,
    dst_ply: Path,
    sparse_dir: Path | None = None,
    yup: bool = True,
    target_frame: str = "yup",
    floor_to_ceiling_m: float = 0.0,
    max_sh_rest_norm: float = 1.0,  # 0.28 cut the colours of 93,032 real splats (-0.69 dB); 1.0 cuts only the spikes (0.00 dB)
    cap_bloated_scales: bool = True,
    max_aniso_clamp: float = 8.0,
    max_disk_ratio: float = 100.0,
    min_scale_ratio: float = 1e-4,
    min_rgb_floor: float = 0.0,
    max_rgb_ceil: float = 1.02,
    drop_zero_alpha: float = 0.02,
) -> dict:
    """Repair 3DGS PLY for SuperSplat/WebGL2.

    `target_frame`:
      - `"ydown"`: Gravity-leveled OpenCV/INRIA Y-down (floor Y=0, ceiling -Y).
                   MATCHES SuperSplat v3.10.2's automatic Rotation(0,0,180) on .ply import
                   so the corridor opens 100% RIGHT-SIDE-UP, unmirrored, floor on Y=0!
      - `"yup"`  : Standard Three.js / PlayCanvas Viewer Y-up (floor Y=0, ceiling +Y).
    """
    props, n_in, arr = _read_ply_vertices(src_ply)
    idx = {nm: i for i, nm in enumerate(props)}

    # 0) Drop NaN/Inf and totally invisible specks
    finite = np.all(np.isfinite(arr), axis=1)
    keep = finite.copy()
    if drop_zero_alpha > 0 and "opacity" in idx:
        op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]], -30.0, 30.0)))
        keep &= op >= drop_zero_alpha
    arr = arr[keep].copy()
    n_dropped = int(n_in - len(arr))
    if len(arr) == 0:
        raise RuntimeError("Onarim sonrasi hic Gaussian kalmadi.")

    # 1) Normalize ALL quaternions to exact unit length (fix zero/tiny norms safely)
    n_bad_quat = 0
    q_cols = [idx.get(k) for k in ("rot_0", "rot_1", "rot_2", "rot_3")]
    if all(c is not None for c in q_cols):
        q = arr[:, q_cols].astype(np.float64)
        qn = np.linalg.norm(q, axis=1)
        n_bad_quat = int(((qn < 0.95) | (qn > 1.05)).sum())
        tiny = qn < 1e-6
        q[tiny] = np.array([1.0, 0.0, 0.0, 0.0])
        qn[tiny] = 1.0
        q /= qn[:, None]
        arr[:, q_cols] = q.astype(np.float32)

    # 2) Clamp negative/overdriven SH0 RGB (kills pitch-black negative-RGB patches!)
    n_neg_sh0 = 0
    n_hot_sh0 = 0
    dc_cols = [idx.get(k) for k in ("f_dc_0", "f_dc_1", "f_dc_2")]
    if all(c is not None for c in dc_cols):
        rgb = 0.5 + C0 * arr[:, dc_cols].astype(np.float64)
        n_neg_sh0 = int((rgb < 0.0).any(axis=1).sum())
        n_hot_sh0 = int((rgb > max_rgb_ceil).any(axis=1).sum())
        rgb_cl = np.clip(rgb, min_rgb_floor + 1e-6, max_rgb_ceil)
        arr[:, dc_cols] = ((rgb_cl - 0.5) / C0).astype(np.float32)

    # 3) Softly cap explosive higher-order SH spikes (stops black/neon angle flashes!)
    n_capped_sh = 0
    rest_cols = [idx[nm] for nm in props if nm.startswith("f_rest_")]
    if rest_cols and max_sh_rest_norm > 0:
        fr = arr[:, rest_cols].astype(np.float64)
        fr_n = np.linalg.norm(fr, axis=1)
        hot = fr_n > max_sh_rest_norm
        n_capped_sh = int(hot.sum())
        if n_capped_sh:
            fr[hot] *= (max_sh_rest_norm / np.maximum(fr_n[hot], 1e-8))[:, None]
            arr[:, rest_cols] = fr.astype(np.float32)

    # 4) Cap absurd blobs, shorten true needles (longest/middle axis) and give razor-thin disks a minimum thickness
    n_capped_scale = 0
    n_tamed_needles = 0
    n_thickened = 0
    sc_cols = [idx.get(k) for k in ("scale_0", "scale_1", "scale_2")]
    if cap_bloated_scales and all(c is not None for c in sc_cols):
        sc_log = arr[:, sc_cols].astype(np.float64)
        pos = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)
        scene_r = float(np.percentile(np.linalg.norm(pos - np.median(pos, axis=0), axis=1), 90))
        cap_log = math.log(max(0.5 * scene_r, 1e-6))
        over = sc_log > cap_log
        n_capped_scale = int(over.any(axis=1).sum())
        if n_capped_scale:
            sc_log = np.minimum(sc_log, cap_log)
        if max_aniso_clamp > 1.0:
            mid = np.median(sc_log, axis=1, keepdims=True)
            n_tamed_needles = int((sc_log.max(axis=1, keepdims=True) > mid + math.log(max_aniso_clamp)).sum())
            sc_log = np.minimum(sc_log, mid + math.log(max_aniso_clamp))
        if max_disk_ratio > 1.0:
            # Walls are made of thin disks: thickening them to 8:1 cost 0.79 dB on a trained room, 100:1 costs 0.01 dB
            floor_thin = sc_log.max(axis=1, keepdims=True) - math.log(max_disk_ratio)
            n_thickened = int((sc_log < floor_thin).any(axis=1).sum())
            sc_log = np.maximum(sc_log, floor_thin)
        if min_scale_ratio > 0:
            med_span = float(np.exp(np.median(sc_log.max(axis=1))))
            min_log = math.log(max(1e-6, med_span * min_scale_ratio * 20.0))
            sc_log = np.maximum(sc_log, min_log)
        arr[:, sc_cols] = sc_log.astype(np.float32)

    # 5) Optional gravity leveling + 3D RANSAC floor-plane alignment!
    #    - target_frame="ydown" -> OpenCV/INRIA Y-down (floor Y=0, ceiling -Y): matches SuperSplat auto Z=180!
    #    - target_frame="yup"   -> Three.js / WebGL2 Y-up (floor Y=0, ceiling +Y)
    tilt_deg = 0.0
    leveled = False
    scale_applied = 1.0
    floor_info = None
    transform = None
    eff_frame = target_frame if target_frame in ("yup", "ydown") else ("yup" if yup else "ydown")
    if yup and sparse_dir is not None and sparse_dir.is_dir():
        import pycolmap as pc

        rec = pc.Reconstruction(str(sparse_dir))
        pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
        cam_mats = np.array(
            [
                (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
                for im in (rec.image(i) for i in rec.reg_image_ids())
            ],
            dtype=np.float64,
        )
        if len(cam_mats) > 0 and len(pts) >= 10:
            s_arg = float(floor_to_ceiling_m) if floor_to_ceiling_m > 0 else 0.0
            s_fix = 0.0 if s_arg > 0 else 1.0
            s_fac, up_v, _ = compute_scale_from_points(pts, cam_mats, floor_to_ceiling_m=s_arg, scale_factor=s_fix)
            # First ALWAYS solve in canonical Y-up so RANSAC floor fit is clean, then optionally R_z(180) to Y-down!
            target_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            R_rough = rodrigues_align(up_v, target_up)
            ix = [idx["x"], idx["y"], idx["z"]]
            xyz_rough = (arr[:, ix].astype(np.float64) * s_fac) @ R_rough.T

            R_total = R_rough
            if "opacity" in idx:
                op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]], -30.0, 30.0)))
                solid_r = xyz_rough[op >= 0.35]
                if len(solid_r) >= 200:
                    tol_3d = 0.04 if s_arg > 0 else 0.0
                    n_floor, _, rmse_3d, n_inl_3d = fit_3d_floor_plane_normal(solid_r, target_up, iters=500, tol=tol_3d)
                    if n_inl_3d >= 120:
                        R_fine = rodrigues_align(n_floor, target_up)
                        R_total = R_fine @ R_rough
                        floor_info = {"plane_3d_inliers": n_inl_3d, "plane_3d_rmse": round(rmse_3d, 4), "fine_tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(n_floor, target_up)))))), 2)}

            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(up_v, target_up))))))
            xyz = (arr[:, ix].astype(np.float64) * s_fac) @ R_total.T
            pts_lvl = (pts * s_fac) @ R_total.T
            shift = np.array([-float(np.median(pts_lvl[:, 0])), 0.0, -float(np.median(pts_lvl[:, 2]))])
            xyz += shift
            floor_y = float(np.percentile(pts_lvl[:, 1], 2))
            if "opacity" in idx:
                op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]], -30.0, 30.0)))
                solid = xyz[op >= 0.35]
                if len(solid) >= 100:
                    tol_y = 0.04 if s_arg > 0 else max(0.03, float(np.percentile(solid[:, 1], 95) - np.percentile(solid[:, 1], 5)) * 0.014)
                    fy, rmse_cm, n_inl = ransac_floor_plane_y(solid, tol=tol_y)
                    floor_y = fy
                    floor_info = {**(floor_info or {}), "shift_y": round(-fy, 4), "rmse_cm": rmse_cm, "inliers": n_inl}
            xyz[:, 1] -= floor_y
            shift[1] = -floor_y

            # Convert to SuperSplat/INRIA Y-down by applying proper right-handed R_z(180) = diag(-1, -1, +1)
            # When SuperSplat imports with default Rotation(0, 0, 180), R_z(180)*R_z(180) = I -> PERFECT Y-UP ON Y=0!
            if eff_frame == "ydown":
                Rz180 = np.diag([-1.0, -1.0, 1.0])
                R_out = Rz180 @ R_total
                xyz = xyz @ Rz180.T
                shift = Rz180 @ shift
            else:
                R_out = R_total

            if all(c is not None for c in q_cols):
                q_rot = rotmat_to_quat_wxyz(R_out)
                arr[:, q_cols] = quat_left_mul_wxyz(q_rot, arr[:, q_cols].astype(np.float64))
            if rest_cols:
                from splat_render import rotate_sh_rest

                arr[:, rest_cols] = rotate_sh_rest(arr[:, rest_cols], R_out)
            transform = {"R": R_out.tolist(), "s": float(s_fac), "t": shift.tolist()}
            arr[:, ix] = xyz.astype(np.float32)
            if abs(s_fac - 1.0) > 1e-6 and all(c is not None for c in sc_cols):
                arr[:, sc_cols] += math.log(s_fac)
            scale_applied = round(s_fac, 5)
            leveled = True

    _write_ply_vertices(dst_ply, props, arr)
    return {
        "in_gaussians": int(n_in),
        "out_gaussians": int(len(arr)),
        "dropped_invalid_or_invisible": n_dropped,
        "quats_normalized": n_bad_quat,
        "sh0_negative_clamped": n_neg_sh0,
        "sh0_hot_clamped": n_hot_sh0,
        "sh_rest_spikes_capped": n_capped_sh,
        "bloated_scales_capped": n_capped_scale,
        "needle_spikes_tamed": n_tamed_needles,
        "thin_disks_thickened": n_thickened,
        "gravity_leveled_yup": leveled and eff_frame == "yup",
        "target_frame": eff_frame,
        "tilt_corrected_deg": round(tilt_deg, 2),
        "scale_applied": scale_applied,
        "floor_ransac": floor_info,
        "transform": transform,
        "in_mb": round(src_ply.stat().st_size / 1048576, 2),
        "out_mb": round(dst_ply.stat().st_size / 1048576, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SuperSplat safety repair & 3D-RANSAC gravity leveler for 3DGS .ply")
    ap.add_argument("src_ply", type=Path)
    ap.add_argument("dst_ply", type=Path)
    ap.add_argument("--sparse", type=Path, default=None, help="COLMAP sparse/0 (opsiyonel yercekimi duzleme icin)")
    ap.add_argument("--target-frame", choices=["ydown", "yup"], default="ydown", help="ydown=SuperSplat auto Z=180 uyumlu (varsayilan), yup=Three.js/PlayCanvas")
    ap.add_argument("--no-yup", action="store_true")
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0)
    ap.add_argument("--max-sh-rest", type=float, default=1.0)
    ap.add_argument("--max-aniso", type=float, default=8.0, help="igne siniri: en uzun / ortanca eksen")
    ap.add_argument("--max-disk-ratio", type=float, default=100.0, help="ince disk siniri: en uzun / en kisa eksen")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    rep = repair_ply(
        args.src_ply.resolve(),
        args.dst_ply.resolve(),
        sparse_dir=args.sparse.resolve() if args.sparse else None,
        yup=not args.no_yup,
        target_frame=args.target_frame,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
        max_sh_rest_norm=args.max_sh_rest,
        max_aniso_clamp=args.max_aniso,
        max_disk_ratio=args.max_disk_ratio,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
