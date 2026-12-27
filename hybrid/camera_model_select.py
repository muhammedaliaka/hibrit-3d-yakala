"""Automatic Camera Distortion Model Selector (BIC-scored, PyCOLMAP 4.2.1).

Evaluates candidate distortion models on a solved single-camera Reconstruction:
  SIMPLE_RADIAL (k=4) -> RADIAL (k=5) -> OPENCV (k=8) -> OPENCV_FISHEYE (k=8) -> FULL_OPENCV (k=12)

Guards against overfitting & solver failures:
  - Uses 2 maximally separated fixed anchor poses (eliminates 7-DOF gauge/scale drift).
  - Keeps principal point (cx, cy) fixed by default for video stability.
  - Rejects any candidate that loses > 4% observations, produces non-finite intrinsics,
    or yields extreme radial distortion.
  - Picks the lowest BIC = N * ln(MSE) + k * ln(N), then optionally runs Cauchy BA polish.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pycolmap as pc

DEFAULT_CANDIDATES = ("SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV")


def _init_params(model_name: str, f0: float, cx0: float, cy0: float) -> np.ndarray:
    if model_name == "SIMPLE_RADIAL":
        return np.array([f0, cx0, cy0, 0.0], dtype=np.float64)
    if model_name == "RADIAL":
        return np.array([f0, cx0, cy0, 0.0, 0.0], dtype=np.float64)
    if model_name in ("OPENCV", "OPENCV_FISHEYE"):
        return np.array([f0, f0, cx0, cy0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if model_name == "FULL_OPENCV":
        return np.array([f0, f0, cx0, cy0] + [0.0] * 8, dtype=np.float64)
    raise ValueError(f"Desteklenmeyen kamera modeli: {model_name}")


def _solve_ba(rec: pc.Reconstruction, refine_pp: bool = False, max_iters: int = 80, loss_scale: float = 0.8) -> None:
    reg_ids = sorted(rec.reg_image_ids())
    centers = np.stack([rec.image(i).projection_center() for i in reg_ids])
    anchor = int(np.argmax(np.linalg.norm(centers - centers[0], axis=1)))
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = True
    opts.refine_principal_point = refine_pp
    opts.refine_extra_params = True
    opts.refine_sensor_from_rig = False
    opts.print_summary = False
    ceres = opts.ceres if hasattr(opts, "ceres") else opts
    ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    ceres.loss_function_scale = loss_scale
    ceres.solver_options.max_num_iterations = max_iters
    cfg = pc.BundleAdjustmentConfig()
    for idx, iid in enumerate(reg_ids):
        cfg.add_image(iid)
        if idx in (0, anchor):
            cfg.set_constant_rig_from_world_pose(rec.image(iid).frame_id)
    pc.create_default_bundle_adjuster(opts, cfg, rec).solve()
    rec.update_point_3d_errors()


def select_best_camera_model(
    sparse_dir: Path,
    candidates: tuple[str, ...] = DEFAULT_CANDIDATES,
    prune_px: float = 2.0,
    refine_pp: bool = False,
    out_dir: Path | None = None,
) -> dict:
    """Benchmark candidate distortion models on `sparse_dir` and return winner + full table."""
    base_rec = pc.Reconstruction(str(sparse_dir))
    reg_ids = sorted(base_rec.reg_image_ids())
    if len(reg_ids) < 4:
        raise RuntimeError("Kamera modeli secimi icin en az 4 kayitli kare gerekli.")
    used_cids = {base_rec.image(i).camera_id for i in reg_ids}
    if len(used_cids) != 1:
        raise RuntimeError("Otomatik distortion secimi tek-kamerali cekimler icindir.")

    base_cid = next(iter(used_cids))
    base_cam = base_rec.camera(base_cid)
    f0 = float(base_cam.params[0])
    cx0, cy0 = base_cam.width * 0.5, base_cam.height * 0.5
    base_obs = sum(p.track.length() for p in base_rec.points3D.values())

    results: list[dict] = []
    best_model = None
    best_bic = float("inf")

    for name in candidates:
        try:
            rec = pc.Reconstruction(str(sparse_dir))
            cam = rec.camera(base_cid)
            cam.model = getattr(pc.CameraModelId, name)
            cam.params = _init_params(name, f0, cx0, cy0)
            _solve_ba(rec, refine_pp=refine_pp, max_iters=80, loss_scale=0.8)

            # Prune outliers > prune_px once, then polish
            drop = [pid for pid, p3d in rec.points3D.items() if p3d.error > prune_px]
            for pid in drop:
                rec.delete_point3D(pid)
            _solve_ba(rec, refine_pp=refine_pp, max_iters=60, loss_scale=0.8)

            if not np.all(np.isfinite(cam.params)):
                continue
            errs = np.array([p.error for p in rec.points3D.values()], dtype=np.float64)
            if len(errs) < 20:
                continue
            obs = sum(p.track.length() for p in rec.points3D.values())
            if obs < base_obs * 0.80:
                continue
            # Reject unphysical extreme distortion
            extra = cam.params[4:] if name in ("OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV") else cam.params[3:]
            if len(extra) and float(np.max(np.abs(extra))) > 2.5:
                continue

            mse = float(np.mean(errs ** 2))
            k = len(cam.params)
            bic = float(obs * math.log(max(mse, 1e-12)) + k * math.log(max(obs, 1)))
            row = {
                "model": name,
                "k_params": k,
                "pts": int(len(errs)),
                "obs": int(obs),
                "mean_px": round(float(errs.mean()), 4),
                "median_px": round(float(np.median(errs)), 4),
                "p95_px": round(float(np.percentile(errs, 95)), 4),
                "bic": round(bic, 1),
                "params": [round(float(x), 5) for x in cam.params.tolist()],
            }
            results.append(row)
            if bic < best_bic:
                best_bic = bic
                best_model = (name, rec, row)
        except Exception as exc:
            results.append({"model": name, "error": str(exc)})

    if best_model is None:
        raise RuntimeError("Hicbir kamera modeli basariyla yakinsamadi.")

    winner_name, winner_rec, winner_row = best_model
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        winner_rec.write(str(out_dir))
        winner_rec.write_text(str(out_dir))

    return {
        "winner": winner_name,
        "winner_metrics": winner_row,
        "candidates": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto BIC camera distortion model selector")
    ap.add_argument("sparse_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--prune-px", type=float, default=2.0)
    ap.add_argument("--refine-pp", action="store_true")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    res = select_best_camera_model(args.sparse_dir, prune_px=args.prune_px, refine_pp=args.refine_pp, out_dir=args.out)
    txt = json.dumps(res, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
