"""Benchmark Stage-3: Full-res GPU ALIKED+LightGlue fused with sub-pixel RootSIFT.

Hypothesis:
  - GPU ALIKED+LightGlue dominates loop-closure recall (34/35 pairs) and low-texture regions.
  - Sub-pixel RootSIFT achieves tighter localization (~0.55 px vs ~0.95 px).
  - Running BOTH at native resolution and pruning > 2.0 px outliers inside a single
    shared-lens SIMPLE_RADIAL Bundle Adjustment gets BOTH maximum track density AND sub-0.5px sharpness!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pycolmap as pc

from diagnose import load_cameras, load_images
from hybrid_gpu_lightglue import build_tracks_lightglue
from hybrid_refine import build_tracks, extract_all_features, run_colmap_ba, select_pairs


def main():
    ds = Path(r"C:\Users\Muhammed_ali\Downloads\lichtfeld_hibrit\samples\office_library\Office-Library")
    out_dir = Path(r"C:\Users\Muhammed_ali\Downloads\lichtfeld_hibrit\samples\office_library_fused")

    cams = load_cameras(ds / "sparse/0/cameras.txt")
    imgs = load_images(ds / "sparse/0/images.txt")
    cam_by_id = {c["id"]: c for c in cams}
    sizes = [(cam_by_id[im["cid"]]["w"], cam_by_id[im["cid"]]["h"]) for im in imgs]
    img_paths = [ds / "images" / im["name"] for im in imgs]
    c2ws = [im["c2w"] for im in imgs]

    f_med = float(np.median([(c["fx"] + c["fy"]) * 0.5 for c in cams]))
    cx_med = float(np.median([c["cx"] for c in cams]))
    cy_med = float(np.median([c["cy"] for c in cams]))
    K_shared = [
        np.array([[f_med, 0.0, cx_med - 0.5], [0.0, f_med, cy_med - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        for _ in imgs
    ]

    pairs, loop_cand = select_pairs(c2ws, mode="hybrid", seq_window=4, spatial_k=6, max_angle_deg=55.0)
    print(f"[FUSED] 72 images, {len(pairs)} pairs ({loop_cand} loop candidates)")

    # 1. GPU ALIKED + LightGlue at full native resolution (resize=None -> 1600x900!)
    t0 = time.perf_counter()
    lg_tracks, lg_stats = build_tracks_lightglue(img_paths, sizes, pairs, K_shared, c2ws, resize=None, max_num_keypoints=2048)

    # 2. Sub-pixel RootSIFT at full native resolution (max_side=1600)
    t1 = time.perf_counter()
    sift_feats = extract_all_features(img_paths, sizes, max_side=1600, nfeatures=4000)
    sift_tracks, sift_stats = build_tracks(sift_feats, pairs, K_shared, c2ws)
    sift_sec = time.perf_counter() - t1

    # 3. Fuse both track sets & run 3-stage robust BA (Stage A poses -> Stage B joint lens -> Stage C tight prune 2.0px polish)
    fused_tracks = lg_tracks + sift_tracks
    t2 = time.perf_counter()
    rec, ba = run_colmap_ba(imgs, cams, fused_tracks, shared_model="SIMPLE_RADIAL", refine_intrinsics=True)

    # Stage C: tight outlier pruning (< 2.0 px) + final polish
    dropped = [pid for pid, p3d in rec.points3D.items() if p3d.error > 2.0]
    for pid in dropped:
        rec.delete_point3D(pid)
    opts_c = pc.BundleAdjustmentOptions()
    opts_c.refine_focal_length = True
    opts_c.refine_principal_point = False
    opts_c.refine_extra_params = True
    opts_c.refine_sensor_from_rig = False
    opts_c.print_summary = False
    ceres_c = opts_c.ceres if hasattr(opts_c, "ceres") else opts_c
    ceres_c.loss_function_type = pc.LossFunctionType.CAUCHY
    ceres_c.loss_function_scale = 1.0
    ceres_c.solver_options.max_num_iterations = 40
    centers = np.stack([im["c2w"][:3, 3] for im in imgs])
    anchor = int(np.argmax(np.linalg.norm(centers - centers[0], axis=1)))
    cfg_c = pc.BundleAdjustmentConfig()
    for i in range(len(imgs)):
        cfg_c.add_image(i + 1)
        if i in (0, anchor):
            cfg_c.set_constant_rig_from_world_pose(rec.image(i + 1).frame_id)
    pc.create_default_bundle_adjuster(opts_c, cfg_c, rec).solve()
    rec.update_point_3d_errors()
    errs = np.array([p.error for p in rec.points3D.values()])
    stage_c = dict(mean_px=float(errs.mean()), median_px=float(np.median(errs)), p95_px=float(np.percentile(errs, 95)), num_points=len(errs))
    ba_sec = time.perf_counter() - t2

    # Save final COLMAP dataset
    out_sparse = out_dir / "sparse/0"
    out_sparse.mkdir(parents=True, exist_ok=True)
    rec.write_text(str(out_sparse))

    summary = dict(
        lg_stats=lg_stats,
        sift_stats=sift_stats,
        sift_sec=sift_sec,
        fused_initial_tracks=len(fused_tracks),
        fused_loop_tracks=lg_stats["loop_tracks"] + sift_stats["loop_tracks"],
        dropped_stage_c=len(dropped),
        ba_sec=ba_sec,
        total_sec=time.perf_counter() - t0,
        ba=ba,
        stage_c_polished=stage_c,
        final_shared_camera=rec.camera(1).params.tolist(),
    )
    (out_dir / "fused_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== FUSED HYBRID (FULL-RES ALIKED+LIGHTGLUE + ROOTSIFT + 3-STAGE BA) ===")
    print(f"  ALIKED tracks: {lg_stats['tracks']} (loop: {lg_stats['loop_tracks']}) | VRAM peak: {lg_stats['peak_vram_gib']:.3f} GiB")
    print(f"  RootSIFT tracks: {sift_stats['tracks']} (loop: {sift_stats['loop_tracks']})")
    print(f"  FUSED total: {len(fused_tracks)} tracks ({summary['fused_loop_tracks']} loop tracks!)")
    print(f"  Reproj: {ba['before']['mean_px']:.3f} px -> Stage A {ba['after_stage_a_poses']['mean_px']:.3f} px -> Stage B {ba['after_stage_b_joint']['mean_px']:.3f} px -> Stage C (prune>2px) {stage_c['mean_px']:.3f} px (median {stage_c['median_px']:.3f}, p95 {stage_c['p95_px']:.3f}, kept {stage_c['num_points']} pts)")
    print(f"  Final shared camera [f, cx, cy, k1]: {summary['final_shared_camera']}")
    print(f"  Max pose delta: {ba['max_rot_change_deg']:.2f} deg (median {ba['median_rot_change_deg']:.2f} deg) | Total time: {summary['total_sec']:.1f}s")


if __name__ == "__main__":
    main()
