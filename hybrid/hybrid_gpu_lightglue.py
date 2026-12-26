"""GPU ALIKED + LightGlue Hybrid Refinement & Benchmark on RTX 3070 Ti (8 GB VRAM).

Runs learned local features (ALIKED) and transformer-based matching (LightGlue)
directly on CUDA for indoor / low-texture robustness, feeds conflict-aware tracks
into shared-lens 2-stage pycolmap Bundle Adjustment, and writes a clean COLMAP model
ready for LichtFeld Studio 3D Gaussian Splatting training.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from diagnose import load_cameras, load_images
from hybrid_refine import run_colmap_ba, select_pairs


def build_tracks_lightglue(
    img_paths: list[Path],
    sizes: list[tuple[int, int]],
    pairs: list[tuple[int, int]],
    K_list: list[np.ndarray],
    c2ws: list[np.ndarray],
    max_num_keypoints: int = 2048,
    resize: int = 1024,
    min_track_len: int = 3,
    max_init_err: float = 8.0,
    min_parallax_deg: float = 1.0,
):
    from lightglue import ALIKED, LightGlue
    from lightglue.utils import load_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = ALIKED(max_num_keypoints=max_num_keypoints).eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)

    t0 = time.perf_counter()
    feats_gpu = []
    kps_orig = []
    with torch.inference_mode():
        for p, (w, h) in zip(img_paths, sizes):
            img_t = load_image(str(p), resize=resize).to(device)
            ih, iw = img_t.shape[-2:]
            f = extractor.extract(img_t)
            # Keep compact tensors on GPU (tiny on 8 GB VRAM for 72-300 images!)
            feats_gpu.append(f)
            xy = f["keypoints"][0].detach().cpu().numpy().astype(np.float64)
            xy = (xy + 0.5) * np.array([w / iw, h / ih]) - 0.5
            kps_orig.append(xy)
    t_feat = time.perf_counter() - t0
    avg_kps = float(np.mean([len(k) for k in kps_orig]))
    print(f"  [ALIKED {device}] {len(img_paths)} imgs in {t_feat:.2f}s (avg {avg_kps:.0f} kps/img)")

    parent = {}
    root_imgs: dict[tuple[int, int], set[int]] = {}

    def find(x):
        while x != parent.setdefault(x, x):
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union_no_conflict(u, v) -> bool:
        ru, rv = find(u), find(v)
        if ru == rv:
            return True
        su = root_imgs.setdefault(ru, {ru[0]})
        sv = root_imgs.setdefault(rv, {rv[0]})
        if len(su) > len(sv):
            ru, rv, su, sv = rv, ru, sv, su
        if not su.isdisjoint(sv):
            return False
        parent[ru] = rv
        sv.update(su)
        del root_imgs[ru]
        return True

    t1 = time.perf_counter()
    matched_pairs = 0
    loop_matched_pairs = 0
    conflicts_prevented = 0
    with torch.inference_mode():
        for i, j in pairs:
            out = matcher({"image0": feats_gpu[i], "image1": feats_gpu[j]})
            ms = out["matches"][0].detach().cpu().numpy()
            if len(ms) < 20:
                continue
            pts0 = kps_orig[i][ms[:, 0]]
            pts1 = kps_orig[j][ms[:, 1]]
            _, mask = cv2.findFundamentalMat(pts0, pts1, cv2.FM_RANSAC, 1.5, 0.999)
            if mask is None:
                continue
            inliers = ms[mask.ravel() == 1]
            if len(inliers) < 16:
                continue
            matched_pairs += 1
            if j - i >= 10:
                loop_matched_pairs += 1
            for a, b in inliers:
                if not union_no_conflict((i, int(a)), (j, int(b))):
                    conflicts_prevented += 1
    t_match = time.perf_counter() - t1

    del feats_gpu, extractor, matcher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    groups = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)

    P_all = np.stack([K @ np.linalg.inv(c2w)[:3] for K, c2w in zip(K_list, c2ws)])
    centers = np.stack([c2w[:3, 3] for c2w in c2ws])
    cos_min = np.cos(np.deg2rad(min_parallax_deg))

    tracks = []
    loop_tracks = 0
    for grp in groups.values():
        if len(grp) < min_track_len:
            continue
        by_img = {img_i: kp_i for img_i, kp_i in grp}
        if len(by_img) < min_track_len:
            continue
        indices = sorted(by_img.keys())
        xy = np.array([kps_orig[i][by_img[i]] for i in indices], dtype=np.float64)
        P = P_all[indices]
        rows = xy[:, :, None] * P[:, 2:3] - P[:, :2]
        x = np.linalg.svd(rows.reshape(-1, 4), full_matrices=False)[2][-1]
        if abs(x[3]) < 1e-10:
            continue
        pt = x / x[3]
        proj = P @ pt
        if (proj[:, 2] <= 1e-6).any():
            continue
        errs = np.linalg.norm(proj[:, :2] / proj[:, 2:] - xy, axis=1)
        if errs.max() > max_init_err:
            keep = errs <= max_init_err
            if keep.sum() < min_track_len:
                continue
            indices = [idx for idx, k in zip(indices, keep) if k]
            xy = xy[keep]
            P = P_all[indices]
            rows = xy[:, :, None] * P[:, 2:3] - P[:, :2]
            x = np.linalg.svd(rows.reshape(-1, 4), full_matrices=False)[2][-1]
            if abs(x[3]) < 1e-10:
                continue
            pt = x / x[3]
            proj = P @ pt
            if (proj[:, 2] <= 1e-6).any() or np.linalg.norm(proj[:, :2] / proj[:, 2:] - xy, axis=1).max() > max_init_err:
                continue
        rays = pt[:3] - centers[indices]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-12
        if (rays @ rays.T).min() > cos_min:
            continue
        tracks.append((pt[:3], list(zip(indices, xy))))
        if indices[-1] - indices[0] >= 10:
            loop_tracks += 1

    peak_vram = float(torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
    stats = dict(
        device=str(device),
        feature_sec=t_feat,
        match_sec=t_match,
        avg_kps=avg_kps,
        peak_vram_gib=peak_vram,
        pairs_tested=len(pairs),
        pairs_matched=matched_pairs,
        loop_pairs_matched=loop_matched_pairs,
        conflicts_prevented=conflicts_prevented,
        tracks=len(tracks),
        loop_tracks=loop_tracks,
        median_track_len=float(np.median([len(o) for _, o in tracks])) if tracks else 0.0,
        max_track_len=int(max([len(o) for _, o in tracks], default=0)),
    )
    return tracks, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sparse = args.dataset / "sparse" / "0"
    img_dir = args.dataset / "images"
    cams = load_cameras(sparse / "cameras.txt")
    imgs = load_images(sparse / "images.txt")
    cam_by_id = {c["id"]: c for c in cams}
    sizes = [(cam_by_id[im["cid"]]["w"], cam_by_id[im["cid"]]["h"]) for im in imgs]
    img_paths = [img_dir / im["name"] for im in imgs]
    c2ws = [im["c2w"] for im in imgs]

    f_med = float(np.median([(c["fx"] + c["fy"]) * 0.5 for c in cams]))
    cx_med = float(np.median([c["cx"] for c in cams]))
    cy_med = float(np.median([c["cy"] for c in cams]))
    K_shared = [
        np.array([[f_med, 0.0, cx_med - 0.5], [0.0, f_med, cy_med - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        for _ in imgs
    ]

    pairs, loop_cand = select_pairs(c2ws, mode="hybrid", seq_window=4, spatial_k=6, max_angle_deg=55.0)
    print(f"[{args.dataset.name}] ALIKED+LightGlue GPU hybrid on {len(imgs)} images ({len(pairs)} pairs, {loop_cand} loop candidates)")
    tracks, tstats = build_tracks_lightglue(img_paths, sizes, pairs, K_shared, c2ws)

    t_ba0 = time.perf_counter()
    rec, ba = run_colmap_ba(imgs, cams, tracks, shared_model="SIMPLE_RADIAL", refine_intrinsics=True)
    ba["ba_sec"] = time.perf_counter() - t_ba0
    ba["track_stats"] = tstats
    ba["loop_candidates"] = loop_cand

    if args.out is not None:
        out_sparse = args.out / "sparse" / "0"
        out_sparse.mkdir(parents=True, exist_ok=True)
        rec.write_text(str(out_sparse))
        (args.out / "lightglue_hybrid_report.json").write_text(json.dumps(ba, indent=2), encoding="utf-8")

    print("\n=== GPU ALIKED + LIGHTGLUE + SHARED LENS + 2-STAGE BA ===")
    print(f"  VRAM peak: {tstats['peak_vram_gib']:.3f} GiB | Feat: {tstats['feature_sec']:.2f}s | Match: {tstats['match_sec']:.2f}s | BA: {ba['ba_sec']:.2f}s")
    print(f"  Pairs matched: {tstats['pairs_matched']}/{tstats['pairs_tested']} (loop pairs matched: {tstats['loop_pairs_matched']})")
    print(f"  Tracks: {tstats['tracks']} (loop tracks: {tstats['loop_tracks']}, median len: {tstats['median_track_len']:.1f}, max len: {tstats['max_track_len']})")
    print(f"  Reproj BEFORE -> Stage A -> Stage B: {ba['before']['mean_px']:.3f} px -> {ba['after_stage_a_poses']['mean_px']:.3f} px -> {ba['after_stage_b_joint']['mean_px']:.3f} px (median {ba['after_stage_b_joint']['median_px']:.3f}, p95 {ba['after_stage_b_joint']['p95_px']:.3f})")
    print(f"  Refined shared camera [f, cx, cy, k1]: {ba['refined_camera_params']}")
    print(f"  Max pose delta: {ba['max_rot_change_deg']:.2f} deg (median {ba['median_rot_change_deg']:.2f} deg)")


if __name__ == "__main__":
    main()
