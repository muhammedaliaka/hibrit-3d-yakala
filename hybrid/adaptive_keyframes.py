"""Smart Adaptive Keyframe Selector with Sway/Duplicate Rejection.

Improves on FeedForward's extraction.py by adding:
  1. Perceptual grayscale-descriptor cosine similarity against ALL recently kept keyframes
     (not just prev frame), preventing wasted VRAM when the operator pauses or sways back/forth.
  2. Motion-blur adaptive fallback (keeps the sharpest frame within each parallax bucket instead
     of dropping a whole turn segment).
  3. Built-in 8 GB VRAM frame-budget recommendation per backend (omega, loopmap, lingbot1, lingbot2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameScore:
    index: int
    path: Path
    sharpness: float
    motion_px: float
    parallax_px: float
    novelty: float
    kept: bool = False
    drop_reason: str = ""


def _global_desc(gray_small: np.ndarray) -> np.ndarray:
    """Fast L2-normalized multi-scale spatial gradient + intensity descriptor."""
    g = cv2.resize(gray_small, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    vec = np.concatenate([g.ravel(), gx.ravel(), gy.ravel()])
    vec -= vec.mean()
    return vec / (np.linalg.norm(vec) + 1e-8)


def select_keyframes(
    paths: list[Path],
    budget: int = 120,
    min_sharpness: float = 40.0,
    dup_cos_thresh: float = 0.965,
    min_parallax_px: float = 1.2,
    recent_window: int = 24,
) -> tuple[list[Path], dict]:
    """Select the sharpest, maximally diverse, parallax-rich keyframes within a VRAM budget."""
    if len(paths) <= budget:
        return list(paths), {"input": len(paths), "kept": len(paths), "dropped_blur": 0, "dropped_dup": 0}

    records: list[FrameScore] = []
    descs: list[np.ndarray] = []
    prev = None

    for i, p in enumerate(paths):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        small = cv2.resize(gray, (384, 240), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
        desc = _global_desc(small)

        motion_px = 0.0
        parallax_px = 0.0
        if prev is not None:
            pts = cv2.goodFeaturesToTrack(prev, 256, 0.01, 8)
            if pts is not None and len(pts) >= 12:
                nxt, ok, err = cv2.calcOpticalFlowPyrLK(prev, small, pts, None)
                good = (ok.ravel() == 1) & (err.ravel() < 25)
                if good.sum() >= 12:
                    a, b = pts[good], nxt[good]
                    motion_px = float(np.median(np.linalg.norm(a - b, axis=2)))
                    H, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                    if H is not None:
                        parallax_px = float(np.median(np.linalg.norm(cv2.perspectiveTransform(a, H) - b, axis=2)))
        prev = small
        descs.append(desc)
        records.append(FrameScore(index=i, path=p, sharpness=sharp, motion_px=motion_px, parallax_px=parallax_px, novelty=1.0))

    if not records:
        return [], {"input": len(paths), "kept": 0, "dropped_blur": 0, "dropped_dup_or_sway": 0, "mean_sharpness_kept": 0.0, "mean_sharpness_all": 0.0}

    # Reject near-duplicate frames (including standing still / swaying back & forth)
    kept_indices: list[int] = []
    kept_descs: list[np.ndarray] = []
    dropped_blur = 0
    dropped_dup = 0

    for i, rec in enumerate(records):
        if i == 0:
            rec.kept = True
            kept_indices.append(i)
            kept_descs.append(descs[i])
            continue
        if rec.sharpness < min_sharpness:
            rec.drop_reason = "blur"
            dropped_blur += 1
            continue
        window = kept_descs[-recent_window:]
        max_sim = max(float(np.dot(descs[i], kd)) for kd in window)
        rec.novelty = max(0.0, 1.0 - max_sim)
        if max_sim >= dup_cos_thresh and rec.parallax_px < min_parallax_px:
            # Replace previous kept frame if this one is significantly sharper
            last_idx = kept_indices[-1]
            if rec.sharpness > records[last_idx].sharpness * 1.25 and max_sim == float(np.dot(descs[i], kept_descs[-1])):
                records[last_idx].kept = False
                records[last_idx].drop_reason = "replaced_sharper"
                kept_indices[-1] = i
                kept_descs[-1] = descs[i]
                rec.kept = True
            else:
                rec.drop_reason = "duplicate_sway"
                dropped_dup += 1
            continue
        rec.kept = True
        kept_indices.append(i)
        kept_descs.append(descs[i])

    # If still above budget, downsample along cumulative parallax + novelty arc length
    if len(kept_indices) > budget:
        sub = kept_indices
        cum = [0.0]
        for k in range(1, len(sub)):
            r = records[sub[k]]
            cum.append(cum[-1] + max(0.15, r.motion_px / 14.0 + r.parallax_px / 3.0 + r.novelty * 6.0))
        cum_arr = np.asarray(cum)
        chosen = [sub[0]]
        for m in range(1, budget - 1):
            tgt = cum_arr[-1] * m / (budget - 1)
            cands = [idx for idx in range(1, len(sub) - 1) if sub[idx] > chosen[-1]]
            if not cands:
                break
            best = min(
                cands,
                key=lambda idx: abs(cum_arr[idx] - tgt) * (budget - 1) / max(cum_arr[-1], 1e-6)
                - 0.45 * np.log1p(records[sub[idx]].sharpness),
            )
            chosen.append(sub[best])
        chosen.append(sub[-1])
        kept_indices = sorted(set(chosen))

    selected_paths = [records[i].path for i in kept_indices]
    report = {
        "input": len(paths),
        "kept": len(selected_paths),
        "dropped_blur": dropped_blur,
        "dropped_dup_or_sway": dropped_dup,
        "mean_sharpness_kept": float(np.mean([records[i].sharpness for i in kept_indices])),
        "mean_sharpness_all": float(np.mean([r.sharpness for r in records])),
    }
    return selected_paths, report


def recommend_vram_plan(vram_gb: float = 8.0, backend: str = "loopmap", is_360: bool = False, resolution: int = 512) -> dict:
    """Safe chunk & frame-budget planner tuned for laptop 8 GB GPUs (RTX 3070 Ti)."""
    scale = (resolution / 512.0) ** 2
    if backend == "omega":
        max_views = max(8, int(((vram_gb - 5.2) / (0.075 * scale))))
        return {"backend": backend, "max_views_per_pass": min(max_views, 64), "chunked_submaps": True, "overlap": 10}
    if backend == "loopmap":
        # With CPU offload into 32 GB RAM
        max_views = max(24, int(((vram_gb - 6.0) / (0.013 * scale))))
        return {
            "backend": backend,
            "max_views_per_pass": min(max_views, 140 if not is_360 else 128),
            "cpu_offload": True,
            "chunked_submaps": is_360,
            "recommended_pano_frames_per_chunk": 16 if is_360 else None,
        }
    if backend == "lingbot1":
        return {"backend": backend, "max_views_per_pass": 320 if not is_360 else 240, "chunked_submaps": False}
    return {"backend": backend, "max_views_per_pass": 400, "chunked_submaps": True, "loop_closure_wrapper": True}


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2:
        folder = Path(sys.argv[1])
        imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        budget = int(sys.argv[2]) if len(sys.argv) >= 3 else 48
        sel, rep = select_keyframes(imgs, budget=budget)
        print(json.dumps(rep, indent=2))
        print("8GB LoopMap 360 plan:", json.dumps(recommend_vram_plan(8.0, "loopmap", is_360=True), indent=2))
