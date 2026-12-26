"""Quantitative weakness analyzer for FeedForward COLMAP exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def load_cameras(path: Path) -> list[dict]:
    cams = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        cid = int(p[0])
        model = p[1]
        w, h = int(p[2]), int(p[3])
        params = [float(x) for x in p[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[:4]
        elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        else:
            fx = params[0]
            fy = params[1] if len(params) > 1 else params[0]
            cx = params[2] if len(params) > 2 else w / 2
            cy = params[3] if len(params) > 3 else h / 2
        cams.append(dict(id=cid, model=model, w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy, params=params))
    return cams


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def load_images(path: Path) -> list[dict]:
    imgs = []
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    for line in lines:
        p = line.split()
        # image lines start with numeric id and end with an image filename
        if len(p) >= 10 and p[0].isdigit() and "." in p[9]:
            iid = int(p[0])
            q = np.array([float(x) for x in p[1:5]], dtype=np.float64)
            t = np.array([float(x) for x in p[5:8]], dtype=np.float64)
            cid = int(p[8])
            name = p[9]
            R_w2c = qvec_to_rotmat(q)
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R_w2c.T
            c2w[:3, 3] = -R_w2c.T @ t
            imgs.append(dict(id=iid, cid=cid, name=name, q=q, t=t, c2w=c2w))
    return imgs


def analyze(dataset_dir: Path) -> dict:
    sparse = dataset_dir / "sparse" / "0"
    cams = load_cameras(sparse / "cameras.txt")
    imgs = load_images(sparse / "images.txt")
    meta_path = dataset_dir / "feedforward.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    fx = np.array([c["fx"] for c in cams])
    fy = np.array([c["fy"] for c in cams])
    cx = np.array([c["cx"] for c in cams])
    cy = np.array([c["cy"] for c in cams])
    aspect = fx / fy

    centers = np.stack([im["c2w"][:3, 3] for im in imgs])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    rot_diffs = []
    for a, b in zip(imgs[:-1], imgs[1:]):
        tr = np.trace(a["c2w"][:3, :3].T @ b["c2w"][:3, :3])
        rot_diffs.append(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))
    rot_diffs = np.array(rot_diffs)

    # Detect spatial revisits (potential loop closures!) separated by >= 12 frames
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    med_step = float(np.median(steps)) if len(steps) else 1.0
    revisits = []
    for i in range(len(imgs)):
        for j in range(i + 12, len(imgs)):
            if dists[i, j] < max(med_step * 2.5, 1e-6):
                tr = np.trace(imgs[i]["c2w"][:3, :3].T @ imgs[j]["c2w"][:3, :3])
                ang = float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))
                if ang < 40.0:
                    revisits.append((i + 1, j + 1, float(dists[i, j]), ang))

    # Count empty observation lines
    obs_nonempty = 0
    lines = [l for l in (sparse / "images.txt").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    for idx in range(1, len(lines), 2):
        if lines[idx].strip():
            obs_nonempty += 1

    report = {
        "dataset": dataset_dir.name,
        "backend": meta.get("backend"),
        "gpu_source": meta.get("gpu"),
        "peak_vram_gib": meta.get("peak_allocated_gib"),
        "inference_sec": meta.get("inference_seconds"),
        "num_cameras_entries": len(cams),
        "num_images": len(imgs),
        "images_with_2d_tracks": obs_nonempty,
        "fx_mean": float(fx.mean()),
        "fx_std": float(fx.std()),
        "fx_min_max": [float(fx.min()), float(fx.max())],
        "fx_rel_spread_pct": float((fx.max() - fx.min()) / fx.mean() * 100.0),
        "fy_mean": float(fy.mean()),
        "fy_std": float(fy.std()),
        "fx_over_fy_mean": float(aspect.mean()),
        "fx_over_fy_min_max": [float(aspect.min()), float(aspect.max())],
        "principal_point_spread_px": [float(cx.max() - cx.min()), float(cy.max() - cy.min())],
        "median_step": med_step,
        "max_step": float(steps.max()) if len(steps) else 0.0,
        "max_rot_jump_deg": float(rot_diffs.max()) if len(rot_diffs) else 0.0,
        "median_rot_step_deg": float(np.median(rot_diffs)) if len(rot_diffs) else 0.0,
        "potential_loop_pairs": len(revisits),
        "refinement_applied": bool((meta.get("refinement") or {}).get("applied", False)),
    }
    return report


if __name__ == "__main__":
    target = Path(sys.argv[1])
    r = analyze(target)
    print(json.dumps(r, indent=2, ensure_ascii=False))
