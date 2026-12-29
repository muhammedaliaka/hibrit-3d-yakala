"""Level exposure and white balance between photos using the SAME 3D points, not whole-image averages.

A photo of a dark corner is dark because the corner is dark. Pulling its average towards the other photos
(the old `harmonize`) makes one wall get two brightnesses. Here every COLMAP point seen in several photos
votes for its photos' gain, so only real camera differences (auto exposure, white balance) are removed.

29 Dec corridor, colour spread of the same point between photos: raw 5.2%, old harmonize 5.5%, this 4.3%.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def _observations(rec, img_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Rows: point id, image index, B, G, R (blurred a little so noise and sub-pixel shifts do not count)."""
    ids = sorted(rec.reg_image_ids())

    def one(k_iid):
        k, iid = k_iid
        im = rec.image(iid)
        bgr = cv2.imread(str(img_dir / im.name))
        obs = [(p.point3D_id, p.xy[0], p.xy[1]) for p in im.points2D if p.has_point3D()]
        if bgr is None or not obs:
            return np.zeros((0, 5))
        cam = rec.camera(im.camera_id)
        h, w = bgr.shape[:2]
        g = cv2.GaussianBlur(bgr, (0, 0), max(1.0, 0.0025 * max(h, w))).astype(np.float64)
        o = np.array(obs, dtype=np.float64)
        u = np.clip((o[:, 1] * w / cam.width).astype(int), 0, w - 1)
        v = np.clip((o[:, 2] * h / cam.height).astype(int), 0, h - 1)
        c = g[v, u]
        ok = (c.min(1) > 8) & (c.max(1) < 245)  # clipped lamps and crushed blacks carry no exposure information
        return np.c_[o[ok, 0], np.full(ok.sum(), k), c[ok]]

    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(one, enumerate(ids)))
    return np.concatenate(rows), [rec.image(i).name for i in ids]


def _spread(L: np.ndarray, pi: np.ndarray) -> float:
    n = np.bincount(pi)
    m = np.stack([np.bincount(pi, L[:, c]) / n for c in range(3)], 1)
    k = n[pi] >= 3
    return float(np.abs(L - m[pi])[k].mean()) if k.any() else 0.0


def solve_track_gains(rec, img_dir: Path, max_gain: float = 1.4, prior_obs: float = 3.0) -> tuple[dict[str, np.ndarray], dict]:
    """Returns ({image name: BGR gain}, report). Gains average to 1 so the scene is not made darker or brighter."""
    A, names = _observations(rec, Path(img_dir))
    n_img = len(names)
    unity = {nm: np.ones(3) for nm in names}
    if len(A) < 200 or n_img < 3:
        return unity, {"used": False, "reason": "yeterli ortak nokta yok", "observations": int(len(A))}
    L = np.log(A[:, 2:])
    pi = np.unique(A[:, 0], return_inverse=True)[1]
    ii = A[:, 1].astype(int)
    g, w = np.zeros((n_img, 3)), np.ones(len(A))
    for _ in range(60):
        W = np.maximum(np.bincount(pi, w), 1e-9)
        X = np.stack([np.bincount(pi, w * (L[:, c] - g[ii, c])) / W for c in range(3)], 1)
        r = L - X[pi]
        Wi = np.bincount(ii, w, minlength=n_img) + prior_obs
        g = np.stack([np.bincount(ii, w * r[:, c], minlength=n_img) / Wi for c in range(3)], 1)
        g -= g.mean(0)
        w = 0.03 / np.maximum(np.abs(L - X[pi] - g[ii]).mean(1), 0.03)  # reflections and wrong matches lose their vote
    g = np.clip(g, -np.log(max_gain), np.log(max_gain))
    before, after = _spread(L, pi), _spread(L - g[ii], pi)
    rep = {"used": after < before * 0.98, "spread_before_pct": round(100 * before, 2), "spread_after_pct": round(100 * after, 2),
           "observations": int(len(A)), "gain_min": round(float(np.exp(-g.max())), 3), "gain_max": round(float(np.exp(-g.min())), 3)}
    if not rep["used"]:
        return unity, {**rep, "reason": "kareler zaten tutarli"}
    return {nm: np.exp(-g[k]) for k, nm in enumerate(names)}, rep


def apply_gain(bgr: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Multiply, but roll off towards white so lamps stay white instead of turning grey or tinted."""
    x = bgr.astype(np.float32) / 255.0
    y = x * np.asarray(gain, dtype=np.float32)
    t = np.clip((x.max(axis=2, keepdims=True) - 0.85) / 0.15, 0.0, 1.0)
    return (np.clip(y * (1 - t) + x * t, 0, 1) * 255.0 + 0.5).astype(np.uint8)
