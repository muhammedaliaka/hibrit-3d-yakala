"""A made-up room as a ready COLMAP package, to run the whole notebook without any private photo.

  python benchmarks/make_synthetic_room.py /content/SENTETIK_ODA.zip

Known truth: exact cameras (slight lens distortion), exact points, small per-photo exposure changes.
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

HALF = np.array([2.0, 1.35, 2.5])  # room half size in metres, y points down as in COLMAP
BOX_LO, BOX_HI = np.array([-0.5, 0.55, -0.6]), np.array([0.5, 1.35, 0.6])  # a cabinet on the floor


def surface_colour(p: np.ndarray, axis: np.ndarray, tex: list[np.ndarray]) -> np.ndarray:
    """Colour of surface points; every wall has its own pattern so that directions are distinguishable."""
    out = np.zeros_like(p)
    face = 2 * axis + (np.take_along_axis(p, axis[:, None], 1)[:, 0] > 0)
    for f in range(6):
        m = face == f
        u, v = [k for k in range(3) if k != f // 2]
        t = tex[f]
        out[m] = t[(p[m][:, u] * 180).astype(int) % len(t), (p[m][:, v] * 180).astype(int) % len(t)]
    return out


def cast(o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest hit from inside the room: distance along `d` and the axis of the face that was hit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t_room = np.where(d > 0, (HALF - o) / d, (-HALF - o) / d)
        a, b = (BOX_LO - o) / d, (BOX_HI - o) / d
    t_room[~np.isfinite(t_room)] = np.inf
    t, axis = t_room.min(1), t_room.argmin(1)
    near, far = np.minimum(a, b), np.maximum(a, b)
    hit = (near.max(1) < far.min(1)) & (near.max(1) > 0)
    return np.where(hit, near.max(1), t), np.where(hit, near.argmax(1), axis)


def build(out_zip: Path, n: int = 36, w: int = 1200, h: int = 900, seed: int = 0) -> dict:
    r = np.random.default_rng(seed)
    tex = []
    for _ in range(6):
        im = sum(cv2.resize(r.uniform(-1, 1, (k, k, 3)), (900, 900), interpolation=cv2.INTER_CUBIC) * a for k, a in ((6, 40), (45, 28), (300, 14)))
        tex.append(np.clip(im + r.uniform(90, 175, 3), 0, 255))
    f, dist = 0.62 * w, np.array([-0.05, 0.012, 0.0, 0.0])
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    grid = np.stack(np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), -1).reshape(-1, 1, 2)
    rays = np.c_[cv2.undistortPoints(grid, K, dist).reshape(-1, 2), np.ones(w * h)]
    poses = []
    for i in range(n):
        a = 2 * np.pi * i / n
        o = np.array([1.15 * np.sin(a), -0.25 + 0.2 * np.sin(5 * a), 1.45 * np.cos(a)])
        look = np.array([np.sin(a + 0.9), 0.35 * np.sin(3 * a), np.cos(a + 0.9)])
        z = look / np.linalg.norm(look)
        x = np.cross([0, 1.0, 0], z)
        x /= np.linalg.norm(x)
        poses.append((np.stack([x, np.cross(z, x), z]), o))
    # Points lie on the surfaces; a photo observes one only when nothing is in front of it
    d = r.normal(size=(9000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o0 = np.array([p[1] for p in poses])[r.integers(0, n, len(d))]
    t, ax = cast(o0, d)
    P = o0 + t[:, None] * d
    rgb = surface_colour(P, ax, tex)
    tracks: list[list[tuple[int, int]]] = [[] for _ in P]
    lines = []
    for i, (R, o) in enumerate(poses):
        v = P - o
        far = np.linalg.norm(v, axis=1)
        c = v @ R.T
        seen = (c[:, 2] > 0.2) & (cast(np.repeat(o[None], len(P), 0), v / far[:, None])[0] > far - 0.01)
        uv = np.full((len(P), 2), -1.0)
        uv[seen] = cv2.projectPoints(c[seen], np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
        ids = np.flatnonzero((uv > 1).all(1) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1))
        uv = uv + r.normal(0, 0.3, uv.shape)
        for k, j in enumerate(ids):
            tracks[j].append((i + 1, k))
        lines.append((ids, uv[ids]))
    keep = np.array([len(t) >= 3 for t in tracks])
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "images").mkdir()
        (root / "sparse" / "0").mkdir(parents=True)
        txt = []
        for i, (R, o) in enumerate(poses):
            dw = rays @ R
            t, ax = cast(np.repeat(o[None], len(dw), 0), dw)
            im = surface_colour(o + t[:, None] * dw, ax, tex) * r.uniform(0.92, 1.08) + r.normal(0, 3, (w * h, 3))
            cv2.imwrite(str(root / "images" / f"s_{i:04d}.jpg"), np.clip(im, 0, 255).reshape(h, w, 3).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
            q = np.zeros(4)
            q[1:] = cv2.Rodrigues(R)[0][:, 0]
            ang = np.linalg.norm(q[1:])
            q[1:] *= np.sin(ang / 2) / max(ang, 1e-12)
            q[0] = np.cos(ang / 2)
            ids, uv = lines[i]
            txt.append(" ".join(map(str, [i + 1, *q, *(-R @ o), 1, f"s_{i:04d}.jpg"])))
            txt.append(" ".join(f"{a:.3f} {b:.3f} {j + 1 if keep[j] else -1}" for j, (a, b) in zip(ids, uv)))
        sp = root / "sparse" / "0"
        (sp / "cameras.txt").write_text(f"1 OPENCV {w} {h} {f} {f} {w / 2} {h / 2} " + " ".join(map(str, dist)) + "\n")
        (sp / "images.txt").write_text("\n".join(txt) + "\n")
        (sp / "points3D.txt").write_text("".join(
            f"{j + 1} {P[j, 0]} {P[j, 1]} {P[j, 2]} {int(rgb[j, 0])} {int(rgb[j, 1])} {int(rgb[j, 2])} 0.4 " + " ".join(f"{a} {b}" for a, b in tracks[j]) + "\n"
            for j in np.flatnonzero(keep)))
        with zipfile.ZipFile(out_zip, "w") as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(root).as_posix())
    return {"photos": n, "points": int(keep.sum()), "mb": round(out_zip.stat().st_size / 1e6, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--photos", type=int, default=36)
    ap.add_argument("--width", type=int, default=1200)
    a = ap.parse_args()
    print(build(a.out, a.photos, a.width, a.width * 3 // 4))
