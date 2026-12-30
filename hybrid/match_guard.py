"""Keeps repeating patterns from putting photos in the wrong place.

A carpet with dots or a printed wall looks the same everywhere, so photos of two different corners can share 500 "matches".
Bundle adjustment then ends with a small pixel error and a wrong room. Three independent facts stop that:
  1. A match is evidence only when the detail is unique in its own photo (guard_pair).
  2. The phone knows where it looked: compass heading and gravity are saved with each photo (phone_rotation).
  3. Photos that turned out differently than the phone felt are cut loose and solved again (check_reconstruction).
Photos taken with the phone lying on its side are turned upright before matching, because the features are not rotation proof.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_UNIQUE = 30  # matches on one-of-a-kind details a pair needs; false pairs had 0-15, neighbours 47-1200
MIN_WEAK = 12  # enough only for a photo that has no better link, and only next to a model that is already checked
MAX_LOOK_DEG = 95.0  # wider apart than this, two ultra-wide photos share next to nothing
MAX_TURN_DEG = 50.0  # compass drift indoors stayed below 51 degrees


def _deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def phone_up(meta: dict) -> np.ndarray | None:
    """World 'up' in camera axes (x right, y down, z forward) of the stored picture, from the photo's telemetry."""
    t = (meta or {}).get("telemetry") or {}
    num = lambda *k: all(isinstance(t.get(x), (int, float)) and np.isfinite(t[x]) for x in k)
    if num("camElevDeg", "camRollDeg"):
        e, r = np.radians([t["camElevDeg"], t["camRollDeg"]])
        return np.array([np.cos(e) * np.sin(r), -np.cos(e) * np.cos(r), np.sin(e)])
    if meta and meta.get("source") == "camera2" and num("pitchDeg", "tiltDeg"):  # the browser stores other angles under these names
        p, g = np.radians([t["pitchDeg"], t["tiltDeg"]])
        return np.array([np.sin(g), -np.cos(g) * np.cos(p), -np.cos(g) * np.sin(p)])
    return None


def phone_rotation(meta: dict) -> np.ndarray | None:
    """world_from_camera with rows east, north, up; None when the phone looked straight up or down (heading undefined)."""
    up, t = phone_up(meta), (meta or {}).get("telemetry") or {}
    az = t.get("camAzDeg") if isinstance(t.get("camAzDeg"), (int, float)) else t.get("alphaDeg") if (meta or {}).get("source") == "camera2" else None
    if up is None or not isinstance(az, (int, float)):
        return None
    f = np.array([0.0, 0.0, 1.0]) - up[2] * up
    n = np.linalg.norm(f)
    if n < 0.25:
        return None
    f, a = f / n, np.radians(az)
    r = np.cross(f, up)
    return np.stack([np.sin(a) * f + np.cos(a) * r, np.cos(a) * f - np.sin(a) * r, up])


def quarter_turns(up: np.ndarray | None) -> int:
    """How many np.rot90 steps bring the picture's top closest to 'up'."""
    if up is None or np.hypot(up[0], up[1]) < 0.35:
        return 0
    return int(np.round(np.arctan2(up[0], -up[1]) / (np.pi / 2))) % 4


def unturn(xy: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """Pixel positions in np.rot90(picture, k) -> positions in the w x h picture itself (corner-based coordinates)."""
    x, y = xy[:, 0], xy[:, 1]
    return np.stack([(x, y), (w - y, x), (w - x, h - y), (y, h - x)][k], axis=1)


def look_alike(desc, xy, apart: float = 40.0):
    """Per keypoint: similarity of the most similar detail elsewhere in the same photo (torch, unit descriptors)."""
    import torch

    sim = desc @ desc.T
    sim[torch.cdist(xy, xy) < apart] = -1
    return sim.max(1).values


def quick_links(da, db, aa, ab) -> int:
    """Cheap look before the slow matcher: mutual nearest details that beat the look-alikes of both photos (torch)."""
    import torch

    sim = da @ db.T
    s, j = sim.max(1)
    ok = sim.max(0).indices[j] == torch.arange(len(da), device=da.device)
    return int((ok & ((2 - 2 * s) < 0.81 * (2 - 2 * torch.maximum(aa, ab[j])).clamp_min(1e-6))).sum())


def candidate_pairs(rots: list, seq: int = 3, max_look: float = MAX_LOOK_DEG) -> list[tuple[int, int]]:
    """Every pair that can see the same thing according to the phone, plus close neighbours in time."""
    out = []
    for i in range(len(rots)):
        for j in range(i + 1, len(rots)):
            known = rots[i] is not None and rots[j] is not None
            if j - i <= seq or not known or rots[i][:, 2] @ rots[j][:, 2] >= np.cos(np.radians(max_look)):
                out.append((i, j))
    return out


def guard_pair(xa, xb, sim, alike, fa: float, fb: float, ca, cb, Ra=None, Rb=None, px: float = 3.0, min_unique: int = MIN_UNIQUE):
    """(indices of the trustworthy matches, "tamam" or "zayif") of a pair, or (None, reason).

    sim: similarity of the two details, alike: similarity of the best look-alike inside one of the two photos.
    The geometry is found from one-of-a-kind details only; repeated ones may join when they agree with it.
    """
    u = (2 - 2 * sim) < 0.64 * np.clip(2 - 2 * alike, 1e-6, None)  # Lowe's ratio 0.8 against the photo's own look-alikes
    if u.sum() < MIN_WEAK:
        return None, "desen"
    F, q = cv2.findFundamentalMat(xa[u], xb[u], cv2.FM_RANSAC, px, 0.9999)
    if F is None or F.shape != (3, 3) or q.sum() < 0.6 * min(min_unique, u.sum()):
        return None, "geometri"
    if Ra is not None and Rb is not None:
        if Ra[:, 2] @ Rb[:, 2] < np.cos(np.radians(MAX_LOOK_DEG)):
            return None, "yon"
        na, nb = (xa[u] - ca) / fa, (xb[u] - cb) / fb
        c = []
        E, _ = cv2.findEssentialMat(na, nb, np.eye(3), cv2.RANSAC, 0.999, 0.01)
        if E is not None and E.shape == (3, 3):
            c += list(cv2.decomposeEssentialMat(E)[:2])
        H, qh = cv2.findHomography(na, nb, cv2.RANSAC, 0.015)
        if H is not None and qh.sum() > 0.5 * u.sum():  # a flat wall or a turn on the spot: E alone is ambiguous
            c += list(cv2.decomposeHomographyMat(H, np.eye(3))[1])
        if c and min(_deg(R @ (Rb.T @ Ra).T) for R in c) > MAX_TURN_DEG:
            return None, "donus"
    ha, hb = np.c_[xa, np.ones(len(xa))], np.c_[xb, np.ones(len(xb))]
    la, lb = ha @ F.T, hb @ F
    err = (hb * la).sum(1) ** 2 / (la[:, 0] ** 2 + la[:, 1] ** 2 + lb[:, 0] ** 2 + lb[:, 1] ** 2 + 1e-12)
    ok = np.flatnonzero(err < px**2)
    return (ok, "tamam" if u.sum() >= min_unique else "zayif") if len(ok) >= 16 else (None, "geometri")


def split_by_phone(cams: dict, rots: dict, shared: dict, order: list, tol: float = 40.0) -> tuple[list[set], list[tuple[str, str]]]:
    """Groups of photos that agree with the phone among themselves (largest first) and the links that hold the groups wrongly.

    Only turns between two photos are compared: the compass drifts slowly through a session, a misplaced photo jumps.
    cams: name -> cam_from_world 3x3, shared: {(name, name): 3D points seen by both}, order: names in capture order.
    """
    names = [n for n in order if n in cams and rots.get(n) is not None]
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    turn = lambda a, b: _deg(cams[b] @ cams[a].T @ (rots[b].T @ rots[a]).T)
    links = [(a, b) for (a, b), c in shared.items() if c >= 30 and a in parent and b in parent]
    for a, b in links + [(a, b) for k in (1, 2) for a, b in zip(names, names[k:])]:
        if turn(a, b) < tol:
            parent[root(a)] = root(b)
    groups: dict = {}
    for n in names:
        groups.setdefault(root(n), set()).add(n)
    out = sorted(groups.values(), key=len, reverse=True)
    bad = [(a, b) for (a, b), c in shared.items() if c > 0 and a in parent and b in parent and root(a) != root(b) and turn(a, b) >= tol]
    return out, bad


def check_reconstruction(rec, rots: dict, order: list) -> tuple[list[str], list[tuple[str, str]]]:
    """(photos in the wrong place, links to cut) of a pycolmap reconstruction."""
    im = {i: rec.image(i) for i in rec.reg_image_ids()}
    cams = {v.name: v.cam_from_world().matrix()[:, :3] for v in im.values()}
    shared: dict = {}
    for p in rec.points3D.values():
        q = sorted({im[e.image_id].name for e in p.track.elements if e.image_id in im})
        for k, a in enumerate(q):
            for b in q[k + 1 :]:
                shared[(a, b)] = shared.get((a, b), 0) + 1
    groups, bad = split_by_phone(cams, rots, shared, order)
    return sorted(n for g in groups[1:] for n in g), bad
