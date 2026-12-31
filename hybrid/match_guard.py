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
MIN_WEAK = 12  # used only when the strong links leave photos out, and checked against the phone again
MAX_LOOK_DEG = 95.0  # wider apart than this, two ultra-wide photos share next to nothing
MAX_TURN_DEG = 50.0  # compass drift indoors stayed below 51 degrees
NEAR_TURN_DEG = 25.0  # between two photos taken seconds apart there is hardly any drift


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


def guard_pair(xa, xb, sim, alike, fa: float, fb: float, ca, cb, Ra=None, Rb=None, px: float = 3.0, min_unique: int = MIN_UNIQUE, near: bool = False):
    """(indices of the trustworthy matches, "tamam", "zayif" or "komsu") of a pair, or (None, reason).

    near: taken right after each other. Such photos may lean on a plain wall's repeating details, if the phone (when it is known) agrees closely.

    sim: similarity of the two details, alike: similarity of the best look-alike inside one of the two photos.
    The geometry is found from one-of-a-kind details only; repeated ones may join when they agree with it.
    """
    u = (2 - 2 * sim) < 0.64 * np.clip(2 - 2 * alike, 1e-6, None)  # Lowe's ratio 0.8 against the photo's own look-alikes
    count, tol = int(u.sum()), MAX_TURN_DEG
    if count < MIN_WEAK:
        if not near or len(u) < 40:
            return None, "desen"
        u, tol = np.ones(len(u), bool), NEAR_TURN_DEG
    F, q = cv2.findFundamentalMat(xa[u], xb[u], cv2.FM_RANSAC, px, 0.9999)
    if F is None or F.shape != (3, 3) or q.sum() < 0.6 * min(min_unique, u.sum()):
        return None, "geometri"
    if Ra is not None and Rb is not None:
        if abs(np.arcsin(np.clip(Ra[2, 2], -1, 1)) - np.arcsin(np.clip(Rb[2, 2], -1, 1))) > np.radians(30):
            tol = max(tol, 75.0)  # pointed at the ceiling, the compass is up to 65 degrees off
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
        if c and min(_deg(R @ (Rb.T @ Ra).T) for R in c) > tol:
            return None, "donus"
    ha, hb = np.c_[xa, np.ones(len(xa))], np.c_[xb, np.ones(len(xb))]
    la, lb = ha @ F.T, hb @ F
    err = (hb * la).sum(1) ** 2 / (la[:, 0] ** 2 + la[:, 1] ** 2 + lb[:, 0] ** 2 + lb[:, 1] ** 2 + 1e-12)
    ok = np.flatnonzero(err < px**2)
    if len(ok) < 16:
        return None, "geometri"
    return ok, "tamam" if count >= min_unique else "zayif" if count >= MIN_WEAK else "komsu"


def split_by_phone(cams: dict, rots: dict, shared: dict, order: list) -> tuple[list[set], list[tuple[str, str]]]:
    """Groups of photos that agree with the phone (largest first; every further group is misplaced) and the links to cut.

    Only turns between two photos are compared, because the compass itself drifts and depends on how the phone is held:
      - photos taken seconds apart and equally high agree within a few degrees, misplaced ones jump by 60-170;
      - photos that share 3D points agree within 45 degrees, or 75 between wall and ceiling: pointed up, the compass is up
        to 65 degrees off.
    A group is judged by the majority of its votes, never by a single link: a chain of half-right links joins anything.
    cams: name -> cam_from_world 3x3, shared: {(name, name): 3D points seen by both}, order: names in capture order.
    """
    names = [n for n in order if n in cams and rots.get(n) is not None]
    n = len(names)
    if n < 2:
        return [set(names)], []
    at = {x: k for k, x in enumerate(names)}
    T = np.stack([rots[x] @ cams[x] for x in names])  # the same matrix for all photos when phone and solution agree
    turn = np.degrees(np.arccos(np.clip((np.einsum("aij,bij->ab", T, T) - 1) / 2, -1, 1)))
    elev = np.degrees(np.arcsin(np.clip([rots[x][2, 2] for x in names], -1, 1)))
    when = np.array([order.index(x) for x in names])
    pts = np.zeros((n, n))
    for (a, b), c in shared.items():
        if a in at and b in at:
            pts[at[a], at[b]] = pts[at[b], at[a]] = c
    level = np.abs(elev[:, None] - elev) < 30
    limit = np.where(level, 45.0, 75.0)
    soon = (np.abs(when[:, None] - when) <= 4) & level
    seen = np.where(pts >= 30, np.minimum(1.0, pts / 100), 0.0)
    yes = soon * (turn < 35) + seen * (turn < limit)
    no = soon * (turn > 50) + seen * (turn >= limit)
    np.fill_diagonal(yes, 0), np.fill_diagonal(no, 0)

    # Undisputed neighbours first, then the groups whose votes are mostly in favour
    group = [[k] for k in range(n)]
    Y, N = yes.copy(), no.copy()
    while len(group) > 1:
        share = np.where(Y > N, Y / (Y + N + 1e-9) + 1e-4 * np.minimum(Y, 100), 0)
        a, b = sorted(np.unravel_index(share.argmax(), share.shape))
        if share[a, b] <= 0:
            break
        group[a] += group.pop(b)
        for M in (Y, N):
            M[a] += M[b]
            M[:, a] += M[:, b]
            M[a, a] = 0
        Y, N = (np.delete(np.delete(M, b, 0), b, 1) for M in (Y, N))
    group.sort(key=len, reverse=True)
    main = set(group[0])
    for g in group[1:]:  # no votes against them: nothing is known, so they stay
        if no[np.ix_(g, sorted(main))].sum() <= yes[np.ix_(g, sorted(main))].sum():
            main |= set(g)

    # A small tight group can slip in with others: ask everybody else about each one separately
    tight = (soon | (pts >= 30)) & (turn < 15)
    left, parts = set(main), []
    while left:
        part, todo = set(), [left.pop()]
        while todo:
            k = todo.pop()
            part.add(k)
            more = set(np.flatnonzero(tight[k]).tolist()) & left
            left -= more
            todo += more
        parts.append(part)
    for part in sorted(parts, key=len)[:-1]:
        rest = sorted(main - part)
        if len(part) < len(rest) and no[np.ix_(sorted(part), rest)].sum() > yes[np.ix_(sorted(part), rest)].sum():
            main -= part
    out = [main] + [set(g) - main for g in group if set(g) - main]
    # Whatever holds a misplaced group where it is must be false, at any angle; its true links could not form points there
    bad = [
        (names[a], names[b]) for a in range(n) for b in range(a + 1, n)
        if (a in main) != (b in main) and (pts[a, b] >= 15 or (pts[a, b] > 0 and turn[a, b] >= limit[a, b]))
    ]
    return [{names[k] for k in g} for g in out], bad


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


def judge_pairs(raw: list, xy: dict, names: list, f_px: dict, centre: dict, rots: dict, near: int = 3) -> tuple[dict, dict]:
    """Rule 1 and 2 for every matched pair, on all processor cores. raw: (i, j, matches, similarity, look-alike similarity).

    Returns {"tamam" | "zayif" | "komsu": [(name, name, matches)]} and the count of every verdict.
    """
    from concurrent.futures import ThreadPoolExecutor

    def one(p):
        i, j, m, sim, alike = p
        a, b = names[i], names[j]
        ok, why = guard_pair(xy[a][m[:, 0]], xy[b][m[:, 1]], sim, alike, f_px[a], f_px[b], centre[a], centre[b], rots.get(a), rots.get(b), near=j - i <= near)
        return a, b, None if ok is None else m[ok].astype(np.uint32), why

    out: dict = {"tamam": [], "zayif": [], "komsu": []}
    stats: dict = {}
    with ThreadPoolExecutor() as pool:
        for a, b, m, why in pool.map(one, raw):
            stats[why] = stats.get(why, 0) + 1
            if m is not None:
                out[why].append((a, b, m))
    return out, stats


def round_score(good: int, wrong: int) -> tuple:
    """A misplaced photo bends the map around it, so a clean round beats one with a few more photos and as many wrong ones."""
    return good - wrong, good


def drop_photos(rec, names, folder):
    """Take the named photos out and save the map to `folder`; later steps must read this copy, not the solver's own files."""
    import shutil
    from pathlib import Path

    ids = {rec.image(i).name: rec.image(i).frame_id for i in rec.reg_image_ids()}
    for n in names:
        rec.deregister_frame(ids[n])
    shutil.rmtree(folder, ignore_errors=True)
    Path(folder).mkdir(parents=True)
    rec.write(str(folder))
    return rec


def solve(db_path, img_dir, work, links: dict, ids: dict, rots: dict, names: list, options, enough: float = 0.95, log=print):
    """Incremental mapping that starts from the safest links and adds weaker ones only while photos are missing.

    Every round is checked against the phone; links that hold photos in the wrong place are cut and the round is repeated.
    The best round_score wins. Returns (maps, folder of the maps, report).
    """
    import shutil
    from pathlib import Path

    import pycolmap as pc

    phone = sum(rots.get(n) is not None for n in names) >= 5
    best, report = None, []
    cut: set = set()  # a link found false stays out of the later rounds
    for level, kinds in enumerate((("tamam",), ("tamam", "komsu"), ("tamam", "komsu", "zayif"))):
        use = [x for k in kinds for x in links.get(k, [])]
        if not use or (level and not links.get(kinds[-1])):
            continue
        for attempt in range(4):
            use = [x for x in use if (x[0], x[1]) not in cut]
            folder = Path(work) / f"maps_{level}_{attempt}"
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            db = pc.Database.open(str(db_path))
            db.clear_matches()
            db.clear_two_view_geometries()
            for a, b, m in use:
                db.write_matches(ids[a], ids[b], m)
            db.close()
            txt = Path(work) / "pairs.txt"
            txt.write_text("\n".join(f"{a} {b}" for a, b, _ in use) + "\n", encoding="utf-8")
            pc.verify_matches(str(db_path), str(txt))
            maps = pc.incremental_mapping(str(db_path), str(img_dir), str(folder), options=options)
            found = [check_reconstruction(m, rots, names) if phone else ([], []) for m in maps.values()]
            good = max((m.num_reg_images() - len(w) for m, (w, _) in zip(maps.values(), found)), default=0)
            wrong = sum(len(w) for w, _ in found)
            log(f"      [Kademe {level + 1}.{attempt + 1}] {'+'.join(kinds)}: {len(use)} cift, dogru yerlesen {good}/{len(names)}, telefonla celisen {wrong}, harita {len(maps)}")
            report.append({"level": level + 1, "links": len(use), "good": good, "wrong": wrong, "maps": sorted((m.num_reg_images() for m in maps.values()), reverse=True)})
            if maps and (best is None or round_score(good, wrong) > best[0]):
                best = (round_score(good, wrong), maps, folder)
            have = {(a, b) for a, b, _ in use}
            new = {x for _, bad in found for a, b in bad for x in ((a, b), (b, a))} & have
            if not new:
                break
            cut |= new
        if best and best[0][1] >= enough * len(names):
            break
    if best is None:
        raise RuntimeError("Kamera hizalama başarısız oldu!")
    return best[1], best[2], report
