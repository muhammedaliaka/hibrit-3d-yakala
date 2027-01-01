"""The dense second look puts a misplaced photo back and finds a lost one (hybrid/dense_align.py). Known answers, CPU, seconds."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hybrid"))
import dense_align as da  # noqa: E402

N, WRONG, LOST = 16, 5, 9


def room():
    """16 photos in a 6 x 4 x 3 m room, 24 x 24 grid points per photo followed into the others, and the true cameras."""
    import pycolmap as pc

    rng, size = np.random.default_rng(4), np.array([6.0, 4.0, 3.0])
    cam = pc.Camera(model="OPENCV", width=1200, height=1600, params=[800, 800, 600, 800, 0.02, -0.01, 0, 0], camera_id=1)
    pose = []
    for k in range(N):
        y, e = 2 * np.pi * k / N, np.radians(rng.uniform(-15, 15))
        f = np.array([np.cos(y) * np.cos(e), np.sin(y) * np.cos(e), np.sin(e)])
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        R = np.stack([r, np.cross(f, r), f])
        c = size / 2 - 0.9 * f * [1, 1, 0] + rng.uniform(-0.35, 0.35, 3)  # back to the far side, looking across the room
        pose.append(pc.Rigid3d(pc.Rotation3d(R), -R @ c))
    g = (np.arange(24) + 0.5) / 24
    grid = np.stack(np.meshgrid(g * 1200, g * 1600), -1).reshape(-1, 2)

    def wall(k):
        P = pose[k].matrix()
        d = np.c_[cam.cam_from_img(grid), np.ones(len(grid))] @ P[:, :3]
        c = -P[:, :3].T @ P[:, 3]
        t = np.where(d > 0, (size - c) / np.where(d == 0, 1, d), -c / np.where(d == 0, 1, d))
        return c + d * np.where(t > 0, t, np.inf).min(1)[:, None]

    def view(k, X):
        P = pose[k].matrix()
        c = X @ P[:, :3].T + P[:, 3]
        q = np.full((len(X), 2), -1.0)
        ok = (c[:, 2] > 0.1) & (np.abs(c[:, 0]) < c[:, 2]) & (np.abs(c[:, 1]) < 1.3 * c[:, 2])
        q[ok] = cam.img_from_cam(c[ok])
        return q, ok & (q > 2).all(1) & (q < [1198, 1598]).all(1)

    rows, idx, xy = [], [], []
    for i in range(N):
        X = wall(i)
        for j in range(N):
            q, ok = view(j, X)
            if i == j or ok.sum() < 60:
                continue
            q = q[ok] + rng.normal(0, 0.7, (ok.sum(), 2))
            bad = rng.random(len(q)) < 0.08
            q[bad] = rng.uniform([0, 0], [1200, 1600], (bad.sum(), 2))
            rows.append((i, j, len(q)))
            idx.append(np.flatnonzero(ok))
            xy.append(q)
    m = {"pairs": np.array(rows), "idx": np.concatenate(idx), "xy": np.concatenate(xy), "grid": np.repeat(grid[None], N, 0)}
    return m, cam, pose, view, np.concatenate([wall(k)[rng.choice(len(grid), 20)] for k in range(N)])


def first_map(cam, pose, view, X, names):
    """What the corner matcher left behind: photo WRONG stands beside its place and ties to almost nothing, photo LOST is missing."""
    import pycolmap as pc

    rng, rec, pix, tracks = np.random.default_rng(1), pc.Reconstruction(), {k: [] for k in range(N) if k != LOST}, []
    for p in X:
        el = []
        for k in pix:
            q, ok = view(k, p[None])
            if ok[0] and k != WRONG:
                el.append((k, len(pix[k])))
                pix[k].append(q[0] + rng.normal(0, 0.4, 2))
        tracks.append(el)
    rec.add_camera_with_trivial_rig(cam)
    for k, q in pix.items():
        t = pose[k]
        if k == WRONG:
            t = pc.Rigid3d(pc.Rotation3d(np.radians([1.0, 2.5, 0.5])), [0.12, 0.03, -0.1]) * t
        rec.add_image_with_trivial_frame(pc.Image(name=names[k], points2D=pc.Point2DList([pc.Point2D(x) for x in q]), camera_id=1, image_id=k + 1), t)
    for p, el in zip(X, tracks):
        if len(el) >= 3:
            rec.add_point3D(p, pc.Track([pc.TrackElement(k + 1, n) for k, n in el]))
    rec.update_point_3d_errors()
    return rec


def off(rec, names, pose):
    """{photo: (cm, degrees) away from the truth} after laying both maps on top of each other."""
    import pycolmap as pc

    im = {rec.image(i).name: rec.image(i) for i in rec.reg_image_ids()}
    good = [k for k in range(N) if k not in (WRONG, LOST)]
    true = lambda k: pose[k].inverse().translation
    s = pc.estimate_sim3d(np.array([im[names[k]].projection_center() for k in good]), np.array([true(k) for k in good]))
    out = {}
    for k in range(N):
        if names[k] in im:
            T = im[names[k]].cam_from_world()
            R = T.rotation.matrix() @ s.rotation.matrix().T
            out[k] = float(100 * np.linalg.norm(s * T.inverse().translation - true(k))), float(np.degrees(np.arccos(np.clip((np.trace(R @ pose[k].rotation.matrix().T) - 1) / 2, -1, 1))))
    return out


def main():
    names = [f"photo_{k:04d}.jpg" for k in range(N)]
    m, cam, pose, view, X = room()
    rec = first_map(cam, pose, view, X, names)
    before = off(rec, names, pose)
    new, report = da.refine(rec, m, names, {}, {n: 1 for n in names}, log=lambda *a: None)
    after = off(new, names, pose)
    assert before[WRONG][0] > 10 and LOST not in before
    assert len(after) == N and max(a for a, _ in after.values()) < 1.0 and max(b for _, b in after.values()) < 0.25, after
    assert {x["photo"] for x in report["moved"]} == {names[WRONG], names[LOST]}, report["moved"]
    print(f"[PASS] v687_dense_replace: {before[WRONG][0]:.0f} cm / {before[WRONG][1]:.1f} derece kayik foto {after[WRONG][0]:.2f} cm'ye indi, kayip foto {after[LOST][0]:.2f} cm ile yerlesti, digerleri yerinde")

    # The judge: details that took no part must prefer the repaired map, and must refuse the way back
    pairs, rng = [], np.random.default_rng(8)
    for i, j in [(a, b) for a in range(N) for b in range(a + 1, N)]:
        (p, a), (q, b) = view(i, X), view(j, X)
        if (a & b).sum() >= 12:
            pairs.append((i, j, np.c_[p, q][a & b] + rng.normal(0, 0.5, ((a & b).sum(), 4))))
    old_e, new_e = da.independent_error(rec, names, pairs), da.independent_error(new, names, pairs)
    yes, r = da.better(old_e, new_e, N - 1, N)
    no, _ = da.better(new_e, old_e, N, N - 1)
    assert yes and not no and r["far_pairs"][0] > r["far_pairs"][1] == 0, r
    print(f"[PASS] v687_independent_judge: {r['pairs']} ciftte 3 px'ten uzak olan {r['far_pairs'][0]} -> {r['far_pairs'][1]}; ters yon reddedildi")

    # Nothing may be fetched from the internet unless it was asked for
    import os
    import tempfile

    import torch

    with tempfile.TemporaryDirectory() as empty:
        old = torch.hub.get_dir()
        torch.hub.set_dir(empty)
        model, why = da.load_matcher()
        torch.hub.set_dir(old)
        assert model is None and why and not os.listdir(empty), why
    print(f"[PASS] v687_no_silent_download: model yoksa indirmeden atlandi ({why})")


if __name__ == "__main__":
    main()
