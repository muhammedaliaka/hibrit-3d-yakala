"""Repeating patterns must not put photos in the wrong place (hybrid/match_guard.py). Known answers, CPU, seconds."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hybrid"))
import match_guard as mg  # noqa: E402


def cam(yaw, elev=0.0, roll=0.0):
    """world_from_camera (east, north, up) of a camera looking to compass 'yaw', with the phone rolled."""
    y, e, r = np.radians([yaw, elev, roll])
    f = np.array([np.sin(y) * np.cos(e), np.cos(y) * np.cos(e), np.sin(e)])
    right = np.array([np.cos(y), -np.sin(y), 0.0])
    down = np.cross(f, right)
    return np.stack([np.cos(r) * right + np.sin(r) * down, -np.sin(r) * right + np.cos(r) * down, f], axis=1)


def camera2_meta(R, yaw):
    """What the phone app stores for that camera: gravity as pitch and tilt, the look direction as heading."""
    up = R[2]
    dev = np.array([up[0], -up[1], -up[2]])
    return {"source": "camera2", "telemetry": {"pitchDeg": float(np.degrees(np.arctan2(dev[2], dev[1]))), "tiltDeg": float(np.degrees(np.arctan2(dev[0], np.hypot(dev[1], dev[2])))), "alphaDeg": yaw}}


def test_dropped_photos_stay_out():
    """The camera-model step reads its map from disk; the dropped photos must be missing there and in what it writes."""
    import tempfile

    import pycolmap as pc
    from camera_model_select import select_best_camera_model

    opts = pc.SyntheticDatasetOptions()
    opts.num_rigs, opts.num_cameras_per_rig, opts.num_frames_per_rig, opts.num_points3D = 1, 1, 12, 300
    pc.set_random_seed(0)
    rec = pc.synthesize_dataset(opts)
    names = sorted(rec.image(i).name for i in rec.reg_image_ids())
    with tempfile.TemporaryDirectory() as tmp:
        clean, out = Path(tmp) / "temiz", Path(tmp) / "secim"
        mg.drop_photos(rec, names[3:5], clean)
        select_best_camera_model(clean, prune_px=2.0, refine_pp=False, out_dir=out)
        for d in (clean, out):
            r = pc.Reconstruction(str(d))
            assert sorted(r.image(i).name for i in r.reg_image_ids()) == names[:3] + names[5:], d.name
    assert mg.round_score(66, 0) > mg.round_score(67, 3) > mg.round_score(57, 0)
    print("[PASS] v684_dropped_photos: cikarilan 2 fotograf kamera seciminden sonra geri gelmedi, temiz tur yanlis iceren tura tercih edildi")


def main():
    rng = np.random.default_rng(3)
    # 1. The phone angles give back the camera, held upright or sideways, looking up or down; v3.6 fields say the same
    worst = 0.0
    for yaw, e, r in [(0, 0, 0), (75, 10, 0), (200, -40, 0), (310, 35, 90), (120, -30, -90), (45, 55, 180)]:
        R = cam(yaw, e, r)
        worst = max(worst, mg._deg(mg.phone_rotation(camera2_meta(R, yaw)).T @ R))
        up = R[2]
        roll = np.degrees(np.arctan2(up[0], -up[1]))
        worst = max(worst, mg._deg(mg.phone_rotation({"telemetry": {"camAzDeg": yaw, "camElevDeg": e, "camRollDeg": roll}}).T @ R))
        k = mg.quarter_turns(up)
        pic = np.zeros((40, 30), np.uint8)
        pic[7, 21] = 255
        yy, xx = np.argwhere(np.rot90(pic, k) == 255)[0]
        assert np.allclose(mg.unturn(np.array([[xx + 0.5, yy + 0.5]]), k, 30, 40), [[21.5, 7.5]])
        c, s = np.cos(np.pi / 2 * k), np.sin(np.pi / 2 * k)
        turned_up = np.array([c * up[0] + s * up[1], -s * up[0] + c * up[1]])  # np.rot90 turns the picture counter-clockwise
        assert turned_up[1] < 0 and abs(turned_up[0]) <= abs(turned_up[1]) + 1e-6, (yaw, e, r, k, turned_up)
    assert worst < 0.5 and mg.phone_rotation({"source": "web", "telemetry": {"pitchDeg": 80, "tiltDeg": 0, "alphaDeg": 3}}) is None
    print(f"[PASS] v684_phone_direction: yatik/egik {worst:.2f} derece hata, tarayici acilari kullanilmadi")

    # 2. A pair of true neighbours is kept, the same pair on a repeating pattern is not, and a pair the phone contradicts neither
    f, c = 730.0, np.array([600.0, 800.0])
    Ra, Rb, Cb = cam(10), cam(35), np.array([0.6, 0.1, 0.0])
    X = np.c_[rng.uniform(-3, 4, 4000), rng.uniform(3, 6, 4000), rng.uniform(-2, 2, 4000)]
    pa, pb = X @ Ra, (X - Cb) @ Rb
    ok = (pa[:, 2] > 1) & (pb[:, 2] > 1)
    xa, xb = pa[ok, :2] / pa[ok, 2:] * f + c, pb[ok, :2] / pb[ok, 2:] * f + c
    inside = (np.abs(xa - c) < c).all(1) & (np.abs(xb - c) < c).all(1)
    xa, xb = xa[inside][:400], xb[inside][:400]
    bad = np.arange(len(xa)) % 5 == 0
    xb[bad] += rng.uniform(60, 200, (bad.sum(), 2))
    own, rep = np.full(len(xa), 0.6), np.full(len(xa), 0.9)
    args = (f, f, c, c)
    kept, why = mg.guard_pair(xa, xb, np.full(len(xa), 0.92), own, *args, Ra, Rb)
    assert why == "tamam" and len(kept) > 0.75 * len(xa) and bad[kept].mean() < 0.06, (why, None if kept is None else len(kept))
    assert mg.guard_pair(xa, xb, np.full(len(xa), 0.67), rep, *args, Ra, Rb) == (None, "desen")
    assert mg.guard_pair(xa, xb, np.full(len(xa), 0.92), own, *args, Ra, cam(105))[1] in ("yon", "donus") and mg.guard_pair(xa, xb, np.full(len(xa), 0.92), own, *args, Ra, cam(200))[1] == "yon"
    # Photos taken seconds apart on a plain wall may lean on the pattern, but only while the phone agrees closely
    near = lambda Rn: mg.guard_pair(xa, xb, np.full(len(xa), 0.67), rep, *args, Ra, Rn, near=True)
    assert near(Rb)[1] == "komsu" and near(cam(80))[0] is None and mg.guard_pair(xa, xb, np.full(len(xa), 0.67), rep, *args, near=True)[1] == "komsu"
    raw = [(0, 1, np.stack([np.arange(len(xa))] * 2, 1), np.full(len(xa), 0.92), own), (0, 5, np.stack([np.arange(len(xa))] * 2, 1), np.full(len(xa), 0.67), rep)]
    nm = list("abcdef")
    links, stats = mg.judge_pairs(raw, {n: xb if n != "a" else xa for n in nm}, nm, dict.fromkeys(nm, f), dict.fromkeys(nm, c), {"a": Ra, "b": Rb, "f": Rb})
    assert stats == {"tamam": 1, "desen": 1} and links["tamam"][0][:2] == ("a", "b"), stats
    print(f"[PASS] v684_pair_guard: {len(kept)}/{len(xa)} dogru eslesme kaldi, tekrar eden desen ve ters yon elendi")

    # 3. 40 photos around a room with a slowly drifting compass; 7..17 were solved facing the opposite wall
    names = [f"photo_{i:04d}.jpg" for i in range(40)]
    rots, cams, shared = {}, {}, {}
    for i, n in enumerate(names):
        rots[n] = cam((i * 9 + i * 0.7) % 360, 4)
        cams[n] = cam((i * 9 + (150 if 7 <= i <= 17 else 0)) % 360, 4).T
    for i in range(39):
        shared[(names[i], names[i + 1])] = 0 if i in (6, 17) else 200
    shared[(names[0], names[39])] = 150  # the round closes
    shared[(names[9], names[30])] = 90  # the false links that hold the block there
    shared[(names[12], names[33])] = 45
    groups, cut = mg.split_by_phone(cams, rots, shared, names)
    assert [len(g) for g in groups] == [29, 11] and groups[1] == set(names[7:18])
    assert set(cut) == {(names[9], names[30]), (names[12], names[33])}
    good = {n: cam((i * 9) % 360, 4).T for i, n in enumerate(names)}
    assert len(mg.split_by_phone(good, rots, shared, names)[0]) == 1
    # Ceiling photos, whose compass is 50 degrees off, are right; three photos turned by 90 that lean on them are not
    names = [f"photo_{i:04d}.jpg" for i in range(36)]
    rots, cams, shared = {}, {}, {}
    for i, n in enumerate(names):
        up, yaw = i >= 24, (i * 15) % 360
        rots[n] = cam((yaw + (50 if up else 0)) % 360, 42 if up else 3)
        cams[n] = cam((yaw + (90 if i in (10, 11, 12) else 0)) % 360, 42 if up else 3).T
    for i in range(35):
        shared[(names[i], names[i + 1])] = 0 if i in (9, 12) else 150
    for i in range(12):
        shared[(names[i * 2], names[24 + i])] = 120  # wall to ceiling
    for i in (10, 11, 12):
        shared[(names[i], names[28])] = 200
        shared[(names[i], names[17])] = 60
    groups, cut = mg.split_by_phone(cams, rots, shared, names)
    assert groups[0] == set(names) - set(names[10:13]) and {x for p in cut for x in p} & set(names[10:13]), [sorted(g) for g in groups[1:]]
    print("[PASS] v684_misplaced_photos: ters duvara yerlesen 11 fotograf ve onlari tutan 2 sahte bag bulundu, dogru dizide alarm yok")
    test_dropped_photos_stay_out()
    out = ROOT / "benchmarks" / "v684_match_guard_report.json"
    if "--json" in sys.argv:
        out.write_text(json.dumps({"direction_deg": worst, "kept": len(kept), "of": len(xa)}), encoding="utf-8")


if __name__ == "__main__":
    main()
