"""v6.8: post-processing may not damage the model. Small synthetic rooms, CPU only, no private data.

  python benchmarks/test_quality_v68.py
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "hybrid"), str(ROOT / "enhancers"), str(ROOT / "benchmarks")]

PROPS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", *[f"f_rest_{i}" for i in range(45)],
         "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
IX = {p: i for i, p in enumerate(PROPS)}


def wall_scene(n: int = 24) -> np.ndarray:
    """A checkered wall at z=3 made of large thin disks, plus 200 invisible specks behind it."""
    g = np.linspace(-1.6, 1.6, n)
    xx, yy = np.meshgrid(g, g)
    a = np.zeros((n * n + 200, len(PROPS)), np.float32)
    a[: n * n, 0], a[: n * n, 1], a[: n * n, 2] = xx.ravel(), yy.ravel(), 3.0
    chk = ((np.arange(n)[:, None] // 3 + np.arange(n)[None] // 3) % 2).ravel()
    a[: n * n, 6:9] = np.where(chk[:, None], 1.2, -0.9)
    a[:, IX["opacity"]] = 3.0
    a[:, IX["scale_0"] : IX["scale_1"] + 1] = np.log(0.09)
    a[:, IX["scale_2"]] = np.log(0.002)
    a[:, IX["rot_0"]] = 1.0
    r = np.random.default_rng(0)
    a[n * n :, :3] = np.c_[r.uniform(-1, 1, (200, 2)), r.uniform(3.5, 4, 200)]
    a[n * n :, IX["scale_0"] : IX["scale_2"] + 1] = np.log(0.01)
    return a


def make_views(ply: Path):
    from splat_render import SplatRenderer, load_splat

    rr = SplatRenderer(load_splat(ply), force_torch=True)
    K, vs = np.array([[90.0, 0, 48], [0, 90.0, 48], [0, 0, 1]]), []
    for i, tx in enumerate((-0.4, 0.0, 0.4)):
        V = np.c_[np.eye(3), [tx, 0.0, 0.0]]
        rgb, _ = rr.render(K, V, 96, 96)
        # a real photo never matches its model exactly: sensor noise puts the starting point near 30 dB
        rgb = np.clip(rgb + np.random.default_rng(i).normal(0, 0.03, rgb.shape), 0, 1).astype(np.float32)
        vs.append({"name": f"{i}", "gt": rgb, "mask": np.ones((96, 96), bool), "K": K, "w2c": V, "W": 96, "H": 96})
    return vs


def run(record, tp: Path) -> None:
    from audit_3dgs import audit_ply
    from lens_groups import group_frames_by_lens
    from llm_director import purge_broken_safetensors, rule_based_critic, validate_critic_output
    from metric_scale import _read_ply_vertices, _write_ply_vertices, scale_ply
    from prune_ply import prune_ply
    from repair_ply import repair_ply
    from splat_render import evaluate, gate_decision, load_splat, rotate_sh_rest, sh_basis
    from track_gains import apply_gain, solve_track_gains

    # 1) Turning a scene must turn its view-dependent colour too
    r = np.random.default_rng(1)
    Q, _ = np.linalg.qr(r.normal(size=(3, 3)))
    Q *= np.sign(np.linalg.det(Q))
    rest, d = r.normal(size=(20, 45)).astype(np.float32), r.normal(size=(50, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    col = lambda f, dd: np.einsum("dk,nck->ndc", sh_basis(dd)[:, 1:], f.reshape(20, 3, 15))  # noqa: E731
    err = float(np.abs(col(rotate_sh_rest(rest, Q), d @ Q.T) - col(rest, d)).max())
    bad = float(np.abs(col(rest, d @ Q.T) - col(rest, d)).max())
    assert err < 1e-4 < 0.5 < bad, (err, bad)
    arr = wall_scene()
    arr[:, IX["f_rest_0"] : IX["f_rest_44"] + 1] = r.normal(0, 0.02, (len(arr), 45))
    ply = tp / "wall.ply"
    _write_ply_vertices(ply, PROPS, arr)
    scale_ply(ply, tp / "turned.ply", 2.0, R=Q, shift=np.array([1.0, 2.0, 3.0]))
    back, org = load_splat(tp / "turned.ply", {"R": Q, "s": 2.0, "t": [1.0, 2.0, 3.0]}), load_splat(ply)
    assert max(float(np.abs(back[k] - org[k]).max()) for k in ("xyz", "scale", "rest")) < 1e-3
    record("v68_sh_rotates_with_scene", True, f"renk hatasi {err:.1e} (dondurulmezse {bad:.2f})")

    # 2) The gate accepts harmless clean-up and refuses a deleted wall
    views = make_views(ply)
    base = evaluate(load_splat(ply), views, force_torch=True)
    n_wall = 24 * 24
    _write_ply_vertices(tp / "nospeck.ply", PROPS, arr[:n_wall])
    holes = arr[~((np.abs(arr[:, 0]) < 0.5) & (np.abs(arr[:, 1]) < 0.5) & (arr[:, 2] < 3.2))]
    _write_ply_vertices(tp / "holes.ply", PROPS, holes)
    ok = gate_decision(base, evaluate(load_splat(tp / "nospeck.ply"), views, force_torch=True))
    no = gate_decision(base, evaluate(load_splat(tp / "holes.ply"), views, force_torch=True))
    assert ok["accepted"] and not no["accepted"], (ok["reason"], no["reason"])
    record("v68_quality_gate", True, f"zararsiz temizlik kabul, silinen duvar reddedildi ({no['reason']})")

    # 3) Air score alone cannot call a broken model good
    ev_bad = evaluate(load_splat(tp / "holes.ply"), views, force_torch=True)
    au = audit_ply(tp / "holes.ply", render_eval=ev_bad)
    assert au["needles_gt35"] == 0, "Ince duvar diski igne sayildi"
    assert au["overall_score"] <= au["photo_fidelity_score"] < au["air_cleanliness_score"], au
    record("v68_audit_sees_missing_walls", True, f"hava={au['air_cleanliness_score']} ama genel={au['overall_score']}")

    # 4) Repair keeps the largest wall disks and reports an exact transform
    big = arr[:n_wall].copy()
    big[:6, IX["scale_0"] : IX["scale_1"] + 1] = np.log(0.6)
    hair = arr[:1].copy()
    hair[0, IX["scale_0"] : IX["scale_2"] + 1] = np.log([0.3, 0.001, 0.001])
    _write_ply_vertices(tp / "big.ply", PROPS, np.r_[big, hair])
    rep = repair_ply(tp / "big.ply", tp / "big_r.ply", yup=False)
    s = np.exp(_read_ply_vertices(tp / "big_r.ply")[2][:, IX["scale_0"] : IX["scale_2"] + 1])
    assert np.allclose(s[:6, 0], 0.6, atol=1e-3) and rep["bloated_scales_capped"] == 0, "Buyuk duvar splat'i kucultuldu"
    assert rep["needle_spikes_tamed"] == 1 and s[-1].max() < 0.02, rep
    record("v68_repair_keeps_walls", True, "6/6 buyuk duvar diski korundu, 1/1 gercek igne kisaltildi")

    # Thin disks (60:1) and strong view-dependent colour are normal in a trained model: repair must not touch them
    live = arr[:n_wall].copy()
    live[:, IX["scale_2"]] = live[:, IX["scale_0"]] - np.log(60.0)
    live[:, IX["f_rest_0"] : IX["f_rest_44"] + 1] = r.normal(0, 0.09, (n_wall, 45))  # length about 0.6
    _write_ply_vertices(tp / "live.ply", PROPS, live)
    rep = repair_ply(tp / "live.ply", tp / "live_r.ply", yup=False)
    a0, a1 = (_read_ply_vertices(tp / n)[2] for n in ("live.ply", "live_r.ply"))
    moved = float(np.abs(a1 - a0)[:, IX["f_rest_0"] : IX["scale_2"] + 1].max())
    assert rep["thin_disks_thickened"] == rep["sh_rest_spikes_capped"] == 0 and moved < 1e-4, (moved, rep)
    record("v68_repair_leaves_trained_splats", True, f"{n_wall} ince disk ve aciya bagli renk degismedi (fark {moved:.0e})")

    # 5) Pruning by visible weight keeps a faint but visible wall that an opacity limit would delete
    faint = arr.copy()
    faint[:n_wall, IX["opacity"]] = -3.0  # opacity 0.047
    _write_ply_vertices(tp / "faint.ply", PROPS, faint)
    w = np.r_[np.ones(n_wall), np.zeros(200)]
    p_new = prune_ply(tp / "faint.ply", tp / "f1.ply", contribution=w)
    p_old = prune_ply(tp / "faint.ply", tp / "f2.ply", min_opacity=0.05)
    assert p_new["out_gaussians"] >= n_wall - 2 and p_old["out_gaussians"] <= 200, (p_new, p_old)
    record("v68_prune_by_visible_weight", True, f"yeni: {p_new['out_gaussians']} splat (duvar durdu), opaklik esigi: {p_old['out_gaussians']}")

    # 6) Exposure: recover known gains from shared points
    img_dir = tp / "g"
    img_dir.mkdir()
    true, base_im = np.array([1.0, 1.25, 0.8, 1.0]), r.integers(60, 150, (12, 16, 3)).astype(np.float32)
    base_im = cv2.resize(base_im, (320, 240), interpolation=cv2.INTER_NEAREST)
    pts = [(x, y) for x in range(10, 320, 20) for y in range(10, 240, 20)]
    ims = {}
    for i, g in enumerate(true):
        cv2.imwrite(str(img_dir / f"{i}.png"), np.clip(base_im * g, 0, 255).astype(np.uint8))
        ims[i] = SimpleNamespace(name=f"{i}.png", camera_id=1, points2D=[SimpleNamespace(point3D_id=k, xy=p, has_point3D=lambda: True) for k, p in enumerate(pts)])
    rec = SimpleNamespace(reg_image_ids=lambda: list(ims), image=lambda i: ims[i], camera=lambda _: SimpleNamespace(width=320, height=240))
    gains, gr = solve_track_gains(rec, img_dir)
    got = np.array([gains[f"{i}.png"].mean() for i in range(4)]) * true
    assert gr["used"] and got.std() / got.mean() < 0.02, (gr, got)
    assert apply_gain(np.full((2, 2, 3), 255, np.uint8), np.array([0.7, 0.8, 0.9])).min() == 255, "Lamba grilesti"
    record("v68_track_gains", True, f"nokta renk farki %{gr['spread_before_pct']} -> %{gr['spread_after_pct']}")

    # 7) Ultra and main lens photos with the same picture shape get separate cameras
    meta = {"a": {"lens": "ultra", "focalMm": 1.65, "fxPx": 1467.5, "width": 3264, "height": 2448}, "b": {"lens": "main", "focalMm": 6.14, "fxPx": 2741, "width": 4080, "height": 3060}}
    gs = group_frames_by_lens(["a", "b", "c"], {k: (1200, 1600) for k in "abc"}, meta)
    f = {g["names"][0]: (round(g["f_init"]), g["has_prior"]) for g in gs.values()}
    assert f == {"a": (719, True), "b": (1075, True), "c": (1360, False)}, f
    record("v68_lens_groups", True, f"3 grup: {f}")

    # 8) The critic may not pass a delivery that does not look like the photos, whatever a language model says
    ctx = {"post_training": {"train_report": {"steps": 24000, "test_psnr_db": 22.35, "clean_psnr_db": 12.72, "luma_ratio": 1.012, "final_gaussians": 536000}, "audit_report": {"air_cleanliness_score": 100.0}}}
    cr = rule_based_critic(ctx)
    v = validate_critic_output({"verdict": "PASS", "quality_score_est": 95}, ctx)
    assert cr["verdict"] == "RETRY" and v["verdict"] == "RETRY" and v["quality_score_est"] < 50, (cr, v)
    good = {"steps": 26000, "test_psnr_db": 20.96, "test_psnr_fair_db": 26.7, "clean_psnr_db": 28.7, "luma_ratio": 0.986, "final_gaussians": 536000}
    fair = rule_based_critic({"post_training": {"train_report": good, "audit_report": {"air_cleanliness_score": 96.8}}})
    assert not any("PSNR" in x for x in fair["defects_tr"]), fair
    record("v68_critic_rejects_v66_case", True, f"12.72 dB teslim -> {cr['verdict']} {cr['quality_score_est']}/100 (eskiden PASS 85)")

    # Alignment at 1600 px, training photos finer: camera and measured points must grow by exactly the same factor
    from lens_groups import upscale_solved_photos

    hi, lo = tp / "hi", tp / "lo"
    hi.mkdir(), lo.mkdir()
    cv2.imwrite(str(hi / "x.jpg"), np.zeros((300, 400, 3), np.uint8))
    cv2.imwrite(str(lo / "p.jpg"), np.zeros((120, 160, 3), np.uint8))
    cam = SimpleNamespace(width=160, height=120)
    cam.rescale = lambda w, h: cam.__dict__.update(width=w, height=h)
    im = SimpleNamespace(name="p.jpg", camera_id=1, points2D=[SimpleNamespace(xy=np.array([80.0, 30.0]))])
    fake = SimpleNamespace(reg_image_ids=lambda: [1], image=lambda _: im, camera=lambda _: cam)
    assert upscale_solved_photos(fake, lo, {"p.jpg": hi / "x.jpg"}, 240) == 1
    assert cv2.imread(str(lo / "p.jpg")).shape == (180, 240, 3) and (cam.width, cam.height) == (240, 180)
    assert np.allclose(im.points2D[0].xy, [120, 45])
    assert upscale_solved_photos(fake, lo, {}, 400) == 0, "Videodan kesilen kare buyutulmeye calisildi"
    record("v68_finer_training_photos", True, "160x120 -> 240x180, kamera ve noktalar ayni oranda")

    # A checkpoint trained with other settings, photos or camera poses is not continued
    from train_3dgs import ckpt_recipe

    ar, vm = SimpleNamespace(mode="3dgs", strategy="mcmc", opacity_reg=0.0015, aniso_mode="needle", sh_degree=3), [np.eye(4), np.eye(4) * 2]
    same = ckpt_recipe(ar, ["a", "b"], vm)
    moved = [np.eye(4) + 0.01, np.eye(4) * 2]
    other = {ckpt_recipe(SimpleNamespace(**{**vars(ar), "opacity_reg": 0.01}), ["a", "b"], vm), ckpt_recipe(ar, ["a", "c"], vm), ckpt_recipe(ar, ["a", "b"], moved), ckpt_recipe(SimpleNamespace(**{**vars(ar), "mask_candidates": "x"}), ["a", "b"], vm)}
    assert same == ckpt_recipe(ar, ["a", "b"], [v.copy() for v in vm]) and same not in other and len(other) == 4
    record("v68_old_checkpoint_not_resumed", True, "ayni tarif surer; eski opaklik ayari / baska foto / baska poz sifirdan baslar")

    # A made-up room package loads with all photos and nearly all points, also when every point has the same error value
    import zipfile

    from make_synthetic_room import build
    from train_3dgs import load_scene

    made = build(tp / "room.zip", w=240, h=180)
    zipfile.ZipFile(tp / "room.zip").extractall(tp / "room")
    images, _, _, vms, _, _, xyz, _, _ = load_scene(tp / "room", 1600)
    assert len(images) == len(vms) == 36 and len(xyz) >= 0.95 * made["points"] > 1000, (len(images), len(xyz), made)
    record("v68_synthetic_room_loads", True, f"{len(images)} fotograf, {len(xyz)}/{made['points']} nokta")

    # The museum mesh built from the model's own depth lies on the true walls and keeps the uncovered part empty
    import pycolmap
    from floorplan_svg import read_glb_verts_and_colors
    from make_synthetic_room import BOX_HI, BOX_LO, HALF, cast
    from museum_curator import recover_mesh_frame
    from tsdf_mesh import fuse_tsdf_to_glb

    sp = tp / "room" / "sparse" / "0"
    rec = pycolmap.Reconstruction(str(sp))
    (tp / "md").mkdir()
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        M = (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
        Kr = np.array(rec.camera(im.camera_id).calibration_matrix())
        px = np.stack(np.meshgrid(np.arange(240) + 0.5, np.arange(180) + 0.5), -1).reshape(-1, 2)
        ray = np.c_[(px - Kr[:2, 2]) / Kr[[0, 1], [0, 1]], np.ones(len(px))] @ M[:, :3]
        o = -M[:, :3].T @ M[:, 3]
        z, _ = cast(np.repeat(o[None], len(ray), 0), ray)
        gone = (o + z[:, None] * ray)[:, 0] < -1.99  # the model never covered this wall
        np.save(tp / "md" / f"{Path(im.name).stem}.npy", np.where(gone, 0, 1 / z).reshape(180, 240).astype(np.float16))
    mrep = fuse_tsdf_to_glb(sp, tp / "room" / "images", tp / "md", tp / "m.glb", model_depths=True)
    vx = read_glb_verts_and_colors(tp / "m.glb")[0].astype(np.float64)
    fr = recover_mesh_frame(vx, sp)
    pw = (vx + [0, fr["floor_y"], 0]) @ fr["R"] / fr["s"]
    to_wall = np.abs(HALF - np.abs(pw)).min(1)
    out_box = np.linalg.norm(np.maximum(np.maximum(BOX_LO - pw, pw - BOX_HI), 0), axis=1)
    off = 100 * np.minimum(to_wall, np.where(out_box > 0, out_box, np.minimum(pw - BOX_LO, BOX_HI - pw).min(1).clip(0)))
    on_gone = float((np.abs(pw[:, 0] + 2) < 0.05).mean())
    assert mrep["fused_views"] >= 30 and fr["proven"] and np.median(off) < 2.0 and np.percentile(off, 95) < 6.0 and on_gone < 0.02, (mrep["fused_views"], fr["support"], fr["gain"], np.percentile(off, [50, 95]), on_gone)
    record("v68_mesh_from_model_depth", True, f"duvara uzaklik ortanca {np.median(off):.1f} cm, %95 {np.percentile(off, 95):.1f} cm, destek {fr['support']}, kapsanmayan duvarda %{100 * on_gone:.1f} yuzey")

    # A dense model with a few splats far away: the museum still tells the right place from one that is 10-18 cm off
    from export_museum_html import _align_splat_to_mesh

    rng = np.random.default_rng(1)
    surf = pw[rng.integers(0, len(pw), 150_000)] + rng.normal(0, 0.012, (150_000, 3))
    stray = rng.uniform(-9, 9, (300, 3))
    xyz_s = np.r_[surf, stray]
    keep_pts = fr["points"][np.abs(fr["points"][:, 0] + 2) > 0.1]  # no mesh was built on that wall
    ident = {"s": 1.0, "R": np.eye(3), "t": np.zeros(3)}
    seen_ok = []
    for d in ([0, 0, 0], [0.18, 0, 0], [0, 0.13, 0.12], [0.1, 0, -0.1]):
        g_s = {"xyz": xyz_s + d, "alpha": np.ones(len(xyz_s)), "lsc": np.zeros((len(xyz_s), 3)), "quat": np.tile([1.0, 0, 0, 0], (len(xyz_s), 1))}
        seen_ok.append(_align_splat_to_mesh(g_s, ident, {**fr, "points": keep_pts}))
    assert [x[0] for x in seen_ok] == [True, False, False, False], seen_ok
    record("v68_museum_alignment_dense_model", True, f"dogru yer kazanc {seen_ok[0][1]['splat_gain']}, kaymis yerler {[x[1]['splat_gain'] for x in seen_ok[1:]]}")

    # A warm blurry patch at the bottom edge is a finger only when it holds no triangulated 3D points
    from mask_occluders import build_per_frame_mask

    photo = np.full((300, 400, 3), 120, np.uint8)
    photo[200:, 120:260] = (110, 135, 190)  # skin-like colour (BGR)
    gy, gx = np.mgrid[0.05:0.95:12j, 0.05:0.95:16j]
    grid = np.c_[gx.ravel(), gy.ravel()]
    on_patch = (grid[:, 0] > 0.29) & (grid[:, 0] < 0.66) & (grid[:, 1] > 0.65)
    finger = float((build_per_frame_mask(photo, 0, pts=grid[~on_patch]) == 0).mean())
    wall = float((build_per_frame_mask(photo, 0, pts=grid) == 0).mean())
    assert finger > 0.1 and wall == 0.0, (finger, wall)
    record("v68_warm_wall_is_not_a_finger", True, f"3B noktasiz leke maskelendi (%{100 * finger:.0f}), noktali duvar korundu")

    # Hands, feet, visitors: a detector proposes, the model (which saw that spot in other photos only) decides
    from find_people import find_candidates, judge

    def box(y0, y1, x0, x1):
        m = np.zeros((300, 400), bool)
        m[y0:y1, x0:x1] = True
        return m

    hand, coat, ghost = box(220, 300, 300, 380), box(40, 140, 40, 100), box(180, 290, 60, 200)
    (tp / "ph").mkdir()
    cv2.imwrite(str(tp / "ph" / "a.png"), photo)
    fake = lambda im: [(hand, 0.4, "a hand"), (hand, 0.3, "a finger"), (coat, 0.5, "a person"), (box(60, 80, 200, 220), 0.25, "an arm"), (np.ones((300, 400), bool), 0.9, "a person")]  # noqa: E731
    rep = find_candidates(tp / "ph", tp / "people", None, finder=fake)
    lab = cv2.imread(str(tp / "people" / "labels" / "a.png"), 0)
    assert rep["candidates"] == 2 and lab[260, 340] != lab[90, 70] != 0 and lab[10, 390] == 0 == lab[70, 210], rep  # the weak mark in the middle is a door handle
    lab[ghost] = 9
    err, seen = np.full((300, 400), 0.02), np.ones((300, 400))
    err[hand], seen[ghost] = 0.2, 0.1  # the model draws a wall where the hand is, the coat correctly, and never saw the last spot
    v = judge(err, seen, lab, lab == 0)
    assert v[lab[260, 340]]["hide"] and not v[lab[90, 70]]["hide"] and v[9]["hide"], v
    # Three cameras in front of a flat wall 2 m away; the mark sits on the same wall spot in all photos (coat) or in one (hand)
    from find_people import other_photos

    Kc = np.array([[300.0, 0, 200], [0, 300, 150], [0, 0, 1]])
    cams = np.stack([np.eye(4)] * 4)
    cams[:, 0, 3] = [0, -0.2, -0.4, 0.3]
    walls = [np.full((300, 400), 2.0)] * 4
    spot = [np.roll(box(120, 170, 150, 200), int(round(300 * c[0, 3] / 2)), 1).astype(np.uint8) for c in cams]
    same = other_photos(0, spot[0] == 1, walls, np.stack([Kc] * 4), cams, spot)
    once = other_photos(0, spot[0] == 1, walls, np.stack([Kc] * 4), cams, [spot[0], None, None, None])
    blocked = other_photos(0, spot[0] == 1, [walls[0], *[np.full((300, 400), 0.5)] * 3], np.stack([Kc] * 4), cams, [None] * 4)
    assert same == (0, 3) and once == (3, 0) and blocked == (0, 0), (same, once, blocked)
    record("v68_people_detector_plus_model", True, "el gizli kaldi, askidaki mont geri acildi, hic gorulmeyen yer uydurulmadi")

    # A whole carpet marked with a low score is not a person; an arm of the same size with a fair score is
    from find_people import label_map

    rug = np.zeros((400, 300), bool)
    rug[230:] = True
    assert label_map(rug.shape, [(rug, 0.26, "trousers")], None)[1] == [] and len(label_map(rug.shape, [(rug, 0.33, "a person")], None)[1]) == 1
    record("v684_carpet_is_not_a_person", True, "0.26 puanli hali elendi, 0.33 puanli kol kaldi")

    # Details that stay at one 3D place in three photos = real object; a thing that moves between the photos = not
    from find_people import FixedDetails

    sheet = cv2.resize(np.random.default_rng(3).integers(0, 255, (60, 60, 3), np.uint8), (240, 240), interpolation=cv2.INTER_CUBIC)
    fx = tp / "fx"
    fx.mkdir()
    fd = FixedDetails(fx, None)
    fd.sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.008)
    for q, shift in enumerate((0, -30, -60, 45)):  # the wall moves with the camera, the hand does what it likes
        view = np.full((600, 800, 3), 128, np.uint8)
        view[60:300, 300 + shift : 540 + shift] = sheet
        view[330 + 60 * (q % 3) : 570 + 60 * (q % 3) - 60 * (q % 3), 100 + 90 * q : 340 + 90 * q] = sheet[::-1][: 240 - 60 * (q % 3)]
        cv2.imwrite(str(fx / f"{q}.png"), view)
        fd.cams[f"{q}.png"] = (np.array([[600.0, 0, 400], [0, 600, 300], [0, 0, 1]]), 800, np.c_[np.eye(3), [shift / 300, 0, 0]], {1})
    m_wall, m_hand = np.zeros((600, 800), bool), np.zeros((600, 800), bool)
    m_wall[60:300, 300:540], m_hand[330:570, 100:340] = True, True
    n_wall, n_hand = fd.count("0.png", m_wall), fd.count("0.png", m_hand)
    assert n_wall > 50 and n_hand < 4, (n_wall, n_hand)
    record("v68_fixed_details_mean_real_object", True, f"sabit desen {n_wall} nokta, hareketli desen {n_hand}")

    # 9) Only the half-written weight file is removed
    snap = tp / "hf" / "hub" / "models--org--m" / "snapshots" / "x"
    snap.mkdir(parents=True)
    head = json.dumps({"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    good = struct.pack("<Q", len(head)) + head + b"\0" * 8
    (snap / "ok.safetensors").write_bytes(good)
    (snap / "cut.safetensors").write_bytes(good[:-3])
    (snap / "junk.safetensors").write_bytes(b"\xff" * 64)
    gone = sorted(purge_broken_safetensors(tp / "hf", "org/m"))
    assert gone == ["cut.safetensors", "junk.safetensors"] and (snap / "ok.safetensors").is_file(), gone
    record("v68_broken_weights_purged", True, "2 bozuk silindi, 1 saglam korundu")

    # 10) Two maps of one scan can be scored on the same held-out photos
    from train_3dgs import split_frames
    old = [f"p{i:02d}" for i in range(20) if i != 9]
    new = [f"p{i:02d}" for i in range(20)]
    tr, ev = split_frames(old, 8)
    assert ev == [0, 8, 16] and len(tr) == 16 and not set(tr) & set(ev), (tr, ev)
    fixed = [old[i] for i in ev]
    assert [new[i] for i in split_frames(new, 8)[1]] != fixed, "the added photo must shift the plain split"
    tr2, ev2 = split_frames(new, 8, ", ".join(fixed))
    assert [new[i] for i in ev2] == fixed and len(tr2) == 17, (tr2, ev2)
    assert split_frames(new[:10], 8) == (list(range(10)), [])
    for bad in ("p00,yok", ",".join(new)):
        try:
            split_frames(new, 8, bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    from types import SimpleNamespace as NS
    eye = [np.eye(4)] * 20
    recipe = [ckpt_recipe(NS(mode="3dgs", eval_names=e), new, eye) for e in ("", "p00", "p08")] + [ckpt_recipe(NS(mode="3dgs"), new, eye)]
    assert len(set(recipe[:3])) == 3 and recipe[0] == recipe[3], recipe
    record("v68_same_holdout_for_two_maps", True, f"ayni sinav fotograflari: {', '.join(fixed)}")


if __name__ == "__main__":
    out: list[dict] = []

    def rec_(name: str, ok: bool, detail: str) -> None:
        out.append({"check": name, "ok": ok, "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        run(rec_, Path(td))
