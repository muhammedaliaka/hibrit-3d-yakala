"""A second, denser look at the photos that puts weakly tied ones in the right place.

Corner features (ALIKED) find nothing on a plain wall, so a photo of one hangs on a handful of points and can end up centimetres and
degrees off without any error showing. A dense matcher (RoMa v2) follows every patch of the picture instead. Here:
  1. match_photos: a regular grid of each photo is followed into every photo that looks the same way; kept only when the way back agrees.
  2. star_tracks: match_guard's phone check throws out pairs that only look alike; each grid point becomes one track from its own photo.
  3. replace_photos: every photo is placed again from what the OTHER photos say; photos the first pass lost can come back.
  4. adjust: corners and grid points are polished together.
  5. independent_error: SIFT points that took no part in any of this decide whether the new map is really better.

RoMa v2's code and weights are MIT, its DINOv3 backbone code has Meta's own licence. Nothing is downloaded unless allow_download is set.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import match_guard as mg  # noqa: E402

GRID = 48  # grid points per photo side
SIDE = 1600  # all pixel limits below are for photos of this size
WEIGHTS = "romav2.0.1.pt"
BACKBONE = "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa"


def _px(cam) -> float:
    return max(cam.width, cam.height) / SIDE


def _centre(cam) -> np.ndarray:
    return np.array([cam.principal_point_x, cam.principal_point_y])


def load_matcher(allow_download: bool = False):
    """(model, "") or (None, reason)."""
    import torch

    if not torch.cuda.is_available():
        return None, "ekran karti yok"
    try:
        import romav2
    except ImportError:
        return None, "romav2 kurulu degil"
    hub = Path(torch.hub.get_dir())
    if not allow_download and not ((hub / "checkpoints" / WEIGHTS).is_file() and (hub / BACKBONE).is_dir()):
        return None, "model dosyalari bilgisayarda yok"
    model = romav2.RoMaV2(romav2.RoMaV2.Cfg(setting="turbo"))
    model.bidirectional = True
    return model, ""


def match_photos(model, paths: list[Path], turns: list[int], pairs: list[tuple[int, int]], log=print) -> dict:
    """Follow the grid of each photo into its partners, both ways. turns: quarter turns that put each photo upright.

    Returns pairs (from, to, count), idx (grid point) and xy (pixel in the other photo) of all matches, and grid (pixels per photo).
    """
    import torch
    import torch.nn.functional as F

    plain, seen = model.f.forward, {}
    photos: dict = {}

    def features_once(x):
        if id(x) not in seen:
            seen[id(x)] = plain(x)
        return list(seen[id(x)])  # the matcher writes into the list it is given

    def photo(i):
        if i not in photos:
            im = cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(np.ascontiguousarray(np.rot90(im, turns[i]))).permute(2, 0, 1)[None].float().cuda() / 255
            t = F.interpolate(t, size=(model.H_lr, model.W_lr), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            photos[i] = t, im.shape[1], im.shape[0]
        return photos[i]

    def pixels(p, i):
        _, w, h = photo(i)
        side = [h, w] if turns[i] % 2 else [w, h]
        return mg.unturn((p.reshape(-1, 2).cpu().numpy().astype(np.float64) + 1) / 2 * side, turns[i], w, h)

    g = (torch.arange(GRID, device="cuda") + 0.5) / GRID * 2 - 1
    grid = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1)[None]
    at = lambda field, p: F.grid_sample(field.permute(0, 3, 1, 2).float(), p.float(), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    rows, idx, xy, t0 = [], [], [], time.time()
    model.f.forward = features_once
    try:
        for n, (i, j) in enumerate(pairs):
            o = model(photo(i)[0], photo(j)[0])
            for a, b, there, back in ((i, j, "AB", "BA"), (j, i, "BA", "AB")):
                p = at(o["warp_" + there], grid)
                round_trip = (at(o["warp_" + back], p) - grid).norm(dim=-1).reshape(-1) * 256
                sure = at(o["confidence_" + there][..., :1].sigmoid(), grid).reshape(-1)
                ok = ((round_trip < 1.5) & (sure > 0.5) & (p.abs().amax(-1) < 0.995).reshape(-1)).cpu().numpy()
                if ok.sum() >= 20:
                    rows.append((a, b, int(ok.sum())))
                    idx.append(np.flatnonzero(ok).astype(np.int32))
                    xy.append(pixels(p, b)[ok].astype(np.float32))
            if n % 100 == 99:
                log(f"      RoMa: {n + 1}/{len(pairs)} ({time.time() - t0:.0f} sn)")
    finally:
        model.f.forward = plain
    return {"pairs": np.array(rows, int).reshape(-1, 3), "idx": np.concatenate(idx or [np.zeros(0, np.int32)]), "xy": np.concatenate(xy or [np.zeros((0, 2), np.float32)]), "grid": np.stack([pixels(grid, i) for i in range(len(paths))]).astype(np.float32)}


def star_tracks(m: dict, names: list, cams: dict, rots: dict, step: int = 2) -> tuple[dict, dict]:
    """{(photo, grid point): [(other photo, pixel)]} of the pairs that pass the phone check, and the count of every verdict."""
    off, size = np.r_[0, np.cumsum(m["pairs"][:, 2])], int(round(np.sqrt(m["grid"].shape[1])))

    def one(p):
        i, j, n = m["pairs"][p]
        s, A, B = slice(off[p], off[p + 1]), cams[names[i]], cams[names[j]]
        ka, kb, fa, fb = _px(A), _px(B), A.focal_length_x, B.focal_length_x
        # the guard's straight epipolar lines do not hold on an ultra-wide photo before it is undistorted
        a = (A.cam_from_img(m["grid"][i][m["idx"][s]].astype(float)) * fa + _centre(A)) / ka
        b = (B.cam_from_img(m["xy"][s].astype(float)) * fb + _centre(B)) / kb
        return p, *mg.guard_pair(a, b, np.full(n, 0.999), np.zeros(n), fa / ka, fb / kb, _centre(A) / ka, _centre(B) / kb, rots.get(names[i]), rots.get(names[j]), min_unique=60)

    tracks: dict = {}
    verdicts: dict = {}
    with ThreadPoolExecutor() as pool:
        for p, ok, why in pool.map(one, range(len(m["pairs"]))):
            verdicts[why] = verdicts.get(why, 0) + 1
            if ok is None:
                continue
            i, j, _ = m["pairs"][p]
            idx, xy = m["idx"][off[p] : off[p + 1]][ok], m["xy"][off[p] : off[p + 1]][ok].astype(float)
            use = ((idx // size) % step == 0) & ((idx % size) % step == 0)
            for a, q in zip(idx[use], xy[use]):
                tracks.setdefault((int(i), int(a)), []).append((int(j), q))
    return {k: [(k[0], m["grid"][k[0]][k[1]].astype(float))] + v for k, v in tracks.items() if len(v) >= 2}, verdicts


def triangulate(tracks: dict, names: list, pose: dict, cams: dict, px: float, min_angle: float = 1.5) -> dict:
    """{track: (point, photos that agree on it)}; at least three photos must."""
    import pycolmap as pc

    o = pc.EstimateTriangulationOptions()
    o.min_tri_angle = np.radians(min_angle)
    o.residual_type = pc.TriangulationResidualType.ANGULAR_ERROR
    o.ransac.max_error = px / float(np.median([c.focal_length_x / _px(c) for c in cams.values()]))
    o.ransac.max_num_trials = 60
    out = {}
    for key, obs in tracks.items():
        use = [x for x in obs if names[x[0]] in pose]
        if len(use) < 3:
            continue
        r = pc.estimate_triangulation(np.array([x[1] for x in use]), [pose[names[x[0]]] for x in use], [cams[names[x[0]]] for x in use], o)
        if r is not None and r["inliers"].sum() >= 3:
            out[key] = r["xyz"], [x for x, ok in zip(use, r["inliers"]) if ok]
    return out


def reprojection(pose, cam, xy: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    P = pose.matrix()
    c = xyz @ P[:, :3].T + P[:, 3]
    front, q = c[:, 2] > 1e-6, np.full((len(xyz), 2), 1e9)
    if front.any():
        q[front] = cam.img_from_cam(c[front])
    return np.linalg.norm(q - xy, axis=1) / _px(cam)


def replace_photos(points: dict, tracks: dict, names: list, pose: dict, cams: dict, px: float) -> tuple[dict, list]:
    """Place every photo again from points that at least three other photos agree on; keep the new place only when clearly more points fit."""
    import pycolmap as pc

    seen: dict = {n: ([], []) for n in names}
    for key, (xyz, agree) in points.items():
        who = {x[0] for x in agree}
        for j, xy in tracks[key]:
            if len(who - {j}) >= 3:
                seen[names[j]][0].append(xy)
                seen[names[j]][1].append(xyz)
    new, moved = dict(pose), []
    for n in names:
        xy, xyz = map(np.array, seen[n])
        if len(xy) < 60:
            continue
        before = float((reprojection(pose[n], cams[n], xy, xyz) < px).mean()) if n in pose else 0.0
        o = pc.AbsolutePoseEstimationOptions()
        o.ransac.max_error = px * _px(cams[n])
        o.ransac.random_seed = 0
        r = pc.estimate_and_refine_absolute_pose(xy, xyz, cams[n], o)
        if r is None:
            continue
        after = float((reprojection(r["cam_from_world"], cams[n], xy, xyz) < px).mean())
        if after > max(0.35, before * 1.15 + 0.03) and after * len(xy) > 50:
            new[n] = r["cam_from_world"]
            moved.append({"photo": n, "points": len(xy), "fit_before": round(before, 2), "fit_after": round(after, 2), "was_missing": n not in pose})
    return new, moved


def adjust(rec, points: dict, names: list, pose: dict, cams: dict, iterations: int = 40):
    """New map from the corners of `rec` plus the grid points, polished together."""
    import pycolmap as pc

    tracks = []
    for p in rec.points3D.values():
        obs = [(rec.image(e.image_id).name, rec.image(e.image_id).points2D[e.point2D_idx].xy) for e in p.track.elements]
        obs = [(n, xy) for n, xy in obs if n in pose and reprojection(pose[n], cams[n], xy[None], p.xyz[None])[0] < 6]
        if len(obs) >= 2:
            tracks.append((p.xyz, obs))
    tracks += [(xyz, [(names[j], xy) for j, xy in agree]) for xyz, agree in points.values()]
    out, pix, ids = pc.Reconstruction(), {n: [] for n in pose}, {n: k + 1 for k, n in enumerate(sorted(pose))}
    for c in {c.camera_id: c for c in cams.values()}.values():
        out.add_camera_with_trivial_rig(c)
    where = []
    for _, obs in tracks:
        where.append([pc.TrackElement(ids[n], len(pix[n]) + sum(1 for m, _ in obs[:k] if m == n)) for k, (n, _) in enumerate(obs)])
        for n, xy in obs:
            pix[n].append(xy)
    for n, k in ids.items():
        out.add_image_with_trivial_frame(pc.Image(name=n, points2D=pc.Point2DList([pc.Point2D(q) for q in pix[n]]), camera_id=cams[n].camera_id, image_id=k), pose[n])
    for (xyz, _), t in zip(tracks, where):
        out.add_point3D(xyz, pc.Track(t))
    o = pc.BundleAdjustmentOptions()
    o.refine_focal_length, o.refine_principal_point, o.refine_extra_params, o.refine_sensor_from_rig, o.print_summary = True, False, True, False, False
    o.ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    o.ceres.loss_function_scale = _px(next(iter(cams.values())))
    o.ceres.solver_options.max_num_iterations = iterations
    cfg = pc.BundleAdjustmentConfig()
    for i in out.reg_image_ids():
        cfg.add_image(i)
    cfg.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)  # holding two whole photos still would bend the map around their error
    pc.create_default_bundle_adjuster(o, cfg, out).solve()
    out.update_point_3d_errors()
    return out


def refine(rec, m: dict, names: list, rots: dict, camera_of: dict, step: int = 4, log=print) -> tuple:
    """(new map, report). camera_of: photo name -> camera id, needed for photos the map does not have yet."""
    have = {rec.image(i).name: rec.image(i) for i in rec.reg_image_ids()}
    pose, start = {n: im.cam_from_world() for n, im in have.items()}, rec
    cams = {n: rec.camera(camera_of[n]) for n in names if rec.exists_camera(camera_of[n])}
    names_ok = [n if n in cams else None for n in names]
    keep = np.array([names_ok[i] is not None and names_ok[j] is not None for i, j, _ in m["pairs"]], bool)
    if not keep.any():
        return rec, {"skipped": "eslesme yok"}
    if not keep.all():
        each = np.repeat(keep, m["pairs"][:, 2])
        m = {**m, "pairs": m["pairs"][keep], "idx": m["idx"][each], "xy": m["xy"][each]}
    tracks, verdicts = star_tracks(m, names, cams, rots, step)
    log(f"      [Sik] {verdicts} | {len(tracks)} iz")
    moved: dict = {}
    for px, place in ((6.0, 4.0), (3.0, 3.0), (2.0, None)):
        points = triangulate(tracks, names, pose, cams, px)
        for _ in range(2 if place else 0):
            pose, change = replace_photos(points, tracks, names, pose, cams, place)
            moved.update({x["photo"]: x for x in change if x["photo"] not in moved})
            if not change:
                break
            points = triangulate(tracks, names, pose, cams, px)
        rec = adjust(start, points, names, pose, cams)
        pose = {rec.image(i).name: rec.image(i).cam_from_world() for i in rec.reg_image_ids()}
        cams = {n: rec.camera(c.camera_id) for n, c in cams.items()}
        log(f"      [Sik] {px:.0f} px: {len(pose)} foto, {len(points)} sik nokta, hata {rec.compute_mean_reprojection_error():.3f} px, tasinan {len(moved)}")
    return rec, {"verdicts": verdicts, "tracks": len(tracks), "dense_points": len(points), "moved": list(moved.values())}


def sift_pairs(paths: list[Path], pairs: list[tuple[int, int]]) -> list:
    """[(i, j, pixels in both)] of SIFT details that are unique in both photos. Knows nothing about the map, so it can judge one."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def detect(p):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        k = SIDE / max(g.shape)
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
        kp, d = cv2.SIFT_create(6000, contrastThreshold=0.012).detectAndCompute(g, None)
        if d is None:
            return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
        return (np.array([q.pt for q in kp]) + 0.5) / min(k, 1), np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)

    with ThreadPoolExecutor() as pool:
        feats = list(pool.map(detect, paths))
    desc = [torch.from_numpy(d).to(dev) for _, d in feats]
    alike = [mg.look_alike(d, torch.from_numpy(xy).float().to(dev)) if len(d) else None for (xy, _), d in zip(feats, desc)]
    found = []
    for i, j in pairs:
        if min(len(desc[i]), len(desc[j])) < 25:
            continue
        sim = desc[i] @ desc[j].T
        v, k = sim.topk(2, 1)
        gap = lambda s: (2 - 2 * s).clamp_min(1e-6)
        ok = (gap(v[:, 0]) < 0.5625 * gap(v[:, 1])) & (gap(v[:, 0]) < 0.64 * gap(torch.maximum(alike[i], alike[j][k[:, 0]])))
        ok &= sim.max(0).indices[k[:, 0]] == torch.arange(len(sim), device=dev)
        w = ok.nonzero()[:, 0]
        if len(w) >= 25:
            found.append((i, j, np.c_[feats[i][0][w.cpu().numpy()], feats[j][0][k[w, 0].cpu().numpy()]]))

    def one_motion(x):
        _, q = cv2.findFundamentalMat(x[2][:, :2], x[2][:, 2:], cv2.USAC_MAGSAC, 3.0, 0.9999, 5000)
        q = np.zeros(len(x[2]), bool) if q is None else q.ravel() > 0
        return (x[0], x[1], x[2][q]) if q.sum() >= 25 and q.mean() >= 0.5 else None

    with ThreadPoolExecutor() as pool:
        return [x for x in pool.map(one_motion, found) if x]


def independent_error(rec, names: list, pairs: list) -> dict:
    """{(photo, photo): median distance of the SIFT details from where this map expects them, in pixels of a 1600 px photo}."""
    im = {rec.image(i).name: rec.image(i) for i in rec.reg_image_ids()}
    out = {}
    for i, j, x in pairs:
        if names[i] not in im or names[j] not in im:
            continue
        A, B = im[names[i]], im[names[j]]
        T = (B.cam_from_world() * A.cam_from_world().inverse()).matrix()
        t = T[:, 3]
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ T[:, :3]
        a, b = np.c_[A.camera.cam_from_img(x[:, :2]), np.ones(len(x))], np.c_[B.camera.cam_from_img(x[:, 2:]), np.ones(len(x))]
        la, lb = a @ E.T, b @ E
        e = np.abs((b * la).sum(1)) / np.sqrt(la[:, 0] ** 2 + la[:, 1] ** 2 + lb[:, 0] ** 2 + lb[:, 1] ** 2 + 1e-18)
        out[names[i], names[j]] = float(np.median(e) * A.camera.focal_length_x / _px(A.camera))
    return out


def better(old: dict, new: dict, photos_old: int, photos_new: int, far: float = 3.0) -> tuple[bool, dict]:
    """Is the new map at least as right as the old one? Only pairs both maps know are compared."""
    both = sorted(set(old) & set(new))
    if len(both) < 10:
        return False, {"pairs": len(both), "reason": "karsilastiracak bagimsiz nokta az"}
    a, b = np.array([old[k] for k in both]), np.array([new[k] for k in both])
    r = {"pairs": len(both), "median_px": [round(float(np.median(a)), 3), round(float(np.median(b)), 3)], "far_pairs": [int((a > far).sum()), int((b > far).sum())], "photos": [photos_old, photos_new]}
    return bool(photos_new >= photos_old and np.median(b) <= np.median(a) * 1.05 and (b > far).sum() <= (a > far).sum()), r
