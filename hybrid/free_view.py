"""How does the model look from places where no photo was taken, and how to make it hold up there.

A 3DGS model can match every photo and still fall apart half a step to the side: needles on the floor, holes, streaks
in the air. PSNR on photos cannot see that. This file measures it and trains against it, without inventing anything:

1. `build_cloud`: pixels whose 3D place AND colour are confirmed by at least two other photos (hands left out).
2. `make_cameras`: cameras shifted sideways, up, down and back from the real ones, never through a wall.
3. `evaluate`: from there, does the model show the confirmed points, in the right colour and at the right distance?
4. `refine`: a short extra training on photos plus such cameras; missing confirmed points get a splat.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def _raster(params: dict, vm, K, w: int, h: int, deg: int, mode: str = "RGB+ED"):
    import torch
    from gsplat import rasterization

    return rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
        colors=torch.cat([params["sh0"], params["shN"]], 1), viewmats=vm[None], Ks=K[None], width=w, height=h, sh_degree=deg,
        packed=False, near_plane=0.05, render_mode=mode,
    )


def _gain(p, t):
    return ((p * t).sum(0) / (p * p).sum(0).clamp_min(1e-6)).clamp(0.7, 1.4)


def _shrink(img, mask, K, long_side: int):
    """Photo, mask and camera matrix at a smaller size (area averaging)."""
    import torch
    import torch.nn.functional as F

    h, w = img.shape[:2]
    s = min(1.0, long_side / max(h, w))
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    g = F.interpolate(img.float().permute(2, 0, 1)[None] / 255.0, (nh, nw), mode="area")[0].permute(1, 2, 0)
    m = torch.ones((nh, nw), dtype=torch.bool, device=img.device)
    if mask is not None:
        m = F.interpolate((mask > 0).float()[None, None], (nh, nw), mode="area")[0, 0] > 0.99
    K2 = K.clone()
    K2[0] *= nw / w
    K2[1] *= nh / h
    return g, m, K2


def lift(depth, K, vm):
    """World position of every pixel."""
    import torch

    h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=depth.device) + 0.5, torch.arange(w, device=depth.device) + 0.5, indexing="ij")
    cam = torch.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    return (cam - vm[:3, 3]) @ vm[:3, :3]


def project(pts, K, vm):
    p = pts @ vm[:3, :3].T + vm[:3, 3]
    z = p[..., 2]
    zc = z.clamp_min(1e-6)
    return K[0, 0] * p[..., 0] / zc + K[0, 2], K[1, 1] * p[..., 1] / zc + K[1, 2], z


def build_cloud(params, gts, masks, viewmats, Ks, deg: int, long_side: int = 640, neighbours: int = 8, need: int = 2, depth_tol: float = 0.03, colour_tol: float = 0.09, max_points: int = 4_000_000, seed: int = 0, sources: list[int] | None = None) -> dict:
    """Pixels that `need` other photos confirm: same distance (3%) and same colour, after one gain per photo.

    `sources`: take the points of these photos only (for an honest score: photos that training never saw)."""
    import torch

    n = len(gts)
    small, depth, world, normal_ok = [], [], [], []
    with torch.no_grad():
        for i in range(n):
            g, m, K = _shrink(gts[i], masks[i], Ks[i], long_side)
            r, a, _ = _raster(params, viewmats[i], K, g.shape[1], g.shape[0], deg)
            pred, d = r[0, ..., :3], r[0, ..., 3]
            ok = m & (a[0, ..., 0] > 0.8) & (d > 0.05)
            canon = g / _gain(pred[ok], g[ok]) if ok.sum() > 100 else g
            small.append((canon, ok, K))
            depth.append(d)
            world.append(lift(d, K, viewmats[i]))
            # Pixels on a depth jump mix two surfaces
            jump = torch.zeros_like(ok)
            jump[1:] |= (d[1:] - d[:-1]).abs() > 0.05 * d[1:]
            jump[:, 1:] |= (d[:, 1:] - d[:, :-1]).abs() > 0.05 * d[:, 1:]
            normal_ok.append(~jump)
        cen = torch.stack([-(viewmats[i][:3, :3].T @ viewmats[i][:3, 3]) for i in range(n)])
        fwd = torch.stack([viewmats[i][2, :3] for i in range(n)])
        size = (cen - cen.mean(0)).norm(dim=1).max().clamp_min(1e-6)
        pts, cols, kept = [], [], []
        for i in sources if sources is not None else range(n):
            canon, ok, _ = small[i]
            ok = ok & normal_ok[i]
            X, C = world[i][ok], canon[ok]
            votes = torch.zeros(len(X), dtype=torch.int32, device=X.device)
            rank = (cen - cen[i]).norm(dim=1) / size + (1 - fwd @ fwd[i])
            rank[i] = float("inf")
            for j in torch.argsort(rank)[: min(neighbours, n - 1)].tolist():
                cj, okj, Kj = small[j]
                h, w = okj.shape
                u, v, z = project(X, Kj, viewmats[j])
                x, y = u.floor().long(), v.floor().long()
                inside = (z > 0.05) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
                x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
                same = ((depth[j][y, x] - z).abs() < depth_tol * z) & ((cj[y, x] - C).abs().mean(-1) < colour_tol)
                votes += (inside & okj[y, x] & same).int()
            good = votes >= need
            kept.append(float(good.float().mean()) if len(good) else 0.0)
            pts.append(X[good])
            cols.append(C[good])
        P, C = torch.cat(pts), torch.cat(cols)
        if len(P) > max_points:
            pick = torch.randperm(len(P), generator=torch.Generator().manual_seed(seed))[:max_points].to(P.device)
            P, C = P[pick], C[pick]
    med = float(torch.stack([d[s[1]].median() for d, s in zip(depth, small) if s[1].any()]).median())
    return {"pts": P, "cols": C, "median_depth": med, "confirmed_pct": round(100 * float(np.mean(kept)), 1)}


def cloud_view(cloud: dict, K, vm, w: int, h: int):
    """The confirmed points seen from any camera: colour, distance, and which pixels are covered."""
    import torch
    import torch.nn.functional as F

    u, v, z = project(cloud["pts"], K, vm)
    x, y = u.floor().long(), v.floor().long()
    ok = (z > 0.1) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
    idx, zk, c = (y * w + x)[ok], z[ok], cloud["cols"][ok]
    big = 1e9
    zb = torch.full((h * w,), big, device=z.device).scatter_reduce_(0, idx, zk, "amin")
    front = zk <= zb[idx] * 1.02
    wsum = torch.zeros(h * w, device=z.device).index_add_(0, idx[front], torch.ones_like(zk[front]))
    col = torch.zeros((h * w, 3), device=z.device).index_add_(0, idx[front], c[front]) / wsum.clamp_min(1)[:, None]
    zb = zb.view(h, w)
    # A far point shining through the gaps of a nearer surface is not visible in reality
    near = -F.max_pool2d(-zb[None, None], 7, 1, 3)[0, 0]
    return col.view(h, w, 3), zb, (zb < big) & (zb <= near * 1.06)


def make_cameras(cloud: dict, viewmats, Ks, sizes: list, idx: list[int], per_photo: int = 5, reach: float = 0.25, long_side: int = 640, seed: int = 0, fixed: bool = False) -> list[dict]:
    """Cameras a step away from real ones, still looking at what the photo showed. The way there must be free."""
    import torch

    rng = np.random.default_rng(seed)
    dev = viewmats.device
    pick = torch.randperm(len(cloud["pts"]), generator=torch.Generator().manual_seed(seed))[:60_000].to(dev)
    some, d0 = cloud["pts"][pick], cloud["median_depth"]
    moves = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)]
    out = []
    for i in idx:
        R, t = viewmats[i][:3, :3], viewmats[i][:3, 3]
        c = -(R.T @ t)
        look = c + R[2] * d0
        for k in range(per_photo):
            m = np.array(moves[k % 5], float) if fixed else rng.normal(size=3) * np.array([1.0, 0.8, 0.6])
            m = m / max(1e-6, np.linalg.norm(m)) * (reach if fixed else reach * rng.uniform(0.3, 1.2)) * d0
            for _ in range(3):
                c2 = c + R.T @ torch.tensor(m, dtype=torch.float32, device=dev)
                path = torch.stack([c + (c2 - c) * s for s in (0.4, 0.7, 1.0)])
                if float(torch.cdist(path, some).min()) > 0.10 * d0:
                    break
                m = m * 0.5
            else:
                continue
            z = (look - c2) / (look - c2).norm()
            x = torch.linalg.cross(R[1], z)
            x = x / x.norm()
            R2 = torch.stack([x, torch.linalg.cross(z, x), z])
            vm = torch.eye(4, device=dev)
            vm[:3, :3], vm[:3, 3] = R2, -(R2 @ c2)
            h, w = sizes[i]
            s = min(1.0, long_side / max(h, w))
            nh, nw = max(1, round(h * s)), max(1, round(w * s))
            K = Ks[i].clone()
            K[0] *= nw / w
            K[1] *= nh / h
            out.append({"vm": vm, "K": K, "w": nw, "h": nh, "photo": i})
    return out


def evaluate(params, cloud: dict, cams: list[dict], deg: int) -> dict:
    """db: colours of confirmed points; hole: nothing there or seen through; front: something floats in front of them."""
    import torch

    rows = []
    with torch.no_grad():
        for cam in cams:
            col, zb, ok = cloud_view(cloud, cam["K"], cam["vm"], cam["w"], cam["h"])
            if ok.float().mean() < 0.05:
                continue
            r, a, _ = _raster(params, cam["vm"], cam["K"], cam["w"], cam["h"], deg)
            p, d, al = r[0, ..., :3][ok], r[0, ..., 3][ok], a[0, ..., 0][ok]
            t, z = col[ok], zb[ok]
            mse = (((p * _gain(p, t)).clamp(0, 1) - t) ** 2).mean()
            hole = (al < 0.5) | (d > 1.10 * z)
            empty = 100 * float((al < 0.5).float().mean())
            rows.append((float(-10 * torch.log10(mse.clamp_min(1e-10))), 100 * float(hole.float().mean()), 100 * float(((d < 0.90 * z) & (al >= 0.5)).float().mean()), 100 * float(ok.float().mean()), empty))
    a = np.array(rows) if rows else np.zeros((1, 5))
    return {"views": len(rows), "db": round(float(a[:, 0].mean()), 2), "db_worst10": round(float(np.sort(a[:, 0])[: max(1, len(a) // 10)].mean()), 2),
            "hole_pct": round(float(a[:, 1].mean()), 2), "empty_pct": round(float(a[:, 4].mean()), 2), "front_pct": round(float(a[:, 2].mean()), 2), "covered_pct": round(float(a[:, 3].mean()), 1)}


def fill_missing(params, cloud: dict, cams: list[dict], deg: int, max_new: int = 60_000) -> dict:
    """New splats where confirmed points are not shown at all. Only measured places: at least three photos agree there."""
    import torch

    found, cols, step = [], [], []
    with torch.no_grad():
        for cam in cams:
            col, zb, ok = cloud_view(cloud, cam["K"], cam["vm"], cam["w"], cam["h"])
            r, a, _ = _raster(params, cam["vm"], cam["K"], cam["w"], cam["h"], deg)
            miss = ok & ((a[0, ..., 0] < 0.5) | (r[0, ..., 3] > 1.10 * zb))
            if miss.any():
                found.append(lift(zb, cam["K"], cam["vm"])[miss])
                cols.append(col[miss])
                step.append(zb[miss] / cam["K"][0, 0])
        if not found:
            return {"added": 0}
        X, C, S = torch.cat(found), torch.cat(cols), torch.cat(step)
        cell = 2.0 * float(S.median())
        key = torch.floor((X - X.min(0).values) / cell).long()
        key = key[:, 0] * 73_856_093 ^ key[:, 1] * 19_349_663 ^ key[:, 2] * 83_492_791
        order = torch.argsort(key)
        first = torch.ones(len(key), dtype=torch.bool, device=key.device)
        first[1:] = key[order][1:] != key[order][:-1]
        pick = order[first]
        if len(pick) > max_new:
            pick = pick[torch.randperm(len(pick), device=pick.device)[:max_new]]
        n = len(pick)
        q = torch.zeros((n, 4), device=X.device)
        q[:, 0] = 1
        new = {"means": X[pick], "quats": q, "scales": torch.full((n, 3), math.log(0.7 * cell), device=X.device), "opacities": torch.full((n,), 0.0, device=X.device),
               "sh0": ((C[pick] - 0.5) / 0.28209479177387814)[:, None], "shN": torch.zeros((n, *params["shN"].shape[1:]), device=X.device)}
        for k in list(params):
            params[k] = torch.cat([params[k].detach(), new[k].to(params[k].dtype).view(n, *params[k].shape[1:])])
    return {"added": int(n), "cell": round(cell, 4)}


def refine(params, gts, masks, viewmats, Ks, train_idx: list[int], ssim, deg: int, steps: int = 4000, w_free: float = 0.5, w_depth: float = 0.3, w_alpha: float = 0.2, fill: bool = True, reach: float = 0.25, seed: int = 0, log=print) -> tuple[dict, dict]:
    """Returns new parameters (the input is not changed). Photos decide the detail, shifted cameras the shape."""
    import torch

    t0 = time.perf_counter()
    P = {k: v.detach().clone() for k, v in params.items()}
    cen = torch.stack([-(v[:3, :3].T @ v[:3, 3]) for v in viewmats])
    size = float((cen - cen.mean(0)).norm(dim=1).max())
    tr = {"gts": [gts[i] for i in train_idx], "masks": [masks[i] for i in train_idx], "viewmats": viewmats[train_idx], "Ks": Ks[train_idx]}
    cloud = build_cloud(P, **tr, deg=deg)
    sizes = [g.shape[:2] for g in tr["gts"]]
    pool = make_cameras(cloud, tr["viewmats"], tr["Ks"], sizes, list(range(len(sizes))), per_photo=30, reach=reach, seed=seed + 1)
    rep = {"confirmed_points": len(cloud["pts"]), "confirmed_pct": cloud["confirmed_pct"], "cameras": len(pool)}
    if len(pool) < 20 or len(cloud["pts"]) < 5000:
        return P, {**rep, "steps": 0, "reason": "dogrulanmis nokta az"}
    if fill:
        rep.update(fill_missing(P, cloud, pool[:: max(1, len(pool) // 200)], deg))
    P = {k: torch.nn.Parameter(v) for k, v in P.items()}
    lr = {"means": 2e-5 * size, "scales": 2e-3, "quats": 5e-4, "opacities": 2.5e-2, "sh0": 1.5e-3, "shN": 7e-5}
    opt = torch.optim.Adam([{"params": [P[k]], "lr": v} for k, v in lr.items()], eps=1e-15)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.1 ** (1.0 / max(1, steps)))
    rng, order = np.random.default_rng(seed), []
    for step in range(steps):
        if not order:
            order = list(rng.permutation(train_idx))
        i = int(order.pop())
        gt = gts[i].float() / 255.0
        bg = torch.rand(3, device=gt.device)
        r, a, _ = _raster(P, viewmats[i], Ks[i], gt.shape[1], gt.shape[0], deg, "RGB")
        pred = r[0] + bg * (1 - a[0])
        keep = (masks[i] > 0) if masks[i] is not None else torch.ones(gt.shape[:2], dtype=torch.bool, device=gt.device)
        with torch.no_grad():
            gain = _gain(pred[keep], gt[keep])
        pred = torch.where(keep[..., None], pred * gain, gt)
        loss = 0.8 * (pred - gt).abs().sum() / (3 * keep.sum().clamp_min(1)) + 0.2 * (1.0 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))

        cam = pool[int(rng.integers(len(pool)))]
        with torch.no_grad():
            col, zb, ok = cloud_view(cloud, cam["K"], cam["vm"], cam["w"], cam["h"])
        if ok.sum() > 500:
            r, a, _ = _raster(P, cam["vm"], cam["K"], cam["w"], cam["h"], deg)
            p, d, al = (r[0, ..., :3] + bg * (1 - a[0]))[ok], r[0, ..., 3][ok], a[0, ..., 0][ok]
            loss = loss + w_free * (p - col[ok]).abs().mean() + w_depth * (1 - torch.minimum(d / zb[ok], zb[ok] / d.clamp_min(1e-3))).mean() + w_alpha * (1 - al).mean()
        s = torch.exp(P["scales"])
        loss = loss + 0.01 * torch.relu(s.max(1).values / s.median(1).values.clamp_min(1e-8) - 5.0).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 1000 == 0:
            log(f"[serbest] {step}/{steps} kayip {float(loss.detach()):.4f} {time.perf_counter() - t0:.0f} sn", flush=True)
    return {k: v.detach() for k, v in P.items()}, {**rep, "steps": steps, "sec": round(time.perf_counter() - t0, 1)}


def load_params(ply: Path, dev: str = "cuda") -> tuple[dict, int]:
    """A finished .ply back as training parameters."""
    import torch
    from splat_render import load_splat

    g = {k: torch.from_numpy(np.ascontiguousarray(v)).float().to(dev) for k, v in load_splat(ply).items()}
    n = len(g["xyz"])
    shN = g["rest"].view(n, 3, -1).transpose(1, 2).contiguous()
    P = {"means": g["xyz"], "quats": g["quat"], "scales": torch.log(g["scale"].clamp_min(1e-9)), "opacities": torch.logit(g["opacity"].view(n).clamp(1e-5, 1 - 1e-5)), "sh0": g["dc"][:, None], "shN": shN}
    return P, int(round(math.sqrt(shN.shape[1] + 1))) - 1


def load_photos(data: Path, masks: Path | None, poses: Path | None, long_side: int, dev: str = "cuda"):
    import torch
    from splat_render import load_views

    views = load_views(data, 10**6, long_side, masks, poses if poses is not None and poses.is_file() else None)
    vm = torch.eye(4, device=dev).repeat(len(views), 1, 1)
    vm[:, :3] = torch.tensor(np.stack([v["w2c"][:3, :4] for v in views]), dtype=torch.float32, device=dev)
    K = torch.tensor(np.stack([v["K"] for v in views]), dtype=torch.float32, device=dev)
    gts = [torch.from_numpy((v["gt"] * 255 + 0.5).astype(np.uint8)).to(dev) for v in views]
    return gts, [torch.from_numpy(v["mask"].astype(np.uint8)).to(dev) for v in views], vm, K, [v["name"] for v in views]


def main() -> None:
    ap = argparse.ArgumentParser(description="Modeli fotograf cekilmemis acilardan olc (GPU + gsplat)")
    ap.add_argument("data", type=Path)
    ap.add_argument("--masks", type=Path, default=None)
    ap.add_argument("--ref", type=Path, required=True, help="Dogrulanmis noktalari cikaran model klasoru")
    ap.add_argument("--model", action="append", required=True, help="isim=klasor")
    ap.add_argument("--ply", default="ODA_3DGS_TEMIZ.ply")
    ap.add_argument("--reach", type=float, action="append", default=None)
    ap.add_argument("--held-out", type=int, default=8, help="Yalnizca egitimde kullanilmayan her N. fotografin noktalari (0 = hepsi)")
    ap.add_argument("--eval-names", default="", help="Egitimde kullanilmayan fotograflarin adlari, virgulle (egitimde --eval-names verildiyse ayni liste)")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--sheet", type=Path, default=None, help="Yan yana: dogrulanmis noktalar | modeller")
    a = ap.parse_args()
    gts, masks, vm, Ks, names = load_photos(a.data, a.masks, a.ref / "refined_poses.json", 800)
    P, deg = load_params(a.ref / a.ply)
    from train_3dgs import split_frames

    src = split_frames(names, a.held_out, a.eval_names)[1] or list(range(len(gts)))
    cloud = build_cloud(P, gts, masks, vm, Ks, deg, sources=src)
    print(f"dogrulanmis nokta {len(cloud['pts'])}, piksellerin %{cloud['confirmed_pct']}'i, orta uzaklik {cloud['median_depth']:.2f}", flush=True)
    del P
    res = {}
    sizes = [g.shape[:2] for g in gts]
    sets = {r: make_cameras(cloud, vm, Ks, sizes, src, reach=r, fixed=True) for r in (a.reach or [0.1, 0.25, 0.4])}
    show = list(sets.values())[-1]
    show = show[:: max(1, len(show) // 12)][:12]
    pics = [[(cloud_view(cloud, c["K"], c["vm"], c["w"], c["h"])[0].clamp(0, 1) * 255).byte().cpu().numpy()] for c in show]
    for spec in a.model:
        name, folder = spec.split("=", 1)
        P, deg = load_params(Path(folder) / a.ply)
        for row, c in zip(pics, show):
            row.append((_raster(P, c["vm"], c["K"], c["w"], c["h"], deg, "RGB")[0][0, ..., :3].detach().clamp(0, 1) * 255).byte().cpu().numpy())
        res[name] = {str(r): evaluate(P, cloud, c, deg) for r, c in sets.items()}
        for r, v in res[name].items():
            print(name, "kayma", r, v, flush=True)
        del P
    if a.sheet is not None:
        import cv2

        small = [np.hstack([cv2.resize(x, (240, 320), interpolation=cv2.INTER_AREA) for x in r] + [np.zeros((320, 8, 3), np.uint8)]) for r in pics]
        cv2.imwrite(str(a.sheet), np.vstack([np.hstack(small[i : i + 2]) for i in range(0, len(small) // 2 * 2, 2)])[:, :, ::-1])
    if a.json is not None:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
