"""Free view (hybrid/free_view.py) on a textured wall with a known answer; the GPU renderer is replaced by exact ray casting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))


def main() -> None:
    try:
        import torch
    except ImportError:
        print("[PASS] v684_free_view: ATLANDI, bu bilgisayarda torch yok")
        return
    import free_view as fv

    wall = 4.0

    def colour(X):
        return torch.stack([0.5 + 0.3 * torch.sin(2.1 * X[..., 0]), 0.5 + 0.3 * torch.cos(1.7 * X[..., 1]), 0.45 + 0.2 * torch.sin(X[..., 0] + X[..., 1])], -1)

    def cast(P, vm, K, w, h, deg, mode="RGB+ED"):
        """A wall at z=4. P["hole"]: nothing inside this square; P["fog"]: a grey blob hanging at half the way."""
        cen = -(vm[:3, :3].T @ vm[:3, 3])
        far = fv.lift(torch.ones((h, w)), K, vm) - cen
        t = (wall - cen[2]) / far[..., 2]
        X = cen + far * t[..., None]
        rgb, d, a = colour(X), t.clone(), torch.ones((h, w))
        if P["hole"]:
            out = (X[..., 0].abs() < 0.6) & (X[..., 1].abs() < 0.6)
            rgb, d, a = torch.where(out[..., None], 0.0, rgb), torch.where(out, 0.0, d), torch.where(out, 0.0, a)
        if P["fog"]:
            t2 = (2.0 - cen[2]) / far[..., 2]
            Y = cen + far * t2[..., None]
            hit = (Y[..., 0] - 0.3).abs().maximum(Y[..., 1].abs()) < 0.25
            rgb, d = torch.where(hit[..., None], 0.2, rgb), torch.where(hit, t2, d)
        return torch.cat([rgb, d[..., None]], -1)[None], a[None, ..., None], {}

    real, fv._raster = fv._raster, cast
    try:
        n, h, w = 9, 120, 160
        K = torch.tensor([[110.0, 0, 80], [0, 110.0, 60], [0, 0, 1]])
        vms = torch.eye(4).repeat(n, 1, 1)
        vms[:, 0, 3] = -torch.linspace(-0.8, 0.8, n)
        good, hole, fog = {"hole": False, "fog": False}, {"hole": True, "fog": False}, {"hole": False, "fog": True}
        gain = torch.linspace(0.85, 1.15, n)  # automatic exposure
        gts = [((cast(good, vms[i], K, w, h, 0)[0][0, ..., :3] * gain[i]).clamp(0, 1) * 255).byte() for i in range(n)]
        Ks = K.repeat(n, 1, 1)
        masks = [None] * n
        masks[4] = torch.ones((h, w), dtype=torch.uint8)
        gts[4][:40, :40] = torch.tensor([250, 60, 20], dtype=torch.uint8)  # a red glove, masked
        masks[4][:40, :40] = 0
        cloud = fv.build_cloud(good, gts, masks, vms, Ks, 0)
        assert cloud["confirmed_pct"] > 80 and float((cloud["pts"][:, 2] - wall).abs().max()) < 1e-3, cloud["confirmed_pct"]
        assert float((cloud["cols"] - colour(cloud["pts"])).abs().mean()) < 0.03, "ortak renk pozlamadan etkilendi"
        # An unmasked hand in one photo is confirmed by nobody
        bare = fv.build_cloud(good, gts, [None] * n, vms, Ks, 0, sources=[4])
        full = fv.build_cloud(good, gts, masks, vms, Ks, 0, sources=[4])
        assert abs(len(bare["pts"]) - len(full["pts"])) < 0.02 * len(full["pts"]), (len(bare["pts"]), len(full["pts"]))
        cams = fv.make_cameras(cloud, vms, Ks, [(h, w)] * n, [2, 4, 6], fixed=True)
        z = [float(-(c["vm"][:3, :3].T @ c["vm"][:3, 3])[2]) for c in cams]
        assert len(cams) >= 12 and max(z) < wall - 0.3, (len(cams), z)
        # Walking backwards into a wall is not allowed: a second wall right behind the cameras
        behind = {**cloud, "pts": torch.cat([cloud["pts"], torch.cat([torch.rand(20000, 2) * 6 - 3, torch.full((20000, 1), -0.6)], 1)]), "cols": torch.cat([cloud["cols"], torch.rand(20000, 3)])}
        zb = [float(-(c["vm"][:3, :3].T @ c["vm"][:3, 3])[2]) for c in fv.make_cameras(behind, vms, Ks, [(h, w)] * n, [2, 4, 6], fixed=True)]
        assert min(zb) > -0.45, zb
        e = {k: fv.evaluate(p, cloud, cams, 0) for k, p in (("tam", good), ("delik", hole), ("sis", fog))}
        assert e["tam"]["db"] > 28 and e["tam"]["hole_pct"] < 0.5 and e["tam"]["front_pct"] < 0.5, e
        assert e["delik"]["hole_pct"] > 3 and e["delik"]["db"] < e["tam"]["db"] - 5, e
        assert e["sis"]["front_pct"] > 1 and e["sis"]["db"] < e["tam"]["db"] - 3, e
        # Missing confirmed points get splats, exactly on the wall and only inside the hole
        P = {**hole, "means": torch.zeros((1, 3)), "quats": torch.tensor([[1.0, 0, 0, 0]]), "scales": torch.zeros((1, 3)), "opacities": torch.zeros(1), "sh0": torch.zeros((1, 1, 3)), "shN": torch.zeros((1, 8, 3))}
        flags = {k: P.pop(k) for k in ("hole", "fog")}
        fv._raster = lambda q, *a, **k: cast(flags, *a, **k)
        r = fv.fill_missing(P, cloud, cams, 2)
        new = P["means"][1:]
        assert r["added"] > 50 and len(P["shN"]) == len(P["means"]) == r["added"] + 1, r
        assert float((new[:, 2] - wall).abs().max()) < 0.05 and float(new[:, :2].abs().max()) < 0.75, new.abs().max(0)
        print(f"[PASS] v684_free_view: tam {e['tam']['db']} dB, delik %{e['delik']['hole_pct']} ve sis %{e['sis']['front_pct']} goruldu, {r['added']} eksik nokta yalniz delige eklendi")
    finally:
        fv._raster = real


if __name__ == "__main__":
    main()
