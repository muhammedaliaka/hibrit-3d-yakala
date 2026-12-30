"""Depth of every photo taken from the finished 3DGS model instead of a single-photo guess.

The museum mesh, floor plan and "not scanned" areas are built from depth maps. Guessed depth has to be stretched to the
3D points photo by photo, which failed for half of the real corridor. The trained model already agrees with all photos,
so its own depth puts the mesh exactly where the model is. Pixels the model does not cover stay empty: nothing is invented.

Output: <out>/<photo>.npy = inverse depth in the scene's own units (float16), 0 = not covered. Needs a GPU with gsplat.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from splat_render import load_splat, load_views


def render_model_depths(ply: Path, data: Path, out: Path, poses: Path | None = None, long_side: int = 640, min_alpha: float = 0.6) -> dict:
    import torch
    from gsplat import rasterization

    g = {k: torch.from_numpy(np.ascontiguousarray(v)).float().cuda() for k, v in load_splat(ply).items()}
    out.mkdir(parents=True, exist_ok=True)
    covered = []
    for v in load_views(data, 10**6, long_side, None, poses):
        w2c = torch.eye(4, device="cuda")
        w2c[:3] = torch.tensor(v["w2c"][:3, :4], dtype=torch.float32)
        with torch.no_grad():
            d, a, _ = rasterization(
                means=g["xyz"], quats=g["quat"], scales=g["scale"], opacities=g["opacity"], colors=g["dc"], viewmats=w2c[None],
                Ks=torch.tensor(v["K"], dtype=torch.float32, device="cuda")[None], width=v["W"], height=v["H"],
                packed=False, near_plane=0.05, render_mode="ED",
            )
        d, a = d[0, ..., 0].cpu().numpy(), a[0, ..., 0].cpu().numpy()
        ok = (a >= min_alpha) & (d > 0.05)
        np.save(out / f"{Path(v['name']).stem}.npy", np.where(ok, 1.0 / np.maximum(d, 0.05), 0.0).astype(np.float16))
        covered.append(float(ok.mean()))
    return {"photos": len(covered), "covered_pct": round(100 * float(np.mean(covered)), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Egitilmis modelden her fotografin derinligi (muze agi icin)")
    ap.add_argument("ply", type=Path)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--poses", type=Path, default=None)
    a = ap.parse_args()
    print(json.dumps(render_model_depths(a.ply, a.data, a.out, a.poses)))


if __name__ == "__main__":
    main()
