"""Compare finished models on the same photos, masks and measure (GPU with gsplat needed).

  python benchmarks/compare_models.py DATA --masks MASKS --model eski=/content/kor_v1 --model yeni=/content/oda_3dgs_out

Every photo: exposure matched, masked pixels left out. Held-out photos (every 8th, or the --eval-names given to the
training): their camera is refined first, as training did for the others. Use masks that do not come from one of the compared models.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid"))


def main() -> None:
    import torch
    from gsplat import rasterization

    from splat_render import load_splat, load_views
    from train_3dgs import apply_pose_delta, split_frames

    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--masks", type=Path, default=None)
    ap.add_argument("--model", action="append", required=True, help="isim=klasor")
    ap.add_argument("--ply", default="ODA_3DGS_TEMIZ.ply")
    ap.add_argument("--long-side", type=int, default=1200)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--eval-names", default="", help="Egitimde kullanilmayan fotograflarin adlari, virgulle (egitimde --eval-names verildiyse ayni liste)")
    ap.add_argument("--sheet", type=Path, default=None, help="Test fotograflari: gercek | modeller")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    dev, res, rows = "cuda", {}, {}
    for spec in a.model:
        name, folder = spec.split("=", 1)
        poses = Path(folder) / "refined_poses.json"
        views = load_views(a.data, 10**6, a.long_side, a.masks, poses if poses.is_file() else None)
        cen = np.stack([-v["w2c"][:3, :3].T @ v["w2c"][:3, 3] for v in views])
        size = float(np.linalg.norm(cen - cen.mean(0), axis=1).max())
        g = {k: torch.from_numpy(np.ascontiguousarray(v)).float().to(dev) for k, v in load_splat(Path(folder) / a.ply).items()}
        n = len(g["xyz"])
        cols = torch.cat([g["dc"][:, None], g["rest"].view(n, 3, -1).transpose(1, 2)], 1)
        deg = int(round(math.sqrt(cols.shape[1]))) - 1
        names = [v["name"] for v in views]
        tr_idx, te_idx = split_frames(names, a.test_every, a.eval_names)
        each = {}
        for i, v in enumerate(views):
            gt, keep = torch.from_numpy(v["gt"]).to(dev), torch.from_numpy(v["mask"]).to(dev)
            K = torch.tensor(v["K"], dtype=torch.float32, device=dev)[None]
            base = torch.eye(4, device=dev)
            base[:3] = torch.tensor(v["w2c"][:3, :4], dtype=torch.float32, device=dev)
            d = torch.zeros((2, 3), device=dev, requires_grad=True)
            opt = torch.optim.Adam([d], lr=0.03)
            best, pic, test = -1.0, None, i in te_idx
            for it in range(61 if test else 1):
                vm = apply_pose_delta(base, torch.stack([d[0], -d[0]]), torch.stack([d[1], -d[1]]), 0, size)[None]
                r, _, _ = rasterization(means=g["xyz"], quats=g["quat"], scales=g["scale"], opacities=g["opacity"], colors=cols, viewmats=vm, Ks=K,
                                        width=v["W"], height=v["H"], sh_degree=deg, packed=False, near_plane=0.05)
                p, t = r[0, ..., :3][keep], gt[keep]
                gain = ((p * t).sum(0) / (p * p).sum(0).clamp_min(1e-6)).clamp(0.8, 1.25).detach()
                db = -10 * math.log10(max(float((((p * gain).clamp(0, 1) - t) ** 2).mean()), 1e-10))
                if db > best:
                    best, pic = db, (r[0, ..., :3] * gain).clamp(0, 1).detach()
                if test and it < 60:
                    opt.param_groups[0]["lr"] = 0.03 * (1 - it / 70)
                    opt.zero_grad()
                    (p * gain - t).abs().mean().backward()
                    opt.step()
            each[v["name"]] = round(best, 2)
            if test and a.sheet is not None:
                rows.setdefault(v["name"], [(v["gt"] * 255).astype(np.uint8)]).append((pic.cpu().numpy() * 255).astype(np.uint8))
        te, tr = [names[i] for i in te_idx], [names[i] for i in tr_idx]
        res[name] = {"splats": n, "train_db": round(float(np.mean([each[x] for x in tr])), 2), "test_db": round(float(np.mean([each[x] for x in te])), 2),
                     "worst": sorted(each.items(), key=lambda kv: kv[1])[:6], "each": each}
        print(name, {k: v for k, v in res[name].items() if k != "each"}, flush=True)
        del g, cols
        torch.cuda.empty_cache()
    if a.json is not None:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.sheet is not None:
        small = [np.hstack([cv2.resize(x, (240, round(240 * x.shape[0] / x.shape[1]))) for x in r]) for r in rows.values()]
        top = max(s.shape[0] for s in small)
        small = [cv2.copyMakeBorder(s, 0, top - s.shape[0], 0, 12, cv2.BORDER_CONSTANT) for s in small]
        small += [np.zeros_like(small[0])] * (-len(small) % 3)
        cv2.imwrite(str(a.sheet), np.vstack([np.hstack(small[i : i + 3]) for i in range(0, len(small), 3)])[:, :, ::-1])


if __name__ == "__main__":
    main()
