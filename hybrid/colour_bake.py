"""Last step of training: settle the model's own colours without the per-photo colour grid.

While training, every photo may correct colours region by region (shadows, lamps, automatic white balance). That protects
the geometry, but the model's own colour is then only fixed up to those corrections and can drift: on the real corridor a
blue-grey floor came out brown. Here the geometry is frozen and only colours are trained, with one brightness/white
balance gain per photo, which is all a viewer without photos can expect.
"""

from __future__ import annotations

import numpy as np


def _matched(pred, gt, keep):
    """One gain per colour channel for the whole photo."""
    p, g = pred[keep], gt[keep]
    return ((p * g).sum(0) / (p * p).sum(0).clamp_min(1e-6)).clamp(0.7, 1.4)


def photo_scores(params, gts: list, masks: list, viewmats, Ks, idx: list[int], sh_degree: int) -> list[float]:
    """PSNR of the plain model (no colour grid) against these photos, one gain per photo, masked pixels left out."""
    import torch
    from gsplat import rasterization

    out = []
    with torch.no_grad():
        for i in idx:
            gt = gts[i].float() / 255.0
            r, _, _ = rasterization(
                means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
                colors=torch.cat([params["sh0"], params["shN"]], 1), viewmats=viewmats[i : i + 1], Ks=Ks[i : i + 1],
                width=gt.shape[1], height=gt.shape[0], sh_degree=sh_degree, packed=False, near_plane=0.05,
            )
            keep = (masks[i] > 0) if masks[i] is not None else torch.ones(gt.shape[:2], dtype=torch.bool, device=gt.device)
            pred = r[0, ..., :3]
            mse = (((pred * _matched(pred, gt, keep)).clamp(0, 1) - gt)[keep] ** 2).mean()
            out.append(float(-10 * torch.log10(mse.clamp_min(1e-10))))
    return out


def bake_colours(params, gts: list, masks: list, viewmats, Ks, train_idx: list[int], ssim, sh_degree: int, steps: int = 3000, seed: int = 0) -> dict:
    """Changes params["sh0"] and params["shN"] in place. `gts`: HxWx3 uint8 tensors, `masks`: HxW (0 = ignore) or None."""
    import torch
    from gsplat import rasterization

    sh0 = torch.nn.Parameter(params["sh0"].detach().clone())
    shN = torch.nn.Parameter(params["shN"].detach().clone())
    means, quats = params["means"].detach(), params["quats"].detach()
    scales, opac = torch.exp(params["scales"].detach()), torch.sigmoid(params["opacities"].detach())
    opt = torch.optim.Adam([{"params": [sh0], "lr": 2.5e-3}, {"params": [shN], "lr": 1.25e-4}], eps=1e-15)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.05 ** (1.0 / max(1, steps)))
    rng, order, first, last = np.random.default_rng(seed), [], [], []
    for step in range(steps):
        if not order:
            order = list(rng.permutation(train_idx))
        i = int(order.pop())
        gt = gts[i].float() / 255.0
        r, _, _ = rasterization(
            means=means, quats=quats, scales=scales, opacities=opac, colors=torch.cat([sh0, shN], 1), viewmats=viewmats[i : i + 1], Ks=Ks[i : i + 1],
            width=gt.shape[1], height=gt.shape[0], sh_degree=sh_degree, packed=False, near_plane=0.05,
        )
        pred = r[0, ..., :3]
        keep = (masks[i] > 0) if masks[i] is not None else torch.ones(gt.shape[:2], dtype=torch.bool, device=gt.device)
        with torch.no_grad():
            gain = _matched(pred, gt, keep)
        pred = torch.where(keep[..., None], pred * gain, gt)
        l1 = (pred - gt).abs().sum() / (3 * keep.sum().clamp_min(1))
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        (first if step < len(train_idx) else last).append(float(l1.detach()))
    with torch.no_grad():
        params["sh0"].copy_(sh0)
        params["shN"].copy_(shN)
    return {"steps": steps, "l1_before": round(float(np.mean(first)), 4), "l1_after": round(float(np.mean(last[-len(train_idx) :])) if last else float(np.mean(first)), 4)}
