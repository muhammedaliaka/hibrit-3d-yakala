"""Self-contained 3D Gaussian Splatting trainer (no gsplat/examples dependency).

Why this exists:
  gsplat's examples/simple_trainer.py breaks on Colab with PyTorch 2.14 / cu130 because of
    - fused-bilagrid / fused-ssim CUDA builds failing,
    - examples/datasets (namespace pkg) being shadowed by HuggingFace `datasets`,
    - pycolmap SceneManager fork (rmbrualla) conflicting with official pycolmap 4.x,
    - version drift between PyPI gsplat and examples/ on main.
  This script only needs: torch, gsplat (rasterization + DefaultStrategy), official pycolmap, numpy, opencv.

Pipeline:
  1. Undistort COLMAP OPENCV images -> PINHOLE (pycolmap.undistort_images).
  2. Init Gaussians from sparse 3D points (colors from COLMAP).
  3. Train with L1 + D-SSIM, gsplat DefaultStrategy densify/prune, progressive SH up to degree 3.
  4. Export standard INRIA-format 3DGS .ply (SuperSplat / LichtFeld Studio / Brush / Postshot compatible).

Usage:
  python hybrid/train_3dgs.py --data /content/oda_data --out /content/oda_3dgs_out --steps 7000
  python hybrid/train_3dgs.py --data <dir> --out <dir> --dry-run   # validate data only (no GPU / gsplat)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def find_sparse_dir(data: Path) -> Path:
    for cand in (data / "sparse" / "0", data / "sparse", data):
        if (cand / "cameras.bin").exists() or (cand / "cameras.txt").exists():
            return cand
    raise FileNotFoundError(f"COLMAP sparse model bulunamadi: {data}")


def undistort_to_pinhole(data: Path, work: Path) -> Path:
    """Returns dir containing images/ + sparse/ with PINHOLE cameras."""
    import pycolmap as pc

    sparse = find_sparse_dir(data)
    rec = pc.Reconstruction(str(sparse))
    # Check ONLY cameras actually used by registered images (pycolmap 4.x may leave an unused OPENCV camera entry!)
    models = {str(rec.camera(rec.image(i).camera_id).model).split(".")[-1] for i in rec.reg_image_ids()}
    if models <= {"PINHOLE", "SIMPLE_PINHOLE"}:
        print(f"[data] Kamera zaten pinhole ({models}), undistort atlandi.")
        return data

    out = work / "undistorted"
    sig = f"{sparse.resolve()}|{len(list((data / 'images').glob('*')))}"
    sig_file = out / ".source_sig"
    if (out / "sparse").exists() and (out / "images").exists() and sig_file.exists() and sig_file.read_text(encoding="utf-8").strip() == sig:
        print("[data] Onceki undistort ciktisi yeniden kullaniliyor.")
        return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[data] {models} -> PINHOLE undistort ediliyor...")
    pc.undistort_images(str(out), str(sparse), str(data / "images"))
    sig_file.write_text(sig, encoding="utf-8")
    return out


def load_scene(root: Path, max_side: int, mask_dir: Path | None = None):
    import pycolmap as pc

    sparse = find_sparse_dir(root)
    rec = pc.Reconstruction(str(sparse))
    img_dir = root / "images"
    auto_mask_dir = mask_dir if mask_dir is not None else (root / "masks" if (root / "masks").is_dir() else None)

    images, masks, viewmats, Ks, names = [], [], [], [], []
    for iid in sorted(rec.reg_image_ids()):
        im = rec.image(iid)
        cam = rec.camera(im.camera_id)
        path = img_dir / im.name
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[data] UYARI: okunamadi {path}")
            continue
        h, w = bgr.shape[:2]
        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        # Undistorted image size may differ from camera size -> rescale K to actual image
        sx, sy = w / cam.width, h / cam.height
        K[0, :] *= sx
        K[1, :] *= sy
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            K[:2, :] *= s
        # Optional static binary mask (255=keep room, 0=ignore finger/arm occluder!)
        m_arr = None
        if auto_mask_dir is not None:
            mp = auto_mask_dir / f"{Path(im.name).stem}.png"
            if mp.is_file():
                m_raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m_raw is not None:
                    m_arr = cv2.resize(m_raw, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                    m_arr = (m_arr > 127).astype(np.uint8)
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = np.eye(4)
        M[:3, :4] = cfw.matrix()
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        masks.append(m_arr)
        viewmats.append(M)
        Ks.append(K)
        names.append(im.name)

    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.float32) / 255.0
    errs = np.array([p.error for p in rec.points3D.values()], dtype=np.float32)
    if len(pts) == 0 or len(images) == 0:
        raise RuntimeError(f"Gecersiz COLMAP modeli: {len(images)} kare, {len(pts)} 3D nokta")
    keep = errs < np.percentile(errs, 98) if len(errs) > 50 else np.ones(len(errs), bool)
    pts, cols = pts[keep], cols[keep]

    centers = np.array([-(M[:3, :3].T @ M[:3, 3]) for M in viewmats])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1) or 1.0
    return images, masks, np.stack(viewmats), np.stack(Ks), names, pts, cols, scene_scale


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def ssim(img1, img2, window_size: int = 11):
    import torch
    import torch.nn.functional as F

    c = img1.shape[1]
    sigma = 1.5
    g = torch.exp(-((torch.arange(window_size, device=img1.device) - window_size // 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum()).float()
    win = (g[:, None] @ g[None, :]).expand(c, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=c)
    mu2 = F.conv2d(img2, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, win, padding=pad, groups=c) - mu1_sq
    s2 = F.conv2d(img2 * img2, win, padding=pad, groups=c) - mu2_sq
    s12 = F.conv2d(img1 * img2, win, padding=pad, groups=c) - mu12
    C1, C2 = 0.01**2, 0.03**2
    m = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return m.mean()


# ---------------------------------------------------------------------------
# PLY export (INRIA 3DGS layout)
# ---------------------------------------------------------------------------
def export_ply(params, path: Path) -> int:
    import torch

    with torch.no_grad():
        means = params["means"].detach().cpu().numpy()
        n = means.shape[0]
        normals = np.zeros_like(means)
        f_dc = params["sh0"].detach().transpose(1, 2).reshape(n, -1).cpu().numpy()
        f_rest = params["shN"].detach().transpose(1, 2).reshape(n, -1).cpu().numpy()
        opac = params["opacities"].detach().reshape(n, 1).cpu().numpy()
        scales = params["scales"].detach().cpu().numpy()
        quats = params["quats"].detach().cpu().numpy()

    attrs = np.concatenate([means, normals, f_dc, f_rest, opac, scales, quats], axis=1).astype(np.float32)
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(f_dc.shape[1])]
    names += [f"f_rest_{i}" for i in range(f_rest.shape[1])]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {nm}\n" for nm in names)
    header += "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(attrs.tobytes())
    return n


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train(args) -> None:
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    device = torch.device("cuda")
    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    root = undistort_to_pinhole(data, out)
    mask_dir = Path(args.mask_dir).resolve() if args.mask_dir else (data / "masks" if (data / "masks").is_dir() else None)
    images, masks, viewmats, Ks, names, pts, cols, scene_scale = load_scene(root, args.max_side, mask_dir)
    n_img = len(images)
    n_masked = sum(1 for m in masks if m is not None)
    H, W = images[0].shape[:2]
    print(f"[data] {n_img} kare ({n_masked} maskeli) | {W}x{H} | {len(pts)} baslangic noktasi | scene_scale={scene_scale:.3f}")

    gt_all = [torch.from_numpy(im).to(device) for im in images]  # uint8 on GPU
    mask_all = [torch.from_numpy(m).to(device) if m is not None else None for m in masks]
    viewmats_t = torch.from_numpy(viewmats).float().to(device)
    Ks_t = torch.from_numpy(Ks).float().to(device)

    # --- init gaussians
    means = torch.from_numpy(pts).float().to(device)
    with torch.no_grad():
        # mean distance to 3 nearest neighbours (chunked, no scipy needed)
        d_all = []
        for i in range(0, means.shape[0], 4096):
            d = torch.cdist(means[i : i + 4096], means)
            d_all.append(d.topk(4, largest=False).values[:, 1:].mean(1))
        dist = torch.cat(d_all).clamp_min(1e-7)
    scales = torch.log(dist * args.init_scale)[:, None].repeat(1, 3)
    N = means.shape[0]
    quats = torch.rand((N, 4), device=device)
    opacities = torch.logit(torch.full((N,), args.init_opacity, device=device))
    C0 = 0.28209479177387814
    sh0 = ((torch.from_numpy(cols).float().to(device) - 0.5) / C0)[:, None, :]
    shN = torch.zeros((N, (args.sh_degree + 1) ** 2 - 1, 3), device=device)

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(opacities),
            "sh0": torch.nn.Parameter(sh0),
            "shN": torch.nn.Parameter(shN),
        }
    ).to(device)
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
    }
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / args.steps))

    strategy = DefaultStrategy(verbose=False)
    strategy.refine_stop_iter = min(strategy.refine_stop_iter, int(args.steps * 0.75))
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    rng = np.random.default_rng(0)
    order = rng.permutation(n_img)
    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = int(order[step % n_img])
        if step % n_img == n_img - 1:
            order = rng.permutation(n_img)
        gt = gt_all[idx].float()[None] / 255.0
        h, w = gt.shape[1:3]
        sh_deg = min(step // 1000, args.sh_degree)

        colors = torch.cat([params["sh0"], params["shN"]], 1)
        renders, alphas, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=viewmats_t[idx : idx + 1],
            Ks=Ks_t[idx : idx + 1],
            width=w,
            height=h,
            sh_degree=sh_deg,
            packed=False,
            absgrad=False,
            near_plane=0.01,
            far_plane=1e10,
            render_mode="RGB",
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)

        pred = renders[..., :3]
        m_t = mask_all[idx]
        if m_t is not None:
            mf = m_t.float()[None, ..., None]
            l1 = (torch.abs(pred - gt) * mf).sum() / (mf.sum() * 3.0).clamp_min(1.0)
            ssim_v = ssim((pred * mf).permute(0, 3, 1, 2), (gt * mf).permute(0, 3, 1, 2))
        else:
            l1 = torch.abs(pred - gt).mean()
            ssim_v = ssim(pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
        loss = (1 - args.ssim_lambda) * l1 + args.ssim_lambda * (1 - ssim_v)
        # Scale-invariant max-scale regularization (works equally well on macro objects, rooms, and buildings!)
        if args.scale_reg > 0:
            sc_exp = torch.exp(params["scales"])
            loss = loss + args.scale_reg * (sc_exp.max(dim=1).values / max(scene_scale, 1e-6)).mean()
        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)

        if step % 500 == 0 or step == args.steps - 1:
            psnr = -10 * math.log10(max(float(torch.mean((pred.detach() - gt) ** 2)), 1e-10))
            print(
                f"[train] {step:5d}/{args.steps} | loss {loss.item():.4f} | PSNR {psnr:5.2f} dB | "
                f"gaussians {params['means'].shape[0]:,} | {time.perf_counter() - t0:6.1f}s",
                flush=True,
            )

    ply_path = out / "ODA_3DGS_MODELI.ply"
    n_final = export_ply(params, ply_path)

    # Auto-prune invisible ghost floaters (opacity < 0.05) & extreme bloated blobs into ODA_3DGS_TEMIZ.ply
    clean_ply_path = out / "ODA_3DGS_TEMIZ.ply"
    prune_stats = None
    if not args.no_prune:
        try:
            from prune_ply import prune_ply
            prune_stats = prune_ply(ply_path, clean_ply_path, min_opacity=0.05, max_scale_mult=18.0)
            print(f"[prune] {prune_stats['in_mb']} MB -> {prune_stats['out_mb']} MB (-{prune_stats['removed_pct']}%, {prune_stats['removed']:,} hayalet silindi)")
        except Exception as exc:
            print(f"[prune] atlandi: {exc}")

    # Quick eval on all views (both raw and pruned mask to prove ~0 dB loss from ghost removal!)
    psnrs = []
    clean_psnrs = []
    with torch.no_grad():
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        opac_sig = torch.sigmoid(params["opacities"])
        sc_exp = torch.exp(params["scales"])
        med_sc_t = sc_exp.max(dim=1).values.median()
        keep_mask = (opac_sig >= 0.05) & (sc_exp.max(dim=1).values <= med_sc_t * 18.0)
        for i in range(n_img):
            gt = gt_all[i].float()[None] / 255.0
            r, _, _ = rasterization(
                means=params["means"], quats=params["quats"], scales=sc_exp,
                opacities=opac_sig, colors=colors,
                viewmats=viewmats_t[i : i + 1], Ks=Ks_t[i : i + 1],
                width=gt.shape[2], height=gt.shape[1], sh_degree=args.sh_degree, packed=False,
            )
            psnrs.append(-10 * math.log10(max(float(torch.mean((r[..., :3] - gt) ** 2)), 1e-10)))
            if keep_mask.any() and i % 4 == 0:
                rc, _, _ = rasterization(
                    means=params["means"][keep_mask], quats=params["quats"][keep_mask], scales=sc_exp[keep_mask],
                    opacities=opac_sig[keep_mask], colors=colors[keep_mask],
                    viewmats=viewmats_t[i : i + 1], Ks=Ks_t[i : i + 1],
                    width=gt.shape[2], height=gt.shape[1], sh_degree=args.sh_degree, packed=False,
                )
                clean_psnrs.append(-10 * math.log10(max(float(torch.mean((rc[..., :3] - gt) ** 2)), 1e-10)))
            if i == n_img // 2:
                prev = (r[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                side = np.concatenate([images[i], prev], axis=1)
                cv2.imwrite(str(out / "onizleme_gercek_vs_3dgs.jpg"), cv2.cvtColor(side, cv2.COLOR_RGB2BGR))

    report = {
        "frames": n_img,
        "resolution": [W, H],
        "steps": args.steps,
        "init_points": int(len(pts)),
        "final_gaussians": int(n_final),
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "clean_psnr_db": round(float(np.mean(clean_psnrs)), 2) if clean_psnrs else None,
        "train_sec": round(time.perf_counter() - t0, 1),
        "ply": str(ply_path),
        "ply_mb": round(ply_path.stat().st_size / 1048576, 2),
        "clean_ply": str(clean_ply_path) if prune_stats else None,
        "clean_ply_mb": prune_stats["out_mb"] if prune_stats else None,
        "prune_stats": prune_stats,
    }
    (out / "3dgs_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== 3DGS TAMAMLANDI ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-contained gsplat 3DGS trainer")
    ap.add_argument("--data", required=True, help="Klasor: images/ + sparse/0/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--ssim-lambda", type=float, default=0.2)
    ap.add_argument("--scale-reg", type=float, default=0.01, help="Sivri igne ve sismis bulut azaltma katsayisi")
    ap.add_argument("--no-prune", action="store_true", help="Otomatik hayalet Gaussian temizligini kapat")
    ap.add_argument("--mask-dir", default="", help="Opsiyonel ikili maske klasoru (255=oda, 0=el/parmak engeli)")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--init-opacity", type=float, default=0.1)
    ap.add_argument("--dry-run", action="store_true", help="Sadece veri/undistort kontrolu (GPU gerekmez)")
    args = ap.parse_args()

    if args.dry_run:
        data = Path(args.data).resolve()
        out = Path(args.out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        root = undistort_to_pinhole(data, out)
        mask_dir = Path(args.mask_dir).resolve() if args.mask_dir else (data / "masks" if (data / "masks").is_dir() else None)
        images, masks, viewmats, Ks, names, pts, cols, scale = load_scene(root, args.max_side, mask_dir)
        print(json.dumps({
            "frames": len(images), "masked_frames": sum(1 for m in masks if m is not None),
            "size": list(images[0].shape[:2][::-1]), "points": int(len(pts)),
            "scene_scale": round(scale, 4), "K0": np.round(Ks[0], 2).tolist(),
        }, indent=2))
        return
    train(args)


if __name__ == "__main__":
    main()
