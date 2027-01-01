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
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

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
    sig_src = sparse / "points3D.bin" if (sparse / "points3D.bin").is_file() else (sparse / "cameras.bin" if (sparse / "cameras.bin").is_file() else sparse)
    mtime_tag = int(sig_src.stat().st_mtime) if sig_src.exists() else 0
    sig = f"{sparse.resolve()}|{len(list((data / 'images').glob('*')))}|{mtime_tag}"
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


def load_scene(root: Path, max_side: int, mask_dir: Path | None = None, depth_dir: Path | None = None):
    import pycolmap as pc

    sparse = find_sparse_dir(root)
    rec = pc.Reconstruction(str(sparse))
    img_dir = root / "images"
    auto_mask_dir = mask_dir if mask_dir is not None else (root / "masks" if (root / "masks").is_dir() else None)

    images, masks, depths, viewmats, Ks, names = [], [], [], [], [], []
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
        # Optional Depth Anything V2 inverse-depth prior (.npy float32), RANSAC-aligned to COLMAP scale!
        d_arr = None
        d_is_metric = False
        if depth_dir is not None:
            dp = depth_dir / f"{Path(im.name).stem}.npy"
            if dp.is_file():
                d_raw = np.load(dp).astype(np.float32)
                if d_raw.ndim == 2:
                    d_rs = cv2.resize(d_raw, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
                    # Try fitting true COLMAP inverse-depth (a * d_rs + b ≈ 1/z_colmap) so walls lock to exact 3D distance!
                    try:
                        from seed_densify import fit_scale_shift_robust
                        cfw_d = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                        Md = cfw_d.matrix()
                        Rd, td = Md[:3, :3], Md[:3, 3]
                        ps_d, cs_d = [], []
                        dh, dw = d_rs.shape[:2]
                        for p2d in im.points2D:
                            if not p2d.has_point3D():
                                continue
                            p3d = rec.point3D(p2d.point3D_id)
                            if p3d.error > 1.8:
                                continue
                            xc = Rd @ p3d.xyz + td
                            if xc[2] <= 0.05:
                                continue
                            uu = int(round(p2d.xy[0] * dw / cam.width))
                            vv = int(round(p2d.xy[1] * dh / cam.height))
                            if 0 <= uu < dw and 0 <= vv < dh:
                                ps_d.append(float(d_rs[vv, uu]))
                                cs_d.append(1.0 / float(xc[2]))
                        fit_d = fit_scale_shift_robust(np.asarray(ps_d), np.asarray(cs_d))
                        if fit_d is not None:
                            a_d, b_d, _ = fit_d
                            d_arr = np.clip(a_d * d_rs + b_d, 0.0, 50.0).astype(np.float32)
                            d_is_metric = True
                        else:
                            d_arr = d_rs
                    except Exception:
                        d_arr = d_rs
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = np.eye(4)
        M[:3, :4] = cfw.matrix()
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        masks.append(m_arr)
        depths.append((d_arr, d_is_metric) if d_arr is not None else None)
        viewmats.append(M)
        Ks.append(K)
        names.append(im.name)

    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.float32) / 255.0
    errs = np.array([p.error for p in rec.points3D.values()], dtype=np.float32)
    if len(pts) == 0 or len(images) == 0:
        raise RuntimeError(f"Gecersiz COLMAP modeli: {len(images)} kare, {len(pts)} 3D nokta")
    keep = errs <= np.percentile(errs, 98) if len(errs) > 50 else np.ones(len(errs), bool)
    pts, cols = pts[keep], cols[keep]

    centers = np.array([-(M[:3, :3].T @ M[:3, 3]) for M in viewmats])
    cam_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1) or 1.0
    pt_radius = float(np.percentile(np.linalg.norm(pts - np.median(pts, axis=0), axis=1), 90)) if len(pts) >= 10 else 1.0
    # Prevent scene_scale collapse when user stood near center with low translation parallax!
    scene_scale = max(cam_scale, pt_radius * 0.65, 1.0)
    return images, masks, depths, np.stack(viewmats), np.stack(Ks), names, pts, cols, scene_scale


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
_SSIM_WIN_CACHE: dict[tuple, object] = {}


def ssim(img1, img2, window_size: int = 11):
    import torch
    import torch.nn.functional as F

    c = img1.shape[1]
    key = (img1.device, c, window_size)
    win = _SSIM_WIN_CACHE.get(key)
    if win is None:
        sigma = 1.5
        g = torch.exp(-((torch.arange(window_size, device=img1.device) - window_size // 2) ** 2) / (2 * sigma**2))
        g = (g / g.sum()).float()
        win = (g[:, None] @ g[None, :]).expand(c, 1, window_size, window_size).contiguous()
        _SSIM_WIN_CACHE[key] = win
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
        quats = torch.nn.functional.normalize(params["quats"].detach(), dim=-1).cpu().numpy()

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
def depth_correlation_loss(pred_depth, gt_inv_depth, valid_mask):
    """Scale- and shift-invariant Pearson correlation loss between predicted 1/depth and prior."""
    import torch

    h, w = pred_depth.shape
    stride = 4 if max(h, w) > 1200 else (2 if max(h, w) > 700 else 1)
    if stride > 1:
        pred_depth = pred_depth[::stride, ::stride]
        gt_inv_depth = gt_inv_depth[::stride, ::stride]
        valid_mask = valid_mask[::stride, ::stride]
    pd = pred_depth[valid_mask]
    gd = gt_inv_depth[valid_mask]
    if pd.numel() < 128:
        return pred_depth.sum() * 0.0
    pi = 1.0 / pd.clamp_min(1e-3)
    pi = pi - pi.mean()
    gd = gd - gd.mean()
    denom = (pi.norm() * gd.norm()).clamp_min(1e-6)
    corr = (pi * gd).sum() / denom
    return (1.0 - corr).clamp(0.0, 2.0)


def flat_wall_depth_loss(pred_depth, gt_rgb_hwc, valid_mask):
    """Edge-aware second-order inverse-depth curvature loss (exact 0 on ANY tilted flat wall/floor/ceiling!).

    In pinhole projection, a plane aX + bY + cZ = d satisfies 1/Z = alpha*u + beta*v + gamma,
    so second differences of normalized (1/Z) vanish identically on real flat walls while strongly
    penalizing wavy clouds and mid-air wall fragments on textureless surfaces.
    """
    import torch

    h, w = pred_depth.shape
    stride = 4 if max(h, w) > 900 else (2 if max(h, w) > 450 else 1)
    if stride > 1:
        pred_depth = pred_depth[::stride, ::stride]
        gt_rgb_hwc = gt_rgb_hwc[::stride, ::stride]
        valid_mask = valid_mask[::stride, ::stride]
    if valid_mask.sum() < 128:
        return pred_depth.sum() * 0.0
    inv_d = 1.0 / pred_depth.clamp_min(1e-3)
    med = inv_d[valid_mask].median().clamp_min(1e-4)
    inv_n = (inv_d / med).clamp(0.0, 4.0)

    # 2nd-order finite differences along X and Y (zero on any angled plane!)
    dxx = torch.abs(inv_n[:, 2:] - 2.0 * inv_n[:, 1:-1] + inv_n[:, :-2])
    dyy = torch.abs(inv_n[2:, :] - 2.0 * inv_n[1:-1, :] + inv_n[:-2, :])

    # Edge weights from GT image luminance gradient (keeps real furniture jumps razor-sharp!)
    luma = 0.299 * gt_rgb_hwc[..., 0] + 0.587 * gt_rgb_hwc[..., 1] + 0.114 * gt_rgb_hwc[..., 2]
    gx = torch.abs(luma[:, 2:] - luma[:, :-2])
    gy = torch.abs(luma[2:, :] - luma[:-2, :])
    wx = torch.exp(-12.0 * gx) * (valid_mask[:, 2:] & valid_mask[:, 1:-1] & valid_mask[:, :-2]).float()
    wy = torch.exp(-12.0 * gy) * (valid_mask[2:, :] & valid_mask[1:-1, :] & valid_mask[:-2, :]).float()

    lx = (dxx * wx).sum() / wx.sum().clamp_min(1.0)
    ly = (dyy * wy).sum() / wy.sum().clamp_min(1.0)
    return lx + ly


def depth_normal_smooth_loss(pred_depth, K_mat, gt_rgb_hwc, valid_mask):
    """PGSR/DN-Splatter inspired depth-derived surface normal smoothness (kills wall/floor wrinkles!)."""
    import torch
    import torch.nn.functional as F

    h, w = pred_depth.shape
    if h < 16 or w < 16 or valid_mask.sum() < 256:
        return pred_depth.sum() * 0.0
    # Strided evaluation on high-res frames cuts cost 4-16x with identical planar accuracy
    stride = 4 if max(h, w) > 1200 else (2 if max(h, w) > 700 else 1)
    if stride > 1:
        d = pred_depth[::stride, ::stride]
        rgb = gt_rgb_hwc[::stride, ::stride]
        vm = valid_mask[::stride, ::stride]
        inv_s = 1.0 / float(stride)
        fx, fy, cx, cy = K_mat[0, 0] * inv_s, K_mat[1, 1] * inv_s, K_mat[0, 2] * inv_s, K_mat[1, 2] * inv_s
    else:
        d, rgb, vm = pred_depth, gt_rgb_hwc, valid_mask
        fx, fy, cx, cy = K_mat[0, 0], K_mat[1, 1], K_mat[0, 2], K_mat[1, 2]

    hh, ww = d.shape
    ys = torch.arange(hh, device=d.device, dtype=d.dtype)
    xs = torch.arange(ww, device=d.device, dtype=d.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    z = d.clamp_min(1e-3)
    P = torch.stack([(xx - cx) * z / fx.clamp_min(1.0), (yy - cy) * z / fy.clamp_min(1.0), z], dim=-1)
    dpu = P[1:-1, 2:, :] - P[1:-1, :-2, :]
    dpv = P[2:, 1:-1, :] - P[:-2, 1:-1, :]
    nrm = F.normalize(torch.cross(dpu, dpv, dim=-1), dim=-1, eps=1e-6)
    vm_in = vm[1:-1, 1:-1]
    luma = 0.299 * rgb[1:-1, 1:-1, 0] + 0.587 * rgb[1:-1, 1:-1, 1] + 0.114 * rgb[1:-1, 1:-1, 2]

    dx_n = 1.0 - (nrm[:, 1:, :] * nrm[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
    dy_n = 1.0 - (nrm[1:, :, :] * nrm[:-1, :, :]).sum(dim=-1).clamp(-1.0, 1.0)
    wx = torch.exp(-14.0 * torch.abs(luma[:, 1:] - luma[:, :-1])) * (vm_in[:, 1:] & vm_in[:, :-1]).float()
    wy = torch.exp(-14.0 * torch.abs(luma[1:, :] - luma[:-1, :])) * (vm_in[1:, :] & vm_in[:-1, :]).float()
    return (dx_n * wx).sum() / wx.sum().clamp_min(1.0) + (dy_n * wy).sum() / wy.sum().clamp_min(1.0)


def _so3_exp_single(w):
    """Differentiable Rodrigues exp-map so(3) -> SO(3) (smooth at w=0 for SE(3) pose refinement)."""
    import torch

    theta2 = (w * w).sum()
    theta = torch.sqrt(theta2 + 1e-12)
    A = torch.where(theta < 1e-3, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    B = torch.where(theta < 1e-3, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    wx, wy, wz = w[0], w[1], w[2]
    z = w.new_zeros(())
    K = torch.stack([
        torch.stack([z, -wz, wy]),
        torch.stack([wz, z, -wx]),
        torch.stack([-wy, wx, z]),
    ])
    eye = torch.eye(3, device=w.device, dtype=w.dtype)
    return eye + A * K + B * (K @ K)


def apply_pose_delta(viewmat_4x4, delta_rot_all, delta_trans_all, idx: int, scene_scale: float):
    """Apply zero-mean bounded SE(3) refinement to camera viewmat (eliminates residual COLMAP drift!)."""
    import torch

    dr_c = delta_rot_all - delta_rot_all.mean(dim=0, keepdim=True)
    dt_c = delta_trans_all - delta_trans_all.mean(dim=0, keepdim=True)
    w = 0.026 * torch.tanh(dr_c[idx])  # max +-1.5 deg per axis
    dt = (0.015 * float(scene_scale)) * torch.tanh(dt_c[idx])
    dR = _so3_exp_single(w)
    R = viewmat_4x4[:3, :3]
    t = viewmat_4x4[:3, 3]
    out = viewmat_4x4.clone()
    out[:3, :3] = dR @ R
    out[:3, 3] = dR @ t + dt
    return out


class PurePyTorchBilagrid:
    """Zero-compile spatial 3D bilateral grid (levels spatially varying shadows/LEDs with zero brightness drift!)."""

    def __init__(self, n_img: int, device, grid_d: int = 8, grid_h: int = 12, grid_w: int = 12):
        import torch

        self.grids = torch.nn.Parameter(torch.zeros((n_img, 12, grid_d, grid_h, grid_w), device=device))
        self._coord_cache: dict[tuple, object] = {}

    def apply(self, pred_bhwc, idx: int):
        import torch
        import torch.nn.functional as F

        _, h, w, _ = pred_bhwc.shape
        # Evaluate 8x12x12 bilateral grid at ~1/4 res (still >30x finer than grid) -> 6-8x faster!
        stride = 4 if max(h, w) > 900 else (2 if max(h, w) > 450 else 1)
        gh = max(16, (h + stride - 1) // stride)
        gw = max(16, (w + stride - 1) // stride)
        key = (gh, gw, pred_bhwc.device, pred_bhwc.dtype)
        xy = self._coord_cache.get(key)
        if xy is None:
            ys = torch.linspace(-1.0, 1.0, gh, device=pred_bhwc.device, dtype=pred_bhwc.dtype)
            xs = torch.linspace(-1.0, 1.0, gw, device=pred_bhwc.device, dtype=pred_bhwc.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            xy = (xx, yy)
            self._coord_cache[key] = xy
        xx, yy = xy
        # Guidance channel = luminance mapped to [-1, 1]
        if stride > 1:
            p_sub = pred_bhwc[0, ::stride, ::stride, :]
            if p_sub.shape[0] != gh or p_sub.shape[1] != gw:
                p_sub = F.interpolate(pred_bhwc.permute(0, 3, 1, 2), size=(gh, gw), mode="area")[0].permute(1, 2, 0)
        else:
            p_sub = pred_bhwc[0]
        luma = (0.299 * p_sub[..., 0] + 0.587 * p_sub[..., 1] + 0.114 * p_sub[..., 2]).clamp(0.0, 1.0)
        zz = luma * 2.0 - 1.0
        coords = torch.stack([xx, yy, zz], dim=-1)[None, None]  # (1, 1, gh, gw, 3)

        # Identity-centered across cameras -> mean scene exposure of exported PLY NEVER drifts dark!
        dg = self.grids - self.grids.mean(dim=0, keepdim=True)
        samp = F.grid_sample(dg[idx : idx + 1], coords, mode="bilinear", padding_mode="border", align_corners=True)
        coeff_lo = 0.22 * torch.tanh(samp[:, :, 0, :, :])  # (1, 12, gh, gw)
        if gh != h or gw != w:
            coeff = F.interpolate(coeff_lo, size=(h, w), mode="bilinear", align_corners=False)
        else:
            coeff = coeff_lo
        c = coeff.permute(0, 2, 3, 1)  # (1, h, w, 12)
        r_in, g_in, b_in = pred_bhwc[..., 0], pred_bhwc[..., 1], pred_bhwc[..., 2]
        dr = c[..., 0] * r_in + c[..., 1] * g_in + c[..., 2] * b_in + c[..., 3]
        dg_c = c[..., 4] * r_in + c[..., 5] * g_in + c[..., 6] * b_in + c[..., 7]
        db = c[..., 8] * r_in + c[..., 9] * g_in + c[..., 10] * b_in + c[..., 11]
        adj = torch.stack([dr, dg_c, db], dim=-1)
        return (pred_bhwc + adj).clamp(0.0, 1.0)

    def tv_loss(self, idx: int):
        g = self.grids[idx]
        return (
            (g[:, 1:, :, :] - g[:, :-1, :, :]).pow(2).mean()
            + (g[:, :, 1:, :] - g[:, :, :-1, :]).pow(2).mean()
            + (g[:, :, :, 1:] - g[:, :, :, :-1]).pow(2).mean()
            + 0.05 * g.pow(2).mean()
        )


def resolve_auto_steps(n_img: int, scene_type: str, strategy_name: str) -> int:
    """Dynamic optimal step budget (replaces blind fixed 7000 steps!)."""
    if scene_type == "object":
        base = 12000 if n_img <= 45 else (15000 if n_img <= 80 else 18000)
    else:
        base = 15000 if n_img <= 55 else (20000 if n_img <= 105 else 26000)
    return base if strategy_name == "mcmc" else min(base, 18000)


def metric_inv_depth_loss(pred_depth, gt_colmap_inv_depth, valid_mask):
    """Scale-locked Smooth-L1 inverse-depth loss against COLMAP-RANSAC-aligned Depth Anything V2!"""
    import torch
    import torch.nn.functional as F

    h, w = pred_depth.shape
    stride = 4 if max(h, w) > 1200 else (2 if max(h, w) > 700 else 1)
    if stride > 1:
        pred_depth = pred_depth[::stride, ::stride]
        gt_colmap_inv_depth = gt_colmap_inv_depth[::stride, ::stride]
        valid_mask = valid_mask[::stride, ::stride]
    m = valid_mask & (gt_colmap_inv_depth > 1e-4)
    if m.sum() < 128:
        return pred_depth.sum() * 0.0
    pi = 1.0 / pred_depth[m].clamp_min(1e-3)
    gi = gt_colmap_inv_depth[m]
    med = gi.median().clamp_min(1e-4)
    # Normalize by frame median so loss scale is uniform across rooms of any COLMAP unit scale!
    return F.smooth_l1_loss(pi / med, gi / med, beta=0.15)


def warp_aux_dir_to_pinhole(
    src_data: Path,
    undist_root: Path,
    aux_dir: Path,
    out_dir: Path,
    kind: str = "mask",
) -> Path | None:
    """Exact FULL_OPENCV/OPENCV -> PINHOLE remap for masks (.png) or depth maps (.npy).

    Fixes the huge bug where ultra-wide 0.6x lenses dropped ALL finger/person masks during undistort!
    Uses pycolmap vectorized C++ `img_from_cam` (0.0 px drift, INTER_NEAREST for binary masks).
    """
    import pycolmap as pc

    if not aux_dir.is_dir():
        return None
    sp_src = find_sparse_dir(src_data)
    sp_dst = find_sparse_dir(undist_root)
    rec_src = pc.Reconstruction(str(sp_src))
    rec_dst = pc.Reconstruction(str(sp_dst))
    dst_by_name = {rec_dst.image(i).name: rec_dst.image(i) for i in rec_dst.reg_image_ids()}
    out_dir.mkdir(parents=True, exist_ok=True)

    warped = 0
    for iid in sorted(rec_src.reg_image_ids()):
        im_s = rec_src.image(iid)
        im_d = dst_by_name.get(im_s.name)
        if im_d is None:
            continue
        stem = Path(im_s.name).stem
        ext = ".png" if kind == "mask" else ".npy"
        src_p = aux_dir / f"{stem}{ext}"
        if not src_p.is_file():
            continue
        dst_p = out_dir / f"{stem}{ext}"
        if dst_p.is_file() and dst_p.stat().st_mtime >= src_p.stat().st_mtime:
            warped += 1
            continue
        cam_s = rec_src.camera(im_s.camera_id)
        cam_d = rec_dst.camera(im_d.camera_id)
        if kind == "mask":
            arr = cv2.imread(str(src_p), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                continue
        else:
            arr = np.load(src_p).astype(np.float32)
            if arr.ndim != 2:
                continue

        ah, aw = arr.shape[:2]
        dw, dh = int(cam_d.width), int(cam_d.height)
        fx_d, fy_d, cx_d, cy_d = [float(x) for x in cam_d.params[:4]]
        # Map every undistorted pinhole pixel (u, v) -> normalized ray -> distorted source pixel!
        ys, xs = np.mgrid[0:dh, 0:dw].astype(np.float64)
        rays = np.stack([(xs - cx_d) / fx_d, (ys - cy_d) / fy_d, np.ones_like(xs)], axis=-1).reshape(-1, 3)
        dist_uv = cam_s.img_from_cam(rays, check_cheirality=False)
        if dist_uv is None:
            continue
        dist_uv = np.asarray(dist_uv, dtype=np.float64).reshape(dh, dw, 2)
        map_x = (dist_uv[..., 0] * (aw / float(cam_s.width))).astype(np.float32)
        map_y = (dist_uv[..., 1] * (ah / float(cam_s.height))).astype(np.float32)
        interp = cv2.INTER_NEAREST if kind == "mask" else cv2.INTER_LINEAR
        border_v = 0 if kind == "mask" else 0.0
        remapped = cv2.remap(arr, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border_v)
        if kind == "mask":
            cv2.imwrite(str(dst_p), remapped)
        else:
            np.save(str(dst_p), remapped.astype(np.float32))
        warped += 1

    if warped == 0:
        return None
    print(f"[{kind}-sync] {warped} {kind} haritasi FULL_OPENCV->PINHOLE sifir-kayma ile hizalandi!")
    return out_dir


def _resolve_sync_dirs(args, data: Path, root: Path) -> tuple[Path | None, Path | None]:
    """Never apply distorted OPENCV/FULL_OPENCV masks or depths onto undistorted PINHOLE images!

    If source masks/depths exist for the distorted camera, warp them into `undistorted/` with exact
    pycolmap `img_from_cam` remapping instead of silently throwing away finger/object masks!
    """
    was_undistorted = (root.resolve() != data.resolve())
    if args.mask_dir:
        mask_dir: Path | None = Path(args.mask_dir).resolve()
        if was_undistorted and mask_dir == (data / "masks").resolve():
            mask_dir = warp_aux_dir_to_pinhole(data, root, mask_dir, root / "masks", kind="mask")
    else:
        src_m = (data / "masks").resolve()
        if not was_undistorted and src_m.is_dir():
            mask_dir = src_m
        elif was_undistorted and src_m.is_dir():
            mask_dir = warp_aux_dir_to_pinhole(data, root, src_m, root / "masks", kind="mask")
        else:
            mask_dir = None

    depth_dir: Path | None = Path(args.depth_dir).resolve() if args.depth_dir else None
    if was_undistorted and depth_dir is not None and depth_dir == (data / "depths").resolve():
        depth_dir = warp_aux_dir_to_pinhole(data, root, depth_dir, root / "depths", kind="depth")
    return mask_dir, depth_dir


def ckpt_recipe(args, names: list[str], viewmats) -> str:
    """Short fingerprint of what a checkpoint depends on: photos, camera poses and the settings that shape the model."""
    import hashlib

    poses = np.round(np.stack([np.asarray(v, dtype=np.float64) for v in viewmats]), 4) + 0.0
    keys = ("mode", "strategy", "opacity_reg", "aniso_mode", "sh_degree")
    what = {k: getattr(args, k, None) for k in keys}
    if getattr(args, "mask_candidates", ""):
        what["people_hidden"] = True  # a model that already learned the hands cannot judge them any more
    if getattr(args, "eval_names", ""):
        what["held_out"] = args.eval_names  # a model that already learned a photo cannot be tested on it
    head = json.dumps([what, list(names)], sort_keys=True)
    return hashlib.sha1(head.encode() + poses.tobytes()).hexdigest()[:12]


def split_frames(names: list[str], every: int, fixed: str = "") -> tuple[list[int], list[int]]:
    """(training, held-out) frame numbers. `fixed` names the held-out photos ("photo_0008.jpg,photo_0016.jpg"), so
    two maps of the same scan are scored on the same photos even when one map holds more photos than the other."""
    want = {w.strip() for w in fixed.split(",") if w.strip()}
    if want:
        held = [i for i, nm in enumerate(names) if nm in want]
        missing = sorted(want - set(names))
        if missing:
            raise ValueError(f"--eval-names: haritada olmayan fotograf: {', '.join(missing)}")
        if len(held) == len(names):
            raise ValueError("--eval-names: egitime fotograf kalmadi")
    elif every > 1 and len(names) >= every * 2:
        held = list(range(0, len(names), every))
    else:
        held = []
    return [i for i in range(len(names)) if i not in set(held)], held


def train(args) -> None:
    import inspect
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    use_2dgs = (args.mode == "2dgs")
    raster_2dgs = None
    if use_2dgs:
        try:
            from gsplat.rendering import rasterization_2dgs
            raster_2dgs = rasterization_2dgs
        except Exception as exc:
            print(f"[2dgs] rasterization_2dgs bulunamadi ({exc}), 3DGS + surfel duzlestirme moduna geciliyor.")
            use_2dgs = False

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    root = undistort_to_pinhole(data, out)
    mask_dir, depth_dir = _resolve_sync_dirs(args, data, root)
    images, masks, depths, viewmats, Ks, names, pts, cols, scene_scale = load_scene(root, args.max_side, mask_dir, depth_dir)
    n_img = len(images)
    # Possible hands, feet and visitors (find_people.py) stay hidden until the model can judge them
    cand_labels: list[np.ndarray | None] = [None] * len(images)
    masks_before = list(masks)
    if args.mask_candidates:
        for i, nm in enumerate(names):
            lab = cv2.imread(str(Path(args.mask_candidates) / f"{Path(nm).stem}.png"), cv2.IMREAD_GRAYSCALE)
            if lab is not None and lab.any():
                cand_labels[i] = cv2.resize(lab, images[i].shape[1::-1], interpolation=cv2.INTER_NEAREST)
                masks[i] = ((cand_labels[i] == 0) & (masks[i] > 0 if masks[i] is not None else True)).astype(np.uint8)
        print(f"[aday] {sum(c is not None for c in cand_labels)} fotografta el/ayak/kisi adayi var; simdilik gizli, karari model verecek")
    n_masked = sum(1 for m in masks if m is not None)
    n_depth = sum(1 for d in depths if d is not None)
    H, W = images[0].shape[:2]
    print(
        f"[data] {n_img} kare ({n_masked} maskeli, {n_depth} derinlikli) | {W}x{H} | "
        f"{len(pts)} baslangic noktasi | scene_scale={scene_scale:.3f} | "
        f"exp_comp={args.exposure_comp} | absgrad={args.absgrad}"
    )

    # Optional dense seed cloud fusion (from hybrid/seed_densify.py -> fills featureless white walls!)
    if args.seed_ply:
        sp_path = Path(args.seed_ply)
        if sp_path.is_file():
            try:
                with open(sp_path, "rb") as f:
                    hdr = b""
                    while True:
                        ln = f.readline()
                        if not ln:
                            break
                        hdr += ln
                        if ln.strip() == b"end_header":
                            break
                    h_txt = hdr.decode("ascii")
                    nv = int([l for l in h_txt.splitlines() if l.startswith("element vertex ")][0].split()[-1])
                    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
                    sd = np.fromfile(f, dtype=dt, count=nv)
                s_pts = np.stack([sd["x"], sd["y"], sd["z"]], axis=1).astype(np.float32)
                s_cols = np.stack([sd["r"], sd["g"], sd["b"]], axis=1).astype(np.float32) / 255.0
                fin = np.all(np.isfinite(s_pts), axis=1)
                s_pts, s_cols = s_pts[fin], s_cols[fin]
                pts = np.concatenate([pts, s_pts], axis=0)
                cols = np.concatenate([cols, s_cols], axis=0)
                print(f"[seed] +{len(s_pts):,} yogun duvar/tavan tohum noktasi eklendi (toplam: {len(pts):,})")
            except Exception as exc:
                print(f"[seed] okunamadi, atlandi: {exc}")

    gt_all = [torch.from_numpy(im).to(device) for im in images]  # uint8 on GPU
    mask_all = [torch.from_numpy(m).to(device) if m is not None else None for m in masks]
    depth_all = [(torch.from_numpy(d[0]).to(device), bool(d[1])) if d is not None else None for d in depths]
    n_metric_depth = sum(1 for d in depth_all if d is not None and d[1])
    print(f"[geom] mode={'2DGS' if use_2dgs else '3DGS'} | metric_depth_views={n_metric_depth}/{n_img} | flat_surfel={args.flat_surfel_reg} | flat_wall={args.flat_wall_reg}")
    viewmats_t = torch.from_numpy(viewmats).float().to(device)
    Ks_t = torch.from_numpy(Ks).float().to(device)
    # Exact 3D camera optical centers (-R^T t) for near-camera free-space floater carving!
    cam_centers_t = -(viewmats_t[:, :3, :3].transpose(1, 2) @ viewmats_t[:, :3, 3:4]).squeeze(-1)
    cam_centers_np = cam_centers_t.detach().cpu().numpy().astype(np.float64)
    # Scene-type adaptive defaults: `object` (MODEL) looks inward with crisp alpha-mask supervision!
    is_object_mode = (args.scene_type == "object")
    if is_object_mode:
        free_space_r = 0.0
        eff_flat_wall = 0.0
        eff_random_bg = True
    else:
        free_space_r = float(args.free_space_ratio) * float(scene_scale)
        eff_flat_wall = float(args.flat_wall_reg)
        eff_random_bg = bool(args.random_bg)
    near_plane_val = max(0.05, 0.025 * float(scene_scale))

    # Resolve strategy (SOTA 3DGS-MCMC with automatic fallback to DefaultStrategy!)
    use_mcmc = (args.strategy == "mcmc") and (not use_2dgs)
    MCMCStrategy = None
    if use_mcmc:
        try:
            from gsplat.strategy import MCMCStrategy as _MCMC
            MCMCStrategy = _MCMC
        except Exception as exc:
            print(f"[strategy] MCMCStrategy bulunamadi ({exc}), DefaultStrategy kullanilacak.")
            use_mcmc = False
    eff_strategy = "mcmc" if use_mcmc else "default"
    eff_steps = int(args.steps) if int(args.steps) > 0 else resolve_auto_steps(n_img, args.scene_type, eff_strategy)
    eff_cap_max = int(args.mcmc_cap_max) if int(args.mcmc_cap_max) > 0 else int(np.clip(n_img * 8000, 300_000, 900_000))
    use_progressive = (not args.no_progressive) and (max(H, W) >= 1200)
    use_packed = bool(args.packed) and (not use_2dgs)
    print(
        f"[v6.6] scene_type={args.scene_type} | strategy={eff_strategy} (cap={eff_cap_max:,}) | steps={eff_steps} | "
        f"progressive={use_progressive} | packed={use_packed} | pose_opt={args.pose_opt} | bilagrid={args.bilagrid} | "
        f"normal_reg={args.normal_reg} | random_bg={eff_random_bg}"
    )

    # --- init gaussians
    means = torch.from_numpy(pts).float().to(device)
    with torch.no_grad():
        # mean distance to 3 nearest neighbours (chunked, no scipy needed)
        d_all = []
        nn_step = max(1, min(4096, 2**28 // means.shape[0]))  # at most 1 GB at a time (4096 rows of 540,000 points need 8 GB)
        for i in range(0, means.shape[0], nn_step):
            d = torch.cdist(means[i : i + nn_step], means)
            d_all.append(d.topk(4, largest=False).values[:, 1:].mean(1))
        dist = torch.cat(d_all).clamp_min(1e-7)
    scales = torch.log(dist * args.init_scale)[:, None].repeat(1, 3)
    N = means.shape[0]
    # Clean unit identity quaternions (avoids biased unnormalized positive torch.rand ellipsoids!)
    quats = torch.zeros((N, 4), device=device)
    quats[:, 0] = 1.0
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
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / eff_steps))

    # Optional pure-PyTorch Spatial Bilateral Grid OR per-view zero-mean exposure compensation
    bilagrid = bg_opt = None
    exp_gain = exp_bias = exp_opt = None
    if args.bilagrid:
        bilagrid = PurePyTorchBilagrid(n_img, device)
        bg_opt = torch.optim.Adam([bilagrid.grids], lr=2e-3)
    elif args.exposure_comp:
        exp_gain = torch.nn.Parameter(torch.zeros((n_img, 3), device=device))
        exp_bias = torch.nn.Parameter(torch.zeros((n_img, 3), device=device))
        exp_opt = torch.optim.Adam([exp_gain, exp_bias], lr=2e-3)

    # Optional differentiable SE(3) camera pose refinement (kills residual COLMAP drift & double edges!)
    delta_rot = delta_trans = pose_opt = pose_sched = None
    if args.pose_opt:
        delta_rot = torch.nn.Parameter(torch.zeros((n_img, 3), device=device))
        delta_trans = torch.nn.Parameter(torch.zeros((n_img, 3), device=device))
        pose_opt = torch.optim.Adam([delta_rot, delta_trans], lr=1e-4)
        pose_sched = torch.optim.lr_scheduler.ExponentialLR(pose_opt, gamma=0.05 ** (1.0 / eff_steps))

    if use_mcmc and MCMCStrategy is not None:
        m_sig = inspect.signature(MCMCStrategy.__init__).parameters
        m_kw: dict = {}
        if "cap_max" in m_sig:
            m_kw["cap_max"] = eff_cap_max
        if "noise_lr" in m_sig:
            m_kw["noise_lr"] = 5e5
        if "refine_start_iter" in m_sig:
            m_kw["refine_start_iter"] = 500
        if "refine_stop_iter" in m_sig:
            m_kw["refine_stop_iter"] = int(eff_steps * 0.78)
        if "refine_every" in m_sig:
            m_kw["refine_every"] = 100
        if "min_opacity" in m_sig:
            m_kw["min_opacity"] = 0.005
        if "verbose" in m_sig:
            m_kw["verbose"] = False
        strategy = MCMCStrategy(**m_kw)
    else:
        strat_kwargs = {"verbose": False}
        strat_sig = inspect.signature(DefaultStrategy.__init__).parameters
        if args.absgrad and "absgrad" in strat_sig:
            strat_kwargs["absgrad"] = True
        if use_2dgs and "key_for_gradient" in strat_sig:
            strat_kwargs["key_for_gradient"] = "gradient_2dgs"
        strategy = DefaultStrategy(**strat_kwargs)
        strategy.refine_stop_iter = min(strategy.refine_stop_iter, int(eff_steps * 0.72))
        if hasattr(strategy, "reset_every"):
            safe_reset = max(1500, int(eff_steps * 0.42)) if eff_steps <= 8500 else 3000
            strategy.reset_every = safe_reset
    strategy.check_sanity(params, optimizers)
    init_st_sig = inspect.signature(strategy.initialize_state).parameters
    state = strategy.initialize_state(scene_scale=scene_scale) if "scene_scale" in init_st_sig else strategy.initialize_state()
    post_bw_sig = inspect.signature(strategy.step_post_backward).parameters

    # Optional per-frame quality weights (written by SmartEnhanceEngine v3 -> blurry frames contribute less!)
    frame_weights = np.ones(n_img, dtype=np.float32)
    if args.weights_json:
        wp = Path(args.weights_json)
        if wp.is_file():
            wmap = json.loads(wp.read_text(encoding="utf-8"))
            for i, nm in enumerate(names):
                frame_weights[i] = float(np.clip(wmap.get(nm, wmap.get(Path(nm).stem, 1.0)), 0.25, 1.0))

    # Honest held-out evaluation split: every Nth frame is strictly unseen during training!
    train_idx, eval_idx = split_frames(names, args.eval_every, args.eval_names)
    print(f"[split] train={len(train_idx)} | held-out test={len(eval_idx)} | eval_every={args.eval_every} | aniso_reg={args.aniso_reg}")

    # Coarse-to-fine progressive stages (0.5x -> 0.75x -> 1.0x): ~2.3x faster with FULL final sharpness!
    def _build_stage(scale_f: float):
        import torch.nn.functional as F_st

        if scale_f >= 0.999:
            return gt_all, mask_all, depth_all, Ks_t
        # Every photo keeps its own size: portrait + landscape or two lenses in one scan must not be squashed
        szs = [(max(64, int(round(g.shape[0] * scale_f))), max(64, int(round(g.shape[1] * scale_f)))) for g in gt_all]
        g_s = [
            F_st.interpolate(g.permute(2, 0, 1).float()[None], size=sz, mode="area")[0]
            .permute(1, 2, 0)
            .clamp(0, 255)
            .to(torch.uint8)
            for g, sz in zip(gt_all, szs)
        ]
        m_s = [
            (F_st.interpolate(m.float()[None, None], size=sz, mode="nearest")[0, 0].to(torch.uint8) if m is not None else None)
            for m, sz in zip(mask_all, szs)
        ]
        d_s = [
            (
                (F_st.interpolate(d[0][None, None], size=sz, mode="bilinear", align_corners=False)[0, 0], d[1])
                if d is not None
                else None
            )
            for d, sz in zip(depth_all, szs)
        ]
        k_s = Ks_t.clone()
        for i, sz in enumerate(szs):
            k_s[i, 0, :] *= sz[1] / float(gt_all[i].shape[1])
            k_s[i, 1, :] *= sz[0] / float(gt_all[i].shape[0])
        return g_s, m_s, d_s, k_s

    stage_cut_1 = int(eff_steps * 0.35)
    stage_cut_2 = int(eff_steps * 0.70)
    cur_stage_id = -1
    cur_gt_all, cur_mask_all, cur_depth_all, cur_Ks_t = gt_all, mask_all, depth_all, Ks_t

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out / "checkpoints")
    ckpt_path = ckpt_dir / "ckpt_latest.pt"
    ckpt_backup = Path(args.ckpt_backup) if args.ckpt_backup else None

    def _to_cpu_tree(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: _to_cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_cpu_tree(v) for v in obj)
        return obj

    def _to_dev_tree(obj):
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: _to_dev_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_dev_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_dev_tree(v) for v in obj)
        return obj

    cand_sig = [int(c.sum(dtype=np.int64)) if c is not None else 0 for c in cand_labels]
    judged: dict | None = None
    judge_step = min(2500, int(eff_steps * 0.4))

    def _apply_judged() -> None:
        """Show the candidates again that the other photos confirmed; anything without a verdict stays hidden."""
        for i, lab in enumerate(cand_labels):
            if lab is not None:
                show = [int(k) for k, v in judged.get(names[i], {}).items() if not v["hide"]]
                free = np.isin(lab, [0, *show])
                masks[i] = (free & (masks_before[i] > 0 if masks_before[i] is not None else True)).astype(np.uint8)
                mask_all[i] = torch.from_numpy(masks[i]).to(device)

    def _judge_candidates(gts, Ks_cur) -> dict:
        from find_people import judge, other_photos

        res, dmaps, vms = {}, [], []
        labs = [cv2.resize(c, gts[i].shape[1::-1], interpolation=cv2.INTER_NEAREST) if c is not None else None for i, c in enumerate(cand_labels)]
        with torch.no_grad():
            for i, lab in enumerate(labs):
                g = gts[i].float() / 255.0
                hh, ww = g.shape[:2]
                vm = apply_pose_delta(viewmats_t[i], delta_rot, delta_trans, i, scene_scale) if pose_opt is not None else viewmats_t[i]
                r, a, _ = rasterization(
                    means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]), opacities=torch.sigmoid(params["opacities"]),
                    colors=params["sh0"], viewmats=vm[None], Ks=Ks_cur[i : i + 1], width=ww, height=hh, sh_degree=0, packed=False, near_plane=0.05, render_mode="RGB+ED",
                )
                dmaps.append(r[0, ..., 3].cpu().numpy())
                vms.append(vm.cpu().numpy())
                if lab is None:
                    continue
                r = r[0, ..., :3]
                keep = torch.from_numpy(cv2.resize(masks[i], (ww, hh), interpolation=cv2.INTER_NEAREST)).to(device) > 0
                gain = ((r * g)[keep].sum(0) / (r * r)[keep].sum(0).clamp_min(1e-6)).clamp(0.7, 1.4)
                err = torch.nn.functional.avg_pool2d((r * gain - g).abs().mean(-1)[None, None], 9, 1, 4)[0, 0]
                res[names[i]] = judge(err.cpu().numpy(), a[0, ..., 0].cpu().numpy(), lab, keep.cpu().numpy())
        K_np = Ks_cur.cpu().numpy()
        for i, nm in enumerate(names):
            for k, v in res.get(nm, {}).items():
                v["free"], v["marked"] = other_photos(i, labs[i] == k, dmaps, K_np, vms, labs)
                if v["hide"] and v["seen"] >= 0.5 and v["free"] < 2 <= v["marked"]:
                    v["hide"] = False  # marked at the same spot in every photo: a fixed object the model had no chance to learn
        flat = [v["hide"] for d in res.values() for v in d.values()]
        (out / "candidate_verdict.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[aday] karar: {sum(flat)} el/ayak/kisi gizli kaldi, {len(flat) - sum(flat)} gercek esya geri acildi", flush=True)
        return res

    # A checkpoint made with another recipe or other photos must never be continued (v6.6: 0.01 opacity penalty)
    recipe = ckpt_recipe(args, names, viewmats)

    def _save_ckpt(cur_step: int, rng_obj, order_arr, ptr_val: int, elapsed_s: float) -> None:
        if int(args.save_every) <= 0:
            return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "v": 2,
            "recipe": recipe,
            "judged": judged,
            "judged_marks": cand_sig,
            "step": int(cur_step),
            "eff_steps": int(eff_steps),
            "scene_type": args.scene_type,
            "resolution": [W, H],
            "elapsed_s": float(elapsed_s),
            "params": {k: v.detach().cpu() for k, v in params.items()},
            "optimizers": {k: _to_cpu_tree(v.state_dict()) for k, v in optimizers.items()},
            "sched": sched.state_dict(),
            "pose": (
                {
                    "delta_rot": delta_rot.detach().cpu(),
                    "delta_trans": delta_trans.detach().cpu(),
                    "opt": _to_cpu_tree(pose_opt.state_dict()),
                    "sched": pose_sched.state_dict(),
                }
                if pose_opt is not None
                else None
            ),
            "bilagrid": (
                {"grids": bilagrid.grids.detach().cpu(), "opt": _to_cpu_tree(bg_opt.state_dict())}
                if bilagrid is not None
                else None
            ),
            "exp": (
                {
                    "gain": exp_gain.detach().cpu(),
                    "bias": exp_bias.detach().cpu(),
                    "opt": _to_cpu_tree(exp_opt.state_dict()),
                }
                if exp_opt is not None
                else None
            ),
            "strategy_state": _to_cpu_tree(state),
            "order": order_arr,
            "ptr": int(ptr_val),
            "rng_state": rng_obj.bit_generator.state,
        }
        tmp_p = ckpt_dir / "ckpt_latest.pt.tmp"
        torch.save(payload, str(tmp_p))
        tmp_p.replace(ckpt_path)
        if ckpt_backup is not None:
            try:
                ckpt_backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(ckpt_path), str(ckpt_backup))
            except Exception as exc:
                print(f"[ckpt] yedek kopya atlandi: {exc}")
        print(f"[ckpt] kaydedildi: step={cur_step} ({ckpt_path.stat().st_size/1048576:.1f} MB)", flush=True)

    # Restore from local or Drive backup checkpoint when --resume is set
    start_step = 0
    prior_elapsed = 0.0
    rng = np.random.default_rng(0)
    order = rng.permutation(train_idx)
    ptr = 0
    resume_src = ckpt_path if ckpt_path.is_file() else (ckpt_backup if (ckpt_backup is not None and ckpt_backup.is_file()) else None)
    if args.resume and resume_src is not None:
        try:
            ck = torch.load(str(resume_src), map_location="cpu", weights_only=False)
            if ck.get("recipe") == recipe and ck.get("scene_type") == args.scene_type and ck.get("resolution") == [W, H] and int(ck.get("eff_steps", -1)) == int(eff_steps):
                for k in list(params.keys()):
                    params[k] = torch.nn.Parameter(ck["params"][k].to(device))
                    optimizers[k] = torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15)
                    optimizers[k].load_state_dict(ck["optimizers"][k])
                sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / eff_steps))
                sched.load_state_dict(ck["sched"])
                if pose_opt is not None and ck.get("pose") is not None:
                    delta_rot = torch.nn.Parameter(ck["pose"]["delta_rot"].to(device))
                    delta_trans = torch.nn.Parameter(ck["pose"]["delta_trans"].to(device))
                    pose_opt = torch.optim.Adam([delta_rot, delta_trans], lr=1e-4)
                    pose_opt.load_state_dict(ck["pose"]["opt"])
                    pose_sched = torch.optim.lr_scheduler.ExponentialLR(pose_opt, gamma=0.05 ** (1.0 / eff_steps))
                    pose_sched.load_state_dict(ck["pose"]["sched"])
                if bilagrid is not None and ck.get("bilagrid") is not None:
                    bilagrid.grids = torch.nn.Parameter(ck["bilagrid"]["grids"].to(device))
                    bg_opt = torch.optim.Adam([bilagrid.grids], lr=2e-3)
                    bg_opt.load_state_dict(ck["bilagrid"]["opt"])
                if exp_opt is not None and ck.get("exp") is not None:
                    exp_gain = torch.nn.Parameter(ck["exp"]["gain"].to(device))
                    exp_bias = torch.nn.Parameter(ck["exp"]["bias"].to(device))
                    exp_opt = torch.optim.Adam([exp_gain, exp_bias], lr=2e-3)
                    exp_opt.load_state_dict(ck["exp"]["opt"])
                if ck.get("strategy_state") is not None:
                    state = _to_dev_tree(ck["strategy_state"])
                rng.bit_generator.state = ck["rng_state"]
                order = ck["order"]
                ptr = int(ck["ptr"])
                start_step = int(ck["step"]) + 1
                prior_elapsed = float(ck.get("elapsed_s") or 0.0)
                judged = ck.get("judged")
                if judged is not None and ck.get("judged_marks") != cand_sig:
                    judged = {}  # the marks were made again and their numbers changed: keep them all hidden
                if judged is not None:
                    _apply_judged()
                print(f"[ckpt] DEVAM EDILIYOR: {resume_src.name} -> step={start_step}/{eff_steps} (gaussians={params['means'].shape[0]:,})", flush=True)
            else:
                print(f"[ckpt] uyumsuz checkpoint atlandi, sifirdan baslaniyor (meta={ck.get('scene_type')},{ck.get('resolution')},{ck.get('eff_steps')}, tarif={ck.get('recipe')} != {recipe})")
        except Exception as exc:
            print(f"[ckpt] okunamadi, sifirdan baslaniyor: {exc}")

    t0 = time.perf_counter() - prior_elapsed
    t_tick = time.perf_counter()
    for step in range(start_step, eff_steps):
        if use_progressive:
            want_stage = 0 if step < stage_cut_1 else (1 if step < stage_cut_2 else 2)
        else:
            want_stage = 2
        if want_stage != cur_stage_id:
            if want_stage == 0:
                cur_gt_all, cur_mask_all, cur_depth_all, cur_Ks_t = _build_stage(0.50)
            elif want_stage == 1:
                cur_gt_all, cur_mask_all, cur_depth_all, cur_Ks_t = _build_stage(0.75)
            else:
                cur_gt_all, cur_mask_all, cur_depth_all, cur_Ks_t = gt_all, mask_all, depth_all, Ks_t
            cur_stage_id = want_stage
            sh_st, sw_st = cur_gt_all[0].shape[:2]
            print(f"[stage] step={step} -> {sw_st}x{sh_st} ({'0.50x' if want_stage==0 else ('0.75x' if want_stage==1 else '1.00x')})", flush=True)

        if judged is None and step >= judge_step and any(c is not None for c in cand_labels):
            judged = _judge_candidates(cur_gt_all, cur_Ks_t)
            _apply_judged()
            cur_mask_all = _build_stage((0.50, 0.75, 1.0)[cur_stage_id])[1]

        if ptr >= len(order):
            order = rng.permutation(train_idx)
            ptr = 0
        idx = int(order[ptr])
        ptr += 1
        gt = cur_gt_all[idx].float()[None] / 255.0
        h, w = gt.shape[1:3]
        sh_deg = min(step // 1000, args.sh_degree)
        d_entry = cur_depth_all[idx]
        d_t = d_entry[0] if d_entry is not None else None
        d_metric = d_entry[1] if d_entry is not None else False
        use_depth = (args.depth_weight > 0) and (d_t is not None) and (not is_object_mode)
        need_ed = use_depth or (eff_flat_wall > 0 and step >= 400) or (args.normal_reg > 0 and step >= 800) or use_2dgs

        # Optional SE(3) pose refinement (active after 500-step geometry warmup!)
        pose_active = (pose_opt is not None) and (500 <= step < int(eff_steps * 0.85))
        if pose_active:
            vm_step = apply_pose_delta(viewmats_t[idx], delta_rot, delta_trans, idx, scene_scale)[None]
        elif pose_opt is not None and step >= int(eff_steps * 0.85):
            with torch.no_grad():
                vm_step = apply_pose_delta(viewmats_t[idx], delta_rot, delta_trans, idx, scene_scale)[None]
        else:
            vm_step = viewmats_t[idx : idx + 1]

        colors = torch.cat([params["sh0"], params["shN"]], 1)
        sc_exp = torch.exp(params["scales"])
        op_sig = torch.sigmoid(params["opacities"])
        bg_t = torch.rand((1, 3), device=device) if eff_random_bg else None
        render_normals = surf_normals = render_distort = None
        if use_2dgs and raster_2dgs is not None:
            r2_kw = dict(
                means=params["means"],
                quats=params["quats"],
                scales=sc_exp,
                opacities=op_sig,
                colors=colors,
                viewmats=vm_step,
                Ks=cur_Ks_t[idx : idx + 1],
                width=w,
                height=h,
                sh_degree=sh_deg,
                packed=False,
                absgrad=bool(args.absgrad),
                near_plane=near_plane_val if step < eff_steps * args.near_switch else 0.05,
                far_plane=1e10,
                render_mode="RGB+ED",
                distloss=(step >= 1000),
            )
            if bg_t is not None and "backgrounds" in inspect.signature(raster_2dgs).parameters:
                r2_kw["backgrounds"] = bg_t
            renders, alphas, render_normals, surf_normals, render_distort, _med, info = raster_2dgs(**r2_kw)
        else:
            r_kw = dict(
                means=params["means"],
                quats=params["quats"],
                scales=sc_exp,
                opacities=op_sig,
                colors=colors,
                viewmats=vm_step,
                Ks=cur_Ks_t[idx : idx + 1],
                width=w,
                height=h,
                sh_degree=sh_deg,
                packed=use_packed,
                absgrad=bool(args.absgrad),
                near_plane=near_plane_val if step < eff_steps * args.near_switch else 0.05,
                far_plane=1e10,
                render_mode="RGB+ED" if need_ed else "RGB",
            )
            try:
                renders, alphas, info = rasterization(**r_kw)
            except Exception as exc:
                if not use_packed or step != start_step:
                    raise
                print(f"[packed] devre disi birakildi ({exc}), packed=False devam ediliyor.")
                use_packed = r_kw["packed"] = False
                renders, alphas, info = rasterization(**r_kw)
            if bg_t is not None:
                # gsplat 1.5.3 refuses every `backgrounds` shape when packed=True, so the background is added here (same formula)
                renders = torch.cat([renders[..., :3] + bg_t * (1.0 - alphas), renders[..., 3:]], -1)
        strategy.step_pre_backward(params, optimizers, state, step, info)

        pred = renders[..., :3]
        if bilagrid is not None and step >= 300:
            pred_cmp = bilagrid.apply(pred, idx)
        elif exp_opt is not None:
            # Zero-mean lock across all cameras -> levels flicker WITHOUT ever darkening exported PLY!
            g_c = exp_gain - exp_gain.mean(dim=0, keepdim=True)
            b_c = exp_bias - exp_bias.mean(dim=0, keepdim=True)
            g = 1.0 + 0.18 * torch.tanh(g_c[idx]).view(1, 1, 1, 3)
            b = 0.05 * torch.tanh(b_c[idx]).view(1, 1, 1, 3)
            pred_cmp = (pred * g + b).clamp(0.0, 1.0)
        else:
            pred_cmp = pred

        m_t = cur_mask_all[idx]
        if m_t is not None and is_object_mode:
            # MODEL (object) mode: composite GT over same random background + supervise alpha silhouette!
            mf = m_t.float()[None, ..., None]
            bg_ref = bg_t.view(1, 1, 1, 3) if bg_t is not None else torch.zeros_like(gt)
            gt_obj = gt * mf + bg_ref * (1.0 - mf)
            l1 = torch.abs(pred_cmp - gt_obj).mean()
            ssim_v = ssim(pred_cmp.permute(0, 3, 1, 2), gt_obj.permute(0, 3, 1, 2))
            loss_alpha = torch.abs(alphas - mf).mean()
        elif m_t is not None:
            mf = m_t.float()[None, ..., None]
            l1 = (torch.abs(pred_cmp - gt) * mf).sum() / (mf.sum() * 3.0).clamp_min(1.0)
            # Fill masked pixels with GT so SSIM never sees a black cliff edge bleeding dark halos onto walls!
            pred_ssim = torch.where(mf > 0.5, pred_cmp, gt.detach())
            ssim_v = ssim(pred_ssim.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
            loss_alpha = 0.0
        else:
            l1 = torch.abs(pred_cmp - gt).mean()
            ssim_v = ssim(pred_cmp.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
            loss_alpha = 0.0
        loss = float(frame_weights[idx]) * ((1 - args.ssim_lambda) * l1 + args.ssim_lambda * (1 - ssim_v))
        if is_object_mode and m_t is not None:
            loss = loss + 0.20 * loss_alpha
        if need_ed:
            p_depth = renders[0, ..., 3]
            valid_d = (alphas[0, ..., 0] > 0.5) & (p_depth > near_plane_val)
            if m_t is not None:
                valid_d = valid_d & (m_t > 0)
            if use_depth:
                if d_metric:
                    loss = loss + args.depth_weight * (
                        metric_inv_depth_loss(p_depth, d_t, valid_d)
                        + 0.35 * depth_correlation_loss(p_depth, d_t, valid_d)
                    )
                else:
                    loss = loss + args.depth_weight * depth_correlation_loss(p_depth, d_t, valid_d)
            if eff_flat_wall > 0 and step >= 400:
                loss = loss + eff_flat_wall * flat_wall_depth_loss(p_depth, gt[0], valid_d)
            if args.normal_reg > 0 and step >= 800:
                loss = loss + args.normal_reg * depth_normal_smooth_loss(p_depth, cur_Ks_t[idx], gt[0], valid_d)
        # Native 2DGS depth-distortion + normal-consistency losses (collapses double-walls & mid-air clouds!)
        if use_2dgs and render_distort is not None and step >= 1000:
            loss = loss + 0.01 * render_distort.mean()
        if use_2dgs and render_normals is not None and surf_normals is not None and step >= 1500:
            rn = render_normals if render_normals.ndim == 4 else render_normals[None]
            sn = surf_normals if surf_normals.ndim == 4 else surf_normals[None]
            n_err = (1.0 - (rn * sn).sum(dim=-1)) * (alphas[..., 0] > 0.5).float()
            loss = loss + 0.05 * n_err.mean()
        # Camera free-space carving loss (zero GPU->CPU sync! Throttled every 4 steps with 4x weight)
        if free_space_r > 0 and (step % 4 == 0):
            sub_cams = cam_centers_t if (step % 40 == 0 or n_img <= 12) else cam_centers_t[idx : idx + 1]
            d_cam = torch.cdist(params["means"], sub_cams).min(dim=1).values
            pen = torch.relu(1.0 - d_cam / free_space_r)
            loss = loss + 2.0 * (op_sig * pen).mean()
        # MCMC requires GENTLE opacity + scale L1 only during relocation (<78% steps)!
        # Over-regularizing opacity at 0.01 across all steps crushes median op to ~0.13 and causes holes on prune!
        # Do NOT run opacity_entropy alongside MCMC (entropy slams 69%+ of splats to op==1.0 and blocks relocation!).
        if use_mcmc:
            if step < int(eff_steps * 0.78):
                loss = loss + args.opacity_reg * op_sig.mean() + 0.005 * sc_exp.mean()
            else:
                loss = loss + 0.001 * sc_exp.mean()
        elif args.opacity_entropy > 0 and step >= 500:
            loss = loss + args.opacity_entropy * (op_sig * (1.0 - op_sig)).mean()
        # SH0 gamut lock + gentle SH_rest damping: prevents negative-RGB pitch-black splats & angle flashes!
        rgb_dc = 0.5 + C0 * params["sh0"]
        loss = loss + 0.02 * (torch.relu(-rgb_dc).mean() + torch.relu(rgb_dc - 1.02).mean()) + 3e-4 * params["shN"].pow(2).mean()
        # Prevent microscopic pixel-shredding hair/needle splats (SuperSplat Data Panel showed 1.5e-5!)
        if step >= 500:
            min_sc_floor = max(1e-5, 2e-4 * float(scene_scale))
            loss = loss + 0.01 * torch.relu(math.log(min_sc_floor) - params["scales"]).mean()
        if bilagrid is not None and step >= 300:
            loss = loss + 1e-2 * bilagrid.tv_loss(idx)
        elif exp_opt is not None:
            loss = loss + 1e-3 * (exp_gain.pow(2).mean() + exp_bias.pow(2).mean())
        # Scale-invariant max-scale + anisotropy spike + gentle 2D-surfel flattening (prevents 12:1 wafer artifacts!)
        if args.scale_reg > 0 or args.aniso_reg > 0 or args.flat_surfel_reg > 0:
            if args.scale_reg > 0:
                loss = loss + args.scale_reg * (sc_exp.max(dim=1).values / max(scene_scale, 1e-6)).mean()
            aniso_cap = float(args.aniso_cap) if float(args.aniso_cap) > 0 else (5.0 if is_object_mode else 6.5)
            if args.aniso_reg > 0:
                # longest/middle axis: a thin flat wall disk is wanted, a long hair is not
                ratio = sc_exp.max(dim=1).values / (sc_exp.median(dim=1).values if args.aniso_mode == "needle" else sc_exp.min(dim=1).values).clamp_min(1e-6)
                loss = loss + args.aniso_reg * torch.relu(ratio - aniso_cap).mean()
            if args.flat_surfel_reg > 0 and not use_2dgs and step >= 600:
                loss = loss + args.flat_surfel_reg * (sc_exp.min(dim=1).values / max(scene_scale, 1e-6)).mean()
        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if bg_opt is not None and step >= 300:
            bg_opt.step()
            bg_opt.zero_grad(set_to_none=True)
        elif exp_opt is not None:
            exp_opt.step()
            exp_opt.zero_grad(set_to_none=True)
        if pose_active:
            pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
            pose_sched.step()
        sched.step()
        if "lr" in post_bw_sig:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=optimizers["means"].param_groups[0]["lr"])
        elif "packed" in post_bw_sig:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=use_packed)
        else:
            strategy.step_post_backward(params, optimizers, state, step, info)

        if step % 500 == 0 or step == eff_steps - 1:
            now_t = time.perf_counter()
            dt_blk = max(now_t - t_tick, 1e-6)
            its = min(step % 500 or 500, max(1, step - start_step)) / dt_blk  # steps since the last line
            t_tick = now_t
            psnr = -10 * math.log10(max(float(torch.mean((pred.detach() - gt) ** 2)), 1e-10))
            print(
                f"[train] {step:5d}/{eff_steps} ({w}x{h}, {its:4.1f} it/s) | loss {loss.item():.4f} | "
                f"PSNR {psnr:5.2f} dB | gaussians {params['means'].shape[0]:,} | {now_t - t0:6.1f}s",
                flush=True,
            )
        if int(args.save_every) > 0 and step > start_step and step % int(args.save_every) == 0 and step < eff_steps - 1:
            _save_ckpt(step, rng, order, ptr, time.perf_counter() - t0)

    if use_2dgs:
        # Collapse 3rd disk axis to razor-thin 0.08 mm so standard SuperSplat/3DGS viewers render crisp 2D surfels!
        with torch.no_grad():
            params["scales"][:, 2].clamp_(max=-9.5)
    with torch.no_grad():
        vm_all = torch.stack([apply_pose_delta(viewmats_t[i], delta_rot, delta_trans, i, scene_scale) if pose_opt is not None else viewmats_t[i] for i in range(n_img)])
    judge_idx = eval_idx or train_idx[:: max(1, len(train_idx) // 8)]
    free_rep = None
    if args.free_view_steps > 0 and not is_object_mode and not use_2dgs:
        # The model must also hold up half a step beside the photos. Kept only when photos and confirmed points that
        # training never saw agree that it got better.
        from colour_bake import photo_scores
        from free_view import build_cloud, evaluate as free_score, make_cameras, refine

        torch.cuda.empty_cache()
        moved, free_rep = refine(params, gt_all, mask_all, vm_all, Ks_t, train_idx, ssim, args.sh_degree, min(args.free_view_steps, eff_steps))
        if free_rep["steps"] > 0:
            unseen = build_cloud(params, gt_all, mask_all, vm_all, Ks_t, args.sh_degree, sources=judge_idx)
            side = make_cameras(unseen, vm_all, Ks_t, [g.shape[:2] for g in gt_all], judge_idx, fixed=True)
            b_f, a_f = free_score(params, unseen, side, args.sh_degree), free_score(moved, unseen, side, args.sh_degree)
            b_p, a_p = (float(np.mean(photo_scores(q, gt_all, mask_all, vm_all, Ks_t, judge_idx, args.sh_degree))) for q in (params, moved))
            ok_f = side and a_f["db"] >= b_f["db"] and a_f["hole_pct"] + a_f["front_pct"] <= b_f["hole_pct"] + b_f["front_pct"] + 0.5 and a_p >= b_p - 0.2
            free_rep.update(before=b_f, after=a_f, photo_before_db=round(b_p, 2), photo_after_db=round(a_p, 2), accepted=bool(ok_f))
            if ok_f:
                params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in moved.items()})
            print(f"[serbest] {'KABUL' if ok_f else 'GERI ALINDI'}: yandan bakis {b_f['db']} -> {a_f['db']} dB, delik %{b_f['hole_pct']} -> %{a_f['hole_pct']}, onde ucusan %{b_f['front_pct']} -> %{a_f['front_pct']}, fotograf {b_p:.2f} -> {a_p:.2f} dB", flush=True)
            del unseen, side
        del moved
        torch.cuda.empty_cache()
    bake_rep = None
    if args.colour_bake_steps > 0 and (bilagrid is not None or exp_opt is not None) and not is_object_mode:
        from colour_bake import bake_colours, photo_scores

        old = {k: params[k].detach().clone() for k in ("sh0", "shN")}
        before = photo_scores(params, gt_all, mask_all, vm_all, Ks_t, judge_idx, args.sh_degree)
        bake_rep = bake_colours(params, gt_all, mask_all, vm_all, Ks_t, train_idx, ssim, args.sh_degree, min(args.colour_bake_steps, eff_steps))
        after = photo_scores(params, gt_all, mask_all, vm_all, Ks_t, judge_idx, args.sh_degree)
        bake_rep.update(before_db=round(float(np.mean(before)), 2), after_db=round(float(np.mean(after)), 2), accepted=bool(np.mean(after) >= np.mean(before)))
        if not bake_rep["accepted"]:
            with torch.no_grad():
                for k, v in old.items():
                    params[k].copy_(v)
        print(f"[renk] {'KABUL' if bake_rep['accepted'] else 'GERI ALINDI'}: {bake_rep['before_db']} -> {bake_rep['after_db']} dB ({len(judge_idx)} {'test' if eval_idx else 'egitim'} fotografi)", flush=True)
    ply_path = out / "ODA_3DGS_MODELI.ply"
    n_final = export_ply(params, ply_path)

    # Clean-up: nothing is deleted unless the photos, seen from the real cameras, stay as good as before.
    #   A) drop the tail of Gaussians that together carry <0.2% of the visible picture (measured, not guessed)
    #   B) near-camera floaters + detached islands, kept only when no wall disappears with them
    shutil.rmtree(out / "masks_final", ignore_errors=True)
    if any(m is not None for m in masks):
        (out / "masks_final").mkdir()
        for i, nm in enumerate(names):  # the same final masks for the quality gate, the mesh and the missing-area cards
            fm = masks[i] if masks[i] is not None else np.ones(images[i].shape[:2], np.uint8)
            cv2.imwrite(str(out / "masks_final" / f"{Path(nm).stem}.png"), (fm > 0).astype(np.uint8) * 255)
    clean_ply_path = out / "ODA_3DGS_TEMIZ.ply"
    prune_stats = None
    refined = {}
    with torch.no_grad():
        for i in range(n_img):
            vm = apply_pose_delta(viewmats_t[i], delta_rot, delta_trans, i, scene_scale) if pose_opt is not None else viewmats_t[i]
            refined[names[i]] = vm[:3, :4].detach().cpu().numpy().astype(float).tolist()
    (out / "refined_poses.json").write_text(json.dumps(refined), encoding="utf-8")
    if not args.no_prune:
        try:
            from prune_ply import prune_ply
            from splat_render import evaluate, gate_decision, load_splat

            contrib = torch.zeros(params["means"].shape[0], device=device)
            for i in range(n_img):
                hh, ww = gt_all[i].shape[:2]
                ones = torch.ones((len(contrib), 3), device=device, requires_grad=True)
                rr_c, _, _ = rasterization(
                    means=params["means"].detach(), quats=params["quats"].detach(), scales=torch.exp(params["scales"].detach()),
                    opacities=torch.sigmoid(params["opacities"].detach()), colors=ones,
                    viewmats=torch.tensor(refined[names[i]] + [[0.0, 0.0, 0.0, 1.0]], device=device)[None], Ks=Ks_t[i : i + 1],
                    width=ww, height=hh, packed=False, near_plane=0.05,
                )
                rr_c[..., 0].sum().backward()  # d(sum of pixels)/d(colour) = the weight this Gaussian has in the picture
                contrib += ones.grad[:, 0]
            contrib_np = contrib.cpu().numpy()
            views = []
            for i in np.unique(np.linspace(0, n_img - 1, min(16, n_img)).round().astype(int)):
                f = min(1.0, 640.0 / max(images[i].shape[:2]))
                Hv, Wv = round(images[i].shape[0] * f), round(images[i].shape[1] * f)
                Kv = Ks[i].copy()
                Kv[0] *= Wv / images[i].shape[1]
                Kv[1] *= Hv / images[i].shape[0]
                mv = cv2.resize(masks[i], (Wv, Hv), interpolation=cv2.INTER_NEAREST) > 0 if masks[i] is not None else np.ones((Hv, Wv), bool)
                views.append({"name": names[i], "gt": cv2.resize(images[i], (Wv, Hv), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0,
                              "mask": mv, "K": Kv, "w2c": np.array(refined[names[i]]), "W": Wv, "H": Hv})
            tmp_ply = out / "_aday.ply"
            shutil.copy2(ply_path, clean_ply_path)
            ev_cur = evaluate(load_splat(ply_path), views)
            stages, cur_contrib = [], contrib_np
            for nm, kw in (
                ("gorunmeyen_kuyruk", dict(contribution=contrib_np)),
                ("hava_ve_kopuk_ada", dict(contribution=contrib_np, cam_centers=cam_centers_np, free_space_radius=free_space_r, remove_islands=True)),
            ):
                st = prune_ply(ply_path, tmp_ply, **kw)
                ev_new = evaluate(load_splat(tmp_ply), views)
                dec = gate_decision(ev_cur, ev_new)
                stages.append({"stage": nm, "accepted": dec["accepted"], "reason": dec["reason"], "psnr_db": ev_new["psnr_db"], "hole_pct": ev_new["hole_pct"], "gaussians": st["out_gaussians"]})
                print(f"[temizlik] {nm}: {'KABUL' if dec['accepted'] else 'GERI ALINDI'} ({dec['reason']}) | {ev_cur['psnr_db']} -> {ev_new['psnr_db']} dB | delik %{ev_cur['hole_pct']} -> %{ev_new['hole_pct']} | {st['out_gaussians']:,} splat")
                if dec["accepted"]:
                    shutil.copy2(tmp_ply, clean_ply_path)
                    prune_stats, ev_cur = st, ev_new
            tmp_ply.unlink(missing_ok=True)
            prune_stats = {**(prune_stats or {"out_mb": round(clean_ply_path.stat().st_size / 1048576, 2), "removed_pct": 0.0}), "stages": stages, "shipped_eval": ev_cur}
        except Exception as exc:
            if clean_ply_path.exists():
                shutil.copy2(ply_path, clean_ply_path)
            print(f"[temizlik] atlandi, ham model korunuyor: {exc}")

    # Quick honest eval: uses REFINED pose_opt viewmats when active so PSNR/preview never show fake drift!
    train_psnrs, test_psnrs, test_ssims, test_fit = [], [], [], []
    gt_lumas, pred_lumas = [], []
    eval_set = set(eval_idx)
    with torch.no_grad():
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        opac_sig = torch.sigmoid(params["opacities"])
        sc_exp = torch.exp(params["scales"])
        for i in range(n_img):
            gt = gt_all[i].float()[None] / 255.0
            vm_ev = apply_pose_delta(viewmats_t[i], delta_rot, delta_trans, i, scene_scale)[None] if pose_opt is not None else viewmats_t[i : i + 1]
            r, _, _ = rasterization(
                means=params["means"], quats=params["quats"], scales=sc_exp,
                opacities=opac_sig, colors=colors,
                viewmats=vm_ev, Ks=Ks_t[i : i + 1],
                width=gt.shape[2], height=gt.shape[1], sh_degree=args.sh_degree, packed=False, near_plane=0.05,
            )
            p_rgb = r[..., :3].clamp(0, 1)
            gt_lumas.append(float(gt.mean().item()))
            pred_lumas.append(float(p_rgb.mean().item()))
            pv = -10 * math.log10(max(float(torch.mean((p_rgb - gt) ** 2)), 1e-10))
            if i in eval_set:
                test_psnrs.append(pv)
                test_ssims.append(float(ssim(p_rgb.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))))
                gn = ((p_rgb * gt).sum((0, 1, 2)) / (p_rgb * p_rgb).sum((0, 1, 2)).clamp_min(1e-6)).clamp(0.8, 1.25)
                test_fit.append(-10 * math.log10(max(float(torch.mean(((p_rgb * gn).clamp(0, 1) - gt) ** 2)), 1e-10)))
            else:
                train_psnrs.append(pv)
            if i == (eval_idx[len(eval_idx) // 2] if eval_idx else n_img // 2):
                prev = (p_rgb[0].cpu().numpy() * 255).astype(np.uint8)
                side = np.concatenate([images[i], prev], axis=1)
                cv2.imwrite(str(out / "onizleme_gercek_vs_3dgs.jpg"), cv2.cvtColor(side, cv2.COLOR_RGB2BGR))

    # Fair score for the held-out photos: training refined the camera of every other photo, so theirs is refined here too
    # (the model itself stays fixed), exposure is matched, and hands/feet found in the photo are left out.
    test_fair = []
    for i in eval_idx if pose_opt is not None else []:
        gt = gt_all[i].float() / 255.0
        keep = mask_all[i] > 0 if mask_all[i] is not None else torch.ones(gt.shape[:2], dtype=torch.bool, device=device)
        base = apply_pose_delta(viewmats_t[i], delta_rot, delta_trans, i, scene_scale).detach()
        d_ev = torch.zeros((2, 3), device=device, requires_grad=True)
        opt_ev = torch.optim.Adam([d_ev], lr=0.03)
        best = 0.0
        for it in range(81):
            opt_ev.param_groups[0]["lr"] = 0.03 * (1.0 - it / 90.0)
            # apply_pose_delta removes the average over all photos: a mirrored second row keeps that average at zero
            vm_ev = apply_pose_delta(base, torch.stack([d_ev[0], -d_ev[0]]), torch.stack([d_ev[1], -d_ev[1]]), 0, scene_scale)[None]
            r, _, _ = rasterization(
                means=params["means"].detach(), quats=params["quats"].detach(), scales=sc_exp, opacities=opac_sig, colors=colors,
                viewmats=vm_ev, Ks=Ks_t[i : i + 1], width=gt.shape[1], height=gt.shape[0], sh_degree=args.sh_degree, packed=False, near_plane=0.05,
            )
            p, g = r[0, ..., :3][keep], gt[keep]
            gn = ((p * g).sum(0) / (p * p).sum(0).clamp_min(1e-6)).clamp(0.8, 1.25).detach()
            best = max(best, -10 * math.log10(max(float((((p * gn).clamp(0, 1) - g) ** 2).mean()), 1e-10)))
            if it < 80:
                opt_ev.zero_grad()
                (p * gn - g).abs().mean().backward()
                opt_ev.step()
        test_fair.append(best)

    pose_rot_max_deg = None
    pose_trans_max = None
    if delta_rot is not None and delta_trans is not None:
        with torch.no_grad():
            dr_c = 0.026 * torch.tanh(delta_rot - delta_rot.mean(dim=0, keepdim=True))
            dt_c = (0.015 * float(scene_scale)) * torch.tanh(delta_trans - delta_trans.mean(dim=0, keepdim=True))
            pose_rot_max_deg = round(float(dr_c.norm(dim=-1).max().item() * 180.0 / math.pi), 3)
            pose_trans_max = round(float(dt_c.norm(dim=-1).max().item()), 4)
    gt_luma_m = float(np.mean(gt_lumas)) if gt_lumas else 0.0
    pred_luma_m = float(np.mean(pred_lumas)) if pred_lumas else 0.0
    luma_ratio = round(pred_luma_m / max(gt_luma_m, 1e-4), 3) if gt_luma_m > 0 else None
    report = {
        "scene_type": args.scene_type,
        "strategy": eff_strategy,
        "frames": n_img,
        "train_frames": len(train_idx),
        "test_frames": len(eval_idx),
        "masked_frames": n_masked,
        "depth_frames": n_depth,
        "exposure_comp": bool(args.exposure_comp and not args.bilagrid),
        "bilagrid": bool(args.bilagrid),
        "colour_bake": bake_rep,
        "free_view": free_rep,
        "pose_opt": bool(args.pose_opt),
        "pose_rot_max_deg": pose_rot_max_deg,
        "pose_trans_max": pose_trans_max,
        "normal_reg": float(args.normal_reg),
        "absgrad": bool(args.absgrad),
        "random_bg": bool(eff_random_bg),
        "gt_mean_luma": round(gt_luma_m, 3),
        "pred_mean_luma": round(pred_luma_m, 3),
        "luma_ratio": luma_ratio,
        "resolution": [W, H],
        "steps": eff_steps,
        "init_points": int(len(pts)),
        "final_gaussians": int(n_final),
        "mean_psnr_db": round(float(np.mean(train_psnrs + test_psnrs)), 2),
        "train_psnr_db": round(float(np.mean(train_psnrs)), 2) if train_psnrs else None,
        "test_psnr_db": round(float(np.mean(test_psnrs)), 2) if test_psnrs else None,
        "test_ssim": round(float(np.mean(test_ssims)), 4) if test_ssims else None,
        "test_psnr_exposure_fit_db": round(float(np.mean(test_fit)), 2) if test_fit else None,
        "test_psnr_fair_db": round(float(np.mean(test_fair)), 2) if test_fair else None,
        "test_psnr_fair_each": dict(zip([names[i] for i in eval_idx], [round(v, 2) for v in test_fair])),
        "clean_psnr_db": prune_stats["shipped_eval"]["psnr_db"] if prune_stats else None,
        "clean_hole_pct": prune_stats["shipped_eval"]["hole_pct"] if prune_stats else None,
        "opacity_p50": round(float(opac_sig.median()), 3),
        "solid_pct": round(100.0 * float((opac_sig >= 0.5).float().mean()), 1),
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
    ap.add_argument("--steps", type=int, default=0, help="0=otomatik ideal dinamik step (12k-26k), veya sabit step sayisi")
    ap.add_argument("--max-side", type=int, default=2400)
    ap.add_argument("--scene-type", choices=["space", "object"], default="space", help="space=MEKAN (oda/koridor), object=MODEL (sise/eser/obje)")
    ap.add_argument("--strategy", choices=["mcmc", "default"], default="mcmc", help="mcmc (3DGS-MCMC SOTA, otomatik fallback) veya default")
    ap.add_argument("--mcmc-cap-max", type=int, default=0, help="0=otomatik (kare*8000, 300k-900k), veya sabit Gaussian tavani")
    ap.add_argument("--no-progressive", action="store_true", help="Kaba-dan-inceye (0.5x->0.75x->1.0x) hizlandirmayi kapat")
    ap.add_argument("--packed", action="store_true", help="gsplat packed=True bellek/hiz modu (hata olursa packed=False fallback)")
    ap.add_argument("--save-every", type=int, default=0, help="Her N adimda kesintisiz checkpoint kaydet (0=kapali)")
    ap.add_argument("--ckpt-dir", default="", help="Checkpoint klasoru (varsayilan: <out>/checkpoints)")
    ap.add_argument("--ckpt-backup", default="", help="Opsiyonel Google Drive checkpoint yedek yolu (.pt)")
    ap.add_argument("--resume", action="store_true", help="Varsa ckpt_latest.pt dosyasindan kaldigi adimdan devam et")
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--ssim-lambda", type=float, default=0.2)
    ap.add_argument("--mode", choices=["3dgs", "2dgs"], default="3dgs", help="3dgs (surfel duzlestirmeli) veya 2dgs (native gsplat 2DGS + distort/normal loss)")
    ap.add_argument("--scale-reg", type=float, default=0.01, help="Sivri igne ve sismis bulut azaltma katsayisi")
    ap.add_argument("--aniso-reg", type=float, default=0.005, help="Igne/cubuk Gaussian oranti cezasi (space>6.5, object>5.0)")
    ap.add_argument("--aniso-mode", choices=["needle", "flat"], default="needle", help="needle=en uzun/orta eksen (duvar diskleri serbest), flat=eski en uzun/en kisa")
    ap.add_argument("--near-switch", type=float, default=0.0, help="Egitimin bu oranina kadar kameraya cok yakin pus cizilmez (eski davranis: 1). 0 = hep izleyicideki gibi ciz, gizli pus kalmasin")
    ap.add_argument("--opacity-reg", type=float, default=0.0015, help="MCMC opaklik L1 agirligi (v6.6: 0.01 modeli hayalete cevirdi)")
    ap.add_argument("--aniso-cap", type=float, default=0.0, help="0=otomatik (space 6.5 / object 5.0), LLM yonetmen icin acik sinir")
    ap.add_argument("--flat-surfel-reg", type=float, default=0.0025, help="3D bulutlari duvar-duzlemi 2D diskine incelten dengeli ceza")
    ap.add_argument("--flat-wall-reg", type=float, default=0.015, help="Duz duvarlarda 2. derece ters-derinlik duzlestirme cezasi")
    ap.add_argument("--normal-reg", type=float, default=0.015, help="PGSR/DN-Splatter kenar-korumali yuzey normali duzlestirme (burusukluk onler)")
    ap.add_argument("--pose-opt", action="store_true", help="Egitim sirasinda sifir-ortalama SE(3) kamera pozu ince ayari (kaymalari giderir)")
    ap.add_argument("--bilagrid", action="store_true", help="Saf PyTorch uzamsal Bilateral Grid (derleme gerektirmez, golge/parlama dengeler, PLY kararmaz)")
    ap.add_argument("--free-space-ratio", type=float, default=0.06, help="Kamera etrafinda bos hava koruma yaricapi (scene_scale orani)")
    ap.add_argument("--opacity-entropy", type=float, default=0.0015, help="Yari-seffaf hava sisi oldurucu entropi cezasi")
    ap.add_argument("--eval-every", type=int, default=8, help="Her N. kare egitim disi birakilir (durust test PSNR/SSIM!)")
    ap.add_argument("--eval-names", default="", help="Egitim disi birakilacak fotograflarin adlari, virgulle (iki hizalamayi ayni fotograflarla karsilastirmak icin; --eval-every yerine gecer)")
    ap.add_argument("--weights-json", default="", help="SmartEnhance kare kalite agirliklari JSON yolu")
    ap.add_argument("--seed-ply", default="", help="Opsiyonel seed_densify.py yogun duvar/tavan baslangic .ply dosyasi")
    ap.add_argument("--no-prune", action="store_true", help="Otomatik hayalet Gaussian temizligini kapat")
    ap.add_argument("--mask-dir", default="", help="Opsiyonel ikili maske klasoru (255=oda, 0=el/parmak engeli)")
    ap.add_argument("--mask-candidates", default="", help="find_people.py labels klasoru: el/ayak/kisi adaylari, karari model verir")
    ap.add_argument("--depth-dir", default="", help="Opsiyonel Depth Anything V2 ters-derinlik prior (.npy) klasoru")
    ap.add_argument("--depth-weight", type=float, default=0.05, help="Olcek-bagimsiz derinlik korelasyon kayip agirligi")
    ap.add_argument("--colour-bake-steps", type=int, default=3000, help="Egitim sonunda sekil dondurulup renkler izgarasiz oturtulur (0 = kapali)")
    ap.add_argument("--free-view-steps", type=int, default=4000, help="Egitim sonunda fotograf cekilmemis acilardan da duzeltme (0 = kapali)")
    ap.add_argument("--exposure-comp", action="store_true", help="Kare bazli pozlama/parlaklik dengeleme (sifir-ortalama kilitli, PLY kararmaz!)")
    ap.add_argument("--absgrad", action="store_true", help="Mutlak gradyan yogunlastirma (detayli kenarlar icin)")
    ap.add_argument("--random-bg", action="store_true", help="Rastgele arka plan rengiyle egit (siyah bosluk/yarim-seffaf karanlik duvarlari onler!)")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--init-opacity", type=float, default=0.1)
    ap.add_argument("--dry-run", action="store_true", help="Sadece veri/undistort kontrolu (GPU gerekmez)")
    args = ap.parse_args()

    if args.dry_run:
        data = Path(args.data).resolve()
        out = Path(args.out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        root = undistort_to_pinhole(data, out)
        mask_dir, depth_dir = _resolve_sync_dirs(args, data, root)
        images, masks, depths, viewmats, Ks, names, pts, cols, scale = load_scene(root, args.max_side, mask_dir, depth_dir)
        print(json.dumps({
            "frames": len(images), "masked_frames": sum(1 for m in masks if m is not None),
            "depth_frames": sum(1 for d in depths if d is not None),
            "exposure_comp": bool(args.exposure_comp), "absgrad": bool(args.absgrad),
            "size": list(images[0].shape[:2][::-1]), "points": int(len(pts)),
            "scene_scale": round(scale, 4), "K0": np.round(Ks[0], 2).tolist(),
        }, indent=2))
        return
    train(args)


if __name__ == "__main__":
    main()
