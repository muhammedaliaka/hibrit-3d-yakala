"""Controlled Motion-Blur Ground-Truth Shootout on RTX 3070 Ti.

Takes crisp real room frames from `recon_3d_v2/images/`, applies calibrated directional
hand-pan motion blur (15 px kernel), then measures EXACT ground-truth PSNR, SSIM,
Laplacian sharpness, runtime, and peak VRAM for:
  1. blurred_raw
  2. enhance_unsharp_safe (baseline)
  3. smart_enhance halo_clamped_unsharp
  4. GPU Restormer motion deblur (zero-basicsr)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "enhancers"))

from ai_restore import load_restormer, run_tiled  # noqa: E402
from enhance_frames import enhance_unsharp_safe  # noqa: E402
from smart_enhance import halo_clamped_unsharp  # noqa: E402


def psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((gt.astype(np.float64) - pred.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-10 else -10.0 * math.log10(mse / (255.0 ** 2))


def ssim_simple(gt: np.ndarray, pred: np.ndarray) -> float:
    g1 = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mu1, mu2 = cv2.GaussianBlur(g1, (11, 11), 1.5), cv2.GaussianBlur(g2, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2))
    return float(m.mean())


def lap(bgr: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def main() -> None:
    img_dir = ROOT / "gelen_oturumlar" / "20261226_160916_yakala3d_2026-12-26T13-09-29" / "recon_3d_v2" / "images"
    candidates = sorted(img_dir.glob("*.jpg"))
    # Pick sharpest 2 real textured frames (crop center 512x512 for fast fair benchmark)
    scored = sorted(((lap(cv2.imread(str(p))), p) for p in candidates), key=lambda x: -x[0])[:2]
    gts = []
    for _, p in scored:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gts.append(im[h // 2 - 256 : h // 2 + 256, w // 2 - 256 : w // 2 + 256].copy())

    # 15px horizontal motion blur kernel (simulates rapid handheld pan!)
    k = np.zeros((15, 15), dtype=np.float32)
    k[7, :] = 1.0 / 15.0
    blurred = [cv2.filter2D(g, -1, k) for g in gts]

    rows = []

    def eval_method(name: str, preds: list[np.ndarray], sec: float, vram: float) -> None:
        rows.append({
            "method": name,
            "psnr_db": round(float(np.mean([psnr(g, p) for g, p in zip(gts, preds)])), 2),
            "ssim": round(float(np.mean([ssim_simple(g, p) for g, p in zip(gts, preds)])), 4),
            "sharpness": round(float(np.mean([lap(p) for p in preds])), 1),
            "sec_per_img": round(sec / len(gts), 3),
            "peak_vram_gib": round(vram, 2),
        })

    eval_method("blurred_raw", blurred, 0.0, 0.0)

    t0 = time.perf_counter()
    p_base = [enhance_unsharp_safe(b, strength=0.65, denoise=True) for b in blurred]
    eval_method("enhance_unsharp_safe", p_base, time.perf_counter() - t0, 0.0)

    t0 = time.perf_counter()
    p_halo = [halo_clamped_unsharp(b, strength=0.85, sigma=1.15) for b in blurred]
    eval_method("halo_clamped_unsharp", p_halo, time.perf_counter() - t0, 0.0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_restormer(dev)
    if dev.type == "cuda":
        net = net.half()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    p_rst = []
    with torch.inference_mode():
        for b in blurred:
            x = torch.from_numpy(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(dev)
            if dev.type == "cuda":
                x = x.half()
            out = run_tiled(net, x, 1, 320, 32, multiple=8).clamp(0, 1)
            rgb = (out[0].float().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            p_rst.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    vram = torch.cuda.max_memory_allocated() / 1024**3 if dev.type == "cuda" else 0.0
    eval_method("Restormer_deblur_GPU", p_rst, time.perf_counter() - t0, vram)

    print(json.dumps(rows, indent=2))
    out_p = ROOT / "benchmarks" / "enhance_shootout.json"
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
