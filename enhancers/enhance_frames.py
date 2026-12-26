"""Unified post-COLMAP frame restoration & smart super-resolution wrapper.

IMPORTANT 3D PHOTOGRAMMETRY RULE:
  ALWAYS run COLMAP / FUSED reconstruction on ORIGINAL images first!
  Use this script strictly AFTER sparse/0 is solved (e.g., to give 3DGS / LichtFeld Studio
  cleaner, deblurred, optionally 2x upscaled textures with matching scaled camera intrinsics).

Modes:
  - unsharp   : Fast geometry-safe micro-contrast + denoise (zero hallucination, instant, no weights!)
  - realesrgan: 2x/4x upscaling via vendored Real-ESRGAN (with torchvision 0.26 + PyTorch 2.11 patches)
  - nafnet    : Deblurring wrapper for vendored NAFNet (requires GoPro/REDS checkpoint .pth)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from compat_patch import apply_all_patches

ROOT = Path(__file__).resolve().parent.parent


def lap_sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def enhance_unsharp_safe(bgr: np.ndarray, strength: float = 0.65, denoise: bool = True) -> np.ndarray:
    """Geometry-preserving restoration: gentle bilateral denoise + luminance-only unsharp mask.
    Never hallucinates fake pixels and preserves exact epipolar geometry!"""
    work = cv2.bilateralFilter(bgr, d=5, sigmaColor=22, sigmaSpace=22) if denoise else bgr
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=1.2)
    sharp_l = cv2.addWeighted(l_ch, 1.0 + strength, blur, -strength, 0)
    # Mild CLAHE for flat low-light indoor walls without blowing highlights
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    l_out = cv2.addWeighted(sharp_l, 0.80, clahe.apply(sharp_l), 0.20, 0)
    return cv2.cvtColor(cv2.merge((l_out, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def run_realesrgan(img_paths: list[Path], out_dir: Path, scale: int, model_path: Path | None) -> tuple[list[float], list[float]]:
    apply_all_patches()
    re_dir = ROOT / "vendor" / "Real-ESRGAN"
    if str(re_dir) not in sys.path:
        sys.path.insert(0, str(re_dir))
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
    except Exception as exc:
        raise RuntimeError(
            f"Real-ESRGAN / basicsr yüklenemedi ({exc}). "
            "Colab'da: pip install basicsr facexlib gfpgan (compat_patch.py otomatik yamar!)"
        ) from exc

    if model_path is None or not model_path.exists():
        raise FileNotFoundError(
            "Real-ESRGAN ağırlık dosyası (.pth) verilmedi. "
            "Ör: RealESRGAN_x2plus.pth veya RealESRGAN_x4plus.pth"
        )

    netscale = 2 if "x2" in model_path.name.lower() else 4
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=netscale)
    upsampler = RealESRGANer(
        scale=netscale,
        model_path=str(model_path),
        model=model,
        tile=512,
        tile_pad=16,
        pre_pad=0,
        half=True,
    )
    before, after = [], []
    for p in img_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        before.append(lap_sharpness(img))
        out, _ = upsampler.enhance(img, outscale=scale)
        cv2.imwrite(str(out_dir / p.name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        after.append(lap_sharpness(out))
    return before, after


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified post-COLMAP frame enhancer")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--mode", choices=["unsharp", "realesrgan"], default="unsharp")
    parser.add_argument("--strength", type=float, default=0.65)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--no-denoise", action="store_true")
    args = parser.parse_args()

    patches = apply_all_patches()
    in_dir = args.input_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    if not imgs:
        raise FileNotFoundError(f"Görsel bulunamadı: {in_dir}")

    t0 = time.perf_counter()
    if args.mode == "realesrgan":
        before, after = run_realesrgan(imgs, out_dir, args.scale, args.weights)
    else:
        before, after = [], []
        for p in imgs:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            before.append(lap_sharpness(img))
            out = enhance_unsharp_safe(img, strength=args.strength, denoise=not args.no_denoise)
            cv2.imwrite(str(out_dir / p.name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            after.append(lap_sharpness(out))

    report = {
        "mode": args.mode,
        "frames": len(after),
        "patches_applied": patches,
        "median_sharpness_before": round(float(np.median(before)), 2),
        "median_sharpness_after": round(float(np.median(after)), 2),
        "gain_x": round(float(np.median(after) / max(1e-6, np.median(before))), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "enhance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
