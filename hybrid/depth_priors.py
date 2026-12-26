"""Monocular inverse-depth prior generator using Depth Anything V2 Small (Apache-2.0, open).

Produces per-frame normalized float32 `.npy` inverse-depth maps (1 = near, 0 = far) aligned
to each input image's exact pixel resolution. These priors guide 3DGS on featureless flat
white walls and ceilings via a scale-invariant correlation loss (`train_3dgs.py --depth-dir`).

Usage:
  python hybrid/depth_priors.py <images_dir> <out_depth_dir> [--model depth-anything/Depth-Anything-V2-Small-hf]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def generate_priors(
    images_dir: Path,
    out_dir: Path,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
    limit: int = 0,
    preview_path: Path | None = None,
) -> dict:
    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as exc:
        raise RuntimeError(
            "Derinlik prior uretimi icin 'transformers' ve 'pillow' gerekli: pip install transformers pillow"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit > 0:
        imgs = imgs[:limit]

    t0 = time.perf_counter()
    samples_vis = []
    with torch.inference_mode():
        for idx, p in enumerate(imgs):
            pil = Image.open(p).convert("RGB")
            w, h = pil.size
            inputs = processor(images=pil, return_tensors="pt").to(device)
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            arr = pred.float().cpu().numpy()
            lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
            norm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
            np.save(out_dir / f"{p.stem}.npy", norm)

            if preview_path is not None and len(samples_vis) < 4 and (idx % max(1, len(imgs) // 4) == 0):
                bgr = cv2.resize(cv2.imread(str(p)), (320, 240))
                cm = cv2.applyColorMap((cv2.resize(norm, (320, 240)) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                samples_vis.append(np.vstack([bgr, cm]))

    if preview_path is not None and samples_vis:
        cv2.imwrite(str(preview_path), np.hstack(samples_vis), [cv2.IMWRITE_JPEG_QUALITY, 90])

    rep = {
        "model": model_id,
        "frames": len(imgs),
        "device": str(device),
        "sec_total": round(time.perf_counter() - t0, 2),
        "out_dir": str(out_dir),
    }
    (out_dir / "depth_priors_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Depth Anything V2 inverse-depth priors (.npy)")
    ap.add_argument("images_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()
    rep = generate_priors(args.images_dir, args.out_dir, args.model, args.limit, args.preview)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
