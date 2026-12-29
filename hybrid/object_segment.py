"""Automatic Object / Bottle / Artifact Foreground Segmenter for `MODEL` Mode 3DGS.

Isolates a single 3D object (bottle, vase, sword, spoon, statue) from table/room clutter so
`train_3dgs.py --scene-type object` trains a razor-clean, background-free 3D model!

Backends (`--engine auto|birefnet|rembg|opencv`):
  1. `birefnet` / `rembg` (SOTA `birefnet-general` or `u2net` via `rembg`, ideal on Colab L4 GPU!)
  2. `opencv` (zero-download offline fallback: perimeter LAB background model + center saliency
     + GrabCut refinement + centered connected-component selection; works everywhere including CI!).

Outputs:
  - <out_dir>/<stem>.png        (uint8 binary mask: 255 = object, 0 = background)
  - <out_dir>/object_mask_preview.jpg
  - <out_dir>/object_segment_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _segment_opencv_grabcut(bgr: np.ndarray) -> np.ndarray:
    """Fast zero-dependency foreground mask using border LAB model + center GrabCut."""
    h, w = bgr.shape[:2]
    sc = min(1.0, 480.0 / max(h, w))
    sw, sh = max(48, int(round(w * sc))), max(48, int(round(h * sc)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if sc < 1.0 else bgr

    # Estimate perimeter background color distribution in LAB space
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    bw = max(4, int(min(sh, sw) * 0.08))
    border = np.concatenate([
        lab[:bw, :, :].reshape(-1, 3),
        lab[-bw:, :, :].reshape(-1, 3),
        lab[:, :bw, :].reshape(-1, 3),
        lab[:, -bw:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    bg_mad = np.maximum(np.median(np.abs(border - bg_med), axis=0) * 1.4826, 6.0)
    dist = np.linalg.norm((lab - bg_med[None, None, :]) / bg_mad[None, None, :], axis=2)

    # Seed GrabCut map: outer border = sure BG, center high-contrast = probable/sure FG
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[:bw, :] = cv2.GC_BGD
    gc_mask[-bw:, :] = cv2.GC_BGD
    gc_mask[:, :bw] = cv2.GC_BGD
    gc_mask[:, -bw:] = cv2.GC_BGD

    yy, xx = np.mgrid[0:sh, 0:sw]
    center_w = np.exp(-(((xx - sw * 0.5) / (sw * 0.34)) ** 2 + ((yy - sh * 0.5) / (sh * 0.36)) ** 2))
    score = dist * (0.45 + 0.55 * center_w)
    thr_hi = max(2.8, float(np.percentile(score, 78)))
    thr_lo = max(1.6, float(np.percentile(score, 55)))
    gc_mask[score >= thr_lo] = cv2.GC_PR_FGD
    gc_mask[(score >= thr_hi) & (center_w > 0.35)] = cv2.GC_FGD
    # Guarantee at least a small sure-FG seed in center if contrast is subtle
    if int((gc_mask == cv2.GC_FGD).sum()) < 25:
        cy0, cy1 = int(sh * 0.38), int(sh * 0.62)
        cx0, cx1 = int(sw * 0.38), int(sw * 0.62)
        gc_mask[cy0:cy1, cx0:cx1] = cv2.GC_PR_FGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc_mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    except Exception:
        fg = (score >= thr_lo).astype(np.uint8) * 255

    # Keep the primary centered connected component (drops stray background specks!)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(fg)
    if n_lbl > 1:
        best_lbl, best_val = 0, -1.0
        for lbl in range(1, n_lbl):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < sh * sw * 0.008:
                continue
            cx, cy = centroids[lbl]
            c_dist = np.hypot((cx - sw * 0.5) / sw, (cy - sh * 0.5) / sh)
            val = area * (1.2 - min(1.0, c_dist))
            if val > best_val:
                best_val = val
                best_lbl = lbl
        if best_lbl > 0:
            fg = (labels == best_lbl).astype(np.uint8) * 255

    if sc < 1.0:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
        fg = (fg >= 128).astype(np.uint8) * 255
    return fg


def segment_object_folder(
    img_dir: Path,
    out_dir: Path,
    engine: str = "auto",
) -> dict:
    """Generate clean binary object foreground masks (255=object, 0=background) for all frames."""
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise FileNotFoundError(f"Gorsel bulunamadi: {img_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rembg_session = None
    rembg_remove = None
    used_engine = "opencv-grabcut"
    if engine in ("auto", "birefnet", "rembg"):
        try:
            from rembg import new_session, remove  # type: ignore

            model_name = "birefnet-general" if engine in ("auto", "birefnet") else "u2net"
            try:
                rembg_session = new_session(model_name)
                used_engine = f"rembg:{model_name}"
            except Exception:
                rembg_session = new_session("u2net")
                used_engine = "rembg:u2net"
            rembg_remove = remove
        except Exception:
            if engine in ("birefnet", "rembg"):
                print("[object_segment] rembg bulunamadi; opencv-grabcut yedegine geciliyor.")
            used_engine = "opencv-grabcut"

    fg_ratios: list[float] = []
    clipped_frames: list[str] = []
    preview_tiles = []
    pick = set(np.linspace(0, len(paths) - 1, min(6, len(paths)), dtype=int).tolist())

    for i, p in enumerate(paths):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        if rembg_remove is not None and rembg_session is not None:
            from PIL import Image

            pil_in = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            rgba = np.asarray(rembg_remove(pil_in, session=rembg_session))
            alpha = rgba[:, :, 3] if rgba.ndim == 3 and rgba.shape[2] == 4 else np.full((h, w), 255, dtype=np.uint8)
            mask = (alpha >= 128).astype(np.uint8) * 255
        else:
            mask = _segment_opencv_grabcut(bgr)

        cv2.imwrite(str(out_dir / f"{p.stem}.png"), mask)
        fg_pct = float((mask > 127).mean() * 100.0)
        fg_ratios.append(fg_pct)

        # Flag if object touches top/left/right borders (indicates user was too close -> clipped bottle/artifact!)
        border_touch = (
            (mask[0, :] > 127).mean() > 0.08
            or (mask[:, 0] > 127).mean() > 0.08
            or (mask[:, -1] > 127).mean() > 0.08
        )
        if border_touch:
            clipped_frames.append(p.name)

        if i in pick:
            vis = bgr.copy()
            bg_m = mask < 128
            vis[bg_m] = (vis[bg_m] * 0.22).astype(np.uint8)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 180), 2)
            th = max(64, int(round(240 * h / max(1, w))))
            tile = cv2.resize(vis, (240, th))
            cv2.putText(tile, f"{p.stem} ({fg_pct:.0f}%)", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 180), 2)
            preview_tiles.append(tile)

    if preview_tiles:
        cv2.imwrite(str(out_dir / "object_mask_preview.jpg"), np.hstack(preview_tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])

    rep = {
        "engine": used_engine,
        "frames": len(fg_ratios),
        "median_fg_pct": round(float(np.median(fg_ratios)), 1) if fg_ratios else 0.0,
        "min_fg_pct": round(float(np.min(fg_ratios)), 1) if fg_ratios else 0.0,
        "max_fg_pct": round(float(np.max(fg_ratios)), 1) if fg_ratios else 0.0,
        "clipped_border_frames": clipped_frames[:12],
        "clipped_count": len(clipped_frames),
        "preview": str(out_dir / "object_mask_preview.jpg"),
    }
    (out_dir / "object_segment_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Automatic foreground object segmenter for MODEL mode 3DGS")
    ap.add_argument("img_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--engine", choices=["auto", "birefnet", "rembg", "opencv"], default="auto")
    args = ap.parse_args()
    print(json.dumps(segment_object_folder(args.img_dir.resolve(), args.out_dir.resolve(), engine=args.engine), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
