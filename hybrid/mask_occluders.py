"""Persistent Lens-Occluder (Finger / Arm / Case Edge) Detector & Mask Generator.

Physics insight (verified on real Redmi Note 13 Pro+ 5G 0.6x ultra-wide footage):
  A finger/arm resting near the edge of a 0.6x lens appears across many frames as a
  LOW-VARIANCE (temporally persistent in the image corner!), OUT-OF-FOCUS, warm/skin-toned band.
  Using temporal persistence + low spatial gradient avoids falsely masking static room objects
  like beige sofas or floors (which move rapidly across the frame as the camera pans!).

Outputs:
  - <out_dir>/<stem>.png   (uint8 binary mask: 255 = keep room, 0 = ignore occluder)
  - <out_dir>/occlusion_preview.jpg (visual red-overlay contact sheet)
  - <out_dir>/occlusion_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def detect_persistent_bottom_band(paths: list[Path], ref_h: int, ref_w: int, max_pct: float = 0.20) -> tuple[int, np.ndarray]:
    """Streaming detector for a persistent blurry finger/case edge band along the bottom edge.
    Never loads full-res frames into RAM and safely normalizes mixed image sizes."""
    sw, sh = 180, max(32, int(180 * ref_h / max(1, ref_w)))
    thumbs = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        thumbs.append(cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32))
    if len(thumbs) < 3:
        return 0, np.zeros((sh, sw), dtype=np.float32)
    stack = np.stack(thumbs, axis=0)
    # Compute pixel-wise temporal std (low std = stuck on the lens across the whole video!)
    t_std = np.std(stack, axis=0).mean(axis=2)
    # Per-row median temporal std & sharpness
    row_std = np.median(t_std, axis=1)
    # Look for bottom rows that are BOTH temporally stuck (low std) AND in warm/skin or dark band
    # Compare against middle room rows (rows 30%-65%) which always pan rapidly!
    room_ref = float(np.median(row_std[int(sh * 0.25) : int(sh * 0.65)]))
    max_row_check = int(sh * max_pct)
    stuck_rows = 0
    for r in range(sh - 1, sh - max_row_check - 1, -1):
        # Also check warm/skin hue or dark corner consistency
        row_bgr = np.median(stack[:, r, :, :], axis=0)  # (sw, 3)
        b_m, g_m, r_m = float(row_bgr[:, 0].mean()), float(row_bgr[:, 1].mean()), float(row_bgr[:, 2].mean())
        is_warm_or_dark = (r_m > b_m + 6.0) or ((r_m + g_m + b_m) / 3.0 < 45.0)
        if row_std[r] < max(26.0, room_ref * 0.62) and is_warm_or_dark:
            stuck_rows += 1
        elif stuck_rows > 0:
            break
    # Convert back to full-res pixels with a small +1.5% safety feather
    band_pct = (stuck_rows / sh)
    if band_pct < 0.025:
        return 0, t_std
    safe_px = min(int(ref_h * max_pct), int(ref_h * (band_pct + 0.015)))
    return safe_px, t_std


def load_point_positions(sparse_dir: Path | None) -> dict[str, np.ndarray]:
    """`{image name: Nx2 positions (0..1) of its triangulated points}`, or {} when there is no readable model."""
    if sparse_dir is None or not Path(sparse_dir).is_dir():
        return {}
    try:
        import pycolmap as pc

        rec = pc.Reconstruction(str(sparse_dir))
        out = {}
        for i in rec.reg_image_ids():
            im = rec.image(i)
            cam = rec.camera(im.camera_id)
            xy = np.array([p.xy for p in im.points2D if p.has_point3D()], dtype=np.float64).reshape(-1, 2)
            out[im.name] = np.clip(xy / [cam.width, cam.height], 0.0, 1.0 - 1e-9)
        return out
    except Exception as exc:
        print(f"[maske] 3B noktalar okunamadi, yalniz renk/bulaniklik kullaniliyor: {exc}")
        return {}


def is_real_surface(region: np.ndarray, pts: np.ndarray | None) -> bool:
    """A finger on the lens never gives triangulated 3D points (0 on every real finger so far); a warm wall does."""
    if pts is None or len(pts) == 0:
        return False
    h, w = region.shape
    inside = int((region[(pts[:, 1] * h).astype(int), (pts[:, 0] * w).astype(int)] > 0).sum())
    return inside >= max(6.0, 0.1 * len(pts) * float((region > 0).mean()))


def build_per_frame_mask(bgr: np.ndarray, bottom_band_px: int, skin_blur_guard: bool = True, pts: np.ndarray | None = None) -> np.ndarray:
    """Returns uint8 mask (255=keep, 0=mask out) for one frame."""
    h, w = bgr.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    if bottom_band_px > 0:
        mask[h - bottom_band_px :, :] = 0

    # Extra guard for transient close-to-lens finger/arm intrusions (bottom 38% edge):
    # Measured on real 3000K LED corridors: real skin has Cr>=146 & R-G>=28 & Y<=198,
    # whereas warm cream/yellow painted walls sit at Cr=141-145, R-G=19-24, Y=200+.
    if skin_blur_guard:
        # Extended upward to 0.50 so upper fingertips of close 0.6x intrusions (e.g. p_0008.jpg) are masked cleanly
        # while still strictly requiring touches_bottom + Cr>=146 + R-G>=28 + Y<=198 + blurry grad<22!
        y0 = int(h * 0.50)
        roi = bgr[y0:, :]
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb = cv2.inRange(ycrcb, np.array([65, 146, 82]), np.array([198, 175, 122]))
        rb_diff = roi[:, :, 2].astype(np.int16) - roi[:, :, 0].astype(np.int16)
        rg_diff = roi[:, :, 2].astype(np.int16) - roi[:, :, 1].astype(np.int16)
        warm_sat = ((rb_diff >= 30) & (rg_diff >= 28)).astype(np.uint8) * 255
        skin = cv2.bitwise_and(skin_ycrcb, warm_sat)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.GaussianBlur(np.hypot(gx, gy), (25, 25), 0)
        blurry = (grad < 22.0).astype(np.uint8) * 255
        cand = cv2.bitwise_and(skin, blurry)
        # Keep only compact finger/arm blobs touching bottom edge (reject giant full-width walls/floors!)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
        roi_area = roi.shape[0] * roi.shape[1]
        roi_w = roi.shape[1]
        for lbl in range(1, n_lbl):
            x, y, bw, bh, area = stats[lbl]
            touches_bottom = (y + bh) >= (roi.shape[0] - 4)
            is_wall_slab = (bw >= roi_w * 0.80) and (area >= roi_area * 0.40)
            if touches_bottom and not is_wall_slab and (roi_area * 0.03 <= area <= roi_area * 0.55):
                arm = (labels == lbl).astype(np.uint8) * 255
                if pts is not None and is_real_surface(np.vstack([np.zeros((y0, w), np.uint8), arm]), pts):
                    continue
                arm = cv2.dilate(arm, np.ones((11, 11), np.uint8))
                mask[y0:, :][arm > 0] = 0
    return mask


def generate_masks(img_dir: Path, out_dir: Path, force_bottom_pct: float = 0.0, sparse_dir: Path | None = None) -> dict:
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise FileNotFoundError(f"Gorsel bulunamadi: {img_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    first = next((cv2.imread(str(p)) for p in paths if cv2.imread(str(p)) is not None), None)
    if first is None:
        raise RuntimeError(f"Okunabilir gorsel bulunamadi: {img_dir}")
    h, w = first.shape[:2]
    points = load_point_positions(sparse_dir)

    if force_bottom_pct > 0:
        band_pct = min(0.30, force_bottom_pct / 100.0)
        method = "manual_bottom_pct"
    else:
        band_px, _ = detect_persistent_bottom_band(paths, h, w, max_pct=0.20)
        band_pct = band_px / max(1, h)
        if band_px and points:
            strip = np.zeros((h, w), np.uint8)
            strip[h - band_px :] = 255
            if np.mean([is_real_surface(strip, q) for q in points.values()]) > 0.5:
                band_pct = 0.0  # 3D points in the strip: it is the floor, not something stuck to the lens
        method = "temporal_persistence_auto"

    masked_pcts = []
    preview_tiles = []
    pick = set(np.linspace(0, len(paths) - 1, min(6, len(paths)), dtype=int).tolist())
    tile_h = max(64, int(240 * h / max(1, w)))
    processed = 0
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        if im is None:
            continue
        processed += 1
        im_h = im.shape[0]
        local_band_px = int(im_h * band_pct)
        m = build_per_frame_mask(im, local_band_px, skin_blur_guard=True, pts=points.get(p.name))
        cv2.imwrite(str(out_dir / f"{p.stem}.png"), m)
        mp = 100.0 * (1.0 - float((m > 0).mean()))
        masked_pcts.append(mp)
        if i in pick:
            vis = im.copy()
            red = np.zeros_like(vis)
            red[:, :, 2] = 255
            inv = m == 0
            vis[inv] = (vis[inv] * 0.45 + red[inv] * 0.55).astype(np.uint8)
            tile = cv2.resize(vis, (240, tile_h))
            cv2.putText(tile, f"{p.stem} ({mp:.0f}%)", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)
            preview_tiles.append(tile)

    if preview_tiles:
        cv2.imwrite(str(out_dir / "occlusion_preview.jpg"), np.hstack(preview_tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])

    rep = {
        "frames": processed,
        "image_size": [w, h],
        "method": method,
        "checked_with_3d_points": bool(points),
        "persistent_bottom_band_px": int(h * band_pct),
        "persistent_bottom_band_pct": round(100.0 * band_pct, 2),
        "avg_masked_pct": round(float(np.mean(masked_pcts)), 2) if masked_pcts else 0.0,
        "max_masked_pct": round(float(np.max(masked_pcts)), 2) if masked_pcts else 0.0,
        "preview": str(out_dir / "occlusion_preview.jpg"),
    }
    (out_dir / "occlusion_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("img_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--bottom-pct", type=float, default=0.0, help="Sabit alt kenar maske yuzdesi (0=otomatik)")
    ap.add_argument("--sparse", type=Path, default=None, help="Ayni fotograflarin COLMAP modeli: 3B noktali duvar/zemin parmak sayilmaz")
    args = ap.parse_args()
    print(json.dumps(generate_masks(args.img_dir.resolve(), args.out_dir.resolve(), args.bottom_pct, args.sparse), indent=2))


if __name__ == "__main__":
    main()
