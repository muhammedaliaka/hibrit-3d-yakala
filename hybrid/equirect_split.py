"""360° Equirectangular Panorama -> Overlapping Pinhole Views Splitter.

Converts 2:1 equirectangular photos or videos (e.g., Insta360, Ricoh Theta, stitched 360°)
into perspective PINHOLE images with exact shared intrinsics, mathematically seamless
±180° wrap padding, optional zenith/nadir control (skip tripod/feet), conservative FPS
extraction, VRAM-budget frame capping, and a `rig_priors.json` metadata manifest.

Zero extra dependencies beyond NumPy and OpenCV (CI-safe).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

# (name_suffix, yaw_deg, pitch_deg, fov_deg) — OpenCV Y-down: +pitch looks UP (zenith), +yaw turns RIGHT
PRESETS: dict[str, list[tuple[str, float, float, float]]] = {
    "horizon6": [
        ("y000", 0.0, 0.0, 90.0),
        ("y060", 60.0, 0.0, 90.0),
        ("y120", 120.0, 0.0, 90.0),
        ("y180", 180.0, 0.0, 90.0),
        ("y240", 240.0, 0.0, 90.0),
        ("y300", 300.0, 0.0, 90.0),
    ],
    "indoor7": [
        ("y000", 0.0, 0.0, 90.0),
        ("y060", 60.0, 0.0, 90.0),
        ("y120", 120.0, 0.0, 90.0),
        ("y180", 180.0, 0.0, 90.0),
        ("y240", 240.0, 0.0, 90.0),
        ("y300", 300.0, 0.0, 90.0),
        ("ceil", 0.0, 90.0, 105.0),
    ],
    "indoor8": [
        ("y000", 0.0, 0.0, 90.0),
        ("y060", 60.0, 0.0, 90.0),
        ("y120", 120.0, 0.0, 90.0),
        ("y180", 180.0, 0.0, 90.0),
        ("y240", 240.0, 0.0, 90.0),
        ("y300", 300.0, 0.0, 90.0),
        ("ceil", 0.0, 90.0, 105.0),
        ("floor", 0.0, -90.0, 105.0),
    ],
    "cube6": [
        ("front", 0.0, 0.0, 95.0),
        ("right", 90.0, 0.0, 95.0),
        ("back", 180.0, 0.0, 95.0),
        ("left", 270.0, 0.0, 95.0),
        ("ceil", 0.0, 90.0, 95.0),
        ("floor", 0.0, -90.0, 95.0),
    ],
}


def is_equirectangular(width: int, height: int, tol: float = 0.14) -> bool:
    """Return True if frame aspect ratio is approximately 2:1 (equirectangular 360°)."""
    if width <= 0 or height <= 0:
        return False
    return abs((width / float(height)) - 2.0) <= tol


def _rot_matrix_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Return R_world_from_cam in OpenCV Y-down convention (+yaw right, +pitch up)."""
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return ry @ rx


def build_equirect_remap(
    eq_w: int,
    eq_h: int,
    out_size: int,
    yaw_deg: float,
    pitch_deg: float,
    fov_deg: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Precompute cv2.remap grids for a perspective PINHOLE view (1-px wrap-padded source)."""
    if not (15.0 <= fov_deg <= 140.0):
        raise ValueError(f"FOV must be in [15, 140] deg, got {fov_deg}")
    f = (out_size * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    c = (out_size - 1) * 0.5
    ys, xs = np.mgrid[0:out_size, 0:out_size].astype(np.float64)
    dirs = np.stack([(xs - c) / f, (ys - c) / f, np.ones_like(xs)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    R = _rot_matrix_yaw_pitch(yaw_deg, pitch_deg)
    world_dirs = dirs @ R.T
    wx, wy, wz = world_dirs[..., 0], world_dirs[..., 1], world_dirs[..., 2]

    lon = np.arctan2(wx, wz)  # [-pi, pi]
    lat = np.arcsin(np.clip(-wy, -1.0, 1.0))  # [-pi/2, pi/2], +lat is zenith (-Y)

    # Shift by +1.0 for the 1-px horizontal BORDER_WRAP pad to prevent ±180° seam lines.
    map_x = np.mod((lon / (2.0 * math.pi) + 0.5) * eq_w - 0.5, eq_w) + 1.0
    map_y = np.clip((0.5 - lat / math.pi) * eq_h - 0.5, 0.0, eq_h - 1.0)
    return map_x.astype(np.float32), map_y.astype(np.float32), float(f)


def estimate_sphere_coverage_pct(preset_name: str, n_samples: int = 2048) -> float:
    """Measure exact percentage of the 4π unit sphere covered by at least one preset view."""
    views = PRESETS[preset_name]
    idx = np.arange(n_samples, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_samples)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * idx
    pts = np.stack([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)], axis=-1)
    covered = np.zeros(n_samples, dtype=bool)
    for _, yaw, pitch, fov in views:
        R = _rot_matrix_yaw_pitch(yaw, pitch)
        cam = pts @ R  # R_cam_from_world = R^T -> pts @ (R^T)^T = pts @ R
        front = cam[:, 2] > 1e-6
        lim = math.tan(math.radians(fov) * 0.5)
        u = np.abs(cam[front, 0] / cam[front, 2])
        v = np.abs(cam[front, 1] / cam[front, 2])
        hit = (u <= lim) & (v <= lim)
        front_idx = np.flatnonzero(front)
        covered[front_idx[hit]] = True
    return round(100.0 * float(covered.mean()), 2)


def split_panorama_array(
    eq_img: np.ndarray,
    maps: list[tuple[str, float, float, float, np.ndarray, np.ndarray, float]],
) -> list[tuple[str, np.ndarray]]:
    """Slice one equirectangular BGR image using precomputed seamless wrap maps."""
    padded = cv2.copyMakeBorder(eq_img, 0, 0, 1, 1, cv2.BORDER_WRAP)
    out: list[tuple[str, np.ndarray]] = []
    for label, _, _, _, mx, my, _ in maps:
        crop = cv2.remap(padded, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append((label, crop))
    return out


def _laplacian_var(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sample_panoramas(
    input_path: Path,
    fps: float,
    max_panoramas: int,
    allow_non_2_1: bool,
) -> tuple[list[tuple[str, float, np.ndarray]], dict]:
    if input_path.is_dir():
        imgs = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            raise FileNotFoundError(f"Görüntü bulunamadı: {input_path}")
        if max_panoramas > 0 and len(imgs) > max_panoramas:
            pick = np.linspace(0, len(imgs) - 1, max_panoramas).round().astype(int)
            imgs = [imgs[i] for i in pick]
        frames: list[tuple[str, float, np.ndarray]] = []
        w0 = h0 = 0
        for idx, p in enumerate(imgs):
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                continue
            h, w = im.shape[:2]
            if not allow_non_2_1 and not is_equirectangular(w, h):
                raise ValueError(f"{p.name} ({w}x{h}) 2:1 equirectangular değil; zorlamak için --force-aspect kullan.")
            if not w0:
                w0, h0 = w, h
            frames.append((f"pano_{idx:04d}", float(idx), im))
        return frames, {"source_type": "images", "source_count": len(frames), "eq_width": w0, "eq_height": h0}

    if input_path.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı: {input_path}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not allow_non_2_1 and not is_equirectangular(w, h):
            cap.release()
            raise ValueError(f"{input_path.name} ({w}x{h}) 2:1 equirectangular değil; zorlamak için --force-aspect kullan.")
        step = max(1, int(round(src_fps / max(0.1, fps))))
        # Pick sharpest frame inside a tiny ±2 frame window to suppress handheld motion blur.
        target_indices = list(range(0, max(1, n_total), step))
        if max_panoramas > 0 and len(target_indices) > max_panoramas:
            pick = np.linspace(0, len(target_indices) - 1, max_panoramas).round().astype(int)
            target_indices = [target_indices[i] for i in pick]
        frames = []
        target_set = set(target_indices)
        win_best: dict[int, tuple[float, int, np.ndarray]] = {}
        fi = 0
        # Build lookup from candidate frame idx -> slot
        slot_of: dict[int, int] = {}
        for slot, ti in enumerate(target_indices):
            for delta in range(-1, 2):
                ci = ti + delta
                if ci >= 0 and (n_total <= 0 or ci < n_total) and ci not in slot_of:
                    slot_of[ci] = slot
        last_needed = max(slot_of.keys()) if slot_of else 0
        while fi <= last_needed:
            ok, im = cap.read()
            if not ok:
                break
            if fi in slot_of:
                slot = slot_of[fi]
                score = _laplacian_var(cv2.resize(im, (640, 320), interpolation=cv2.INTER_AREA))
                prev = win_best.get(slot)
                if prev is None or score > prev[0]:
                    win_best[slot] = (score, fi, im)
            elif fi in target_set:
                pass
            fi += 1
        cap.release()
        for slot in sorted(win_best):
            _, best_fi, im = win_best[slot]
            frames.append((f"pano_{slot:04d}", round(best_fi / max(1e-6, src_fps), 3), im))
        return frames, {
            "source_type": "video",
            "source_fps": round(src_fps, 3),
            "sample_fps": round(fps, 3),
            "source_frames": n_total,
            "eq_width": w,
            "eq_height": h,
        }

    # Single panorama image
    im = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Girdi okunamadı: {input_path}")
    h, w = im.shape[:2]
    if not allow_non_2_1 and not is_equirectangular(w, h):
        raise ValueError(f"{input_path.name} ({w}x{h}) 2:1 equirectangular değil; zorlamak için --force-aspect kullan.")
    return [("pano_0000", 0.0, im)], {"source_type": "image", "source_count": 1, "eq_width": w, "eq_height": h}


def split_equirect_source(
    input_path: Path,
    out_dir: Path,
    preset: str = "indoor7",
    out_size: int = 960,
    fps: float = 1.0,
    max_total_views: int = 128,
    jpeg_quality: int = 94,
    force_aspect: bool = False,
) -> dict:
    """Split 360° video/images into overlapping perspective PINHOLE frames + rig_priors.json."""
    if preset not in PRESETS:
        raise ValueError(f"Bilinmeyen preset '{preset}'. Seçenekler: {sorted(PRESETS)}")
    views_spec = PRESETS[preset]
    max_panos = max(1, max_total_views // len(views_spec)) if max_total_views > 0 else 0
    panos, src_meta = _sample_panoramas(input_path, fps=fps, max_panoramas=max_panos, allow_non_2_1=force_aspect)
    if not panos:
        raise RuntimeError("Hiç panorama karesi çıkarılamadı.")

    eq_w, eq_h = int(src_meta["eq_width"]), int(src_meta["eq_height"])
    maps = []
    for label, yaw, pitch, fov in views_spec:
        mx, my, f = build_equirect_remap(eq_w, eq_h, out_size, yaw, pitch, fov)
        maps.append((label, yaw, pitch, fov, mx, my, f))

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rig_entries: list[dict] = []
    written = 0
    for pano_id, t_sec, im in panos:
        if im.shape[1] != eq_w or im.shape[0] != eq_h:
            im = cv2.resize(im, (eq_w, eq_h), interpolation=cv2.INTER_AREA)
        crops = split_panorama_array(im, maps)
        for (label, crop), (_, yaw, pitch, fov, _, _, f) in zip(crops, maps):
            fname = f"{pano_id}_{label}.jpg"
            cv2.imwrite(str(img_dir / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            rig_entries.append({
                "image": fname,
                "pano_id": pano_id,
                "t_sec": t_sec,
                "view": label,
                "yaw_deg": yaw,
                "pitch_deg": pitch,
                "fov_deg": fov,
                "model": "PINHOLE",
                "width": out_size,
                "height": out_size,
                "fx": round(f, 4),
                "fy": round(f, 4),
                "cx": round((out_size - 1) * 0.5, 4),
                "cy": round((out_size - 1) * 0.5, 4),
            })
            written += 1

    report = {
        "preset": preset,
        "views_per_panorama": len(views_spec),
        "panoramas_used": len(panos),
        "total_images": written,
        "out_size": out_size,
        "sphere_coverage_pct": estimate_sphere_coverage_pct(preset),
        "source": src_meta,
        "frames": rig_entries,
    }
    (out_dir / "rig_priors.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="360° equirectangular -> overlapping pinhole view splitter")
    ap.add_argument("input", type=Path, help="360° video (.mp4/.mov), panorama image, or folder of panoramas")
    ap.add_argument("out_dir", type=Path, help="Output directory (creates images/ and rig_priors.json)")
    ap.add_argument("--preset", default="indoor7", choices=sorted(PRESETS), help="View ring preset (default: indoor7)")
    ap.add_argument("--size", type=int, default=960, help="Square pinhole output width/height in pixels")
    ap.add_argument("--fps", type=float, default=1.0, help="Conservative sampling FPS for 360° videos")
    ap.add_argument("--max-total-views", type=int, default=128, help="VRAM safety cap on total output images")
    ap.add_argument("--jpeg-quality", type=int, default=94)
    ap.add_argument("--force-aspect", action="store_true", help="Skip 2:1 aspect-ratio validation")
    args = ap.parse_args()
    rep = split_equirect_source(
        args.input,
        args.out_dir,
        preset=args.preset,
        out_size=args.size,
        fps=args.fps,
        max_total_views=args.max_total_views,
        jpeg_quality=args.jpeg_quality,
        force_aspect=args.force_aspect,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "frames"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
