"""Optional Feed-Forward Pose & Point Cloud Adapter (VRAM-safe -> COLMAP sparse/0).

Inspired by Draftmode25/FeedForward-for-LichtFeld-Studio's workflow, adapted for our
Colab L4 (22 GB) and local Python pipeline WITHOUT adding heavy dependencies to CI or
introducing pip conflicts into TEK_TIK_3DGS.ipynb.

Provides:
  1. Verified registry of official feed-forward backends and their exact licenses.
  2. Empirical VRAM-budget frame capping (prevents OOM on 360° multi-view splits).
  3. Clean NPZ -> pycolmap 4.2.1 `sparse/0` converter (SVD SO(3) orthonormalization,
     resolution-mismatch intrinsics rescaling, NaN/Inf + outlier filtering).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

BACKENDS: dict[str, dict] = {
    "vggt-omega": {
        "repo": "https://github.com/facebookresearch/vggt-omega",
        "hf_id": "facebook/VGGT-Omega",
        "license": "FAIR Noncommercial Research (gated Hugging Face terms)",
        "gated": True,
        "recommended_for": "Dokusuz beyaz duvarlar, kısa/orta oda taramaları ve 360° bölümler",
    },
    "vggt": {
        "repo": "https://github.com/facebookresearch/vggt",
        "hf_id": "facebookresearch/vggt",
        "license": "Check upstream repository license before commercial use",
        "gated": False,
        "recommended_for": "Hızlı tek geçişli kamera pozu + nokta bulutu denemesi",
    },
    "lingbot-map-v2": {
        "repo": "https://github.com/Robbyant/lingbot-map-v2",
        "hf_id": "robbyant/lingbot-map-v2-base-streaming",
        "license": "CC BY-NC 4.0 (v2 streaming weights; non-commercial)",
        "gated": False,
        "recommended_for": "Uzun yürüyüşler / streaming 3D poz takibi",
    },
}


def estimate_feedforward_budget(
    gpu_vram_gb: float,
    model: str = "vggt-omega",
    resolution: int = 512,
    low_vram_int8: bool = False,
    views_per_panorama: int = 7,
) -> dict:
    """Estimate safe maximum input views based on empirical VGGT-Omega scaling.

    Published BF16 anchors at 512px: ~7 GB @ 32 views, ~13 GB @ 100 views, ~21 GB @ 200 views.
    Reserves 2.5 GB headroom for CUDA context / PyTorch allocator spikes.
    """
    if model not in BACKENDS:
        raise ValueError(f"Bilinmeyen model '{model}'. Seçenekler: {sorted(BACKENDS)}")
    if gpu_vram_gb <= 0:
        raise ValueError("gpu_vram_gb pozitif olmalı.")

    reserve_gb = 2.5
    usable_gb = max(1.0, float(gpu_vram_gb) - reserve_gb)
    res_factor = (max(256, int(resolution)) / 512.0) ** 2
    quant_factor = 0.62 if low_vram_int8 else 1.0
    if model == "lingbot-map-v2":
        # Causal streaming keeps working memory much flatter with sequence length.
        safe_views = int(max(16, min(400, (usable_gb / (5.5 * res_factor * quant_factor)) * 64)))
        est_base_gb = round(5.5 * res_factor * quant_factor, 2)
    else:
        # Linear fit from empirical anchors: vram ≈ (4.35 + 0.0835 * N) * res_factor * quant_factor
        base = 4.35 * res_factor * quant_factor
        per_view = 0.0835 * res_factor * quant_factor
        safe_views = int(max(8, math.floor((usable_gb - base) / max(1e-6, per_view))))
        safe_views = min(safe_views, 220)
        est_base_gb = round(base, 2)

    safe_panos = max(1, safe_views // max(1, views_per_panorama))
    # Recommend conservative FPS for a typical ~20-second 360° clip.
    rec_360_fps = round(max(0.25, min(2.0, safe_panos / 20.0)), 2)
    warning = None
    if gpu_vram_gb < 12.0:
        warning = "Düşük VRAM (<12 GB): 360° modunda INT8/düşük çözünürlük veya max 0.5 FPS önerilir."
    elif safe_views < 64:
        warning = "Kare bütçesi sınırlı (<64 kare): daha kısa klip veya daha düşük resolution seç."

    return {
        "model": model,
        "gpu_vram_gb": round(float(gpu_vram_gb), 2),
        "usable_vram_gb": round(usable_gb, 2),
        "resolution": int(resolution),
        "low_vram_int8": bool(low_vram_int8),
        "safe_max_views": safe_views,
        "views_per_panorama": int(views_per_panorama),
        "safe_max_360_panoramas": safe_panos,
        "recommended_360_fps_for_20s": rec_360_fps,
        "est_base_vram_gb": est_base_gb,
        "license": BACKENDS[model]["license"],
        "gated": BACKENDS[model]["gated"],
        "warning": warning,
    }


def _orthonormalize_rotation(R: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal 3x3 neural network matrix onto exact SO(3)."""
    U, _, Vt = np.linalg.svd(R.astype(np.float64))
    R_clean = U @ Vt
    if np.linalg.det(R_clean) < 0:
        U[:, -1] *= -1.0
        R_clean = U @ Vt
    return R_clean


def _scale_intrinsics_to_image(K: np.ndarray, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Scale model intrinsics [3, 3] cleanly onto the actual disk image resolution."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or fx <= 1.0 or fy <= 1.0:
        raise ValueError(f"Geçersiz intrinsics matrisi: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
    # Infer predicted principal plane size from (2*cx, 2*cy) when model predicted at lower res.
    src_w = max(2.0, cx * 2.0)
    src_h = max(2.0, cy * 2.0)
    sx = img_w / src_w
    sy = img_h / src_h
    if abs(sx - 1.0) > 0.02 or abs(sy - 1.0) > 0.02:
        fx *= sx
        fy *= sy
        cx = img_w * 0.5
        cy = img_h * 0.5
    return fx, fy, cx, cy


def predictions_to_colmap(
    images_dir: Path,
    out_dir: Path,
    extrinsics_w2c: np.ndarray,
    intrinsics: np.ndarray,
    points_xyz: np.ndarray | None = None,
    points_rgb: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    image_names: list[str] | None = None,
    conf_percentile: float = 25.0,
    max_points: int = 150000,
    backend_name: str = "vggt-omega",
) -> dict:
    """Convert feed-forward camera predictions and point clouds to pycolmap 4.2.1 `sparse/0`."""
    import pycolmap as pc

    ext = np.asarray(extrinsics_w2c, dtype=np.float64)
    if ext.ndim != 3 or ext.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError(f"extrinsics_w2c shape [N,3,4] veya [N,4,4] olmalı, gelen: {ext.shape}")
    N = int(ext.shape[0])

    intr = np.asarray(intrinsics, dtype=np.float64)
    if intr.shape == (3, 3):
        intr = np.repeat(intr[None], N, axis=0)
    if intr.shape != (N, 3, 3):
        raise ValueError(f"intrinsics shape [N,3,3] veya [3,3] olmalı, gelen: {intr.shape}")

    if image_names is None:
        files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if len(files) < N:
            raise ValueError(f"{images_dir} içinde {N} yerine yalnızca {len(files)} görsel var.")
        files = files[:N]
        image_names = [p.name for p in files]
    elif len(image_names) != N:
        raise ValueError(f"image_names uzunluğu ({len(image_names)}) != extrinsics sayısı ({N}).")

    img_out = out_dir / "images"
    sparse_out = out_dir / "sparse" / "0"
    img_out.mkdir(parents=True, exist_ok=True)
    sparse_out.mkdir(parents=True, exist_ok=True)

    rec = pc.Reconstruction()
    cam_cache: dict[tuple[int, int, int, int, int, int], int] = {}
    next_cam_id = 1
    skipped_nan_poses = 0
    registered = 0
    focals: list[float] = []

    img_root = images_dir.resolve()
    for i, name in enumerate(image_names):
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Güvensiz görsel adı engellendi: {name}")
        src_p = (img_root / name).resolve()
        if src_p.parent != img_root or not src_p.is_file():
            raise FileNotFoundError(f"Görsel bulunamadı: {src_p}")
        E = ext[i, :3, :4]
        if not np.all(np.isfinite(E)):
            skipped_nan_poses += 1
            continue
        im_mat = cv2.imread(str(src_p), cv2.IMREAD_COLOR)
        if im_mat is None:
            skipped_nan_poses += 1
            continue
        ih, iw = im_mat.shape[:2]
        fx, fy, cx, cy = _scale_intrinsics_to_image(intr[i], iw, ih)
        key = (iw, ih, int(round(fx * 2)), int(round(fy * 2)), int(round(cx * 2)), int(round(cy * 2)))
        cam_id = cam_cache.get(key)
        if cam_id is None:
            cam_id = next_cam_id
            next_cam_id += 1
            cam = pc.Camera(model="PINHOLE", width=iw, height=ih, params=[fx, fy, cx, cy], camera_id=cam_id)
            rec.add_camera_with_trivial_rig(cam)
            cam_cache[key] = cam_id

        dst_p = img_out / name
        if src_p.resolve() != dst_p.resolve():
            shutil.copy2(src_p, dst_p)

        R = _orthonormalize_rotation(E[:, :3])
        t = E[:, 3].astype(np.float64)
        pose = pc.Rigid3d(pc.Rotation3d(R), t)
        col_im = pc.Image(name=name, image_id=registered + 1, camera_id=cam_id)
        rec.add_image_with_trivial_frame(col_im, cam_from_world=pose)
        focals.append(0.5 * (fx + fy))
        registered += 1

    if registered < 2:
        raise RuntimeError(f"Geçerli kamera pozu yetersiz: {registered}/{N} (NaN atlanan: {skipped_nan_poses})")

    pts_kept = 0
    if points_xyz is not None and len(points_xyz) > 0:
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if points_rgb is not None:
            rgb = np.asarray(points_rgb)
            if rgb.size == pts.size:
                rgb = rgb.reshape(-1, 3)
                if np.issubdtype(rgb.dtype, np.floating) and float(np.nanmax(rgb)) <= 1.05:
                    rgb = np.clip(rgb * 255.0, 0, 255)
                rgb = np.clip(np.nan_to_num(rgb, nan=180.0), 0, 255).astype(np.uint8)
            else:
                rgb = np.full((len(pts), 3), 180, dtype=np.uint8)
        else:
            rgb = np.full((len(pts), 3), 180, dtype=np.uint8)

        valid = np.all(np.isfinite(pts), axis=1)
        if confidence is not None:
            conf = np.asarray(confidence, dtype=np.float64).reshape(-1)
            if len(conf) == len(pts):
                valid &= np.isfinite(conf)
                if valid.any() and conf_percentile > 0:
                    thr = float(np.percentile(conf[valid], conf_percentile))
                    valid &= conf >= thr
        pts = pts[valid]
        rgb = rgb[valid]

        # Reject extreme background spikes (> 6 * p90 radius from median).
        if len(pts) >= 32:
            med = np.median(pts, axis=0)
            rad = np.linalg.norm(pts - med, axis=1)
            r90 = float(np.percentile(rad, 90))
            if r90 > 1e-6:
                keep = rad <= (r90 * 6.0)
                pts, rgb = pts[keep], rgb[keep]

        if max_points > 0 and len(pts) > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pts), size=max_points, replace=False)
            pts, rgb = pts[idx], rgb[idx]

        empty_track = pc.Track()
        for p, c in zip(pts, rgb):
            rec.add_point3D(p, empty_track, c)
        pts_kept = len(pts)

    rec.write(str(sparse_out))
    report = {
        "backend": backend_name,
        "license_notice": BACKENDS.get(backend_name, {}).get("license", "Check upstream license"),
        "registered_images": registered,
        "skipped_invalid_poses": skipped_nan_poses,
        "unique_cameras": len(cam_cache),
        "points3D": pts_kept,
        "median_focal_px": round(float(np.median(focals)), 2),
        "sparse_dir": str(sparse_out),
    }
    (out_dir / "feedforward_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Feed-forward VRAM planner & NPZ -> COLMAP sparse/0 bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("budget", help="Estimate safe max views for a given GPU VRAM")
    pb.add_argument("--vram-gb", type=float, default=22.0)
    pb.add_argument("--model", default="vggt-omega", choices=sorted(BACKENDS))
    pb.add_argument("--res", type=int, default=512)
    pb.add_argument("--int8", action="store_true")
    pb.add_argument("--views-per-pano", type=int, default=7)

    pc_cmd = sub.add_parser("convert", help="Convert predicted extrinsics/intrinsics/points NPZ to sparse/0")
    pc_cmd.add_argument("--npz", type=Path, required=True)
    pc_cmd.add_argument("--images", type=Path, required=True)
    pc_cmd.add_argument("--out", type=Path, required=True)
    pc_cmd.add_argument("--backend", default="vggt-omega")
    pc_cmd.add_argument("--conf-percentile", type=float, default=25.0)
    pc_cmd.add_argument("--max-points", type=int, default=150000)

    args = ap.parse_args()
    if args.cmd == "budget":
        print(json.dumps(estimate_feedforward_budget(args.vram_gb, args.model, args.res, args.int8, args.views_per_pano), indent=2, ensure_ascii=False))
    else:
        data = np.load(args.npz, allow_pickle=False)
        rep = predictions_to_colmap(
            args.images,
            args.out,
            extrinsics_w2c=data["extrinsics"],
            intrinsics=data["intrinsics"],
            points_xyz=data["points_xyz"] if "points_xyz" in data.files else None,
            points_rgb=data["points_rgb"] if "points_rgb" in data.files else None,
            confidence=data["confidence"] if "confidence" in data.files else None,
            image_names=[str(x) for x in data["image_names"].tolist()] if "image_names" in data.files else None,
            conf_percentile=args.conf_percentile,
            max_points=args.max_points,
            backend_name=args.backend,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
