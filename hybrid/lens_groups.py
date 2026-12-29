"""Photo/lens bookkeeping for the alignment step (kept free of torch and LightGlue so it can be tested anywhere)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def group_frames_by_lens(names: list[str], sizes: dict[str, tuple[int, int]], meta: dict[str, dict]) -> dict[tuple, dict]:
    """One camera per (lens, picture shape). Ultra and main lens photos have the same 4:3 shape after resizing,
    so grouping by size alone would force two different lenses into one camera and bend the whole model.

    Returns {key: {"names", "size" (w, h), "f_init", "has_prior"}}; f_init is in pixels of the resized frame.
    """
    groups: dict[tuple, dict] = {}
    for nm in names:
        w, h = sizes[nm]
        it = meta.get(nm) or {}
        lens = str(it.get("lens") or it.get("source") or "?")
        focal = round(float(it.get("focalMm") or 0.0), 2)
        g = groups.setdefault((lens, focal, w, h), {"names": [], "size": (w, h), "f_init": 0.85 * max(w, h), "has_prior": False})
        g["names"].append(nm)
        fx, full = float(it.get("fxPx") or 0.0), max(float(it.get("width") or 0), float(it.get("height") or 0))
        if fx > 0 and full > 0 and not g["has_prior"]:
            g["f_init"], g["has_prior"] = fx * max(w, h) / full, True
    return groups


def upscale_solved_photos(rec, img_dir: Path, photo_src: dict[str, Path], side: int) -> int:
    """Matching works best at 1600 px, but training may use finer photos: swap them in and scale the solved cameras."""
    done = 0
    by_cam: dict[int, list] = {}
    for i in rec.reg_image_ids():
        by_cam.setdefault(rec.image(i).camera_id, []).append(rec.image(i))
    for cam_id, ims in by_cam.items():
        cam = rec.camera(cam_id)
        if not all(im.name in photo_src for im in ims):
            continue  # frames cut from a video have no finer original
        full = cv2.imread(str(photo_src[ims[0].name]))
        k = min(side, max(full.shape[:2])) / max(cam.width, cam.height)
        if k <= 1.0:
            continue
        w, h = round(cam.width * k), round(cam.height * k)
        kx, ky = w / cam.width, h / cam.height
        for im in ims:
            g = cv2.resize(cv2.imread(str(photo_src[im.name])), (w, h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(img_dir / im.name), g, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for p in im.points2D:
                p.xy = np.array([p.xy[0] * kx, p.xy[1] * ky])
            done += 1
        cam.rescale(w, h)
    return done
