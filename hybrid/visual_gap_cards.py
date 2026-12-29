"""Smart Visual Gap Cards & Dynamic Capture Budget Advisor (COLMAP + Real 3D Visibility).

Analyzes every registered photograph on a 3x3 spatial grid using REAL 3D multi-view COLMAP
triangulation support, parallax diversity, frontier drops, brightness/shadow clipping, and
finger/occluder masks — then generates high-contrast visual reshoot cards:

  - Left panel : The actual reference photo with a crisp target box + directional arrow on
                 the exact missing quadrant (e.g. "SAĞ ALT", "SOL ÜST", "TAVAN / ÜST ORTA").
  - Right panel: Pure black background with bold white Turkish instructions (using TrueType
                 fonts for crisp Turkish characters: ç, ğ, ı, ö, ş, ü) telling the user
                 EXACTLY which photo to look at, which region is missing, why, and how to shoot it.

Also replaces static frame counts (like fixed "36 photos") with a dynamic 3D coverage budget
tailored to both `space` (MEKAN: room/corridor/hall) and `object` (MODEL: bottle/artifact) modes.

Usage:
  python hybrid/visual_gap_cards.py --recon-dir <recon_3d> [--scene-type space|object] [--max-cards 8]
"""

from __future__ import annotations

import argparse
import html as _html
import json
import math
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from PIL import Image, ImageDraw, ImageFont

GRID_NAMES_TR = [
    ["SOL ÜST", "ÜST ORTA", "SAĞ ÜST"],
    ["SOL ORTA", "MERKEZ", "SAĞ ORTA"],
    ["SOL ALT", "ALT ORTA", "SAĞ ALT"],
]

GRID_MOVE_TR = [
    ["SOLA ve YUKARI", "YUKARI (tavan / üst kenar)", "SAĞA ve YUKARI"],
    ["SOLA", "daha yakına (hafif çapraz)", "SAĞA"],
    ["SOLA ve AŞAĞI", "AŞAĞI (zemin / alt kenar)", "SAĞA ve AŞAĞI"],
]

GRID_ARROWS = [
    [(-1, -1), (0, -1), (1, -1)],
    [(-1, 0), (0, 0), (1, 0)],
    [(-1, 1), (0, 1), (1, 1)],
]


def _load_tr_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font supporting full Turkish glyphs across Windows & Linux/Colab."""
    cands = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for fp in cands:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _find_sparse(recon_dir: Path) -> Path:
    for c in (recon_dir / "sparse" / "0", recon_dir / "sparse", recon_dir):
        if (c / "cameras.bin").is_file() or (c / "cameras.txt").is_file():
            return c
    raise FileNotFoundError(f"COLMAP sparse bulunamadi: {recon_dir}")


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        words = para.split()
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            test = cur + " " + w
            bbox = draw.textbbox((0, 0), test, font=font)
            if (bbox[2] - bbox[0]) <= max_w:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def _render_gap_card_image(
    img_path: Path,
    card: dict,
    out_path: Path,
    dynamic_budget: dict,
) -> None:
    """Render side-by-side reference photo (highlighted target cell) + black/white Turkish instruction card."""
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ih, iw = rgb.shape[:2]

    # Left panel: fit photo cleanly inside 520x640 with dark matte frame
    panel_w, panel_h = 520, 640
    scale = min((panel_w - 24) / iw, (panel_h - 60) / ih)
    nw, nh = max(64, int(round(iw * scale))), max(64, int(round(ih * scale)))
    ox = (panel_w - nw) // 2
    oy = 46 + (panel_h - 56 - nh) // 2

    canvas = Image.new("RGB", (panel_w * 2, panel_h), (0, 0, 0))
    photo_pil = Image.fromarray(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA))

    # Subtle darkening outside the missing quadrant so user's eyes snap instantly to the target zone
    r_idx, c_idx = int(card["grid_row"]), int(card["grid_col"])
    dim = Image.blend(photo_pil, Image.new("RGB", (nw, nh), (0, 0, 0)), 0.45)
    x0 = int(round(c_idx * nw / 3.0))
    x1 = int(round((c_idx + 1) * nw / 3.0))
    y0 = int(round(r_idx * nh / 3.0))
    y1 = int(round((r_idx + 1) * nh / 3.0))
    dim.paste(photo_pil.crop((x0, y0, x1, y1)), (x0, y0))
    canvas.paste(dim, (ox, oy))

    draw = ImageDraw.Draw(canvas)
    f_tag = _load_tr_font(16, bold=True)
    f_title = _load_tr_font(27, bold=True)
    f_head = _load_tr_font(18, bold=True)
    f_body = _load_tr_font(18, bold=False)
    f_small = _load_tr_font(15, bold=False)

    # Left panel header + crisp 3x3 hairline grid + bold target highlight box + directional arrow
    draw.text((16, 14), f"REFERANS: {card['photo_number']}. GÖRSEL ({card['image_name']})", fill=(235, 235, 235), font=f_tag)
    for k in (1, 2):
        gx = ox + int(round(k * nw / 3.0))
        gy = oy + int(round(k * nh / 3.0))
        draw.line([(gx, oy), (gx, oy + nh)], fill=(110, 110, 110), width=1)
        draw.line([(ox, gy), (ox + nw, gy)], fill=(110, 110, 110), width=1)

    bx0, by0, bx1, by1 = ox + x0, oy + y0, ox + x1, oy + y1
    draw.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 255), width=4)
    draw.rectangle([bx0 + 3, by0 + 3, bx1 - 3, by1 - 3], outline=(245, 158, 11), width=2)

    # Draw directional guidance arrow inside target box
    ax, ay = GRID_ARROWS[r_idx][c_idx]
    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    if ax != 0 or ay != 0:
        ex, ey = cx + ax * 34, cy + ay * 34
        draw.line([(cx - ax * 14, cy - ay * 14), (ex, ey)], fill=(255, 255, 255), width=4)
        # Arrowhead
        ang = math.atan2(ey - cy, ex - cx)
        for da in (2.5, -2.5):
            hx = int(ex + 14 * math.cos(ang + da))
            hy = int(ey + 14 * math.sin(ang + da))
            draw.line([(ex, ey), (hx, hy)], fill=(255, 255, 255), width=4)

    # Region label tag at top of highlighted cell
    lbl_txt = card["region_tr"]
    lb = draw.textbbox((0, 0), lbl_txt, font=f_tag)
    lw, lh = lb[2] - lb[0] + 14, lb[3] - lb[1] + 8
    tx = min(bx0 + 4, ox + nw - lw - 2)
    ty = max(oy + 2, by0 + 4)
    draw.rectangle([tx, ty, tx + lw, ty + lh], fill=(0, 0, 0), outline=(255, 255, 255), width=1)
    draw.text((tx + 7, ty + 3), lbl_txt, fill=(255, 255, 255), font=f_tag)

    # Divider line between photo and pure black instruction panel
    draw.line([(panel_w, 0), (panel_w, panel_h)], fill=(70, 70, 70), width=2)

    # Right panel: PURE BLACK background with crisp high-contrast WHITE Turkish text!
    rx = panel_w + 28
    max_tw = panel_w - 56
    y_cur = 24

    prio_txt = f"EKSİK KART #{card['rank']}  •  {card['priority']} ÖNCELİK"
    pb = draw.textbbox((0, 0), prio_txt, font=f_tag)
    draw.rectangle([rx, y_cur, rx + (pb[2] - pb[0]) + 18, y_cur + 28], fill=(255, 255, 255))
    draw.text((rx + 9, y_cur + 5), prio_txt, fill=(0, 0, 0), font=f_tag)
    y_cur += 48

    # Bold main headline (e.g. "14. GÖRSELİN SAĞ ALT KISMI TAM GÖRÜNMÜYOR")
    headline = f"{card['photo_number']}. GÖRSELİN {card['region_tr']} KISMI TAM GÖRÜNMÜYOR"
    for ln in _wrap_text(draw, headline, f_title, max_tw):
        draw.text((rx, y_cur), ln, fill=(255, 255, 255), font=f_title)
        y_cur += 36
    y_cur += 14
    draw.line([(rx, y_cur), (rx + max_tw, y_cur)], fill=(90, 90, 90), width=1)
    y_cur += 18

    # Measured technical reason
    draw.text((rx, y_cur), "TESPİT EDİLEN SORUN:", fill=(210, 210, 210), font=f_head)
    y_cur += 28
    for ln in _wrap_text(draw, card["reason_tr"], f_body, max_tw):
        draw.text((rx, y_cur), ln, fill=(255, 255, 255), font=f_body)
        y_cur += 25
    y_cur += 18

    # Exact shooting action
    draw.text((rx, y_cur), "NE YAPMALISIN?", fill=(210, 210, 210), font=f_head)
    y_cur += 28
    for ln in _wrap_text(draw, card["instruction_tr"], f_body, max_tw):
        draw.text((rx, y_cur), ln, fill=(255, 255, 255), font=f_body)
        y_cur += 25
    y_cur += 22

    # Metrics summary box (white hairline on pure black)
    draw.rectangle([rx, y_cur, rx + max_tw, y_cur + 82], fill=(0, 0, 0), outline=(140, 140, 140), width=1)
    draw.text(
        (rx + 12, y_cur + 10),
        f"Bölge 3D nokta: {card['cell_3d_pts']}  |  Komşu ort.: {card['neighbor_avg_pts']}",
        fill=(255, 255, 255),
        font=f_small,
    )
    draw.text(
        (rx + 12, y_cur + 34),
        f"Bölge parlaklık: {card['cell_luma']}/255  |  Doku: {card['cell_texture']}  |  Maske: %{card['cell_mask_pct']}",
        fill=(220, 220, 220),
        font=f_small,
    )
    draw.text(
        (rx + 12, y_cur + 56),
        f"Önerilen ek çekim: +{card['recommended_photos']} kare  ({card['orig_file']})",
        fill=(255, 255, 255),
        font=f_small,
    )

    # Bottom dynamic budget line (fits cleanly on 1 line with zero truncation!)
    b_txt = (
        f"DİNAMİK ({dynamic_budget['scene_label']}): "
        f"{dynamic_budget['registered_frames']} kare • "
        f"Kapsama %{dynamic_budget['cell_coverage_pct']} • "
        f"Ek: +{dynamic_budget['recommended_extra_frames']} kare"
    )
    draw.text((rx, panel_h - 32), b_txt, fill=(190, 190, 190), font=_load_tr_font(14, bold=False))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), quality=93)


def generate_visual_gap_cards(
    recon_dir: Path,
    scene_type: str = "space",
    max_cards: int = 8,
    mask_dir: Path | None = None,
) -> dict:
    """Detect missing/weak 3x3 image regions using real 3D COLMAP tracks and render visual reshoot cards."""
    sparse_dir = _find_sparse(recon_dir)
    rec = pc.Reconstruction(str(sparse_dir))
    img_dir = recon_dir / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Gorsel klasoru bulunamadi: {img_dir}")

    reg_ids = sorted(rec.reg_image_ids())
    if len(reg_ids) < 3:
        raise RuntimeError(f"Eksik kart analizi icin en az 3 kayitli kare gerekli, bulunan: {len(reg_ids)}")

    # Map p_0000.jpg -> original camera filename when session_manifest.json exists
    orig_map: dict[str, str] = {}
    mf_p = recon_dir.parent / "session_manifest.json"
    if mf_p.is_file():
        try:
            mf = json.loads(mf_p.read_text(encoding="utf-8"))
            all_ph = [ph for cl in (mf.get("clusters") or []) for ph in (cl.get("photos") or [])]
            for idx, ph in enumerate(all_ph):
                nf = str(ph.get("nativeFile") or Path(ph.get("path", "")).name)
                orig_map[f"p_{idx:04d}.jpg"] = nf
                orig_map[f"photo_{idx:04d}.jpg"] = nf
                orig_map[nf] = nf
        except Exception:
            pass

    auto_masks = mask_dir if (mask_dir and mask_dir.is_dir()) else (recon_dir / "masks" if (recon_dir / "masks").is_dir() else None)

    # Pre-collect reliable 3D points (err <= 1.8 px, track >= 3) for fast cross-view projection
    good_pts = []
    good_ids = []
    for pid, p3d in rec.points3D.items():
        if p3d.error <= 1.8 and p3d.track.length() >= 3:
            good_pts.append(p3d.xyz)
            good_ids.append(pid)
    pts_arr = np.asarray(good_pts, dtype=np.float64) if good_pts else np.zeros((0, 3), dtype=np.float64)

    # Camera geometry & per-image 3x3 cell telemetry
    all_img_files = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    name_to_num = {nm: idx + 1 for idx, nm in enumerate(all_img_files)}

    candidates: list[dict] = []
    total_cells = 0
    healthy_cells = 0
    dark_cell_count = 0

    for iid in reg_ids:
        im = rec.image(iid)
        ip = img_dir / im.name
        if not ip.is_file():
            continue
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        cam = rec.camera(im.camera_id)
        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        K[0, :] *= w / cam.width
        K[1, :] *= h / cam.height
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = cfw.matrix()
        R, t = M[:3, :3].astype(np.float64), M[:3, 3].astype(np.float64)
        cam_c = -(R.T @ t)

        # Count BOTH directly observed high-quality tracks AND covisible 3D points projecting into each 3x3 cell
        cell_pts = np.zeros((3, 3), dtype=np.int32)
        for p2d in im.points2D:
            if not p2d.has_point3D():
                continue
            p3d = rec.point3D(p2d.point3D_id)
            if p3d.error > 1.8 or p3d.track.length() < 3:
                continue
            u = float(p2d.xy[0]) * w / cam.width
            v = float(p2d.xy[1]) * h / cam.height
            cc = min(2, max(0, int(3.0 * u / max(1, w))))
            rr = min(2, max(0, int(3.0 * v / max(1, h))))
            cell_pts[rr, cc] += 1

        # Also project global reliable 3D points into frustum (distinguishes truly unseen regions vs low-keypoint smooth walls)
        cell_proj = np.zeros((3, 3), dtype=np.int32)
        if len(pts_arr) > 0:
            xc = pts_arr @ R.T + t[None, :]
            z = xc[:, 2]
            in_f = z > 0.12
            if np.any(in_f):
                xf = xc[in_f]
                zf = z[in_f]
                u = K[0, 0] * (xf[:, 0] / zf) + K[0, 2]
                v = K[1, 1] * (xf[:, 1] / zf) + K[1, 2]
                ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                if np.any(ok):
                    cc_a = np.clip((3.0 * u[ok] / w).astype(np.int32), 0, 2)
                    rr_a = np.clip((3.0 * v[ok] / h).astype(np.int32), 0, 2)
                    np.add.at(cell_proj, (rr_a, cc_a), 1)

        eff_pts = np.maximum(cell_pts, (cell_proj * 0.5).astype(np.int32))

        # Per-cell image quality: brightness, Sobel texture, occluder mask %
        small_w, small_h = 300, max(90, int(round(300 * h / max(1, w))))
        gray_s = cv2.cvtColor(cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gmag_s = np.hypot(cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3))
        mask_s = None
        if auto_masks is not None:
            mp = auto_masks / f"{Path(im.name).stem}.png"
            if mp.is_file():
                mr = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if mr is not None:
                    mask_s = cv2.resize(mr, (small_w, small_h), interpolation=cv2.INTER_NEAREST)

        # In `object` (MODEL) mode, ignore pure background outer cells with almost zero foreground mask
        for r in range(3):
            for c in range(3):
                sy0, sy1 = int(r * small_h / 3), int((r + 1) * small_h / 3)
                sx0, sx1 = int(c * small_w / 3), int((c + 1) * small_w / 3)
                sub_g = gray_s[sy0:sy1, sx0:sx1]
                sub_t = gmag_s[sy0:sy1, sx0:sx1]
                luma = float(sub_g.mean())
                tex = float(np.percentile(sub_t, 75))
                mask_pct = float((mask_s[sy0:sy1, sx0:sx1] < 128).mean() * 100.0) if mask_s is not None else 0.0

                # In `object` mode, masked-out background cells aren't missing object parts!
                if scene_type == "object" and mask_s is not None and mask_pct > 82.0:
                    continue

                total_cells += 1
                pts_c = int(eff_pts[r, c])
                # 4-connected neighbors' average 3D point density
                nbr_vals = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 3 and 0 <= nc < 3:
                        nbr_vals.append(int(eff_pts[nr, nc]))
                nbr_avg = float(np.mean(nbr_vals)) if nbr_vals else 0.0

                is_dark = luma < 48.0
                is_masked_finger = (scene_type == "space") and (mask_pct >= 18.0)
                is_sparse_hole = (pts_c <= 2 and nbr_avg >= 6.0) or (pts_c < 4 and nbr_avg >= 14.0 and pts_c < nbr_avg * 0.18)
                if is_dark:
                    dark_cell_count += 1
                if not (is_sparse_hole or is_dark or is_masked_finger):
                    healthy_cells += 1
                    continue

                # Compute deficit severity score (frontier contrast + darkness + occlusion + texture richness)
                score = 0.0
                reasons = []
                if is_masked_finger:
                    score += 38.0 + min(30.0, mask_pct * 0.8)
                    reasons.append(f"Bölgenin %{mask_pct:.0f}'i parmak/engel maskesiyle kapanmış")
                if is_sparse_hole:
                    contrast = min(55.0, (nbr_avg - pts_c) * 1.4)
                    score += 30.0 + contrast + min(20.0, tex * 0.45)
                    reasons.append(f"Sadece {pts_c} adet çok-açılı 3D nokta var (komşu bölgede ort. {nbr_avg:.0f} nokta)")
                if is_dark:
                    score += 24.0 + max(0.0, 48.0 - luma) * 0.9
                    reasons.append(f"Bölge çok karanlık/gölgede kalmış (parlaklık {luma:.0f}/255)")

                # 3D world ray direction of this cell center (for spatial deduplication!)
                u_mid = (c + 0.5) * w / 3.0
                v_mid = (r + 0.5) * h / 3.0
                d_cam = np.array([(u_mid - K[0, 2]) / K[0, 0], (v_mid - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
                d_cam /= np.linalg.norm(d_cam) + 1e-12
                ray_w = R.T @ d_cam

                photo_no = name_to_num.get(im.name, int(iid))
                lens_hint = "0.6x geniş açı" if scene_type == "space" else "1x ana lens (OIS)"
                move_hint = GRID_MOVE_TR[r][c]
                extra_n = 3 if score >= 68.0 else 2
                extra_tip = " Işığı aç ve karanlık bölgeye hafifçe yaklaş." if is_dark else ""
                if is_masked_finger:
                    extra_tip += " Parmağını lens kenarından tamamen çek."

                candidates.append({
                    "photo_number": photo_no,
                    "image_name": im.name,
                    "orig_file": orig_map.get(im.name, im.name),
                    "grid_row": r,
                    "grid_col": c,
                    "region_tr": GRID_NAMES_TR[r][c],
                    "deficit_score": round(float(score), 1),
                    "priority": "YÜKSEK" if score >= 68.0 else "ORTA",
                    "cell_3d_pts": pts_c,
                    "neighbor_avg_pts": round(nbr_avg, 1),
                    "cell_luma": round(luma, 1),
                    "cell_texture": round(tex, 1),
                    "cell_mask_pct": round(mask_pct, 1),
                    "recommended_photos": extra_n,
                    "reason_tr": "; ".join(reasons) + ".",
                    "instruction_tr": (
                        f"{photo_no}. görselin çekildiği yere geç, kamerayı hafif {move_hint} çevir; "
                        f"{lens_hint} ile {extra_n} adet sabit net fotoğraf ekle.{extra_tip}"
                    ),
                    "_cam_c": cam_c,
                    "_ray_w": ray_w,
                })

    # Spatially deduplicate candidates pointing at the same missing physical spot (angle < 22 deg & near cam)
    candidates.sort(key=lambda x: -x["deficit_score"])
    selected: list[dict] = []
    used_photos: dict[str, int] = {}
    for cand in candidates:
        if len(selected) >= max_cards:
            break
        if used_photos.get(cand["image_name"], 0) >= 1:
            continue
        dup = False
        for s in selected:
            cos_a = float(np.clip(np.dot(cand["_ray_w"], s["_ray_w"]), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            dist = float(np.linalg.norm(cand["_cam_c"] - s["_cam_c"]))
            if ang < 24.0 and dist < 2.2:
                dup = True
                break
        if dup:
            continue
        used_photos[cand["image_name"]] = used_photos.get(cand["image_name"], 0) + 1
        selected.append(cand)

    # Dynamic capture budget (NEVER static "36 photos"!)
    cov_pct = round(100.0 * healthy_cells / max(1, total_cells), 1)
    extra_needed = int(sum(c["recommended_photos"] for c in selected))
    unreg = max(0, len(all_img_files) - len(reg_ids))
    if cov_pct >= 92.0 and len(selected) <= 1 and unreg <= 2:
        budget_status = "İDEAL"
    elif cov_pct >= 80.0 and len(selected) <= 5:
        budget_status = "EKSİK VAR"
    else:
        budget_status = "KRİTİK EKSİK"

    dynamic_budget = {
        "scene_type": scene_type,
        "scene_label": "MEKAN" if scene_type == "space" else "MODEL (OBJE)",
        "total_input_frames": len(all_img_files),
        "registered_frames": len(reg_ids),
        "unregistered_frames": unreg,
        "cell_coverage_pct": cov_pct,
        "dark_cells": dark_cell_count,
        "status": budget_status,
        "recommended_extra_frames": extra_needed,
        "ideal_total_frames_est": len(reg_ids) + extra_needed,
        "note": (
            "Sabit 36 kare yerine gerçek 3D kapsama ve boşluk yoğunluğuna göre dinamik olarak hesaplandı."
        ),
    }

    out_dir = recon_dir / "visual_gap_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean old cards so stale files don't linger
    for old in out_dir.glob("eksik_*.jpg"):
        old.unlink(missing_ok=True)

    clean_cards: list[dict] = []
    for rank, c in enumerate(selected, start=1):
        c["rank"] = rank
        card_fname = f"eksik_{rank:02d}_foto{c['photo_number']:03d}_{Path(c['image_name']).stem}.jpg"
        c["card_file"] = f"visual_gap_cards/{card_fname}"
        _render_gap_card_image(img_dir / c["image_name"], c, out_dir / card_fname, dynamic_budget)
        clean_cards.append({k: v for k, v in c.items() if not k.startswith("_")})

    report = {
        "schema": "hibrit-gap-cards-v1",
        "recon_dir": str(recon_dir),
        "dynamic_budget": dynamic_budget,
        "cards_count": len(clean_cards),
        "cards": clean_cards,
    }
    (out_dir / "gap_cards_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_gap_cards_html(report, recon_dir / "EKSIK_CEKIM_KARTLARI.html")
    return report


def _write_gap_cards_html(rep: dict, out_html: Path) -> None:
    db = rep["dynamic_budget"]
    esc = _html.escape
    cards_html = []
    for c in rep["cards"]:
        cards_html.append(f"""
<article class="card">
  <img src="{esc(c['card_file'])}" alt="{esc(c['image_name'])} {esc(c['region_tr'])}" loading="lazy"/>
  <div class="meta">
    <span class="tag">{esc(c['priority'])}</span>
    <strong>{c['photo_number']}. görselin {esc(c['region_tr'])} kısmı tam görünmüyor</strong>
    <p>{esc(c['instruction_tr'])}</p>
  </div>
</article>""")
    empty_html = '<div class="ok-box">✅ Harika! Kritik 3D kapsama boşluğu bulunmadı; mevcut görseller ideal yoğunlukta.</div>'
    doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Akıllı Eksik Çekim Kartları</title>
<style>
  body {{ margin:0; background:#000; color:#fff; font-family:system-ui,-apple-system,'Segoe UI',sans-serif; padding:18px; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  .head {{ border-bottom:1px solid #333; padding-bottom:14px; margin-bottom:18px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; align-items:center; }}
  h1 {{ margin:0; font-size:22px; }}
  .sub {{ color:#cbd5e1; font-size:13.5px; margin-top:4px; }}
  .pill {{ background:#fff; color:#000; padding:6px 12px; border-radius:6px; font-weight:800; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:1fr; gap:18px; }}
  .card {{ border:1px solid #333; border-radius:10px; overflow:hidden; background:#080808; }}
  .card img {{ width:100%; display:block; }}
  .meta {{ padding:12px 16px; border-top:1px solid #222; }}
  .meta p {{ margin:6px 0 0 0; color:#e2e8f0; font-size:14px; }}
  .tag {{ display:inline-block; background:#fff; color:#000; font-weight:800; font-size:11px; padding:2px 8px; border-radius:4px; margin-right:8px; }}
  .ok-box {{ border:1px solid #22c55e; padding:18px; border-radius:10px; font-size:16px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <div>
      <h1>Akıllı Eksik Görsel Kartları ({esc(db['scene_label'])})</h1>
      <div class="sub">Kayıtlı: {db['registered_frames']}/{db['total_input_frames']} kare • 3D Hücre Kapsaması: %{db['cell_coverage_pct']} • Önerilen Ek Çekim: +{db['recommended_extra_frames']} kare (Dinamik Hedef: {db['ideal_total_frames_est']})</div>
    </div>
    <span class="pill">{esc(db['status'])} • {rep['cards_count']} Kart</span>
  </div>
  <div class="grid">{"".join(cards_html) if cards_html else empty_html}</div>
</div>
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate high-contrast Visual Gap Cards (black card + white Turkish instructions)")
    ap.add_argument("--recon-dir", type=Path, required=True)
    ap.add_argument("--scene-type", choices=["space", "object"], default="space")
    ap.add_argument("--max-cards", type=int, default=8)
    ap.add_argument("--masks", type=Path, default=None)
    args = ap.parse_args()
    rep = generate_visual_gap_cards(args.recon_dir.resolve(), scene_type=args.scene_type, max_cards=args.max_cards, mask_dir=args.masks)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
