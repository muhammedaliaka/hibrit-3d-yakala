"""2D Metric Architectural Floor Plan (.svg) Generator from a Y-Up TSDF .glb Room Mesh.

Zero heavy dependencies (pure Python/NumPy/OpenCV):
  - Slices the leveled Y-up metric mesh at wall height (Y = 0.25..1.85 m) and furniture height (0.15..0.95 m)
  - Computes dominant room axis orientation via PCA so walls align straight horizontally/vertically!
  - Measures robust inner width x length (meters) and estimated floor area (m^2)
  - Exports a crisp standalone dark-blueprint vector SVG (`ODA_KAT_PLANI.svg`) with 1 m grid & scale bar.
"""

from __future__ import annotations

import argparse
import html as _html
import json
import struct
from pathlib import Path

import cv2
import numpy as np


def read_glb_verts_and_colors(glb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = glb_path.read_bytes()
    magic, ver, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or ver != 2:
        raise ValueError(f"Gecersiz glTF 2.0 GLB: {glb_path}")
    json_len, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len + 8
    prim = gltf["meshes"][0]["primitives"][0]
    p_acc = gltf["accessors"][prim["attributes"]["POSITION"]]
    p_bv = gltf["bufferViews"][p_acc["bufferView"]]
    p_start = bin_off + p_bv.get("byteOffset", 0) + p_acc.get("byteOffset", 0)
    verts = np.frombuffer(data, dtype="<f4", count=p_acc["count"] * 3, offset=p_start).reshape(-1, 3).astype(np.float64)
    if "COLOR_0" in prim["attributes"]:
        c_acc = gltf["accessors"][prim["attributes"]["COLOR_0"]]
        c_bv = gltf["bufferViews"][c_acc["bufferView"]]
        c_start = bin_off + c_bv.get("byteOffset", 0) + c_acc.get("byteOffset", 0)
        c_width = 4 if str(c_acc.get("type", "VEC3")).upper() == "VEC4" else 3
        if int(c_acc.get("componentType", 5121)) == 5126:
            cf = np.frombuffer(data, dtype="<f4", count=c_acc["count"] * c_width, offset=c_start).reshape(-1, c_width)[:, :3]
            cols = np.clip(cf * 255.0, 0, 255).astype(np.uint8)
        else:
            cols = np.frombuffer(data, dtype=np.uint8, count=c_acc["count"] * c_width, offset=c_start).reshape(-1, c_width)[:, :3].copy()
    else:
        cols = np.full((len(verts), 3), 200, dtype=np.uint8)
    return verts, cols


def generate_floorplan_svg(glb_path: Path, out_svg: Path, title: str = "Oda Kat Planı (Metrik)") -> dict:
    verts, cols = read_glb_verts_and_colors(glb_path)
    wall_mask = (verts[:, 1] >= 1.05) & (verts[:, 1] <= 2.15)
    furn_mask = (verts[:, 1] >= 0.18) & (verts[:, 1] <= 1.05)
    wall_xz = verts[wall_mask][:, [0, 2]]
    furn_xz = verts[furn_mask][:, [0, 2]]
    if len(wall_xz) < 100:
        wall_xz = verts[:, [0, 2]]

    # Align dominant room walls squarely to SVG X/Y axes using 2D covariance PCA
    center = np.median(wall_xz, axis=0)
    wc = wall_xz - center
    cov = np.cov(wc.T)
    _, eigvecs = np.linalg.eigh(cov)
    ang = float(np.arctan2(eigvecs[1, -1], eigvecs[0, -1]))
    ca, sa = np.cos(-ang), np.sin(-ang)
    R2 = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    w_rot = wc @ R2.T
    f_rot = (furn_xz - center) @ R2.T if len(furn_xz) else np.zeros((0, 2))
    f_col = cols[furn_mask] if len(furn_xz) else np.zeros((0, 3), dtype=np.uint8)

    # Robust inner bounds (excludes outlier wall protrusions)
    x_lo, x_hi = float(np.percentile(w_rot[:, 0], 2)), float(np.percentile(w_rot[:, 0], 98))
    z_lo, z_hi = float(np.percentile(w_rot[:, 1], 2)), float(np.percentile(w_rot[:, 1], 98))
    width_m = max(0.5, x_hi - x_lo)
    length_m = max(0.5, z_hi - z_lo)
    area_m2 = width_m * length_m

    # Rasterize clean wall contour & colored furniture footprint onto 100 px/m grid (embedded cleanly as SVG paths/rects)
    pad_m = 0.45
    gx0, gz0 = x_lo - pad_m, z_lo - pad_m
    gw_m, gh_m = width_m + 2 * pad_m, length_m + 2 * pad_m
    px_per_m = 110.0
    W = int(round(gw_m * px_per_m))
    H = int(round(gh_m * px_per_m))
    ox, oy = 70.0, 114.0
    svg_w = W + 140
    svg_h = H + 194

    # Wall occupancy binary mask -> crisp vector contour segments
    occ = np.zeros((H, W), dtype=np.uint8)
    wu = np.clip(((w_rot[:, 0] - gx0) * px_per_m).astype(np.int32), 0, W - 1)
    wv = np.clip(((w_rot[:, 1] - gz0) * px_per_m).astype(np.int32), 0, H - 1)
    occ[wv, wu] = 255
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))

    # Build 1 m grid lines
    grid_lines = []
    for mx in np.arange(np.floor(gx0), np.ceil(gx0 + gw_m) + 0.01, 1.0):
        px = ox + (mx - gx0) * px_per_m
        if ox <= px <= ox + W:
            grid_lines.append(f'<line x1="{px:.1f}" y1="{oy:.1f}" x2="{px:.1f}" y2="{oy + H:.1f}" stroke="#1e293b" stroke-width="1"/>')
    for mz in np.arange(np.floor(gz0), np.ceil(gz0 + gh_m) + 0.01, 1.0):
        py = oy + (mz - gz0) * px_per_m
        if oy <= py <= oy + H:
            grid_lines.append(f'<line x1="{ox:.1f}" y1="{py:.1f}" x2="{ox + W:.1f}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>')

    # Sample furniture blocks (8 cm cells for super compact crisp SVG!)
    furn_rects = []
    if len(f_rot):
        cell_m = 0.08
        fx = np.floor((f_rot[:, 0] - gx0) / cell_m).astype(np.int32)
        fz = np.floor((f_rot[:, 1] - gz0) / cell_m).astype(np.int32)
        keys = np.stack([fx, fz], axis=1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        c_px = cell_m * px_per_m
        for ui in range(len(uniq)):
            ux, uz = int(uniq[ui, 0]), int(uniq[ui, 1])
            rx = ox + ux * c_px
            ry = oy + uz * c_px
            if not (ox <= rx <= ox + W and oy <= ry <= oy + H):
                continue
            mean_c = f_col[inv == ui].mean(axis=0).astype(int)
            # Soft architectural tint blended with real surface color
            rr = int(mean_c[0] * 0.65 + 22)
            gg = int(mean_c[1] * 0.65 + 32)
            bb = int(mean_c[2] * 0.65 + 48)
            furn_rects.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{c_px + 0.6:.1f}" height="{c_px + 0.6:.1f}" fill="rgb({rr},{gg},{bb})" fill-opacity="0.55"/>')

    # Crisp wall polyline contours
    contours, _ = cv2.findContours(occ, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    wall_paths = []
    for cnt in contours:
        if cv2.arcLength(cnt, False) < 18:
            continue
        approx = cv2.approxPolyDP(cnt, 2.2, True).reshape(-1, 2)
        if len(approx) < 2:
            continue
        pts_s = " ".join(f"{ox + p[0]:.1f},{oy + p[1]:.1f}" for p in approx)
        wall_paths.append(f'<polygon points="{pts_s}" fill="#22d3ee" fill-opacity="0.24" stroke="#67e8f9" stroke-width="2.0" stroke-linejoin="round"/>')

    # Dimension arrows (Width top, Length right)
    bx0, bx1 = ox + pad_m * px_per_m, ox + (pad_m + width_m) * px_per_m
    by0, by1 = oy + pad_m * px_per_m, oy + (pad_m + length_m) * px_per_m
    dim_svg = f"""
      <line x1="{bx0:.1f}" y1="{oy - 22:.1f}" x2="{bx1:.1f}" y2="{oy - 22:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{bx0:.1f}" y1="{oy - 30:.1f}" x2="{bx0:.1f}" y2="{oy - 14:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{bx1:.1f}" y1="{oy - 30:.1f}" x2="{bx1:.1f}" y2="{oy - 14:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <text x="{(bx0 + bx1) / 2:.1f}" y="{oy - 29:.1f}" fill="#fde68a" font-size="14" font-weight="700" text-anchor="middle">{width_m:.2f} m</text>
      <line x1="{ox + W + 24:.1f}" y1="{by0:.1f}" x2="{ox + W + 24:.1f}" y2="{by1:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{ox + W + 16:.1f}" y1="{by0:.1f}" x2="{ox + W + 32:.1f}" y2="{by0:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{ox + W + 16:.1f}" y1="{by1:.1f}" x2="{ox + W + 32:.1f}" y2="{by1:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <text x="{ox + W + 38:.1f}" y="{(by0 + by1) / 2:.1f}" fill="#fde68a" font-size="14" font-weight="700" dominant-baseline="middle" transform="rotate(90 {ox + W + 38:.1f} {(by0 + by1) / 2:.1f})" text-anchor="middle">{length_m:.2f} m</text>
    """

    scale_y = svg_h - 40
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" width="{svg_w:.0f}" height="{svg_h:.0f}" style="background:#070c14;font-family:system-ui,Segoe UI,sans-serif">
  <text x="{ox:.0f}" y="34" fill="#e2e8f0" font-size="20" font-weight="800">{_html.escape(title)}</text>
  <text x="{ox:.0f}" y="56" fill="#94a3b8" font-size="12.5">Tahmini İç Ölçü: {width_m:.2f} × {length_m:.2f} m  •  Alan: ~{area_m2:.1f} m²  •  Izgara: 1.0 m  •  Y=1.05–2.15 m duvar kesiti</text>
  <rect x="{ox:.0f}" y="{oy:.0f}" width="{W}" height="{H}" fill="#0b1322" stroke="#334155" stroke-width="1.5" rx="6"/>
  {''.join(grid_lines)}
  {''.join(furn_rects)}
  {''.join(wall_paths)}
  {dim_svg}
  <line x1="{ox:.0f}" y1="{scale_y}" x2="{ox + px_per_m:.0f}" y2="{scale_y}" stroke="#22d3ee" stroke-width="4"/>
  <line x1="{ox:.0f}" y1="{scale_y - 6}" x2="{ox:.0f}" y2="{scale_y + 6}" stroke="#22d3ee" stroke-width="2"/>
  <line x1="{ox + px_per_m:.0f}" y1="{scale_y - 6}" x2="{ox + px_per_m:.0f}" y2="{scale_y + 6}" stroke="#22d3ee" stroke-width="2"/>
  <text x="{ox + px_per_m + 12:.0f}" y="{scale_y + 4}" fill="#a5f3fc" font-size="13" font-weight="700">1.00 metre</text>
  <text x="{svg_w - 24}" y="{scale_y + 4}" fill="#64748b" font-size="11" text-anchor="end">Hibrit 3D Yakala • floorplan_svg.py</text>
</svg>
"""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")
    return {
        "out_svg": str(out_svg),
        "width_m": round(width_m, 2),
        "length_m": round(length_m, 2),
        "area_m2": round(area_m2, 1),
        "size_kb": round(out_svg.stat().st_size / 1024, 1),
        "wall_contours": len(wall_paths),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate crisp 2D metric SVG floor plan from TSDF .glb mesh")
    ap.add_argument("glb_in", type=Path)
    ap.add_argument("svg_out", type=Path)
    ap.add_argument("--title", default="Oda Kat Planı (Metrik)")
    args = ap.parse_args()
    print(json.dumps(generate_floorplan_svg(args.glb_in, args.svg_out, args.title), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
