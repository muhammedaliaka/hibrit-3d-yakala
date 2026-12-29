"""2D Metric Architectural Floor Plan (.svg) Generator from a Y-Up TSDF .glb Room Mesh.

Zero heavy dependencies (pure Python/NumPy/OpenCV):
  - Slices the leveled Y-up metric mesh at wall height (Y = 0.25..1.85 m) and furniture height (0.15..0.95 m)
  - Finds the wall direction with the smallest robust bounding rectangle so walls align with the page
  - Estimates inner width x length and floor area (`measure_room`, shared with the viewer and booklet)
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

# Exact wording is a museum-honesty contract: never shorten or rephrase it.
UNSEEN_LABEL_TR = "Taranmamış Alan — Fotoğrafla Desteklenmedi"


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


def _wall_band_xz(verts: np.ndarray) -> np.ndarray:
    """XZ of mesh vertices at eye height (Y = 1.05..2.15 m), i.e. walls without floor, beds or tables."""
    band = (verts[:, 1] >= 1.05) & (verts[:, 1] <= 2.15)
    xz = verts[band][:, [0, 2]]
    return xz if len(xz) >= 100 else verts[:, [0, 2]]


def measure_room(verts: np.ndarray) -> dict:
    """The ONE room measurement shared by the SVG plan, the viewer minimap and the booklet.

    Finds the wall direction whose robust (p2..p98) bounding rectangle is smallest, so the same mesh can
    never be reported with two different sizes. The numbers are estimates: they inherit the mesh scale.
    """
    xz = _wall_band_xz(np.asarray(verts, dtype=np.float64))
    center = np.median(xz, axis=0)
    c = xz - center
    sub = c[:: max(1, len(c) // 6000)]
    best = None
    for deg in np.arange(0.0, 90.0, 0.5):
        a = np.deg2rad(deg)
        ca, sa = np.cos(a), np.sin(a)
        u, w = sub[:, 0] * ca + sub[:, 1] * sa, -sub[:, 0] * sa + sub[:, 1] * ca
        (u0, u1), (w0, w1) = np.percentile(u, [2, 98]), np.percentile(w, [2, 98])
        area = max(1e-6, u1 - u0) * max(1e-6, w1 - w0)
        if best is None or area < best[0] - 1e-9:
            best = (area, a, u1 - u0, w1 - w0)
    _, ang, du, dw = best
    if dw > du:  # long side is always the plan's horizontal axis
        ang += np.pi / 2.0
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    rot = np.array([[ca, sa], [-sa, ca]], dtype=np.float64)
    r = c @ rot.T
    lo, hi = np.percentile(r, 2, axis=0), np.percentile(r, 98, axis=0)
    width_m, length_m = max(0.5, float(hi[0] - lo[0])), max(0.5, float(hi[1] - lo[1]))
    return {"center": center, "rot": rot, "lo": lo, "hi": hi, "width_m": round(width_m, 2), "length_m": round(length_m, 2)}


def extract_wall_outlines(verts: np.ndarray, cell_m: float = 0.04, max_polys: int = 28) -> list[list[list[float]]]:
    """Closed wall outlines in mesh XZ metres (outer edges and holes; draw them with the even-odd rule)."""
    xz = _wall_band_xz(np.asarray(verts, dtype=np.float64))
    lo, hi = np.percentile(xz, 0.2, axis=0) - 0.3, np.percentile(xz, 99.8, axis=0) + 0.3
    cell = max(cell_m, float((hi - lo).max()) / 1500.0)
    W, H = (np.ceil((hi - lo) / cell).astype(int) + 1).tolist()
    ij = np.floor((xz - lo) / cell).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
    occ = np.zeros((H, W), np.uint8)
    occ[ij[ok, 1], ij[ok, 0]] = 255
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    occ = cv2.dilate(occ, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(occ, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for cnt in sorted(contours, key=lambda k: -cv2.arcLength(k, True)):
        if cv2.arcLength(cnt, True) * cell < 0.5:
            break
        ap = cv2.approxPolyDP(cnt, 1.1, True).reshape(-1, 2).astype(np.float64)
        if len(ap) >= 3:
            polys.append(np.round(lo + (ap + 0.5) * cell, 2).tolist())
        if len(polys) >= max_polys:
            break
    return polys


def scale_source_for(ceiling_m: float) -> str:
    """2.70 m is the pipeline's stand-in when no height was entered, so it is never reported as measured."""
    return "user" if ceiling_m > 0 and abs(ceiling_m - 2.70) > 1e-6 else "assumed"


def scale_note_tr(ceiling_m: float = 0.0, scale_source: str = "assumed") -> str:
    if scale_source == "user" and ceiling_m > 0:
        return f"Ölçek: girilen tavan yüksekliği {ceiling_m:.2f} m — ölçüler yaklaşıktır"
    return "Ölçek: tavan 2.70 m kabul edildi — ölçüler tahminidir, metrik ölçüm değildir"


def generate_floorplan_svg(
    glb_path: Path,
    out_svg: Path,
    title: str = "Oda Kat Planı (Tahmini Ölçü)",
    unseen: list[dict] | None = None,
    ceiling_m: float = 0.0,
    scale_source: str = "assumed",
) -> dict:
    verts, cols = read_glb_verts_and_colors(glb_path)
    room = measure_room(verts)
    center, rot = room["center"], room["rot"]
    x_lo, z_lo = float(room["lo"][0]), float(room["lo"][1])
    width_m, length_m = room["width_m"], room["length_m"]
    area_m2 = width_m * length_m

    furn = verts[(verts[:, 1] >= 0.18) & (verts[:, 1] <= 1.05)]
    f_col = cols[(verts[:, 1] >= 0.18) & (verts[:, 1] <= 1.05)]
    f_rot = (furn[:, [0, 2]] - center) @ rot.T if len(furn) else np.zeros((0, 2))

    pad_m, px_per_m = 0.45, 110.0
    gx0, gz0 = x_lo - pad_m, z_lo - pad_m
    gw_m, gh_m = width_m + 2 * pad_m, length_m + 2 * pad_m
    W, H = int(round(gw_m * px_per_m)), int(round(gh_m * px_per_m))
    ox, oy = 70.0, 128.0
    unseen = [u for u in (unseen or []) if isinstance(u, dict)]
    # Header and footer sentences need room even when the scanned room is tiny
    svg_w = max(W + 140, 760)
    svg_h = H + 208 + (52 if unseen else 0)

    def to_px(xz: np.ndarray) -> np.ndarray:
        r = (np.asarray(xz, dtype=np.float64).reshape(-1, 2) - center) @ rot.T
        return np.column_stack([ox + (r[:, 0] - gx0) * px_per_m, oy + (r[:, 1] - gz0) * px_per_m])

    grid_lines = []
    for mx in np.arange(np.floor(gx0), np.ceil(gx0 + gw_m) + 0.01, 1.0):
        px = ox + (mx - gx0) * px_per_m
        if ox <= px <= ox + W:
            grid_lines.append(f'<line x1="{px:.1f}" y1="{oy:.1f}" x2="{px:.1f}" y2="{oy + H:.1f}" stroke="#1e293b" stroke-width="1"/>')
    for mz in np.arange(np.floor(gz0), np.ceil(gz0 + gh_m) + 0.01, 1.0):
        py = oy + (mz - gz0) * px_per_m
        if oy <= py <= oy + H:
            grid_lines.append(f'<line x1="{ox:.1f}" y1="{py:.1f}" x2="{ox + W:.1f}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>')

    # Furniture footprint in 8 cm cells tinted with the real surface colour
    furn_rects = []
    if len(f_rot):
        cell_m = 0.08
        keys = np.floor((f_rot - [gx0, gz0]) / cell_m).astype(np.int32)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        mean_c = np.stack([np.bincount(inv, weights=f_col[:, k], minlength=len(uniq)) / cnt for k in range(3)], axis=1)
        tint = (mean_c * 0.65 + [22, 32, 48]).astype(int)
        c_px = cell_m * px_per_m
        for (ux, uz), (rr, gg, bb) in zip(uniq.tolist(), tint.tolist()):
            rx, ry = ox + ux * c_px, oy + uz * c_px
            if ox <= rx <= ox + W and oy <= ry <= oy + H:
                furn_rects.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{c_px + 0.6:.1f}" height="{c_px + 0.6:.1f}" fill="rgb({rr},{gg},{bb})" fill-opacity="0.55"/>')

    outlines = extract_wall_outlines(verts)
    d_attr = " ".join("M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in to_px(np.array(poly))) + " Z" for poly in outlines)
    wall_svg = f'<path d="{d_attr}" fill="#d4b06a" fill-opacity="0.34" fill-rule="evenodd" stroke="#e6cf9b" stroke-width="1.8" stroke-linejoin="round"/>' if outlines else ""

    # Honest gaps: drawn only where the position was verified, otherwise just counted in the footer
    unseen_svg = []
    placed = [u for u in unseen if u.get("placed") and isinstance(u.get("anchor"), list) and len(u["anchor"]) == 3]
    for u in placed:
        ux, uy = to_px([[u["anchor"][0], u["anchor"][2]]])[0]
        if ox <= ux <= ox + W and oy <= uy <= oy + H:
            unseen_svg.append(
                f'<circle cx="{ux:.1f}" cy="{uy:.1f}" r="13" fill="#0b1322" stroke="#fca5a5" stroke-width="2" stroke-dasharray="4 3"/>'
                f'<text x="{ux:.1f}" y="{uy + 5:.1f}" fill="#fecaca" font-size="14" font-weight="700" text-anchor="middle">?</text>'
            )
    unseen_note = ""
    if unseen:
        unseen_note = (
            f'<text x="{ox:.0f}" y="{svg_h - 46}" fill="#fecaca" font-size="14" font-weight="700">? = {_html.escape(UNSEEN_LABEL_TR)}</text>'
            f'<text x="{ox:.0f}" y="{svg_h - 26}" fill="#cbd5e1" font-size="12.5">{len(unseen)} bölge; {len(unseen) - len(unseen_svg)} tanesinin yeri kesinleşmediği için plana çizilmedi.</text>'
        )

    # Wall letters match the pin names (Duvar A/B/C/D); the scan has no compass, so no north is claimed
    letters = {"A": (ox + W / 2, oy + 17), "B": (ox + W - 14, oy + H / 2), "C": (ox + W / 2, oy + H - 8), "D": (ox + 14, oy + H / 2)}
    letter_svg = "".join(
        f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#f3e5c3" font-size="15" font-weight="800" text-anchor="middle">{k}</text>'
        for k, (lx, ly) in letters.items()
    )

    bx0, bx1 = ox + pad_m * px_per_m, ox + (pad_m + width_m) * px_per_m
    by0, by1 = oy + pad_m * px_per_m, oy + (pad_m + length_m) * px_per_m
    dim_svg = f"""
      <line x1="{bx0:.1f}" y1="{oy - 22:.1f}" x2="{bx1:.1f}" y2="{oy - 22:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{bx0:.1f}" y1="{oy - 30:.1f}" x2="{bx0:.1f}" y2="{oy - 14:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{bx1:.1f}" y1="{oy - 30:.1f}" x2="{bx1:.1f}" y2="{oy - 14:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <text x="{(bx0 + bx1) / 2:.1f}" y="{oy - 29:.1f}" fill="#fde68a" font-size="14" font-weight="700" text-anchor="middle">~{width_m:.2f} m</text>
      <line x1="{ox + W + 24:.1f}" y1="{by0:.1f}" x2="{ox + W + 24:.1f}" y2="{by1:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{ox + W + 16:.1f}" y1="{by0:.1f}" x2="{ox + W + 32:.1f}" y2="{by0:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <line x1="{ox + W + 16:.1f}" y1="{by1:.1f}" x2="{ox + W + 32:.1f}" y2="{by1:.1f}" stroke="#fbbf24" stroke-width="2"/>
      <text x="{ox + W + 38:.1f}" y="{(by0 + by1) / 2:.1f}" fill="#fde68a" font-size="14" font-weight="700" dominant-baseline="middle" transform="rotate(90 {ox + W + 38:.1f} {(by0 + by1) / 2:.1f})" text-anchor="middle">~{length_m:.2f} m</text>
    """

    scale_y = oy + H + 40
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" style="background:#070c14;font-family:system-ui,Segoe UI,sans-serif">
  <text x="{ox:.0f}" y="34" fill="#e2e8f0" font-size="20" font-weight="800">{_html.escape(title)}</text>
  <text x="{ox:.0f}" y="54" fill="#cbd5e1" font-size="12.5">Tahmini İç Ölçü: {width_m:.2f} × {length_m:.2f} m  •  Alan: ~{area_m2:.1f} m²  •  Izgara: 1.0 m  •  Y=1.05–2.15 m duvar kesiti</text>
  <text x="{ox:.0f}" y="71" fill="#fde68a" font-size="12">{_html.escape(scale_note_tr(ceiling_m, scale_source))}</text>
  <rect x="{ox:.0f}" y="{oy:.0f}" width="{W}" height="{H}" fill="#0b1322" stroke="#334155" stroke-width="1.5" rx="6"/>
  {''.join(grid_lines)}
  {''.join(furn_rects)}
  {wall_svg}
  {letter_svg}
  {''.join(unseen_svg)}
  {dim_svg}
  <line x1="{ox:.0f}" y1="{scale_y}" x2="{ox + px_per_m:.0f}" y2="{scale_y}" stroke="#d4b06a" stroke-width="4"/>
  <line x1="{ox:.0f}" y1="{scale_y - 6}" x2="{ox:.0f}" y2="{scale_y + 6}" stroke="#d4b06a" stroke-width="2"/>
  <line x1="{ox + px_per_m:.0f}" y1="{scale_y - 6}" x2="{ox + px_per_m:.0f}" y2="{scale_y + 6}" stroke="#d4b06a" stroke-width="2"/>
  <text x="{ox + px_per_m + 12:.0f}" y="{scale_y + 4}" fill="#f3e5c3" font-size="13" font-weight="700">~1 metre</text>
  <text x="{svg_w - 24}" y="{scale_y + 4}" fill="#94a3b8" font-size="11" text-anchor="end">Hibrit 3D Yakala • floorplan_svg.py</text>
  {unseen_note}
</svg>
"""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")
    return {
        "out_svg": str(out_svg),
        "width_m": width_m,
        "length_m": length_m,
        "area_m2": round(area_m2, 1),
        "size_kb": round(out_svg.stat().st_size / 1024, 1),
        "wall_contours": len(outlines),
        "unseen_total": len(unseen),
        "unseen_drawn": len(unseen_svg),
        "scale_source": scale_source,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate crisp 2D SVG floor plan from TSDF .glb mesh")
    ap.add_argument("glb_in", type=Path)
    ap.add_argument("svg_out", type=Path)
    ap.add_argument("--title", default="Oda Kat Planı (Tahmini Ölçü)")
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0, help="Kullanicinin girdigi tavan yuksekligi (0 = bilinmiyor, olculer 'tahmini' yazilir)")
    ap.add_argument("--unseen", type=Path, default=None, help="portal_cap.py ciktisi unseen_portals.json")
    args = ap.parse_args()
    unseen = None
    if args.unseen and args.unseen.is_file():
        from museum_curator import sanitize_unseen_areas

        unseen = sanitize_unseen_areas(json.loads(args.unseen.read_text(encoding="utf-8")), args.glb_in)
    rep = generate_floorplan_svg(
        args.glb_in, args.svg_out, args.title, unseen=unseen,
        ceiling_m=args.floor_to_ceiling_m, scale_source=scale_source_for(args.floor_to_ceiling_m),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
