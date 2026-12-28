"""Multi-Room Virtual Museum Campus Packager (Topkapı-Style Connected Halls).

Bundles multiple 3D scanned halls (`ODA_TSDF_MESH_LITE.glb` + exhibits + offline glossary +
2D minimap + grounded quiz + matte doorway portals) into ONE self-contained offline HTML file
that runs smoothly on old classroom smartboards, phones, and PCs with zero VRAM leakage
(old room GPU buffers are cleanly released whenever the visitor walks through a doorway portal).
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_museum_html import _resolve_lite_glb  # noqa: E402
from floorplan_svg import read_glb_verts_and_colors  # noqa: E402
from museum_curator import validate_and_enrich_exhibits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _pick_doorway_anchor(glb_path: Path | None, side: int = 0) -> list[float]:
    """Pick a clean wall-edge doorway anchor point (1.15 m high) for connecting halls."""
    if glb_path is None or not glb_path.is_file():
        return [1.6 if side % 2 == 0 else -1.6, 1.15, 0.0]
    v, _ = read_glb_verts_and_colors(glb_path)
    if len(v) < 30:
        return [1.4, 1.15, 0.0]
    band = v[(v[:, 1] >= 0.95) & (v[:, 1] <= 1.45)]
    pts = band if len(band) >= 20 else v
    if side % 2 == 0:
        idx = int(np.argmax(pts[:, 0]))
    else:
        idx = int(np.argmin(pts[:, 0]))
    p = pts[idx]
    return [round(float(p[0]), 3), round(float(np.clip(p[1], 1.0, 1.35)), 3), round(float(p[2]), 3)]


def export_campus_html(
    out_html: Path,
    rooms_spec: list[dict],
    campus_title: str = "Sanal Müze Kampüsü — Çoklu Salon Turu",
    smartboard_lite: bool = True,
    target_tris: int = 28000,
    max_embed_glb_mb: float = 6.0,
    include_thumbs: bool = True,
    viewer_template: Path | None = None,
) -> dict:
    """Export a multi-room connected virtual museum into one standalone offline HTML file."""
    if not rooms_spec:
        raise ValueError("En az 1 salon (room) gerekli.")
    tpl_path = viewer_template or (ROOT / "pc_alici" / "museum_viewer.html")
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Şablon bulunamadı: {tpl_path}")

    # Normalize & deduplicate room IDs so automatic bidirectional portals never collide!
    seen_rids: set[str] = set()
    norm_specs: list[dict] = []
    for idx, spec in enumerate(rooms_spec):
        base_rid = str(spec.get("id") or f"salon_{idx + 1}").strip() or f"salon_{idx + 1}"
        rid = base_rid
        k = 2
        while rid in seen_rids:
            rid = f"{base_rid}_{k}"
            k += 1
        seen_rids.add(rid)
        label = str(spec.get("label") or spec.get("title") or f"Salon {idx + 1}").strip()
        norm_specs.append({**spec, "id": rid, "label": label})

    packed_rooms: list[dict] = []
    total_exhibits = 0
    total_glb_mb = 0.0

    for idx, spec in enumerate(norm_specs):
        glb_path = Path(spec["glb_path"]) if spec.get("glb_path") else None
        raw_ex = copy.deepcopy(spec.get("exhibits_data") or {"museum_title": spec["label"], "exhibits": []})
        raw_ex.setdefault("museum_title", spec["label"])

        # Auto-link sequential rooms with matte doorway portals when not explicitly specified
        portals = list(raw_ex.get("portals") or [])
        if not portals and len(norm_specs) > 1:
            if idx + 1 < len(norm_specs):
                nxt = norm_specs[idx + 1]
                portals.append({
                    "id": f"to_{nxt['id']}",
                    "label": f"Geçiş: {nxt['label']}",
                    "target_room_id": nxt["id"],
                    "summary": f"{nxt['label']} salonuna geç",
                    "anchor": _pick_doorway_anchor(glb_path, side=0),
                })
            if idx - 1 >= 0:
                prv = norm_specs[idx - 1]
                portals.append({
                    "id": f"to_{prv['id']}",
                    "label": f"Dönüş: {prv['label']}",
                    "target_room_id": prv["id"],
                    "summary": f"{prv['label']} salonuna dön",
                    "anchor": _pick_doorway_anchor(glb_path, side=1),
                })
        raw_ex["portals"] = portals

        sparse_dir = Path(spec["sparse_dir"]) if spec.get("sparse_dir") else None
        images_dir = Path(spec["images_dir"]) if spec.get("images_dir") else None
        real_h = float(spec.get("floor_to_ceiling_m") or 0.0)
        if glb_path is not None and glb_path.is_file():
            pdir = glb_path.parent
            if real_h <= 0 and (pdir / "metric_scale_report.json").is_file():
                try:
                    v = float(json.loads((pdir / "metric_scale_report.json").read_text(encoding="utf-8")).get("floor_to_ceiling_m") or 0.0)
                    if 0.5 <= v <= 50.0:
                        real_h = v
                except Exception:
                    pass
            if include_thumbs:
                if sparse_dir is None:
                    sparse_dir = next((c for c in (pdir / "sparse" / "0", pdir / "sparse_metric") if c.is_dir()), None)
                if images_dir is None and (pdir / "images").is_dir():
                    images_dir = pdir / "images"
        if real_h <= 0:
            real_h = 2.70

        enriched = validate_and_enrich_exhibits(
            raw_ex,
            glb_path=glb_path,
            reorder_tour=True,
            sparse_dir=sparse_dir if include_thumbs else None,
            images_dir=images_dir if include_thumbs else None,
            floor_to_ceiling_m=real_h,
        )

        glb_b64 = ""
        if glb_path is not None and glb_path.is_file():
            embed_glb = glb_path
            if smartboard_lite:
                try:
                    embed_glb, _ = _resolve_lite_glb(glb_path, target_tris=target_tris)
                except Exception:
                    embed_glb = glb_path
            sz_mb = embed_glb.stat().st_size / 1048576
            if sz_mb <= max_embed_glb_mb:
                glb_b64 = base64.b64encode(embed_glb.read_bytes()).decode("ascii")
                total_glb_mb += sz_mb

        total_exhibits += len(enriched["exhibits"])
        packed_rooms.append({
            "id": spec["id"],
            "label": spec["label"],
            "museum": enriched,
            "glb_b64": glb_b64,
        })

    campus_obj = {
        "schema": "hibrit-campus-v1",
        "campus_title": campus_title,
        "rooms": packed_rooms,
    }
    campus_json = json.dumps(campus_obj, ensure_ascii=False).replace("</", "<\\/")

    inject = (
        "<script>"
        f"window.__OFFLINE_CAMPUS__={campus_json};"
        "window.__OFFLINE_MUSEUM__=window.__OFFLINE_CAMPUS__.rooms[0].museum;"
        "window.__OFFLINE_GLB_B64__=window.__OFFLINE_CAMPUS__.rooms[0].glb_b64;"
        "window.__OFFLINE_MODE__=true;"
        "</script>\n"
    )
    html_src = tpl_path.read_text(encoding="utf-8")
    marker = "<!-- OFFLINE_BUNDLE_SLOT -->"
    final_html = html_src.replace(marker, inject, 1) if marker in html_src else html_src.replace("</head>", inject + "</head>", 1)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_html.with_name(out_html.name + ".tmp")
    tmp_html.write_text(final_html, encoding="utf-8")
    tmp_html.replace(out_html)
    return {
        "out_html": str(out_html),
        "rooms": len(packed_rooms),
        "total_exhibits": total_exhibits,
        "total_glb_mb": round(total_glb_mb, 2),
        "html_mb": round(out_html.stat().st_size / 1048576, 2),
        "offline_ready": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Package multiple 3D museum halls into one offline Campus HTML")
    ap.add_argument("--config", type=Path, required=True, help="JSON list of rooms: [{id,label,glb_path,exhibits_json}]")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="Sanal Müze Kampüsü — Çoklu Salon Turu")
    ap.add_argument("--target-tris", type=int, default=28000)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    specs = []
    for item in cfg:
        ex_data = json.loads(Path(item["exhibits_json"]).read_text(encoding="utf-8")) if item.get("exhibits_json") else item.get("exhibits_data")
        specs.append({**item, "exhibits_data": ex_data})
    print(json.dumps(export_campus_html(args.out, specs, campus_title=args.title, target_tris=args.target_tris), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
