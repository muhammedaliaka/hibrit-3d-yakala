"""Single-File Offline Virtual Museum HTML Exporter (Smartboard / WhatsApp / Zero-Server).

Embeds `museum_viewer.html` + enriched `museum_exhibits.json` (with offline glossary, era timeline,
2D minimap wall outline & optional 3D->2D source photo thumbnails) + an automatically decimated
Smartboard-fast `.glb` (~0.6 MB, ~32K tris, uint16 indices) into ONE standalone `.html` file!

Opens directly in ANY browser on old classroom smartboards, phones, or PCs (~0.9–1.3 MB total)
without installing Python, Termux, USB drivers, or internet access.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_lod import build_smartboard_lod_glb  # noqa: E402
from museum_curator import validate_and_enrich_exhibits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _resolve_lite_glb(glb_path: Path, target_tris: int = 32000) -> tuple[Path, bool]:
    """Use cached sibling `ODA_TSDF_MESH_LITE.glb` or build it automatically for smartboard speed."""
    if glb_path.name.endswith("_LITE.glb") or glb_path.stat().st_size <= 1.15 * 1048576:
        return glb_path, False
    lite_path = glb_path.with_name(glb_path.stem + "_LITE.glb")
    if not lite_path.is_file() or lite_path.stat().st_mtime < glb_path.stat().st_mtime:
        build_smartboard_lod_glb(glb_path, lite_path, target_tris=target_tris)
    return lite_path, True


def export_offline_museum_html(
    out_html: Path,
    exhibits_data: dict,
    glb_path: Path | None = None,
    max_embed_glb_mb: float = 8.0,
    viewer_template: Path | None = None,
    smartboard_lite: bool = True,
    target_tris: int = 32000,
    sparse_dir: Path | None = None,
    images_dir: Path | None = None,
    include_thumbs: bool = True,
    floor_to_ceiling_m: float = 0.0,
) -> dict:
    tpl_path = viewer_template or (ROOT / "pc_alici" / "museum_viewer.html")
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Şablon bulunamadı: {tpl_path}")

    # Auto-detect sibling COLMAP sparse/0, images/, and metric ceiling height next to GLB
    real_h = float(floor_to_ceiling_m or 0.0)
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
                for cand in (pdir / "sparse" / "0", pdir / "sparse_metric"):
                    if cand.is_dir():
                        sparse_dir = cand
                        break
            if images_dir is None and (pdir / "images").is_dir():
                images_dir = pdir / "images"
    if real_h <= 0:
        real_h = 2.70

    enriched = validate_and_enrich_exhibits(
        exhibits_data,
        glb_path=glb_path,
        reorder_tour=True,
        sparse_dir=sparse_dir if include_thumbs else None,
        images_dir=images_dir if include_thumbs else None,
        floor_to_ceiling_m=real_h,
    )
    html_src = tpl_path.read_text(encoding="utf-8")

    # Choose Smartboard-fast LOD mesh by default (~0.6 MB) so old boards & WhatsApp open instantly!
    embed_glb = glb_path
    used_lite_lod = False
    if glb_path is not None and glb_path.is_file() and smartboard_lite:
        try:
            embed_glb, used_lite_lod = _resolve_lite_glb(glb_path, target_tris=target_tris)
        except Exception:
            embed_glb = glb_path
            used_lite_lod = False

    # Neutralize `</script>` inside embedded JSON to guarantee safe HTML parsing
    ex_json = json.dumps(enriched, ensure_ascii=False).replace("</", "<\\/")
    glb_b64 = ""
    glb_embedded_mb = 0.0
    if embed_glb is not None and embed_glb.is_file():
        sz_mb = embed_glb.stat().st_size / 1048576
        if sz_mb <= max_embed_glb_mb:
            glb_b64 = base64.b64encode(embed_glb.read_bytes()).decode("ascii")
            glb_embedded_mb = round(sz_mb, 2)

    inject = (
        "<script>"
        f"window.__OFFLINE_MUSEUM__={ex_json};"
        f"window.__OFFLINE_GLB_B64__={json.dumps(glb_b64)};"
        "window.__OFFLINE_MODE__=true;"
        "</script>\n"
    )
    marker = "<!-- OFFLINE_BUNDLE_SLOT -->"
    if marker in html_src:
        final_html = html_src.replace(marker, inject, 1)
    else:
        final_html = html_src.replace("</head>", inject + "</head>", 1)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_html.with_name(out_html.name + ".tmp")
    tmp_html.write_text(final_html, encoding="utf-8")
    tmp_html.replace(out_html)
    return {
        "out_html": str(out_html),
        "exhibits": len(enriched["exhibits"]),
        "glossary_terms": enriched["audit"]["glossary_total_terms"],
        "photo_thumbs": enriched["audit"]["photo_thumbs"],
        "has_minimap": enriched["audit"]["has_minimap"],
        "used_smartboard_lod": used_lite_lod,
        "glb_embedded_mb": glb_embedded_mb,
        "html_mb": round(out_html.stat().st_size / 1048576, 2),
        "offline_ready": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export single-file offline HTML virtual museum for smartboards/phones")
    ap.add_argument("--exhibits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--glb", type=Path, default=None)
    ap.add_argument("--max-glb-mb", type=float, default=8.0)
    ap.add_argument("--full-mesh", action="store_true", help="Embed full-res GLB instead of Smartboard LOD")
    ap.add_argument("--target-tris", type=int, default=32000)
    ap.add_argument("--no-thumbs", action="store_true")
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0)
    args = ap.parse_args()
    data = json.loads(args.exhibits.read_text(encoding="utf-8"))
    rep = export_offline_museum_html(
        args.out,
        data,
        glb_path=args.glb,
        max_embed_glb_mb=args.max_glb_mb,
        smartboard_lite=not args.full_mesh,
        target_tris=args.target_tris,
        include_thumbs=not args.no_thumbs,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
