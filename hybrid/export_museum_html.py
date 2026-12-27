"""Single-File Offline Virtual Museum HTML Exporter (Smartboard / WhatsApp / Zero-Server).

Embeds `museum_viewer.html` + validated `museum_exhibits.json` (+ optional compact `ODA_TSDF_MESH.glb`)
into ONE standalone `.html` file that opens directly in any browser on old smartboards, phones,
or PCs without installing Python, Termux, USB drivers, or internet access!
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from museum_curator import validate_and_enrich_exhibits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def export_offline_museum_html(
    out_html: Path,
    exhibits_data: dict,
    glb_path: Path | None = None,
    max_embed_glb_mb: float = 8.0,
    viewer_template: Path | None = None,
) -> dict:
    tpl_path = viewer_template or (ROOT / "pc_alici" / "museum_viewer.html")
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Şablon bulunamadı: {tpl_path}")

    enriched = validate_and_enrich_exhibits(exhibits_data, glb_path=glb_path, reorder_tour=True)
    html_src = tpl_path.read_text(encoding="utf-8")

    # Neutralize `</script>` inside embedded JSON to guarantee safe HTML parsing
    ex_json = json.dumps(enriched, ensure_ascii=False).replace("</", "<\\/")
    glb_b64 = ""
    glb_embedded_mb = 0.0
    if glb_path is not None and glb_path.is_file():
        sz_mb = glb_path.stat().st_size / 1048576
        if sz_mb <= max_embed_glb_mb:
            glb_b64 = base64.b64encode(glb_path.read_bytes()).decode("ascii")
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
    out_html.write_text(final_html, encoding="utf-8")
    return {
        "out_html": str(out_html),
        "exhibits": len(enriched["exhibits"]),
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
    args = ap.parse_args()
    data = json.loads(args.exhibits.read_text(encoding="utf-8"))
    print(json.dumps(export_offline_museum_html(args.out, data, glb_path=args.glb, max_embed_glb_mb=args.max_glb_mb), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
