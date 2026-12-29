"""Printable Museum Guide / PDF Booklet Exporter (Zero Dependencies — Pure HTML + CSS @media print).

Produces a crisp, ink-friendly white-paper A4 museum booklet for teachers, smartboards, and solo visitors:
  - Cover banner with room dimensions & exhibit count
  - Vector 2D floorplan SVG map with numbered exhibit locations (drawn cleanly from `minimap`)
  - Numbered exhibit dossiers (real 3D->2D camera photo thumbnail, metadata table, classroom bullets,
    full history, key facts, and sources)
  - Complete offline Turkish glossary index
  - Grounded comprehension quiz + teacher answer key on the final page

Open in any browser and press Ctrl+P -> "Save as PDF" (zero external PDF libs needed!).
"""

from __future__ import annotations

import argparse
import html as _h
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_museum_html import load_unseen_json, refuse_unrequested_demo  # noqa: E402
from floorplan_svg import UNSEEN_LABEL_TR, scale_source_for  # noqa: E402
from museum_curator import _tr_sort_key, validate_and_enrich_exhibits  # noqa: E402


def _build_minimap_svg(museum: dict) -> str:
    mm = museum.get("minimap")
    if not isinstance(mm, dict) or not (mm.get("walls") or mm.get("outlines")):
        return ""
    ax = mm.get("axis") or {
        "cx": 0.0, "cz": 0.0, "cos": 1.0, "sin": 0.0, "u": mm["bounds"][:2], "w": mm["bounds"][2:],
    }
    W, H, pad = 640, 380, 34
    su, sw = max(0.5, ax["u"][1] - ax["u"][0]), max(0.5, ax["w"][1] - ax["w"][0])
    sc = min((W - 2 * pad) / su, (H - 2 * pad - 34) / sw)
    ox, oy = (W - su * sc) * 0.5, pad - 6

    def px(x: float, z: float) -> tuple[float, float]:
        dx, dz = float(x) - ax["cx"], float(z) - ax["cz"]
        return (
            ox + (dx * ax["cos"] + dz * ax["sin"] - ax["u"][0]) * sc,
            oy + (-dx * ax["sin"] + dz * ax["cos"] - ax["w"][0]) * sc,
        )

    parts = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-height:330px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif">'
    ]
    if mm.get("outlines"):
        d = " ".join("M" + " L".join("%.1f %.1f" % px(x, z) for x, z in poly) + " Z" for poly in mm["outlines"])
        parts.append(f'<path d="{d}" fill="#94a3b8" fill-opacity="0.45" fill-rule="evenodd" stroke="#334155" stroke-width="1.5"/>')
    else:
        parts += ['<rect x="%.1f" y="%.1f" width="4" height="4" fill="#475569"/>' % px(x, z) for x, z in mm["walls"]]
    mid = (ox + su * sc / 2, oy + sw * sc / 2)
    for wl in mm.get("wall_labels") or []:
        x, y = px(wl["x"], wl["z"])
        ln = max(1.0, ((x - mid[0]) ** 2 + (y - mid[1]) ** 2) ** 0.5)
        x, y = x + (x - mid[0]) / ln * 14, y + (y - mid[1]) / ln * 14 + 5
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" font-size="14" font-weight="800" fill="#926f34">{_h.escape(str(wl["label"]))}</text>')
    for u in museum.get("unseen_areas") or []:
        if u.get("placed") and u.get("anchor"):
            x, y = px(u["anchor"][0], u["anchor"][2])
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="#fff" stroke="#b91c1c" stroke-width="1.6" stroke-dasharray="3 2"/>'
                f'<text x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle" font-size="13" font-weight="800" fill="#b91c1c">?</text>'
            )
    for ex in museum.get("exhibits") or []:
        x, y = px(ex["anchor"][0], ex["anchor"][2])
        num = int(ex.get("order") or 1)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="#1e293b" stroke="#926f34" stroke-width="2"/>'
            f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#fef3c7">{num}</text>'
        )
    parts.append(
        f'<line x1="24" y1="{H - 14}" x2="{24 + sc:.1f}" y2="{H - 14}" stroke="#1e293b" stroke-width="2"/>'
        f'<text x="24" y="{H - 21}" font-size="12" fill="#334155">~1 m • Oda: ~{mm.get("width_m", 0):.2f} × {mm.get("depth_m", 0):.2f} m (tahmini)</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _unseen_section(areas: list[dict]) -> str:
    if not areas:
        return ""
    rows = "".join(
        "<li>"
        + (f'{u["photo_number"]}. fotoğrafın ' if u.get("photo_number") else "")
        + f'{_h.escape(u.get("region_tr") or "bir")} bölgesi — '
        + ("planda ? ile işaretli" if u.get("placed") else "odadaki yeri kesinleşmedi, plana çizilmedi")
        + "</li>"
        for u in areas
    )
    return (
        f'<section class="unseen"><strong>{_h.escape(UNSEEN_LABEL_TR)} ({len(areas)})</strong>'
        f"<div>Bu bölgelerin yeterli fotoğrafı yok. Buraya duvar, kapı veya eser eklenmedi.</div><ul>{rows}</ul></section>"
    )


def export_museum_booklet_html(
    out_html: Path,
    exhibits_data: dict,
    glb_path: Path | None = None,
    sparse_dir: Path | None = None,
    images_dir: Path | None = None,
    floor_to_ceiling_m: float = 0.0,
    include_thumbs: bool = True,
    unseen_json: Path | None = None,
) -> dict:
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
                sparse_dir = next((c for c in (pdir / "sparse" / "0", pdir / "sparse_metric") if c.is_dir()), None)
            if images_dir is None and (pdir / "images").is_dir():
                images_dir = pdir / "images"
    if real_h <= 0:
        real_h = 2.70

    museum = validate_and_enrich_exhibits(
        exhibits_data,
        glb_path=glb_path,
        reorder_tour=True,
        sparse_dir=sparse_dir if include_thumbs else None,
        images_dir=images_dir if include_thumbs else None,
        floor_to_ceiling_m=real_h,
        scale_source=scale_source_for(real_h),
        unseen_data=load_unseen_json(unseen_json, glb_path),
    )
    esc = _h.escape
    exhibits = museum.get("exhibits") or []
    quiz = museum.get("quiz") or []

    # Deduplicated glossary dictionary across all exhibits
    gloss_map: dict[str, str] = {}
    for ex in exhibits:
        for g in ex.get("glossary_hits") or []:
            gloss_map.setdefault(g["term"], g["def"])

    map_svg = _build_minimap_svg(museum)
    ex_html = []
    for ex in exhibits:
        thumb = ""
        if ex.get("photo_thumb"):
            thumb = f'<img src="{esc(ex["photo_thumb"])}" alt="{esc(ex["title"])}" class="thumb"/>'
        bullets = "".join(f"<li>{esc(b)}</li>" for b in (ex.get("smartboard_bullets") or []))
        sections = "".join(
            f'<div class="sec"><h4>{esc(s["heading"])}</h4><p>{esc(s["text"])}</p></div>'
            for s in (ex.get("sections") or [])
        )
        facts = "".join(f"<li>{esc(f)}</li>" for f in (ex.get("key_facts") or []))
        srcs = " • ".join(esc(s) for s in (ex.get("sources") or []))
        ex_html.append(f"""
<article class="exhibit">
  <div class="ex-head">
    <span class="badge">{int(ex.get("order") or 1)}</span>
    <div>
      <div class="cat">{esc(ex.get("category") or "Eser")}{(' • ' + esc(ex["era_short"])) if ex.get("era_short") else ''}</div>
      <h2>{esc(ex["title"])}</h2>
    </div>
  </div>
  <div class="ex-top">
    {thumb}
    <table class="meta">
      <tr><th>Dönem</th><td>{esc(ex.get("period") or "—")}</td></tr>
      <tr><th>Malzeme</th><td>{esc(ex.get("material") or "—")}</td></tr>
      <tr><th>Ölçü</th><td>{esc(ex.get("dimensions") or "—")}</td></tr>
      <tr><th>Köken</th><td>{esc(ex.get("origin") or "—")}</td></tr>
    </table>
  </div>
  {f'<div class="bullets"><strong>Öne Çıkan Maddeler:</strong><ul>{bullets}</ul></div>' if bullets else ''}
  <p class="hist">{esc(ex.get("full_history") or ex.get("summary") or "")}</p>
  {sections}
  {f'<div class="facts"><strong>Hızlı Bilgiler:</strong><ul>{facts}</ul></div>' if facts else ''}
  {f'<div class="src"><strong>Kaynakça:</strong> {srcs}</div>' if srcs else ''}
</article>""")

    gloss_html = "".join(
        f'<div class="g-item"><strong>{esc(t)}:</strong> {esc(d)}</div>'
        for t, d in sorted(gloss_map.items(), key=lambda kv: _tr_sort_key(kv[0]))
    )
    letters = ["A", "B", "C", "D"]
    quiz_html = "".join(
        f'<div class="q-item"><p><strong>{i}. {esc(q["question"])}</strong></p><ul>'
        + "".join(f'<li>{letters[oi] if oi < len(letters) else oi + 1}) {esc(opt)}</li>' for oi, opt in enumerate(q["options"]))
        + "</ul></div>"
        for i, q in enumerate(quiz, start=1)
    )
    ans_html = " • ".join(
        f'<strong>{i}:</strong> {letters[ai] if 0 <= ai < min(len(letters), len(q["options"])) else (ai + 1 if 0 <= ai < len(q["options"]) else "—")}'
        for i, q in enumerate(quiz, start=1)
        for ai in [int(q.get("answer_idx", -1))]
    )

    demo_banner = (
        f'<div class="demo">{esc(museum["demo_note"])}</div>' if museum.get("demo_note") else ""
    )

    doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{esc(museum.get("museum_title") or "Sanal Müze Rehberi")} — Yazdırılabilir Kitapçık</title>
<style>
  @page {{ size: A4; margin: 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; color: #0f172a; background: #fff; line-height: 1.5; }}
  .wrap {{ max-width: 820px; margin: 0 auto; padding: 18px 20px; }}
  .noprint {{ display: flex; justify-content: space-between; align-items: center; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 8px; padding: 9px 14px; margin-bottom: 16px; }}
  .noprint button {{ background: #1e293b; color: #fff; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 700; cursor: pointer; }}
  .cover {{ border-bottom: 3px solid #926f34; padding-bottom: 14px; margin-bottom: 18px; }}
  .cover h1 {{ margin: 0 0 4px 0; font-size: 26px; color: #0f172a; }}
  .cover .sub {{ color: #475569; font-size: 14px; }}
  .demo {{ margin-top: 8px; font-size: 12px; color: #78350f; background: #fffbeb; border: 1px solid #fcd34d; border-radius: 6px; padding: 6px 10px; }}
  .scale {{ margin: 4px 0 0 0; font-size: 12px; color: #475569; }}
  .unseen {{ border: 1px dashed #b91c1c; border-radius: 8px; padding: 9px 14px; margin: 12px 0; font-size: 12.5px; break-inside: avoid; }}
  .unseen strong {{ color: #7f1d1d; }}
  .unseen ul {{ margin: 5px 0 0 18px; padding: 0; }}
  .toc {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; margin: 14px 0; font-size: 13px; }}
  .exhibit {{ border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 16px; margin-bottom: 16px; break-inside: avoid; }}
  .ex-head {{ display: flex; align-items: center; margin-bottom: 10px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }}
  .badge {{ width: 32px; height: 32px; border-radius: 50%; background: #1e293b; color: #fef3c7; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 15px; flex-shrink: 0; margin-right: 10px; }}
  .cat {{ font-size: 11px; text-transform: uppercase; color: #926f34; font-weight: 800; letter-spacing: 0.04em; }}
  h2 {{ margin: 0; font-size: 19px; }}
  h3 {{ font-size: 17px; border-bottom: 2px solid #926f34; padding-bottom: 4px; margin-top: 22px; }}
  h4 {{ margin: 8px 0 3px 0; font-size: 13px; color: #1e293b; }}
  .ex-top {{ display: flex; align-items: flex-start; margin-bottom: 10px; }}
  .thumb {{ width: 96px; height: 96px; object-fit: cover; border-radius: 6px; border: 1px solid #cbd5e1; flex-shrink: 0; margin-right: 12px; }}
  table.meta {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  table.meta th {{ text-align: left; width: 78px; color: #475569; padding: 3px 6px; border-bottom: 1px solid #e2e8f0; }}
  table.meta td {{ padding: 3px 6px; border-bottom: 1px solid #e2e8f0; }}
  .bullets {{ background: #f8fafc; border-left: 3px solid #926f34; padding: 7px 12px; margin: 8px 0; font-size: 13px; }}
  .bullets ul, .facts ul {{ margin: 4px 0 0 18px; padding: 0; }}
  .hist {{ white-space: pre-line; font-size: 13px; margin: 8px 0; }}
  .sec p {{ font-size: 12.5px; margin: 0; color: #334155; }}
  .facts {{ font-size: 12.5px; margin-top: 8px; }}
  .src {{ font-size: 11px; color: #64748b; border-top: 1px solid #e2e8f0; margin-top: 10px; padding-top: 6px; }}
  .g-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-gap: 8px 16px; font-size: 12.5px; }}
  .g-item {{ border-bottom: 1px solid #f1f5f9; padding-bottom: 4px; }}
  .q-item {{ margin-bottom: 10px; font-size: 12.5px; break-inside: avoid; }}
  .q-item ul {{ margin: 3px 0 0 18px; padding: 0; list-style: none; }}
  .ans {{ margin-top: 10px; background: #f1f5f9; padding: 8px 12px; border-radius: 6px; font-size: 12.5px; }}
  @media print {{ .noprint {{ display: none !important; }} .wrap {{ padding: 0; }} .pagebreak {{ page-break-before: always; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="noprint">
    <span>Yazdırmaya ve PDF kaydına hazır müze kitapçığı ({len(exhibits)} eser, {len(gloss_map)} kavram).</span>
    <button onclick="window.print()">🖨 Yazdır / PDF Kaydet</button>
  </div>
  <header class="cover">
    <h1>{esc(museum.get("museum_title") or "Sanal Müze Rehberi")}</h1>
    <div class="sub">{esc(museum.get("museum_subtitle") or "")}</div>
    {demo_banner}
  </header>
  {f'<div>{map_svg}</div><p class="scale">{esc(museum["scale"]["note_tr"])}</p>' if map_svg else ''}
  {_unseen_section(museum.get("unseen_areas") or [])}
  <div class="toc">
    <strong>Tur Sırası:</strong> {" → ".join(f'{int(e["order"])}. {esc(e["title"])}' for e in exhibits)}
  </div>
  {"".join(ex_html)}
  {f'<section class="pagebreak"><h3>Kavram Sözlüğü ({len(gloss_map)} Terim)</h3><div class="g-grid">{gloss_html}</div></section>' if gloss_map else ''}
  {f'<section class="pagebreak"><h3>Kendini Sına — Müze Değerlendirme Soruları</h3>{quiz_html}<div class="ans"><strong>Cevap Anahtarı:</strong> {ans_html}</div></section>' if quiz else ''}
</div>
</body>
</html>"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_html.with_name(out_html.name + ".tmp")
    tmp_html.write_text(doc, encoding="utf-8")
    tmp_html.replace(out_html)
    return {
        "out_html": str(out_html),
        "exhibits": len(exhibits),
        "glossary_terms": len(gloss_map),
        "quiz_count": len(quiz),
        "unseen_areas": len(museum.get("unseen_areas") or []),
        "html_kb": round(out_html.stat().st_size / 1024, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export printable A4 museum booklet HTML (Save as PDF ready)")
    ap.add_argument("--exhibits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--glb", type=Path, default=None)
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0)
    ap.add_argument("--no-thumbs", action="store_true")
    ap.add_argument("--unseen", type=Path, default=None, help="portal_cap.py ciktisi (varsayilan: .glb yanindaki unseen_portals.json)")
    ap.add_argument("--demo", action="store_true", help="Ornek (demo) eser verisini bilerek kullan")
    args = ap.parse_args()
    data = json.loads(args.exhibits.read_text(encoding="utf-8"))
    refuse_unrequested_demo(data, args.demo)
    print(json.dumps(
        export_museum_booklet_html(
            args.out,
            data,
            glb_path=args.glb,
            floor_to_ceiling_m=args.floor_to_ceiling_m,
            include_thumbs=not args.no_thumbs,
            unseen_json=args.unseen,
        ),
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
