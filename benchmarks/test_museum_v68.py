"""v6.8 virtual museum: honest gaps, no invented content, old browsers, splat placement. Synthetic data only.

  python benchmarks/test_museum_v68.py
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "hybrid"), str(ROOT / "pc_alici")]

LABEL = "Taranmamış Alan — Fotoğrafla Desteklenmedi"
VIEWER = ROOT / "pc_alici" / "museum_viewer.html"
DEMO = ROOT / "pc_alici" / "museum_data" / "topkapi_demo_exhibits.json"


def yaw_matrix(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def box_points(lo, hi, step: float, faces: str = "xXyYzZ") -> np.ndarray:
    out = []
    for f in faces:
        ax = "xyz".index(f.lower())
        a, b = [k for k in range(3) if k != ax]
        ga, gb = np.meshgrid(np.arange(lo[a], hi[a] + 1e-6, step), np.arange(lo[b], hi[b] + 1e-6, step))
        p = np.zeros((ga.size, 3))
        p[:, a], p[:, b], p[:, ax] = ga.ravel(), gb.ravel(), lo[ax] if f.islower() else hi[ax]
        out.append(p)
    return np.vstack(out)


def make_room(tp: Path) -> dict:
    """A furnished 5 x 2.7 x 4 m room as COLMAP text model, levelled mesh and Y-up splat of ONE reconstruction."""
    from export_mesh import write_glb_mesh
    from metric_scale import compute_scale_from_points, rodrigues_align

    r = np.random.default_rng(7)
    shapes = [((-2.5, 0, -2), (2.5, 2.7, 2), "xXyYzZ"), ((-2.2, 0, -1.9), (-0.6, 0.75, -1.1), "xXYzZ"),
              ((1.3, 0, 0.6), (2.4, 1.9, 1.3), "xXYzZ"), ((-1.9, 0, 1.0), (-1.2, 1.1, 1.8), "xXYzZ")]
    surf = np.vstack([box_points(np.array(a, float), np.array(b, float), 0.03, f) for a, b, f in shapes])
    # raw reconstruction frame: arbitrary size, heading and origin, Y pointing down as in COLMAP
    flip = np.diag([1.0, -1.0, -1.0])
    s0, R0, t0 = 0.41, flip @ yaw_matrix(0.7), np.array([0.3, -0.2, 0.9])
    raw = lambda p: s0 * p @ R0.T + t0  # noqa: E731
    pts = raw(surf[r.choice(len(surf), 6000, replace=False)] + r.normal(0, 0.004, (6000, 3)))
    sp = tp / "sparse"
    sp.mkdir()
    W, H, F = 640, 480, 420.0
    (sp / "cameras.txt").write_text(f"1 PINHOLE {W} {H} {F} {F} {W / 2} {H / 2}\n")
    lines, mats = [], []
    for i in range(12):
        a = 2 * math.pi * i / 12
        c, fwd = np.array([0.5 * math.sin(a), 1.4, -0.5 * math.cos(a)]), np.array([math.sin(a), 0.0, -math.cos(a)])
        down = np.array([0.0, -1.0, 0.0])
        R_w = np.vstack([np.cross(down, fwd), down, fwd])  # room -> camera
        R = R_w @ R0.T
        t = -R @ raw(c[None])[0]
        w = math.sqrt(max(0.0, 1 + np.trace(R))) / 2
        q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]) if w > 1e-3 else None
        if q is None:
            continue
        lines.append(f"{len(lines) + 1} " + " ".join(f"{v:.12f}" for v in [*q, *t]) + f" 1 foto_{i}.jpg\n\n")
        mats.append(np.c_[R, t])
    (sp / "images.txt").write_text("".join(lines))
    (sp / "points3D.txt").write_text("".join(f"{i + 1} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 128 128 128 0.5\n" for i, p in enumerate(pts)))

    # mesh exactly as tsdf_mesh.py levels it
    s_m, up, _ = compute_scale_from_points(pts, np.array(mats), floor_to_ceiling_m=2.7)
    R_l = rodrigues_align(up, np.array([0.0, 1.0, 0.0]))
    v = s_m * raw(surf) @ R_l.T
    v[:, 1] -= v[:, 1].min()
    faces = np.arange(len(v) // 3 * 3, dtype=np.uint32).reshape(-1, 3)
    glb = tp / "ODA_TSDF_MESH.glb"
    write_glb_mesh(glb, v.astype(np.float32), np.full((len(v), 3), 150, np.uint8), faces)

    # splat of the same surfaces in its own levelled frame, with the similarity repair_ply.py reports
    tr = {"s": 1.7, "R": (yaw_matrix(-0.5) @ flip), "t": np.array([0.4, 1.1, -0.6])}
    ply = tp / "ODA_3DGS_YUP.ply"
    pick = surf[r.choice(len(surf), 9000, replace=False)]
    write_splat(ply, tr["s"] * raw(pick) @ tr["R"].T + tr["t"], tr["s"] * s0 * 0.05)
    rep = tp / "repair_yup_report.json"
    rep.write_text(json.dumps({"target_frame": "yup", "out_gaussians": 9000, "transform": {"s": tr["s"], "R": tr["R"].tolist(), "t": tr["t"].tolist()}}))
    to_mesh = lambda p: (s_m * raw(p) @ R_l.T) - [0.0, (s_m * raw(surf) @ R_l.T)[:, 1].min(), 0.0]  # noqa: E731
    return {"glb": glb, "ply": ply, "rep": rep, "sparse": sp, "pick": pick, "to_mesh": to_mesh, "v": v}


def write_splat(path: Path, xyz: np.ndarray, size: float) -> None:
    n = len(xyz)
    r = np.random.default_rng(3)
    q = r.normal(size=(n, 4))
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    a = np.column_stack([xyz, r.uniform(-1, 1, (n, 3)), np.full(n, 3.0), np.log(size * r.uniform(0.5, 1.5, (n, 3))), q / np.linalg.norm(q, axis=1, keepdims=True)])
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names) + "end_header\n"
    path.write_bytes(head.encode() + a.astype("<f4").tobytes())


def node(tp: Path, name: str, code: str) -> str:
    f = tp / name
    f.write_text(code, encoding="utf-8")
    r = subprocess.run(["node", str(f)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, (r.stderr or r.stdout)[-600:]
    return r.stdout


def check_text(tp: Path) -> str:
    from museum_curator import _glossary_match, synthesize_mobile_summary

    # Each of these used to be cut right after the dotted number or name
    cases = {
        "Kaşıkçı Elması 86 karattır. Çevresindeki 49 pırlanta 17. ve 19. yüzyıllar arasında iki sıra halinde eklenmiştir ve taş bugün Hazine bölümünde sergilenir.": 70,
        "Hançer I. Mahmud tarafından Nadir Şah'a hediye olarak hazırlatılmıştır. Kabzasında üç büyük zümrüt vardır.": 60,
        "Bu kaftan 16. yy. sonunda dokunmuştur ve Hz. Ali'ye atfedilen motifler taşır, kumaşı kemhadır.": 40,
    }
    for text, lim in cases.items():
        s = synthesize_mobile_summary(text, limit=lim)
        body = s.rstrip("… ")
        assert s and len(s) <= lim + 2 and not re.search(r"(\d+|\b[IVX]+|\byy|\bHz)\.$", body), s
    stray = [("mine", "mineral boya"), ("mine", "minesiz"), ("sini", "sinir"), ("bağa", "bağan"), ("çini", "çin işi"), ("zümrüt", "zümrüdü anka")]
    wanted = [("mine", "mineli kapak"), ("harem", "harem'in kapısı"), ("çini", "çinileri"), ("çini", "çinicilik"), ("kemha", "kemhanın"), ("sahan", "sahanlar"), ("sedef", "sedefli")]
    bad = [t for p, t in stray if _glossary_match(p, t)] + [t for p, t in wanted if not _glossary_match(p, t)]
    assert not bad, bad
    return f"{len(cases)} özet cümle ortasında kesilmiyor, sözlük {len(stray)} yanlış eşleşmeyi eliyor, {len(wanted)} doğruyu buluyor"


def check_viewer(tp: Path) -> str:
    html = VIEWER.read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    main_js, es5 = scripts[-2], scripts[-1]
    code = re.sub(r"/\*.*?\*/|(?<![:'\"])//[^\n]*", "", main_js, flags=re.S)
    assert "??" not in code and not re.search(r"\?\.(?!\d)", code), "2020 sonrası sözdizimi"
    assert not re.search(r"\{\s*\.\.\.", code), "nesne yayma"
    css = re.sub(r"/\*.*?\*/", "", "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", html, re.S)), flags=re.S)
    for rule in (r"\binset\s*:", r"[^-\w]gap\s*:", r"\bmin\(", r"\bmax\(", r"\bclamp\(", r"aspect-ratio"):
        assert not re.search(rule, css), rule
    es5_code = re.sub(r"/\*.*?\*/", "", es5, flags=re.S)
    assert not re.search(r"=>|`|\b(let|const|class|async)\b", es5_code), "yedek sayfa ES5 değil"
    for i, s in enumerate((main_js, es5)):
        f = tp / f"v{i}.js"
        f.write_text(s, encoding="utf-8")
        assert subprocess.run(["node", "--check", str(f)], capture_output=True).returncode == 0

    # An old browser drops the whole main script; the safety net alone must still show everything
    museum = {
        "museum_title": "Deneme Odası", "demo_note": "TASLAK", "minimap": None,
        "exhibits": [{"id": "a", "title": "Sırlı <Kase>", "order": 1, "anchor": [0, 1, 0], "full_history": "Uzun tarihçe."}],
        "unseen_areas": [{"photo_number": 4, "region_tr": "SOL ÜST", "placed": False}],
    }
    out = node(tp, "eski.js", """
const vm = require('vm'), fs = require('fs');
const els = { loading: {className:'loading'}, loadMsg: {innerHTML:'hazırlanıyor…'}, loadClose: {} };
const body = { style: {}, innerHTML: 'hazırlanıyor…' };
const document = { getElementById: k => els[k] || null, body, documentElement: { style: {} } };
const window = { __OFFLINE_MUSEUM__: %s, location: { pathname: '/' } };
const ctx = vm.createContext({ window, document, setTimeout: () => 0 });
let broke = false;
try { vm.runInContext('var x = 1 ?? ;', ctx); } catch (e) { broke = true; }
vm.runInContext(fs.readFileSync(%s, 'utf8'), ctx);
console.log(JSON.stringify([broke, body.innerHTML]));
""" % (json.dumps(museum), json.dumps(str(tp / "v1.js"))))
    broke, page = json.loads(out)
    assert broke and "hazırlanıyor" not in page and "Sırlı &lt;Kase&gt;" in page and "Uzun tarihçe." in page
    assert LABEL in page and "4. fotoğrafın SOL ÜST bölgesi" in page
    return "2017 sonrası sözdizimi/CSS yok; ana betik çalışmazsa sade sayfa eserleri ve boşlukları gösteriyor"


def check_honesty(tp: Path) -> str:
    import server as srv
    from export_museum_html import refuse_unrequested_demo
    from museum_campus import export_campus_html
    from museum_curator import propose_museum_hotspots, validate_and_enrich_exhibits

    glb = tp / "ODA_TSDF_MESH.glb"
    demo = json.loads(DEMO.read_text(encoding="utf-8"))
    titles = [e["title"] for e in demo["exhibits"]]
    sess = tp / "oturum"
    sess.mkdir()
    assert srv.load_session_exhibits(sess)[0]["exhibits"] == []
    own = {"id": "benim", "title": "Benim Eserim", "anchor": [0, 1, 0]}
    (sess / "museum_exhibits.json").write_text(json.dumps({**demo, "exhibits": [*demo["exhibits"], own]}, ensure_ascii=False), encoding="utf-8")
    kept = srv.load_session_exhibits(sess)[0]
    assert [e["id"] for e in kept["exhibits"]] == ["benim"] and "Topkapı" not in json.dumps(kept["museum_title"], ensure_ascii=False)
    assert len(srv.load_session_exhibits(sess, demo=True)[0]["exhibits"]) == len(titles)
    assert srv.wants_demo("demo=1") and not srv.wants_demo("quality=lite")
    try:
        refuse_unrequested_demo(demo, False)
        raise AssertionError("demo izinsiz aktarıldı")
    except SystemExit:
        refuse_unrequested_demo(demo, True)

    auto = validate_and_enrich_exhibits(propose_museum_hotspots(glb), glb_path=glb)
    txt = json.dumps(auto, ensure_ascii=False)
    assert auto["exhibits"] and not re.search(r"\b(Kuzey|Güney|Doğu|Batı)\b", txt) and "TASLAK" in auto["demo_note"]
    assert all(not e.get("period") and not e.get("material") for e in auto["exhibits"])

    campus = tp / "kampus.html"
    export_campus_html(campus, [{"id": k, "label": k, "glb_path": str(glb), "exhibits_data": {"museum_title": k, "exhibits": []}} for k in ("Oda A", "Oda B")])
    raw = re.search(r"window\.__OFFLINE_CAMPUS__\s*=\s*(\{.*)", campus.read_text(encoding="utf-8"), re.S).group(1)
    links = [p for r in json.JSONDecoder().raw_decode(raw)[0]["rooms"] for p in r["museum"]["portals"]]
    assert links and all(p.get("anchor") is None for p in links), "uydurma kapı konumu"
    return f"gerçek oturumda 0/{len(titles)} örnek eser, {len(auto['exhibits'])} taslak nokta, {len(links)} oda geçişi yalnızca listede"


def check_unseen(tp: Path, room: dict) -> str:
    from export_museum_booklet import export_museum_booklet_html
    from export_museum_html import export_offline_museum_html
    from floorplan_svg import generate_floorplan_svg
    from museum_curator import validate_and_enrich_exhibits
    from portal_cap import build_unseen_portals

    (tp / "visual_gap_cards").mkdir()
    cards = [{"rank": 1, "photo_number": 3, "image_name": "foto_3.jpg", "grid_row": 1, "grid_col": 1, "region_tr": "ORTA", "cell_luma": 20},
             {"rank": 2, "photo_number": 9, "image_name": "yok.jpg", "grid_row": 0, "grid_col": 0, "region_tr": "SOL ÜST", "cell_luma": 90}]
    (tp / "visual_gap_cards" / "gap_cards_report.json").write_text(json.dumps({"cards": cards}), encoding="utf-8")
    out = tp / "unseen_portals.json"
    rep = build_unseen_portals(tp, out_path=out, glb_path=room["glb"], sparse_dir=room["sparse"], floor_to_ceiling_m=2.7)
    a, b = rep["portals"]
    assert rep["heritage_safe"] and all(p["authentic"] is False and p["label_tr"] == LABEL for p in (a, b))
    # photo 3 looks along +x from (0.5, 1.4, 0): the middle cell meets the wall at x = 2.5
    truth = room["to_mesh"](np.array([[2.5, 1.4, 0.0]]))[0]
    err = float(np.linalg.norm(np.array(a["anchor_mesh"]) - truth)) if a["placed"] else 9.0
    assert err < 0.5 and not b["placed"] and b["anchor_mesh"] is None, (err, b)
    # without cameras nothing may be placed
    assert build_unseen_portals(tp, glb_path=room["glb"], sparse_dir=tp / "yok")["placed"] == 0

    data = {"museum_title": "Oda", "exhibits": []}
    m = validate_and_enrich_exhibits(data, glb_path=room["glb"], unseen_data=rep)
    page, book, svg = tp / "oda.html", tp / "kitap.html", tp / "plan.svg"
    r1 = export_offline_museum_html(page, data, glb_path=room["glb"], unseen_json=out)
    export_museum_booklet_html(book, data, glb_path=room["glb"], unseen_json=out)
    r3 = generate_floorplan_svg(room["glb"], svg, unseen=m["unseen_areas"])
    assert (r1["unseen_areas"], r1["unseen_placed"], r3["unseen_total"], r3["unseen_drawn"]) == (2, 1, 2, 1)
    assert r1["splat"] is None and "window.__OFFLINE_SPLAT__ =" not in page.read_text(encoding="utf-8")
    for f in (page, book, svg):
        assert LABEL in f.read_text(encoding="utf-8"), f.name
    btxt = book.read_text(encoding="utf-8")
    assert "SOL ÜST" in btxt and "plana çizilmedi" in btxt

    # one room, one size, never presented as measured
    mm = m["minimap"]
    sizes = {(round(r3["width_m"], 2), round(r3["length_m"], 2)), (round(mm["width_m"], 2), round(mm["depth_m"], 2))}
    assert len(sizes) == 1 and f"{r3['width_m']:.2f} × {r3['length_m']:.2f}" in btxt and "tahmin" in btxt.lower(), sizes
    assert m["scale"]["source"] == "assumed" and "tahmin" in svg.read_text(encoding="utf-8").lower()
    return f"1/2 boşluk {err * 100:.0f} cm hatayla yerinde, yeri bilinmeyen yalnızca listede; SVG=harita=kitapçık {r3['width_m']:.2f}x{r3['length_m']:.2f} m (tahmini)"


def check_splat(tp: Path, room: dict) -> str:
    from export_museum_html import MAX_SPLATS, build_splat_payload, export_offline_museum_html

    pay, rep = build_splat_payload(room["ply"], 100_000, room["rep"], room["glb"], room["sparse"], 2.7)
    assert pay["aligned"] and pay["n"] == 9000, rep
    vj = VIEWER.read_text(encoding="utf-8")
    fn = lambda name: re.search(r"\n  function " + name + r"\(.*?\n  }\n", vj, re.S).group(0)  # noqa: E731
    got = np.array(json.loads(node(tp, "coz.js", fn("b64ToBuffer") + fn("readPackedSplat") + f"""
const sp = {json.dumps(pay)}, rd = readPackedSplat(sp), out = [], o = new Float64Array(10);
for (let i = 0; i < sp.n; i++) {{ rd(i, o); out.push(Array.from(o)); }}
console.log(JSON.stringify(out));""")))
    want = room["to_mesh"](room["pick"])
    d = np.array([np.linalg.norm(want - p, axis=1).min() for p in got[::30, :3]])
    assert np.percentile(d, 95) < 0.02, d.max()
    assert np.allclose(np.linalg.norm(got[:, 6:], axis=1), 1.0, atol=1e-6)
    cam = pay["cam"]
    assert abs(cam["y"] - 1.4) < 0.1 and math.hypot(cam["x"] - want[:, 0].mean(), cam["z"] - want[:, 2].mean()) < 1.2, cam

    # the page carries the whole model; it opens with a part and a quick device takes the rest, a slow one never does
    grow = json.loads(node(tp, "buyu.js", "const SPLAT_FIRST = 100000;" + fn("nextSplatCount") + """
const run = (msPer100k, floor) => { let n = 100000; for (let i = 0; i < 6; i++) n = nextSplatCount(Math.max(floor, msPer100k * n / 1e5), n, 521046); return n; };
console.log(JSON.stringify([run(3, 16.7), run(12, 16.7), run(40, 16.7), nextSplatCount(200, 521046, 521046), nextSplatCount(200, 100000, 521046)]));"""))
    assert grow == [521046, 250000, 100000, 100000, 100000] and MAX_SPLATS >= 521046, grow

    # the page's own loop, standing still: a browser busy for the first half second (seen in Brave) must not freeze the
    # short splat on a quick device; a slow device asks a few times and then rests
    probe = next(ln for ln in vj.splitlines() if "probeFrames--" in ln)
    rest = json.loads(node(tp, "dinlen.js", """
const SPLAT_FIRST = 100000, document = { visibilityState: 'visible' }, keys = new Set(), renderMode = 'splat', glide = null, meshIdxCount = 0, splatChosenByUser = true;
let splatTotal, splatCount, splatDrawn, probeFrames, probeTries, slowFrames, drewSplat, dirty, clock, timers, drawn;
const setTimeout = (f, ms) => timers.push([clock + ms, f]);
function sorted() { splatDrawn = splatCount; slowFrames = []; probeFrames = 18; probeTries = 3; }
function resizeSplat(n) { splatCount = n; setTimeout(sorted, 60); }
""" + fn("nextSplatCount") + fn("watchSplatSpeed") + fn("probeAgain") + """
function run(tries, frameMs) {
  splatTotal = 493949; splatCount = 100000; timers = []; clock = drawn = 0; drewSplat = dirty = false; sorted(); probeTries = tries;
  while (clock < 20000) {
    const ms = drewSplat ? frameMs(clock, splatCount) : 6; clock += ms;
    for (const t of timers.splice(0)) t[0] <= clock ? t[1]() : timers.push(t);
    watchSplatSpeed(ms); drewSplat = false;
""" + probe + """
    if (dirty) { drewSplat = true; dirty = false; drawn++; }
  }
  return [splatCount, drawn];
}
const busyStart = (t) => t < 700 ? 43 : 6;
console.log(JSON.stringify([run(3, busyStart), run(0, busyStart), run(3, () => 6), run(3, (t, n) => 43 * n / 1e5)]));"""))
    assert rest[0][0] == 493949 and rest[1][0] == 100000, rest  # without asking again it stays blurry: the fault itself
    assert rest[2][0] == 493949 and rest[3][0] == 100000 and rest[3][1] <= 4 * 18 + 2, rest

    capped, _ = build_splat_payload(room["ply"], 2000, room["rep"], room["glb"], room["sparse"], 2.7)
    assert capped["n"] == 2000 and len(capped["b64"]) < 2000 * 17 * 4 / 3 + 8

    # the same splat 18 cm off (another reconstruction), and one without a report: shown alone, never overlaid
    bad = json.loads(room["rep"].read_text())
    bad["transform"]["t"][0] += 0.18 * 1.7 * 0.41
    wrong = tp / "baska_report.json"
    wrong.write_text(json.dumps(bad))
    for rp in (wrong, tp / "yok.json"):
        p2, r2 = build_splat_payload(room["ply"], 2000, rp, room["glb"], room["sparse"], 2.7)
        assert not p2["aligned"] and p2["cam"] and r2["reason"] != "ok", r2

    page = tp / "splatli.html"
    r3 = export_offline_museum_html(page, {"museum_title": "Oda", "exhibits": []}, glb_path=room["glb"], splat_ply=room["ply"], splat_report=room["rep"], sparse_dir=room["sparse"], max_splats=2000)
    txt = page.read_text(encoding="utf-8")
    assert r3["splat"]["aligned"] and "__OFFLINE_SPLAT__" in txt and r3["glb_embedded_mb"] > 0
    broken = tp / "bozuk.ply"
    broken.write_bytes(b"ply\n")
    r4 = export_offline_museum_html(page, {"museum_title": "Oda", "exhibits": []}, glb_path=room["glb"], splat_ply=broken)
    assert r4["offline_ready"] and page.is_file()
    return f"ortak konum kanıtlandı (tarayıcı çözümü p95 {np.percentile(d, 95) * 1000:.0f} mm), 18 cm kaymış ve raporsuz splat ayrı gösteriliyor, hızlı cihaz 521 bin parçanın tamamına çıkıyor, yavaş cihaz 100 binde kalıyor"


def run(record, tp: Path) -> None:
    room = make_room(tp)
    for name, fn, args in (
        ("v68_museum_text", check_text, (tp,)),
        ("v68_museum_old_browser", check_viewer, (tp,)),
        ("v68_museum_no_invented_content", check_honesty, (tp,)),
        ("v68_museum_unseen_and_size", check_unseen, (tp, room)),
        ("v68_museum_splat", check_splat, (tp, room)),
    ):
        try:
            record(name, True, fn(*args))
        except Exception as exc:  # one broken part must not hide the others
            record(name, False, f"{type(exc).__name__}: {exc}"[:600].replace("\n", " "))


def main() -> int:
    fails = 0

    def record(name: str, ok: bool, detail: str) -> None:
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        run(record, Path(td))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
