"""Single-File Offline Virtual Museum HTML Exporter (Smartboard / WhatsApp / Zero-Server).

Embeds `museum_viewer.html` + enriched `museum_exhibits.json` (with offline glossary, era timeline,
2D minimap wall outline & optional 3D->2D source photo thumbnails) + an automatically decimated
Smartboard-fast `.glb` (~0.6 MB, ~32K tris, uint16 indices) into ONE standalone `.html` file!

Opens directly in ANY browser on old classroom smartboards, phones, or PCs (~0.9–1.3 MB total)
without installing Python, Termux, USB drivers, or internet access.

`--splat ODA_3DGS_YUP.ply` also embeds the realistic 3DGS view (17 bytes per Gaussian, 600,000 at most: +13 MB).
Mesh and splat are placed in one frame only when that is proven from the COLMAP cameras; otherwise the splat is
shown alone and the pins stay in the side list. The mesh remains the fallback for slow devices.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from floorplan_svg import read_glb_verts_and_colors, scale_source_for  # noqa: E402
from mesh_lod import build_smartboard_lod_glb  # noqa: E402
from metric_scale import (  # noqa: E402
    _read_ply_vertices,
    compute_scale_from_points,
    quat_left_mul_wxyz,
    rotmat_to_quat_wxyz,
)
from museum_curator import (  # noqa: E402
    NearField,
    alignment_gain,
    read_sparse_model,
    recover_mesh_frame,
    validate_and_enrich_exhibits,
)

ROOT = Path(__file__).resolve().parent.parent


MAX_SPLATS = 600_000


def _resolve_lite_glb(glb_path: Path, target_tris: int = 32000) -> tuple[Path, bool]:
    """Use cached sibling `ODA_TSDF_MESH_LITE.glb` or build it automatically for smartboard speed."""
    if glb_path.name.endswith("_LITE.glb") or glb_path.stat().st_size <= 1.15 * 1048576:
        return glb_path, False
    lite_path = glb_path.with_name(glb_path.stem + "_LITE.glb")
    if not lite_path.is_file() or lite_path.stat().st_mtime < glb_path.stat().st_mtime:
        build_smartboard_lod_glb(glb_path, lite_path, target_tris=target_tris)
    return lite_path, True


def _read_gaussians(ply: Path) -> dict[str, np.ndarray]:
    """Finite, visible Gaussians of an INRIA .ply: xyz, log-scale, quat (wxyz), rgb 0..1, alpha."""
    with open(ply, "rb") as f:
        if b"end_header" not in f.read(65536):  # a cut-off download would keep the header reader waiting forever
            raise ValueError(f"3DGS dosyasi eksik veya bozuk: {ply}")
    names, _, arr = _read_ply_vertices(ply)
    ix = {n: i for i, n in enumerate(names)}

    def cols(*keys: str) -> np.ndarray:
        return arr[:, [ix[k] for k in keys]].astype(np.float64)

    alpha = 1.0 / (1.0 + np.exp(-np.clip(cols("opacity")[:, 0], -30.0, 30.0)))
    g = {
        "xyz": cols("x", "y", "z"),
        "lsc": cols("scale_0", "scale_1", "scale_2"),
        "quat": cols("rot_0", "rot_1", "rot_2", "rot_3"),
        "rgb": np.clip(0.5 + 0.28209479177387814 * cols("f_dc_0", "f_dc_1", "f_dc_2"), 0.0, 1.0),
        "alpha": alpha,
    }
    ok = alpha >= 0.05
    for k in ("xyz", "lsc", "quat", "rgb"):
        ok &= np.all(np.isfinite(g[k]), axis=1)
    g = {k: v[ok] for k, v in g.items()}
    if len(g["xyz"]) < 50:
        raise ValueError(f"3DGS dosyasinda gorunur Gaussian yok: {ply}")
    qn = np.linalg.norm(g["quat"], axis=1, keepdims=True)
    g["quat"] = np.where(qn > 1e-9, g["quat"] / np.maximum(qn, 1e-9), [1.0, 0.0, 0.0, 0.0])
    # Stray Gaussians far outside the room would only waste position precision
    lo, hi = np.percentile(g["xyz"], [1, 99], axis=0)
    pad = 1.5 * float((hi - lo).max())
    near = np.all((g["xyz"] > lo - pad) & (g["xyz"] < hi + pad), axis=1)
    return {k: v[near] for k, v in g.items()}


def _apply_similarity(g: dict[str, np.ndarray], k: float, R: np.ndarray, t: np.ndarray) -> None:
    g["xyz"] = k * g["xyz"] @ R.T + t
    g["lsc"] = g["lsc"] + np.log(k)
    g["quat"] = quat_left_mul_wxyz(rotmat_to_quat_wxyz(R), g["quat"]).astype(np.float64)


def _repair_transform(ply: Path, report: Path | None) -> dict | None:
    """COLMAP -> .ply similarity written by `repair_ply.py --target-frame yup --report` for exactly this file."""
    for cand in [report] if report else [ply.with_name("repair_yup_report.json"), ply.with_name(ply.stem + "_report.json")]:
        try:
            rep = json.loads(cand.read_text(encoding="utf-8"))
            tr = rep["transform"]
            out = {"s": float(tr["s"]), "R": np.array(tr["R"], dtype=np.float64), "t": np.array(tr["t"], dtype=np.float64)}
            with open(ply, "rb") as f:
                n_ply = int(re.search(rb"element vertex (\d+)", f.read(4096)).group(1))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if rep.get("target_frame") == "yup" and rep.get("out_gaussians") == n_ply and out["R"].shape == (3, 3) and out["t"].shape == (3,) and out["s"] > 0:
            return out
    return None


def _align_splat_to_mesh(g: dict, tr: dict, frame: dict) -> tuple[bool, dict]:
    """Move the splat into the mesh frame through the COLMAP frame they share.

    `frame` already ties the COLMAP points to the mesh. Here the same points must also sit sharply on the splat,
    so a report or camera set from another reconstruction is caught instead of shifting every pin.
    """
    k = frame["s"] / tr["s"]
    pts = frame["points"][:: max(1, len(frame["points"]) // 20000)]
    q = k * (tr["s"] * pts @ tr["R"].T + tr["t"])
    # Only the space around the points: a few far-away splats used to blow the grid up to 5 cm cells, and with 400,000
    # splats a cell that coarse is full everywhere (right place 0.87, 10 cm off 0.87). Measured on the real corridor
    # with 1.5 cm: right place gain -0.062, twelve wrong places +0.02 or more.
    xyz = k * g["xyz"][g["alpha"] >= 0.3]
    lo, hi = np.percentile(q, [1, 99], axis=0)
    near = np.all((xyz > lo - 0.3) & (xyz < hi + 0.3), axis=1)
    if near.sum() < 200:
        return False, {"mesh_support": frame["support"], "mesh_gain": frame["gain"], "splat_support": 0.0, "splat_gain": 0.0}
    fits = []
    for cell in (0.025, 0.015):  # sparse models need the wider cell, dense ones the finer
        field = NearField(xyz[near], cell=cell)
        s0 = field.fraction(q)
        fits.append((alignment_gain(field, q, s0), s0))
    gain, support = min((f for f in fits if f[1] >= 0.35), default=max(fits, key=lambda f: f[1]))
    ok = bool(frame["proven"] and support >= 0.35 and gain <= -0.015)
    if ok:
        R = frame["R"] @ tr["R"].T
        _apply_similarity(g, k, R, -k * R @ tr["t"] - np.array([0.0, frame["floor_y"], 0.0]))
    return ok, {"mesh_support": frame["support"], "mesh_gain": frame["gain"], "splat_support": round(support, 3), "splat_gain": round(gain, 3)}


def _photo_start_view(centres: np.ndarray, forwards: np.ndarray) -> dict:
    """The real photo position nearest the middle of the walk: a splat looks best from where it was photographed."""
    i = int(np.argmin(np.linalg.norm(centres - np.median(centres, axis=0), axis=1)))
    c, f = centres[i], forwards[i] / np.linalg.norm(forwards[i])
    return {
        "x": round(float(c[0]), 3), "y": round(float(c[1]), 3), "z": round(float(c[2]), 3),
        "yaw": round(float(np.arctan2(f[0], -f[2])), 4), "pitch": round(float(np.arcsin(np.clip(f[1], -0.95, 0.95))), 4),
    }


def _place_splat_alone(g: dict, tr: dict | None, sparse_dir: Path | None, ceiling_m: float) -> dict:
    """No proven link to the mesh: bring the splat to about metre size and start at a real photo's viewpoint."""
    model = read_sparse_model(sparse_dir) if tr is not None else None
    k, pose = 0.0, None
    if model is not None:
        pts, poses = model
        try:
            s_m, _, _ = compute_scale_from_points(pts, np.array([M for M, _ in poses.values()]), floor_to_ceiling_m=ceiling_m)
            k = float(s_m) / tr["s"]
        except Exception:
            k = 0.0
        to_ply = lambda x: tr["s"] * x @ tr["R"].T + tr["t"]  # noqa: E731
        cen = to_ply(np.array([-M[:, :3].T @ M[:, 3] for M, _ in poses.values()]))
        fwd = np.array([M[2, :3] for M, _ in poses.values()]) @ tr["R"].T
        pose = (cen, fwd)
    solid = g["xyz"][g["alpha"] >= 0.5] if (g["alpha"] >= 0.5).sum() > 50 else g["xyz"]
    if not np.isfinite(k) or k <= 0:
        lo, hi = np.percentile(solid[:, 1], [3, 97])
        k = ceiling_m / max(1e-6, float(hi - lo))
    if pose is None:
        lo, hi = np.percentile(solid[:, 1], [3, 97])
        pose = (np.array([[np.median(solid[:, 0]), lo + 0.52 * (hi - lo), np.median(solid[:, 2])]]), np.array([[0.0, -0.05, -1.0]]))
    _apply_similarity(g, k, np.eye(3), np.zeros(3))
    return _photo_start_view(k * pose[0], pose[1])


def pack_splat(g: dict[str, np.ndarray], max_gaussians: int) -> dict:
    """17 bytes per Gaussian, most visible first: u32 rotation (smallest three), RGBA, 3 x u16 xyz, 3 x u8 log-scale."""
    # Opacity x disk area first, so a short prefix still shows closed walls. It is only a quick start: on a patterned
    # room 100k of 521k gave 22.2 dB, 300k 27.1 dB and all of them 30.5 dB, so the page carries the whole model.
    area = np.sort(g["lsc"], axis=1)[:, 1:].sum(axis=1)
    order = np.argsort(-(np.log(g["alpha"]) + np.minimum(area, np.percentile(area, 98))), kind="stable")
    if max_gaussians > 0:
        order = order[:max_gaussians]
    xyz, q, n = g["xyz"][order], g["quat"][order], len(order)

    big = np.argmax(np.abs(q), axis=1)
    q = q * np.where(q[np.arange(n), big] < 0, -1.0, 1.0)[:, None]
    rest = np.array([[k for k in range(4) if k != b] for b in range(4)])[big]
    small = np.clip(np.round(np.take_along_axis(q, rest, axis=1) * np.sqrt(2.0) * 511.0) + 511, 0, 1022).astype(np.uint32)
    rot = (big.astype(np.uint32) << 30) | (small[:, 0] << 20) | (small[:, 1] << 10) | small[:, 2]

    lo = xyz.min(axis=0)
    ext = np.maximum(xyz.max(axis=0) - lo, 1e-6)
    pos = np.round((xyz - lo) / ext * 65535.0).astype(np.uint16)
    lsc = np.maximum(g["lsc"][order], np.log(5e-4))
    smin, smax = float(lsc.min()), float(max(lsc.max(), lsc.min() + 1e-3))
    sc = np.round((lsc - smin) / (smax - smin) * 255.0).astype(np.uint8)
    rgba = np.round(np.column_stack([g["rgb"][order], g["alpha"][order]]) * 255.0).astype(np.uint8)
    raw = rot.astype("<u4").tobytes() + rgba.tobytes() + pos.astype("<u2").tobytes() + sc.tobytes()
    return {
        "v": 1, "n": n, "min": [round(float(v), 5) for v in lo], "ext": [round(float(v), 5) for v in ext],
        "smin": round(smin, 5), "smax": round(smax, 5), "b64": base64.b64encode(raw).decode("ascii"),
    }


def build_splat_payload(
    ply: Path,
    max_gaussians: int = MAX_SPLATS,
    report: Path | None = None,
    glb_path: Path | None = None,
    sparse_dir: Path | None = None,
    floor_to_ceiling_m: float = 2.70,
) -> tuple[dict, dict]:
    """Viewer payload + report. `aligned` is True only when splat and mesh provably share one position."""
    g = _read_gaussians(ply)
    n_in = len(g["xyz"])
    tr = _repair_transform(ply, report)
    frame = None
    if tr is not None and glb_path is not None and glb_path.is_file():
        verts, _ = read_glb_verts_and_colors(glb_path)
        frame = recover_mesh_frame(verts, sparse_dir, floor_to_ceiling_m)
    aligned, check = _align_splat_to_mesh(g, tr, frame) if frame is not None else (False, {})
    if aligned:
        mats = [M for M, _ in frame["poses"].values()]
        cen = np.array([frame["s"] * frame["R"] @ (-M[:, :3].T @ M[:, 3]) for M in mats]) - [0.0, frame["floor_y"], 0.0]
        cam = _photo_start_view(cen, np.array([frame["R"] @ M[2, :3] for M in mats]))
    else:
        cam = _place_splat_alone(g, tr, sparse_dir, floor_to_ceiling_m)
    payload = {**pack_splat(g, max_gaussians), "aligned": aligned, "cam": cam}
    if aligned:
        why = "ok"
    elif tr is None:
        why = "repair_ply.py --target-frame yup --report ciktisi yok veya bu .ply ile uyusmuyor"
    elif frame is None:
        why = "mesh (.glb) veya sparse klasoru yok"
    else:
        why = "ortak konum mesh ile dogrulanamadi"
    return payload, {
        "gaussians_in": n_in, "gaussians": payload["n"], "aligned": aligned, "reason": why, **check,
        "mb": round(len(payload["b64"]) / 1048576, 2),
    }


def load_unseen_json(explicit: Path | None, glb_path: Path | None) -> object:
    """portal_cap.py output: the given file, else `unseen_portals.json` next to the mesh."""
    cand = explicit or (glb_path.with_name("unseen_portals.json") if glb_path is not None else None)
    if cand is None or not cand.is_file():
        return None
    try:
        return json.loads(cand.read_text(encoding="utf-8"))
    except ValueError:
        return None


def refuse_unrequested_demo(data: dict, demo_ok: bool) -> None:
    """CLI guard: the bundled Topkapı sample must never be exported as a real room by accident."""
    if data.get("demo_template") and not demo_ok:
        raise SystemExit("Bu dosya ornek (demo) eser verisi. Gercek odaya eklenmez; bilerek istiyorsan --demo ver.")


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
    splat_ply: Path | None = None,
    max_splats: int = MAX_SPLATS,
    splat_report: Path | None = None,
    unseen_json: Path | None = None,
) -> dict:
    tpl_path = viewer_template or (ROOT / "pc_alici" / "museum_viewer.html")
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Şablon bulunamadı: {tpl_path}")

    # Auto-detect sibling COLMAP sparse/0, images/, and metric ceiling height next to GLB
    frame_sparse = sparse_dir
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
        if frame_sparse is None and (pdir / "sparse" / "0").is_dir():
            frame_sparse = pdir / "sparse" / "0"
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
        scale_source=scale_source_for(real_h),
        unseen_data=load_unseen_json(unseen_json, glb_path),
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

    # A broken splat must not cost the visitor the whole museum: the mesh page is still written
    splat_js, splat_rep = "", None
    if splat_ply is not None:
        try:
            payload, splat_rep = build_splat_payload(splat_ply, max_splats, splat_report, glb_path, frame_sparse, real_h)
            splat_js = f"window.__OFFLINE_SPLAT__={json.dumps(payload)};"
        except Exception as exc:
            splat_rep = {"gaussians": 0, "aligned": False, "reason": f"3DGS gomulemedi: {exc}"}

    inject = (
        "<script>"
        f"window.__OFFLINE_MUSEUM__={ex_json};"
        f"window.__OFFLINE_GLB_B64__={json.dumps(glb_b64)};"
        f"{splat_js}"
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
        "unseen_areas": enriched["audit"]["unseen_count"],
        "unseen_placed": enriched["audit"]["unseen_placed"],
        "splat": splat_rep,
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
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0, help="Girilen tavan yuksekligi; 0 = bilinmiyor (2.70 kabul edilir)")
    ap.add_argument("--splat", type=Path, default=None, help="Y-up 3DGS .ply (ODA_3DGS_YUP.ply)")
    ap.add_argument("--max-splats", type=int, default=MAX_SPLATS)
    ap.add_argument("--splat-report", type=Path, default=None, help="Ayni .ply icin repair_ply.py --report ciktisi (varsayilan: yanindaki repair_yup_report.json)")
    ap.add_argument("--sparse", type=Path, default=None, help="Mesh'in uretildigi COLMAP sparse klasoru")
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--unseen", type=Path, default=None, help="portal_cap.py ciktisi (varsayilan: .glb yanindaki unseen_portals.json)")
    ap.add_argument("--demo", action="store_true", help="Ornek (demo) eser verisini bilerek kullan")
    args = ap.parse_args()
    data = json.loads(args.exhibits.read_text(encoding="utf-8"))
    refuse_unrequested_demo(data, args.demo)
    rep = export_offline_museum_html(
        args.out,
        data,
        glb_path=args.glb,
        max_embed_glb_mb=args.max_glb_mb,
        smartboard_lite=not args.full_mesh,
        target_tris=args.target_tris,
        include_thumbs=not args.no_thumbs,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
        sparse_dir=args.sparse,
        images_dir=args.images,
        splat_ply=args.splat,
        max_splats=args.max_splats,
        splat_report=args.splat_report,
        unseen_json=args.unseen,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
