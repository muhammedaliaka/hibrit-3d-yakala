"""3D Capture Completeness & Deficit Analysis Architecture (COLMAP + 3DGS .ply).

Quantitatively audits a reconstructed 3D scene to diagnose:
  1. 360° azimuthal coverage (12 x 30° sectors) -> blind spots & weak walls
  2. Vertical elevation coverage (floor / eye-level / ceiling)
  3. Camera trajectory health: loop closure, parallax baseline, dropped/unregistered frames
  4. 3DGS .ply Gaussian quality audit: dead/ghost floaters, bloated/blurry clouds, anisotropic spikes
  5. Concrete, prioritized reshoot / optimization recommendations (in plain Turkish)

Outputs:
  - completeness_report.json
  - EKSIKLIK_ANALIZ_RAPORU.html (interactive SVG radar + top-down camera map + action list)
"""

from __future__ import annotations

import argparse
import html as _html
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc


def read_ply_fast(ply_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Vectorized reader for binary_little_endian 3DGS .ply (no slow Python loops!)."""
    with open(ply_path, "rb") as f:
        # Ensure sparse points exist before computing elevation/sector bounds
        hdr_bytes = b""
        while not hdr_bytes.rstrip(b"\r\n").endswith(b"end_header"):
            line = f.readline()
            if not line:
                raise ValueError("Invalid PLY: missing end_header")
            hdr_bytes += line
        hdr = hdr_bytes.decode("ascii")
        props = [l.split()[-1] for l in hdr.splitlines() if l.startswith("property float ")]
        verts = int([l for l in hdr.splitlines() if l.startswith("element vertex ")][0].split()[-1])
        raw = np.fromfile(f, dtype=np.float32, count=verts * len(props))
        if raw.size != verts * len(props):
            raise ValueError(f"PLY boyutu uyusmuyor: {raw.size} != {verts * len(props)}")
        data = raw.reshape(verts, len(props))
    idx = {name: i for i, name in enumerate(props)}
    xyz = data[:, [idx["x"], idx["y"], idx["z"]]]
    opac_logit = data[:, idx["opacity"]]
    scales_log = data[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]]
    return xyz, opac_logit, scales_log, props


def analyze_session(recon_dir: Path) -> dict:
    sparse = recon_dir / "sparse" / "0"
    if not ((sparse / "cameras.bin").exists() or (sparse / "cameras.txt").exists()):
        sparse = recon_dir / "sparse"
    rec = pc.Reconstruction(str(sparse))
    session_dir = recon_dir.parent
    manifest_p = session_dir / "session_manifest.json"
    report_p = recon_dir / "report.json"
    gs_rep_p = recon_dir / "3dgs_report.json"
    ply_p = next(
        (recon_dir / nm for nm in ("ODA_3DGS_METRIK.ply", "ODA_3DGS_TEMIZ.ply", "ODA_3DGS_MODELI.ply") if (recon_dir / nm).is_file()),
        recon_dir / "ODA_3DGS_MODELI.ply",
    )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    colmap_rep = json.loads(report_p.read_text(encoding="utf-8")) if report_p.exists() else {}
    img_dir = recon_dir / "images"
    all_imgs = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if img_dir.exists() else []

    # 1) Camera poses & trajectory health
    reg_ids = sorted(rec.reg_image_ids())
    reg_names = []
    centers = []
    forwards = []
    ups = []
    for iid in reg_ids:
        im = rec.image(iid)
        reg_names.append(im.name)
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R = cfw.matrix()[:3, :3]
        t = cfw.matrix()[:3, 3]
        c = -(R.T @ t)
        centers.append(c)
        forwards.append(R.T @ np.array([0.0, 0.0, 1.0]))
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))
    centers = np.array(centers, dtype=np.float64)
    forwards = np.array(forwards, dtype=np.float64)
    up_vec = np.mean(ups, axis=0)
    up_vec /= np.linalg.norm(up_vec) + 1e-12

    # Build horizontal orthonormal basis (u, v) perpendicular to camera up_vec
    ref = np.array([1.0, 0.0, 0.0]) if abs(up_vec[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    u_ax = np.cross(up_vec, ref)
    u_ax /= np.linalg.norm(u_ax) + 1e-12
    v_ax = np.cross(up_vec, u_ax)

    cam_origin = np.median(centers, axis=0)
    cam_spread = float(np.linalg.norm(centers - cam_origin, axis=1).max()) if len(centers) else 0.0
    step_dists = np.linalg.norm(np.diff(centers, axis=0), axis=1) if len(centers) > 1 else np.array([0.0])
    loop_gap = float(np.linalg.norm(centers[-1] - centers[0])) if len(centers) > 1 else 0.0
    loop_ratio = loop_gap / max(cam_spread, 1e-6)

    # Dropped / unregistered frames + brightness diagnostics (flags dark/blown shots!)
    dropped_names = sorted(set(all_imgs) - set(reg_names))
    img_sharpness = {}
    dark_frames = []
    bright_frames = []
    for nm in all_imgs:
        g = cv2.imread(str(img_dir / nm), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            img_sharpness[nm] = round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)
            ml = float(g.mean())
            if ml < 55.0:
                dark_frames.append(nm)
            elif ml > 225.0:
                bright_frames.append(nm)
    sharp_vals = np.array(list(img_sharpness.values())) if img_sharpness else np.array([0.0])
    blurry_frames = [nm for nm, sv in img_sharpness.items() if sv < 10.0]

    # Viewing angle coverage (where cameras actually POINTED!)
    cam_az = np.degrees(np.arctan2(forwards @ v_ax, forwards @ u_ax)) % 360.0
    cam_el = np.degrees(np.arcsin(np.clip(forwards @ up_vec, -1.0, 1.0)))
    cam_sector_counts = [int(np.sum((cam_az >= i * 30) & (cam_az < (i + 1) * 30))) for i in range(12)]

    # 2) Sparse 3D point cloud distribution
    if len(rec.points3D) == 0 or len(centers) == 0:
        raise RuntimeError(f"Bos COLMAP modeli: {len(centers)} kamera, {len(rec.points3D)} 3D nokta")
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    errs = np.array([p.error for p in rec.points3D.values()], dtype=np.float64)
    dp = pts - cam_origin
    pt_u, pt_v, pt_h = dp @ u_ax, dp @ v_ax, dp @ up_vec
    pt_dist = np.linalg.norm(dp, axis=1) + 1e-9
    pt_az = np.degrees(np.arctan2(pt_v, pt_u)) % 360.0
    pt_el = np.degrees(np.arcsin(np.clip(pt_h / pt_dist, -1.0, 1.0)))
    pt_sector_counts = [int(np.sum((pt_az >= i * 30) & (pt_az < (i + 1) * 30))) for i in range(12)]

    floor_cnt = int(np.sum(pt_el < -20))
    wall_cnt = int(np.sum((pt_el >= -20) & (pt_el <= 20)))
    ceil_cnt = int(np.sum(pt_el > 20))

    # Median sparse density -> sectors < 40% of median are weak, < 15% are blind!
    med_pt_sec = max(1.0, float(np.median(pt_sector_counts)))
    sectors = []
    blind_sectors = []
    weak_sectors = []
    for i in range(12):
        ratio = pt_sector_counts[i] / med_pt_sec
        status = "blind" if ratio < 0.18 or pt_sector_counts[i] < 60 else ("weak" if ratio < 0.50 else "strong")
        if status == "blind":
            blind_sectors.append(f"{i*30}–{(i+1)*30}°")
        elif status == "weak":
            weak_sectors.append(f"{i*30}–{(i+1)*30}°")
        sectors.append({
            "deg_start": i * 30,
            "deg_end": (i + 1) * 30,
            "sparse_pts": pt_sector_counts[i],
            "cam_views": cam_sector_counts[i],
            "status": status,
        })

    # 3) 3DGS .ply deep health audit
    ply_audit = None
    if ply_p.exists():
        g_xyz, g_op_logit, g_sc_log, props = read_ply_fast(ply_p)
        fin = np.all(np.isfinite(g_xyz), axis=1) & np.isfinite(g_op_logit) & np.all(np.isfinite(g_sc_log), axis=1)
        nan_count = int(len(fin) - fin.sum())
        g_xyz, g_op_logit, g_sc_log = g_xyz[fin], g_op_logit[fin], g_sc_log[fin]
        g_op = 1.0 / (1.0 + np.exp(-np.clip(g_op_logit, -30, 30)))
        g_sc = np.exp(np.clip(g_sc_log, -20, 10))
        g_max_sc = g_sc.max(axis=1)
        # needle = long in ONE direction; a thin flat wall disk (two long axes) is healthy
        aniso = g_max_sc / (np.median(g_sc, axis=1) + 1e-12)

        # Ghost/dead floaters (nearly invisible, pure bloat!)
        ghost_02 = int(np.sum(g_op < 0.02))
        ghost_05 = int(np.sum(g_op < 0.05))
        solid_50 = int(np.sum(g_op >= 0.50))
        # Huge cloudy blobs (top 0.5% > 15x median scale)
        med_sc = float(np.median(g_max_sc))
        bloated = int(np.sum(g_max_sc > med_sc * 12.0))
        needle = int(np.sum(aniso > 25.0))

        # 3DGS density by 360° sector
        gd = g_xyz.astype(np.float64) - cam_origin
        gaz = np.degrees(np.arctan2(gd @ v_ax, gd @ u_ax)) % 360.0
        for i in range(12):
            sectors[i]["gaussians"] = int(np.sum((gaz >= i * 30) & (gaz < (i + 1) * 30)))
            sectors[i]["solid_gaussians"] = int(np.sum((gaz >= i * 30) & (gaz < (i + 1) * 30) & (g_op >= 0.25)))

        bytes_per_g = len(props) * 4
        est_save_mb = round((ghost_05 * bytes_per_g) / 1048576, 2)
        ply_audit = {
            "file": ply_p.name,
            "size_mb": round(ply_p.stat().st_size / 1048576, 2),
            "total_gaussians": int(len(g_op)),
            "ghost_opacity_lt_0_02": ghost_02,
            "ghost_opacity_lt_0_05": ghost_05,
            "ghost_pct_lt_0_05": round(100.0 * ghost_05 / max(1, len(g_op)), 1),
            "solid_opacity_ge_0_50": solid_50,
            "solid_pct": round(100.0 * solid_50 / max(1, len(g_op)), 1),
            "median_opacity": round(float(np.median(g_op)), 3),
            "median_scale": round(med_sc, 5),
            "bloated_clouds_gt_12x": bloated,
            "needle_spikes_aniso_gt_25": needle,
            "nan_or_inf_dropped": nan_count,
            "est_mb_saved_if_pruned_lt_0_05": est_save_mb,
        }

    # 4) Logical score (0-100) + concrete Turkish recommendations
    cov_score = 100.0 * (12 - len(blind_sectors) - 0.45 * len(weak_sectors)) / 12.0
    reg_score = 100.0 * len(reg_names) / max(1, len(all_imgs))
    elev_score = 100.0 * ((1 if floor_cnt > 120 else floor_cnt / 120) + (1 if wall_cnt > 1000 else wall_cnt / 1000) + (1 if ceil_cnt > 120 else ceil_cnt / 120)) / 3.0
    reproj_mean = float(errs.mean())
    geom_score = max(0.0, min(100.0, 100.0 - (reproj_mean - 0.5) * 35.0))
    total_score = round(0.35 * cov_score + 0.25 * reg_score + 0.20 * elev_score + 0.20 * geom_score, 1)

    def _clock_pair(deg_s: int) -> str:
        # Maps 0..360 deg sector to intuitive clock direction (12=forward/0, 3=right/90, 6=back/180, 9=left/270)
        h1 = (int(round(deg_s / 30.0)) % 12) or 12
        h2 = (int(round((deg_s + 30) / 30.0)) % 12) or 12
        return f"saat {h1}-{h2}"

    actions = []
    next_shot_guide = []
    if blind_sectors:
        clocks = ", ".join(_clock_pair(s["deg_start"]) for s in sectors if s["status"] == "blind")
        est_n = len(blind_sectors) * 4
        actions.append({
            "priority": "YÜKSEK",
            "title": f"Kör noktalar ({clocks}): {', '.join(blind_sectors)}",
            "detail": f"Bu yönlerde 3D nokta sayısı çok düşük; modelde boşluk/sis/kararma oluşur. Telefonu {clocks} yönüne çevirip 0.6x ile toplam ~{est_n} çapraz fotoğraf ekle.",
        })
        next_shot_guide.append({"direction": clocks, "sectors": blind_sectors, "recommended_photos": est_n, "tip": "0.6x geniş açı, düz bakma; köşe/kapı/priz kadraja girsin."})
    if weak_sectors:
        clocks_w = ", ".join(_clock_pair(s["deg_start"]) for s in sectors if s["status"] == "weak")
        est_w = len(weak_sectors) * 2
        actions.append({
            "priority": "ORTA",
            "title": f"Zayıf kapsanan yönler ({clocks_w}): {', '.join(weak_sectors)}",
            "detail": f"Mevcut açılar kısmen görüyor ama kenar keskinliği düşük. {clocks_w} yönünden 2'şer ara kare (~{est_w} foto) eklemek duvar dokularını netleştirir.",
        })
        next_shot_guide.append({"direction": clocks_w, "sectors": weak_sectors, "recommended_photos": est_w, "tip": "Önceki komşu kareyle en az %50 ortak açı bırak."})
    if dark_frames:
        actions.append({
            "priority": "YÜKSEK" if len(dark_frames) >= 4 else "ORTA",
            "title": f"{len(dark_frames)} karanlık/loş kare tespit edildi",
            "detail": f"Örnek: {', '.join(dark_frames[:5])}. Bu bölgeler 3DGS'te karanlık/gürültülü görünür; ışığı açıp kilitli pozlamayla (🔒) yeniden çek.",
        })
        next_shot_guide.append({"direction": "Karanlık bölgeler", "sectors": [], "recommended_photos": len(dark_frames), "tip": "Işığı aç, AE/AWB kilidini (🔒) ortalama aydınlıkta kur."})
    if bright_frames:
        actions.append({
            "priority": "ORTA",
            "title": f"{len(bright_frames)} aşırı parlak/patlamış kare tespit edildi",
            "detail": f"Örnek: {', '.join(bright_frames[:5])}. Pencere/LED yansımasına hafif çapraz açıdan yaklaş.",
        })
    if ceil_cnt < 250:
        actions.append({
            "priority": "ORTA",
            "title": f"Tavan verisi az ({ceil_cnt} nokta)",
            "detail": "Yukarı +35° eğimle 1 tam yavaş tur eklersen tavan ve üst köşeler kapanır.",
        })
    if floor_cnt < 250:
        actions.append({
            "priority": "ORTA",
            "title": f"Zemin verisi az ({floor_cnt} nokta)",
            "detail": "Aşağı -30° eğimle 1 yavaş tur eklersen zemin ve masa ayakları keskinleşir.",
        })
    if len(dropped_names) > 0:
        actions.append({
            "priority": "DÜŞÜK",
            "title": f"{len(dropped_names)} kare hizalanamadı ({', '.join(dropped_names[:6])})",
            "detail": "Bu kareler çoğunlukla hızlı dönüş / düşük doku kaynaklı. Bir sonraki çekimde hızı <35°/s altında tut.",
        })
    if ply_audit and ply_audit["ghost_pct_lt_0_05"] > 10.0:
        actions.append({
            "priority": "OPTİMİZASYON",
            "title": f"Hayalet Gaussian temizliği (~{ply_audit['est_mb_saved_if_pruned_lt_0_05']} MB kazanç!)",
            "detail": f"Modelin %{ply_audit['ghost_pct_lt_0_05']}'i görünmez (opacity<0.05) bloat. Prune edilirse dosya küçülür ve SuperSplat/telefonda çok daha akıcı döner.",
        })
    if loop_ratio > 0.45:
        actions.append({
            "priority": "ORTA",
            "title": f"Döngü kapanışı açık (boşluk oranı: {loop_ratio:.2f})",
            "detail": "Başlangıç ve bitiş kareleri birbirinden uzak kalmış. Çekimi bitirirken başladığın noktaya 2–3 sn geri dönmek kaymayı azaltır.",
        })

    # Filter stale videos from unrelated earlier sessions (>6 h apart from cluster photos!)
    import datetime as _dt
    def _parse_iso(ts_s):
        if not ts_s:
            return None
        try:
            return _dt.datetime.fromisoformat(str(ts_s).replace("Z", "+00:00")).timestamp()
        except Exception:
            return None
    raw_vids = list(manifest.get("videos") or [])
    p_times = [t for t in (_parse_iso(ph.get("ts")) for cl in (manifest.get("clusters") or []) for ph in (cl.get("photos") or [])) if t is not None]
    if p_times:
        p_min, p_max = min(p_times), max(p_times)
        fresh_vids = [vm for vm in raw_vids if (_parse_iso(vm.get("ts")) is None) or (p_min - 21600 <= _parse_iso(vm.get("ts")) <= p_max + 21600)]
    else:
        fresh_vids = raw_vids
    vid_meta = (fresh_vids or [{}])[0]
    if (vid_meta.get("maxSpeedDegS") or 0) > 100:
        actions.append({
            "priority": "YÜKSEK",
            "title": f"Videoda aşırı hızlı dönüş tespit edildi ({vid_meta.get('maxSpeedDegS')}°/s)",
            "detail": f"{len(blurry_frames)} karede düşük keskinlik (<10.0) oluştu; yavaş dönüş + kilitli odak/ışık ile keskinlik 2× artar.",
        })

    # Top-down coords for HTML map (normalized)
    cam_2d = np.stack([centers @ u_ax, centers @ v_ax], axis=1) - np.array([cam_origin @ u_ax, cam_origin @ v_ax])
    cam_2d_list = [[round(float(x), 4), round(float(y), 4)] for x, y in cam_2d]
    # Subsample sparse points for clean SVG overlay (max 1500 pts)
    step = max(1, len(pt_u) // 1500)
    pts_2d_list = [[round(float(pt_u[i]), 4), round(float(pt_v[i]), 4)] for i in range(0, len(pt_u), step)]

    report = {
        "session_id": session_dir.name,
        "overall_score": total_score,
        "subscores": {
            "coverage_360": round(cov_score, 1),
            "frame_registration": round(reg_score, 1),
            "vertical_elevation": round(elev_score, 1),
            "geometry_reproj": round(geom_score, 1),
        },
        "camera_stats": {
            "total_keyframes": len(all_imgs),
            "registered_frames": len(reg_names),
            "dropped_frames": dropped_names,
            "blurry_frames_lt_10": len(blurry_frames),
            "dark_frames_count": len(dark_frames),
            "bright_frames_count": len(bright_frames),
            "median_sharpness": round(float(np.median(sharp_vals)), 1),
            "max_video_gyro_deg_s": vid_meta.get("maxSpeedDegS"),
            "cam_spread_units": round(cam_spread, 3),
            "median_step_units": round(float(np.median(step_dists)), 4),
            "loop_gap_ratio": round(loop_ratio, 3),
            "mean_reproj_px": round(reproj_mean, 4),
            "median_reproj_px": round(float(np.median(errs)), 4),
            "p95_reproj_px": round(float(np.percentile(errs, 95)), 4),
        },
        "vertical_bands": {
            "floor_lt_m20_deg": floor_cnt,
            "walls_m20_to_p20_deg": wall_cnt,
            "ceiling_gt_p20_deg": ceil_cnt,
        },
        "blind_sectors": blind_sectors,
        "weak_sectors": weak_sectors,
        "sectors_12": sectors,
        "ply_audit": ply_audit,
        "next_shot_guide": next_shot_guide,
        "ideal_extra_photos_needed": int(sum(x["recommended_photos"] for x in next_shot_guide)),
        "actions": actions,
        "_viz": {"cams_2d": cam_2d_list, "pts_2d": pts_2d_list},
    }

    (recon_dir / "completeness_report.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "_viz"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_html_report(report, recon_dir / "EKSIKLIK_ANALIZ_RAPORU.html")
    return report


def write_html_report(rep: dict, out_html: Path) -> None:
    secs = rep["sectors_12"]
    max_s = max(1, max(s["sparse_pts"] for s in secs))
    cx, cy, R = 170, 170, 128

    wedges = []
    for s in secs:
        a0 = math.radians(s["deg_start"] - 90)
        a1 = math.radians(s["deg_end"] - 90)
        r = 22 + (R - 22) * (s["sparse_pts"] / max_s)
        x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
        col = "#10b981" if s["status"] == "strong" else "#f59e0b" if s["status"] == "weak" else "#ef4444"
        wedges.append(
            f'<path d="M{cx},{cy} L{x0:.1f},{y0:.1f} A{r:.1f},{r:.1f} 0 0,1 {x1:.1f},{y1:.1f} Z" '
            f'fill="{col}" fill-opacity="0.72" stroke="#070a10" stroke-width="1.5">'
            f'<title>{s["deg_start"]}-{s["deg_end"]}°: {s["sparse_pts"]} nokta, {s.get("gaussians",0):,} Gaussian ({s["status"]})</title></path>'
        )
        lx, ly = cx + (R + 18) * math.cos((a0 + a1) / 2), cy + (R + 18) * math.sin((a0 + a1) / 2)
        wedges.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#94a3b8" font-size="10" text-anchor="middle" dominant-baseline="middle">{s["deg_start"]}°</text>')

    # Top-down map
    pts2 = np.array(rep["_viz"]["pts_2d"])
    cams2 = np.array(rep["_viz"]["cams_2d"])
    all2 = np.vstack([pts2, cams2])
    span = max(float(np.percentile(np.abs(all2), 95)), 0.5)
    def mp(x, y):
        return 170 + (x / span) * 130, 170 - (y / span) * 130
    pt_dots = "".join(f'<circle cx="{mp(x,y)[0]:.1f}" cy="{mp(x,y)[1]:.1f}" r="1.4" fill="#64748b" opacity="0.6"/>' for x, y in pts2)
    cam_path = " ".join(f"{mp(x,y)[0]:.1f},{mp(x,y)[1]:.1f}" for x, y in cams2)
    cam_dots = "".join(f'<circle cx="{mp(x,y)[0]:.1f}" cy="{mp(x,y)[1]:.1f}" r="2.8" fill="#22d3ee"/>' for x, y in cams2)

    pa = rep["ply_audit"] or {}
    vb = rep["vertical_bands"]
    cs = rep["camera_stats"]
    sb = rep["subscores"]
    act_html = "".join(
        f'<div class="act act-{_html.escape(a["priority"].lower())}"><div class="act-h"><span>{_html.escape(a["priority"])}</span><b>{_html.escape(a["title"])}</b></div><p>{_html.escape(a["detail"])}</p></div>'
        for a in rep["actions"]
    ) or '<div class="act act-ok"><b>✅ Büyük eksiklik bulunmadı!</b></div>'

    ply_block = ""
    if pa:
        ply_block = f"""
        <div class="card">
          <h3>3DGS .ply Sağlığı ({_html.escape(str(pa['file']))} • {pa['size_mb']} MB)</h3>
          <div class="kpi-row">
            <div class="kpi"><b>{pa['total_gaussians']:,}</b><span>Toplam Gaussian</span></div>
            <div class="kpi"><b style="color:#f59e0b">%{pa['ghost_pct_lt_0_05']}</b><span>Hayalet (&lt;0.05)</span></div>
            <div class="kpi"><b style="color:#10b981">%{pa['solid_pct']}</b><span>Katı (&ge;0.50)</span></div>
            <div class="kpi"><b>~{pa['est_mb_saved_if_pruned_lt_0_05']} MB</b><span>Silinebilir bloat</span></div>
          </div>
          <div class="meta">Medyan opaklık: <b>{pa['median_opacity']}</b> • Şişmiş bulut: <b>{pa['bloated_clouds_gt_12x']:,}</b> • İğne/sivri: <b>{pa['needle_spikes_aniso_gt_25']:,}</b></div>
        </div>"""

    html = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>3D Eksiklik Analizi — {_html.escape(str(rep['session_id']))}</title>
<style>
  body{{margin:0;font-family:system-ui,sans-serif;background:#070a10;color:#e2e8f0;padding:22px;}}
  .wrap{{max-width:980px;margin:0 auto;}}
  h1{{margin:0 0 6px;font-size:22px;color:#e6fbff;}}
  .sub{{color:#94a3b8;font-size:13px;margin-bottom:18px;}}
  .score-box{{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:16px;}}
  .score-main{{background:linear-gradient(135deg,#0c2233,#0a1929);border:1px solid #22d3ee;border-radius:16px;padding:16px 22px;min-width:170px;text-align:center;}}
  .score-main .big{{font-size:40px;font-weight:900;color:#22d3ee;line-height:1;}}
  .card{{background:#0e1524;border:1px solid #1e2d45;border-radius:14px;padding:16px;margin-bottom:14px;flex:1;min-width:260px;}}
  .grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;}}
  h3{{margin:0 0 12px;font-size:14.5px;color:#a5f3fc;}}
  .kpi-row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;}}
  .kpi{{background:#080d17;border:1px solid #1e2d45;border-radius:10px;padding:10px;text-align:center;}}
  .kpi b{{display:block;font-size:19px;color:#e2e8f0;}}
  .kpi span{{font-size:11px;color:#94a3b8;}}
  .meta{{margin-top:10px;font-size:12px;color:#94a3b8;}}
  .act{{border-left:4px solid #38bdf8;background:#09101c;padding:10px 12px;border-radius:8px;margin-bottom:8px;}}
  .act-yüksek{{border-color:#ef4444;}} .act-orta{{border-color:#f59e0b;}} .act-optimizasyon{{border-color:#a855f7;}} .act-düşük{{border-color:#38bdf8;}}
  .act-h{{display:flex;gap:8px;align-items:center;font-size:13px;}}
  .act-h span{{font-size:10px;font-weight:800;padding:2px 6px;border-radius:999px;background:#1e293b;color:#cbd5e1;}}
  .act p{{margin:4px 0 0;font-size:12px;color:#94a3b8;line-height:1.45;}}
  svg{{display:block;margin:0 auto;max-width:100%;}}
</style></head><body><div class="wrap">
<h1>3D Tarama Eksiklik & Kalite Analizi</h1>
<div class="sub">Oturum: {_html.escape(str(rep['session_id']))} • Kayıt: {cs['registered_frames']}/{cs['total_keyframes']} kare • Hata: {cs['mean_reproj_px']} px (medyan {cs['median_reproj_px']} px)</div>
<div class="score-box">
  <div class="score-main"><div class="big">{rep['overall_score']}</div><div style="font-size:12px;color:#94a3b8;margin-top:4px;">/ 100 Genel Skor</div></div>
  <div class="card"><div class="kpi-row">
    <div class="kpi"><b>{sb['coverage_360']}</b><span>360° Kapsama</span></div>
    <div class="kpi"><b>{sb['frame_registration']}</b><span>Kare Hizalama</span></div>
    <div class="kpi"><b>{sb['vertical_elevation']}</b><span>Zemin/Tavan</span></div>
    <div class="kpi"><b>{sb['geometry_reproj']}</b><span>Geometri</span></div>
  </div></div>
</div>
<div class="grid2">
  <div class="card"><h3>360° Yön Kapsama Radarı (Yeşil=Güçlü, Sarı=Zayıf, Kırmızı=Kör)</h3>
    <svg viewBox="0 0 340 340" width="320" height="320">
      <circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="#1e2d45"/>
      <circle cx="{cx}" cy="{cy}" r="{R*0.5:.0f}" fill="none" stroke="#1e2d45" stroke-dasharray="4 4"/>
      {''.join(wedges)}
    </svg>
  </div>
  <div class="card"><h3>Üstten Görünüm: Kamera Yörüngesi & Nokta Bulutu</h3>
    <svg viewBox="0 0 340 340" width="320" height="320">
      {pt_dots}
      <polyline points="{cam_path}" fill="none" stroke="#22d3ee" stroke-width="1.6" opacity="0.65"/>
      {cam_dots}
    </svg>
    <div class="meta">Döngü boşluğu oranı: <b>{cs['loop_gap_ratio']}</b> • Zemin/Duvar/Tavan: <b>{vb['floor_lt_m20_deg']} / {vb['walls_m20_to_p20_deg']} / {vb['ceiling_gt_p20_deg']}</b></div>
  </div>
</div>
{ply_block}
<div class="card"><h3>Eylem Planı (Neyi Düzeltirsen Model En Çok İyileşir?)</h3>{act_html}</div>
</div></body></html>"""
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recon_dir", type=Path)
    args = ap.parse_args()
    rep = analyze_session(args.recon_dir.resolve())
    print(json.dumps({k: v for k, v in rep.items() if k != "_viz"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
