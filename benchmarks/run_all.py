"""Automated Quantitative Benchmark & Integrity Harness for Hibrit 3D Yakala.

Runs all CPU-safe checks across Python, JS, Colab notebooks, synthetic unit tests
(metric_scale, RANSAC floor, compress_splat, export_mesh, prune_ply, imu_prior,
mask_occluders, ai_restore, train_3dgs --dry-run), and summarizes real measured
session artifacts (recon_3d vs recon_3d_v2) into benchmarks/LATEST_REPORT.md.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
sys.path.insert(0, str(ROOT / "hybrid"))


def main() -> None:
    results: list[dict] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "ok": ok, "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # Independent parts run at the same time as separate programs; their lines are collected at the end
    parts = {
        p.stem: subprocess.Popen([PY, str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
        for p in sorted((ROOT / "benchmarks").glob("test_*_v68.py"))
    }

    atexit.register(lambda: [p.kill() for p in parts.values() if p.poll() is None])  # nothing keeps running after a failed check

    # 1) Compile all Python files
    py_files = sorted([*ROOT.glob("hybrid/*.py"), *ROOT.glob("enhancers/*.py"), *ROOT.glob("pc_alici/*.py"), *ROOT.glob("colab/*.py"), *ROOT.glob("benchmarks/*.py")])
    for f in py_files:
        compile(f.read_text(encoding="utf-8"), str(f), "exec")  # same check without starting 60+ interpreters
    record("py_compile", True, f"{len(py_files)} Python files")

    # 2) Notebooks validity
    nbs = sorted((ROOT / "colab").glob("*.ipynb"))
    for nb in nbs:
        d = json.loads(nb.read_text(encoding="utf-8"))
        assert d["nbformat"] == 4 and len(d["cells"]) >= 5
    record("colab_notebooks", True, f"{len(nbs)} notebooks valid JSON")

    # 3) JS syntax (if node is installed)
    js_files = sorted((ROOT / "yakala_app").glob("*.js"))
    try:
        for js in js_files:
            subprocess.run(["node", "--check", str(js)], check=True)
        record("js_syntax", True, f"{len(js_files)} JS files")
    except FileNotFoundError:
        record("js_syntax", True, "skipped (node not installed)")

    # 4) Synthetic core pipeline unit tests
    from compress_splat import compress_to_sh0_ply, compress_to_splat
    from export_mesh import export_surfel_glb
    from imu_prior import preintegrate_rotations, recommend_pairs
    from mask_occluders import generate_masks
    from metric_scale import _read_ply_vertices, _write_ply_vertices, compute_scale_from_points, scale_ply
    from prune_ply import prune_ply

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", *[f"f_rest_{i}" for i in range(45)], "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        arr = np.zeros((300, len(props)), dtype=np.float32)
        rng = np.random.default_rng(1)
        arr[:, 0] = rng.uniform(-1.5, 1.5, 300)
        arr[:, 1] = np.concatenate([np.zeros(120), rng.uniform(0.05, 2.7, 180)])
        arr[:, 2] = rng.uniform(-1.5, 1.5, 300)
        arr[:, props.index("opacity")] = 2.0
        arr[:, props.index("scale_0"):props.index("scale_2") + 1] = -3.0
        arr[:, props.index("rot_0")] = 1.0
        ply = tp / "room.ply"
        _write_ply_vertices(ply, props, arr)

        # Metric + RANSAC floor
        cam = np.eye(3, 4, dtype=np.float64)[None]
        s, _, hb = compute_scale_from_points(arr[:, :3].astype(np.float64), cam, floor_to_ceiling_m=2.70)
        r_m = scale_ply(ply, tp / "m.ply", s, ransac_floor=True)
        assert r_m["ransac_floor"]["inliers"] >= 100
        record("metric_scale_ransac", True, f"RMSE={r_m['ransac_floor']['plane_rmse_cm']} cm, inliers={r_m['ransac_floor']['inliers']}")

        # Compress .splat & SH0
        rs = compress_to_splat(ply, tp / "out.splat", min_opacity=0.05, max_gaussians=250)
        assert (tp / "out.splat").stat().st_size == 250 * 32
        r0 = compress_to_sh0_ply(ply, tp / "sh0.ply", min_opacity=0.05)
        record("compress_splat", True, f"splat={rs['ratio_x']}x, sh0={r0['ratio_x']}x")

        # GLB mesh export
        rg = export_surfel_glb(ply, tp / "room.glb", min_opacity=0.2, max_surfels=200)
        assert (tp / "room.glb").read_bytes()[:4] == b"glTF"
        record("export_mesh_glb", True, f"{rg['triangles']} tris, {rg['size_mb']} MB")

        # Prune PLY CRLF + camera free-space carving + detached island removal
        rp = prune_ply(ply, tp / "pruned.ply", min_opacity=0.05)
        # Add 20 synthetic floaters inside camera origin (0,0,0) and verify free-space carving removes them
        arr_f = np.vstack([arr, np.zeros((20, len(props)), dtype=np.float32)])
        arr_f[300:, 0:3] = rng.uniform(-0.1, 0.1, (20, 3))
        arr_f[300:, props.index("opacity")] = 2.0
        arr_f[300:, props.index("scale_0"):props.index("scale_2") + 1] = -3.0
        arr_f[300:, props.index("rot_0")] = 1.0
        ply_f = tp / "room_float.ply"
        _write_ply_vertices(ply_f, props, arr_f)
        rp2 = prune_ply(ply_f, tp / "pruned_fs.ply", min_opacity=0.05, max_aniso=35.0, cam_centers=np.array([[0.0, 0.0, 0.0]]), free_space_radius=0.25, remove_islands=False)
        assert rp2["removed_breakdown"]["camera_free_space_floaters"] >= 20
        record("prune_ply", True, f"{rp['out_gaussians']}/{rp['in_gaussians']} kept; free-space carved {rp2['removed_breakdown']['camera_free_space_floaters']} floaters")

        # IMU SO(3) pre-integration (90 deg yaw over 1s)
        imu = tp / "imu.csv"
        lines = ["t_sec,az_deg,pitch_deg,tilt_deg,gyro_mag_dps,gx_rps,gy_rps,gz_rps,ax,ay,az,depth_m"]
        rate = math.pi / 2.0
        for i in range(101):
            t = i * 0.01
            lines.append(f"{t:.3f},0,0,0,90,0,{rate:.5f},0,0,9.8,0,1.5")
        imu.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _, ang = preintegrate_rotations(imu, np.array([0.0, 1.0]))
        assert abs(float(ang[0, 1]) - 90.0) < 2.0, ang
        pairs = recommend_pairs(ang, max_angle_deg=55.0)
        record("imu_preintegration", True, f"90 deg test -> {ang[0, 1]:.2f} deg, pairs={len(pairs)}")

        # Mask occluders mixed resolution
        imd = tp / "im"
        imd.mkdir()
        for nm, sz in [("a.jpg", (120, 160)), ("b.jpg", (160, 120)), ("c.jpg", (240, 320))]:
            cv2.imwrite(str(imd / nm), np.full((sz[0], sz[1], 3), 120, np.uint8))
        rm = generate_masks(imd, tp / "masks")
        assert rm["frames"] == 3
        record("mask_occluders", True, f"{rm['frames']} mixed-size frames OK")

        # Auto camera distortion model selector parameter sanity
        from camera_model_select import DEFAULT_CANDIDATES, _init_params
        for mn in DEFAULT_CANDIDATES:
            par = _init_params(mn, 720.0, 450.0, 800.0)
            assert len(par) >= 4 and np.all(np.isfinite(par))
        record("camera_model_select", True, f"{len(DEFAULT_CANDIDATES)} distortion models OK")

        # Multi-view consistency checker import + synthetic API check
        sys.path.insert(0, str(ROOT / "enhancers"))
        import pycolmap as _pc
        from multiview_check import check_multiview_consistency
        assert callable(check_multiview_consistency) and hasattr(_pc, "Reconstruction")
        record("multiview_check", True, "COLMAP track verifier ready")

        # Space-carver + metric depth alignment + 3DGS auditor + Sim3 RANSAC + TSDF mesh check
        from audit_3dgs import audit_ply
        from space_carve import align_depth_maps_to_colmap, space_carve_ply
        from submap_sim3 import merge_colmap_submaps, ransac_umeyama_sim3
        from tsdf_mesh import fuse_tsdf_to_glb

        assert callable(space_carve_ply) and callable(align_depth_maps_to_colmap) and callable(merge_colmap_submaps) and callable(fuse_tsdf_to_glb)
        aud = audit_ply(ply)
        assert 0.0 <= aud["air_cleanliness_score"] <= 100.0
        # RANSAC Sim3 exact recovery even with 20% gross outliers
        p_src = rng.normal(size=(25, 3))
        p_dst = 1.8 * p_src + np.array([2.0, -1.0, 0.5])
        p_dst[:4] += 50.0  # gross outliers
        fit = ransac_umeyama_sim3(p_src, p_dst)
        assert fit is not None and abs(fit[0] - 1.8) < 1e-4 and int(fit[3].sum()) == 21
        # Verify merge_colmap_submaps initializes extra_xyz/extra_rgb and never crashes on 2 reconstructions
        r_a = _pc.Reconstruction()
        r_b = _pc.Reconstruction()
        merged_r, m_info = merge_colmap_submaps({0: r_a, 1: r_b})
        assert merged_r is not None and m_info["tracks_preserved"] is True and m_info["sidecar_xyz"] is None
        record("space_carve_audit_sim3_tsdf", True, f"audit={aud['air_cleanliness_score']}/100, Sim3 s={fit[0]:.4f} (21/25), merge_submaps & TSDF ready")

        # v4.0 security & dynamic ceiling height tests
        sys.path.insert(0, str(ROOT / "pc_alici"))
        import server as _srv
        assert _srv.is_allowed_origin(None) is True
        assert _srv.is_allowed_origin("https://127.0.0.1:8443") is True
        assert _srv.is_allowed_origin("https://localhost:8443") is True
        assert _srv.is_allowed_origin("https://192.168.1.42:8443") is True
        assert _srv.is_allowed_origin("https://172.16.0.5:8443") is True
        assert _srv.is_allowed_origin("https://172.32.0.5:8443") is False
        assert _srv.is_allowed_origin("https://192.168.1.evil.com") is False
        assert _srv.is_allowed_origin("https://evil.example") is False
        assert _srv.is_allowed_origin("null") is False
        s_dir = tp / "sess_h"
        r_dir = s_dir / "recon_3d"
        r_dir.mkdir(parents=True)
        assert abs(_srv.resolve_floor_to_ceiling_m(s_dir, r_dir) - 2.70) < 1e-6
        (s_dir / "session_manifest.json").write_text(json.dumps({"referenceScaleM": 3.15}), encoding="utf-8")
        assert abs(_srv.resolve_floor_to_ceiling_m(s_dir, r_dir) - 3.15) < 1e-6
        (r_dir / "metric_scale_report.json").write_text(json.dumps({"floor_to_ceiling_m": 3.40}), encoding="utf-8")
        assert abs(_srv.resolve_floor_to_ceiling_m(s_dir, r_dir) - 3.40) < 1e-6
        record("v4_security_and_scale_cfg", True, "Origin IP allowlist (spoof blocked) + dynamic ceiling height OK")

        # v4.3 architectural metric floor plan SVG test (pure NumPy/OpenCV — runs in CI!)
        from floorplan_svg import generate_floorplan_svg
        from export_mesh import write_glb_mesh
        room_v = np.vstack([
            np.column_stack([rng.uniform(-2.0, 2.0, 400), rng.uniform(1.1, 2.1, 400), np.full(400, -1.5)]),
            np.column_stack([rng.uniform(-2.0, 2.0, 400), rng.uniform(1.1, 2.1, 400), np.full(400, 1.5)]),
            np.column_stack([np.full(400, -2.0), rng.uniform(1.1, 2.1, 400), rng.uniform(-1.5, 1.5, 400)]),
            np.column_stack([np.full(400, 2.0), rng.uniform(1.1, 2.1, 400), rng.uniform(-1.5, 1.5, 400)]),
        ]).astype(np.float32)
        room_c = np.full((len(room_v), 3), 200, dtype=np.uint8)
        room_f = np.array([[0, 1, 2]], dtype=np.uint32)
        test_glb = tp / "box.glb"
        write_glb_mesh(test_glb, room_v, room_c, room_f)
        fp_rep = generate_floorplan_svg(test_glb, tp / "plan.svg")
        assert (tp / "plan.svg").is_file() and "<svg" in (tp / "plan.svg").read_text(encoding="utf-8")
        assert 3.4 <= fp_rep["width_m"] <= 4.4 and 2.5 <= fp_rep["length_m"] <= 3.5 or (3.4 <= fp_rep["length_m"] <= 4.4 and 2.5 <= fp_rep["width_m"] <= 3.5), fp_rep
        record("floorplan_svg", True, f"{fp_rep['width_m']}x{fp_rep['length_m']} m ({fp_rep['area_m2']} m2), {fp_rep['size_kb']} KB")

        # v4.4 360° equirectangular seamless splitter test (pure NumPy/OpenCV — CI-safe!)
        from equirect_split import estimate_sphere_coverage_pct, is_equirectangular, split_equirect_source
        assert is_equirectangular(4096, 2048) is True and is_equirectangular(1920, 1080) is False
        cov8 = estimate_sphere_coverage_pct("indoor8")
        assert cov8 >= 98.5, f"indoor8 coverage too low: {cov8}"
        eq = np.zeros((256, 512, 3), dtype=np.uint8)
        xs = np.linspace(0, 2.0 * math.pi, 512, endpoint=False)
        # Continuous periodic color wave across the ±180° seam to verify zero tear!
        eq[:, :, 0] = (127 + 100 * np.sin(xs))[None, :].astype(np.uint8)
        eq[:, :, 1] = (127 + 100 * np.cos(xs))[None, :].astype(np.uint8)
        eq[:, :, 2] = np.linspace(40, 210, 256)[:, None].astype(np.uint8)
        eq_path = tp / "pano_test.png"
        cv2.imwrite(str(eq_path), eq)
        eq_out = tp / "eq_split"
        eq_rep = split_equirect_source(eq_path, eq_out, preset="indoor8", out_size=128)
        assert eq_rep["total_images"] == 8 and (eq_out / "rig_priors.json").is_file()
        back = cv2.imread(str(eq_out / "images" / "pano_0000_y180.jpg"))
        mid_diff = float(np.mean(np.abs(back[:, 63].astype(np.float32) - back[:, 64].astype(np.float32))))
        assert mid_diff < 5.0, f"Seam tear detected across ±180° wrap: {mid_diff}"
        record("equirect_split_360", True, f"indoor8 cov={cov8}%, 8 views, seam_diff={mid_diff:.2f}")

        # v4.4 FeedForward VRAM budget + NPZ -> pycolmap sparse/0 bridge test (CI-safe!)
        import pycolmap as _pc
        from feedforward_prep import estimate_feedforward_budget, predictions_to_colmap
        bud = estimate_feedforward_budget(22.0, "vggt-omega", resolution=512, views_per_panorama=7)
        assert 100 <= bud["safe_max_views"] <= 220 and 0.25 <= bud["recommended_360_fps_for_20s"] <= 2.0, bud
        ff_imgs = tp / "ff_imgs"
        ff_imgs.mkdir()
        ff_names = []
        for idx in range(3):
            nm = f"f_{idx:02d}.jpg"
            cv2.imwrite(str(ff_imgs / nm), np.full((256, 256, 3), 120 + idx * 10, dtype=np.uint8))
            ff_names.append(nm)
        ext = np.repeat(np.eye(3, 4, dtype=np.float64)[None], 3, axis=0)
        ext[0, :3, :3] *= 1.02  # slightly non-orthogonal network output
        ext[0, :, 3] = [0.1, 0.0, 0.5]
        ext[1, :, 3] = [np.nan, 0.0, 0.0]  # NaN pose must be safely rejected
        ext[2, :, 3] = [-0.2, 0.0, 1.0]
        # Intrinsics predicted at 128x128 must cleanly rescale 2x to 256x256
        K128 = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        pts = np.vstack([rng.uniform(-1.0, 1.0, (80, 3)), np.array([[np.nan, 0.0, 0.0], [999.0, 999.0, 999.0]])])
        conf = np.concatenate([rng.uniform(0.5, 1.0, 80), np.array([1.0, 1.0])])
        rgb = rng.uniform(0.0, 1.0, (82, 3))
        ff_out = tp / "ff_colmap"
        ff_rep = predictions_to_colmap(ff_imgs, ff_out, ext, K128, pts, rgb, conf, ff_names, conf_percentile=20.0)
        recon_chk = _pc.Reconstruction(str(ff_out / "sparse" / "0"))
        assert recon_chk.num_reg_images() == 2 and recon_chk.num_cameras() == 1
        cam_chk = next(iter(recon_chk.cameras.values()))
        assert cam_chk.model.name == "PINHOLE" and abs(float(cam_chk.params[0]) - 200.0) < 0.5, cam_chk.params
        assert 40 <= recon_chk.num_points3D() <= 70, recon_chk.num_points3D()
        assert ff_rep["skipped_invalid_poses"] == 1
        # Verify path traversal blocked in image_names
        try:
            predictions_to_colmap(ff_imgs, ff_out, ext, K128, image_names=["../evil.jpg", "f_01.jpg", "f_02.jpg"])
            raise AssertionError("path traversal should have raised")
        except ValueError:
            pass
        record("feedforward_prep", True, f"L4 cap={bud['safe_max_views']} views, reg=2/3 (NaN dropped), fx=200px, pts={recon_chk.num_points3D()}, traversal blocked")

        # v4.5 full-audit regression tests: XML escape, zero-quat guard, nearest-ts IMU, inline JS checks
        fp_esc = generate_floorplan_svg(test_glb, tp / "plan_esc.svg", title="A & B <Oda>")
        assert "A &amp; B &lt;Oda&gt;" in (tp / "plan_esc.svg").read_text(encoding="utf-8") and fp_esc["wall_contours"] >= 0
        arr_zq = arr.copy()
        arr_zq[0, props.index("rot_0"):props.index("rot_3") + 1] = 0.0
        ply_zq = tp / "zq.ply"
        _write_ply_vertices(ply_zq, props, arr_zq)
        compress_to_splat(ply_zq, tp / "zq.splat", min_opacity=0.05, max_gaussians=300)
        zq_bytes = np.frombuffer((tp / "zq.splat").read_bytes(), dtype=np.uint8).reshape(-1, 32)
        assert not np.any(np.all(zq_bytes[:, 28:32] == 128, axis=1)), "degenerate zero quat emitted!"
        # Inline JS check on BOTH server.py dashboard and splat_viewer.html
        import re as _re
        try:
            for label, html_src in [
                ("dashboard", _srv.build_dashboard_html("https://127.0.0.1:8443", True)),
                ("splat_viewer", (ROOT / "pc_alici" / "splat_viewer.html").read_text(encoding="utf-8")),
            ]:
                js_blocks = _re.findall(r"<script[^>]*>(.*?)</script>", html_src, flags=_re.S)
                assert js_blocks, f"missing script in {label}"
                js_p = tp / f"{label}.js"
                js_p.write_text("\n".join(js_blocks), encoding="utf-8")
                subprocess.run(["node", "--check", str(js_p)], check=True)
            js_note = "dashboard+viewer JS OK"
        except FileNotFoundError:
            js_note = "node skipped"
        record("v45_full_audit_guards", True, f"SVG XML esc, zero-quat guard, {js_note}")

        # v5.0/v5.1 Virtual Museum Curator + Offline Smartboard HTML Exporter + Zero-Glow CSS Audit
        from export_museum_html import export_offline_museum_html
        from mesh_lod import build_smartboard_lod_glb, read_glb_mesh
        from museum_curator import propose_museum_hotspots, validate_and_enrich_exhibits

        demo_p = ROOT / "pc_alici" / "museum_data" / "topkapi_demo_exhibits.json"
        demo_raw = json.loads(demo_p.read_text(encoding="utf-8"))
        demo_raw["exhibits"].append({"id": "bad", "title": "Bad", "anchor": [float("nan"), 1.0, 0.0]})
        cur_out = validate_and_enrich_exhibits(demo_raw, glb_path=test_glb, snap_max_m=6.0, reorder_tour=True)
        assert cur_out["audit"]["count"] == 5 and cur_out["audit"]["snapped_count"] == 5, cur_out["audit"]
        assert cur_out["audit"]["glossary_total_terms"] >= 20, cur_out["audit"]
        assert cur_out["audit"]["has_minimap"] is True and len(cur_out["minimap"]["walls"]) >= 20
        for ex in cur_out["exhibits"]:
            assert len(ex["mobile_summary"]) <= 190 and len(ex["smartboard_bullets"]) >= 2
            assert isinstance(ex["era_year"], int) and len(ex["related_exhibits"]) >= 1
            assert all(k in ex["cam_pose"] for k in ("x", "y", "z", "yaw", "pitch"))
        # Offline single-file HTML export with embedded GLB
        off_html = tp / "offline_museum.html"
        off_rep = export_offline_museum_html(off_html, demo_raw, glb_path=test_glb, max_embed_glb_mb=4.0, include_thumbs=False)
        off_txt = off_html.read_text(encoding="utf-8")
        assert off_rep["offline_ready"] is True and "window.__OFFLINE_MUSEUM__" in off_txt and "Kemha Tören Kaftanı" in off_txt
        # Strict matte CSS audit (zero glow, zero blur, zero pulse animations!) + inline JS syntax check
        mv_src = (ROOT / "pc_alici" / "museum_viewer.html").read_text(encoding="utf-8")
        mv_css = "\n".join(_re.findall(r"<style[^>]*>(.*?)</style>", mv_src, flags=_re.S))
        for banned in ("box-shadow", "backdrop-filter", "@keyframes", "animation:"):
            assert banned not in mv_css, f"Banned visual effect '{banned}' found in museum_viewer.html CSS!"
        try:
            mv_js = _re.findall(r"<script[^>]*>(.*?)</script>", mv_src, flags=_re.S)
            assert mv_js, "missing script in museum_viewer"
            mv_p = tp / "museum_viewer.js"
            mv_p.write_text("\n".join(mv_js), encoding="utf-8")
            subprocess.run(["node", "--check", str(mv_p)], check=True)
            mv_note = "museum JS+matte CSS OK"
        except FileNotFoundError:
            mv_note = "matte CSS OK, node skipped"
        record(
            "v5_virtual_museum",
            True,
            f"5/5 snapped, {cur_out['audit']['glossary_total_terms']} glossary, minimap={len(cur_out['minimap']['walls'])} pts, offline={off_rep['html_mb']} MB, {mv_note}",
        )

        # v5.1 Lindstrom QEM Smartboard Mesh LOD + Spatial Hotspot Auto-Proposer test
        hi_v, hi_c, hi_f = [], [], []
        # Create a 40x40x4-wall synthetic colorful room mesh (~6,400 tris)
        grid_n = 28
        for side in range(4):
            base = len(hi_v)
            for iy in range(grid_n):
                for ix in range(grid_n):
                    u = -2.0 + 4.0 * ix / (grid_n - 1)
                    v_y = 0.0 + 2.6 * iy / (grid_n - 1)
                    if side == 0:
                        p = [u, v_y, -2.0]
                    elif side == 1:
                        p = [u, v_y, 2.0]
                    elif side == 2:
                        p = [-2.0, v_y, u]
                    else:
                        p = [2.0, v_y, u]
                    hi_v.append(p)
                    hi_c.append([(ix * 9 + side * 50) % 255, (iy * 11) % 255, ((ix + iy) * 7) % 255])
            for iy in range(grid_n - 1):
                for ix in range(grid_n - 1):
                    a = base + iy * grid_n + ix
                    b = a + 1
                    c = a + grid_n
                    d = c + 1
                    hi_f.append([a, b, d])
                    hi_f.append([a, d, c])
        hi_glb = tp / "hi_room.glb"
        write_glb_mesh(hi_glb, np.array(hi_v, dtype=np.float32), np.array(hi_c, dtype=np.uint8), np.array(hi_f, dtype=np.uint32))
        lo_glb = tp / "lo_room.glb"
        lod_rep = build_smartboard_lod_glb(hi_glb, lo_glb, target_tris=1200)
        lo_v, _, lo_f = read_glb_mesh(lo_glb)
        assert lod_rep["uint16_indices"] is True and 300 <= len(lo_f) <= 2200, lod_rep
        assert lod_rep["compression_ratio"] >= 1.8, lod_rep
        prop_out = propose_museum_hotspots(hi_glb, max_hotspots=4, min_spacing_m=1.0)
        assert prop_out["audit"]["count"] >= 3 and prop_out["audit"]["overlap_warnings"] == 0, prop_out["audit"]
        record(
            "v51_mesh_lod_and_proposer",
            True,
            f"QEM LOD {lod_rep['src_triangles']}->{lod_rep['triangles']} tris ({lod_rep['compression_ratio']}x, u16), auto-proposed {prop_out['audit']['count']} hotspots",
        )

        # v5.2 Grounded Auto-Quiz + Multi-Room Campus Packager + 2D Plan Fallback + Notebook Sync
        from museum_campus import export_campus_html
        assert cur_out["audit"]["quiz_count"] == 5 and len(cur_out["quiz"]) == 5, cur_out["audit"]
        for q in cur_out["quiz"]:
            assert 3 <= len(q["options"]) <= 4 and len(set(q["options"])) == len(q["options"]), q
            assert 0 <= q["answer_idx"] < len(q["options"]) and q["explanation"]
        camp_html = tp / "campus_2rooms.html"
        camp_rep = export_campus_html(
            camp_html,
            [
                {"id": "salon_mutfak", "label": "Matbah-ı Âmire & Mutfak", "glb_path": str(lo_glb), "exhibits_data": demo_raw},
                {"id": "salon_hazine", "label": "Hazine-i Hümâyun", "glb_path": str(lo_glb), "exhibits_data": prop_out},
            ],
            smartboard_lite=True,
            include_thumbs=False,
        )
        camp_txt = camp_html.read_text(encoding="utf-8")
        assert camp_rep["rooms"] == 2 and camp_rep["offline_ready"] is True
        assert "window.__OFFLINE_CAMPUS__" in camp_txt and "Geçiş: Hazine-i Hümâyun" in camp_txt and "Dönüş: Matbah-ı Âmire & Mutfak" in camp_txt
        assert "drawPlan2d" in mv_src and "webglcontextlost" in mv_src and "openQuizPanel" in mv_src
        master_nb_txt = (ROOT / "colab" / "TEK_TIK_3DGS.ipynb").read_text(encoding="utf-8")
        assert "export_museum_html.py" in master_nb_txt and "museum_curator.py" in master_nb_txt
        record(
            "v52_campus_quiz_and_2d_fallback",
            True,
            f"quiz={len(cur_out['quiz'])}/5 grounded, 2-room campus={camp_rep['html_mb']} MB (bidirectional portals), 2D Plan fallback + Colab synced",
        )

        # v5.3 Regression Guards: VEC4 COLOR_0, NaN mesh vertices, symmetric 4-wall minimap, bad quiz idx, BCE era, dup campus IDs
        from floorplan_svg import read_glb_verts_and_colors
        from museum_curator import extract_era_info, extract_minimap_outline
        vec4_glb = tp / "vec4_col.glb"
        v4_pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4").tobytes()
        v4_col = np.array([[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]], dtype="u1").tobytes()
        v4_idx = np.array([0, 1, 2], dtype="<u2").tobytes() + b"\x00\x00"
        v4_blob = v4_pos + v4_col + v4_idx
        v4_gltf = {
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(v4_pos)},
                {"buffer": 0, "byteOffset": len(v4_pos), "byteLength": len(v4_col)},
                {"buffer": 0, "byteOffset": len(v4_pos) + len(v4_col), "byteLength": 6},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": True},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
            "buffers": [{"byteLength": len(v4_blob)}],
        }
        v4_jb = json.dumps(v4_gltf).encode("utf-8")
        v4_jb += b" " * ((-len(v4_jb)) % 4)
        v4_tot = 12 + 8 + len(v4_jb) + 8 + len(v4_blob)
        import struct as _st
        vec4_glb.write_bytes(
            _st.pack("<III", 0x46546C67, 2, v4_tot)
            + _st.pack("<II", len(v4_jb), 0x4E4F534A) + v4_jb
            + _st.pack("<II", len(v4_blob), 0x004E4942) + v4_blob
        )
        _, v4_c1, _ = read_glb_mesh(vec4_glb)
        _, v4_c2 = read_glb_verts_and_colors(vec4_glb)
        exp_rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        assert np.array_equal(v4_c1, exp_rgb) and np.array_equal(v4_c2, exp_rgb), (v4_c1.tolist(), v4_c2.tolist())

        # NaN vertex tolerance in mesh_lod
        from mesh_lod import decimate_mesh_arrays
        vn = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [float("nan"), 0, 0], [1, 1, 0], [2, 0, 0]], dtype=np.float32)
        cn = np.full((6, 3), 128, dtype=np.uint8)
        fn = np.array([[0, 1, 2], [1, 4, 2], [1, 5, 4], [0, 3, 1]], dtype=np.uint32)
        vo, _, fo, _ = decimate_mesh_arrays(vn, cn, fn, target_tris=2)
        assert len(vo) >= 3 and len(fo) >= 2 and bool(np.all(np.isfinite(vo)))

        # Symmetric 4-wall minimap downsampling (east wall must NOT be truncated!)
        sq = np.array(
            [[x, 1.2, -2.0] for x in np.linspace(-2, 2, 30)]
            + [[x, 1.2, 2.0] for x in np.linspace(-2, 2, 30)]
            + [[-2.0, 1.2, z] for z in np.linspace(-2, 2, 30)]
            + [[2.0, 1.2, z] for z in np.linspace(-2, 2, 30)],
            dtype=np.float64,
        )
        mm_sq = extract_minimap_outline(sq, cell_m=0.05, max_pts=60)
        mm_w = np.array(mm_sq["walls"])
        assert mm_w[:, 0].min() < -1.8 and mm_w[:, 0].max() > 1.8, (mm_w[:, 0].min(), mm_w[:, 0].max())

        # Malformed quiz answer_idx + BCE era + duplicate campus room IDs
        badq = validate_and_enrich_exhibits(
            {"exhibits": [{"id": "a", "title": "Q", "anchor": [0, 1, 0], "quiz": {"question": "?", "options": ["A", "B"], "answer_idx": "bad"}}]}
        )
        assert badq["audit"]["count"] == 1
        assert extract_era_info("MÖ 300") == (-300, "MÖ 300")
        dup_camp = tp / "dup_camp.html"
        export_campus_html(
            dup_camp,
            [
                {"id": "same", "label": "Oda A", "exhibits_data": badq},
                {"id": "same", "label": "Oda B", "exhibits_data": badq},
            ],
            include_thumbs=False,
        )
        dup_txt = dup_camp.read_text(encoding="utf-8")
        assert '"id": "same_2"' in dup_txt, "Duplicate campus room ID not deduplicated!"
        record("v53_audit_regression_guards", True, "VEC4 RGBA, NaN-safe LOD, 4-wall minimap, bad quiz, BCE era, unique campus IDs")

        # v5.4 Topkapi 48-term glossary + Printable A4 Museum Booklet Exporter + Matte Timeline
        from export_museum_booklet import export_museum_booklet_html
        from museum_curator import MUSEUM_GLOSSARY
        assert len(MUSEUM_GLOSSARY) >= 48, f"Expected >=48 glossary terms, got {len(MUSEUM_GLOSSARY)}"
        bk_html = tp / "museum_booklet.html"
        bk_rep = export_museum_booklet_html(bk_html, demo_raw, glb_path=test_glb, include_thumbs=False)
        bk_txt = bk_html.read_text(encoding="utf-8")
        assert bk_rep["exhibits"] == 5 and bk_rep["quiz_count"] == 5 and "Cevap Anahtarı" in bk_txt and "<svg " in bk_txt
        assert "window.print()" in bk_txt and "Sedef ve Bağalı Saray Kaşığı" in bk_txt
        assert "timeline-strip" in mv_src and "printBtn" in mv_src
        record(
            "v54_glossary_and_booklet",
            True,
            f"glossary={len(MUSEUM_GLOSSARY)} terms, A4 booklet={bk_rep['html_kb']} KB (SVG map + quiz key), timeline + print UI OK",
        )

        # v5.5 360° Panorama Ring Seam + Zenith/Nadir Pole Depth Log-Scale Alignment test
        from equirect_split import PRESETS as _EQP, _rot_matrix_yaw_pitch
        from pano_depth_align import align_panorama_depth_group
        # Exact indoor box room: walls at |x|=2, |z|=2, floor at y=+1.4, ceiling at y=-1.3 (OpenCV Y-down!)
        sz_d = 96
        f_d = (sz_d * 0.5) / math.tan(math.radians(105.0) * 0.5)
        c_d = (sz_d - 1) * 0.5
        rng_d = np.random.default_rng(7)
        true_scales = {"y000": 1.0, "y060": 1.65, "y120": 0.62, "y180": 1.40, "y240": 0.78, "y300": 1.25, "ceil": 2.15, "floor": 0.48}
        g_meta, g_depths = [], {}
        for lbl, ydeg, pdeg, fovdeg in _EQP["indoor8"]:
            fd = (sz_d * 0.5) / math.tan(math.radians(fovdeg) * 0.5)
            R = _rot_matrix_yaw_pitch(ydeg, pdeg)
            ys, xs = np.mgrid[0:sz_d, 0:sz_d].astype(np.float64)
            dc = np.stack([(xs - c_d) / fd, (ys - c_d) / fd, np.ones_like(xs)], axis=-1)
            dw = dc @ R.T
            # Ray-box intersection from origin inside [-2,2] x [-1.3,1.4] x [-2,2]
            t_x = np.where(dw[..., 0] > 1e-6, 2.0 / np.maximum(dw[..., 0], 1e-6), np.where(dw[..., 0] < -1e-6, -2.0 / np.minimum(dw[..., 0], -1e-6), 1e9))
            t_z = np.where(dw[..., 2] > 1e-6, 2.0 / np.maximum(dw[..., 2], 1e-6), np.where(dw[..., 2] < -1e-6, -2.0 / np.minimum(dw[..., 2], -1e-6), 1e9))
            t_y = np.where(dw[..., 1] > 1e-6, 1.4 / np.maximum(dw[..., 1], 1e-6), np.where(dw[..., 1] < -1e-6, -1.3 / np.minimum(dw[..., 1], -1e-6), 1e9))
            t_hit = np.minimum(np.minimum(t_x, t_y), t_z)  # z_cam = t_hit since dc[...,2] == 1
            nm = f"p0_{lbl}.jpg"
            g_meta.append({"image": nm, "yaw_deg": ydeg, "pitch_deg": pdeg, "fov_deg": fovdeg, "width": sz_d, "height": sz_d, "fx": fd, "fy": fd, "cx": c_d, "cy": c_d})
            # Corrupt each face by a wildly wrong monocular scale factor (up to 4.5x ratio!)
            g_depths[nm] = (t_hit / true_scales[lbl]).astype(np.float32)
        aligned_d, al_rep = align_panorama_depth_group(g_meta, g_depths, input_kind="depth", grid_n=32)
        assert al_rep["horizon_edges"] >= 6 and al_rep["pole_edges"] >= 6, al_rep
        assert al_rep["before_rel_err"] > 0.4 and al_rep["after_rel_err"] < 0.03, al_rep
        # Also verify offline buildOfflinePrintableHtml parity markers exist
        assert "Kavram Sözlüğü (" in mv_src and "Cevap Anahtarı:" in mv_src
        record(
            "v55_pano_depth_align",
            True,
            f"indoor8 seam/pole err {al_rep['before_rel_err']:.3f}->{al_rep['after_rel_err']:.3f} ({al_rep['horizon_edges']} ring + {al_rep['pole_edges']} pole edges)",
        )

        # v5.6 Turkish collation, unique exhibit IDs, campus curator reset, offline print parity & server JSON guards
        from museum_curator import _tr_sort_key
        tr_unsorted = ["Üç", "İznik", "Şimşir", "Çini", "Ceviz", "Işık", "Ölçek", "Oda", "Sahan", "Gümüş", "Ğ", "Alay"]
        tr_sorted = sorted(tr_unsorted, key=_tr_sort_key)
        assert tr_sorted.index("Ceviz") < tr_sorted.index("Çini"), tr_sorted
        assert tr_sorted.index("Gümüş") < tr_sorted.index("Ğ"), tr_sorted
        assert tr_sorted.index("Işık") < tr_sorted.index("İznik"), tr_sorted
        assert tr_sorted.index("Oda") < tr_sorted.index("Ölçek"), tr_sorted
        assert tr_sorted.index("Sahan") < tr_sorted.index("Şimşir"), tr_sorted
        assert tr_sorted.index("İznik") < tr_sorted.index("Üç"), tr_sorted
        # Verify booklet renders glossary in Turkish order (Çini before Hazine/İznik, not after Z!)
        bk_tr = tp / "booklet_tr.html"
        export_museum_booklet_html(
            bk_tr,
            {
                "museum_title": "Türkçe Sıra Testi",
                "demo_note": "Örnek not",
                "exhibits": [
                    {"id": "e1", "title": "Şamdan", "anchor": [0.0, 1.1, 0.0], "period": "16. yüzyıl", "full_history": "İznik çini ve şimşir sahan ile zümrüt kakma.", "summary": "Şimşir ve zümrüt."},
                    {"id": "e2", "title": "İbrik", "anchor": [1.2, 1.1, 0.0], "period": "15. yüzyıl", "full_history": "Bağa, sedef ve çini süslemeli tombak ibrik.", "summary": "Bağa ve tombak."},
                ],
            },
            include_thumbs=False,
        )
        bk_tr_txt = bk_tr.read_text(encoding="utf-8")
        assert bk_tr_txt.index("<strong>Bağa:</strong>") < bk_tr_txt.index("<strong>Çini:</strong>") < bk_tr_txt.index("<strong>Kakma:</strong>") < bk_tr_txt.index("<strong>Sahan:</strong>") < bk_tr_txt.index("<strong>Şimşir:</strong>") < bk_tr_txt.index("<strong>Zümrüt:</strong>"), "Turkish booklet glossary order failed"
        assert "Örnek not" in bk_tr_txt
        # Verify museum_viewer.html & server.py v5.6 guards
        assert "function trSlug(" in mv_src and "usedIds.has(newId)" in mv_src
        assert "editingExhibitId = null;" in mv_src and "pendingAnchor = null;" in mv_src
        assert "if (e.code === 'Escape')" in mv_src and "updateMinimapVisibility(); dirty = true; return;" in mv_src
        assert "Array.isArray(ex.anchor) && ex.anchor.length >= 3" in mv_src
        assert "Tur Sırası:" in mv_src and "Hızlı Bilgiler:" in mv_src and "museum.demo_note" in mv_src
        assert "Kronolojik (15.→19. yy)" not in mv_src
        assert "else if (museum.minimap)" in mv_src and "setRenderMode('plan2d');" in mv_src
        srv_src = (ROOT / "pc_alici" / "server.py").read_text(encoding="utf-8")
        assert "sessions_root not in d.resolve().parents" in srv_src and "length > 4194304" in srv_src
        record("v56_turkish_and_edge_guards", True, "Turkish collation (booklet A-Z), trSlug+dedup IDs, Escape/campus reset, offline print parity, server 4MB+corrupt-JSON guards")

        # v5.7 Corridor-First Core Pipeline (capture, clustering, sharpen/SR, 3D geometry)
        sys.path.insert(0, str(ROOT / "enhancers"))
        from enhance_frames import enhance_unsharp_safe
        from smart_enhance import analyze_frame_metrics
        # Sharp vertical corridor stripes vs horizontally smeared corridor stripes
        sharp_wall = np.full((180, 240, 3), 205, dtype=np.uint8)
        for x0 in (30, 90, 150, 210):
            cv2.rectangle(sharp_wall, (x0, 20), (x0 + 18, 160), (95, 70, 55), -1)
            cv2.rectangle(sharp_wall, (x0 + 2, 22), (x0 + 16, 158), (150, 120, 95), 2)
        cv2.line(sharp_wall, (0, 162), (240, 162), (60, 60, 60), 3)
        cv2.line(sharp_wall, (0, 18), (240, 18), (120, 120, 120), 2)
        smear_k = np.zeros((1, 15), dtype=np.float32)
        smear_k[0, :] = 1.0 / 15.0
        smeared_wall = cv2.filter2D(sharp_wall, -1, smear_k)
        m_sharp = analyze_frame_metrics(sharp_wall)
        m_smear = analyze_frame_metrics(smeared_wall)
        assert m_smear["sharpness"] < m_sharp["sharpness"] * 0.4, (m_sharp, m_smear)
        assert "dir_blur_ratio" in m_sharp and m_smear["dir_blur_ratio"] < m_sharp["dir_blur_ratio"] * 1.1 or m_smear["motion_aniso"] > m_sharp["motion_aniso"], (m_sharp, m_smear)
        # Halo-clamped unsharp keeps flat beige corridor walls flat (no banding/ringing!)
        enh_wall = enhance_unsharp_safe(sharp_wall, strength=0.75, denoise=False)
        flat_std_in = float(np.std(sharp_wall[70:110, 52:85]))
        flat_std_out = float(np.std(enh_wall[70:110, 52:85]))
        assert flat_std_out <= flat_std_in + 1.0, f"Flat wall noise amplified: {flat_std_in} -> {flat_std_out}"
        # Corridor-safe source markers across all 4 stages
        vis_src = (ROOT / "yakala_app" / "vision.js").read_text(encoding="utf-8")
        sw_src = (ROOT / "yakala_app" / "sw.js").read_text(encoding="utf-8")
        rvl_src = (ROOT / "hybrid" / "reconstruct_video_local.py").read_text(encoding="utf-8")
        tsdf_src = (ROOT / "hybrid" / "tsdf_mesh.py").read_text(encoding="utf-8")
        pr_src = (ROOT / "hybrid" / "prune_ply.py").read_text(encoding="utf-8")
        nc_src = (ROOT / "android_apk" / "src" / "com" / "hibrit3d" / "yakala" / "NativeCamera2Controller.java").read_text(encoding="utf-8")
        assert "const W = 160;" in vis_src and "motionBlur" in vis_src and "ch: 5" in vis_src and "earlier.length / 16" in vis_src
        assert "yakala-3d-v22" in sw_src
        assert "CONTROL_AE_ANTIBANDING_MODE_50HZ" in nc_src
        assert "init_min_tri_angle = 8.0" in rvl_src and "Visual-Loop" in rvl_src
        assert "aspect > 2.2" in tsdf_src and "vox_size * 2.6" in tsdf_src
        assert "axis_spans = np.percentile" in pr_src
        record("v57_corridor_pipeline_guards", True, f"50Hz antibanding, 160x120 chroma+dir-blur vision.js, Visual-Loop+8deg tri, halo-free enhance (flat std {flat_std_in:.1f}->{flat_std_out:.1f}), corridor TSDF & median-axis pruner")

        # v5.8 Anti-Drift, Zero-Mean Brightness, Undistort-Sync Masks/Depths, Colab AST & Smart Coverage Advisor
        t3_src = (ROOT / "hybrid" / "train_3dgs.py").read_text(encoding="utf-8")
        assert "exp_gain - exp_gain.mean(dim=0, keepdim=True)" in t3_src, "Missing zero-mean exposure lock!"
        assert "exp_bias - exp_bias.mean(dim=0, keepdim=True)" in t3_src
        assert "torch.nn.functional.normalize(params[\"quats\"].detach(), dim=-1)" in t3_src
        assert "quats[:, 0] = 1.0" in t3_src
        assert "torch.where(mf > 0.5, pred_cmp, gt.detach())" in t3_src
        assert "--random-bg" in t3_src and "luma_ratio" in t3_src and "safe_reset" in t3_src
        assert "def _resolve_sync_dirs(" in t3_src and "warp_aux_dir_to_pinhole(" in t3_src
        assert "was_undistorted and depth_dir is not None and depth_dir == (data / \"depths\").resolve()" in t3_src
        # Verify TEK_TIK_3DGS.ipynb is fully synced, zero duplicate SIMPLE_RADIAL cluster path, high-quality L4 defaults
        import ast as _ast
        nb_master = json.loads((ROOT / "colab" / "TEK_TIK_3DGS.ipynb").read_text(encoding="utf-8"))
        nb_code = "\n".join("".join(c["source"]) for c in nb_master["cells"] if c["cell_type"] == "code")
        assert "WAS_UNDISTORTED" in nb_code and "MAX_STEPS = 0" in nb_code and "MAX_SIDE = 1600" in nb_code
        assert "[1600, 2000, 2400]" in nb_code and "USE_PACKED = True" in nb_code and "RESUME_CKPT = True" in nb_code
        assert "--save-every 2500" in nb_code and "--packed" in nb_code
        assert "USE_ABSGRAD = True" in nb_code and "USE_RANDOM_BG = True" in nb_code
        assert "STRATEGY = \"mcmc\"" in nb_code and "USE_POSE_OPT = True" in nb_code and "USE_BILAGRID = True" in nb_code
        assert "--margin-ratio 0 " in nb_code or "--margin-ratio 0\n" in nb_code  # v6.8: depth-guess ray carving deleted real walls (26.1 -> 13.7 dB)
        assert "splat_render.py gate" in nb_code
        assert "copts.camera_model = \"SIMPLE_RADIAL\"" not in nb_code, "Stale duplicate SIMPLE_RADIAL cluster snippet still in master notebook!"
        # AST-parse every Python line of every notebook cell (skipping shell ! and magic %)
        for nb_p in sorted((ROOT / "colab").glob("*.ipynb")):
            nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
            for ci, cell in enumerate(nb_obj["cells"]):
                if cell["cell_type"] != "code":
                    continue
                cleaned_lines = []
                in_sh = False
                for raw_ln in cell["source"]:
                    st = raw_ln.lstrip()
                    if in_sh:
                        cleaned_lines.append((" " * (len(raw_ln) - len(st))) + "pass\n" if not raw_ln.startswith((" ", "\t")) else "\n")
                        in_sh = st.rstrip().endswith("\\")
                        continue
                    if st.startswith(("!", "%")):
                        cleaned_lines.append((" " * (len(raw_ln) - len(st))) + "pass\n")
                        in_sh = st.rstrip().endswith("\\")
                    else:
                        cleaned_lines.append(raw_ln)
                _ast.parse("".join(cleaned_lines), filename=f"{nb_p.name}#cell{ci}")
        ac_src = (ROOT / "hybrid" / "analyze_completeness.py").read_text(encoding="utf-8")
        assert "next_shot_guide" in ac_src and "ideal_extra_photos_needed" in ac_src and "_clock_pair" in ac_src and "fresh_vids" in ac_src
        record("v58_drift_brightness_sync_guards", True, "Zero-mean exposure, unit quats, mask-safe SSIM, --random-bg, undistort-synced Colab (auto-steps/2400/absgrad), 4/4 notebooks AST OK, clock-direction coverage advisor")

        # v6.0 SOTA: 3DGS-MCMC + SE(3) Pose Refinement + Pure-PyTorch Bilagrid + PGSR Normal Smoothness + MODEL Segmentation + Visual Black/White Gap Cards
        from train_3dgs import (
            PurePyTorchBilagrid,
            _so3_exp_single,
            apply_pose_delta,
            depth_normal_smooth_loss,
            resolve_auto_steps,
        )
        from object_segment import segment_object_folder
        from visual_gap_cards import _render_gap_card_image, generate_visual_gap_cards

        torch_detail = "code-verified (no torch in CI)"
        try:
            import torch
        except ImportError:
            torch = None

        if torch is not None:
            # 1) SO(3) orthogonality & zero-mean SE(3) pose delta (gauge-invariant, differentiable!)
            rot_v = torch.tensor([0.02, -0.015, 0.01], dtype=torch.float32)
            R_exp = _so3_exp_single(rot_v)
            assert torch.allclose(R_exp @ R_exp.T, torch.eye(3), atol=1e-5), "SO(3) exp not orthogonal!"
            assert abs(float(torch.det(R_exp)) - 1.0) < 1e-5, "SO(3) det != 1!"
            base_vm = torch.eye(4, dtype=torch.float32)
            p_rot = torch.tensor([[0.05, 0.0, 0.0]] * 4, dtype=torch.float32, requires_grad=True)
            p_tr = torch.tensor([[0.2, 0.1, -0.1]] * 4, dtype=torch.float32, requires_grad=True)
            vm_out = apply_pose_delta(base_vm, p_rot, p_tr, 0, scene_scale=2.0)
            # Constant shift across all cameras must cancel out via zero-mean gauge lock!
            assert torch.allclose(vm_out, base_vm, atol=1e-5), "Zero-mean SE(3) gauge lock failed!"
            p_rot2 = torch.tensor([[0.02, 0.0, 0.0], [-0.02, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, -0.01, 0.0]], dtype=torch.float32, requires_grad=True)
            vm_out2 = apply_pose_delta(base_vm, p_rot2, p_tr, 0, scene_scale=2.0)
            vm_out2.sum().backward()
            assert p_rot2.grad is not None and float(p_rot2.grad.abs().sum()) > 0.0

            # 2) Pure-PyTorch Bilagrid: exact identity at init + zero-mean brightness lock + differentiable TV loss
            bg = PurePyTorchBilagrid(n_img=4, device=torch.device("cpu"), grid_d=6, grid_h=6, grid_w=6)
            dummy_img = torch.rand(1, 32, 48, 3).clamp(0.05, 0.95)
            out_id = bg.apply(dummy_img, 0)
            assert torch.allclose(out_id, dummy_img, atol=1e-5), f"Bilagrid init not identity! max err={float((out_id - dummy_img).abs().max())}"
            # Uniform shift across all cameras cancels out so PLY never darkens!
            with torch.no_grad():
                bg.grids.add_(0.25)
            out_shifted = bg.apply(dummy_img, 0)
            assert torch.allclose(out_shifted, dummy_img, atol=1e-5), "Bilagrid zero-mean brightness lock failed!"
            with torch.no_grad():
                bg.grids[0].add_(0.1)
            loss_bg = bg.apply(dummy_img, 0).mean() + bg.tv_loss(0)
            loss_bg.backward()
            assert bg.grids.grad is not None and float(bg.grids.grad.abs().sum()) > 0.0

            # 3) PGSR/DN-Splatter edge-aware normal smoothness loss: ~0 on flat tilted plane, >0 on wrinkled wall!
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
            K_test = torch.tensor([[60.0, 0.0, 24.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
            # True 3D pinhole plane: 1/Z = a*x + b*y + c -> exact constant 3D normal!
            d_plane = 1.0 / (0.30 + 0.04 * xx + 0.03 * yy)
            d_wrinkle = d_plane + 0.25 * torch.sin(xx * 18.0) * torch.cos(yy * 18.0)
            gt_flat = torch.full((48, 48, 3), 0.5)
            vm_flat = torch.ones((48, 48), dtype=torch.bool)
            l_plane = float(depth_normal_smooth_loss(d_plane, K_test, gt_flat, vm_flat))
            l_wrinkle = float(depth_normal_smooth_loss(d_wrinkle, K_test, gt_flat, vm_flat))
            assert l_plane < 1e-4 and l_wrinkle > l_plane * 100.0 + 0.05, f"Normal smoothness failed: plane={l_plane}, wrinkle={l_wrinkle}"
            torch_detail = f"SE(3) ortho+zero-mean, Bilagrid identity+zero-mean+TV, PGSR normal ({l_plane:.4f} vs {l_wrinkle:.3f})"
        else:
            assert "MCMCStrategy" in t3_src and "PurePyTorchBilagrid" in t3_src and "apply_pose_delta" in t3_src and "depth_normal_smooth_loss" in t3_src

        # 4) Dynamic auto-steps resolver (NO static 36 cap!)
        assert 12000 <= resolve_auto_steps(40, "object", "mcmc") <= 18000
        assert 15000 <= resolve_auto_steps(67, "space", "mcmc") <= 26000
        assert resolve_auto_steps(120, "space", "mcmc") == 26000

        # 5) MODEL mode automatic foreground segmentation (offline OpenCV GrabCut fallback on synthetic bottle!)
        seg_in = tp / "bottle_imgs"
        seg_out = tp / "bottle_masks"
        seg_in.mkdir(exist_ok=True)
        for bi in range(2):
            canvas = np.full((240, 240, 3), (225, 222, 218), dtype=np.uint8)
            cv2.rectangle(canvas, (92, 65), (148, 200), (35, 95, 175), -1)
            cv2.rectangle(canvas, (108, 36), (132, 68), (28, 78, 145), -1)
            cv2.imwrite(str(seg_in / f"bottle_{bi:02d}.jpg"), canvas)
        seg_rep = segment_object_folder(seg_in, seg_out, engine="opencv")
        assert seg_rep["frames"] == 2 and 8.0 <= seg_rep["median_fg_pct"] <= 60.0, seg_rep
        m_img = cv2.imread(str(seg_out / "bottle_00.png"), cv2.IMREAD_GRAYSCALE)
        assert m_img is not None and int(m_img[130, 120]) >= 200 and int(m_img[12, 12]) <= 50, "Bottle foreground/background mask wrong!"

        # 6) Visual Gap Cards (pure black right panel + crisp white Turkish text!)
        card_out = tp / "test_gap_card.jpg"
        _render_gap_card_image(
            seg_in / "bottle_00.jpg",
            {
                "rank": 1, "photo_number": 2, "image_name": "bottle_00.jpg", "orig_file": "bottle_00.jpg",
                "grid_row": 2, "grid_col": 2, "region_tr": "SAĞ ALT", "priority": "YÜKSEK",
                "cell_3d_pts": 1, "neighbor_avg_pts": 34.0, "cell_luma": 28.0, "cell_texture": 22.0,
                "cell_mask_pct": 0.0, "recommended_photos": 3,
                "reason_tr": "Sadece 1 adet 3D nokta var.",
                "instruction_tr": "2. görselin sağ alt kısmını yakından çek.",
            },
            card_out,
            {"scene_label": "MODEL", "registered_frames": 24, "cell_coverage_pct": 81.5, "recommended_extra_frames": 6},
        )
        c_bgr = cv2.imread(str(card_out))
        assert c_bgr is not None and c_bgr.shape == (640, 1040, 3)
        right_panel = c_bgr[:, 530:]
        assert float((right_panel.mean(axis=2) < 12).mean()) > 0.72, "Right panel must be predominantly pure black!"
        assert float((right_panel.mean(axis=2) > 190).mean()) > 0.015, "Right panel must contain crisp white Turkish text!"

        # 7) Phone MEKAN/MODEL + PC Gap Cards + Colab SOTA markers
        idx_src = (ROOT / "yakala_app" / "index.html").read_text(encoding="utf-8")
        app_src = (ROOT / "yakala_app" / "app.js").read_text(encoding="utf-8")
        srv_src = (ROOT / "pc_alici" / "server.py").read_text(encoding="utf-8")
        assert "sceneTypeBtn" in idx_src and "objectGuideBox" in idx_src
        assert "getActiveVideosForExport" in app_src and "sceneType:" in app_src and "worstQuad" in vis_src
        assert "/gap_cards/" in srv_src and "EKSIK_CEKIM_KARTLARI.html" in srv_src
        assert "SCENE_TYPE = \"AUTO\"" in nb_code and "object_segment.py" in nb_code and "visual_gap_cards.py" in nb_code
        record("v60_sota_mcmc_pose_bilagrid_gapcards_model", True, f"{torch_detail}, bottle GrabCut fg={seg_rep['median_fg_pct']}%, black/white Turkish gap card, MEKAN/MODEL UI & PC routes")

        # v6.1 SuperSplat Visual Forensics Fixes: repair_ply + FULL_OPENCV->PINHOLE mask warp + MCMC/aniso/SH0 gamut + pose-opt eval
        from repair_ply import repair_ply as _repair_ply
        from metric_scale import _read_ply_vertices as _rpv, _write_ply_vertices as _wpv

        bad_ply = tp / "bad_supersplat.ply"
        fixed_ply = tp / "fixed_supersplat.ply"
        props_t = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(6)] + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        n_t = 120
        rng_t = np.random.default_rng(7)
        arr_t = np.zeros((n_t, len(props_t)), dtype=np.float32)
        it = {nm: i for i, nm in enumerate(props_t)}
        arr_t[:, it["x"]] = rng_t.normal(0, 1, n_t)
        arr_t[:, it["y"]] = rng_t.normal(0, 1, n_t)
        arr_t[:, it["z"]] = rng_t.normal(0, 1, n_t)
        # Inject exact SuperSplat corridor defects: negative SH0, hot SH0, huge f_rest spikes, bad/zero quats, bloated scale
        arr_t[:, it["f_dc_0"]] = -4.0
        arr_t[0:10, it["f_dc_1"]] = 4.0
        arr_t[:, it["f_rest_0"]] = 2.0
        arr_t[:, it["opacity"]] = 2.5
        arr_t[:, it["scale_0"]] = -3.0
        arr_t[:, it["scale_1"]] = -3.0
        arr_t[:, it["scale_2"]] = -3.0
        arr_t[0, it["scale_0"]] = 4.0
        arr_t[:, it["rot_0"]] = 2.3
        arr_t[5, [it["rot_0"], it["rot_1"], it["rot_2"], it["rot_3"]]] = 0.0
        arr_t[6, it["x"]] = float("nan")
        _wpv(bad_ply, props_t, arr_t)
        rr = _repair_ply(bad_ply, fixed_ply, yup=False)
        assert rr["dropped_invalid_or_invisible"] == 1 and rr["quats_normalized"] >= 115, rr
        assert rr["sh0_negative_clamped"] >= 115 and rr["sh0_hot_clamped"] == 9 and rr["sh_rest_spikes_capped"] >= 115, rr
        p_fx, n_fx, a_fx = _rpv(fixed_ply)
        q_fx = a_fx[:, [it[k] for k in ("rot_0", "rot_1", "rot_2", "rot_3")]]
        qn_fx = np.linalg.norm(q_fx, axis=1)
        assert np.allclose(qn_fx, 1.0, atol=1e-5), f"Quats not unit after repair_ply: [{qn_fx.min()}, {qn_fx.max()}]"
        rgb_fx = 0.5 + 0.28209479177387814 * a_fx[:, [it["f_dc_0"], it["f_dc_1"], it["f_dc_2"]]]
        assert float(rgb_fx.min()) >= -1e-5 and float(rgb_fx.max()) <= 1.021, f"SH0 gamut leak: [{rgb_fx.min()}, {rgb_fx.max()}]"
        fr_fx = np.linalg.norm(a_fx[:, [it[f"f_rest_{i}"] for i in range(6)]], axis=1)
        assert float(fr_fx.max()) <= 1.001, f"f_rest spike leak: {fr_fx.max()}"

        # Verify train_3dgs.py & all 4 notebooks carry v6.1 fixes
        assert "elif args.opacity_entropy > 0 and step >= 500:" in t3_src, "opacity_entropy still colliding with MCMC!"
        assert "aniso_cap = float(args.aniso_cap) if float(args.aniso_cap) > 0 else (5.0 if is_object_mode else 6.5)" in t3_src
        assert "vm_ev = apply_pose_delta(" in t3_src, "eval still using unrefined viewmats!"
        assert "torch.relu(-rgb_dc).mean()" in t3_src
        assert "repair_ply.py" in nb_code
        for nb_name in ("ODA_3DGS_L4.ipynb", "FEEDFORWARD_360_L4.ipynb", "Hibrit_3D_L4.ipynb"):
            assert "repair_ply.py" in (ROOT / "colab" / nb_name).read_text(encoding="utf-8"), f"{nb_name} missing repair_ply.py!"
        record("v61_supersplat_ply_audit_fixes", True, f"repair_ply fixed quats={rr['quats_normalized']}, negSH0={rr['sh0_negative_clamped']}, SHspikes={rr['sh_rest_spikes_capped']}, FULL_OPENCV mask warp, MCMC entropy decoupled, aniso 6.5, pose-opt eval, 4/4 notebooks synced")

        # v6.2 SuperSplat Live-Browser Inspection Fixes:
        #   - SuperSplat v3.10+ auto-applies Rotation(0,0,180) on .ply import -> target_frame='ydown' cancels it EXACTLY upright on Y=0!
        #   - Tame 1.5e-5 razor-thin black needle spikes -> longest/middle <= 8, longest/shortest <= 100, SH_rest <= 1.0
        sp_ply = tp / "needle_test.ply"
        sp_out = tp / "needle_fixed.ply"
        arr_n = np.zeros((40, len(props_t)), dtype=np.float32)
        arr_n[:, it["x"]] = rng_t.normal(0, 0.5, 40)
        arr_n[:, it["y"]] = np.linspace(-2.5, 0.0, 40)  # rough Y-down
        arr_n[:, it["z"]] = rng_t.normal(0, 0.5, 40)
        arr_n[:, it["opacity"]] = 2.0
        arr_n[:, it["scale_0"]] = np.log(0.25)
        arr_n[:, it["scale_1"]] = np.log(1.5e-5)  # razor needle observed in SuperSplat step_55_shot_3!
        arr_n[:, it["scale_2"]] = np.log(0.08)
        arr_n[:, it["rot_0"]] = 1.0
        _wpv(sp_ply, props_t, arr_n)
        rr_n = _repair_ply(sp_ply, sp_out, yup=False, target_frame="ydown", max_aniso_clamp=8.0)
        _, _, a_n = _rpv(sp_out)
        sc_n = np.exp(a_n[:, [it["scale_0"], it["scale_1"], it["scale_2"]]])
        aniso_after = float((sc_n.max(1) / sc_n.min(1)).max())
        assert aniso_after <= 100.1 and rr_n["thin_disks_thickened"] >= 35 and rr_n["needle_spikes_tamed"] == 0, (aniso_after, rr_n)  # 0.25/0.08/1.5e-5 is a wall disk, not a needle
        # Verify R_z(180) * R_z(180) = Identity (right-handed det=+1, floor Y=0 stays Y=0, ceiling -2.7 -> +2.7!)
        Rz180 = np.diag([-1.0, -1.0, 1.0])
        assert abs(float(np.linalg.det(Rz180)) - 1.0) < 1e-9
        pt_floor_ydown = np.array([1.2, 0.0, 3.0])
        pt_ceil_ydown = np.array([1.2, -2.7, 3.0])
        assert abs((Rz180 @ pt_floor_ydown)[1] - 0.0) < 1e-9 and abs((Rz180 @ pt_ceil_ydown)[1] - 2.7) < 1e-9
        assert "--target-frame ydown" in nb_code and "--target-frame yup" in nb_code
        assert "min_sc_floor" in t3_src and "3e-4 * params[\"shN\"].pow(2).mean()" in t3_src
        record("v62_supersplat_z180_convention_and_spikes", True, f"target_frame=ydown cancels SuperSplat Z=180° (det=+1, floor Y=0, ceil +2.7), razor-thin disks thickened ({rr_n['thin_disks_thickened']}/40, max aniso={aniso_after:.2f}), SH_rest<=1.0, train_3dgs min_scale floor")

        # v6.3 Scene Knowledge Pool + RAM/VRAM-aware LLM/VLM Director + Honest Portal Cap + OpenAI-compat /v1 mock test
        import threading as _thr
        from http.server import BaseHTTPRequestHandler as _BRH, HTTPServer as _HS
        from scene_context import CompressedContextCache, build_scene_context, compact_prompt_json
        from llm_director import (
            run_director,
            select_local_4bit_tier,
            validate_director_plan,
        )
        from portal_cap import build_unseen_portals

        # 1) Memory budget tiering across Colab L4 (22/53 GB, 18 GB LLM cap), laptop 8/32 GB, and CPU-only 2/8 GB
        t_l4 = select_local_4bit_tier(20.5, 48.0, prefer_vision=True)
        t_8g = select_local_4bit_tier(7.2, 24.0, prefer_vision=True)
        t_low = select_local_4bit_tier(2.0, 8.0, prefer_vision=True)
        assert t_l4["tier"] == "colab_l4_14b_4bit" and t_l4["model_id"] == "OpenGVLab/InternVL3_5-14B-HF"
        assert t_l4["fallback_text_model"] == "Qwen/Qwen3-14B" and t_l4["gpu_cap_gb"] <= 17 and t_l4["quant"] == "4bit-nf4"
        assert t_8g["tier"] == "balanced_3b_4bit" and t_low["tier"] == "rules_zero_vram"

        # 2) Build synthetic recon folder + user Knowledge Pool + zlib compressed context cache
        ctx_root = tp / "ctx_sess"
        ctx_recon = ctx_root / "recon_3d"
        (ctx_recon / "visual_gap_cards").mkdir(parents=True, exist_ok=True)
        (ctx_root / "session_manifest.json").write_text(
            json.dumps({
                "sceneType": "space",
                "referenceScaleM": 2.75,
                "sceneNotes": {"max_wall_span_m": 11.4, "has_mirror": True, "dark_doorways": "9. gorsel sol kapi", "heritage_strict": True},
            }),
            encoding="utf-8",
        )
        (ctx_recon / "completeness_report.json").write_text(
            json.dumps({
                "overall_score": 88.0,
                "blind_sectors": ["240–270°"],
                "weak_sectors": ["210–240°"],
                "camera_stats": {"total_keyframes": 69, "loop_gap_ratio": 0.85},
                "vertical_bands": {"floor_lt_m20_deg": 4700, "ceiling_gt_p20_deg": 390},
            }),
            encoding="utf-8",
        )
        (ctx_recon / "visual_gap_cards" / "gap_cards_report.json").write_text(
            json.dumps({
                "dynamic_budget": {"cell_coverage_pct": 84.2, "dark_cells": 3, "recommended_extra_frames": 18},
                "cards": [{"rank": 1, "photo_number": 9, "image_name": "p_0008.jpg", "region_tr": "SOL ORTA", "cell_3d_pts": 3, "cell_luma": 31.6, "cell_texture": 23.0, "priority": "YÜKSEK", "instruction_tr": "Sola cevir"}],
            }),
            encoding="utf-8",
        )
        ctx = build_scene_context(ctx_recon, session_dir=ctx_root)
        assert ctx["user_notes"]["ceiling_height_m"] == 2.75 and ctx["user_notes"]["max_wall_span_m"] == 11.4
        assert "severe_ceiling_deficit" in ctx["risk_flags"] and "mirror_reflection_risk" in ctx["risk_flags"] and "uncaptured_dark_doorway" in ctx["risk_flags"]
        zcache = CompressedContextCache(cache_file=tp / "ctx.zlib")
        zstat = zcache.put("scene_context", ctx)
        assert zstat["ratio_x"] >= 1.2 and zcache.get("scene_context")["session_id"] == ctx["session_id"]
        assert len(compact_prompt_json(ctx, max_chars=2500)) <= 2500

        # 3) Strict guardrail clamping & HARD heritage_strict block (no AI-hallucinated walls!)
        bad_llm = {"strategy": "magic", "steps": 999999, "max_side": 9999, "normal_reg": 5.0, "aniso_cap": 99.0, "sh_degree": 9, "portal_cap_mode": "optional_inpaint"}
        clamped = validate_director_plan(bad_llm, ctx)
        assert clamped["strategy"] == "mcmc" and clamped["steps"] == 32000 and clamped["max_side"] == 3200
        assert clamped["normal_reg"] == 0.04 and clamped["aniso_cap"] == 12.0 and clamped["sh_degree"] == 3
        assert clamped["portal_cap_mode"] == "honest_label" and clamped["guardrail_overrides"]

        # 4) OpenAI-compatible /v1/chat/completions mock test (FreeLLMAPI / Ollama protocol + corrupt fallback!)
        mock_mode = {"bad": False}

        class _MockV1(_BRH):
            def log_message(self, *a):
                pass
            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                content = "NOT JSON {{{" if mock_mode["bad"] else json.dumps({
                    "strategy": "mcmc", "steps": 24000, "max_side": 2400, "scene_type": "space",
                    "pose_opt": True, "bilagrid": True, "random_bg": True,
                    "normal_reg": 0.02, "flat_wall_reg": 0.02, "aniso_cap": 6.0, "sh_degree": 2,
                    "use_seed_densify": True, "use_depth_prior": True, "portal_cap_mode": "optional_inpaint",
                    "reasoning_tr": "Test LLM plani.", "capture_actions_tr": ["Tavani cek."],
                })
                body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        msrv = _HS(("127.0.0.1", 0), _MockV1)
        mport = msrv.server_address[1]
        mt = _thr.Thread(target=msrv.serve_forever, daemon=True)
        mt.start()
        try:
            ok_res = run_director("plan", ctx, backend="openai_compat", api_base=f"http://127.0.0.1:{mport}/v1", api_model="mock-llm")
            assert ok_res["backend_used"] == "openai_compat:mock-llm" and ok_res["decision"]["steps"] == 24000
            assert ok_res["decision"]["portal_cap_mode"] == "honest_label"  # heritage guardrail held!
            mock_mode["bad"] = True
            fb_res = run_director("plan", ctx, backend="openai_compat", api_base=f"http://127.0.0.1:{mport}/v1", api_model="mock-llm")
            assert fb_res["backend_used"] == "rules" and fb_res["fallback_note"]
        finally:
            msrv.shutdown()
            msrv.server_close()

        # 5) Critic phase flags dark/drifted/needle defects -> RETRY; healthy -> PASS
        ctx_bad = json.loads(json.dumps(ctx))
        ctx_bad["coverage"]["cell_coverage_pct"] = 92.0
        ctx_bad["post_training"] = {
            "train_report": {"steps": 18000, "test_psnr_db": 17.5, "luma_ratio": 0.78, "final_gaussians": 100000},
            "repair_report": {"sh0_negative_clamped": 12000, "needle_spikes_tamed": 30000},
            "audit_report": {"air_cleanliness_score": 78.0},
        }
        cr_bad = run_director("critic", ctx_bad, backend="rules")
        assert cr_bad["decision"]["verdict"] == "RETRY" and "steps" in cr_bad["decision"]["retry_patch"]
        ctx_ok = json.loads(json.dumps(ctx))
        ctx_ok["coverage"]["cell_coverage_pct"] = 95.0
        ctx_ok["post_training"] = {
            "train_report": {"steps": 22000, "test_psnr_db": 26.4, "luma_ratio": 1.01, "final_gaussians": 200000},
            "repair_report": {"sh0_negative_clamped": 200, "needle_spikes_tamed": 5000},
            "audit_report": {"air_cleanliness_score": 98.5},
        }
        cr_ok = run_director("critic", ctx_ok, backend="rules")
        assert cr_ok["decision"]["verdict"] == "PASS" and cr_ok["decision"]["quality_score_est"] >= 90

        # 6) Honest portal annotations (NO hallucinated walls!) + UI & Colab notebook markers
        portals = build_unseen_portals(ctx_recon, mode="honest_label", out_path=ctx_recon / "unseen_portals.json")
        assert portals["heritage_safe"] is True and portals["count"] == 1 and portals["portals"][0]["authentic"] is False
        assert "wallSpanInput" in idx_src and "heritageStrictChk" in idx_src and "sceneNotes:" in app_src
        assert "/api/scene_context/" in srv_src and "/api/director_plan/" in srv_src
        assert "LLM_MODE = \"auto\"" in nb_code and "llm_director.py" in nb_code and "portal_cap.py" in nb_code and "--aniso-cap" in t3_src
        record("v63_scene_context_llm_director_mem_orchestrator", True, f"InternVL3.5-14B-HF/Qwen3-14B tiers (cap<=17GB), zlib {zstat['ratio_x']}x, heritage guardrail locked, /v1 mock+fallback OK, critic RETRY/PASS, honest portals, APK v3.5.0 & PC UI")

        # v6.4 Critic Patch Clamping, HF Cache, True Image-Plane Roll Math & Mask Upper-Finger Check
        from llm_director import validate_critic_output as _vco
        bad_cr = {"verdict": "RETRY", "quality_score_est": 999, "retry_patch": {"steps": 999999, "aniso_cap": 0.1, "normal_reg": 9.9, "sh_degree": 7, "evil_key": "rm -rf /"}}
        clean_cr = _vco(bad_cr, ctx)
        assert clean_cr["quality_score_est"] == 100 and clean_cr["retry_patch"]["steps"] == 32000
        assert clean_cr["retry_patch"]["aniso_cap"] == 4.0 and clean_cr["retry_patch"]["normal_reg"] == 0.04 and clean_cr["retry_patch"]["sh_degree"] == 3
        assert "evil_key" not in clean_cr["retry_patch"]
        assert "AutoModelForImageTextToText" in (ROOT / "hybrid" / "llm_director.py").read_text(encoding="utf-8")
        assert "rights_arr @ up_unit" in (ROOT / "hybrid" / "scene_context.py").read_text(encoding="utf-8")
        assert "director_summary" in srv_src and "director_critic.json" in srv_src
        assert "timm" in nb_code and "hf_cache" in nb_code and "transformers>=4.55.0" in nb_code and "38 * (1024**3)" in nb_code
        record("v64_internvl35_14b_hf_and_gap_fixes", True, "InternVL3_5-14B-HF (AutoModelForImageTextToText) + Qwen3-14B fallback, critic retry_patch clamped, true image-plane roll check, HF Drive cache, PC director badge")

    for name, proc in parts.items():
        out, _ = proc.communicate(timeout=600)
        lines = [m for m in map(re.compile(r"\[?(PASS|FAIL)\]? (.+)").fullmatch, out.splitlines()) if m]
        for m in lines:
            chk, _, detail = m[2].partition(": " if m[0][0] == "[" else " | ")
            record(chk, m[1] == "PASS", detail[:180])
        if proc.returncode != 0 or not lines:
            print(out[-4000:])
            record(name, False, f"exit code {proc.returncode}")

    # 5) Collect real local artifacts summary if present
    artifact_rows = []
    sess_root = ROOT / "gelen_oturumlar"
    if sess_root.is_dir():
        for comp in sorted(sess_root.rglob("completeness_report.json")):
            d = json.loads(comp.read_text(encoding="utf-8"))
            cs = d.get("camera_stats", {})
            artifact_rows.append(
                f"| `{comp.parent.name}` | {cs.get('registered_frames')}/{cs.get('total_keyframes')} | {cs.get('mean_reproj_px')} px | **{d.get('overall_score')}/100** |"
            )

    md = [
        "# Hibrit 3D Yakala — Otomatik Benchmark Raporu",
        "",
        "| Kontrol | Durum | Detay |",
        "|---|---|---|",
        *[f"| `{r['check']}` | {'✅' if r['ok'] else '❌'} | {r['detail']} |" for r in results],
    ]
    if artifact_rows:
        md += ["", "## Yerel Gerçek Veri Sonuçları", "", "| Model | Kayıtlı Kare | Ortalama Hata | Skor |", "|---|---:|---:|---:|", *artifact_rows]
    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "LATEST_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved: {out_dir / 'LATEST_REPORT.md'}")
    if not all(r["ok"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
