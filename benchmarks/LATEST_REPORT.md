# Hibrit 3D Yakala — Otomatik Benchmark Raporu

| Kontrol | Durum | Detay |
|---|---|---|
| `py_compile` | ✅ | 48 Python files |
| `colab_notebooks` | ✅ | 4 notebooks valid JSON |
| `js_syntax` | ✅ | 4 JS files |
| `metric_scale_ransac` | ✅ | RMSE=0.0 cm, inliers=120 |
| `compress_splat` | ✅ | splat=9.49x, sh0=4.42x |
| `export_mesh_glb` | ✅ | 400 tris, 0.01 MB |
| `prune_ply` | ✅ | 300/300 kept; free-space carved 22 floaters |
| `imu_preintegration` | ✅ | 90 deg test -> 90.00 deg, pairs=1 |
| `mask_occluders` | ✅ | 3 mixed-size frames OK |
| `camera_model_select` | ✅ | 5 distortion models OK |
| `multiview_check` | ✅ | COLMAP track verifier ready |
| `space_carve_audit_sim3_tsdf` | ✅ | audit=100.0/100, Sim3 s=1.8000 (21/25), merge_submaps & TSDF ready |
| `v4_security_and_scale_cfg` | ✅ | Origin IP allowlist (spoof blocked) + dynamic ceiling height OK |
| `floorplan_svg` | ✅ | 4.08x3.11 m (12.7 m2), 3.5 KB |
| `equirect_split_360` | ✅ | indoor8 cov=100.0%, 8 views, seam_diff=1.27 |
| `feedforward_prep` | ✅ | L4 cap=181 views, reg=2/3 (NaN dropped), fx=200px, pts=64, traversal blocked |
| `v45_full_audit_guards` | ✅ | SVG XML esc, zero-quat guard, dashboard+viewer JS OK |
| `v5_virtual_museum` | ✅ | 5/5 snapped, 25 glossary, minimap=154 pts, offline=0.17 MB, museum JS+matte CSS OK |
| `v51_mesh_lod_and_proposer` | ✅ | QEM LOD 5832->1080 tris (3.49x, u16), auto-proposed 4 hotspots |
| `v52_campus_quiz_and_2d_fallback` | ✅ | quiz=5/5 grounded, 2-room campus=0.2 MB (bidirectional portals), 2D Plan fallback + Colab synced |
| `v53_audit_regression_guards` | ✅ | VEC4 RGBA, NaN-safe LOD, 4-wall minimap, bad quiz, BCE era, unique campus IDs |
| `v54_glossary_and_booklet` | ✅ | glossary=48 terms, A4 booklet=39.5 KB (SVG map + quiz key), timeline + print UI OK |
| `v55_pano_depth_align` | ✅ | indoor8 seam/pole err 0.978->0.001 (6 ring + 12 pole edges) |
| `v56_turkish_and_edge_guards` | ✅ | Turkish collation (booklet A-Z), trSlug+dedup IDs, Escape/campus reset, offline print parity, server 4MB+corrupt-JSON guards |
| `v57_corridor_pipeline_guards` | ✅ | 50Hz antibanding, 160x120 chroma+dir-blur vision.js, Visual-Loop+8deg tri, halo-free enhance (flat std 0.0->0.0), corridor TSDF & median-axis pruner |
| `v58_drift_brightness_sync_guards` | ✅ | Zero-mean exposure, unit quats, mask-safe SSIM, --random-bg, undistort-synced Colab (auto-steps/2400/absgrad), 4/4 notebooks AST OK, clock-direction coverage advisor |
| `v60_sota_mcmc_pose_bilagrid_gapcards_model` | ✅ | SE(3) ortho+zero-mean, Bilagrid identity+zero-mean+TV, PGSR normal (0.0000 vs 0.530), bottle GrabCut fg=14.8%, black/white Turkish gap card, MEKAN/MODEL UI & PC routes |
| `v61_supersplat_ply_audit_fixes` | ✅ | repair_ply fixed quats=119, negSH0=119, SHspikes=119, FULL_OPENCV mask warp, MCMC entropy decoupled, aniso 6.5, pose-opt eval, 4/4 notebooks synced |
| `v62_supersplat_z180_convention_and_spikes` | ✅ | target_frame=ydown cancels SuperSplat Z=180° (det=+1, floor Y=0, ceil +2.7), needle spikes tamed (40/40, max aniso=8.00), SH_rest<=0.28, train_3dgs min_scale floor |
| `v63_scene_context_llm_director_mem_orchestrator` | ✅ | InternVL3.5-14B-HF/Qwen3-14B tiers (cap<=17GB), zlib 1.72x, heritage guardrail locked, /v1 mock+fallback OK, critic RETRY/PASS, honest portals, APK v3.5.0 & PC UI |
| `v64_internvl35_14b_hf_and_gap_fixes` | ✅ | InternVL3_5-14B-HF (AutoModelForImageTextToText) + Qwen3-14B fallback, critic retry_patch clamped, true image-plane roll check, HF Drive cache, PC director badge |

## Yerel Gerçek Veri Sonuçları

| Model | Kayıtlı Kare | Ortalama Hata | Skor |
|---|---:|---:|---:|
| `recon_3d` | 75/96 | 1.0128 px | **89.6/100** |
| `recon_3d_v2` | 78/96 | 0.9615 px | **90.8/100** |
| `recon_res_1600` | 67/69 | 0.8512 px | **91.3/100** |
