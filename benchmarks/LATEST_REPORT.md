# Hibrit 3D Yakala — Otomatik Benchmark Raporu

| Kontrol | Durum | Detay |
|---|---|---|
| `py_compile` | ✅ | 65 Python files |
| `colab_notebooks` | ✅ | 4 notebooks valid JSON |
| `js_syntax` | ✅ | 6 JS files |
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
| `floorplan_svg` | ✅ | 4.0x3.0 m (12.0 m2), 3.3 KB |
| `equirect_split_360` | ✅ | indoor8 cov=100.0%, 8 views, seam_diff=1.27 |
| `feedforward_prep` | ✅ | L4 cap=181 views, reg=2/3 (NaN dropped), fx=200px, pts=64, traversal blocked |
| `v45_full_audit_guards` | ✅ | SVG XML esc, zero-quat guard, dashboard+viewer JS OK |
| `v5_virtual_museum` | ✅ | 5/5 snapped, 25 glossary, minimap=154 pts, offline=0.2 MB, museum JS+matte CSS OK |
| `v51_mesh_lod_and_proposer` | ✅ | QEM LOD 5832->1080 tris (3.49x, u16), auto-proposed 4 hotspots |
| `v52_campus_quiz_and_2d_fallback` | ✅ | quiz=5/5 grounded, 2-room campus=0.23 MB (bidirectional portals), 2D Plan fallback + Colab synced |
| `v53_audit_regression_guards` | ✅ | VEC4 RGBA, NaN-safe LOD, 4-wall minimap, bad quiz, BCE era, unique campus IDs |
| `v54_glossary_and_booklet` | ✅ | glossary=48 terms, A4 booklet=30.9 KB (SVG map + quiz key), timeline + print UI OK |
| `v55_pano_depth_align` | ✅ | indoor8 seam/pole err 0.978->0.001 (6 ring + 12 pole edges) |
| `v56_turkish_and_edge_guards` | ✅ | Turkish collation (booklet A-Z), trSlug+dedup IDs, Escape/campus reset, offline print parity, server 4MB+corrupt-JSON guards |
| `v57_corridor_pipeline_guards` | ✅ | 50Hz antibanding, 160x120 chroma+dir-blur vision.js, Visual-Loop+8deg tri, halo-free enhance (flat std 0.0->0.0), corridor TSDF & median-axis pruner |
| `v58_drift_brightness_sync_guards` | ✅ | Zero-mean exposure, unit quats, mask-safe SSIM, --random-bg, undistort-synced Colab (auto-steps/2400/absgrad), 4/4 notebooks AST OK, clock-direction coverage advisor |
| `v60_sota_mcmc_pose_bilagrid_gapcards_model` | ✅ | SE(3) ortho+zero-mean, Bilagrid identity+zero-mean+TV, PGSR normal (0.0000 vs 0.530), bottle GrabCut fg=14.8%, black/white Turkish gap card, MEKAN/MODEL UI & PC routes |
| `v61_supersplat_ply_audit_fixes` | ✅ | repair_ply fixed quats=119, negSH0=119, SHspikes=119, FULL_OPENCV mask warp, MCMC entropy decoupled, aniso 6.5, pose-opt eval, 4/4 notebooks synced |
| `v62_supersplat_z180_convention_and_spikes` | ✅ | target_frame=ydown cancels SuperSplat Z=180° (det=+1, floor Y=0, ceil +2.7), razor-thin disks thickened (40/40, max aniso=100.00), SH_rest<=1.0, train_3dgs min_scale floor |
| `v63_scene_context_llm_director_mem_orchestrator` | ✅ | InternVL3.5-14B-HF/Qwen3-14B tiers (cap<=17GB), zlib 1.72x, heritage guardrail locked, /v1 mock+fallback OK, critic RETRY/PASS, honest portals, APK v3.5.0 & PC UI |
| `v64_internvl35_14b_hf_and_gap_fixes` | ✅ | InternVL3_5-14B-HF (AutoModelForImageTextToText) + Qwen3-14B fallback, critic retry_patch clamped, true image-plane roll check, HF Drive cache, PC director badge |
| `v68_cekim bos duvar dokusuz, desenli duvar dokulu` | ✅ | {"blank": 0, "warm": 0, "wall": 100} |
| `v68_cekim el uyarisi yalniz elde` | ✅ | {"a": false, "b": false, "a_turned": false, "other": false, "blank": false, "warm_wall": false} |
| `v68_cekim canli YUV karesi fotografla ayni olculuyor` | ✅ | {"score": 0.999990783609673, "texture": 0} |
| `v68_cekim eslestirici ortak yuzeyi buluyor, yabanciyi baglamiyor` | ✅ | {"step": 191, "turned": 323, "other": 3, "blank": 0} |
| `v68_cekim kabul/ret kapisi (duz tavan bulanik sayilmaz)` | ✅ | 21 durum |
| `v68_cekim iki retten sonra saklama hakki, yer/lens degisince sifirlanir` | ✅ | {"first": false, "second": true, "moved": false, "lens": false} |
| `v68_cekim ortusme - ters yone bakan, baska lens ve kopuk kare sayilmaz` | ✅ | {"near": 188, "facingAway": 0, "otherLens": null, "unlinked": 5} |
| `v68_cekim kopuk kare kopru fotografla baglanir` | ✅ | {"freed": 1, "now": false, "still": 0} |
| `v68_cekim kapsama egime gore duzeltilir ve eksikleri soyler` | ✅ | {"leaning": 1, "up": 0, "down": 2, "full": 36, "fullGaps": 0, "part": ["Tavan hiç çekilmedi", "Zemin: arka, sol taraf eksik"], "forced": {"rows": [0, 0, 0], "strong": 0, "weak": 12 |
| `v68_cekim yerinde donus uyarisi` | ✅ | {"still": true, "stepped": false, "small": false} |
| `v68_cekim lens sirasi - once genis, sonra ana lens` | ✅ | {"early": "ultra", "detail": "wide", "noUltra": true, "done": true, "passes": "skeleton,detail,skeleton,object"} |
| `v68_cekim oda hedefi 120 kare - iki genis tur, sonra yakin cekim` | ✅ | {"two": ["0>ultra", "0|1. tur, göğüs hizası: her adımda dur, çek", "40|2. tur, baş hizası: telefonu kaldır, aynı yolu yürü", "80>wide", "80|Ayrıntı: duvar, kapı ve tabloları 1-2 m' |
| `v68_cekim sayac her turda 40'a sayar, eksik yon varken tur bitmez` | ✅ | {"two": ["0>ultra", "0|1. tur, göğüs hizası: her adımda dur, çek", "40|2. tur, baş hizası: telefonu kaldır, aynı yolu yürü", "80>wide", "80|Ayrıntı: duvar, kapı ve tabloları 1-2 m' |
| `v68_cekim eski cekim duruyorsa sorar, cekim surerken ya da cevaptan sonra sormaz` | ✅ | {"yesterday": true, "stillShooting": false, "answered": false, "askedLongAgo": true, "empty": false, "noTime": false, "clockBack": false, "next": "room", "object": ""} |
| `v68_cekim tek seferde tek yonerge, oncelik sirali` | ✅ | {"calm": null, "all": "Çok hızlı dönüyorsun. Dur, yavaşla.", "person": "Kadrajda biri var. Çıkmasını bekle.", "spin": "Yerinde dönüyorsun. Bir adım yana kay, sonra çek.", "wall": " |
| `v68_cekim silmek iki dokunus ister, titreyen parmak silmez` | ✅ | {"one": "0 Sil?", "two": "1 Sil?,×", "bounce": "0 Sil?,Sil?", "late": "0 Sil?,Sil?"} |
| `v68_cekim karanlik uyarisi cekimden once gelir` | ✅ | Çok karanlık. Işığı aç ya da aydınlık tarafa dön. |
| `v68_cekim tarayici yon acilari` | ✅ | [0, 0, 90, 35, -40] |
| `v68_cekim surum ve cevrimdisi dosya listesi tutarli` | ✅ | vision.js, matcher.js, capture_logic.js, zip.js, app.js |
| `v68_cekim odak asla dondurulmuyor, seri cekimde kare dusmuyor` | ✅ | AF acik, ImageReader = seri + 2 |
| `v68_cekim video isigi izler - foto kilidi kayda tasinmaz` | ✅ | yalniz renk kilitli |
| `v68_cekim telefon puani lensle dusmez` | ✅ | en iyi lensin puani kalir |
| `v68_cekim isik kilidi karanlikta kurulmaz, cekim de onu beklemez` | ✅ | kilit ve bekleme ayni kosulda |
| `v68_cekim uyari cikinca dugmeler yerinden oynamaz` | ✅ | sceneTypeBtn lensToggleBtn lockToggleBtn ghostToggleBtn ringToggleBtn tourToggleBtn switchCamBtn quickImportInput qualityToggleBtn |
| `v68_cekim galeri kucuk resimleri yalniz gorununce yukler, silme dugmeleri onaylidir` | ✅ | 5 kullanim |
| `v68_cekim yeni oda eskisini silmez - saklama ve bosaltma tek islemde` | ✅ | once sakla, sonra bosalt |
| `v68_cekim galeri tam boy fotograf acmaz` | ✅ | kucuk resim telefonda uretilir |
| `v68_cekim hayalet kare yalniz ayni lensten gelir` | ✅ | baska lensin karesi hizalamayi yaniltir |
| `v68_cekim Java pozlama plani` | ✅ | {"dim": "10.00 1200 0.77 false 0.00 manual", "bright": "2.00 100 0.15 false 0.00 manual", "fast": "4.88 2458 1.50 false 0.00 manual", "tele": "4.77 2513 1.50 false 0.00 manual", "d |
| `v68_cekim Java jiroskop yalniz pozlama anini sayiyor` | ✅ | {"gyroBefore": "0.0", "gyroDuring": "2.0000000101204756", "gyroRolling": "1.000000005060238", "gyroMissing": "-1.0"} |
| `v68_cekim Java tam cozunurluk netlik` | ✅ | {"sharp": [496.0, 3.12, 3.15, 30.15, 3.12, 4.55], "soft": [519.0, 8.95, 9.19, 10.83, 8.92, 8.97], "smear": [516.0, 3.12, 3.18, 26.64, 3.12, 21.43], "plain": [0.0, 0.0, 0.0, 0.0, 0. |
| `v68_cekim Java en net kare secimi` | ✅ | 2 1 2 / 4 5 6 |
| `v68_cekim Java isik kilidi, bolge ve adim` | ✅ | kilit karesi 31, bolge false false false true, adim 0 6 |
| `v68_cekim Java karanlikta isik ve renk kilitlenmez` | ✅ | true true false false true false |
| `v68_cekim Java canli kare, yon ve odak uzakligi` | ✅ | 200 60 100 160 / 0 0 0 0 40 / 3333 3400 3333 |
| `v687_dense_replace` | ✅ | 16 cm / 2.7 derece kayik foto 0.08 cm'ye indi, kayip foto 0.15 cm ile yerlesti, digerleri yerinde |
| `v687_independent_judge` | ✅ | 50 ciftte 3 px'ten uzak olan 7 -> 0; ters yon reddedildi |
| `v687_no_silent_download` | ✅ | model yoksa indirmeden atlandi (model dosyalari bilgisayarda yok) |
| `v684_free_view` | ✅ | tam 52.44 dB, delik %5.67 ve sis %3.26 goruldu, 256 eksik nokta yalniz delige eklendi |
| `v684_phone_direction` | ✅ | yatik/egik 0.00 derece hata, tarayici acilari kullanilmadi |
| `v684_pair_guard` | ✅ | 320/400 dogru eslesme kaldi, tekrar eden desen ve ters yon elendi |
| `v684_misplaced_photos` | ✅ | ters duvara yerlesen 11 fotograf ve onlari tutan 2 sahte bag bulundu, dogru dizide alarm yok |
| `v684_dropped_photos` | ✅ | cikarilan 2 fotograf kamera seciminden sonra geri gelmedi, temiz tur yanlis iceren tura tercih edildi |
| `v68_museum_text` | ✅ | 3 özet cümle ortasında kesilmiyor, sözlük 6 yanlış eşleşmeyi eliyor, 7 doğruyu buluyor |
| `v68_museum_old_browser` | ✅ | 2017 sonrası sözdizimi/CSS yok; ana betik çalışmazsa sade sayfa eserleri ve boşlukları gösteriyor |
| `v68_museum_no_invented_content` | ✅ | gerçek oturumda 0/5 örnek eser, 5 taslak nokta, 2 oda geçişi yalnızca listede |
| `v68_museum_unseen_and_size` | ✅ | 1/2 boşluk 8 cm hatayla yerinde, yeri bilinmeyen yalnızca listede; SVG=harita=kitapçık 4.99x3.99 m (tahmini) |
| `v68_museum_splat` | ✅ | ortak konum kanıtlandı (tarayıcı çözümü p95 3 mm), 18 cm kaymış ve raporsuz splat ayrı gösteriliyor, hızlı cihaz 521 bin parçanın tamamına çıkıyor, yavaş cihaz 100 binde kalıyor |
| `v68_sh_rotates_with_scene` | ✅ | renk hatasi 1.1e-07 (dondurulmezse 5.68) |
| `v68_quality_gate` | ✅ | zararsiz temizlik kabul, silinen duvar reddedildi (fotografla uyum 14.02 dB dustu; delik orani %8.6 artti; en kotu karede 14.1 dB kayip) |
| `v68_audit_sees_missing_walls` | ✅ | hava=75.0 ama genel=4.7 |
| `v68_repair_keeps_walls` | ✅ | 6/6 buyuk duvar diski korundu, 1/1 gercek igne kisaltildi |
| `v68_repair_leaves_trained_splats` | ✅ | 576 ince disk ve aciya bagli renk degismedi (fark 0e+00) |
| `v68_prune_by_visible_weight` | ✅ | yeni: 575 splat (duvar durdu), opaklik esigi: 200 |
| `v68_track_gains` | ✅ | nokta renk farki %11.31 -> %0.23 |
| `v68_lens_groups` | ✅ | 3 grup: {'a': (719, True), 'b': (1075, True), 'c': (1360, False)} |
| `v68_critic_rejects_v66_case` | ✅ | 12.72 dB teslim -> RETRY 40/100 (eskiden PASS 85) |
| `v68_finer_training_photos` | ✅ | 160x120 -> 240x180, kamera ve noktalar ayni oranda |
| `v68_old_checkpoint_not_resumed` | ✅ | ayni tarif surer; eski opaklik ayari / baska foto / baska poz sifirdan baslar |
| `v68_synthetic_room_loads` | ✅ | 36 fotograf, 3861/3861 nokta |
| `v68_mesh_from_model_depth` | ✅ | duvara uzaklik ortanca 0.3 cm, %95 1.2 cm, destek 0.753, kapsanmayan duvarda %0.4 yuzey |
| `v68_museum_alignment_dense_model` | ✅ | dogru yer kazanc -0.101, kaymis yerler [0.024, 0.525, 0.552] |
| `v68_warm_wall_is_not_a_finger` | ✅ | 3B noktasiz leke maskelendi (%13), noktali duvar korundu |
| `v68_people_detector_plus_model` | ✅ | el gizli kaldi, askidaki mont geri acildi, hic gorulmeyen yer uydurulmadi |
| `v684_carpet_is_not_a_person` | ✅ | 0.26 puanli hali elendi, 0.33 puanli kol kaldi |
| `v68_fixed_details_mean_real_object` | ✅ | sabit desen 771 nokta, hareketli desen 0 |
| `v68_broken_weights_purged` | ✅ | 2 bozuk silindi, 1 saglam korundu |
| `v68_same_holdout_for_two_maps` | ✅ | ayni sinav fotograflari: p00, p08, p17 |

## Yerel Gerçek Veri Sonuçları

| Model | Kayıtlı Kare | Ortalama Hata | Skor |
|---|---:|---:|---:|
| `recon_3d` | 75/96 | 1.0128 px | **89.6/100** |
| `recon_3d_v2` | 78/96 | 0.9615 px | **90.8/100** |
| `recon_res_1600` | 67/69 | 0.8512 px | **91.3/100** |
