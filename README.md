# Hibrit 3D Yakala

[![Tek Tık 3DGS L4](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhammedaliaka/hibrit-3d-yakala/blob/main/colab/TEK_TIK_3DGS.ipynb) **⭐ ÖNERİLEN — Tek Dosya (`TEK_TIK_3DGS.ipynb`: hem hazır `sparse/0` hem ham ZIP!)**  
[![ODA 3DGS L4](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhammedaliaka/hibrit-3d-yakala/blob/main/colab/ODA_3DGS_L4.ipynb) **Hazır `sparse/0` → 3DGS (`ODA_3DGS_L4.ipynb`)**  
[![Hibrit 3D L4](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muhammedaliaka/hibrit-3d-yakala/blob/main/colab/Hibrit_3D_L4.ipynb) **Uçtan uca ZIP → COLMAP FUSED → 3DGS (`Hibrit_3D_L4.ipynb`)**

Uçtan uca **mobil 3D çekim → Wi-Fi PC alıcı → `FUSED` hibrit 3D rekonstrüksiyon → Google Colab `L4` 3DGS** sistemi.
Tek repoda toplanmış, **Python 3.12 / PyTorch 2.6–2.11 / torchvision 0.18–0.26 / NumPy 2.x / pycolmap 4.2.1** uyumluluk yamaları uygulanmış ve gerçek cihazda (**Redmi Note 13 Pro+ 5G `Camera2 LEVEL_3`** + **RTX 3070 Ti 8 GB**) doğrulanmıştır.

## Bileşenler

| Klasör | Açıklama |
|---|---|
| `yakala_app/` | Mobil çekim arayüzü **v2.0** (fotoğraf kümeleme, köprü/bulanıklık/düz duvar kontrolü, hayalet hizalama, **12×3 = 36 hücreli 360° kubbe radarı**, **`HD ↔ 4K` anahtarı**, canlı **döngü kapanış uyarısı**, otomatik yeni küme önerisi, **`📏 Bilinen Ölçü (m)`** ölçek referansı) |
| `android_apk/` | Bağımsız **Native `Camera2` v2.0.0** Android APK kaynağı (`build_apk.ps1`, Gradle gerekmez): **`1x` (`4080×3060`, `f=6.14 mm`) + gizli `0.6x` ultra-geniş (`3264×2448`, `f=1.65 mm`)**, **`AF/AE/AWB` kilidi**, **EIS kapalı**, **`1080p H.264 20 Mbps` ↔ `4K HEVC 40 Mbps`**, **akıllı net deklanşör**, **gerçek `400 Hz` IMU `.csv` kaydı** (videoyla senkron), **`TYPE_ROTATION_VECTOR` pusula azimutu**, **UDP `8444` + LAN taramalı otomatik PC bulma**, sıfır-RAM diskten ZIP aktarımı |
| `pc_alici/` | Yerel **HTTPS (`8443`) + UDP keşif (`8444`)** alıcı sunucusu (`server.py` / `BASLAT_PC_ALICI.bat`), zip-slip koruması, OpenCV `RootSIFT` küme-arası köprü doğrulama paneli (`/pc`) |
| `hybrid/` | Kanıtlanmış **`FUSED` rekonstrüksiyon** modülleri: `reconstruct_video_local.py`, `hybrid_fused.py`, `hybrid_gpu_lightglue.py`, `hybrid_refine.py`, `adaptive_keyframes.py`, `submap_sim3.py`, `diagnose.py` |
| `enhancers/` | `COLMAP` **sonrası** güvenli netleştirme / büyütme sarmalayıcısı (`enhance_frames.py`) + **`compat_patch.py`** (`torchvision.transforms.functional_tensor`, `torch.load(weights_only=False)`, NumPy 2.x yamaları) |
| `vendor/` | Yamalanmış açık kaynak restorasyon kodları (**orijinal `LICENSE` dosyaları korunmuştur**): `NAFNet`, `Real-ESRGAN`, `Restormer` |
| `colab/` | Tek tıkla hazır **Google Colab `L4`** notebook'ları: `ODA_3DGS_L4.ipynb` (hazır `sparse/0` → `.ply`) ve `Hibrit_3D_L4.ipynb` (uçtan uca) |

## Uygulanan Uyumluluk Düzeltmeleri
1. **`pycolmap 4.2.1` API:** `BundleAdjustmentOptions.ceres.*`, `is_solution_usable()`, `pc.Database.open(...).close()` ön-oluşturma ve `pc.verify_matches()` entegrasyonu.
2. **Çakışma-duyarlı Union-Find:** İki farklı kümenin ortak kare üzerinden yanlış birleşmesini ve track kaybını önler.
3. **Kare-piksel (`fx = fy`) ultra-geniş ön-kalibrasyon:** `4:3` sensörden `16:9` kırpılmış videoda doğru `OPENCV` odak uzunluğu (`f=1.65 mm → 719.3 px` öncülü; COLMAP çözümü `731.2 / 729.0 px`).
4. **Restorasyon kütüphane yamaları:** `NumPy 2.x` takma adları (3 dosya düzeltildi), `torchvision >= 0.18` `functional_tensor` köprüsü ve `PyTorch 2.6+` `torch.load(weights_only=False)` (`17` çağrı noktası koruma altında).
5. **Android 15 `edge-to-edge` + `127.0.0.1` loopback aktarımı:** `WindowInsets` güvenli boşluğu, `z-index` düzeltmesi, kendi kendine yükleme kilidi ve otomatik PC bulma.

## Hızlı Başlangıç
1. **PC Alıcı:** `pc_alici/BASLAT_PC_ALICI.bat`
2. **Android APK Derle:** `android_apk/build_apk.ps1` (`Android SDK 35` + `JDK 21`)
3. **Yerel GPU 3D Oda Çıkar:**
   ```bash
   python hybrid/reconstruct_video_local.py gelen_oturumlar/<oturum_klasoru> --frames 96 --max-side 1600
   ```
4. **Çekim Sonrası Güvenli Netleştirme (yalnızca `sparse/0` çözüldükten sonra!):**
   ```bash
   python enhancers/enhance_frames.py <girdi_images> <cikti_images> --mode unsharp
   ```

## Ölçülen Gerçek Sonuçlar
- **`Office-Library` (72 kare, `RTX 3070 Ti`):** Ham `VGGT-Omega` `3.321 px` → **`FUSED`** **`0.698 px`** (medyan `0.588 px`), **`4,861` temiz 3D nokta**, **`249` loop track**, `0.977 GiB` VRAM.
- **Gerçek Oda Videosu (`Redmi Note 13 Pro+ 5G`, `0.6x` ultra-geniş `20 Mbps` H.264, `47.6 sn`):**
  - `v1` (`6 fps` örnekleme): `75/96` kare, `6,481` nokta, `1.013 px`, skor **`89.6 / 100`**.
  - `v2` (**tam `30 fps` tarama + 2-anchor `OPENCV` BA**): **`78/96` kare**, **`6,711` nokta**, **`0.962 px` alt-piksel** (medyan `0.933 px`, `CHOLMOD` uyarısı `0`!), skor **`90.8 / 100`**.
  - **`3DGS` (`TEK_TIK_3DGS.ipynb`, `NVIDIA L4 22 GB`):** `609,476` Gaussian, **`29.88 dB PSNR`** (tepe `33.66 dB`), `144.15 MB` → **`prune_ply.py`** ile **`115.56 MB`** (`-28.59 MB` / `120,866` hayalet temizlendi).
  - **`v2` Ultra+Maskeli Paket (`19.95 MB`):** `enhance_frames.py` ile **`2.12×` keskinlik / `-20%` gürültü** + `mask_occluders.py` ile **`78/78`** otomatik el/parmak maskesi (`0%` koltuk/duvar kaybı, `frame_0038`'de dev kolu %18 hassas maskeledi!).

## Eklenen Yeni Mimari Araçları
- `hybrid/mask_occluders.py` — `0.6x` lens kenarına giren el/parmak/kılıf engellerini bulanıklık + ten tonu + alt-kenar bağlantısıyla otomatik maskeler (`occlusion_preview.jpg` görsel kanıtıyla).
- `hybrid/analyze_completeness.py` — `360°` açısal kapsama (`12×30°`), dikey (zemin/duvar/tavan), kamera yörüngesi/döngü kapanışı ve `.ply` sağlığı analizi (`EKSIKLIK_ANALIZ_RAPORU.html`).
- `hybrid/prune_ply.py` — `NaN/Inf`, görünmez hayalet (`opacity < 0.05`) ve aşırı şişmiş bulut temizleyici.
- `hybrid/train_3dgs.py` — Sıfır `gsplat/examples` bağımlılığı; `PINHOLE`-duyarlı (kullanılmayan `OPENCV` kamera girdilerini atlar), maske destekli (`--mask-dir`), **Depth Anything V2 ölçek-bağımsız korelasyon kaybı (`--depth-dir`)**, **kare bazlı pozlama dengeleme (`--exposure-comp`, PLY temiz kalır)**, **`--absgrad`**, ölçek-bağımsız `--scale-reg` ve otomatik temizleme + `clean_psnr_db` raporlama.
- `hybrid/depth_priors.py` — Açık lisanslı (`Apache-2.0`) **`depth-anything/Depth-Anything-V2-Small-hf`** ile kare başına ters-derinlik prior (`.npy`) üretici (düz beyaz duvar/tavanları düzleştirir).
- `hybrid/metric_scale.py` — `COLMAP sparse/0` (`pycolmap 4.2.1 Sim3d.transform`) ve INRIA 3DGS `.ply` (`xyz * s`, `log_scale += log(s)`) dosyalarını gerçek metre ölçeğine (`--floor-to-ceiling-m` / `--known-span-m`) kalibre eder.
- `enhancers/ai_restore.py` — Sıfır-`basicsr` **`Restormer` + `Real-ESRGAN x2`** + **seçici bulanıklık filtresi (`--only-blurry-below`)** (net kareleri dokunmadan kopyalar, ~5× daha hızlı!).

## v2.0 Doğrulama Özeti (Redmi Note 13 Pro+ 5G `HM59FYLJEY59M7O7` + `RTX 3070 Ti`)
- **APK `v2.0.0` (`versionCode=9`, `69 KB`):** `has4k: true` → **`3840×2160 HEVC 40 Mbps`** (`2.5 sn` = `11.40 MB`, `OpenCV` `29.9 fps` `72/72` kare çözümlendi), **akıllı net deklanşör** (`?smart=1`, `4080×3060`), **`401.6 Hz` gerçek IMU `.csv`** (`1,004` jiroskop örneği / `502` CSV satırı), **0 fatal `logcat` hatası**.
- **IMU Destekli `reconstruct_video_local.py` & PC Paneli (`/pc`):** `videos/*_imu.csv` ile hızlı dönüş (rolling-shutter) cezalı kare seçimi, `4K HEVC` / `IMU` / `kubbe` / `döngü` rozetleri ve **`POST /api/scale/<id>`** tek tıkla metrik kalibrasyon (`ODA_3DGS_METRIK.ply` + `sparse_metric/`).
- **Gerçek Oda Metrik & Düzlem Kalibrasyonu (`ODA_3DGS_TEMIZ.ply`, `488,610` Gaussian):** `--level-gravity` ile **`9.9°` eğiklik düzeltildi** (`up_after = [0, -1, 0]`, `quat_norm = [1.0, 1.0]`, **`0` NaN/Inf**), taban `Y ≈ 0` eksenine oturdu, `31.428 → 2.70 m` (`s=0.08591`, oda ölçüsü **`3.08 × 2.59 × 4.29 m`**). Ayrıca **`--yup`** ile **SuperSplat / PlayCanvas** için **düz, ters dönmeyen `ODA_3DGS_SUPERSPLAT.ply`** (`up = [0, +1, 0]`, taban `Y = 0`) otomatik üretilir.
- **v2.1.1 Hata Giderme Paketi:** `mask_occluders.py` akışsal boyut-normalize (5+ GB RAM ve karışık boyut çökmesi çözüldü), `analyze_completeness.py` (`ODA_3DGS_METRIK/TEMIZ` önceliği, `.png/.jpeg` ve `sparse/` desteği), `prune_ply.py` (`CRLF` header + boyut kontrolü), `reconstruct_video_local.py` (yalnızca fotoğraf kümesi + çoklu video + karışık foto/video desteği), **`DELETE /__cam/media/<name>`** (telefondan silinen karelerin disk temizliği), `0.6x` parmak çizgisi ↔ 36-hücreli kubbe çakışması giderildi.
- **v2.2.0 Performans, Kilitli FPS & `SmartEnhanceEngine`:**
  - **APK `v2.2.0` (`versionCode=11`, `73 KB`):** JPEG disk/Laplacian işi `camHandler` dışına (`ioExecutor`) taşındı, IMU yazımı **sıfır-blokajlı toplu tampona** alındı, `CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES` ile sabit `30-30` FPS kilidi + `EDGE_MODE_FAST` (önizleme/video) / `EDGE_MODE_HIGH_QUALITY` + **fiziksel `OIS ON`** (fotoğraf) + `ANTIBANDING_AUTO` + `TCP_NODELAY` eklendi.
  - **Donanım Derinlik Sondası + Ücretsiz Optik Mesafe Ölçer:** `DEPTH_OUTPUT` (ToF/LiDAR) otomatik algılanır; donanım ToF olmayan cihazlarda (ör. Redmi Note 13 Pro+ 5G) **`LENS_FOCUS_DISTANCE` (diyoptri → `1/d` metre)** sıfır FPS maliyetiyle canlı duvar mesafesi (`Mesafe(AF): ~1.4m`, `<0.65m` engel uyarısı) verir.
  - **`enhancers/smart_enhance.py` (`96` gerçek oda karesi, `13.82 sn`, `0.0 GiB` VRAM):** Kare başına `CLEAN_SHARP (24)` / `SOFT_DEFOCUS (46)` / `MOTION_BLURRED (15)` / `BLANK_LOW_TEX (11)` otomatik yönlendirme, Donoho MAD gürültü ölçümü, `3×3` **halo-suz** netleştirme ve LAB pozlama/beyaz dengesi eşitleme → **`1.31×` keskinlik (`114.0 → 149.0`) ve `%0.0` gürültü artışı**.
  - **`train_3dgs.py` & `reconstruct_video_local.py`:** `TF32` açık, **`SSIM` Gaussian çekirdeği önbellekte (`1.55 ms / adım`, `512×512` CUDA)**, `640 px` hızlı proxy tarama.
- **v2.3.0 Gerçek Donanım FPS, RAM & `ToF/DEPTH16` Profili (Redmi Note 13 Pro+ 5G `HM59FYLJEY59M7O7`):**
  - **`TextureView → zero-copy SurfaceView`**, canlı HUD `backdrop-filter: blur(8px)` (13 tam-ekran GPU blur geçişi) kaldırıldı, `will-change: transform`, kirli-kontrollü DOM güncellemesi, `onTrimMemory()` (HyperOS / Ultra Cleaner bellek süpürmesine dayanıklı), `PowerManager` termal izleme, sıfır-GC matris & tamponlu IMU yazıcı (`depth_m` sütunu dahil).
  - **`DeviceProfile` & Gerçek `DEPTH16/ToF` Desteği:** Her telefonda `hwLevel`, `RAM`, `çekirdek`, `60fps`, `4K`, `OIS`, `focusCalib` (`uncalibrated` sahte mesafe hatası giderildi) ve `DEPTH_OUTPUT` otomatik algılanır; donanım ToF/LiDAR olan başka bir telefonda `DEPTH16` akışı otomatik açılır ve `depth_m` CSV'ye kaydedilir.
  - **Ölçülen Gerçek Fark (`v2.2.0 → v2.3.0`):** `1x` FPS **`25 → 30 fps`** | `0.6x` FPS **`17 → 30 fps`** | Medyan kare süresi **`34 → 15 ms` (`2.27×` hızlı)** | `p90` **`77 → 36 ms`** | `p95` **`105 → 44 ms`** | Legacy takılma (jank) **`%90.65 → %33.87`** | Java Heap **`5.96 → 2.94 MB` (`-%50.7`)** | `Graphics` RAM **`133.7 → 122.3 MB`** | **0 fatal `logcat` hatası**.
- **v3.0 Master Katmanlar (Faz A–F):**
  - **APK `v3.0.0` (`versionCode=13`, `77 KB`):** `1080p60` modu (`has60fps`), termal `4K` koruyucu, tek tık **Ultra Cleaner / Pil Kısıtlaması** kısayolu (`POST /__native_battery`), double-buffer `WebView` katmanı kaldırıldı, CSS `contain: layout style`, **kalite ağırlıklı 36-hücre kubbe** (`0=boş / 1=sarı zayıf / 2=yeşil güçlü`), **adım adım rehberli oda turu (`🧭`)**, canlı paralaks + `0.6x` parmak ön-uyarısı.
  - **Ölçülen `v3.0.0` Gerçek Donanım Doğrulaması (`Redmi Note 13 Pro+ 5G`, Android `16`):**
    - Kararlı UI/FPS (`v2.3.0 → v3.0.0`): **`p50` `15 → 10 ms`**, **`p90` `36 → 21 ms`**, **`p95` `44 → 25 ms`**, **`p99` `97 → 34 ms`**, **Legacy jank `%33.87 → %11.76`**, **`Missed Vsync: 0`**, **`Slow UI/bitmap: 0/0`**, **`Graphics` RAM `122.3 → 81.8 MB` (`-%33.1`)**, **`TOTAL PSS` `209.8 → 166.9 MB` (`-%20.4`)**, **0 fatal `logcat` hatası**.
    - **`62 sn` kesintisiz `4K HEVC 40 Mbps` stres testi (`ffprobe` kare bazlı denetim):** **`1,853` kare**, **`29.920 fps`**, **`39.90 Mbps`** (`294.58 MB`), **`ΔPTS min=33.23 / p50=33.35 / p95=33.85 / max=33.89 ms` (`0.66 ms` toplam titreşim, `0` düşen kare!)**, `12,499` IMU satırı (`201.47 Hz` CSV / **`403 Hz`** ham sensör, `12` sütun `depth_m` dahil), `SKIN 35.6→37.7°C` (**`thermalStatus=0`**, sıfır kısıtlama), GPU `p99 = 10 ms`.
    - **`v3.0.1` (`versionCode=14`, `77 KB`) Yarış Koşulu Düzeltmesi:** İlk `4K→1080p→0.6x` hızlı testte yakalanan `CameraDevice was already closed` çökmesi (`onConfigured` yarışı) `cameraEpoch` + `camLock` kilidiyle giderildi; **sıfır beklemeli 9'lu ardışık geçiş** (`4k/1080p/ultra/wide`) + **`0.6x` `30 fps` kilitli** + `3264×2448` akıllı deklanşör → **`ZERO_FATAL_CRASHES`**.
    - **`v3.0.2` (`versionCode=15`, `77 KB`) Sıfır-Blur UI:** Kalan tüm CSS `box-shadow` parlamaları ve `.modal` `backdrop-filter: blur(8px)` kaldırıldı, arka planda polling durduruldu (`sw.js` `yakala-3d-v9`) → **Jank `%7.14` (`< %8` hedefi!)**, **GPU `p99 = 8 ms`**, `Java Heap = 3.00 MB`, `Missed Vsync = 0`, `ZERO_FATAL_CRASHES`.
    - **`ODA_COLMAP_GSPLAT_V3_HAZIR.zip` (`21.25 MB`, `163` dosya):** `FULL_OPENCV → PINHOLE` (`78/78`, `902×1634`, **`0.881 px`**, `%0` siyah kenar) + `SmartEnhance` (`1.31×` / `%0` gürültü) + `multiview_check` (`delta=0.256%`, `blended=3`, `frame_weights.json` korundu) + `78/78` maske → `/pc` panelinden tek tıkla indirilebilir (`2s` akıllı ilerleme yenilemeli).
  - **`hybrid/compress_splat.py`:** `ODA_3DGS_SUPERSPLAT.ply` **`115.56 MB → 13.43 MB`** (`8.61×`, `440K` Gaussian `.splat`) ve **`24.59 MB`** (`4.70×`, `SH0 .ply`) — `< 15 MB` hedefi aşıldı!
  - **`hybrid/export_mesh.py`:** Doğrudan binary `glTF 2.0` (`ODA_MESH.glb`) üçgen/sörfel mesh dışa aktarıcı.
  - **`hybrid/imu_prior.py` & `hybrid/seed_densify.py`:** `400 Hz` SO(3) jiroskop ön-integrasyon + `Depth Anything V2` ölçek-hizalı yoğun tohum bulutu.
  - **`train_3dgs.py`:** Dürüst **`--eval-every 8` test PSNR/SSIM ayrımı**, `--aniso-reg` iğne cezası, `--weights-json` (`SmartEnhance` kalite ağırlıkları).
  - **`benchmarks/run_all.py` & `.github/workflows/ci.yml`:** Tek komut tüm kontrolleri ve gerçek model özetini raporlayan otomasyon + GitHub Actions CI.
- **v4.2 Son Uçtan Uca Denetim & Sertleştirme Paketi (`APK v3.2.1`, `versionCode=19`, `89 KB`):**
  - **Android Java (`LocalBridgeServer.java`, `NativeCamera2Controller.java`, `AndroidManifest.xml`):** Loopback `Origin` koruması, strict IPv4 `isPrivateLanHost()` (`192.168.1.evil.com` engelli), ZIP duplicate-entry engeli, yarım kalan önbellek dosyası temizliği, `VIBRATE` izni, `photoInFlight` çift deklanşör koruması, `MediaCodecList` donanım bitrate/HEVC güvenlik kırpması, `surfaceCallbackAdded` yinelenen callback koruması, `releaseRecorder()` sızıntı düzeltmesi ve tam JSON kontrol karakter kaçışı.
  - **Mobil PWA (`yakala_app/app.js`, `zip.js`):** Galeri/modal `escHtml()` XSS koruması, silme/indirme `URL.revokeObjectURL` ve decoded `Image` bellek temizliği, silme sonrası monotonik fotoğraf dosya sayacı (`img_0002` çakışması giderildi), boş küme sağlık sıfırlaması, `ZipBuilder` otomatik benzersiz isim koruması ve `stageMixedBlobsForNative` hata fırlatma kontrolü.
  - **PC Sunucu & WebGL2 Gezgin (`pc_alici/server.py`, `splat_viewer.html`):** `safe_extract_zip` `6 GiB` zip-bomb sınırı, bozuk/yarım yüklemelerde hayalet oturum klasörü temizliği, `/api/scale` geçersiz JSON → `HTTP 400`, doğru `model/gltf-binary` & `image/jpeg` MIME başlıkları; WebGL2 görüntüleyicide tek-olmayan PLY başlıkları için `Float32Array` 4-byte hizalama düzeltmesi, `.glb` VRAM `deleteBuffer` sızıntı düzeltmesi, `uint16` (`5123`) indeks desteği, `loadToken` yarış koruması ve hata kapatma butonu.
  - **3D & Colab Hattı (`space_carve.py`, `train_3dgs.py`, `analyze_completeness.py`, `ai_restore.py`, `smart_enhance.py`, `TEK_TIK_3DGS.ipynb`):** `space_carve.py` tam `[dx, dy, dz]` ters kaydırma düzeltmesi (`3.55e-15` hata!), `train_3dgs.py` `2DGS` normal tensör boyut koruması + `mtime` undistort cache anahtarı, `ai_restore.py` atomik `.part` ağırlık indirme, `analyze_completeness.py` HTML kaçışı + PLY boyut kontrolü, `TEK_TIK_3DGS.ipynb` `V3` çift keskinleştirme koruması + **`TSDF v2` (`148` voksel, `min_weight=2.0`, `--masks`)**.
  - **Canlı Doğrulama:** `JVM` (`ULTRA=100`, `PRO=69`, `BALANCED=41`, `LITE=13`, `DEPTH16=OK`), `benchmarks/run_all.py` **`13/13 PASS`**, `3/3` Colab notebook AST OK, `V3 ZIP` `train_3dgs --dry-run` (`78` kare / `78` maske / `78` derinlik), canlı HTTPS güvenlik/MIME/cleanup testi (`evil/spoof → 403`, `bad scale → 400`, `corrupt ZIP → 400`, `0` hayalet klasör, `GLB model/gltf-binary`), `ZipBuilder` dedup ve `splat_viewer.html` `node --check` OK.
- **v4.1 Cihaza Göre Akıllı Yetenek & Sınıf Sistemi (`APK v3.2.0`, `versionCode=18`, `85 KB`):**
  - **`DeviceCapabilityMath.java` (sıfır Android bağımlılığı, host-JVM doğrulamalı):** RAM, çekirdek, `Camera2` seviyesi (`LEVEL_3`/`FULL`/`LIMITED`/`LEGACY`), **`4K60`**, `4K30`, `1080p60`, `0.6x` ultra-geniş, **`Telefoto (2x–5x)`**, `ToF/DEPTH16`, `OIS`, kalibreli AF mesafe, `RAW/DNG`, `Manual Sensor`, `TYPE_STEP_DETECTOR` ve jiroskoptan **0–100 ağırlıklı puan** ve gerçek sınıf (`💎 Amiral Gemisi`, `🚀 Üst Sınıf`, `⚡ Orta Sınıf`, `🪶 Ekonomik`).
  - **Host-JVM Testi:** `ULTRA=100` (`4K60 70 Mbps` / sıcakken `45M`, `JPEG 98`, `400 Hz IMU`), `PRO=69` (`Redmi Note 13 Pro+ 5G`: `4K30 40 Mbps`, `JPEG 96`, `200 Hz`), `BALANCED=41` (`1080p 16 Mbps`, `JPEG 94`, `100 Hz`), `LITE=13` (`1080p 12 Mbps`, `JPEG 90`, `50 Hz`, `3264 px` foto tavanı), `DEPTH16=OK`.
  - **Gerçek Telefoto Lens Hatası Düzeltmesi (`discoverLenses`):** `3x` telefoto lensin yanlışlıkla ana (`1x`) kamera seçilmesi engellendi; `lensToggleBtn` yalnızca telefonda gerçekten bulunan lensleri (`1x → 0.6x → 2x/3x`) döndürür; `qualityToggleBtn` `1080p → 1080p60 → 4K → 4K60` destekli modları açar.
  - **Hissedilen Arayüz (`yakala_app/`, `sw.js` `yakala-3d-v13`, sıfır blur):** Sol üstte tıklanabilir sınıf rozeti (`💎 Amiral Gemisi 100 • ToF•4K60` vs `⚡ Orta Sınıf 41 • 60fps`), ilk açılışta o telefonda açılan özellikleri özetleyen bildirim ve **`📱 Cihaz Gücü & Açılan Özellikler`** paneli (`✅ AÇIK` / `🔒 YOK` 12 kart + tek tık önerilen kalite + web tarayıcı fallback sondası).
  - **PC Paneli (`/pc`):** `session_manifest.json` içindeki `deviceProfile` bilgisiyle oturum kartlarında cihaz sınıfı, `ToF DEPTH16`, `4K60`, `Tele`, `OIS`, `RAW` rozetleri gösterilir.
- **v4.0 5-Açı Hata & Güvenlik Düzeltme Paketi (`APK v3.1.1` + `TSDF v2`):**
  - **Güvenlik & Origin Koruması (`pc_alici/server.py`):** `Access-Control-Allow-Origin: *` kaldırıldı; `is_allowed_origin()` (`ipaddress.is_loopback | is_private`, `http/https` şema denetimi — sahte `192.168.1.evil.com` dahil harici siteler `HTTP 403` ile engellenir!), `Vary: Origin`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` eklendi; `allowBackup="false"` yapıldı (`AndroidManifest.xml`).
  - **Dinamik Tavan Yüksekliği (`resolve_floor_to_ceiling_m`):** `carve_session_floaters` içindeki sabit `2.70 m` hatası giderildi; önce `metric_scale_report.json`, sonra `session_manifest.json` (`referenceScaleM`) okunur (`reconstruct_video_local.py` artık `metric_scale_report.json` yazar).
  - **Alt-Harita `Sim(3)` & JSON Güvenliği (`hybrid/submap_sim3.py`, `reconstruct_video_local.py`):** Eksik `extra_xyz`/`extra_rgb` ilklendirme hatası giderildi; `sparse/0` içine boş `pc.Track()` enjekte etmek yerine temiz sidecar noktaları `submap_sidecar_seeds.ply` olarak kaydedilir (BA ve `json.dumps` bozulmaz).
  - **Gerçek Süre & Adım Filtresi (`yakala_app/app.js`, `APK v3.1.1` `versionCode=17`, `sw.js` `yakala-3d-v11`):** `recSpinDeg` sabit `0.25` yerine gerçek geçen `dtSec` ile hesaplanır; `ISO >= 6400` loş ortam uyarısı eklendi; `walkSteps` önce donanım `TYPE_STEP_DETECTOR`, yoksa EMA yüksek-geçiren filtre (`hp > 2.1`, `gyro < 45°/s`, `420–1600 ms` kadans) kullanır.
  - **OOM Koruması (`pc_alici/splat_viewer.html`):** `> 220 MB` dosya ve `> 2.5M` PLY nokta sınırı eklendi.
  - **`TSDF v2` (`hybrid/tsdf_mesh.py`):** Varsayılan `148` voksel (`4.22 cm`, `work_max_side=360`), **parlama/siyah TV yansıma ağırlık düşürme** (`luma > 251` veya `< 14` → `0.35×`, gerçek odada `%0.51` piksel — güneşli beyaz duvarlarda delik açmaz!), **bağımsız renk ağırlığı (`col_w`) kararma hatası düzeltmesi**, **1 geçişli boşluk kapama** (`3,107` voksel) → **`115,935` köşe, `206,076` üçgen, `5.34 MB` `.glb`, `floor_rmse = 2.24 cm`** (`2.54 → 2.24 cm` iyileşme!).
  - **Otomatik Testler (`benchmarks/run_all.py`):** `13/13 PASS` (`32` Python dosyası, spoof-proof Origin testi, dinamik tavan yüksekliği testi, `merge_colmap_submaps` testi dahil).
- **v3.9 Dahili `Katı Mesh (.glb)` & `Y=0` 1-Metre Izgara Modu (`/viewer/<sid>`):**
  - [splat_viewer.html](pc_alici/splat_viewer.html) artık `depth: true` WebGL2 çift-modlu: **`✨ Havasız 3DGS` | `☁️ Eski Ham` | `🏛 Katı Mesh (.glb)` | `📐 Izgara` (`Y=0`, 1 m gerçek ölçek)** + **`.splat / .ply / .glb` sürükle-bırak**.
  - Canlı tarayıcı doğrulaması (`ODA_TSDF_MESH.glb`, **`91,282` üçgen, `2.40 MB`, `25 fps`, `0` konsol hatası**): kuş bakışı maket görünümünde 4 katı duvar, koltuk, masa/laptop/sandalye, TV ünitesi ve **tamamen boş orta zemin** net; `Y=0` 1 m ızgara tabana tam oturuyor.
- **v3.8 Su Geçirmez `TSDF` Oda Mesh'i (`ODA_TSDF_MESH.glb`) & Web Worker `.ply/.splat` Gezgin:**
  - **`hybrid/tsdf_mesh.py`** (`73` `FULL_OPENCV → PINHOLE` görüş + `Depth Anything V2` + `marching_cubes`, `5.59 cm` voksel): **4 düz katı duvar, tamamen boş orta oda**, **`52,487` köşe, `91,282` üçgen, `2.40 MB` `.glb`** (`POSITION`, `COLOR_0`, `NORMAL`, `floor_rmse = 2.54 cm`); `/pc` panelinde **`🏛 Katı Oda Mesh (.glb)`** butonu (`HTTPS 200`), `carve_session_floaters` ve `TEK_TIK_3DGS.ipynb` Hücre 6'ya bağlandı.
  - **`pc_alici/splat_viewer.html`:** 16-bit derinlik sıralaması **arka plan Web Worker**'a taşındı (canlı `fps` göstergeli — tarayıcıda `271K` Gaussian `28–30 fps`, **`0` konsol hatası**), sürükle-bırak & **`📂 .splat/.ply Aç`** (Colab `.ply` dosyalarını SuperSplat olmadan anında açar) ve `🏠 Oda Ortası` doğrudan TV duvarına (`162°`) ayarlandı.
- **v3.7 Dahili WebGL2 3DGS Oda Gezgin (`/viewer/<sid>`) & Gerçek CUDA Kayıp Doğrulaması:**
  - **`pc_alici/splat_viewer.html`:** Sıfır dış kütüphane (offline pure WebGL2 EWA kovaryans + 16-bit counting depth sort) ilk-şahıs `WASD` + fare gezgini; **`✨ Havasız (Işın Oymalı)` (`8.29 MB`, `271K` Gaussian) ↔ `☁️ Eski Ham Model` (`13.43 MB`, `440K`)** anlık canlı kıyaslama, `🏠 Oda Ortası` ve `🦅 Kuş Bakışı` tuşları + `/pc` panelinde **`🌐 3DGS İçinde Gez`** ve **`⚡ Colab L4 Aç`** doğrudan bağlantıları.
  - **Gerçek Tarayıcı & CUDA Doğrulaması:** Canlı WebGL2 denetiminde `clearColor` alfa ve `Sigma = M * M^T` kovaryans ölçeği 1:1 netleştirildi (saat akrep/yelkovanı, priz kırmızı anahtarı, ince kablolar ve TV çerçevesi net; sıfır konsol hatası). `RTX 3070 Ti` CUDA testinde `73/78` metrik derinlik yüklendi (`scene_scale = 18.888`, `grad_floater < 0` → havadaki parçayı gerçek duvara geri itiyor).
- **v3.6 Kalıcı 3DGS Hava Denetimi (`99.9/100`), Düz-Duvar GLB, `Sim3` Çok-Oda Birleştirici & Hepsi-Bir-Arada V3 Colab ZIP:**
  - **`hybrid/audit_3dgs.py`:** Mevcut model `ODA_3DGS_SUPERSPLAT.ply` (`79.6/100`, `185` kopuk ada, `%23.24` iğne) → ışın-oymalı `ODA_3DGS_HAVASIZ_TEMIZ.ply` (**`99.9/100`**, **`%0.0`** iğne!); `TEK_TIK_3DGS.ipynb` Hücre 6'ya ve `/pc` paneline **`POST /api/carve/<sid>`** tek tık **`🧹 Işın Oymalı Temizle`** butonuyla bağlandı.
  - **`hybrid/export_mesh.py`:** Her Gaussian'ın en büyük 2 asal ekseni (`argsort(scale)[:, 1:3]`) seçilerek düz-duvar surfel yön hatası düzeltildi; `ODA_MESH.glb` (`4.81 MB`, `120K` üçgen) doğrudan ışın-oymalı temiz PLY'den üretildi.
  - **`hybrid/submap_sim3.py` & `reconstruct_video_local.py`:** `ransac_umeyama_sim3` (`21/25` aykırı-dayanıklı test `s=1.8000` tam eşleşme!) ve `merge_colmap_submaps` doğrudan `reconstruct_video_local.py` içine bağlandı.
  - **Hepsi-Bir-Arada `ODA_COLMAP_GSPLAT_V3_HAZIR.zip`:** `FULL_OPENCV → PINHOLE` (`78/78`) + `SmartEnhance` + `multiview_check` + `78` maske + **yerel `518 px` `float16` Depth Anything V2 haritaları** + **`65,000` noktalı `dense_seeds.ply`** (Colab'da `TEK_TIK_3DGS.ipynb` otomatik tanır, HF indirme beklemeden eğitime girer!).
- **v3.5 Tam Oda Işın Oyması (`space_carve.py`), `2DGS`/Metrik Derinlik & Canlı Paralaks Koçu (`APK v3.1.0`):**
  - **`hybrid/space_carve.py`** (`Depth Anything V2 Small` `10.54 sn` + `71` COLMAP-hizalı kamera): Yalnızca kamera etrafını değil, kamera ile gerçek duvar arasındaki **tüm oda hacmini** ışın görünürlüğüyle oyar (`5×5` minimum derinlik kenar korumalı) → `101,851` ışın-ihlali + `3,568` kamera-yakını + `243` kopuk ada + `77,345` iğne temizlendi; `0.5–0.9 m` orta-hava bulutları **`5,635 → 23` (`-%99.6`!)**, **`ODA_3DGS_HAVASIZ_KOMPAKT.splat` = `8.29 MB`** (`271,613` temiz duvar/eşya Gaussian'ı)!
  - **`hybrid/seed_densify.py` (`recon_3d_v2` `FULL_OPENCV`, `78` kare, `9.06 sn`):** `73/78` derinlik-hizalı kare → **`65,000`** yoğun düz-duvar başlangıç noktası (`dense_seeds.ply` — `>= 50,000` hedefi aşıldı!).
  - **`hybrid/train_3dgs.py` & `TEK_TIK_3DGS.ipynb`:** `scene_scale` yerinde-dönüş çökme hatası düzeltildi (`max(cam_scale, pt_radius * 0.65)`), **RANSAC metrik-hizalı `Smooth-L1` ters-derinlik kaybı**, **2D-surfel düzleştirme (`--flat-surfel-reg 0.01`)**, opsiyonel native **`--mode 2dgs`** (`gsplat.rasterization_2dgs` + `distloss` + `normal_loss`) ve eğitim sonu otomatik **`space_carve.py`** bağlandı.
  - **APK `v3.1.0` (`versionCode=16`, `77 KB`):** Donanım ivmeölçer adım sayacı (`walkSteps`) + canlı **"Yerinde dönme — 2 adım yana yürü"** paralaks koçu + `Tavan/Zemin` pitch yön hatası düzeltildi.
- **v3.4 Havada Duvar Parçası (Floater) Adli Denetimi & 4 Katmanlı Geometri Koruması:**
  - **Gerçek Model Adli Denetimi (`ODA_3DGS_SUPERSPLAT.ply`, `v1` eğitimli):** Kamera etrafında (`< 50 cm`) **`24,109`**, odanın boş orta havasında (`r < 0.65 m, Y = 0.6–2.0 m`) **`24,182`** havada asılı duvar bulutu, **`152,847`** iğne (`aniso > 20`) ve **`218`** kopuk adacık tespit edildi (ana neden: tek noktada dönüş `0.85 × 0.67 m` düşük paralaks + `near_plane=0.01` + derinlik/boşluk cezası eksikliği).
  - **`hybrid/prune_ply.py` (Kamera Boşluk Oyması + Kopuk Ada + İğne Temizliği):** Mevcut modelde orta-hava bulutları **`24,182 → 567` (`-%97.7`)** düşürüldü (`17,788` kamera-önü floater, `229` kopuk ada, `101,765` iğne silindi); **`ODA_3DGS_HAVASIZ_TEMIZ.ply` (`76.89 MB`)** ve **`ODA_3DGS_HAVASIZ_KOMPAKT.splat` (`9.92 MB`)** üretildi.
  - **`hybrid/train_3dgs.py` & `TEK_TIK_3DGS.ipynb`:** `USE_DEPTH_PRIOR = True` (Depth Anything V2 + `seed_densify.py`) varsayılan açıldı; **kamera boşluk cezası (`--free-space-ratio 0.06`)**, **düz duvar 2. derece ters-derinlik eğrilik cezası (`--flat-wall-reg 0.015`, eğik düzlemde `0.00000016` vs havada duvar parçasında `0.022358` → `137,276×` ceza!)**, **opaklık entropisi (`--opacity-entropy 0.0015`)** ve dinamik `near_plane` eklendi.
- **v3.2 Otomatik `BIC` Bozulma Modeli Seçimi & Çok-Açılı Tutarlılık Doğrulaması (`recon_3d_v2` Gerçek Veri):**
  - **`hybrid/camera_model_select.py`** (`0.6x` ultra-geniş oda taraması, sabit `(cx, cy)`, `prune=2.0 px`, adil karşılaştırma):
    | Kamera Modeli | `k` | 3D Nokta | Gözlem | Ort. Hata | Medyan Hata | `BIC` |
    |---|---:|---:|---:|---:|---:|---:|
    | `SIMPLE_RADIAL` | 4 | 6,519 | 44,849 | `0.9906 px` | `0.9615 px` | `8,889.4` |
    | `RADIAL` | 5 | 6,503 | 44,971 | `0.9815 px` | `0.9530 px` | `8,552.8` |
    | `OPENCV` *(eski)* | 8 | 6,647 | 45,986 | `0.9560 px` | `0.9252 px` | `6,586.5` |
    | `OPENCV_FISHEYE` | 8 | 6,585 | 45,423 | `0.9134 px` | `0.8706 px` | `3,351.0` |
    | **`FULL_OPENCV`** | **12** | **6,709** | **46,339** | **`0.8814 px`** | **`0.8249 px`** | **`798.7`** |
    > **`FULL_OPENCV`**, `OPENCV`'ye göre **`+62` daha fazla nokta**, **`-10.8%` medyan hata**, **`-5,788 BIC`**, **`0.00%` siyah kenar** (`902×1634` vs `888×1590`) ve `78/78` temiz `PINHOLE` undistort verdi; `reconstruct_video_local.py` içine otomatik bağlandı (`--no-auto-cam` ile kapatılabilir).
  - **`enhancers/multiview_check.py`** (`1,195` gerçek COLMAP 3D track): **`SmartEnhanceEngine`** (`+0.078%` luma titreşim / `+0.542%` gradyan CV) eski `enhance_frames.py`'ye (`+0.537%` / `+2.322%`) göre **`6.9×` daha çok-açılı tutarlı**; `TEK_TIK_3DGS.ipynb`'de `> %2` sapan kareler otomatik olarak ham kareyle yumuşakça harmanlanır (`frame_weights.json` korunur).
  - **Düşen 18 Kare Kurtarma Deneyi (Dürüst Sonuç):** `311°/s` aşırı pan altında bozulan karelerde (`lap=4.5..8.9`) `Restormer + ALIKED 4096` dahi epipolar inlier çıkaramadı (`0` inlier) — bu da **`%98+` kayıt oranı için asıl çözümün APK `v3.0` canlı `rotSpeed < 30°/s` kubbe + `1080p60` olduğunu** kanıtladı.
- **v3.1 Uçtan Uca Entegrasyon & Gerçek `Restormer` Karşılaştırma Testi (`RTX 3070 Ti`):**
  - **Kontrollü Hareket Bulanıklığı Testi (`benchmarks/enhance_shootout.py`, 15 px yatay bulanıklık, 2 gerçek oda kırpması):**
    | Yöntem | GT PSNR | GT SSIM | Laplacian | sn/kare | Tepe VRAM |
    |---|---:|---:|---:|---:|---:|
    | `blurred_raw` | `27.51 dB` | `0.8430` | `124.4` | `0.000 sn` | `0.00 GiB` |
    | `enhance_unsharp_safe` | `27.09 dB` | `0.8350` | `304.9` | `0.037 sn` | `0.00 GiB` |
    | `halo_clamped_unsharp` | `27.46 dB` | `0.8433` | `207.8` | `0.011 sn` | `0.00 GiB` |
    | **`Restormer_deblur_GPU`** | **`33.91 dB` (+6.40 dB)** | **`0.9390` (+0.096)** | **`213.1`** | `10.612 sn` | **`0.59 GiB`** |
    > Klasik `unsharp` keskinlik puanını yapay olarak yükseltirken gerçek PSNR'ı düşürüyor (`-0.42 dB`). `halo_clamped_unsharp` güvenli/nötr; gerçek hareket bulanıklığında `Restormer` **`+6.40 dB`** detay kazandırıyor (`TEK_TIK_3DGS.ipynb`'de `SELECTIVE_DEBLUR = True` varsayılan açık).
  - **`hybrid/reconstruct_video_local.py`:** Tek video + `*_imu.csv` bulunduğunda `SO(3)` jiroskop ön-integrasyonu (`imu_prior.recommend_pairs`) doğrudan `LightGlue` çift seçimini yönlendirir (düz duvarları köprüler, gereksiz karşı-duvar eşleşmelerini eler).
  - **`hybrid/train_3dgs.py` & `TEK_TIK_3DGS.ipynb`:** `--seed-ply` ile `seed_densify.py` yoğun duvar/tavan tohum bulutu (`dense_seeds.ply`) doğrudan COLMAP seyrek noktalarına eklenir.
  - **`hybrid/export_mesh.py`:** `p98.5` radyal aykırı nokta kırpması eklendi (`ODA_MESH.glb` sınırları gerçek odaya kilitlendi: `[-2.86, -2.24, -2.84] .. [3.12, 3.06, 2.97] m`, `4.81 MB`).
  - **`pc_alici/server.py`:** Yerel `3D` rekonstrüksiyon `subprocess.Popen` ile canlı yüzde (`%5 → %100`) ve aşama mesajı akışı veriyor.
- **Gerçek GPU Seçici `Restormer` (`RTX 3070 Ti`):** Sıfır `basicsr`, tepe VRAM yalnızca **`0.71 GiB`**; bulanık tavan kareleri işlenirken (`4.5 → 4.6`, `4.6 → 4.9`) keskin oda kareleri (`142.9`, `162.7`) **`shutil.copy2` ile bit-exact** korundu (`TEK_TIK_3DGS.ipynb` otomatik `p25` eşiği kullanır).
- **GPU Derinlik Kaybı (`RTX 3070 Ti`):** `depth_correlation_loss` aynı ters-derinlik (farklı ölçek/kayma) için **`0.000000`**, ters çevrilmiş için **`2.000000`**.
- **Otomatik Birim Testleri:** `20` Python dosyası derlendi, `3` Colab notebook doğrulandı (`TEK_TIK_3DGS.ipynb` `7` hücre), `4` JS dosyası (`node --check`), `metric_scale.py`, `ai_restore.py --only-blurry-below`, `train_3dgs.py --dry-run`.

## Lisans Notları
Bu repodaki `vendor/` altındaki üçüncü taraf projeler kendi orijinal lisanslarıyla (`NAFNet/LICENSE`, `Real-ESRGAN/LICENSE`, `Restormer/LICENSE.md`) yer almaktadır.
