# LichtFeld Studio & FeedForward — Hibrit Geliştirme ve Ölçüm Raporu

**Test Donanımı:** `NVIDIA GeForce RTX 3070 Ti Laptop GPU` (8 GB VRAM, CC 8.6, BF16) • `31.7 GB RAM` • `125.8 GB` boş disk  
**Kurulu İzole Ortam:** `C:\Users\Muhammed_ali\Downloads\lichtfeld_hibrit\.venv`  
- `torch 2.11.0+cu128` • `torchvision 0.26.0+cu128` (`CUDA: True`, `BF16: True`)
- `pycolmap 4.2.1` • `opencv-python 5.1.0.95` • `scipy 1.18.1`
- `cvg/LightGlue` + `ALIKED` + `kornia 0.9.2` • `einops` • `safetensors` • `huggingface_hub`

---

## 1. Gerçek Kod & Veri Üzerinde Yakalanan 7 Zayıflık

1. **`pycolmap 4.2.1` Çökme Hatası (`refinement.py`):** Orijinal kod `opts.loss_function_type`, `opts.solver_options` ve `IsSolutionUsable()` kullanıyor; güncel `pycolmap 4.x` bunları `opts.ceres.*` ve `is_solution_usable()` altına taşıdığı için orijinal eklenti iyileştirmeyi çalıştırırken çöküyor.
2. **Odak Uzaklığı Kayması (`Office-Library`):** Tek bir telefon kamerasıyla çekilen 72 karelik videoda `VGGT-Omega` **72 ayrı kamera** üretmiş (`fx`: `742.9 – 781.2 px`, **%5.03 sapma**, `fx/fy = 1.027` kare olmayan piksel!). Gerçek odak uzaklığı BA sonrası **`~696–712 px`** çıktı (ham model **~%8–9 fazla** tahmin etmiş).
3. **Sadece 2 Ardışık Kare Penceresi (`refinement.py`):** `for j in range(max(0, i-2), i)` ve `features[i-2] = None` yüzünden uzamsal komşu eşleştirme ve gerçek döngü kapatma (*loop closure*) **sıfır**.
4. **Aşırı Katı `3°` Reddetme Kapısı (`refinement.py`):** `Office-Library` üzerinde ham `VGGT-Omega` pozları **4.85°** düzeltme gerektiriyor; `3°` sınırı tüm iyileştirmeyi çöpe atıp bulanık `3.08 px` pozları geri bırakıyor!
5. **8 GB VRAM Sınırı:** `Office-Library` (`VGGT-Omega`, 72 kare, 512px) RTX 4070 Ti SUPER'da **9.01 GiB VRAM** tüketmiş; 8 GB laptop GPU'da parçalama (`submap_sim3.py`) veya CPU offload (`LoopMap`) olmadan sığmıyor.
6. **360°'de 8× VRAM Patlaması (`panorama.py`):** Rijit `SO(3)` hizalama *tahminden sonra* yapıldığı için her 360° kare modele 8 ayrı görüntü olarak giriyor.
7. **Sallanma / Tekrar Kareler (`extraction.py`):** `adaptive_selection` sadece bir önceki kareye baktığı için aynı noktada ileri-geri sallanmayı yeni açı sanabiliyor.

---

## 2. `Office-Library` (72 Kare) Gerçek Karşılaştırma Tablosu

| Yöntem | VRAM Tepe | Toplam 3B İz | Döngü İzi | Ort. Hata (px) | Medyan (px) | Kamera Modeli | Max Poz Δ | Süre |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **Ham `VGGT-Omega`** *(FeedForward varsayılan)* | `9.01 GiB` | `0` | `0` | **`3.321`** | — | 72 ayrı (`fx`: 743–781) | — | 16.2s |
| **Orijinal `refinement.py` mantığı** *(API yamalı)* | CPU | `2,461` | `64` | `0.611` *(3° kapısı reddeder!)* | `0.513` | 72 sabit kamera | `4.85°` | 2.3s |
| **Hibrit 1: `RootSIFT` + Paylaşımlı Lens + Conflict-Aware UF** | CPU | `1,969` | `67` | **`0.554`** | **`0.440`** | 1× `SIMPLE_RADIAL` (`f=712.4`) | `3.03°` | 20.5s |
| **Hibrit 2: GPU `ALIKED + LightGlue` (1024px)** | **`0.967 GiB`** | `3,217` | `155` | `0.952` | `0.784` | 1× `SIMPLE_RADIAL` (`f=697.5`) | `2.75°` | 46.2s |
| **Hibrit 3: FUSED (Tam çöz. `ALIKED+LG` + `RootSIFT` + 3-Aşamalı BA)** | **`0.977 GiB`** | **`5,318`** *(4,861 temiz)* | **`249`** | **`0.698`** | **`0.588`** | 1× `SIMPLE_RADIAL` (`f=696.4`, `k1=-0.0013`) | **`2.23°`** *(med. 0.96°)* | 88.8s |

---

## 3. Yazılan Çalışır Modüller (`hybrid/`)

- `hybrid/diagnose.py` — Herhangi bir COLMAP / FeedForward çıktısını sayısal olarak denetler.
- `hybrid/hybrid_refine.py` — Conflict-aware Union-Find + uzamsal/döngü eşleştirme + `RootSIFT` + 1 paylaşımlı `SIMPLE_RADIAL` lens + 2 aşamalı `pycolmap 4.x/3.x` BA.
- `hybrid/hybrid_gpu_lightglue.py` — RTX 3070 Ti GPU üzerinde `ALIKED + LightGlue` hibrit iyileştirme (**`0.97 GiB` VRAM**).
- `hybrid/hybrid_fused.py` — Tam çözünürlüklü **`ALIKED + LightGlue` + `RootSIFT` birleşimi + 3 aşamalı BA** (`5,318` iz, `249` döngü izi, `2.23°` max poz Δ).
- `hybrid/adaptive_keyframes.py` — Keskinlik + paralaks + geri dönüş/sallanma filtreli kare seçici + 8 GB VRAM bütçe planlayıcı.
- `hybrid/submap_sim3.py` — Uzun videoları 8 GB VRAM'e sığdıran örtüşmeli alt-harita planlayıcısı & Umeyama `Sim(3)` hizalayıcı (doğrulama hatası: `1.33e-15`).

## 4. Çıktı Klasörleri (Eğitime Hazır Temiz COLMAP Modelleri)

- `samples/office_library_hybrid/sparse/0/` — `RootSIFT` hibrit çıktısı
- `samples/office_library_lightglue/sparse/0/` — GPU `ALIKED + LightGlue` hibrit çıktısı
- `samples/office_library_fused/sparse/0/` — **En güçlü `FUSED` hibrit çıktısı** (4,861 nokta, tek `SIMPLE_RADIAL` lens)

## 5. Sıradaki Adımlar (İsteğe Bağlı)

1. **`LingBot-Map 1.0` (Apache-2.0, Hugging Face onayı gerektirmez, ~4.6 GB)** modelini indirip kendi kısa videon veya 360° klibinde **uçtan uca** (Video → Akıllı Kare Seçici → LingBot → Submap Sim(3) → `FUSED` BA) çalıştırmak.
2. **`360°` modunda** (`Street-360` örneği veya senin çekeceğin bir 360° video) **`pycolmap` Rig Bundle Adjustment** ile 8 ayrı yüzü tek rijit küreye kilitleyip test etmek.
3. **3DGS Eğitimi / Görüntüleme:** İster `LichtFeld-Studio`'yu ücretsiz kaynaktan derlemek (CUDA Toolkit 12.8 + `vcpkg` kurarak), ister `gsplat` / `nerfstudio` ile doğrudan `.ply` / web viewer üretip PSNR/SSIM kıyaslamak.
