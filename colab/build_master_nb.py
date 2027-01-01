"""Builds the SINGLE master zero-error Google Colab L4 notebook: colab/TEK_TIK_3DGS.ipynb.

Handles BOTH input types automatically with zero pip conflicts and zero Drive crashes:
  - Case A: Already-reconstructed `ODA_COLMAP_GSPLAT_HAZIR.zip` (sparse/0 + images/)
            -> skips COLMAP, runs optional AI Restore + our own train_3dgs.py (~3 min on L4!)
  - Case B: Raw phone capture `yakala3d_*.zip` (clusters/ or videos/)
            -> runs FFmpeg upright keyframe extraction + GPU ALIKED+LightGlue + pycolmap 4.2.1
               + optional AI Restore + our own train_3dgs.py!
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "TEK_TIK_3DGS.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.splitlines()]}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in text.splitlines()]}


cells = [
    md(
        """# 🚀 Tek Tıkla 3D Oda / 3DGS (Colab L4 — Sıfır Hata Sürümü)

Bu **tek dosya** her iki paketi de **otomatik tanır**:
- **`ODA_COLMAP_GSPLAT_HAZIR.zip`** yüklersen → `COLMAP`'ı atlar, **~3 dakikada** fotogerçekçi **`ODA_3DGS_MODELI.ply`** üretir.
- Telefondan gelen ham **`yakala3d_*.zip`** / **`session.zip`** yüklersen → kare çıkarır, **`ALIKED + LightGlue` + `pycolmap 4.2.1`** çözer, sonra **`ODA_3DGS_MODELI.ply`** üretir.

### Kullanım (3 Adım)
1. Üst menü: **Çalışma Zamanı → Çalışma zamanı türünü değiştir → `L4 GPU`** seç.
2. **Çalışma Zamanı → Tümünü çalıştır** (`Ctrl+F9`).
3. **Hücre 2**'de açılan **"Dosya Seç"** butonuyla `.zip` dosyanı seç *(Drive kullanırsan otomatik oradan da bulur)*.

> *Eski `huggingface-hub`, `datasets`, `viser`, `fused-bilagrid`, `simple_trainer.py`, `basicsr` çakışmalarının tamamı temizlendi.*"""
    ),
    code(
        """#@title 1) GPU Kontrolü ve Temiz Kurulum (ilk seferde derleme: T4 ~15 dk)
import os, sys, shutil, glob, json, zipfile, subprocess
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU kapalı! Üst menüden Çalışma Zamanı -> Tür değiştir -> L4 GPU seç.")

p = torch.cuda.get_device_properties(0)
print(f"✅ GPU: {p.name} | VRAM: {p.total_memory/1024**3:.1f} GB | PyTorch: {torch.__version__}")

# Tek PUBLIC repomuzu çek (token gerekmez)
if os.path.isdir('/content/hibrit/.git'):
    !git -C /content/hibrit pull --quiet
else:
    !rm -rf /content/hibrit && git clone --depth 1 --quiet https://github.com/muhammedaliaka/hibrit-3d-yakala.git /content/hibrit

# Yalnızca gerekli paketler — huggingface_hub / datasets / viser / fused-bilagrid / basicsr YOK!
!pip install -q --no-warn-conflicts gsplat pycolmap opencv-python-headless einops plyfile
import gsplat, pycolmap, cv2
print(f"✅ Hazır! gsplat={gsplat.__version__} | pycolmap={pycolmap.__version__} | OpenCV={cv2.__version__}")
print("⏳ gsplat bu ekran kartı için derleniyor: oturumda bir kez olur, T4'te yaklaşık 15 dk sürer. Takılmadı, bekle.")
!python -c 'from gsplat.cuda._backend import _C; print("✅ gsplat derlemesi tamam")'"""
    ),
    code(
        """#@title 2) ZIP Dosyanı Seç (Drive varsa otomatik bulur, yoksa "Dosya Seç" açar)
from google.colab import files

WORK = Path('/content/yakala_run')
RAW = WORK / 'raw'
if RAW.exists():
    shutil.rmtree(RAW)
RAW.mkdir(parents=True, exist_ok=True)

# Opsiyonel Google Drive kontrolü (iptal edilirse sorunsuz devam eder!)
DRIVE_OUT = None
zip_candidates = []
try:
    from google.colab import drive
    if os.path.isdir('/content/drive/MyDrive'):
        DRIVE_OUT = Path('/content/drive/MyDrive/3d_yakala_cikti')
        DRIVE_OUT.mkdir(parents=True, exist_ok=True)
        for pat in ('/content/drive/MyDrive/3d_yakala/*.zip', '/content/drive/MyDrive/*ODA*.zip', '/content/drive/MyDrive/*yakala*.zip'):
            zip_candidates.extend(glob.glob(pat))
except Exception:
    pass

# Daha önce yüklenmiş ZIP varsa yeniden yükletme
local_zips = sorted(glob.glob('/content/*.zip'), key=os.path.getmtime, reverse=True)
all_zips = sorted(set(local_zips + zip_candidates), key=os.path.getmtime, reverse=True)

ZIP_PATH = None
if all_zips:
    print("Bulunan ZIP dosyaları:")
    for i, z in enumerate(all_zips[:8]):
        print(f"  [{i}] {z} ({os.path.getsize(z)/1048576:.2f} MB)")
    ZIP_PATH = Path(all_zips[0])
    print(f"➡️ Kullanılacak: {ZIP_PATH.name} (farklı dosya için aşağıda /content altından silip tekrar çalıştır)")
else:
    print("👇 Bilgisayarından 'ODA_COLMAP_GSPLAT_HAZIR.zip' veya 'yakala3d_*.zip' dosyasını seç:")
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("Hiç dosya yüklenmedi! Bu hücreyi tekrar çalıştırıp .zip seç.")
    up_name = next(iter(uploaded.keys()))
    ZIP_PATH = Path(up_name).resolve()

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    zf.extractall(RAW)

# Aynı oturumda başka bir oda işlendiyse dosyaları karışmasın: eski sonuç kenara alınır, ara dosyalar silinir
_iz, _bu = Path('/content/.son_zip'), f"{ZIP_PATH.name}|{ZIP_PATH.stat().st_size}"
if _iz.is_file() and _iz.read_text(encoding='utf-8') != _bu:
    if Path('/content/oda_3dgs_out').is_dir():
        _eski = Path(f"/content/oda_3dgs_out_eski_{int(_iz.stat().st_mtime)}")
        Path('/content/oda_3dgs_out').rename(_eski)
        print(f"📦 Önceki odanın sonucu saklandı: {_eski}")
    for _d in ('oda_restored', 'oda_depths', 'oda_masks', 'oda_people'):
        shutil.rmtree(f'/content/{_d}', ignore_errors=True)
    for _f in ('dense_seeds.ply', 'smart_enhance_preview.jpg', 'depth_preview.jpg', 'multiview_report.json', 'audit_preview.jpg', 'kapi_onizleme.jpg'):
        Path('/content', _f).unlink(missing_ok=True)
_iz.write_text(_bu, encoding='utf-8')

HAS_SPARSE = (
    ((RAW / 'sparse' / '0' / 'cameras.bin').exists() or (RAW / 'sparse' / '0' / 'cameras.txt').exists())
    and (RAW / 'images').exists()
)
SESSION_NAME = ZIP_PATH.stem
print(f"\\n✅ Açıldı: {ZIP_PATH.name}")
print("📦 Algılanan mod:", "HAZIR COLMAP (Hızlı 3DGS ~3 dk!)" if HAS_SPARSE else "HAM ÇEKİM (Önce ALIKED+LightGlue+COLMAP)")"""
    ),
    code(
        """#@title 3) Kamera Hizalama (Hazır COLMAP varsa otomatik atlar!)
RECON_DIR = RAW
#@markdown Düz duvarlı, zayıf bağlanan fotoğrafları ikinci kez ve daha sık noktayla hizalar (yalnız ham çekimde). ~1.1 GB RoMa v2 modeli iner; içindeki DINOv3, Meta'nın DINOv3 lisansına tabidir — kabul ediyorsan aç.
SIK_HIZALAMA = False #@param {type:"boolean"}
if HAS_SPARSE:
    n_imgs = len([p for p in (RAW / 'images').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    print(f"⏩ Hazır sparse/0 + {n_imgs} görsel bulundu — COLMAP atlandı!")
else:
    print("🔧 Ham çekim algılandı: LightGlue kuruluyor ve GPU 3D hizalama başlıyor...")
    !pip install -q --no-warn-conflicts git+https://github.com/cvg/LightGlue.git
    SIK = "on" if SIK_HIZALAMA else "off"
    if SIK_HIZALAMA:
        !pip install -q --no-deps "romav2==2.0.1" && pip install -q einops rich
    # Hizalama 1600 px'te en doğru; eğitim fotoğrafları 2400 px saklanır (Hücre 5'teki MAX_SIDE seçimi gerçekten işe yarasın)
    vids = sorted(p for p in (RAW / 'videos').iterdir() if p.suffix.lower() in {'.mp4', '.mov', '.webm', '.mkv'}) if (RAW / 'videos').exists() else []
    if vids:
        # Doğrudan kendi doğruladığımız reconstruct_video_local.py hattımız (video + varsa clusters/ fotoğraflarını birleştirir!)
        !python -u /content/hibrit/hybrid/reconstruct_video_local.py "{RAW}" --frames 96 --max-side 1600 --photo-side 2400 --dense-match {SIK}
        RECON_DIR = RAW / 'recon_3d'
    else:
        # Tek kaynak kuralı: Fotoğraf kümeleri de aynı Visual-Loop + FULL_OPENCV BIC + Sim3 + stale-guard hattını kullanır!
        !python -u /content/hibrit/hybrid/reconstruct_video_local.py "{RAW}" --max-side 1600 --photo-side 2400 --dense-match {SIK}
        RECON_DIR = RAW / 'recon_3d'
        if not ((RECON_DIR / 'sparse' / '0' / 'cameras.bin').exists() or (RECON_DIR / 'sparse' / '0' / 'cameras.txt').exists()):
            raise RuntimeError("COLMAP harita çıkaramadı. Daha örtüşmeli ve ışıklı çekim gerekli.")
        print(f"✅ Fotoğraf kümeleri hizalandı (Visual-Loop + FULL_OPENCV BIC): {RECON_DIR}")"""
    ),
    code(
        """#@title 4) Sahne Modu (MEKAN / MODEL), Undistort-Senkron Maske, Netleştirme & Derinlik
SCENE_TYPE = "AUTO" #@param ["AUTO", "MEKAN", "MODEL"]
AUTO_MASK_HAND = True #@param {type:"boolean"}
USE_SMART_ENHANCE = True #@param {type:"boolean"}
SELECTIVE_DEBLUR = True #@param {type:"boolean"}
USE_DEBLUR = False #@param {type:"boolean"}
USE_SR_2X = False #@param {type:"boolean"}
USE_DEPTH_PRIOR = True #@param {type:"boolean"}

# MEKAN (oda/koridor/müze) vs MODEL (şişe/eser/obje) otomatik tespiti
RESOLVED_SCENE = "space"
if SCENE_TYPE == "MODEL":
    RESOLVED_SCENE = "object"
elif SCENE_TYPE == "MEKAN":
    RESOLVED_SCENE = "space"
elif (RAW / 'session_manifest.json').is_file():
    try:
        _mf = json.loads((RAW / 'session_manifest.json').read_text(encoding='utf-8'))
        if _mf.get('sceneType') == 'object':
            RESOLVED_SCENE = "object"
    except Exception:
        pass
print(f"🎯 Aktif 3D Segmentasyon Modu: {'🍾 MODEL (Tekil Obje / Şişe / Eser)' if RESOLVED_SCENE == 'object' else '🏛️ MEKAN (Oda / Koridor / Müze)'}")

OUT_3DGS = Path('/content/oda_3dgs_out')
TRAIN_DATA = RECON_DIR
MASK_ARG = ""
DEPTH_ARG = ""
SEED_ARG = ""

# ÖNCE undistort (PINHOLE) çalıştır ki maskeler, derinlik ve netleştirme piksel-piksel SENKRON olsun!
!python /content/hibrit/hybrid/train_3dgs.py --data "{RECON_DIR}" --out "{OUT_3DGS}" --dry-run
UNDIST_DIR = OUT_3DGS / 'undistorted'
WAS_UNDISTORTED = (UNDIST_DIR / 'images').is_dir() and (UNDIST_DIR / 'sparse').is_dir()
SYNC_IMGS = (UNDIST_DIR / 'images') if WAS_UNDISTORTED else (RECON_DIR / 'images')
SYNC_SPARSE = (UNDIST_DIR / 'sparse') if WAS_UNDISTORTED else (RECON_DIR / 'sparse' / '0')

if RESOLVED_SCENE == "object":
    # MODEL (Obje/Şişe) modu: BiRefNet/rembg ile kusursuz arka plan temizliği!
    !pip install -q --no-warn-conflicts rembg onnxruntime-gpu pillow || !pip install -q --no-warn-conflicts rembg onnxruntime pillow
    !rm -rf /content/oda_masks
    !python /content/hibrit/hybrid/object_segment.py "{SYNC_IMGS}" /content/oda_masks --engine auto
    MASK_ARG = '--mask-dir /content/oda_masks'
    print("✅ MODEL obje maskeleri hazır (arka plan/masa sıfırlandı)!")
elif (not WAS_UNDISTORTED) and (RECON_DIR / 'masks').is_dir() and any((RECON_DIR / 'masks').glob('*.png')):
    MASK_ARG = f'--mask-dir "{RECON_DIR}/masks"'
    print(f"✅ PINHOLE hazır el/parmak maskeleri bulundu ({len(list((RECON_DIR/'masks').glob('*.png')))} kare)!")
elif AUTO_MASK_HAND:
    !rm -rf /content/oda_masks
    !python /content/hibrit/hybrid/mask_occluders.py "{SYNC_IMGS}" /content/oda_masks --sparse "{SYNC_SPARSE}"
    MASK_ARG = '--mask-dir /content/oda_masks'
    print("✅ Undistort-senkron el/parmak maskeleri hazır (sıfır duvar kayması, 3000K LED korumalı)!")

# El, ayak, ziyaretçi: hazır bir bulucu yalnızca ADAY gösterir; gerçek eşya mı, el mi olduğuna eğitim sırasında model karar verir.
PEOPLE_ARG, SEED_MASKS = "", MASK_ARG.replace('--mask-dir', '--masks')
if RESOLVED_SCENE == "space" and AUTO_MASK_HAND:
    !pip install -q --no-warn-conflicts transformers pillow
    _sabit = MASK_ARG.replace('--mask-dir', '--base-masks')
    !rm -rf /content/oda_people
    !python /content/hibrit/hybrid/find_people.py "{SYNC_IMGS}" /content/oda_people --sparse "{SYNC_SPARSE}" {_sabit}
    if Path('/content/oda_people/candidates.json').is_file():
        PEOPLE_ARG, SEED_MASKS = '--mask-candidates /content/oda_people/labels', '--masks /content/oda_people/keep'
        print("✅ El/ayak/kişi adayları işaretlendi (son kararı eğitim verecek)!")
    else:
        print("⚠️ El/ayak bulucu çalışmadı; yalnızca renk kuralıyla devam ediliyor.")

ALREADY_ENHANCED = (RECON_DIR / 'v3_package_report.json').is_file() or (RECON_DIR / 'smart_enhance_report.json').is_file() or ('V3' in ZIP_PATH.name and (RECON_DIR / 'depths').is_dir())
if USE_SMART_ENHANCE and ALREADY_ENHANCED and not USE_SR_2X:
    print("⏩ Görseller V3 paketinde zaten SmartEnhance + Çok-Açılı Tutarlılık işleminden geçmiş (çift keskinleştirme atlandı)!")
elif USE_SMART_ENHANCE:
    se_flags = ("--sr2x " if USE_SR_2X else "") + ("" if (USE_DEBLUR or SELECTIVE_DEBLUR) else "--no-ai-deblur")
    !python /content/hibrit/enhancers/smart_enhance.py "{SYNC_IMGS}" /content/oda_restored/images {se_flags} --sparse "{SYNC_SPARSE}" --preview /content/smart_enhance_preview.jpg
    !rm -rf /content/oda_restored/sparse && cp -r "{SYNC_SPARSE}" /content/oda_restored/sparse
    # Çok-açılı tutarlılık koruması: komşu karelerle >%2 çelişen AI/pozlama karelerini yumuşakça ham kareyle harmanlar
    !python /content/hibrit/enhancers/multiview_check.py --sparse /content/oda_restored/sparse --before "{SYNC_IMGS}" --after /content/oda_restored/images --blend-out /content/oda_restored/images_mv --report /content/multiview_report.json
    if Path('/content/oda_restored/images_mv').is_dir():
        if Path('/content/oda_restored/images/frame_weights.json').is_file():
            shutil.copy2('/content/oda_restored/images/frame_weights.json', '/content/oda_restored/images_mv/frame_weights.json')
        shutil.rmtree('/content/oda_restored/images')
        Path('/content/oda_restored/images_mv').rename('/content/oda_restored/images')
    TRAIN_DATA = Path('/content/oda_restored')
    print("✅ SmartEnhanceEngine + Çok-Açılı Tutarlılık Koruması hazır (boş tavanlar korundu, seçici Restormer)!")
elif USE_DEBLUR or SELECTIVE_DEBLUR or USE_SR_2X:
    blur_flag = ""
    if SELECTIVE_DEBLUR and not USE_DEBLUR:
        import numpy as np
        _vals = [float(cv2.Laplacian(cv2.imread(str(_p), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()) for _p in sorted(SYNC_IMGS.glob('*')) if _p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        _thr = float(np.percentile(_vals, 25)) if _vals else 40.0
        blur_flag = f"--only-blurry-below {_thr:.1f} "
        print(f"🔎 Otomatik seçici eşik (p25): {_thr:.1f} (net kareler bit-exact kopyalanacak!)")
    flags = ("--deblur " if (USE_DEBLUR or SELECTIVE_DEBLUR) else "") + blur_flag + ("--sr2x" if USE_SR_2X else "")
    !python /content/hibrit/enhancers/ai_restore.py "{SYNC_IMGS}" /content/oda_restored/images {flags}
    !rm -rf /content/oda_restored/sparse && cp -r "{SYNC_SPARSE}" /content/oda_restored/sparse
    TRAIN_DATA = Path('/content/oda_restored')
    print("✅ Netleştirilmiş kareler hazır!")
else:
    print("ℹ️ Kareler hazır — doğrudan eğitime geçilebilir.")

if USE_DEPTH_PRIOR and RESOLVED_SCENE == "space":
    # Derinlik haritaları YALNIZCA kamera zaten PINHOLE ise ZIP'ten alınır; undistorted kamerada taze üretilir (sıfır kayma!)
    if (not WAS_UNDISTORTED) and (RECON_DIR / 'depths').is_dir() and any((RECON_DIR / 'depths').glob('*.npy')):
        !rm -rf /content/oda_depths && cp -r "{RECON_DIR}/depths" /content/oda_depths
        DEPTH_ARG = '--depth-dir /content/oda_depths --depth-weight 0.05'
        print(f"✅ ZIP içinde hazır PINHOLE Depth Anything V2 haritaları bulundu ({len(list(Path('/content/oda_depths').glob('*.npy')))} kare)!")
    else:
        print("🧠 Depth Anything V2 Small (Apache-2.0) kuruluyor ve undistort-senkron derinlik haritaları üretiliyor...")
        !pip install -q --no-warn-conflicts transformers pillow
        !rm -rf /content/oda_depths
        !python /content/hibrit/hybrid/depth_priors.py "{SYNC_IMGS}" /content/oda_depths --preview /content/depth_preview.jpg
        DEPTH_ARG = '--depth-dir /content/oda_depths --depth-weight 0.05'
    if (not WAS_UNDISTORTED) and (RECON_DIR / 'dense_seeds.ply').is_file():
        shutil.copy2(RECON_DIR / 'dense_seeds.ply', '/content/dense_seeds.ply')
        SEED_ARG = '--seed-ply /content/dense_seeds.ply'
        print("✅ ZIP içinde hazır 65K yoğun duvar tohum bulutu (dense_seeds.ply) bulundu!")
    else:
        d_src = (TRAIN_DATA / 'images') if (TRAIN_DATA / 'images').is_dir() else SYNC_IMGS
        d_sp = SYNC_SPARSE
        !python /content/hibrit/hybrid/seed_densify.py --sparse "{d_sp}" --images "{d_src}" --depths /content/oda_depths --out /content/dense_seeds.ply {SEED_MASKS}
        if Path('/content/dense_seeds.ply').is_file():
            SEED_ARG = '--seed-ply /content/dense_seeds.ply'
    print("✅ Derinlik priorları ve yoğun duvar/tavan tohum bulutu hazır!")"""
    ),
    code(
        """#@title 5) Akıllı RAM/VRAM LLM Yönetmeni + SOTA 3D Gaussian Splatting Eğit (L4 22GB VRAM + 53GB RAM)
LLM_MODE = "auto" #@param ["auto", "rules", "local_4bit", "openai_compat"]
LLM_API_BASE = "" #@param {type:"string"}
LLM_API_MODEL = "" #@param {type:"string"}
MAX_WALL_SPAN_M = 0.0 #@param {type:"number"}
SCENE_NOTE = "" #@param {type:"string"}
HERITAGE_STRICT = True #@param {type:"boolean"}
MAX_STEPS = 0 #@param {type:"integer"}
MAX_SIDE = 1600 #@param [1600, 2000, 2400] {type:"raw"}
STRATEGY = "mcmc" #@param ["mcmc", "default"]
USE_POSE_OPT = True #@param {type:"boolean"}
USE_BILAGRID = True #@param {type:"boolean"}
USE_PACKED = True #@param {type:"boolean"}
RESUME_CKPT = True #@param {type:"boolean"}
USE_2DGS = False #@param {type:"boolean"}
USE_ABSGRAD = True #@param {type:"boolean"}
USE_RANDOM_BG = True #@param {type:"boolean"}

# AŞAMA A: Küme Bilgi Havuzu (scene_context.json) + Aşamalı 14B 4-bit HF LLM/VLM (InternVL3_5-14B-HF -> Qwen3-14B -> rules)
# LLM_MODE="local_4bit" -> L4'te (18 GB VRAM sınırı, ~10 GB 4-bit NF4) planı üretir, zlib önbelleğe yazar,
# SONRA GPU VRAM'i tamamen boşaltır — train_3dgs.py TÜM 22 GB VRAM'i alır! (HF ağırlıkları Drive/hf_cache içinde saklanır.)
if LLM_MODE == "local_4bit" or (LLM_MODE == "auto" and not LLM_API_BASE.strip()):
    if Path('/content/drive/MyDrive').is_dir() and shutil.disk_usage('/content/drive/MyDrive').free >= 38 * (1024**3):
        os.environ['HF_HOME'] = '/content/drive/MyDrive/hf_cache'
        Path('/content/drive/MyDrive/hf_cache').mkdir(parents=True, exist_ok=True)
    else:
        os.environ['HF_HOME'] = '/content/hf_cache'
        Path('/content/hf_cache').mkdir(parents=True, exist_ok=True)
    !pip install -q --no-warn-conflicts "transformers>=4.55.0" bitsandbytes accelerate timm pillow
CTX_PATH = OUT_3DGS / 'scene_context.json'
PLAN_PATH = OUT_3DGS / 'director_plan.json'
# Ön-tarama: eksik görsel kartlarını planlama ÖNCESİ çıkar ki 14B LLM tüm karanlık/boş hücreleri görerek karar versin!
if not (RECON_DIR / 'visual_gap_cards' / 'gap_cards_report.json').is_file():
    try:
        !python /content/hibrit/hybrid/visual_gap_cards.py --recon-dir "{RECON_DIR}" --scene-type {RESOLVED_SCENE} --max-cards 6
    except Exception:
        pass
_ctx_extra = ""
if MAX_WALL_SPAN_M and float(MAX_WALL_SPAN_M) > 0:
    _ctx_extra += f" --max-span-m {float(MAX_WALL_SPAN_M)}"
if SCENE_NOTE.strip():
    _safe_note = SCENE_NOTE.strip().replace('"', "'")
    _ctx_extra += f' --note "{_safe_note}"'
if not HERITAGE_STRICT:
    _ctx_extra += " --non-heritage"
!python /content/hibrit/hybrid/scene_context.py --recon-dir "{RECON_DIR}" --session-dir "{RAW}" --out "{CTX_PATH}" {_ctx_extra}
_llm_api_args = ""
if LLM_API_BASE.strip():
    _llm_api_args += f' --api-base "{LLM_API_BASE.strip()}"'
if LLM_API_MODEL.strip():
    _llm_api_args += f' --api-model "{LLM_API_MODEL.strip()}"'
_prev_cand = Path('/content/smart_enhance_preview.jpg') if Path('/content/smart_enhance_preview.jpg').is_file() else (Path('/content/depth_preview.jpg') if Path('/content/depth_preview.jpg').is_file() else None)
_img_arg = f' --preview-image "{_prev_cand}"' if (_prev_cand is not None and LLM_MODE in ("auto", "local_4bit", "openai_compat")) else ""
!python /content/hibrit/hybrid/llm_director.py plan --context "{CTX_PATH}" --backend {LLM_MODE} {_llm_api_args} {_img_arg} --out "{PLAN_PATH}"

# LLM planındaki sınırlı/doğrulanmış parametreleri eğitime bağla (kullanıcı 0'dan farklı manuel değer girerse onu koru)
_dec = {}
if PLAN_PATH.is_file():
    _plan_obj = json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    _dec = _plan_obj.get('decision') or {}
    print(f"🧠 Yönetmen ({_plan_obj.get('backend_used')}): {_dec.get('reasoning_tr', '')}")
    if _dec.get('guardrail_overrides'):
        print(f"🛡️ Güvenlik kilidi: {_dec['guardrail_overrides']}")
EFF_STEPS = int(MAX_STEPS) if int(MAX_STEPS) > 0 else int(_dec.get('steps') or 0)
EFF_SIDE = min(int(MAX_SIDE), int(_dec.get('max_side') or MAX_SIDE))
EFF_STRAT = str(_dec.get('strategy') or STRATEGY) if STRATEGY == "mcmc" else STRATEGY
EFF_NORM_REG = float(_dec.get('normal_reg', 0.015))
EFF_FLAT_WALL = float(_dec.get('flat_wall_reg', 0.015))
EFF_ANISO_CAP = float(_dec.get('aniso_cap', 0.0))
EFF_SH_DEG = int(_dec.get('sh_degree', 3))
EFF_SEED_ARG = SEED_ARG if bool(_dec.get('use_seed_densify', True)) else ""
EFF_DEPTH_ARG = DEPTH_ARG if bool(_dec.get('use_depth_prior', True)) else ""
PORTAL_MODE = str(_dec.get('portal_cap_mode') or ('honest_label' if HERITAGE_STRICT else 'none'))
# AŞAMA B: VRAM'in 3DGS'e tertemiz kaldığını doğrula
if torch.cuda.is_available():
    _fb, _tb = torch.cuda.mem_get_info()
    print(f"🎮 3DGS öncesi boş VRAM: {_fb/1024**3:.1f} / {_tb/1024**3:.1f} GB")

MODE_ARG = "--mode 2dgs" if USE_2DGS else "--mode 3dgs"
POSE_ARG = "--pose-opt" if (USE_POSE_OPT and _dec.get('pose_opt', True)) else ""
BILA_ARG = "--bilagrid" if (USE_BILAGRID and _dec.get('bilagrid', True)) else "--exposure-comp"
ABS_ARG = "--absgrad" if USE_ABSGRAD else ""
BG_ARG = "--random-bg" if (USE_RANDOM_BG or _dec.get('random_bg', True)) else ""
PACK_ARG = "--packed" if USE_PACKED else ""
CKPT_ARG = f"--save-every 2500 {'--resume' if RESUME_CKPT else ''}" + (f' --ckpt-backup "{DRIVE_OUT / (SESSION_NAME + "_ckpt.pt")}"' if DRIVE_OUT is not None else "")
W_JSON = TRAIN_DATA / 'images' / 'frame_weights.json'
W_ARG = f'--weights-json "{W_JSON}"' if W_JSON.is_file() else ""
!python -u /content/hibrit/hybrid/train_3dgs.py \\
    --data "{TRAIN_DATA}" \\
    --out "{OUT_3DGS}" \\
    --scene-type {RESOLVED_SCENE} \\
    --strategy {EFF_STRAT} \\
    --steps {EFF_STEPS} \\
    --max-side {EFF_SIDE} \\
    --normal-reg {EFF_NORM_REG} \\
    --flat-wall-reg {EFF_FLAT_WALL} \\
    --aniso-cap {EFF_ANISO_CAP} \\
    --sh-degree {EFF_SH_DEG} \\
    --eval-every 8 \\
    {MODE_ARG} {POSE_ARG} {BILA_ARG} {PACK_ARG} {CKPT_ARG} {MASK_ARG} {PEOPLE_ARG} {EFF_DEPTH_ARG} {EFF_SEED_ARG} {ABS_ARG} {BG_ARG} {W_ARG}"""
    ),
    code(
        """#@title 6) Metrik Ölçek, Eksiklik Analizi, Önizleme ve Temiz .ply İndir
FLOOR_TO_CEILING_M = 0.0 #@param {type:"number"}
from IPython.display import Image, display

clean_ply = OUT_3DGS / 'ODA_3DGS_TEMIZ.ply'
raw_ply = OUT_3DGS / 'ODA_3DGS_MODELI.ply'
ply = clean_ply if clean_ply.exists() else raw_ply
prev = OUT_3DGS / 'onizleme_gercek_vs_3dgs.jpg'
rep = OUT_3DGS / '3dgs_report.json'

if not ply.exists():
    raise FileNotFoundError("PLY bulunamadı! Hücre 5 çıktısına bak.")

# Tüm temizlik adımları gerçek kamera açılarından ölçülür; fotoğrafa uyumu düşüren adım kabul edilmez.
GATE_DATA = TRAIN_DATA if (TRAIN_DATA / 'images').is_dir() and (TRAIN_DATA != RECON_DIR or not WAS_UNDISTORTED) else UNDIST_DIR
# Eğitimin son maskeleri (el/ayak/kişi kararı dahil); yoksa 4. adımın maskeleri
FINAL_MASKS = f'--masks "{OUT_3DGS}/masks_final"' if (OUT_3DGS / 'masks_final').is_dir() else MASK_ARG.replace('--mask-dir', '--masks')
GATE_MASK = FINAL_MASKS
if (OUT_3DGS / 'refined_poses.json').is_file():
    GATE_MASK += f' --poses "{OUT_3DGS}/refined_poses.json"'

# Yalnızca kameraların hemen önündeki boşluk temizlenir (MEKAN). Derinlik tahminine dayalı ışın oyması gerçek duvarları sildiği için kapalı.
if RESOLVED_SCENE == "space" and Path('/content/oda_depths').is_dir():
    d_sp_sc = OUT_3DGS / 'undistorted' / 'sparse'
    if not (d_sp_sc / 'cameras.bin').exists() and not (d_sp_sc / 'cameras.txt').exists():
        d_sp_sc = (TRAIN_DATA / 'sparse' / '0') if (TRAIN_DATA / 'sparse' / '0').is_dir() else (TRAIN_DATA / 'sparse')
    carved_ply = OUT_3DGS / 'ODA_3DGS_HAVASIZ.ply'
    !python /content/hibrit/hybrid/space_carve.py "{ply}" "{carved_ply}" --sparse "{d_sp_sc}" --depths /content/oda_depths --margin-ratio 0
    if carved_ply.exists():
        # KALİTE KAPISI: temizlik gerçek duvarı da silerse (kamera açılarından ölçülür) sonuç otomatik geri alınır!
        kapi_ply = OUT_3DGS / 'ODA_3DGS_KAPI.ply'
        !python /content/hibrit/hybrid/splat_render.py gate "{ply}" "{carved_ply}" --data "{GATE_DATA}" {GATE_MASK} --out "{kapi_ply}" --report "{OUT_3DGS}/gate_space_carve.json" | head -1
        if kapi_ply.exists():
            ply = kapi_ply

# Otomatik oda içi hava temizliği & floater denetimi (audit_3dgs.py)
!python /content/hibrit/hybrid/audit_3dgs.py "{ply}" --data "{GATE_DATA}" --preview /content/audit_preview.jpg --report "{OUT_3DGS}/audit_3dgs_report.json"
if Path('/content/audit_preview.jpg').is_file():
    print("Oda İçi Hava Temizliği Kesit Kontrolü (Sol: Kuş Bakışı Orta Hava | Sağ: Yan Kesit)")
    display(Image('/content/audit_preview.jpg'))

# Telefondaki manifestten referenceScaleM geldiyse otomatik oku (yoksa yukarıdaki kutuyu kullan)
scale_m = float(FLOOR_TO_CEILING_M or 0.0)
if scale_m <= 0 and (RAW / 'session_manifest.json').exists():
    try:
        mf = json.loads((RAW / 'session_manifest.json').read_text(encoding='utf-8'))
        if mf.get('referenceScaleM'):
            scale_m = float(mf['referenceScaleM'])
            print(f"📏 Telefondan gelen ölçek referansı bulundu: {scale_m:.2f} m")
    except Exception:
        pass

# SuperSplat güvenlik onarımı (birim quaternion, negatif SH0 kararma kilidi, iğne/SH-rest kesimi) +
# 3D RANSAC zemin düzleştirme:
#  - ODA_3DGS_SUPERSPLAT.ply -> --target-frame ydown (SuperSplat v3.10+ otomatik Z=180 uygular, böylece TAM DÜZ & Y=0 açılır!)
#  - ODA_3DGS_YUP.ply        -> --target-frame yup   (Three.js / PlayCanvas Viewer / .splat / .glb için)
repaired_ply = OUT_3DGS / 'ODA_3DGS_SUPERSPLAT.ply'
yup_ply = OUT_3DGS / 'ODA_3DGS_YUP.ply'
sp_dir = RECON_DIR / 'sparse' / '0'
if not (sp_dir / 'cameras.bin').exists() and not (sp_dir / 'cameras.txt').exists():
    sp_dir = (OUT_3DGS / 'undistorted' / 'sparse')
sp_rep_arg = f'--sparse "{sp_dir}"' if sp_dir.is_dir() else ''
!python /content/hibrit/hybrid/repair_ply.py "{ply}" "{repaired_ply}" {sp_rep_arg} --target-frame ydown --floor-to-ceiling-m {scale_m} --report "{OUT_3DGS}/repair_ply_report.json"
!python /content/hibrit/hybrid/repair_ply.py "{ply}" "{yup_ply}" {sp_rep_arg} --target-frame yup --floor-to-ceiling-m {scale_m} --report "{OUT_3DGS}/repair_yup_report.json"
if repaired_ply.exists():
    !python /content/hibrit/hybrid/splat_render.py gate "{ply}" "{repaired_ply}" --data "{GATE_DATA}" {GATE_MASK} --xform "{OUT_3DGS}/repair_ply_report.json" --preview /content/kapi_onizleme.jpg --report "{OUT_3DGS}/gate_repair.json" | head -1
    if Path('/content/kapi_onizleme.jpg').is_file():
        print("Üst: gerçek fotoğraf | Alt: indireceğin model (aynı kameradan)")
        display(Image('/content/kapi_onizleme.jpg'))
    ply = repaired_ply
    print(f"✅ SuperSplat uyumlu (Z=180 ile tam düz, Y=0, sıfır negatif RGB) hazır: {ply.name}")
export_src = yup_ply if yup_ply.exists() else ply
if scale_m > 0 and sp_dir.is_dir():
    !python /content/hibrit/hybrid/metric_scale.py --sparse-in "{sp_dir}" --sparse-out "{OUT_3DGS}/sparse_metric" --floor-to-ceiling-m {scale_m} --yup --report "{OUT_3DGS}/metric_scale_report.json"

# Eksik kartları ve dürüst "Taranmamış Alan" etiketleri müze/kitapçık/kat planından ÖNCE hazırlanır ki çıktılarda görünsün
!python /content/hibrit/hybrid/visual_gap_cards.py --recon-dir "{RECON_DIR}" --scene-type {RESOLVED_SCENE} --max-cards 6 {FINAL_MASKS}

# Otomatik mobil <15MB .splat sıkıştırma + .glb üçgen mesh dışa aktarım (Y-up Three.js/PlayCanvas uyumlu!)
kompakt_splat = OUT_3DGS / 'ODA_3DGS_KOMPAKT.splat'
mesh_glb = OUT_3DGS / 'ODA_MESH.glb'
!python /content/hibrit/hybrid/compress_splat.py "{export_src}" "{kompakt_splat}" --min-opacity 0.02 --max-gaussians 440000
!python /content/hibrit/hybrid/export_mesh.py "{export_src}" "{mesh_glb}" --min-opacity 0.25 --max-surfels 60000
if Path('/content/oda_depths').is_dir():
    !pip install -q --no-warn-conflicts scikit-image
    d_sp_m = OUT_3DGS / 'undistorted' / 'sparse'
    if not (d_sp_m / 'cameras.bin').exists() and not (d_sp_m / 'cameras.txt').exists():
        d_sp_m = (TRAIN_DATA / 'sparse' / '0') if (TRAIN_DATA / 'sparse' / '0').is_dir() else (TRAIN_DATA / 'sparse')
    d_img_m = OUT_3DGS / 'undistorted' / 'images' if (OUT_3DGS / 'undistorted' / 'images').is_dir() else (TRAIN_DATA / 'images')
    # Derinlik tek fotoğraftan tahmin edilmez, eğitilmiş modelin kendisinden alınır: ağ modelle aynı yerde durur, görülmeyen yer boş kalır
    _md, _poz = OUT_3DGS / 'depths_model', (f'--poses "{OUT_3DGS}/refined_poses.json"' if (OUT_3DGS / 'refined_poses.json').is_file() else '')
    _kaynak = clean_ply if clean_ply.exists() else raw_ply
    !rm -rf "{_md}"
    !python /content/hibrit/hybrid/model_depths.py "{_kaynak}" --data "{GATE_DATA}" --out "{_md}" {_poz}
    _derinlik = f'--depths "{_md}" --model-depths {_poz}' if any(_md.glob('*.npy')) else '--depths /content/oda_depths'
    !python /content/hibrit/hybrid/tsdf_mesh.py --sparse "{d_sp_m}" --images "{d_img_m}" {_derinlik} --out "{OUT_3DGS}/ODA_TSDF_MESH.glb" --floor-to-ceiling-m {scale_m if scale_m > 0 else 2.70} --voxel-res 148 --min-weight 2.0 {FINAL_MASKS}
    MUZE_H = scale_m if scale_m > 0 else 2.70
    _p_glb = f'--glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --sparse "{d_sp_m}" --floor-to-ceiling-m {MUZE_H}' if (OUT_3DGS / 'ODA_TSDF_MESH.glb').is_file() else ''
    !python /content/hibrit/hybrid/portal_cap.py --recon-dir "{RECON_DIR}" --mode {PORTAL_MODE} --out "{OUT_3DGS}/unseen_portals.json" {_p_glb}
    if (OUT_3DGS / 'ODA_TSDF_MESH.glb').is_file():
        !python /content/hibrit/hybrid/floorplan_svg.py "{OUT_3DGS}/ODA_TSDF_MESH.glb" "{OUT_3DGS}/ODA_KAT_PLANI.svg" --unseen "{OUT_3DGS}/unseen_portals.json" --floor-to-ceiling-m {MUZE_H}
        !python /content/hibrit/hybrid/museum_curator.py --propose-only --glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --sparse "{d_sp_m}" --images "{d_img_m}" --floor-to-ceiling-m {scale_m if scale_m > 0 else 2.70} --out "{OUT_3DGS}/museum_exhibits_auto.json"
        if (OUT_3DGS / 'museum_exhibits_auto.json').is_file():
            !python /content/hibrit/hybrid/export_museum_html.py --exhibits "{OUT_3DGS}/museum_exhibits_auto.json" --glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --floor-to-ceiling-m {MUZE_H} --splat "{yup_ply}" --splat-report "{OUT_3DGS}/repair_yup_report.json" --sparse "{d_sp_m}" --images "{d_img_m}" --unseen "{OUT_3DGS}/unseen_portals.json" --out "{OUT_3DGS}/SANAL_MUZE_CEVRIMDISI.html"
            !python /content/hibrit/hybrid/export_museum_booklet.py --exhibits "{OUT_3DGS}/museum_exhibits_auto.json" --glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --floor-to-ceiling-m {MUZE_H} --unseen "{OUT_3DGS}/unseen_portals.json" --out "{OUT_3DGS}/SANAL_MUZE_KITAPCIK.html"
            if DRIVE_OUT is not None and (OUT_3DGS / 'SANAL_MUZE_CEVRIMDISI.html').is_file():
                shutil.copy2(OUT_3DGS / 'SANAL_MUZE_CEVRIMDISI.html', DRIVE_OUT / f"{SESSION_NAME}_SANAL_MUZE.html")
                print(f"🏛️ Çevrimdışı Sanal Müze HTML (Akıllı Tahta ~1 MB): {DRIVE_OUT / (SESSION_NAME + '_SANAL_MUZE.html')}")
            if DRIVE_OUT is not None and (OUT_3DGS / 'SANAL_MUZE_KITAPCIK.html').is_file():
                shutil.copy2(OUT_3DGS / 'SANAL_MUZE_KITAPCIK.html', DRIVE_OUT / f"{SESSION_NAME}_MUZE_KITAPCIK.html")

# Akıllı Görsel Eksik Kartları (siyah arka plan / beyaz Türkçe metin — hangi görselin hangi köşesi eksik!)
try:
    gap_rep_p = RECON_DIR / 'visual_gap_cards' / 'gap_cards_report.json'
    if gap_rep_p.is_file():
        grep = json.loads(gap_rep_p.read_text(encoding='utf-8'))
        db = grep['dynamic_budget']
        print(f"🃏 DİNAMİK EKSİK KARTLARI ({db['scene_label']}): {db['status']} | Kapsama %{db['cell_coverage_pct']} | Önerilen Ek: +{db['recommended_extra_frames']} kare")
        for gc in grep['cards'][:4]:
            print(f"   → {gc['photo_number']}. görselin {gc['region_tr']} kısmı eksik — {gc['instruction_tr']}")
            cp = RECON_DIR / gc['card_file']
            if cp.is_file():
                display(Image(str(cp)))
except Exception as exc:
    print(f"ℹ️ Görsel eksik kartları atlandı: {exc}")

# Otomatik 360° kapsama & Gaussian eksiklik raporu
try:
    import sys
    sys.path.insert(0, '/content/hibrit/hybrid')
    from analyze_completeness import analyze_session
    if raw_ply.exists() and not (RECON_DIR / 'ODA_3DGS_MODELI.ply').exists():
        shutil.copy2(raw_ply, RECON_DIR / 'ODA_3DGS_MODELI.ply')
    comp = analyze_session(RECON_DIR)
    print(f"📊 TARAMA SKORU: {comp['overall_score']}/100 | Kör yön: {comp['blind_sectors']} | Zayıf yön: {comp['weak_sectors']}")
    if comp.get('next_shot_guide'):
        print(f"📸 AKILLI EKSİK ÇEKİM REHBERİ (ideal tamamlayıcı: +{comp.get('ideal_extra_photos_needed', 0)} fotoğraf):")
        for g in comp['next_shot_guide']:
            print(f"   → {g['direction']}: +{g['recommended_photos']} foto — {g['tip']}")
    for a in comp['actions'][:6]:
        print(f"  - [{a['priority']}] {a['title']}")
except Exception as exc:
    print(f"ℹ️ Eksiklik analizi atlandı: {exc}")

# AŞAMA C: VLM/Kural Eleştirmen (Critic)
try:
    if not (OUT_3DGS / 'unseen_portals.json').is_file():  # MODEL modunda mesh üretilmez
        !python /content/hibrit/hybrid/portal_cap.py --recon-dir "{RECON_DIR}" --mode {PORTAL_MODE} --out "{OUT_3DGS}/unseen_portals.json"
    !python /content/hibrit/hybrid/scene_context.py --recon-dir "{RECON_DIR}" --session-dir "{RAW}" --out-3dgs "{OUT_3DGS}" --out "{OUT_3DGS}/scene_context_post.json"
    _c_img = f' --preview-image "{prev}"' if (prev.exists() and LLM_MODE in ("auto", "local_4bit", "openai_compat")) else ""
    !python /content/hibrit/hybrid/llm_director.py critic --context "{OUT_3DGS}/scene_context_post.json" --backend {LLM_MODE} {_llm_api_args} {_c_img} --out "{OUT_3DGS}/director_critic.json"
    if (OUT_3DGS / 'director_critic.json').is_file():
        _cr = json.loads((OUT_3DGS / 'director_critic.json').read_text(encoding='utf-8'))
        _cd = _cr.get('decision') or {}
        print(f"🩺 DENETMEN SONUCU ({_cr.get('backend_used')}): {_cd.get('verdict')} | Tahmini Skor: {_cd.get('quality_score_est')}/100")
        for _df in _cd.get('defects_tr') or []:
            print(f"   • {_df}")
        if _cd.get('retry_patch'):
            print(f"   💡 Önerilen ek tur ayarı: {_cd['retry_patch']}")
except Exception as exc:
    print(f"ℹ️ LLM denetmen (critic) atlandı: {exc}")

if rep.exists():
    rep_obj = json.loads(rep.read_text(encoding='utf-8'))
    lr = rep_obj.get('luma_ratio')
    if lr is not None and (lr < 0.92 or lr > 1.08):
        print(f"⚠️ PARLAKLIK UYARISI: 3DGS/Gerçek oran = {lr} (hedef 0.95–1.05). Kilitli pozlamayı veya karanlık kareleri kontrol et!")
    else:
        print(f"☀️ Parlaklık doğrulaması OK: 3DGS/Gerçek oran = {lr}")
    print("\\n=== EĞİTİM RAPORU ===")
    print(json.dumps(rep_obj, indent=2, ensure_ascii=False))
if prev.exists():
    print("Sol: Gerçek kare  |  Sağ: Üretilen 3DGS render")
    display(Image(str(prev)))

if DRIVE_OUT is not None:
    dst = DRIVE_OUT / f"{SESSION_NAME}_{ply.stem}.ply"
    shutil.copy2(ply, dst)
    print(f"💾 Google Drive yedeği: {dst}")

print(f"✅ İndirilen model: {ply.name} ({ply.stat().st_size/1048576:.2f} MB)")
print("👉 SuperSplat'ta File -> Import (File -> Open DEĞİL! Open sadece .ssproj ZIP açar, yoksa 'invalid zip' hatası verir!) veya doğrudan sahneye sürükle-bırak!")
files.download(str(ply))"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
check = json.loads(OUT.read_text(encoding="utf-8"))
assert check["nbformat"] == 4 and len(check["cells"]) == 7
print(f"VALID MASTER NOTEBOOK: {OUT} ({OUT.stat().st_size} bytes, {len(check['cells'])} cells)")
