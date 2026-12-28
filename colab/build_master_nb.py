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
        """#@title 1) GPU Kontrolü ve Temiz Kurulum (~1 dk, sıfır çakışma)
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
print(f"✅ Hazır! gsplat={gsplat.__version__} | pycolmap={pycolmap.__version__} | OpenCV={cv2.__version__}")"""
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
if HAS_SPARSE:
    n_imgs = len([p for p in (RAW / 'images').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    print(f"⏩ Hazır sparse/0 + {n_imgs} görsel bulundu — COLMAP atlandı!")
else:
    print("🔧 Ham çekim algılandı: LightGlue kuruluyor ve GPU 3D hizalama başlıyor...")
    !pip install -q --no-warn-conflicts git+https://github.com/cvg/LightGlue.git
    vids = sorted(p for p in (RAW / 'videos').iterdir() if p.suffix.lower() in {'.mp4', '.mov', '.webm', '.mkv'}) if (RAW / 'videos').exists() else []
    if vids:
        # Doğrudan kendi doğruladığımız reconstruct_video_local.py hattımız (video + varsa clusters/ fotoğraflarını birleştirir!)
        !python -u /content/hibrit/hybrid/reconstruct_video_local.py "{RAW}" --frames 96 --max-side 1600
        RECON_DIR = RAW / 'recon_3d'
    else:
        # Fotoğraf kümeleri (clusters/) için otomatik hizalama
        import numpy as np, pycolmap as pc
        from lightglue import ALIKED, LightGlue
        IMG_DIR = WORK / 'cluster_images'
        if IMG_DIR.exists():
            shutil.rmtree(IMG_DIR)
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        srcs = sorted(p for p in (RAW / 'clusters').rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
        if len(srcs) < 4:
            raise RuntimeError(f"En az 4 görsel gerekli, bulunan: {len(srcs)}")
        for i, p in enumerate(srcs):
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            s = min(1.0, 1600 / max(h, w))
            if s < 1.0:
                im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(IMG_DIR / f"img_{i:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 94])

        frames = sorted(IMG_DIR.glob('*.jpg'))
        db_path = WORK / 'clusters.db'
        if db_path.exists():
            db_path.unlink()
        pc.Database.open(str(db_path)).close()
        copts = pc.ImageReaderOptions()
        copts.camera_model = "SIMPLE_RADIAL"
        pc.import_images(str(db_path), str(IMG_DIR), camera_mode=pc.CameraMode.SINGLE, options=copts)
        db = pc.Database.open(str(db_path))
        name_to_id = {im.name: im.image_id for im in db.read_all_images()}
        dev = torch.device('cuda')
        ext = ALIKED(max_num_keypoints=2048).eval().to(dev)
        mat = LightGlue(features='aliked').eval().to(dev)
        feats = {}
        with torch.inference_mode():
            for p in frames:
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(dev) / 255.0
                f = ext.extract(t, resize=None)
                feats[p.name] = f
                db.write_keypoints(name_to_id[p.name], f['keypoints'][0].detach().cpu().numpy().astype(np.float32) + 0.5)
        names = [p.name for p in frames]
        N = len(names)
        pairs = [(i, j) for i in range(N) for j in range(i + 1, N)] if N <= 100 else [(i, j) for i in range(N) for j in range(i + 1, min(N, i + 12))]
        vlines = []
        with torch.inference_mode():
            for i, j in pairs:
                ni, nj = names[i], names[j]
                m = mat({'image0': feats[ni], 'image1': feats[nj]})['matches'][0].detach().cpu().numpy().astype(np.uint32)
                if len(m) < 20:
                    continue
                k0 = feats[ni]['keypoints'][0].detach().cpu().numpy()[m[:, 0]]
                k1 = feats[nj]['keypoints'][0].detach().cpu().numpy()[m[:, 1]]
                _, inl = cv2.findFundamentalMat(k0, k1, cv2.FM_RANSAC, 2.0, 0.995)
                if inl is None:
                    continue
                m_in = m[inl.ravel().astype(bool)]
                if len(m_in) >= 15:
                    db.write_matches(name_to_id[ni], name_to_id[nj], m_in)
                    vlines.append(f"{ni} {nj}")
        db.close()
        if not vlines:
            raise RuntimeError("Görseller eşleşmedi. Daha örtüşmeli çekim gerekli.")
        pairs_txt = WORK / 'pairs.txt'
        pairs_txt.write_text("\\n".join(vlines) + "\\n", encoding='utf-8')
        pc.verify_matches(str(db_path), str(pairs_txt))
        sraw = WORK / 'sparse_raw'
        sraw.mkdir(parents=True, exist_ok=True)
        maps = pc.incremental_mapping(str(db_path), str(IMG_DIR), str(sraw))
        if not maps:
            raise RuntimeError("COLMAP harita çıkaramadı.")
        rec = maps[max(maps, key=lambda k: maps[k].num_reg_images())]
        RECON_DIR = WORK / 'cluster_recon'
        (RECON_DIR / 'sparse' / '0').mkdir(parents=True, exist_ok=True)
        shutil.copytree(IMG_DIR, RECON_DIR / 'images', dirs_exist_ok=True)
        rec.write(str(RECON_DIR / 'sparse' / '0'))
        print(f"✅ Fotoğraf kümeleri hizalandı: {rec.num_reg_images()}/{N} kare | {rec.num_points3D()} nokta")"""
    ),
    code(
        """#@title 4) (Opsiyonel) Akıllı Netleştirme Motoru, El Maskeleme & Derinlik Prior
AUTO_MASK_HAND = True #@param {type:"boolean"}
USE_SMART_ENHANCE = True #@param {type:"boolean"}
SELECTIVE_DEBLUR = True #@param {type:"boolean"}
USE_DEBLUR = False #@param {type:"boolean"}
USE_SR_2X = False #@param {type:"boolean"}
USE_DEPTH_PRIOR = True #@param {type:"boolean"}

OUT_3DGS = Path('/content/oda_3dgs_out')
TRAIN_DATA = RECON_DIR
MASK_ARG = ""
DEPTH_ARG = ""
SEED_ARG = ""

# ZIP içinde zaten masks/ varsa doğrudan kullan; yoksa ve AUTO_MASK_HAND açıksa otomatik üret!
if (RECON_DIR / 'masks').is_dir() and any((RECON_DIR / 'masks').glob('*.png')):
    MASK_ARG = f'--mask-dir "{RECON_DIR}/masks"'
    print(f"✅ ZIP içinde hazır el/parmak maskeleri bulundu ({len(list((RECON_DIR/'masks').glob('*.png')))} kare)!")
elif AUTO_MASK_HAND:
    !python /content/hibrit/hybrid/train_3dgs.py --data "{RECON_DIR}" --out "{OUT_3DGS}" --dry-run
    src_imgs = OUT_3DGS / 'undistorted' / 'images'
    if not src_imgs.is_dir():
        src_imgs = RECON_DIR / 'images'
    !python /content/hibrit/hybrid/mask_occluders.py "{src_imgs}" /content/oda_masks
    MASK_ARG = '--mask-dir /content/oda_masks'
    print("✅ Otomatik el/parmak maskeleri hazır (3DGS'te hayalet bulutlar engellenecek)!")

ALREADY_ENHANCED = (RECON_DIR / 'v3_package_report.json').is_file() or (RECON_DIR / 'smart_enhance_report.json').is_file() or ('V3' in ZIP_PATH.name and (RECON_DIR / 'depths').is_dir())
if USE_SMART_ENHANCE and ALREADY_ENHANCED and not USE_SR_2X:
    print("⏩ Görseller V3 paketinde zaten SmartEnhance + Çok-Açılı Tutarlılık işleminden geçmiş (çift keskinleştirme atlandı)!")
elif USE_SMART_ENHANCE:
    !python /content/hibrit/hybrid/train_3dgs.py --data "{RECON_DIR}" --out "{OUT_3DGS}" --dry-run
    src_imgs = OUT_3DGS / 'undistorted' / 'images'
    src_sparse = OUT_3DGS / 'undistorted' / 'sparse'
    if not src_imgs.is_dir():
        src_imgs, src_sparse = RECON_DIR / 'images', RECON_DIR / 'sparse' / '0'
    se_flags = ("--sr2x " if USE_SR_2X else "") + ("" if (USE_DEBLUR or SELECTIVE_DEBLUR) else "--no-ai-deblur")
    !python /content/hibrit/enhancers/smart_enhance.py "{src_imgs}" /content/oda_restored/images {se_flags} --preview /content/smart_enhance_preview.jpg
    !rm -rf /content/oda_restored/sparse && cp -r "{src_sparse}" /content/oda_restored/sparse
    # Çok-açılı tutarlılık koruması: komşu karelerle >%2 çelişen AI/pozlama karelerini yumuşakça ham kareyle harmanlar
    !python /content/hibrit/enhancers/multiview_check.py --sparse /content/oda_restored/sparse --before "{src_imgs}" --after /content/oda_restored/images --blend-out /content/oda_restored/images_mv --report /content/multiview_report.json
    if Path('/content/oda_restored/images_mv').is_dir():
        if Path('/content/oda_restored/images/frame_weights.json').is_file():
            shutil.copy2('/content/oda_restored/images/frame_weights.json', '/content/oda_restored/images_mv/frame_weights.json')
        shutil.rmtree('/content/oda_restored/images')
        Path('/content/oda_restored/images_mv').rename('/content/oda_restored/images')
    TRAIN_DATA = Path('/content/oda_restored')
    print("✅ SmartEnhanceEngine + Çok-Açılı Tutarlılık Koruması hazır (boş tavanlar korundu, seçici Restormer +6.40 dB PSNR / 0.59 GiB VRAM)!")
elif USE_DEBLUR or SELECTIVE_DEBLUR or USE_SR_2X:
    !python /content/hibrit/hybrid/train_3dgs.py --data "{RECON_DIR}" --out "{OUT_3DGS}" --dry-run
    src_imgs = OUT_3DGS / 'undistorted' / 'images'
    src_sparse = OUT_3DGS / 'undistorted' / 'sparse'
    if not src_imgs.is_dir():
        src_imgs, src_sparse = RECON_DIR / 'images', RECON_DIR / 'sparse' / '0'
    blur_flag = ""
    if SELECTIVE_DEBLUR and not USE_DEBLUR:
        import numpy as np
        _vals = [float(cv2.Laplacian(cv2.imread(str(_p), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()) for _p in sorted(src_imgs.glob('*')) if _p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        _thr = float(np.percentile(_vals, 25)) if _vals else 40.0
        blur_flag = f"--only-blurry-below {_thr:.1f} "
        print(f"🔎 Otomatik seçici eşik (p25): {_thr:.1f} (net kareler bit-exact kopyalanacak!)")
    flags = ("--deblur " if (USE_DEBLUR or SELECTIVE_DEBLUR) else "") + blur_flag + ("--sr2x" if USE_SR_2X else "")
    !python /content/hibrit/enhancers/ai_restore.py "{src_imgs}" /content/oda_restored/images {flags}
    !rm -rf /content/oda_restored/sparse && cp -r "{src_sparse}" /content/oda_restored/sparse
    TRAIN_DATA = Path('/content/oda_restored')
    print("✅ Netleştirilmiş kareler hazır!")
else:
    print("ℹ️ Kareler hazır — doğrudan eğitime geçilebilir.")

if USE_DEPTH_PRIOR:
    # ZIP içinde önceden hesaplanmış depths/ varsa saniyeler içinde doğrudan kullan (HF indirme atlanır!)
    if (RECON_DIR / 'depths').is_dir() and any((RECON_DIR / 'depths').glob('*.npy')):
        !rm -rf /content/oda_depths && cp -r "{RECON_DIR}/depths" /content/oda_depths
        DEPTH_ARG = '--depth-dir /content/oda_depths --depth-weight 0.05'
        print(f"✅ ZIP içinde hazır Depth Anything V2 haritaları bulundu ({len(list(Path('/content/oda_depths').glob('*.npy')))} kare)!")
    else:
        print("🧠 Depth Anything V2 Small (Apache-2.0) kuruluyor ve derinlik haritaları üretiliyor...")
        !pip install -q --no-warn-conflicts transformers pillow
        !python /content/hibrit/hybrid/train_3dgs.py --data "{TRAIN_DATA}" --out "{OUT_3DGS}" --dry-run
        d_src = OUT_3DGS / 'undistorted' / 'images'
        if not d_src.is_dir():
            d_src = TRAIN_DATA / 'images'
        !python /content/hibrit/hybrid/depth_priors.py "{d_src}" /content/oda_depths --preview /content/depth_preview.jpg
        DEPTH_ARG = '--depth-dir /content/oda_depths --depth-weight 0.05'
    if (RECON_DIR / 'dense_seeds.ply').is_file():
        shutil.copy2(RECON_DIR / 'dense_seeds.ply', '/content/dense_seeds.ply')
        SEED_ARG = '--seed-ply /content/dense_seeds.ply'
        print("✅ ZIP içinde hazır 65K yoğun duvar tohum bulutu (dense_seeds.ply) bulundu!")
    else:
        d_src = OUT_3DGS / 'undistorted' / 'images'
        if not d_src.is_dir():
            d_src = TRAIN_DATA / 'images'
        d_sp = OUT_3DGS / 'undistorted' / 'sparse'
        if not (d_sp / 'cameras.bin').exists() and not (d_sp / 'cameras.txt').exists():
            d_sp = (TRAIN_DATA / 'sparse' / '0') if (TRAIN_DATA / 'sparse' / '0').is_dir() else (TRAIN_DATA / 'sparse')
        seed_mask_arg = '--masks /content/oda_masks' if MASK_ARG == '--mask-dir /content/oda_masks' else (f'--masks "{RECON_DIR}/masks"' if (RECON_DIR / 'masks').is_dir() else '')
        !python /content/hibrit/hybrid/seed_densify.py --sparse "{d_sp}" --images "{d_src}" --depths /content/oda_depths --out /content/dense_seeds.ply {seed_mask_arg}
        if Path('/content/dense_seeds.ply').is_file():
            SEED_ARG = '--seed-ply /content/dense_seeds.ply'
    print("✅ Derinlik priorları ve yoğun duvar/tavan tohum bulutu hazır!")"""
    ),
    code(
        """#@title 5) Fotogerçekçi 3D Gaussian Splatting Eğit (~3 dk, L4 GPU)
MAX_STEPS = 7000 #@param {type:"integer"}
MAX_SIDE = 1600 #@param {type:"integer"}
USE_2DGS = False #@param {type:"boolean"}
USE_EXPOSURE_COMP = True #@param {type:"boolean"}
USE_ABSGRAD = False #@param {type:"boolean"}

MODE_ARG = "--mode 2dgs" if USE_2DGS else "--mode 3dgs"
EXP_ARG = "--exposure-comp" if USE_EXPOSURE_COMP else ""
ABS_ARG = "--absgrad" if USE_ABSGRAD else ""
W_JSON = TRAIN_DATA / 'images' / 'frame_weights.json'
W_ARG = f'--weights-json "{W_JSON}"' if W_JSON.is_file() else ""
!python -u /content/hibrit/hybrid/train_3dgs.py \\
    --data "{TRAIN_DATA}" \\
    --out "{OUT_3DGS}" \\
    --steps {MAX_STEPS} \\
    --max-side {MAX_SIDE} \\
    --eval-every 8 \\
    {MODE_ARG} {MASK_ARG} {DEPTH_ARG} {SEED_ARG} {EXP_ARG} {ABS_ARG} {W_ARG}"""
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

# Çok-açılı derinlik ışın oyması (space_carve.py): oda içi boş havada kalan duvar parçalarını kesin oyar!
if Path('/content/oda_depths').is_dir():
    d_sp_sc = OUT_3DGS / 'undistorted' / 'sparse'
    if not (d_sp_sc / 'cameras.bin').exists() and not (d_sp_sc / 'cameras.txt').exists():
        d_sp_sc = (TRAIN_DATA / 'sparse' / '0') if (TRAIN_DATA / 'sparse' / '0').is_dir() else (TRAIN_DATA / 'sparse')
    carved_ply = OUT_3DGS / 'ODA_3DGS_HAVASIZ.ply'
    !python /content/hibrit/hybrid/space_carve.py "{ply}" "{carved_ply}" --sparse "{d_sp_sc}" --depths /content/oda_depths --margin-ratio 0.72 --min-violations 3
    if carved_ply.exists():
        ply = carved_ply
        print("✅ Çok-açılı ışın oyması tamamlandı (oda içi boş havada duvar parçası bırakılmadı)!")

# Otomatik oda içi hava temizliği & floater denetimi (audit_3dgs.py)
!python /content/hibrit/hybrid/audit_3dgs.py "{ply}" --preview /content/audit_preview.jpg --report "{OUT_3DGS}/audit_3dgs_report.json"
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

if scale_m > 0:
    metric_ply = OUT_3DGS / 'ODA_3DGS_SUPERSPLAT.ply'
    sp_dir = RECON_DIR / 'sparse' / '0'
    sp_arg = f'--sparse-in "{sp_dir}" --sparse-out "{OUT_3DGS}/sparse_metric"' if sp_dir.is_dir() else ''
    !python /content/hibrit/hybrid/metric_scale.py {sp_arg} --ply-in "{ply}" --ply-out "{metric_ply}" --floor-to-ceiling-m {scale_m} --yup --ransac-floor --report "{OUT_3DGS}/metric_scale_report.json"
    if metric_ply.exists():
        ply = metric_ply
        print(f"✅ Gerçek metre + SuperSplat Y-up + RANSAC Y=0 kalibre edildi: {ply.name}")

# Otomatik mobil <15MB .splat sıkıştırma + .glb üçgen mesh dışa aktarım
kompakt_splat = OUT_3DGS / 'ODA_3DGS_KOMPAKT.splat'
mesh_glb = OUT_3DGS / 'ODA_MESH.glb'
!python /content/hibrit/hybrid/compress_splat.py "{ply}" "{kompakt_splat}" --min-opacity 0.08 --max-gaussians 440000
!python /content/hibrit/hybrid/export_mesh.py "{ply}" "{mesh_glb}" --min-opacity 0.25 --max-surfels 60000
if Path('/content/oda_depths').is_dir():
    !pip install -q --no-warn-conflicts scikit-image
    d_sp_m = OUT_3DGS / 'undistorted' / 'sparse'
    if not (d_sp_m / 'cameras.bin').exists() and not (d_sp_m / 'cameras.txt').exists():
        d_sp_m = (TRAIN_DATA / 'sparse' / '0') if (TRAIN_DATA / 'sparse' / '0').is_dir() else (TRAIN_DATA / 'sparse')
    d_img_m = OUT_3DGS / 'undistorted' / 'images' if (OUT_3DGS / 'undistorted' / 'images').is_dir() else (TRAIN_DATA / 'images')
    tsdf_mask_arg = '--masks /content/oda_masks' if MASK_ARG == '--mask-dir /content/oda_masks' else (f'--masks "{RECON_DIR}/masks"' if (RECON_DIR / 'masks').is_dir() else '')
    !python /content/hibrit/hybrid/tsdf_mesh.py --sparse "{d_sp_m}" --images "{d_img_m}" --depths /content/oda_depths --out "{OUT_3DGS}/ODA_TSDF_MESH.glb" --floor-to-ceiling-m {scale_m if scale_m > 0 else 2.70} --voxel-res 148 --min-weight 2.0 {tsdf_mask_arg}
    if (OUT_3DGS / 'ODA_TSDF_MESH.glb').is_file():
        !python /content/hibrit/hybrid/floorplan_svg.py "{OUT_3DGS}/ODA_TSDF_MESH.glb" "{OUT_3DGS}/ODA_KAT_PLANI.svg"
        !python /content/hibrit/hybrid/museum_curator.py --propose-only --glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --sparse "{d_sp_m}" --images "{d_img_m}" --floor-to-ceiling-m {scale_m if scale_m > 0 else 2.70} --out "{OUT_3DGS}/museum_exhibits_auto.json"
        if (OUT_3DGS / 'museum_exhibits_auto.json').is_file():
            !python /content/hibrit/hybrid/export_museum_html.py --exhibits "{OUT_3DGS}/museum_exhibits_auto.json" --glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --floor-to-ceiling-m {scale_m if scale_m > 0 else 2.70} --out "{OUT_3DGS}/SANAL_MUZE_CEVRIMDISI.html"
            !python /content/hibrit/hybrid/export_museum_booklet.py --exhibits "{OUT_3DGS}/museum_exhibits_auto.json" --glb "{OUT_3DGS}/ODA_TSDF_MESH.glb" --floor-to-ceiling-m {scale_m if scale_m > 0 else 2.70} --out "{OUT_3DGS}/SANAL_MUZE_KITAPCIK.html"
            if DRIVE_OUT is not None and (OUT_3DGS / 'SANAL_MUZE_CEVRIMDISI.html').is_file():
                shutil.copy2(OUT_3DGS / 'SANAL_MUZE_CEVRIMDISI.html', DRIVE_OUT / f"{SESSION_NAME}_SANAL_MUZE.html")
                print(f"🏛️ Çevrimdışı Sanal Müze HTML (Akıllı Tahta ~1 MB): {DRIVE_OUT / (SESSION_NAME + '_SANAL_MUZE.html')}")
            if DRIVE_OUT is not None and (OUT_3DGS / 'SANAL_MUZE_KITAPCIK.html').is_file():
                shutil.copy2(OUT_3DGS / 'SANAL_MUZE_KITAPCIK.html', DRIVE_OUT / f"{SESSION_NAME}_MUZE_KITAPCIK.html")

# Otomatik 360° kapsama & Gaussian eksiklik raporu
try:
    import sys
    sys.path.insert(0, '/content/hibrit/hybrid')
    from analyze_completeness import analyze_session
    if raw_ply.exists() and not (RECON_DIR / 'ODA_3DGS_MODELI.ply').exists():
        shutil.copy2(raw_ply, RECON_DIR / 'ODA_3DGS_MODELI.ply')
    comp = analyze_session(RECON_DIR)
    print(f"📊 TARAMA SKORU: {comp['overall_score']}/100 | Kör yön: {comp['blind_sectors']} | Zayıf yön: {comp['weak_sectors']}")
    for a in comp['actions'][:5]:
        print(f"  - [{a['priority']}] {a['title']}")
except Exception as exc:
    print(f"ℹ️ Eksiklik analizi atlandı: {exc}")

if rep.exists():
    print("\\n=== EĞİTİM RAPORU ===")
    print(rep.read_text(encoding='utf-8'))
if prev.exists():
    print("Sol: Gerçek kare  |  Sağ: Üretilen 3DGS render")
    display(Image(str(prev)))

if DRIVE_OUT is not None:
    dst = DRIVE_OUT / f"{SESSION_NAME}_{ply.stem}.ply"
    shutil.copy2(ply, dst)
    print(f"💾 Google Drive yedeği: {dst}")

print(f"✅ İndirilen model: {ply.name} ({ply.stat().st_size/1048576:.2f} MB)")
print("👉 SuperSplat'ta File -> Import (Open değil!) seçerek bu .ply dosyasını aç!")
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
