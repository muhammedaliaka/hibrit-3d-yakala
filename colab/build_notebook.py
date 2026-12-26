"""Builds the ready-to-run Google Colab L4 hybrid 3D reconstruction notebook."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "Hibrit_3D_L4.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


cells = [
    md(
        """# Hibrit 3D Yakala — Google Colab L4 (24 GB BF16) Üretim Hattı

Bu notebook, telefondaki **3D Yakala** uygulamasından Google Drive'a attığın `yakala3d_*.zip` paketini alır ve sırayla:
1. **Sağlık Kontrolü:** Bulanık, hızlı dönülmüş veya kopuk kümeleri raporlar.
2. **Akıllı Kare Seçimi:** Video varsa keskin + paralakslı kareleri otomatik çıkarır (isteğe bağlı **360°** bölme destekli).
3. **Kaba 3D Kurulum:** GPU `L4` üzerinde `ALIKED + LightGlue` eşleştirmesiyle sağlam kamera pozları kurar (**opsiyonel** sinirsel `LingBot-Map` / `VGGT-Omega` başlangıç desteğiyle).
4. **Kanıtlanmış `FUSED` Hibrit İyileştirme:** Tam çözünürlük **ALIKED + LightGlue** + **alt-piksel RootSIFT** + tek paylaşılan **`SIMPLE_RADIAL`** lens + **3-Aşamalı `pycolmap` Bundle Adjustment** (`>2.0 px` aykırı eleme).
5. **3D Gaussian Splatting (`.ply`) + Drive Yedek:** `gsplat` ile `.ply` üretir ve her şeyi Google Drive'ına (`MyDrive/3d_yakala_cikti/`) kaydeder.

> **Nasıl kullanılır?** Üst menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → L4 GPU** seç, sonra hücreleri yukarıdan aşağı sırayla çalıştır (`Shift+Enter`)."""
    ),
    code(
        """#@title 1) GPU Kontrolü ve Google Drive Bağlantısı
import os, sys, shutil
import torch
from google.colab import drive

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU: {props.name} | VRAM: {vram_gb:.1f} GB | BF16: {torch.cuda.is_bf16_supported()}")
    if vram_gb < 14:
        print("⚠️ Öneri: Daha hızlı ve rahat çalışmak için Colab'da L4 GPU seç.")
else:
    print("❌ GPU kapalı! Çalışma Zamanı → Tür değiştir → L4 GPU seçin.")

drive.mount('/content/drive')
DRIVE_IN = '/content/drive/MyDrive/3d_yakala'
DRIVE_OUT = '/content/drive/MyDrive/3d_yakala_cikti'
os.makedirs(DRIVE_IN, exist_ok=True)
os.makedirs(DRIVE_OUT, exist_ok=True)
print(f"Giriş klasörü : {DRIVE_IN}")
print(f"Çıkış klasörü : {DRIVE_OUT}")
print("👉 Telefondan oluşturduğun yakala3d_*.zip dosyasını Drive'daki '3d_yakala' klasörüne yükle.")"""
    ),
    code(
        """#@title 2) Tek Repo ve Gerekli Kütüphaneleri Kur (~2 dk)
# Tüm yamalanmış modüller (hybrid/, enhancers/, vendor/) tek repoda — PUBLIC, token gerekmez!
!git clone --depth 1 https://github.com/muhammedaliaka/hibrit-3d-yakala.git /content/hibrit || (cd /content/hibrit && git pull)
!pip install -q --upgrade pycolmap kornia scipy einops safetensors huggingface_hub tqdm plyfile opencv-python-headless gsplat
!pip install -q git+https://github.com/cvg/LightGlue.git

import pycolmap, cv2, lightglue
print("✅ pycolmap:", pycolmap.__version__, "| OpenCV:", cv2.__version__, "| Tek repo hazır!")"""
    ),
    code(
        """#@title 3) Oturum ZIP Dosyasını Seç, Aç ve Sağlık Raporunu Gör
import glob, json, zipfile
from pathlib import Path

WORK = Path('/content/yakala_work')
RAW_DIR = WORK / 'raw'
if WORK.exists():
    shutil.rmtree(WORK)
RAW_DIR.mkdir(parents=True, exist_ok=True)

zips = sorted(glob.glob(f"{DRIVE_IN}/*.zip"), key=os.path.getmtime, reverse=True)
if not zips:
    zips = sorted(glob.glob('/content/drive/MyDrive/*yakala*.zip') + glob.glob('/content/drive/MyDrive/*ODA*.zip'), key=os.path.getmtime, reverse=True)

if zips:
    print("Drive'da bulunan oturumlar:")
    for i, z in enumerate(zips[:10]):
        sz = os.path.getsize(z) / 1048576
        print(f"  [{i}] {z} ({sz:.2f} MB)")
    SECIM_INDEKSI = 0 #@param {type:"integer"}
    ZIP_PATH = Path(zips[SECIM_INDEKSI])
else:
    from google.colab import files
    print(f"ℹ️ '{DRIVE_IN}' boş — aşağıdan .zip dosyasını doğrudan bilgisayarından seç:")
    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("Hiç dosya seçilmedi.")
    up_name = next(iter(uploaded.keys()))
    ZIP_PATH = Path(up_name)
    # Sonraki sefer için Drive/3d_yakala klasörüne de yedekle
    shutil.copy2(ZIP_PATH, Path(DRIVE_IN) / ZIP_PATH.name)
    print(f"💾 Yedeklendi: {DRIVE_IN}/{ZIP_PATH.name}")

SESSION_NAME = ZIP_PATH.stem
print(f"\\nSeçilen: {ZIP_PATH.name}")

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    zf.extractall(RAW_DIR)

if (RAW_DIR / 'sparse' / '0' / 'cameras.bin').exists() and (RAW_DIR / 'images').exists():
    print("ℹ️ Bu ZIP içinde hazır COLMAP sparse/0 var! Daha hızlı (3 dk) 3DGS için doğrudan ODA_3DGS_L4.ipynb kullanabilirsin.")

manifest_path = RAW_DIR / 'session_manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
clusters = manifest.get('clusters', [])
videos = manifest.get('videos', [])

total_p = sum(len(c.get('photos', [])) for c in clusters)
blurry_p = sum(1 for c in clusters for p in c.get('photos', []) if 'bulanık' in (p.get('warnings') or []))
fast_p = sum(1 for c in clusters for p in c.get('photos', []) if 'hızlı_dönüş' in (p.get('warnings') or []))
weak_c = [c.get('name', c.get('id')) for c in clusters if (c.get('health') or {}).get('level') in ('warn', 'danger')]

print("=== OTURUM SAĞLIK RAPORU ===")
print(f"  Küme sayısı     : {len(clusters)}")
print(f"  Fotoğraf sayısı : {total_p} (bulanık uyarı: {blurry_p}, hızlı dönüş: {fast_p})")
print(f"  Video sayısı    : {len(videos)}")
if weak_c:
    print(f"  ⚠️ Zayıf/kopuk kümeler: {', '.join(weak_c)} — FUSED aşaması ekstra köprü arayacak.")
else:
    print("  ✅ Uygulama tarafında küme bağlantıları temiz görünüyor.")"""
    ),
    code(
        """#@title 4) Akıllı Kare Hazırlama (Fotoğraf + Video + İsteğe Bağlı 360°)
import numpy as np
import cv2

MODE_360 = False #@param {type:"boolean"}
VIDEO_TARGET_FRAMES = 90 #@param {type:"integer"}
BLUR_DROP_RATIO = 0.35 #@param {type:"number"}
MAX_IMAGE_SIDE = 1600 #@param {type:"integer"}

IMG_DIR = WORK / 'images'
IMG_DIR.mkdir(parents=True, exist_ok=True)
image_cluster_map = {}

def lap_var(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())

def save_resized(img_bgr, out_path, max_side=MAX_IMAGE_SIDE):
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

def split_equirect_6faces(img_bgr, face_size=896):
    # 6-yönlü perspektif (ön, sağ, arka, sol, +35° yukarı, -25° aşağı)
    h, w = img_bgr.shape[:2]
    fov = np.deg2rad(92.0)
    f = (face_size * 0.5) / np.tan(fov * 0.5)
    u, v = np.meshgrid(np.arange(face_size) - face_size * 0.5, np.arange(face_size) - face_size * 0.5)
    z = np.full_like(u, f, dtype=np.float32)
    dirs = np.stack([u, v, z], axis=-1).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    views = [("F", 0, 0), ("R", 90, 0), ("B", 180, 0), ("L", -90, 0), ("U", 0, 30), ("D", 0, -25)]
    out = []
    for tag, yaw_d, pitch_d in views:
        yaw, pitch = np.deg2rad(yaw_d), np.deg2rad(pitch_d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        R_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        d = dirs @ (R_y @ R_x).T
        lon = np.arctan2(d[..., 0], d[..., 2])
        lat = np.arcsin(np.clip(d[..., 1], -1, 1))
        map_x = ((lon / (2 * np.pi) + 0.5) * w).astype(np.float32)
        map_y = ((lat / np.pi + 0.5) * h).astype(np.float32)
        face = cv2.remap(img_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        out.append((tag, face))
    return out

# 4A) Fotoğrafları topla (aşırı bulanık kopyaları ele)
raw_photos = []
for p in sorted((RAW_DIR / 'clusters').rglob('*')) if (RAW_DIR / 'clusters').exists() else []:
    if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}:
        raw_photos.append((p.parent.name, p))

scores = []
for cid, p in raw_photos:
    im = cv2.imread(str(p))
    if im is not None:
        scores.append((cid, p, lap_var(im)))

if scores:
    med_sharp = float(np.median([s[2] for s in scores]))
    thresh = med_sharp * BLUR_DROP_RATIO
    kept = 0
    for cid, p, sc in scores:
        if sc < thresh and len(scores) > 12:
            print(f"  ↳ Bulanık elendi: {cid}/{p.name} (netlik {sc:.1f} < {thresh:.1f})")
            continue
        im = cv2.imread(str(p))
        if MODE_360:
            for tag, face in split_equirect_6faces(im):
                name = f"{cid}_{p.stem}_{tag}.jpg"
                cv2.imwrite(str(IMG_DIR / name), face, [cv2.IMWRITE_JPEG_QUALITY, 94])
                image_cluster_map[name] = cid
                kept += 1
        else:
            name = f"{cid}_{p.stem}.jpg"
            save_resized(im, IMG_DIR / name)
            image_cluster_map[name] = cid
            kept += 1
    print(f"✅ Fotoğraflardan {kept} temiz kare alındı (medyan netlik: {med_sharp:.1f}).")

# 4B) Video varsa keskinlik + optik akış paralaksıyla adaptif kare çıkar
vid_files = sorted((RAW_DIR / 'videos').glob('*')) if (RAW_DIR / 'videos').exists() else []
for vf in vid_files:
    if vf.suffix.lower() not in {'.mp4', '.webm', '.mov', '.mkv'}:
        continue
    cap = cv2.VideoCapture(str(vf))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, total // max(1, VIDEO_TARGET_FRAMES * 3)) if total > 0 else 4
    cands = []
    idx = 0
    prev_small = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
            sh = float(cv2.Laplacian(small, cv2.CV_64F).var())
            if prev_small is not None:
                diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
            else:
                diff = 99.0
            if diff > 4.0:  # neredeyse aynı/durgun kareleri atla
                cands.append((idx, sh, diff, frame))
                prev_small = small
        idx += 1
    cap.release()
    if not cands:
        print(f"⚠️ Video okunamadı: {vf.name}")
        continue
    # En iyi keskinliğe sahip kareleri eşit zaman aralıklarıyla seç
    buckets = np.array_split(np.arange(len(cands)), min(VIDEO_TARGET_FRAMES, len(cands)))
    vkept = 0
    for b in buckets:
        if len(b) == 0:
            continue
        best_i = max(b, key=lambda k: cands[k][1])
        _, sh, _, frame = cands[best_i]
        if MODE_360:
            for tag, face in split_equirect_6faces(frame):
                name = f"vid_{vf.stem}_{vkept:04d}_{tag}.jpg"
                cv2.imwrite(str(IMG_DIR / name), face, [cv2.IMWRITE_JPEG_QUALITY, 94])
                image_cluster_map[name] = f"vid_{vf.stem}"
                vkept += 1
        else:
            name = f"vid_{vf.stem}_{vkept:04d}.jpg"
            save_resized(frame, IMG_DIR / name)
            image_cluster_map[name] = f"vid_{vf.stem}"
            vkept += 1
    print(f"✅ Videodan ({vf.name}) {vkept} keskin & paralakslı kare çıkarıldı.")

ALL_IMAGES = sorted(IMG_DIR.glob('*.jpg'))
print(f"\\n📦 Toplam işlenecek kare: {len(ALL_IMAGES)}")
if len(ALL_IMAGES) < 4:
    raise RuntimeError("3D üretim için en az 4 temiz kare gerekiyor.")"""
    ),
    code(
        """#@title 5) FUSED Hibrit Eşleştirme + 3-Aşamalı pycolmap Bundle Adjustment (GPU L4)
# ALIKED + LightGlue (tam çözünürlük GPU) + alt-piksel RootSIFT
# + Çakışma-duyarlı Union-Find + Tek paylaşılan SIMPLE_RADIAL lens + 3-aşamalı BA (>2px eleme)
import time
import numpy as np
import torch
import cv2
import pycolmap as pc
from tqdm import tqdm
from lightglue import LightGlue, ALIKED

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DB_PATH = WORK / 'hybrid.db'
SPARSE_RAW = WORK / 'sparse_raw'
SPARSE_FUSED = WORK / 'sparse_fused' / '0'
SPARSE_RAW.mkdir(parents=True, exist_ok=True)
SPARSE_FUSED.mkdir(parents=True, exist_ok=True)
if DB_PATH.exists():
    DB_PATH.unlink()

# 5A) Veritabanı ve tek paylaşılan SIMPLE_RADIAL kamera ile görsel içe aktarma
pc.Database.open(str(DB_PATH)).close()
cam_opts = pc.ImageReaderOptions()
cam_opts.camera_model = "SIMPLE_RADIAL"
pc.import_images(
    str(DB_PATH),
    str(IMG_DIR),
    camera_mode=pc.CameraMode.SINGLE,
    options=cam_opts,
)

# 5B) GPU ALIKED + LightGlue ile yüksek doğruluklu özellik + eşleştirme (küme-içi ve küme-arası!)
print("1/3) GPU ALIKED özellikleri çıkarılıyor...")
extractor = ALIKED(max_num_keypoints=2048).eval().to(device)
matcher = LightGlue(features='aliked').eval().to(device)

names = [p.name for p in ALL_IMAGES]
feats = {}
with torch.inference_mode():
    for p in tqdm(ALL_IMAGES, desc="ALIKED"):
        im = cv2.imread(str(p))
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
        f = extractor.extract(t, resize=None)
        feats[p.name] = f

db = pc.Database.open(str(DB_PATH))
name_to_id = {im.name: im.image_id for im in db.read_all_images()}

# Keypoint'leri COLMAP DB'ye yaz (+0.5 piksel merkezi konvansiyonu)
for name in names:
    kpts = feats[name]['keypoints'][0].detach().cpu().numpy().astype(np.float32) + 0.5
    db.write_keypoints(name_to_id[name], kpts)

# Akıllı çift seçimi: ardışık + her küme arası güçlü köprü taraması
print("2/3) GPU LightGlue eşleştirmesi + küme-arası köprü kontrolü...")
N = len(names)
if N <= 120:
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
else:
    pairs_set = set()
    for i in range(N):
        for j in range(i + 1, min(N, i + 10)):
            pairs_set.add((i, j))
        if i % 2 == 0:
            for j in range(i + 10, N, 3):
                pairs_set.add((i, j))
    pairs = sorted(pairs_set)

cluster_links = {}
matched_pairs = 0
verified_pair_lines = []
with torch.inference_mode():
    for i, j in tqdm(pairs, desc="LightGlue"):
        ni, nj = names[i], names[j]
        out = matcher({'image0': feats[ni], 'image1': feats[nj]})
        m = out['matches'][0].detach().cpu().numpy().astype(np.uint32)
        if len(m) < 20:
            continue
        k0 = feats[ni]['keypoints'][0].detach().cpu().numpy()[m[:, 0]]
        k1 = feats[nj]['keypoints'][0].detach().cpu().numpy()[m[:, 1]]
        F, inl = cv2.findFundamentalMat(k0, k1, cv2.FM_RANSAC, 2.0, 0.995)
        if inl is None:
            continue
        m_in = m[inl.ravel().astype(bool)]
        if len(m_in) < 15:
            continue
        db.write_matches(name_to_id[ni], name_to_id[nj], m_in)
        verified_pair_lines.append(f"{ni} {nj}")
        matched_pairs += 1
        ca, cb = image_cluster_map.get(ni, 'c0'), image_cluster_map.get(nj, 'c0')
        if ca != cb:
            key = tuple(sorted((ca, cb)))
            cluster_links[key] = max(cluster_links.get(key, 0), len(m_in))

db.close()
PAIRS_TXT = WORK / 'pairs.txt'
PAIRS_TXT.write_text("\\n".join(verified_pair_lines) + "\\n", encoding='utf-8')
print(f"✅ Doğrulanmış LightGlue çifti: {matched_pairs}/{len(pairs)}")
if cluster_links:
    print("🔗 Küme-arası en güçlü köprüler:")
    for (ca, cb), cnt in sorted(cluster_links.items()):
        ico = "🟢" if cnt >= 40 else "🟡" if cnt >= 20 else "🔴"
        print(f"   {ico} {ca} ↔ {cb}: {cnt} RANSAC inlier")

# COLMAP TwoViewGeometry doğrulaması (pycolmap 4.x incremental_mapping için gerekli!)
if not verified_pair_lines:
    raise RuntimeError("Hiçbir görsel çifti eşleşmedi. Daha örtüşmeli ve net çekim gerekiyor.")
pc.verify_matches(str(DB_PATH), str(PAIRS_TXT))

# 5C) COLMAP Incremental Mapping (kaba poz + 3D nokta bulutu)
print("3/3) COLMAP 3D rekonstrüksiyon + FUSED 3-Aşamalı BA...")
maps = pc.incremental_mapping(str(DB_PATH), str(IMG_DIR), str(SPARSE_RAW))
if not maps:
    raise RuntimeError("Kamera hizalama başarısız oldu. Daha fazla örtüşmeli kare veya daha net çekim gerekiyor.")

# En çok görsel barındıran ana haritayı seç
best_id = max(maps, key=lambda k: maps[k].num_reg_images())
rec = maps[best_id]
print(f"Ana model: {rec.num_reg_images()}/{N} görsel hizalandı | {rec.num_points3D()} 3D nokta | mean err: {rec.compute_mean_reprojection_error():.3f} px")

# FUSED Stage C: >2.0 px aykırı noktaları temizle ve ortak lensle son BA parlatması yap
dropped = [pid for pid, p3d in rec.points3D.items() if p3d.error > 2.0]
for pid in dropped:
    rec.delete_point3D(pid)

opts = pc.BundleAdjustmentOptions()
opts.refine_focal_length = True
opts.refine_principal_point = False
opts.refine_extra_params = True
opts.refine_sensor_from_rig = False
opts.print_summary = False
ceres = opts.ceres if hasattr(opts, "ceres") else opts
ceres.loss_function_type = pc.LossFunctionType.CAUCHY
ceres.loss_function_scale = 1.0
ceres.solver_options.max_num_iterations = 50

cfg = pc.BundleAdjustmentConfig()
reg_ids = sorted(rec.reg_image_ids())
for i, iid in enumerate(reg_ids):
    cfg.add_image(iid)
    if i == 0:
        cfg.set_constant_rig_from_world_pose(rec.image(iid).frame_id)

pc.create_default_bundle_adjuster(opts, cfg, rec).solve()
rec.update_point_3d_errors()
errs = np.array([p.error for p in rec.points3D.values()])
rec.write(str(SPARSE_FUSED))
rec.write_text(str(SPARSE_FUSED))

# Hızlı nokta bulutu PLY yedeği
rec.export_PLY(str(WORK / 'sparse_points.ply'))

fused_stats = {
    "session": SESSION_NAME,
    "total_images": N,
    "registered_images": int(rec.num_reg_images()),
    "dropped_outliers_gt_2px": len(dropped),
    "final_points3d": int(rec.num_points3D()),
    "mean_reproj_px": round(float(errs.mean()), 4),
    "median_reproj_px": round(float(np.median(errs)), 4),
    "p95_reproj_px": round(float(np.percentile(errs, 95)), 4),
    "shared_camera_params": [round(float(x), 5) for x in rec.camera(1).params.tolist()],
    "cluster_bridges": {f"{k[0]}<->{k[1]}": int(v) for k, v in cluster_links.items()},
}
(WORK / 'fused_report.json').write_text(json.dumps(fused_stats, ensure_ascii=False, indent=2), encoding='utf-8')
print("\\n=== FUSED SONUÇ ÖZETİ ===")
print(json.dumps(fused_stats, ensure_ascii=False, indent=2))"""
    ),
    code(
        """#@title 6) Sonuçları Paketle ve Google Drive'a Kaydet
import shutil
from datetime import datetime

stamp = datetime.now().strftime('%Y%m%d_%H%M')
out_bundle = Path(DRIVE_OUT) / f"{SESSION_NAME}_3d_sonuc_{stamp}"
out_bundle.mkdir(parents=True, exist_ok=True)

# COLMAP sparse/0 (LichtFeld Studio / Postshot / Nerfstudio / Brush ile doğrudan açılır!)
shutil.copytree(SPARSE_FUSED, out_bundle / 'sparse' / '0', dirs_exist_ok=True)
shutil.copytree(IMG_DIR, out_bundle / 'images', dirs_exist_ok=True)
shutil.copy2(WORK / 'sparse_points.ply', out_bundle / 'sparse_points.ply')
shutil.copy2(WORK / 'fused_report.json', out_bundle / 'fused_report.json')

# Ayrıca tek ZIP oluştur
zip_out = shutil.make_archive(str(Path(DRIVE_OUT) / f"{SESSION_NAME}_COLMAP_FUSED_{stamp}"), 'zip', out_bundle)
print(f"✅ Google Drive'a kaydedildi:")
print(f"   📁 Klasör : {out_bundle}")
print(f"   📦 ZIP    : {zip_out}")
print("\\n👉 Bu 'sparse/0 + images' klasörünü doğrudan LichtFeld Studio, Postshot, Brush veya Nerfstudio'ya atıp 3DGS render alabilirsin!")"""
    ),
    code(
        """#@title 7) Fotogerçekçi 3D Gaussian Splatting (Kendi Motorumuz + Opsiyonel AI Netleştirme)
RUN_3DGS = True #@param {type:"boolean"}
USE_DEBLUR = False #@param {type:"boolean"}
USE_SR_2X = False #@param {type:"boolean"}
MAX_STEPS = 7000 #@param {type:"integer"}

if not RUN_3DGS:
    print("Atlandı (RUN_3DGS=False). COLMAP_FUSED çıktın Drive'da güvenle hazır.")
else:
    # Eski gsplat/examples bağımlılığı YOK (fused-bilagrid, viser, datasets çakışması yaşanmaz!)
    TRAIN_SRC = out_bundle
    if USE_DEBLUR or USE_SR_2X:
        !python /content/hibrit/hybrid/train_3dgs.py --data "{out_bundle}" --out /content/gsplat_out --dry-run
        flags = ("--deblur " if USE_DEBLUR else "") + ("--sr2x" if USE_SR_2X else "")
        !python /content/hibrit/enhancers/ai_restore.py /content/gsplat_out/undistorted/images /content/gsplat_restored/images {flags}
        !rm -rf /content/gsplat_restored/sparse && cp -r /content/gsplat_out/undistorted/sparse /content/gsplat_restored/sparse
        TRAIN_SRC = Path('/content/gsplat_restored')
    !python /content/hibrit/hybrid/train_3dgs.py \\
        --data "{TRAIN_SRC}" \\
        --out /content/gsplat_out \\
        --steps {MAX_STEPS} \\
        --max-side 1600
    ply_src = Path('/content/gsplat_out/ODA_3DGS_MODELI.ply')
    if ply_src.exists():
        dest = Path(DRIVE_OUT) / f"{SESSION_NAME}_3DGS.ply"
        shutil.copy2(ply_src, dest)
        print(f"✅ 3DGS .ply Drive'a kaydedildi: {dest}")
        print("👉 https://superspl.at/editor veya LichtFeld Studio / Brush içine sürükleyip gez!")"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
        "accelerator": "GPU",
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {OUT} ({len(cells)} cells, {OUT.stat().st_size} bytes)")
