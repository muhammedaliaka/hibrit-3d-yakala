"""Builds the optional FeedForward 360° / Textureless Colab L4 notebook.

Kept strictly separate from `TEK_TIK_3DGS.ipynb` so heavy Hugging Face / transformer
dependencies and non-commercial gated model logins never introduce pip conflicts into
the main zero-error workflow.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "FEEDFORWARD_360_L4.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.splitlines()]}


cells = [
    md(
        """# 🌐 FeedForward 360° / Dokusuz Alan → 3DGS (Opsiyonel Colab L4)

`Draftmode25/FeedForward-for-LichtFeld-Studio` iş akışından ilham alan **opsiyonel** hat:
- **360° equirectangular videoları** otomatik olarak üst üste binen `PINHOLE` karelere böler (`hybrid/equirect_split.py`, ±180° dikişsiz sarma).
- **VRAM bütçesini** otomatik hesaplar (`L4 22 GB` için güvenli kare sınırı).
- **Dokusuz beyaz duvarlarda** klasik COLMAP'in zorlandığı kliplerde `VGGT-Omega` veya `VGGT` tahminlerini `sparse/0` formatına dönüştürüp (`hybrid/feedforward_prep.py`) doğrudan bizim **`train_3dgs.py` → `space_carve.py` → `tsdf_mesh.py` → `floorplan_svg.py`** hattımıza bağlar.

> ⚠️ **Lisans uyarısı:** `VGGT-Omega` (`facebook/VGGT-Omega`) ve `LingBot-Map 2.0` (`CC BY-NC 4.0`) ağırlıkları **ticari olmayan** araştırma kullanımına yöneliktir. `VGGT-Omega` için Hugging Face'de erişim onayı ve token girişi gerekir. Ana sıfır-çakışmalı akış için her zaman [`TEK_TIK_3DGS.ipynb`](TEK_TIK_3DGS.ipynb) kullan."""
    ),
    code(
        """#@title 1) GPU Kontrolü, Repo ve VRAM Bütçe Hesabı
import os, json, glob, shutil, zipfile, subprocess
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU kapalı! Çalışma Zamanı -> L4 GPU seç.")

p = torch.cuda.get_device_properties(0)
VRAM_GB = p.total_memory / 1024**3
print(f"✅ GPU: {p.name} | VRAM: {VRAM_GB:.1f} GB")

if os.path.isdir('/content/hibrit/.git'):
    !git -C /content/hibrit pull --quiet
else:
    !rm -rf /content/hibrit && git clone --depth 1 --quiet https://github.com/muhammedaliaka/hibrit-3d-yakala.git /content/hibrit

!pip install -q --no-warn-conflicts pycolmap opencv-python-headless gsplat einops plyfile scikit-image

BACKEND = "vggt-omega" #@param ["vggt-omega", "vggt", "lingbot-map-v2"]
RESOLUTION = 512 #@param {type:"integer"}
LOW_VRAM_INT8 = False #@param {type:"boolean"}
VIEWS_PER_PANO = 7 #@param {type:"integer"}

!python /content/hibrit/hybrid/feedforward_prep.py budget --vram-gb {VRAM_GB:.1f} --model {BACKEND} --res {RESOLUTION} --views-per-pano {VIEWS_PER_PANO} {"--int8" if LOW_VRAM_INT8 else ""}"""
    ),
    code(
        """#@title 2) 360° Video veya Normal Klip Yükle ve Pinhole Karelere Böl
from google.colab import files
import cv2

PRESET_360 = "indoor7" #@param ["indoor7", "indoor8", "horizon6", "cube6"]
FPS_360 = 1.0 #@param {type:"number"}
PINHOLE_SIZE = 960 #@param {type:"integer"}
MAX_TOTAL_VIEWS = 112 #@param {type:"integer"}

WORK = Path('/content/ff_run')
RAW = WORK / 'raw'
if RAW.exists():
    shutil.rmtree(RAW)
RAW.mkdir(parents=True, exist_ok=True)

uploaded = files.upload()
if not uploaded:
    raise RuntimeError("Hiç dosya yüklenmedi!")
up_path = Path(next(iter(uploaded.keys()))).resolve()

SPLIT_DIR = WORK / 'split'
if SPLIT_DIR.exists():
    shutil.rmtree(SPLIT_DIR)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

if up_path.suffix.lower() == '.zip':
    with zipfile.ZipFile(up_path, 'r') as zf:
        zf.extractall(RAW)
    vids = sorted(RAW.rglob('*.mp4')) + sorted(RAW.rglob('*.mov'))
    input_media = vids[0] if vids else RAW
else:
    input_media = up_path

is_360 = False
if input_media.is_file() and input_media.suffix.lower() in {'.mp4', '.mov', '.mkv', '.webm'}:
    cap = cv2.VideoCapture(str(input_media))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    is_360 = abs((w / max(1, h)) - 2.0) <= 0.14
    print(f"Video: {input_media.name} ({w}x{h}) -> {'360° EQUIRECTANGULAR' if is_360 else 'NORMAL LENSLİ'}")
elif input_media.is_file() and input_media.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
    im = cv2.imread(str(input_media))
    h, w = im.shape[:2]
    is_360 = abs((w / max(1, h)) - 2.0) <= 0.14

if is_360:
    !python /content/hibrit/hybrid/equirect_split.py "{input_media}" "{SPLIT_DIR}" --preset {PRESET_360} --fps {FPS_360} --size {PINHOLE_SIZE} --max-total-views {MAX_TOTAL_VIEWS}
    IMG_DIR = SPLIT_DIR / 'images'
    # İsteğe bağlı: Depth Anything V2 sonrası `pano_depth_align.py` ile halka dikişi + tavan/zemin kutup derinliklerini eşitle!
    print("💡 Tavan/zemin derinlik hizalama: python /content/hibrit/hybrid/pano_depth_align.py --rig", SPLIT_DIR / 'rig_priors.json', "--depths <ham_depths> --out <hizali_depths>")
else:
    IMG_DIR = SPLIT_DIR / 'images'
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    if input_media.is_file():
        !ffmpeg -y -i "{input_media}" -vf "fps={FPS_360},scale='min(1280,iw)':-2" -frames:v {MAX_TOTAL_VIEWS} -q:v 3 "{IMG_DIR}/frame_%04d.jpg"
    else:
        for i, p in enumerate(sorted(RAW.rglob('*'))[:MAX_TOTAL_VIEWS]):
            if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                shutil.copy2(p, IMG_DIR / f"frame_{i:04d}{p.suffix.lower()}")

n_imgs = len(list(IMG_DIR.glob('*')))
print(f"✅ Hazır kare sayısı: {n_imgs} ({IMG_DIR})")"""
    ),
    code(
        """#@title 3) (Opsiyonel) Hugging Face Girişi & FeedForward Poz Tahmini -> sparse/0
# VGGT-Omega kullanıyorsan HF'de şartları kabul edip token gir.
HF_TOKEN = "" #@param {type:"string"}
import numpy as np

if HF_TOKEN.strip():
    os.environ['HF_TOKEN'] = HF_TOKEN.strip()

NPZ_PATH = WORK / 'ff_predictions.npz'
if BACKEND == 'vggt-omega':
    !pip install -q --no-warn-conflicts git+https://github.com/facebookresearch/vggt-omega.git
    print("ℹ️ VGGT-Omega yüklendi; model API çıktısını (extrinsics, intrinsics, points_xyz, points_rgb, confidence) NPZ olarak kaydet:")
elif BACKEND == 'vggt':
    !pip install -q --no-warn-conflicts git+https://github.com/facebookresearch/vggt.git
    print("ℹ️ VGGT yüklendi; tahminleri NPZ olarak kaydet:")
else:
    !pip install -q --no-warn-conflicts git+https://github.com/Robbyant/lingbot-map-v2.git
    print("ℹ️ LingBot-Map v2 yüklendi; tahminleri NPZ olarak kaydet:")

RECON_DIR = WORK / 'ff_colmap'
if NPZ_PATH.is_file():
    !python /content/hibrit/hybrid/feedforward_prep.py convert --npz "{NPZ_PATH}" --images "{IMG_DIR}" --out "{RECON_DIR}" --backend {BACKEND}
    print(f"✅ COLMAP sparse/0 hazır: {RECON_DIR}")
else:
    print(f"⏸️ '{NPZ_PATH}' henüz yok. Upstream model scriptinden tahminleri şu anahtarlarla kaydettikten sonra bu hücreyi tekrar çalıştır:")
    print("   extrinsics [N,3,4], intrinsics [N,3,3], points_xyz [M,3], points_rgb [M,3], confidence [M]")"""
    ),
    code(
        """#@title 4) SOTA 3DGS Eğitimi (MCMC + SE(3) Pose-Opt + Bilagrid), Işın Oyması, TSDF Katı Mesh & Kat Planı SVG
MAX_STEPS = 0 #@param {type:"integer"}
MAX_SIDE = 1600 #@param {type:"integer"}

if not (RECON_DIR / 'sparse' / '0' / 'cameras.bin').is_file():
    raise FileNotFoundError("Önce Hücre 3 ile sparse/0 üretilmeli!")

OUT_3DGS = WORK / '3dgs_out'
!python -u /content/hibrit/hybrid/train_3dgs.py --data "{RECON_DIR}" --out "{OUT_3DGS}" --strategy mcmc --steps {MAX_STEPS} --max-side {MAX_SIDE} --pose-opt --bilagrid --normal-reg 0.015 --absgrad --random-bg
ply = (OUT_3DGS / 'ODA_3DGS_TEMIZ.ply') if (OUT_3DGS / 'ODA_3DGS_TEMIZ.ply').is_file() else (OUT_3DGS / 'ODA_3DGS_MODELI.ply')
if ply.is_file():
    ply_ss = OUT_3DGS / 'ODA_3DGS_SUPERSPLAT.ply'
    ply_yup = OUT_3DGS / 'ODA_3DGS_YUP.ply'
    !python /content/hibrit/hybrid/repair_ply.py "{ply}" "{ply_ss}" --sparse "{RECON_DIR}/sparse/0" --target-frame ydown
    !python /content/hibrit/hybrid/repair_ply.py "{ply}" "{ply_yup}" --sparse "{RECON_DIR}/sparse/0" --target-frame yup
    if ply_ss.is_file():
        ply = ply_ss
    !python /content/hibrit/hybrid/compress_splat.py "{ply_yup if ply_yup.is_file() else ply}" "{OUT_3DGS}/ODA_3DGS_KOMPAKT.splat" --min-opacity 0.02 --max-gaussians 440000
    print(f"✅ Hazır: {ply} ({ply.stat().st_size/1048576:.2f} MB)")
    print("👉 SuperSplat'ta File -> Import (File -> Open DEĞİL!) veya sürükle-bırak ile aç!")"""
    ),
    md(
        """## SuperSplat İpucu
- **`File → Open`** yalnızca ZIP tabanlı **`.ssproj`** proje dosyasını açar.
- `.ply` veya `.splat` dosyasında `Open` seçersen `'End of central directory not found - invalid zip file'` hatası alırsın.
- Her zaman **`File → Import`** veya sürükle-bırak kullan."""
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
assert check["nbformat"] == 4 and len(check["cells"]) == 6
print(f"VALID FEEDFORWARD NOTEBOOK: {OUT} ({OUT.stat().st_size} bytes, {len(check['cells'])} cells)")
