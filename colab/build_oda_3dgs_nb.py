"""Builds a focused, zero-friction Google Colab L4 3DGS training notebook
for the ALREADY-RECONSTRUCTED ODA_COLMAP_GSPLAT_HAZIR.zip package."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "ODA_3DGS_L4.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.splitlines()]}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in text.splitlines()]}


cells = [
    md(
        """# Oda 3D Gaussian Splatting (Colab L4 — ~3 Dakika)

Bu dosya **`.ipynb` notebook'tur** — Colab'a **bu dosyayı** yükle.
`ODA_COLMAP_GSPLAT_HAZIR.zip` dosyasını ise **Hücre 2** çalıştığında açılan **"Dosya Seç"** butonuyla (veya Google Drive üzerinden) yükleyeceksin!

> **Önce:** Üst menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → L4 GPU** seç."""
    ),
    code(
        """#@title 1) GPU Kontrolü ve Tek Repo Kurulumu (~2 dk)
import os, torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | VRAM: {p.total_memory/1024**3:.1f} GB")

# Tüm yamalanmış modüller (hybrid/, enhancers/, vendor/) tek repoda!
!git clone --depth 1 https://github.com/muhammedaliaka/hibrit-3d-yakala.git /content/hibrit || (cd /content/hibrit && git pull) || true
!pip install -q gsplat plyfile imageio imageio-ffmpeg tyro pycolmap opencv-python-headless
# fused-bilagrid PyTorch 2.14/cu130 üzerinde derlenmiyor ve default eğitimde GEREKMİYOR!
# Sadece simple_trainer.py için gereken paketleri doğrudan kuruyoruz:
!pip install -q viser nerfview torchmetrics splines scikit-learn tensorboard matplotlib pyyaml fused-ssim || pip install -q viser nerfview torchmetrics splines scikit-learn tensorboard matplotlib pyyaml
!git clone --depth 1 https://github.com/nerfstudio-project/gsplat.git /content/gsplat_repo || true
# pip'ten kurulan gsplat sürümüyle examples/simple_trainer.py sürümünü eşle (sıfır CUDA yeniden derleme!)
import gsplat as _gs, subprocess
_ver = getattr(_gs, '__version__', '')
print("Kurulu gsplat sürümü:", _ver)
if _ver:
    subprocess.run(f"cd /content/gsplat_repo && git fetch --depth 1 origin tag v{_ver} && git checkout v{_ver}", shell=True)
import sys
if os.path.isdir('/content/hibrit/enhancers'):
    sys.path.insert(0, '/content/hibrit/enhancers')
    from compat_patch import apply_all_patches
    print("✅ Uygulanan yamalar:", apply_all_patches())
print("✅ gsplat + viser hazır!")"""
    ),
    code(
        """#@title 2) ODA_COLMAP_GSPLAT_HAZIR.zip Dosyasını Yükle ve Aç
import shutil, zipfile
from pathlib import Path
from google.colab import files

DATA = Path('/content/oda_data')
if DATA.exists():
    shutil.rmtree(DATA)
DATA.mkdir(parents=True, exist_ok=True)

print("👇 Açılan pencereden 'ODA_COLMAP_GSPLAT_HAZIR.zip' (14 MB) dosyasını seç:")
uploaded = files.upload()
zip_name = next(iter(uploaded.keys()))
with zipfile.ZipFile(zip_name, 'r') as zf:
    zf.extractall(DATA)

imgs = list((DATA / 'images').glob('*.jpg'))
print(f"✅ Açıldı: {len(imgs)} görsel | sparse/0 hazır:", (DATA / 'sparse' / '0' / 'cameras.bin').exists())"""
    ),
    code(
        """#@title 3) Fotogerçekçi 3D Gaussian Splatting Eğit (L4 GPU, ~2-4 dk)
MAX_STEPS = 7000 #@param {type:"integer"}
# Colab'da yüklü HuggingFace 'datasets' paketiyle çakışmaması için doğrudan examples/ içinden çalıştır!
!cd /content/gsplat_repo/examples && PYTHONPATH=/content/gsplat_repo/examples python simple_trainer.py default \\
    --data_dir /content/oda_data \\
    --result_dir /content/oda_3dgs_out \\
    --data_factor 1 \\
    --max_steps {MAX_STEPS} \\
    --save_ply \\
    --disable_viewer

import glob
plys = sorted(glob.glob('/content/oda_3dgs_out/**/*.ply', recursive=True))
print("Üretilen PLY dosyaları:", plys)"""
    ),
    code(
        """#@title 4) Sonuç 3DGS .ply Dosyasını Bilgisayarına İndir
import glob, shutil
from google.colab import files

plys = sorted(glob.glob('/content/oda_3dgs_out/**/*.ply', recursive=True))
if not plys:
    raise FileNotFoundError("PLY bulunamadı; Hücre 3 çıktısını kontrol et.")
out_ply = '/content/ODA_3DGS_MODELI.ply'
shutil.copy2(plys[-1], out_ply)
print(f"✅ Hazır: {out_ply} ({__import__('os').path.getsize(out_ply)/1048576:.2f} MB)")
print("👉 İndirilen .ply dosyasını https://superspl.at/editor veya LichtFeld Studio / Brush içine sürükleyip fotoğraf gibi gez!")
files.download(out_ply)"""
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
assert check["nbformat"] == 4 and len(check["cells"]) == 5
print(f"VALID NOTEBOOK: {OUT} ({OUT.stat().st_size} bytes)")
