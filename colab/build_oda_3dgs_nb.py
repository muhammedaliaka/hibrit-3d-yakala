"""Builds the clean, self-contained Google Colab L4 3DGS + AI Restore notebook.

Uses our own:
  - hybrid/train_3dgs.py   (NO gsplat/examples, NO fused-bilagrid, NO viser, NO datasets collision!)
  - enhancers/ai_restore.py (Restormer motion deblur + Real-ESRGAN x2, NO basicsr dependency!)
"""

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
        """# Oda 3D Gaussian Splatting + Akıllı Netleştirme (Colab L4)

Bu sürüm **`gsplat/examples` kullanmaz** — bu yüzden daha önce çıkan:
- `fused-bilagrid` derleme hatası,
- `No module named 'viser'`,
- `No module named 'gsplat.color_correct'`,
- `No module named 'datasets.colmap'` (HuggingFace çakışması)

hatalarının **hiçbiri burada yaşanmaz!** Tüm kodlar doğrudan [muhammedaliaka/hibrit-3d-yakala](https://github.com/muhammedaliaka/hibrit-3d-yakala) reposundan tek satırda çekilir.

> **Önce:** **Çalışma Zamanı → Çalışma zamanı türünü değiştir → L4 GPU** seç."""
    ),
    code(
        """#@title 1) GPU Kontrolü ve Repo + gsplat Kurulumu (~1 dk)
import os, torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | VRAM: {p.total_memory/1024**3:.1f} GB")

# Kendi tek repomuzu çek (PUBLIC, token gerekmez!)
!git clone --depth 1 https://github.com/muhammedaliaka/hibrit-3d-yakala.git /content/hibrit || (cd /content/hibrit && git pull)
# Sadece gerçekten gereken paketler (fused-bilagrid, viser, basicsr YOK!)
!pip install -q gsplat pycolmap opencv-python-headless einops
print("✅ Kurulum tertemiz tamamlandı!")"""
    ),
    code(
        """#@title 2) ODA_COLMAP_GSPLAT_HAZIR.zip Yükle (Zaten /content/oda_data varsa atlar!)
import shutil, zipfile
from pathlib import Path
from google.colab import files

DATA = Path('/content/oda_data')
if (DATA / 'sparse' / '0' / 'cameras.bin').exists() and (DATA / 'images').exists():
    print(f"✅ Mevcut veri bulundu ({len(list((DATA/'images').glob('*.jpg')))} kare) — tekrar yüklemeye gerek yok!")
else:
    if DATA.exists():
        shutil.rmtree(DATA)
    DATA.mkdir(parents=True, exist_ok=True)
    print("👇 'ODA_COLMAP_GSPLAT_HAZIR.zip' (14 MB) dosyasını seç:")
    uploaded = files.upload()
    zip_name = next(iter(uploaded.keys()))
    with zipfile.ZipFile(zip_name, 'r') as zf:
        zf.extractall(DATA)
    print(f"✅ Açıldı: {len(list((DATA/'images').glob('*.jpg')))} görsel | sparse/0 hazır!")"""
    ),
    code(
        """#@title 3) (İsteğe Bağlı) Çekim Sonrası AI Netleştirme: Restormer Deblur + Real-ESRGAN 2x
# COLMAP sparse/0 zaten çözüldüğü için burada kareleri güvenle netleştirip büyütebiliriz!
USE_DEBLUR = True #@param {type:"boolean"}
USE_SR_2X = False #@param {type:"boolean"}

TRAIN_DATA = '/content/oda_data'
if USE_DEBLUR or USE_SR_2X:
    # Önce undistort yapıp düzleştirilmiş kareleri netleştiriyoruz (en temiz geometri!)
    !python /content/hibrit/hybrid/train_3dgs.py --data /content/oda_data --out /content/oda_3dgs_out --dry-run
    flags = ("--deblur " if USE_DEBLUR else "") + ("--sr2x" if USE_SR_2X else "")
    !python /content/hibrit/enhancers/ai_restore.py /content/oda_3dgs_out/undistorted/images /content/oda_restored/images {flags}
    # sparse/0 klasörünü yanına bağla; train_3dgs.py 2x büyütmede kamera K matrisini otomatik 2x ölçekler!
    !rm -rf /content/oda_restored/sparse && cp -r /content/oda_3dgs_out/undistorted/sparse /content/oda_restored/sparse
    TRAIN_DATA = '/content/oda_restored'
    print("✅ Netleştirilmiş veri hazır:", TRAIN_DATA)
else:
    print("ℹ️ AI netleştirme atlandı; orijinal kareler kullanılacak.")"""
    ),
    code(
        """#@title 4) SOTA 3D Gaussian Splatting Eğit (MCMC + SE(3) Pose-Opt + Bilagrid + Anti-Buruşukluk, L4 GPU)
MAX_STEPS = 0 #@param {type:"integer"}
MAX_SIDE = 2400 #@param {type:"integer"}
SCENE_TYPE = "space" #@param ["space", "object"]
STRATEGY = "mcmc" #@param ["mcmc", "default"]
!python /content/hibrit/hybrid/train_3dgs.py \\
    --data {TRAIN_DATA} \\
    --out /content/oda_3dgs_out \\
    --scene-type {SCENE_TYPE} \\
    --strategy {STRATEGY} \\
    --steps {MAX_STEPS} \\
    --max-side {MAX_SIDE} \\
    --pose-opt --bilagrid --normal-reg 0.015 --absgrad --random-bg"""
    ),
    code(
        """#@title 5) Sonuç ODA_3DGS_MODELI.ply ve Önizleme Görselini İndir
from google.colab import files
from pathlib import Path
from IPython.display import Image, display

ply_clean = Path('/content/oda_3dgs_out/ODA_3DGS_TEMIZ.ply')
ply = ply_clean if ply_clean.exists() else Path('/content/oda_3dgs_out/ODA_3DGS_MODELI.ply')
ply_ss = Path('/content/oda_3dgs_out/ODA_3DGS_SUPERSPLAT.ply')
sp_dir = Path('/content/oda_3dgs_out/undistorted/sparse')
if not sp_dir.is_dir():
    sp_dir = Path('/content/oda_data/sparse/0')
if ply.exists():
    !python /content/hibrit/hybrid/repair_ply.py "{ply}" "{ply_ss}" --sparse "{sp_dir}" --target-frame ydown
    if ply_ss.exists():
        ply = ply_ss
prev = Path('/content/oda_3dgs_out/onizleme_gercek_vs_3dgs.jpg')
if not ply.exists():
    raise FileNotFoundError("PLY bulunamadı; Hücre 4 çıktısını kontrol et.")

if prev.exists():
    print("Sol: Gerçek kare | Sağ: 3DGS render")
    display(Image(str(prev)))

print(f"✅ Hazır: {ply} ({ply.stat().st_size/1048576:.2f} MB)")
print("👉 SuperSplat'ta File -> Import (File -> Open DEĞİL! Open sadece .ssproj ZIP açar, yoksa 'invalid zip' hatası verir!) veya sahneye sürükle-bırak!")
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
assert check["nbformat"] == 4 and len(check["cells"]) == 6
print(f"VALID NOTEBOOK: {OUT} ({OUT.stat().st_size} bytes, {len(check['cells'])} cells)")
