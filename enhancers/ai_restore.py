"""AI deblur (Restormer) + 2x super-resolution (Real-ESRGAN RRDBNet) with ZERO basicsr dependency.

- Restormer arch is imported from vendor/Restormer (pure torch + einops).
- RRDBNet is re-implemented here (identical weights layout to RealESRGAN_x2plus.pth).
- Tiled inference with overlap -> fits 8 GB laptop GPUs and Colab L4 alike.
- Weights auto-download from official GitHub releases into ./weights/ (never committed to git).

3D RULE: run COLMAP on originals first; use this ONLY on frames fed to 3DGS training.
If you upscale 2x, the camera intrinsics must be scaled 2x too (train_3dgs.py rescales K automatically
from the actual image size).

Usage:
  python enhancers/ai_restore.py <in_dir> <out_dir> --deblur            # Restormer motion deblur
  python enhancers/ai_restore.py <in_dir> <out_dir> --deblur --sr2x     # deblur + 2x upscale
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"
URLS = {
    "motion_deblurring.pth": "https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
    "RealESRGAN_x2plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
}


def ensure_weight(name: str) -> Path:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    p = WEIGHTS / name
    if not p.exists() or p.stat().st_size < 1_000_000:
        print(f"[weights] indiriliyor: {name}")
        tmp = p.with_suffix(p.suffix + ".part")
        try:
            with urllib.request.urlopen(URLS[name], timeout=60) as resp, open(tmp, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)
            if tmp.stat().st_size < 1_000_000:
                raise RuntimeError(f"Indirilen agirlik eksik: {name}")
            tmp.replace(p)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    return p


# ---------------------------------------------------------------- RRDBNet (Real-ESRGAN)
class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=2, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        in_ch = num_in_ch * (4 if scale == 2 else 16 if scale == 1 else 1)
        self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            feat = F.pixel_unshuffle(x, 2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(x, 4)
        else:
            feat = x
        feat = self.conv_first(feat)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


# ---------------------------------------------------------------- loaders
def load_restormer(device):
    sys.path.insert(0, str(ROOT / "vendor" / "Restormer" / "basicsr" / "models" / "archs"))
    from restormer_arch import Restormer  # noqa: E402

    net = Restormer(
        inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
        heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias", dual_pixel_task=False,
    )
    ck = torch.load(ensure_weight("motion_deblurring.pth"), map_location="cpu", weights_only=False)
    net.load_state_dict(ck.get("params", ck), strict=True)
    return net.eval().to(device)


def load_esrgan_x2(device):
    net = RRDBNet(scale=2)
    ck = torch.load(ensure_weight("RealESRGAN_x2plus.pth"), map_location="cpu", weights_only=False)
    sd = ck.get("params_ema", ck.get("params", ck))
    # map basicsr names (RDB1 / conv_body) -> ours
    sd = {k.replace(".RDB1.", ".rdb1.").replace(".RDB2.", ".rdb2.").replace(".RDB3.", ".rdb3."): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    return net.eval().to(device)


# ---------------------------------------------------------------- tiled inference
@torch.inference_mode()
def run_tiled(net, img: torch.Tensor, scale: int, tile: int, pad: int, multiple: int = 8) -> torch.Tensor:
    _, c, h, w = img.shape
    out = torch.zeros((1, c, h * scale, w * scale), device=img.device, dtype=img.dtype)
    weight = torch.zeros_like(out)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            ys, xs = max(0, y0 - pad), max(0, x0 - pad)
            ye, xe = min(h, y0 + tile + pad), min(w, x0 + tile + pad)
            patch = img[:, :, ys:ye, xs:xe]
            ph, pw = patch.shape[2:]
            eh, ew = (-ph) % multiple, (-pw) % multiple
            if eh or ew:
                patch = F.pad(patch, (0, ew, 0, eh), mode="reflect")
            res = net(patch)[:, :, : ph * scale, : pw * scale]
            # crop the padded border back off
            cy0, cx0 = (y0 - ys) * scale, (x0 - xs) * scale
            cy1 = cy0 + (min(h, y0 + tile) - y0) * scale
            cx1 = cx0 + (min(w, x0 + tile) - x0) * scale
            out[:, :, y0 * scale : min(h, y0 + tile) * scale, x0 * scale : min(w, x0 + tile) * scale] += res[:, :, cy0:cy1, cx0:cx1]
            weight[:, :, y0 * scale : min(h, y0 + tile) * scale, x0 * scale : min(w, x0 + tile) * scale] += 1
    return out / weight.clamp_min(1)


def lap(bgr: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--deblur", action="store_true")
    ap.add_argument("--sr2x", action="store_true")
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0, help="Sadece ilk N kare (test icin)")
    ap.add_argument(
        "--only-blurry-below",
        type=float,
        default=0.0,
        help="Laplacian netligi bu esigin altindaki karelere Restormer uygula; net kareleri dokunmadan kopyala (5x hizli!)",
    )
    args = ap.parse_args()
    if not (args.deblur or args.sr2x):
        args.deblur = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = device.type == "cuda"
    # Lazy-load heavy AI weights only if at least one frame needs processing
    deblur = None
    sr = None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.limit:
        imgs = imgs[: args.limit]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    before, after, t0 = [], [], time.perf_counter()
    restored_count = 0
    skipped_sharp_count = 0
    for p in imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        sh_before = lap(bgr)
        before.append(sh_before)

        # Selective deblur fast-path: bit-exact lossless copy keeps crisp real frames untouched
        if args.only_blurry_below > 0 and not args.sr2x and sh_before >= args.only_blurry_below:
            shutil.copy2(p, args.output_dir / p.name)
            after.append(sh_before)
            skipped_sharp_count += 1
            continue

        need_deblur = args.deblur and (args.only_blurry_below <= 0 or sh_before < args.only_blurry_below)
        if need_deblur and deblur is None:
            deblur = load_restormer(device)
            if half:
                deblur = deblur.half()
        if args.sr2x and sr is None:
            sr = load_esrgan_x2(device)
            if half:
                sr = sr.half()

        x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(device)
        if half:
            x = x.half()
        if need_deblur:
            x = run_tiled(deblur, x, 1, args.tile, 32, multiple=8).clamp(0, 1)
        if args.sr2x:
            x = run_tiled(sr, x, 2, args.tile // 2, 16, multiple=2).clamp(0, 1)
        res = (x[0].float().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        out_bgr = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(args.output_dir / p.name), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        restored_count += 1
        # compare at same resolution for fairness
        cmp = cv2.resize(out_bgr, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA) if args.sr2x else out_bgr
        after.append(lap(cmp))

    rep = {
        "frames": len(before),
        "restored_frames": restored_count,
        "skipped_sharp_frames": skipped_sharp_count,
        "only_blurry_below": args.only_blurry_below,
        "deblur": bool(args.deblur),
        "sr2x": bool(args.sr2x),
        "median_sharp_before": round(float(np.median(before)), 2) if before else 0.0,
        "median_sharp_after_same_res": round(float(np.median(after)), 2) if after else 0.0,
        "gain_x": round(float(np.median(after) / max(1e-6, np.median(before))), 2) if before else 1.0,
        "sec_per_frame": round((time.perf_counter() - t0) / max(1, len(before)), 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if device.type == "cuda" else 0,
    }
    (args.output_dir / "ai_restore_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
