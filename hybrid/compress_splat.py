"""High-ratio 3DGS compressor: INRIA .ply (248 B/G) -> standard .splat (32 B/G) & compact SH0 .ply.

Achieves ~7.8x-10x smaller files for buttery-smooth 60 fps mobile/browser viewing while
preserving visual quality by ranking Gaussians with perceptual importance:
    score = opacity * clamp(max_scale, p5, p95)^0.5

Outputs:
  - .splat (standard antimatter15 / SuperSplat / Three.js 32-byte binary layout)
  - optional SH0-only compact .ply (keeps exact float32 x,y,z,dc,opacity,scale,rot — 4.4x smaller!)

Usage:
  python hybrid/compress_splat.py <in.ply> <out.splat> [--max-gaussians 420000] [--min-opacity 0.08]
  python hybrid/compress_splat.py <in.ply> <out.ply> --mode sh0-ply [--min-opacity 0.05]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric_scale import _read_ply_vertices, _write_ply_vertices  # noqa: E402

C0 = 0.28209479177387814


def compress_to_splat(
    src_ply: Path,
    dst_splat: Path,
    min_opacity: float = 0.08,
    max_gaussians: int = 440_000,
) -> dict:
    prop_names, n_in, arr = _read_ply_vertices(src_ply)
    idx = {nm: i for i, nm in enumerate(prop_names)}

    xyz = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float32)
    dc = arr[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]].astype(np.float32)
    op_logit = arr[:, idx["opacity"]].astype(np.float32)
    sc_log = arr[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]].astype(np.float32)
    rot = arr[:, [idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]]].astype(np.float32)

    finite = np.all(np.isfinite(xyz), axis=1) & np.all(np.isfinite(dc), axis=1) & np.isfinite(op_logit) & np.all(np.isfinite(sc_log), axis=1) & np.all(np.isfinite(rot), axis=1)
    xyz, dc, op_logit, sc_log, rot = xyz[finite], dc[finite], op_logit[finite], sc_log[finite], rot[finite]

    opacity = 1.0 / (1.0 + np.exp(-np.clip(op_logit, -30.0, 30.0)))
    scales = np.exp(np.clip(sc_log, -20.0, 10.0)).astype(np.float32)

    keep = opacity >= min_opacity
    xyz, dc, opacity, scales, rot = xyz[keep], dc[keep], opacity[keep], scales[keep], rot[keep]
    if len(xyz) == 0:
        raise RuntimeError("Tum Gaussian'lar elendi; --min-opacity degerini dusur.")

    # Importance sorting: keep largest visually-contributing solids first!
    max_sc = scales.max(axis=1)
    lo, hi = float(np.percentile(max_sc, 5)), float(np.percentile(max_sc, 95))
    importance = opacity * np.sqrt(np.clip(max_sc, lo, max(hi, lo + 1e-6)))
    order = np.argsort(-importance)
    if max_gaussians > 0 and len(order) > max_gaussians:
        order = order[:max_gaussians]

    xyz = xyz[order]
    dc = dc[order]
    opacity = opacity[order]
    scales = scales[order]
    rot = rot[order]

    # Quantize to standard 32-byte .splat format
    rgb = np.clip((0.5 + C0 * dc) * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha = np.clip(opacity * 255.0, 0.0, 255.0).astype(np.uint8)[:, None]
    rgba = np.concatenate([rgb, alpha], axis=1)

    rn = np.linalg.norm(rot, axis=1, keepdims=True)
    bad_q = (rn[:, 0] < 1e-12)
    rot_norm = rot / np.maximum(rn, 1e-12)
    if np.any(bad_q):
        rot_norm[bad_q] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rot_q = np.clip(rot_norm * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    rec_dtype = np.dtype([
        ("pos", "<f4", 3),
        ("scale", "<f4", 3),
        ("rgba", "u1", 4),
        ("rot", "u1", 4),
    ])
    out = np.empty(len(xyz), dtype=rec_dtype)
    out["pos"] = xyz
    out["scale"] = scales
    out["rgba"] = rgba
    out["rot"] = rot_q

    dst_splat.parent.mkdir(parents=True, exist_ok=True)
    dst_splat.write_bytes(out.tobytes())

    in_mb = src_ply.stat().st_size / 1048576
    out_mb = dst_splat.stat().st_size / 1048576
    return {
        "mode": "splat32",
        "in_gaussians": int(n_in),
        "out_gaussians": int(len(xyz)),
        "in_mb": round(in_mb, 2),
        "out_mb": round(out_mb, 2),
        "ratio_x": round(in_mb / max(out_mb, 1e-6), 2),
        "out_path": str(dst_splat),
    }


def compress_to_sh0_ply(src_ply: Path, dst_ply: Path, min_opacity: float = 0.05) -> dict:
    """Drop view-dependent SH1..3 (45 floats/G) -> crisp 4.4x smaller standard PLY."""
    prop_names, n_in, arr = _read_ply_vertices(src_ply)
    idx = {nm: i for i, nm in enumerate(prop_names)}
    keep_props = [nm for nm in prop_names if not nm.startswith("f_rest_") and nm not in ("nx", "ny", "nz")]
    keep_cols = [idx[nm] for nm in keep_props]
    sub = arr[:, keep_cols]
    op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]], -30.0, 30.0)))
    mask = np.all(np.isfinite(sub), axis=1) & (op >= min_opacity)
    sub = sub[mask]
    _write_ply_vertices(dst_ply, keep_props, sub)
    in_mb = src_ply.stat().st_size / 1048576
    out_mb = dst_ply.stat().st_size / 1048576
    return {
        "mode": "sh0-ply",
        "in_gaussians": int(n_in),
        "out_gaussians": int(len(sub)),
        "in_mb": round(in_mb, 2),
        "out_mb": round(out_mb, 2),
        "ratio_x": round(in_mb / max(out_mb, 1e-6), 2),
        "out_path": str(dst_ply),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compress 3DGS .ply to 32-byte .splat or compact SH0 .ply")
    ap.add_argument("src_ply", type=Path)
    ap.add_argument("dst_file", type=Path)
    ap.add_argument("--mode", choices=["splat", "sh0-ply"], default="splat")
    ap.add_argument("--min-opacity", type=float, default=0.08)
    ap.add_argument("--max-gaussians", type=int, default=440_000)
    args = ap.parse_args()
    rep = compress_to_sh0_ply(args.src_ply, args.dst_file, args.min_opacity) if args.mode == "sh0-ply" else compress_to_splat(args.src_ply, args.dst_file, args.min_opacity, args.max_gaussians)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
