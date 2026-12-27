"""Fast vectorized 3DGS .ply cleaner: prunes invisible ghost floaters & extreme bloated clouds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def prune_ply(src: Path, dst: Path, min_opacity: float = 0.05, max_scale_mult: float = 18.0) -> dict:
    with open(src, "rb") as f:
        hdr_bytes = b""
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Missing end_header")
            hdr_bytes += line
            if line.strip() == b"end_header":
                break
        hdr = hdr_bytes.decode("ascii")
        props = [l.split()[-1] for l in hdr.splitlines() if l.startswith("property float ")]
        verts = int([l for l in hdr.splitlines() if l.startswith("element vertex ")][0].split()[-1])
        raw = np.fromfile(f, dtype="<f4")
        if raw.size != verts * len(props):
            raise ValueError(f"PLY boyutu uyusmuyor: {raw.size} != {verts * len(props)}")
        data = raw.reshape(verts, len(props))

    idx = {n: i for i, n in enumerate(props)}
    finite_mask = np.all(np.isfinite(data), axis=1)
    opac = 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(data[:, idx["opacity"]], nan=-30.0), -30, 30)))
    sc = np.exp(np.clip(np.nan_to_num(data[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]], nan=10.0), -20, 10))
    max_sc = sc.max(axis=1)
    finite_sc = max_sc[finite_mask]
    med_sc = float(np.median(finite_sc)) if len(finite_sc) else 1.0

    keep = finite_mask & (opac >= min_opacity) & (max_sc <= med_sc * max_scale_mult)
    cleaned = data[keep]
    if len(cleaned) == 0:
        raise RuntimeError("Tum Gaussian'lar filtrelendi — min_opacity veya max_scale_mult degerini gevset.")
    new_hdr = hdr.replace(f"element vertex {verts}", f"element vertex {len(cleaned)}", 1)

    with open(dst, "wb") as f:
        f.write(new_hdr.encode("ascii"))
        f.write(cleaned.tobytes())

    return {
        "in_gaussians": verts,
        "out_gaussians": int(len(cleaned)),
        "removed": int(verts - len(cleaned)),
        "removed_pct": round(100.0 * (verts - len(cleaned)) / max(1, verts), 1),
        "in_mb": round(src.stat().st_size / 1048576, 2),
        "out_mb": round(dst.stat().st_size / 1048576, 2),
        "saved_mb": round((src.stat().st_size - dst.stat().st_size) / 1048576, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--min-opacity", type=float, default=0.05)
    ap.add_argument("--max-scale-mult", type=float, default=18.0)
    args = ap.parse_args()
    import json
    print(json.dumps(prune_ply(args.src, args.dst, args.min_opacity, args.max_scale_mult), indent=2))


if __name__ == "__main__":
    main()
