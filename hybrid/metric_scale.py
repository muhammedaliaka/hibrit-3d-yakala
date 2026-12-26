"""Calibrates COLMAP sparse/0 and/or INRIA 3DGS .ply into real-world meters.

Supports:
  1. --floor-to-ceiling-m <H> : auto-estimates room vertical UP axis from camera poses,
                                measures robust p2..p98 sparse point height band, and scales
                                both cameras and 3DGS Gaussians (xyz * s, log_scale += log(s)).
  2. --known-span-m <D>       : scales robust p5..p95 dominant horizontal span to D meters.
  3. --scale-factor <S>       : applies explicit uniform multiplier S.

Zero heavy dependencies: uses pure NumPy for .ply and pycolmap only when --sparse-in is passed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _read_ply_vertices(path: Path) -> tuple[list[str], int, np.ndarray]:
    with open(path, "rb") as f:
        header_lines = []
        n_verts = 0
        while True:
            line = f.readline().decode("ascii")
            header_lines.append(line)
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
            elif line.strip() == "end_header":
                break
        prop_names = [
            ln.split()[2]
            for ln in header_lines
            if ln.startswith("property float ")
        ]
        if not prop_names or n_verts <= 0:
            raise ValueError(f"Gecersiz binary float 3DGS PLY: {path}")
        raw = np.frombuffer(f.read(), dtype="<f4")
        expected = n_verts * len(prop_names)
        if raw.size != expected:
            raise ValueError(f"PLY boyutu uyusmuyor: {raw.size} != {expected}")
        arr = raw.reshape(n_verts, len(prop_names)).copy()
    return prop_names, n_verts, arr


def _write_ply_vertices(path: Path, prop_names: list[str], arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {arr.shape[0]}\n"
        + "".join(f"property float {nm}\n" for nm in prop_names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.astype("<f4", copy=False).tobytes())


def estimate_up_from_rotations(cam_from_world_mats: np.ndarray) -> np.ndarray:
    """In OpenCV/COLMAP, camera +Y points down; so -Y in world space is approximate UP."""
    if len(cam_from_world_mats) == 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ups = np.array([-(M[:3, :3].T @ np.array([0.0, 1.0, 0.0])) for M in cam_from_world_mats], dtype=np.float64)
    mean_up = ups.mean(axis=0)
    norm = float(np.linalg.norm(mean_up))
    return mean_up / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def compute_scale_from_points(
    pts: np.ndarray,
    cam_mats: np.ndarray,
    floor_to_ceiling_m: float = 0.0,
    known_span_m: float = 0.0,
    scale_factor: float = 0.0,
) -> tuple[float, np.ndarray, float]:
    up = estimate_up_from_rotations(cam_mats)
    if scale_factor > 0:
        proj = pts @ up
        h_before = float(np.percentile(proj, 98) - np.percentile(proj, 2))
        return float(scale_factor), up, h_before
    if floor_to_ceiling_m > 0:
        proj = pts @ up
        h_before = float(np.percentile(proj, 98) - np.percentile(proj, 2))
        if h_before < 1e-5:
            raise ValueError("Yukseklik bandi cok kucuk; olcek hesaplanamadi.")
        return float(floor_to_ceiling_m / h_before), up, h_before
    if known_span_m > 0:
        # Remove UP component and measure largest horizontal spread (p5..p95)
        centered = pts - np.median(pts, axis=0)
        horiz = centered - np.outer(centered @ up, up)
        cov = np.cov(horiz.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, -1]
        proj_h = horiz @ axis
        span_before = float(np.percentile(proj_h, 95) - np.percentile(proj_h, 5))
        if span_before < 1e-5:
            raise ValueError("Yatay aciklik cok kucuk; olcek hesaplanamadi.")
        return float(known_span_m / span_before), up, span_before
    raise ValueError("--floor-to-ceiling-m, --known-span-m veya --scale-factor belirtilmeli.")


def scale_ply(ply_in: Path, ply_out: Path, s: float) -> dict:
    if s <= 0 or not math.isfinite(s):
        raise ValueError(f"Gecersiz olcek katsayisi: {s}")
    prop_names, n_verts, arr = _read_ply_vertices(ply_in)
    idx_map = {nm: i for i, nm in enumerate(prop_names)}
    for axis in ("x", "y", "z"):
        if axis in idx_map:
            arr[:, idx_map[axis]] *= s
    log_s = math.log(s)
    for sc in ("scale_0", "scale_1", "scale_2"):
        if sc in idx_map:
            arr[:, idx_map[sc]] += log_s
    _write_ply_vertices(ply_out, prop_names, arr)
    return {"vertices": n_verts, "ply_out": str(ply_out), "log_scale_shift": round(log_s, 6)}


def scale_colmap(sparse_in: Path, sparse_out: Path, s: float) -> tuple[np.ndarray, np.ndarray]:
    import pycolmap as pc

    rec = pc.Reconstruction(str(sparse_in))
    rec.transform(pc.Sim3d(float(s), pc.Rotation3d(), np.zeros(3, dtype=np.float64)))
    sparse_out.mkdir(parents=True, exist_ok=True)
    rec.write(str(sparse_out))
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    mats = np.array([
        (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
        for im in (rec.image(i) for i in rec.reg_image_ids())
    ], dtype=np.float64)
    return pts, mats


def main() -> None:
    ap = argparse.ArgumentParser(description="Scale COLMAP sparse/0 and/or 3DGS .ply into real meters")
    ap.add_argument("--sparse-in", type=Path, default=None)
    ap.add_argument("--sparse-out", type=Path, default=None)
    ap.add_argument("--ply-in", type=Path, default=None)
    ap.add_argument("--ply-out", type=Path, default=None)
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0)
    ap.add_argument("--known-span-m", type=float, default=0.0)
    ap.add_argument("--scale-factor", type=float, default=0.0)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    if args.sparse_in is None and args.ply_in is None:
        raise SystemExit("En az --sparse-in veya --ply-in verilmeli.")

    cam_mats = np.zeros((0, 3, 4), dtype=np.float64)
    if args.sparse_in is not None:
        import pycolmap as pc
        rec = pc.Reconstruction(str(args.sparse_in))
        pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
        cam_mats = np.array([
            (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
            for im in (rec.image(i) for i in rec.reg_image_ids())
        ], dtype=np.float64)
    else:
        prop_names, _, arr = _read_ply_vertices(args.ply_in)
        ix = [prop_names.index(a) for a in ("x", "y", "z")]
        pts = arr[:, ix].astype(np.float64)

    s, up, span_before = compute_scale_from_points(
        pts, cam_mats,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
        known_span_m=args.known_span_m,
        scale_factor=args.scale_factor,
    )

    rep: dict = {
        "scale_factor": round(s, 6),
        "up_vec": [round(float(x), 4) for x in up],
        "span_before": round(span_before, 4),
        "floor_to_ceiling_m": args.floor_to_ceiling_m or None,
        "known_span_m": args.known_span_m or None,
    }
    if args.sparse_in is not None:
        sout = args.sparse_out or (args.sparse_in.parent / f"{args.sparse_in.name}_metric")
        scale_colmap(args.sparse_in, sout, s)
        rep["sparse_out"] = str(sout)
    if args.ply_in is not None:
        pout = args.ply_out or args.ply_in.with_name(f"{args.ply_in.stem}_METRIK.ply")
        rep["ply"] = scale_ply(args.ply_in, pout, s)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
