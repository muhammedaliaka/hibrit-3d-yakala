"""Fast vectorized 3DGS .ply floater & geometry cleaner.

Removes:
  1. NaN/Inf, low-opacity ghost haze (< min_opacity), and bloated clouds (> med_sc * max_scale_mult).
  2. Extreme needle/spike artifacts (longest / middle axis > max_aniso). A thin flat disk is NOT a needle:
     walls and ceilings are made of them, so the thinnest axis is never used for this test.
  3. Camera free-space floaters: Gaussians hovering inside the empty air within `free_space_m`
     of known camera centers (e.g. floating wall pieces right in front of the lens!).
  4. Detached floating islands via 3D voxel 26-connected components (keeps the main room shell
     + large valid furniture components, deletes scattered mid-air / outside-room fragments).

With `contribution` (visible pixel weight of every Gaussian, measured by the trainer) step 1 drops only the
tail that together carries less than `max_lost_weight` of the picture, so it cannot open holes in walls.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np


def _connected_component_keep_mask(
    xyz: np.ndarray,
    voxel_size: float,
    min_component_gaussians: int = 250,
    max_radius_p99_mult: float = 2.2,
) -> tuple[np.ndarray, dict]:
    """Keep the main room shell & any large solid component; drop small detached floating islands."""
    n = len(xyz)
    if n < 500 or voxel_size <= 0:
        return np.ones(n, dtype=bool), {"components": 1, "islands_removed": 0, "island_gaussians_removed": 0}

    med = np.median(xyz, axis=0)
    dists = np.linalg.norm(xyz - med, axis=1)
    r_p98 = float(np.percentile(dists, 98)) or 1.0
    in_bounds = dists <= r_p98 * max_radius_p99_mult

    idx_in = np.flatnonzero(in_bounds)
    if len(idx_in) < 200:
        return np.ones(n, dtype=bool), {"components": 1, "islands_removed": 0, "island_gaussians_removed": 0}

    vkeys = np.floor(xyz[idx_in] / voxel_size).astype(np.int32)
    uniq_v, inv_v, counts_v = np.unique(vkeys, axis=0, return_inverse=True, return_counts=True)
    v_to_id = {tuple(v): i for i, v in enumerate(uniq_v.tolist())}
    visited = np.zeros(len(uniq_v), dtype=bool)
    comp_ids = np.full(len(uniq_v), -1, dtype=np.int32)
    comp_sizes: list[int] = []
    nbrs = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) != (0, 0, 0)
    ]

    cid = 0
    for i in range(len(uniq_v)):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp_ids[i] = cid
        gc = 0
        while q:
            u = q.popleft()
            gc += int(counts_v[u])
            vx, vy, vz = int(uniq_v[u, 0]), int(uniq_v[u, 1]), int(uniq_v[u, 2])
            for dx, dy, dz in nbrs:
                j = v_to_id.get((vx + dx, vy + dy, vz + dz))
                if j is not None and not visited[j]:
                    visited[j] = True
                    comp_ids[j] = cid
                    q.append(j)
        comp_sizes.append(gc)
        cid += 1

    if not comp_sizes:
        return np.ones(n, dtype=bool), {"components": 0, "islands_removed": 0, "island_gaussians_removed": 0}

    main_cid = int(np.argmax(comp_sizes))
    main_sz = comp_sizes[main_cid]
    # Keep main shell + any substantial valid component (>= max(min_component_gaussians, 0.5% of main shell))
    keep_thr = max(min_component_gaussians, int(main_sz * 0.005))
    valid_cids = {c for c, sz in enumerate(comp_sizes) if c == main_cid or sz >= keep_thr}
    vox_keep = np.array([c in valid_cids for c in comp_ids], dtype=bool)

    keep = np.zeros(n, dtype=bool)
    keep[idx_in] = vox_keep[inv_v]
    removed_islands = len(comp_sizes) - len(valid_cids)
    removed_gs = int(n - keep.sum())
    return keep, {
        "components": len(comp_sizes),
        "kept_components": len(valid_cids),
        "islands_removed": removed_islands,
        "island_gaussians_removed": removed_gs,
    }


def prune_ply(
    src: Path,
    dst: Path,
    min_opacity: float = 0.05,
    max_scale_mult: float = 18.0,
    max_aniso: float = 0.0,
    cam_centers: np.ndarray | None = None,
    free_space_radius: float = 0.0,
    remove_islands: bool = False,
    island_voxel: float = 0.0,
    contribution: np.ndarray | None = None,
    max_lost_weight: float = 0.002,
) -> dict:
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
    xyz = data[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)
    opac = 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(data[:, idx["opacity"]], nan=-30.0), -30, 30)))
    sc = np.exp(np.clip(np.nan_to_num(data[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]], nan=10.0), -20, 10))
    max_sc = sc.max(axis=1)
    aniso = max_sc / np.maximum(np.median(sc, axis=1), 1e-7)
    finite_sc = max_sc[finite_mask]
    med_sc = float(np.median(finite_sc)) if len(finite_sc) else 1.0

    if contribution is not None:
        c = np.where(finite_mask, np.nan_to_num(np.asarray(contribution, dtype=np.float64)), 0.0)
        if len(c) != verts:
            raise ValueError(f"contribution uzunlugu uyusmuyor: {len(c)} != {verts}")
        order = np.argsort(c)
        keep = finite_mask.copy()
        keep[order[np.cumsum(c[order]) <= max_lost_weight * c.sum()]] = False
    else:
        keep = finite_mask & (opac >= min_opacity) & (max_sc <= med_sc * max_scale_mult)
    removed_basic = int(verts - keep.sum())

    # Optional extreme needle/spike filter (e.g. max_aniso=35.0)
    removed_needles = 0
    if max_aniso > 0:
        n_ok = aniso <= max_aniso
        removed_needles = int((keep & (~n_ok)).sum())
        keep &= n_ok

    # Optional camera free-space floater carving (deletes wall blobs hovering right in front of the lens!)
    removed_cam_floaters = 0
    if cam_centers is not None and len(cam_centers) > 0 and free_space_radius > 0:
        cc = np.asarray(cam_centers, dtype=np.float64)
        k_idx = np.flatnonzero(keep)
        if len(k_idx):
            pts_k = xyz[k_idx]
            min_d2 = np.full(len(pts_k), np.inf, dtype=np.float64)
            r2 = float(free_space_radius) ** 2
            for c in cc:
                d2 = np.sum((pts_k - c[None, :]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2)
            bad_local = min_d2 < r2
            removed_cam_floaters = int(bad_local.sum())
            keep[k_idx[bad_local]] = False

    # Optional 3D voxel connected-component island pruning (deletes detached mid-air/outside fragments!)
    island_info = None
    if remove_islands and keep.sum() >= 500:
        k_idx = np.flatnonzero(keep)
        pts_k = xyz[k_idx]
        if island_voxel > 0:
            vox = float(island_voxel)
        else:
            # Corridor-safe voxel size: use median axis span (p90-p10) instead of max radial length,
            # so a 15 m long corridor doesn't bloat voxels to 25 cm and spare detached wall floaters!
            axis_spans = np.percentile(pts_k, 90, axis=0) - np.percentile(pts_k, 10, axis=0)
            ref_span = max(0.25, float(np.median(axis_spans)) * 0.5)
            vox = max(1e-3, ref_span * 0.048)
        isl_keep, island_info = _connected_component_keep_mask(pts_k, voxel_size=vox)
        keep[k_idx[~isl_keep]] = False

    cleaned = data[keep]
    if len(cleaned) == 0:
        raise RuntimeError("Tum Gaussian'lar filtrelendi — min_opacity veya filtre esiklerini gevset.")
    new_hdr = hdr.replace(f"element vertex {verts}", f"element vertex {len(cleaned)}", 1)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(new_hdr.encode("ascii"))
        f.write(cleaned.tobytes())

    return {
        "in_gaussians": verts,
        "out_gaussians": int(len(cleaned)),
        "removed": int(verts - len(cleaned)),
        "removed_pct": round(100.0 * (verts - len(cleaned)) / max(1, verts), 1),
        "removed_breakdown": {
            "low_opacity_or_bloated": removed_basic,
            "needles": removed_needles,
            "camera_free_space_floaters": removed_cam_floaters,
            "detached_islands": island_info["island_gaussians_removed"] if island_info else 0,
        },
        "islands": island_info,
        "in_mb": round(src.stat().st_size / 1048576, 2),
        "out_mb": round(dst.stat().st_size / 1048576, 2),
        "saved_mb": round((src.stat().st_size - dst.stat().st_size) / 1048576, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean 3DGS .ply: opacity/scale + needle + camera free-space + detached island pruner")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--min-opacity", type=float, default=0.05)
    ap.add_argument("--max-scale-mult", type=float, default=18.0)
    ap.add_argument("--max-aniso", type=float, default=0.0, help="Or. 35.0: igne/cubuk Gaussian orani siniri (0=kapali)")
    ap.add_argument("--sparse", type=Path, default=None, help="Ayni koordinattaki COLMAP sparse/0 (kamera bosluk oymasi icin)")
    ap.add_argument("--free-space-radius", type=float, default=0.0, help="Kamera etrafindaki bos hava yaricapi (metre veya COLMAP birimi)")
    ap.add_argument("--remove-islands", action="store_true", help="Havada/disarida kopuk duran adaciklari sil")
    ap.add_argument("--island-voxel", type=float, default=0.0, help="Kopuk ada voksel boyutu (0=otomatik)")
    args = ap.parse_args()

    cam_c = None
    if args.sparse is not None and args.free_space_radius > 0:
        import pycolmap as pc
        rec = pc.Reconstruction(str(args.sparse))
        cam_c = np.array([rec.image(i).projection_center() for i in sorted(rec.reg_image_ids())], dtype=np.float64)

    rep = prune_ply(
        args.src,
        args.dst,
        min_opacity=args.min_opacity,
        max_scale_mult=args.max_scale_mult,
        max_aniso=args.max_aniso,
        cam_centers=cam_c,
        free_space_radius=args.free_space_radius,
        remove_islands=args.remove_islands,
        island_voxel=args.island_voxel,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
