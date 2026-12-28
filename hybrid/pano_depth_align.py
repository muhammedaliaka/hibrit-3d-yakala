"""Multi-View 360° Panorama Depth Consistency & Pole Log-Scale Alignment (Pure NumPy).

When a 360° equirectangular panorama is split into overlapping PINHOLE views (`equirect_split.py`:
`horizon6`, `indoor7`, `indoor8`, `cube6`), running monocular depth estimators (`Depth Anything V2`,
etc.) per view produces independent affine/scale-ambiguous depth maps — causing mismatched wall
seams and floating/sunken ceiling (`ceil`) & floor (`floor`) slabs in 3DGS / TSDF fusion!

This module aligns every face inside each `pano_id` in spherical radial distance `r = ||P||`:
  1. Horizon ring pairwise log-scale voting aligns adjacent wall views seamlessly around 360°.
  2. Robust MAD-filtered pole voting aligns zenith (`ceil`, +90°) and nadir (`floor`, -90°)
     directly against the aligned horizon walls so ceilings/floors snap flush to walls.
  3. Supports both raw metric depth (`--input-kind depth`) and inverse depth (`--input-kind disp`,
     the default output format of `depth_priors.py`).

Zero extra dependencies beyond NumPy (CI-safe).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from equirect_split import _rot_matrix_yaw_pitch


def _sample_grid_rays(
    w: int,
    h: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    R_w_from_c: np.ndarray,
    grid_n: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a uniform sparse grid of rays in world frame plus their exact pixel coords and ray norms."""
    xs = np.linspace(max(1, w * 0.04), min(w - 2, w * 0.96), grid_n, dtype=np.float64)
    ys = np.linspace(max(1, h * 0.04), min(h - 2, h * 0.96), grid_n, dtype=np.float64)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    ux = (gx - cx) / max(1e-6, fx)
    vy = (gy - cy) / max(1e-6, fy)
    ray_norm = np.sqrt(ux * ux + vy * vy + 1.0)
    dirs_c = np.stack([ux / ray_norm, vy / ray_norm, 1.0 / ray_norm], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ R_w_from_c.T
    px = np.rint(gx.ravel()).astype(np.int32)
    py = np.rint(gy.ravel()).astype(np.int32)
    return dirs_w, np.stack([px, py], axis=-1), ray_norm.ravel()


def _project_world_rays_to_view(
    dirs_w: np.ndarray,
    R_w_from_c: np.ndarray,
    w: int,
    h: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    margin_px: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project unit world ray directions into a pinhole view; return (valid_mask, u_px, v_px, ray_norm)."""
    dc = dirs_w @ R_w_from_c  # R_c_from_w = R_w_from_c.T -> dirs_w @ R_w_from_c
    front = dc[:, 2] > 0.15
    u = np.full(len(dirs_w), -1.0, dtype=np.float64)
    v = np.full(len(dirs_w), -1.0, dtype=np.float64)
    rn = np.ones(len(dirs_w), dtype=np.float64)
    inv_z = 1.0 / np.maximum(dc[front, 2], 1e-6)
    ux = dc[front, 0] * inv_z
    vy = dc[front, 1] * inv_z
    u[front] = fx * ux + cx
    v[front] = fy * vy + cy
    rn[front] = np.sqrt(ux * ux + vy * vy + 1.0)
    valid = front & (u >= margin_px) & (u <= w - 1 - margin_px) & (v >= margin_px) & (v <= h - 1 - margin_px)
    return valid, u, v, rn


def _robust_log_ratio(log_vals: np.ndarray) -> tuple[float, int]:
    """Return MAD-filtered median of log depth ratios and surviving inlier count."""
    if len(log_vals) < 6:
        return 0.0, 0
    med = float(np.median(log_vals))
    mad = float(np.median(np.abs(log_vals - med)))
    tol = max(0.06, 2.5 * 1.4826 * mad)
    inl = log_vals[np.abs(log_vals - med) <= tol]
    if len(inl) < 4:
        return med, len(log_vals)
    return float(np.median(inl)), int(len(inl))


def align_panorama_depth_group(
    views_meta: list[dict],
    depth_maps: dict[str, np.ndarray],
    input_kind: str = "depth",
    grid_n: int = 36,
    max_scale_clamp: tuple[float, float] = (0.25, 4.0),
) -> tuple[dict[str, np.ndarray], dict]:
    """Align overlapping face depth maps of ONE 360° panorama using log-scale ring + pole voting."""
    eps = 1e-5
    # Convert to positive metric depth z internally if caller supplied disparity/inverse-depth
    z_maps: dict[str, np.ndarray] = {}
    R_map: dict[str, np.ndarray] = {}
    ray_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    horizon_meta = []
    pole_meta = []
    for vm in views_meta:
        name = vm["image"]
        if name not in depth_maps:
            continue
        arr = depth_maps[name].astype(np.float64)
        if input_kind == "disp":
            valid = np.isfinite(arr) & (arr > eps)
            z = np.zeros_like(arr)
            z[valid] = 1.0 / np.maximum(arr[valid], eps)
        else:
            valid = np.isfinite(arr) & (arr > eps)
            z = np.zeros_like(arr)
            z[valid] = arr[valid]
        z_maps[name] = z
        dh, dw = z.shape[:2]
        sx = dw / max(1.0, float(vm["width"]))
        sy = dh / max(1.0, float(vm["height"]))
        fx = float(vm["fx"]) * sx
        fy = float(vm["fy"]) * sy
        cx = float(vm["cx"]) * sx
        cy = float(vm["cy"]) * sy
        R = _rot_matrix_yaw_pitch(float(vm["yaw_deg"]), float(vm["pitch_deg"]))
        R_map[name] = R
        ray_cache[name] = _sample_grid_rays(dw, dh, fx, fy, cx, cy, R, grid_n=grid_n)
        meta_scaled = {**vm, "_w": dw, "_h": dh, "_fx": fx, "_fy": fy, "_cx": cx, "_cy": cy}
        if abs(float(vm.get("pitch_deg", 0.0))) >= 45.0:
            pole_meta.append(meta_scaled)
        else:
            horizon_meta.append(meta_scaled)

    active_names = [m["image"] for m in horizon_meta + pole_meta]
    if len(active_names) < 2:
        return {k: v.astype(np.float32) for k, v in depth_maps.items()}, {"aligned_views": len(active_names), "before_rel_err": 0.0, "after_rel_err": 0.0, "scales": {}}

    # Compute pairwise median log(r_j / r_i) for overlapping faces: scale_i * r_i ≈ scale_j * r_j => log(s_i) - log(s_j) = log(r_j / r_i)
    def collect_edges(group_src: list[dict], group_dst: list[dict], same_group: bool = True) -> list[tuple[str, str, float, int]]:
        edges: list[tuple[str, str, float, int]] = []
        for idx_a, ma in enumerate(group_src):
            na = ma["image"]
            dirs_a, px_a, rn_a = ray_cache[na]
            za = z_maps[na][px_a[:, 1], px_a[:, 0]]
            ra = za * rn_a
            ok_a = ra > eps
            if int(ok_a.sum()) < 8:
                continue
            start_b = idx_a + 1 if same_group else 0
            for mb in group_dst[start_b:]:
                nb = mb["image"]
                if na == nb:
                    continue
                valid_b, ub, vb, rn_b = _project_world_rays_to_view(
                    dirs_a, R_map[nb], mb["_w"], mb["_h"], mb["_fx"], mb["_fy"], mb["_cx"], mb["_cy"]
                )
                hit = ok_a & valid_b
                if int(hit.sum()) < 8:
                    continue
                u_i = np.clip(np.rint(ub[hit]).astype(np.int32), 0, mb["_w"] - 1)
                v_i = np.clip(np.rint(vb[hit]).astype(np.int32), 0, mb["_h"] - 1)
                rb = z_maps[nb][v_i, u_i] * rn_b[hit]
                ok_pair = rb > eps
                if int(ok_pair.sum()) < 8:
                    continue
                logs = np.log(rb[ok_pair] / ra[hit][ok_pair])
                med_log, n_inl = _robust_log_ratio(logs)
                if n_inl >= 6:
                    edges.append((na, nb, med_log, n_inl))
        return edges

    def mean_rel_seam_err(edges: list[tuple[str, str, float, int]], log_s: dict[str, float]) -> float:
        if not edges:
            return 0.0
        tot_w = 0.0
        tot_e = 0.0
        for na, nb, dlog, w in edges:
            res = abs((log_s.get(na, 0.0) - log_s.get(nb, 0.0)) - dlog)
            tot_e += (math.exp(min(4.0, res)) - 1.0) * w
            tot_w += w
        return round(float(tot_e / max(1.0, tot_w)), 4)

    h_edges = collect_edges(horizon_meta, horizon_meta, same_group=True)
    p_edges = collect_edges(pole_meta, horizon_meta, same_group=False)
    all_edges = h_edges + p_edges
    log_s = {n: 0.0 for n in active_names}
    before_err = mean_rel_seam_err(all_edges, log_s)

    # 1) Solve weighted least-squares log-scales on the horizon ring (gauge-fixed: mean log_s = 0)
    h_names = [m["image"] for m in horizon_meta]
    if h_names and h_edges:
        idx_of = {n: i for i, n in enumerate(h_names)}
        k = len(h_names)
        A = np.zeros((k, k), dtype=np.float64)
        b = np.zeros(k, dtype=np.float64)
        for na, nb, dlog, w in h_edges:
            ia, ib = idx_of[na], idx_of[nb]
            wf = float(w)
            A[ia, ia] += wf
            A[ib, ib] += wf
            A[ia, ib] -= wf
            A[ib, ia] -= wf
            b[ia] += wf * dlog
            b[ib] -= wf * dlog
        # Tiny gauge-fixing ridge anchors average log-scale at 0 (zero global drift)
        A += 1e-4
        sol = np.linalg.solve(A, b)
        sol -= float(np.mean(sol))
        for n, ls in zip(h_names, sol):
            log_s[n] = float(ls)

    # 2) Align zenith (`ceil`) and nadir (`floor`) directly by weighted median log-scale vote vs aligned horizon!
    for pm in pole_meta:
        pn = pm["image"]
        votes: list[float] = []
        weights: list[int] = []
        for na, nb, dlog, w in p_edges:
            if na == pn:
                # log_s[pn] - log_s[nb] ≈ dlog  =>  log_s[pn] ≈ log_s[nb] + dlog
                votes.append(log_s.get(nb, 0.0) + dlog)
                weights.append(w)
        if votes:
            # Robust weighted median via expanding integer weights capped for speed
            expanded = np.concatenate([
                np.full(max(1, min(20, wt // 4)), v, dtype=np.float64)
                for v, wt in zip(votes, weights)
            ])
            log_s[pn] = float(np.median(expanded))

    lo_s, hi_s = max_scale_clamp
    scales = {n: float(np.clip(math.exp(log_s[n]), lo_s, hi_s)) for n in active_names}
    clamped_log_s = {n: math.log(s) for n, s in scales.items()}
    after_err = mean_rel_seam_err(all_edges, clamped_log_s)

    aligned_out: dict[str, np.ndarray] = {}
    for name, orig in depth_maps.items():
        if name not in scales:
            aligned_out[name] = orig.astype(np.float32)
            continue
        sc = scales[name]
        arr = orig.astype(np.float32)
        ok = np.isfinite(arr) & (arr > eps)
        res = arr.copy()
        if input_kind == "disp":
            res[ok] = arr[ok] / sc  # disp = 1/z  =>  z*sc corresponds to disp/sc
        else:
            res[ok] = arr[ok] * sc
        aligned_out[name] = res

    return aligned_out, {
        "aligned_views": len(active_names),
        "horizon_edges": len(h_edges),
        "pole_edges": len(p_edges),
        "before_rel_err": before_err,
        "after_rel_err": after_err,
        "scales": {k: round(v, 4) for k, v in sorted(scales.items())},
    }


def align_rig_depth_folder(
    rig_json: Path,
    depths_dir: Path,
    out_dir: Path,
    input_kind: str = "disp",
    grid_n: int = 36,
) -> dict:
    """Align every `pano_id` depth group described in `equirect_split.py`'s `rig_priors.json`."""
    rig = json.loads(rig_json.read_text(encoding="utf-8"))
    frames = rig.get("frames") or []
    groups: dict[str, list[dict]] = {}
    for fr in frames:
        groups.setdefault(str(fr.get("pano_id") or "pano_0000"), []).append(fr)

    out_dir.mkdir(parents=True, exist_ok=True)
    pano_reports = {}
    for pid, gmeta in sorted(groups.items()):
        dmaps: dict[str, np.ndarray] = {}
        name_to_stem: dict[str, str] = {}
        for m in gmeta:
            stem = Path(m["image"]).stem
            cand = depths_dir / f"{stem}.npy"
            if cand.is_file():
                dmaps[m["image"]] = np.load(str(cand))
                name_to_stem[m["image"]] = stem
        if not dmaps:
            continue
        aligned, rep = align_panorama_depth_group(gmeta, dmaps, input_kind=input_kind, grid_n=grid_n)
        for img_name, arr in aligned.items():
            np.save(str(out_dir / f"{name_to_stem[img_name]}.npy"), arr)
        pano_reports[pid] = rep

    summary = {
        "panoramas_aligned": len(pano_reports),
        "input_kind": input_kind,
        "mean_before_rel_err": round(float(np.mean([r["before_rel_err"] for r in pano_reports.values()])), 4) if pano_reports else 0.0,
        "mean_after_rel_err": round(float(np.mean([r["after_rel_err"] for r in pano_reports.values()])), 4) if pano_reports else 0.0,
        "panoramas": pano_reports,
    }
    (out_dir / "pano_depth_align_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Align 360° split-face depth maps (ring seam + zenith/nadir pole voting)")
    ap.add_argument("--rig", type=Path, required=True, help="rig_priors.json from equirect_split.py")
    ap.add_argument("--depths", type=Path, required=True, help="Input directory of per-view .npy depth/disparity maps")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for aligned .npy maps")
    ap.add_argument("--input-kind", choices=["disp", "depth"], default="disp", help="disp=inverse depth (Depth Anything V2), depth=metric Z")
    ap.add_argument("--grid-n", type=int, default=36)
    args = ap.parse_args()
    print(json.dumps(align_rig_depth_folder(args.rig, args.depths, args.out, input_kind=args.input_kind, grid_n=args.grid_n), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
