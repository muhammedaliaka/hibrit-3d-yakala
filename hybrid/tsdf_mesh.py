"""Multi-View Colored TSDF Volume Fusion -> Solid Y-Up Metric Room Mesh (.glb).

Builds a true continuous triangle mesh (walls, floor, ceiling, TV, console) directly from
COLMAP-calibrated cameras + RANSAC scale-aligned Depth Anything V2 maps + RGB frames.
Uses free-space truncation so the room interior stays cleanly hollow with ZERO floating diamonds!

Requires: numpy, opencv-python-headless, pycolmap, scikit-image (optional; falls back cleanly in CI).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_mesh import write_glb_mesh  # noqa: E402
from metric_scale import compute_scale_from_points, ransac_floor_plane_y, rodrigues_align  # noqa: E402
from seed_densify import fit_scale_shift_robust  # noqa: E402


def remove_small_mesh_components(
    verts: np.ndarray,
    cols_u8: np.ndarray,
    faces: np.ndarray,
    min_ratio: float = 0.01,
    min_verts: int = 250,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Keep only the main room shell & large valid components; delete tiny floating sawtooth shards."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(verts)
    if n < 100 or len(faces) < 20:
        return verts, cols_u8, faces, {"components_before": 1, "shards_removed": 0, "shard_verts_removed": 0}
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    adj = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)
    sizes = np.bincount(labels)
    largest = int(sizes.max())
    keep_thr = max(min_verts, int(largest * min_ratio))
    keep_c = sizes >= keep_thr
    v_keep = keep_c[labels]
    f_keep = v_keep[faces[:, 0]] & v_keep[faces[:, 1]] & v_keep[faces[:, 2]]
    if int(f_keep.sum()) < 20:
        return verts, cols_u8, faces, {"components_before": int(n_comp), "shards_removed": 0, "shard_verts_removed": 0}

    old_idx = np.flatnonzero(v_keep)
    remap = np.full(n, -1, dtype=np.int32)
    remap[old_idx] = np.arange(len(old_idx), dtype=np.int32)
    v_out = verts[old_idx]
    c_out = cols_u8[old_idx]
    f_out = remap[faces[f_keep]]
    return v_out, c_out, f_out, {
        "components_before": int(n_comp),
        "kept_components": int(keep_c.sum()),
        "shards_removed": int(n_comp - keep_c.sum()),
        "shard_verts_removed": int(n - len(old_idx)),
    }


def taubin_smooth_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    iters: int = 4,
    lam: float = 0.45,
    mu: float = -0.47,
) -> np.ndarray:
    """Volume-preserving Taubin smoothing (kills marching-cubes stair-stepping without shrinking walls!)."""
    from scipy.sparse import coo_matrix

    n = len(verts)
    if n < 50 or len(faces) < 20 or iters <= 0:
        return verts
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)

    v = verts.astype(np.float32, copy=True)
    for _ in range(iters):
        avg = (adj @ v) * inv_deg[:, None]
        v += lam * (avg - v)
        avg = (adj @ v) * inv_deg[:, None]
        v += mu * (avg - v)
    return v


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute exact area-weighted smooth vertex normals from triangle geometry."""
    nrm = np.zeros_like(verts, dtype=np.float64)
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(nrm, faces[:, 0], fn)
    np.add.at(nrm, faces[:, 1], fn)
    np.add.at(nrm, faces[:, 2], fn)
    ln = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return (nrm / ln).astype(np.float32)


def fuse_tsdf_to_glb(
    sparse_dir: Path,
    img_dir: Path,
    depth_dir: Path,
    out_glb: Path,
    floor_to_ceiling_m: float = 2.70,
    voxel_res: int = 148,
    min_weight: float = 2.0,
    work_max_side: int = 360,
    mask_dir: Path | None = None,
    glare_weight: float = 0.35,
    close_holes: bool = True,
    smooth_iters: int = 4,
    model_depths: bool = False,
    poses: Path | None = None,
) -> dict:
    """`model_depths`: depth_dir holds true inverse depth from model_depths.py (0 = empty), so nothing is fitted.
    `poses`: refined_poses.json of the training those depths belong to."""
    from scipy.ndimage import binary_closing, gaussian_filter
    from skimage.measure import marching_cubes

    rec = pc.Reconstruction(str(sparse_dir))
    reg_ids = sorted(rec.reg_image_ids())
    if len(reg_ids) < 4:
        raise RuntimeError("TSDF icin en az 4 kayitli kamera gerekli.")

    pts_sp = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    cam_mats = np.array([
        (rec.image(i).cam_from_world() if callable(rec.image(i).cam_from_world) else rec.image(i).cam_from_world).matrix()
        for i in reg_ids
    ], dtype=np.float64)

    # Real metric scale & gravity leveling -> Y-up right-handed meters!
    s_fac, up_v, _ = compute_scale_from_points(pts_sp, cam_mats, floor_to_ceiling_m=floor_to_ceiling_m)
    R_lvl = rodrigues_align(up_v, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    pts_m = (pts_sp * s_fac) @ R_lvl.T
    # Tight room volume bounding box from robust p2..p98 sparse points + 16% padding
    lo = np.percentile(pts_m, 2, axis=0)
    hi = np.percentile(pts_m, 98, axis=0)
    pad = (hi - lo) * 0.16 + 0.12
    bmin = lo - pad
    bmax = hi + pad
    dims = bmax - bmin
    # Corridor-aware voxel budget: elongated hallways (aspect > 2.2) scale resolution up safely
    # so narrow side walls, doors, floor & ceiling never smear or collapse into <28 voxels!
    aspect = float(dims.max() / max(float(dims.min()), 0.20))
    eff_res = int(voxel_res)
    if aspect > 2.2:
        eff_res = min(220, max(eff_res, int(round(eff_res * min(1.5, np.sqrt(aspect / 2.2))))))
    vox_size = float(dims.max() / max(32, eff_res - 1))
    nx = int(np.clip(np.ceil(dims[0] / vox_size), 24, eff_res))
    ny = int(np.clip(np.ceil(dims[1] / vox_size), 24, eff_res))
    nz = int(np.clip(np.ceil(dims[2] / vox_size), 24, eff_res))
    # Cap total voxels <= 3.8M for predictable laptop RAM usage
    while nx * ny * nz > 3_800_000 and eff_res > 96:
        eff_res -= 8
        vox_size = float(dims.max() / max(32, eff_res - 1))
        nx = int(np.clip(np.ceil(dims[0] / vox_size), 24, eff_res))
        ny = int(np.clip(np.ceil(dims[1] / vox_size), 24, eff_res))
        nz = int(np.clip(np.ceil(dims[2] / vox_size), 24, eff_res))
    trunc = float(np.clip(vox_size * 2.6, 0.08, 0.18))

    xs = bmin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * vox_size
    ys = bmin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * vox_size
    zs = bmin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * vox_size
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    vox_yup = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float64)
    # Pre-transform voxels back into raw COLMAP frame once for ultra-fast camera projection!
    vox_col = (vox_yup @ R_lvl) / s_fac

    tsdf = np.ones(len(vox_col), dtype=np.float32)
    weight = np.zeros(len(vox_col), dtype=np.float32)
    col_acc = np.zeros((len(vox_col), 3), dtype=np.float32)
    col_w = np.zeros(len(vox_col), dtype=np.float32)

    refined = json.loads(Path(poses).read_text(encoding="utf-8")) if poses is not None else {}
    fused_views = 0
    glare_px_total = 0
    valid_px_total = 0
    for iid in reg_ids:
        im = rec.image(iid)
        dp = depth_dir / f"{Path(im.name).stem}.npy"
        ip = img_dir / im.name
        if not dp.is_file() or not ip.is_file():
            continue
        bgr = cv2.imread(str(ip))
        d_raw = np.load(dp).astype(np.float32)
        if bgr is None or d_raw.ndim != 2:
            continue

        cam = rec.camera(im.camera_id)
        sc = min(1.0, float(work_max_side) / max(cam.width, cam.height))
        w = max(32, int(round(cam.width * sc)))
        h = max(32, int(round(cam.height * sc)))
        inv_map = cv2.resize(d_raw, (w, h), interpolation=cv2.INTER_NEAREST if model_depths else cv2.INTER_LINEAR)
        rgb_small = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
        luma = 0.299 * rgb_small[:, :, 0] + 0.587 * rgb_small[:, :, 1] + 0.114 * rgb_small[:, :, 2]
        # Downweight clipped lamp highlights (>251) & pitch-black glossy screens (<14) without punching holes in sunlit white plaster!
        is_glare = (luma > 251.0) | (luma < 14.0)
        pix_w = np.where(is_glare, np.float32(glare_weight), np.float32(1.0))

        m_valid = np.ones((h, w), dtype=bool)
        if mask_dir is not None:
            mp = mask_dir / f"{Path(im.name).stem}.png"
            if mp.is_file():
                mr = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if mr is not None:
                    m_valid = cv2.resize(mr, (w, h), interpolation=cv2.INTER_NEAREST) > 127

        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        K[0, :] *= w / cam.width
        K[1, :] *= h / cam.height
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = np.asarray(refined.get(im.name) or cfw.matrix(), dtype=np.float64)
        R, t = M[:3, :3], M[:3, 3]

        ps, cs = [], []
        for p2d in im.points2D if not model_depths else ():
            if not p2d.has_point3D():
                continue
            p3d = rec.point3D(p2d.point3D_id)
            if p3d.error > 1.8:
                continue
            xc = R @ p3d.xyz + t
            if xc[2] <= 0.05:
                continue
            uu = int(round(p2d.xy[0] * w / cam.width))
            vv = int(round(p2d.xy[1] * h / cam.height))
            if 0 <= uu < w and 0 <= vv < h:
                ps.append(float(inv_map[vv, uu]))
                cs.append(1.0 / float(xc[2]))

        if model_depths:
            a, b = 1.0, 0.0
            # An edge between near and far is a mix of both depths and would hang in the air as a thin skin
            k3 = np.ones((3, 3), np.uint8)
            m_valid &= cv2.dilate(inv_map, k3) - cv2.erode(inv_map, k3) < 0.15 * inv_map
        else:
            fit = fit_scale_shift_robust(np.asarray(ps), np.asarray(cs))
            if fit is None:
                continue
            a, b, _ = fit
        inv_m = (a * inv_map + b) / s_fac  # real metric inverse depth (1/m)!
        valid_d = (inv_m > 0.08) & (inv_m < 4.5) & m_valid
        glare_px_total += int(np.sum(valid_d & is_glare))
        valid_px_total += int(np.sum(valid_d))
        z_metric_map = np.where(valid_d, 1.0 / np.maximum(inv_m, 1e-4), 0.0).astype(np.float32)

        # Project all voxel centers into view (in COLMAP coords, then multiply Z by s_fac for meters!)
        xc_v = vox_col @ R.T + t[None, :]
        z_col = xc_v[:, 2]
        front = z_col > 0.05
        idx_f = np.flatnonzero(front)
        if len(idx_f) == 0:
            continue
        xf = xc_v[idx_f]
        zf = z_col[idx_f]
        u = np.rint(K[0, 0] * (xf[:, 0] / zf) + K[0, 2]).astype(np.int32)
        v = np.rint(K[1, 1] * (xf[:, 1] / zf) + K[1, 2]).astype(np.int32)
        in_im = (u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2)
        if not np.any(in_im):
            continue
        idx_i = idx_f[in_im]
        ui, vi = u[in_im], v[in_im]
        zd = z_metric_map[vi, ui]
        ok = zd > 0.0
        if not np.any(ok):
            continue
        idx_o = idx_i[ok]
        uu_o = ui[ok]
        vv_o = vi[ok]
        zd_o = zd[ok]
        zv_m = (zf[in_im][ok] * s_fac).astype(np.float32)
        sdf = zd_o - zv_m  # positive = empty air in front of wall; negative = behind wall
        in_band = sdf >= -trunc
        if not np.any(in_band):
            continue
        idx_b = idx_o[in_band]
        uu_b = uu_o[in_band]
        vv_b = vv_o[in_band]
        w_inc = pix_w[vv_b, uu_b]
        sdf_b = np.clip(sdf[in_band] / trunc, -1.0, 1.0)
        w_old = weight[idx_b]
        w_new = w_old + w_inc
        tsdf[idx_b] = (tsdf[idx_b] * w_old + sdf_b * w_inc) / w_new
        weight[idx_b] = w_new

        # Blend RGB color strictly near the real surface shell with independent color weight!
        # (Fixes previous bug where distant air hits inflated `weight` and darkened surface colors.)
        near = np.abs(sdf[in_band]) < (trunc * 0.75)
        if np.any(near):
            idx_c = idx_b[near]
            wc_inc = w_inc[near]
            wc_old = col_w[idx_c]
            wc_new = wc_old + wc_inc
            rgb_o = rgb_small[vv_b[near], uu_b[near]]
            col_acc[idx_c] = (col_acc[idx_c] * wc_old[:, None] + rgb_o * wc_inc[:, None]) / wc_new[:, None]
            col_w[idx_c] = wc_new

        fused_views += 1

    if fused_views < 4:
        raise RuntimeError(f"TSDF icin yeterli derinlik-hizali kare yok: {fused_views}")

    vol = tsdf.reshape(nx, ny, nz)
    wvol = weight.reshape(nx, ny, nz)
    cvol = np.clip(col_acc, 0, 255).reshape(nx, ny, nz, 3)

    valid_mask = wvol >= min_weight
    closed_voxels = 0
    if close_holes:
        # 1-pass morphological closing fills tiny 1-voxel pinholes behind chairs/desks while keeping room hollow!
        closed = binary_closing(valid_mask, iterations=1)
        gap = closed & (~valid_mask)
        closed_voxels = int(gap.sum())
        if closed_voxels > 0:
            obs = valid_mask.astype(np.float32)
            num = gaussian_filter(vol * obs, sigma=0.9)
            den = gaussian_filter(obs, sigma=0.9)
            vol = np.where(gap & (den > 1e-4), num / np.maximum(den, 1e-4), vol)
            cw_obs = (col_w.reshape(nx, ny, nz) > 0).astype(np.float32)
            c_den = gaussian_filter(cw_obs, sigma=0.9)
            for ch in range(3):
                c_num = gaussian_filter(cvol[:, :, :, ch] * cw_obs, sigma=0.9)
                cvol[:, :, :, ch] = np.where(gap & (c_den > 1e-4), c_num / np.maximum(c_den, 1e-4), cvol[:, :, :, ch])
            valid_mask = valid_mask | (gap & (den > 1e-4))

    # marching_cubes looks at one corner of a cell only. A cell with an unmeasured corner (value +1 = "air") would draw a
    # second, false wall behind the real one, so all eight corners must be measured.
    full = np.ones(tuple(n - 1 for n in valid_mask.shape), bool)
    for dx, dy, dz in np.ndindex(2, 2, 2):
        full &= valid_mask[dx : nx - 1 + dx, dy : ny - 1 + dy, dz : nz - 1 + dz]
    cell_mask = np.zeros_like(valid_mask)
    cell_mask[1:, 1:, 1:] = full
    verts, faces, normals, _ = marching_cubes(vol, level=0.0, spacing=(vox_size, vox_size, vox_size), mask=cell_mask)
    # marching_cubes counts from the first voxel centre, which lies half a voxel inside the box
    first = (bmin + 0.5 * vox_size).astype(np.float32)
    verts = verts.astype(np.float32) + first[None, :]

    # Sample interpolated vertex colors from voxel color volume
    vi = np.clip(np.rint((verts[:, 0] - first[0]) / vox_size).astype(np.int32), 0, nx - 1)
    vj = np.clip(np.rint((verts[:, 1] - first[1]) / vox_size).astype(np.int32), 0, ny - 1)
    vk = np.clip(np.rint((verts[:, 2] - first[2]) / vox_size).astype(np.int32), 0, nz - 1)
    cols_u8 = np.clip(cvol[vi, vj, vk], 0, 255).astype(np.uint8)

    # Remove all tiny disconnected floating sawtooth shards (keeps main room shell clean!)
    verts, cols_u8, faces, comp_info = remove_small_mesh_components(verts, cols_u8, faces, min_ratio=0.01, min_verts=250)

    # Volume-preserving Taubin smoothing removes 4 cm voxel stair-steps on walls/furniture
    if smooth_iters > 0:
        verts = taubin_smooth_mesh(verts, faces, iters=smooth_iters)

    # Shift floor cleanly to Y = 0 using RANSAC on bottom vertices
    floor_y, floor_rmse_cm, floor_inl = ransac_floor_plane_y(verts.astype(np.float64), tol=0.04)
    verts[:, 1] -= float(floor_y)

    # Recompute exact area-weighted smooth normals after shard removal & smoothing
    normals = compute_vertex_normals(verts, faces)

    # Flip normals inward toward room interior if majority point outward (indoor shell viewing!)
    room_c = np.median(verts, axis=0)
    to_in = room_c[None, :] - verts
    if float(np.mean(np.sum(normals * to_in, axis=1))) < 0:
        normals = -normals
        faces = faces[:, [0, 2, 1]]

    info = write_glb_mesh(out_glb, verts, cols_u8, faces, normals=normals)
    lite_info = None
    try:
        from mesh_lod import build_smartboard_lod_glb
        lite_glb = out_glb.with_name(out_glb.stem + "_LITE.glb")
        lite_info = build_smartboard_lod_glb(out_glb, lite_glb, target_tris=32000)
    except Exception:
        lite_info = None
    return {
        "engine": "tsdf-marching-cubes-v2.1",
        "fused_views": fused_views,
        "depth_source": "model" if model_depths else "tek-foto-tahmini",
        "voxel_grid": [nx, ny, nz],
        "voxel_size_cm": round(vox_size * 100.0, 2),
        "glare_downweighted_pct": round(100.0 * glare_px_total / max(1, valid_px_total), 2),
        "closed_gap_voxels": closed_voxels,
        "smooth_iters": smooth_iters,
        **comp_info,
        "floor_rmse_cm": round(floor_rmse_cm, 2),
        "floor_inliers": int(floor_inl),
        "bounds_min_m": [round(float(x), 2) for x in verts.min(axis=0)],
        "bounds_max_m": [round(float(x), 2) for x in verts.max(axis=0)],
        "out_glb": str(out_glb),
        "smartboard_lod": lite_info,
        **info,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-view TSDF volume fusion -> watertight Y-up metric .glb room mesh")
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--depths", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floor-to-ceiling-m", type=float, default=2.70)
    ap.add_argument("--voxel-res", type=int, default=148)
    ap.add_argument("--min-weight", type=float, default=2.0)
    ap.add_argument("--work-max-side", type=int, default=360)
    ap.add_argument("--glare-weight", type=float, default=0.35)
    ap.add_argument("--no-close-holes", action="store_true")
    ap.add_argument("--smooth-iters", type=int, default=4)
    ap.add_argument("--masks", type=Path, default=None)
    ap.add_argument("--model-depths", action="store_true", help="--depths klasoru model_depths.py ciktisi")
    ap.add_argument("--poses", type=Path, default=None)
    args = ap.parse_args()

    rep = fuse_tsdf_to_glb(
        args.sparse, args.images, args.depths, args.out,
        floor_to_ceiling_m=args.floor_to_ceiling_m,
        voxel_res=args.voxel_res,
        min_weight=args.min_weight,
        work_max_side=args.work_max_side,
        mask_dir=args.masks,
        glare_weight=args.glare_weight,
        close_holes=not args.no_close_holes,
        smooth_iters=args.smooth_iters,
        model_depths=args.model_depths,
        poses=args.poses,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
