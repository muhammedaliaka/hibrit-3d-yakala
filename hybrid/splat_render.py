"""Render a 3DGS .ply from the real camera positions and refuse post-processing that damages it.

Why: opacity/shape heuristics ("air cleanliness 100/100") cannot see that a clean-up step deleted a real
wall. The only honest check is to look through the training cameras before and after the step.

  python hybrid/splat_render.py eval  model.ply --data <images+sparse/0>
  python hybrid/splat_render.py gate  before.ply after.ply --data <...> --out chosen.ply

`gate` copies `after` to --out only if photo match (PSNR) and wall coverage (alpha) survive; otherwise it
copies `before`. Uses gsplat when it is installed, else a plain torch tile renderer (no compilation).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SH_C0 = 0.28209479177387814


def sh_basis(d: np.ndarray, degree: int = 3) -> np.ndarray:
    """Real SH basis in INRIA/gsplat order and sign. d: (N,3) unit vectors -> (N,(degree+1)^2)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    b = [np.full_like(x, SH_C0)]
    if degree >= 1:
        c = 0.4886025119029199
        b += [-c * y, c * z, -c * x]
    if degree >= 2:
        c = 1.0925484305920792
        b += [c * x * y, -c * y * z, 0.31539156525252005 * (2 * zz - xx - yy), -c * x * z, 0.5462742152960396 * (xx - yy)]
    if degree >= 3:
        b += [
            -0.5900435899266435 * y * (3 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * zz - xx - yy),
            0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457994644658 * x * (4 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3 * yy),
        ]
    return np.stack(b, axis=1)


def rotate_sh_rest(f_rest: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate INRIA f_rest (N, 3*K, channel-major) with the scene rotation R (p' = R p).

    Positions and quaternions are not enough: without this, view-dependent colour points the wrong way.
    """
    k = f_rest.shape[1] // 3
    degree = int(round(math.sqrt(k + 1))) - 1
    if k == 0 or degree < 1 or (degree + 1) ** 2 - 1 != k:
        return f_rest
    dirs = np.random.default_rng(0).normal(size=(256, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    src, dst = sh_basis(dirs, degree), sh_basis(dirs @ np.asarray(R, dtype=np.float64).T, degree)
    D = np.zeros((k, k))
    for l in range(1, degree + 1):
        s = slice(l * l, (l + 1) ** 2)
        o = slice(l * l - 1, (l + 1) ** 2 - 1)
        D[o, o] = np.linalg.lstsq(dst[:, s], src[:, s], rcond=None)[0]
    c = f_rest.reshape(len(f_rest), 3, k).astype(np.float64)
    return np.einsum("ij,ncj->nci", D, c).reshape(len(f_rest), -1).astype(np.float32)


def load_splat(ply: Path, xform: dict | None = None) -> dict[str, np.ndarray]:
    """Load a .ply as plain arrays. `xform` = {"R","s","t"} undoes p' = s R p + t (e.g. gravity levelling)."""
    from metric_scale import _read_ply_vertices

    props, _, a = _read_ply_vertices(Path(ply))
    ix = {p: i for i, p in enumerate(props)}
    a = a[np.all(np.isfinite(a), axis=1)]
    col = lambda *n: a[:, [ix[k] for k in n]].astype(np.float32)  # noqa: E731
    q = col("rot_0", "rot_1", "rot_2", "rot_3")
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    rest = [p for p in props if p.startswith("f_rest_")]
    rest.sort(key=lambda p: int(p.rsplit("_", 1)[1]))
    g = {
        "xyz": col("x", "y", "z"),
        "quat": q,
        "scale": np.exp(np.clip(col("scale_0", "scale_1", "scale_2"), -20, 10)),
        "opacity": 1.0 / (1.0 + np.exp(-np.clip(col("opacity")[:, 0], -30, 30))),
        "dc": col("f_dc_0", "f_dc_1", "f_dc_2"),
        "rest": col(*rest) if rest else np.zeros((len(a), 0), np.float32),
    }
    if xform is not None:
        from repair_ply import quat_left_mul_wxyz, rotmat_to_quat_wxyz

        R, s, t = np.asarray(xform["R"], float), float(xform["s"]), np.asarray(xform["t"], float)
        g["xyz"] = ((g["xyz"].astype(np.float64) - t) @ R / s).astype(np.float32)
        g["scale"] = g["scale"] / s
        g["quat"] = quat_left_mul_wxyz(rotmat_to_quat_wxyz(R.T), g["quat"].astype(np.float64)).astype(np.float32)
        g["rest"] = rotate_sh_rest(g["rest"], R.T)
    return g


class SplatRenderer:
    def __init__(self, g: dict[str, np.ndarray], force_torch: bool = False):
        import torch

        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.t = {k: torch.from_numpy(np.ascontiguousarray(v)).float().to(self.dev) for k, v in g.items()}
        self.k_rest = g["rest"].shape[1] // 3
        self.gsplat = None
        if not force_torch and self.dev.type == "cuda":
            try:
                from gsplat import rasterization

                self.gsplat = rasterization
            except Exception:
                pass
        if self.gsplat is None:
            w, x, y, z = self.t["quat"].unbind(1)
            R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                             2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                             2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
            M = R * self.t["scale"][:, None, :]
            self.cov = M @ M.transpose(1, 2)

    near = 0.05  # like a viewer: anything closer to the lens than this is not drawn

    def render(self, K: np.ndarray, w2c: np.ndarray, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (rgb HxWx3 on black, alpha HxW), both float in [0,1]."""
        torch = self.torch
        with torch.no_grad():
            V = torch.tensor(np.asarray(w2c)[:3, :4], dtype=torch.float32, device=self.dev)
            if self.gsplat is not None:
                deg = int(round(math.sqrt(self.k_rest + 1))) - 1
                n = len(self.t["xyz"])
                cols = torch.cat([self.t["dc"][:, None, :], self.t["rest"].view(n, 3, -1).transpose(1, 2)], 1)
                V4 = torch.eye(4, device=self.dev)
                V4[:3, :4] = V
                r, a, _ = self.gsplat(means=self.t["xyz"], quats=self.t["quat"], scales=self.t["scale"], opacities=self.t["opacity"],
                                      colors=cols, viewmats=V4[None], Ks=torch.tensor(K, dtype=torch.float32, device=self.dev)[None],
                                      width=W, height=H, sh_degree=deg, packed=False, near_plane=self.near)
                return r[0, ..., :3].clamp(0, 1).cpu().numpy(), a[0, ..., 0].cpu().numpy()
            return self._render_torch(np.asarray(K, float), V, W, H)

    def _render_torch(self, K, V, W: int, H: int, T: int = 16):
        torch, t = self.torch, self.t
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        pc = t["xyz"] @ V[:, :3].T + V[:, 3]
        z = pc[:, 2]
        ok = z > self.near
        zi = 1.0 / z.clamp_min(self.near)
        u, v = fx * pc[:, 0] * zi + cx, fy * pc[:, 1] * zi + cy
        J = torch.zeros(len(z), 2, 3, device=self.dev)
        J[:, 0, 0], J[:, 0, 2], J[:, 1, 1], J[:, 1, 2] = fx * zi, -fx * pc[:, 0] * zi**2, fy * zi, -fy * pc[:, 1] * zi**2
        JV = J @ V[:, :3]
        C = JV @ self.cov @ JV.transpose(1, 2)
        C[:, 0, 0] += 0.3
        C[:, 1, 1] += 0.3
        rx, ry = 3 * torch.sqrt(C[:, 0, 0]), 3 * torch.sqrt(C[:, 1, 1])
        ok &= (u + rx > 0) & (u - rx < W) & (v + ry > 0) & (v - ry < H) & (rx < 2 * W) & (ry < 2 * H)
        idx = torch.nonzero(ok)[:, 0]
        # stable: equally distant splats keep the file order on every platform, so before/after stay comparable
        idx = idx[torch.argsort(z[idx], stable=True)]
        u, v, rx, ry, o = u[idx], v[idx], rx[idx], ry[idx], t["opacity"][idx]
        det = (C[idx, 0, 0] * C[idx, 1, 1] - C[idx, 0, 1] ** 2).clamp_min(1e-9)
        ia, ib, ic = C[idx, 1, 1] / det, -C[idx, 0, 1] / det, C[idx, 0, 0] / det
        cam = -(V[:, :3].T @ V[:, 3])
        col = 0.5 + SH_C0 * t["dc"][idx]
        if self.k_rest:
            d = torch.nn.functional.normalize(t["xyz"][idx] - cam, dim=1).cpu().numpy()
            deg = int(round(math.sqrt(self.k_rest + 1))) - 1
            B = torch.from_numpy(sh_basis(d, deg)[:, 1:].astype(np.float32)).to(self.dev)
            col = col + torch.einsum("nk,nck->nc", B, t["rest"][idx].view(-1, 3, self.k_rest))
        col = col.clamp_min(0)
        out, acc = torch.zeros(H, W, 3, device=self.dev), torch.zeros(H, W, device=self.dev)
        for ty in range(0, H, T):
            row = torch.nonzero((v + ry > ty) & (v - ry < ty + T))[:, 0]
            for tx in range(0, W, T):
                m = row[(u[row] + rx[row] > tx) & (u[row] - rx[row] < tx + T)]
                if len(m) == 0:
                    continue
                yy, xx = torch.meshgrid(torch.arange(ty, min(ty + T, H), device=self.dev),
                                        torch.arange(tx, min(tx + T, W), device=self.dev), indexing="ij")
                dx, dy = xx[..., None] + 0.5 - u[m], yy[..., None] + 0.5 - v[m]
                a = (o[m] * torch.exp(-0.5 * (ia[m] * dx * dx + 2 * ib[m] * dx * dy + ic[m] * dy * dy))).clamp(0, 0.9999)
                tr = torch.cumprod(torch.cat([torch.ones_like(a[..., :1]), 1 - a[..., :-1]], -1), -1)
                w = a * tr
                out[ty : ty + T, tx : tx + T] = w @ col[m]
                acc[ty : ty + T, tx : tx + T] = w.sum(-1)
        return out.clamp(0, 1).cpu().numpy(), acc.clamp(0, 1).cpu().numpy()


def load_views(data: Path, n_views: int = 12, long_side: int = 480, mask_dir: Path | None = None, poses: Path | None = None) -> list[dict]:
    """Evenly spaced real photos (undistorted on the fly if needed) with intrinsics and pose."""
    import pycolmap as pc

    data = Path(data)
    sp = next(c for c in (data / "sparse" / "0", data / "sparse", data) if (c / "cameras.bin").exists() or (c / "cameras.txt").exists())
    rec = pc.Reconstruction(str(sp))
    ids = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)
    pick = [ids[int(i)] for i in np.unique(np.linspace(0, len(ids) - 1, min(n_views, len(ids))).round())]
    refined = json.loads(Path(poses).read_text(encoding="utf-8")) if poses is not None else {}
    views = []
    for iid in pick:
        im = rec.image(iid)
        cam = rec.camera(im.camera_id)
        g = cv2.imread(str(data / "images" / im.name))
        if g is None:
            continue
        f = min(1.0, long_side / max(g.shape[:2]))
        W, H = round(g.shape[1] * f), round(g.shape[0] * f)
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        K[0] *= W / cam.width
        K[1] *= H / cam.height
        m = np.ones((H, W), np.uint8)
        mp = mask_dir / f"{Path(im.name).stem}.png" if mask_dir is not None else None
        if mp is not None and mp.is_file():
            m = (cv2.resize(cv2.imread(str(mp), 0), (W, H), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        if "PINHOLE" not in str(cam.model).upper():
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
            rays = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)], -1).reshape(-1, 3)
            uv = np.asarray(cam.img_from_cam(rays)).reshape(H, W, 2)
            mx, my = (uv[..., 0] * W / cam.width - 0.5).astype(np.float32), (uv[..., 1] * H / cam.height - 0.5).astype(np.float32)
            g = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
            m = cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderValue=0) * cv2.remap(np.ones_like(m), mx, my, cv2.INTER_NEAREST, borderValue=0)
        c = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        views.append({"name": im.name, "gt": g[:, :, ::-1].astype(np.float32) / 255.0, "mask": m > 0, "K": K, "w2c": np.array(refined.get(im.name) or c.matrix(), dtype=np.float64), "W": W, "H": H})
    if not views:
        raise RuntimeError(f"Karsilastirma icin okunabilir fotograf yok: {data}")
    return views


def evaluate(g: dict[str, np.ndarray], views: list[dict], preview: Path | None = None, force_torch: bool = False) -> dict:
    """PSNR (after a per-channel exposure fit, so phone auto-exposure is not counted as an error) + holes."""
    rr = SplatRenderer(g, force_torch=force_torch)
    ps, cov, hole, cols = [], [], [], []
    for vw in views:
        rgb, a = rr.render(vw["K"], vw["w2c"], vw["W"], vw["H"])
        m = vw["mask"]
        x, y = rgb[m], vw["gt"][m]
        gain = np.clip((x * y).sum(0) / np.maximum((x * x).sum(0), 1e-6), 0.8, 1.25)
        ps.append(-10 * math.log10(max(float(np.mean((np.clip(x * gain, 0, 1) - y) ** 2)), 1e-9)))
        cov.append(float(a[m].mean()))
        hole.append(float((a[m] < 0.6).mean()))
        if preview is not None and len(cols) < 6:
            pair = np.vstack([vw["gt"], rgb])
            pair = (pair[:, :, ::-1] * 255).astype(np.uint8).copy()
            cv2.putText(pair, f"{ps[-1]:.1f} dB  delik %{100 * hole[-1]:.0f}", (6, vw["H"] + 20), 0, 0.55, (0, 0, 255), 2)
            cols.append(pair)
    if preview is not None and cols:
        hh = max(c.shape[0] for c in cols)
        cv2.imwrite(str(preview), np.hstack([cv2.copyMakeBorder(c, 0, hh - c.shape[0], 0, 6, cv2.BORDER_CONSTANT) for c in cols]))
    return {
        "views": len(views), "renderer": "gsplat" if rr.gsplat is not None else "torch",
        "psnr_db": round(float(np.mean(ps)), 2), "psnr_worst_db": round(float(np.min(ps)), 2),
        "coverage_pct": round(100 * float(np.mean(cov)), 1), "hole_pct": round(100 * float(np.mean(hole)), 1),
        "per_view_psnr": [round(p, 2) for p in ps],
        "names": [v["name"] for v in views],
    }


def gate_decision(before: dict, after: dict, max_psnr_drop: float = 0.3, max_hole_gain: float = 1.0, max_view_drop: float = 2.0, min_baseline: float = 0.0) -> dict:
    d_psnr = before["psnr_db"] - after["psnr_db"]
    d_hole = after["hole_pct"] - before["hole_pct"]
    d_view = max(b - a for b, a in zip(before["per_view_psnr"], after["per_view_psnr"]))
    why = []
    if before["psnr_db"] < min_baseline:
        why.append(f"model bu fotograflarla ortusmuyor ({before['psnr_db']} dB), temizlik denetlenemez")
    if d_psnr > max_psnr_drop:
        why.append(f"fotografla uyum {d_psnr:.2f} dB dustu")
    if d_hole > max_hole_gain:
        why.append(f"delik orani %{d_hole:.1f} artti")
    if d_view > max_view_drop:
        why.append(f"en kotu karede {d_view:.1f} dB kayip")
    return {"accepted": not why, "reason": "; ".join(why) or "kayip yok", "before": before, "after": after}


def main() -> None:
    ap = argparse.ArgumentParser(description="3DGS .ply gercek kamera acilarindan denetim ve temizlik kapisi")
    ap.add_argument("cmd", choices=["eval", "gate"])
    ap.add_argument("ply", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True, help="images/ + sparse/0 (egitimde kullanilan, tercihen PINHOLE)")
    ap.add_argument("--masks", type=Path, default=None)
    ap.add_argument("--poses", type=Path, default=None, help="train_3dgs refined_poses.json (egitimde iyilestirilen kamera pozlari)")
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--long-side", type=int, default=480)
    ap.add_argument("--xform", type=Path, default=None, help="Son .ply icin repair_ply raporu (transform alani)")
    ap.add_argument("--max-psnr-drop", type=float, default=0.3)
    ap.add_argument("--max-hole-gain", type=float, default=1.0)
    ap.add_argument("--max-view-drop", type=float, default=2.0)
    ap.add_argument("--min-baseline", type=float, default=0.0, help="Baslangic modeli bundan kotuyse hicbir temizligi kabul etme (olculdu: yanlis eslesen model ~9-11 dB)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()

    xf = json.loads(a.xform.read_text(encoding="utf-8")).get("transform") if a.xform else None
    views = load_views(a.data, a.views, a.long_side, a.masks, a.poses)
    if a.cmd == "eval":
        rep = evaluate(load_splat(a.ply[0], xf), views, a.preview)
    else:
        if len(a.ply) != 2:
            raise SystemExit("gate: once ve sonra .ply gerekli")
        before = evaluate(load_splat(a.ply[0]), views)
        after = evaluate(load_splat(a.ply[1], xf), views, a.preview)
        rep = gate_decision(before, after, a.max_psnr_drop, a.max_hole_gain, a.max_view_drop, a.min_baseline)
        if a.out is not None:
            src = a.ply[1] if rep["accepted"] else a.ply[0]
            if src.resolve() != a.out.resolve():
                shutil.copy2(src, a.out)
            rep["chosen"] = str(src)
        print(f"[kapi] {'KABUL' if rep['accepted'] else 'GERI ALINDI'}: {rep['reason']} | "
              f"{before['psnr_db']} -> {after['psnr_db']} dB | delik %{before['hole_pct']} -> %{after['hole_pct']}")
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if a.report is not None:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
