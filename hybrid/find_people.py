"""Hands, feet, clothes and visitors in the photos: find *candidates*, let the 3D model decide.

A detector alone is not trusted: on the real corridor it also marks a hanging coat and a waste bin. So:
  1. `find_candidates` (Grounding DINO boxes + SAM outlines, both Apache-2.0) marks everything that looks like a person part.
  2. train_3dgs.py --mask-candidates hides them at first, and after a short while asks the model, which has only seen
     that spot in the *other* photos: can you draw what this photo shows here?
       yes -> it is a real object (coat, statue, portrait): shown again
       no  -> it was there in this photo only (hand, foot, visitor): stays hidden
       cannot know, because the mark covers the same spot in the other photos too -> a fixed object: shown again
Marks whose details stay at one 3D place in three photos (`FixedDetails`) are real objects from the start and are
not even candidates. Measured on the corridor: waste bin 31-62 such details, slippers 9-25, hands and feet 0-3.

Output: <out>/labels/<stem>.png (0 = nothing, 1..n = candidate id), <out>/keep/<stem>.png (255 = safe to use),
<out>/candidates.json, <out>/preview.jpg
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import cv2
import numpy as np

from mask_occluders import is_real_surface, load_point_positions

PROMPT = "a hand. a finger. an arm. a foot. a sock. a leg. trousers. a person."


class FixedDetails:
    """Counts picture details that three photos place at the same 3D point: an object does that, a moving hand cannot."""

    def __init__(self, img_dir: Path, sparse_dir: Path | None, long_side: int = 1200, n_neighbours: int = 8):
        self.dir, self.side, self.nn, self.cams, self.feats, self.gpu = Path(img_dir), long_side, n_neighbours, {}, {}, None
        try:
            import torch

            self.gpu = torch if torch.cuda.is_available() else None
        except ImportError:
            pass
        if sparse_dir is None or not Path(sparse_dir).is_dir():
            return
        import pycolmap as pc

        rec = pc.Reconstruction(str(sparse_dir))
        for i in rec.reg_image_ids():
            im = rec.image(i)
            cam = rec.camera(im.camera_id)
            if "PINHOLE" not in str(cam.model).upper():
                self.cams = {}
                return
            M = (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
            self.cams[im.name] = (np.array(cam.calibration_matrix()), cam.width, np.asarray(M), {p.point3D_id for p in im.points2D if p.has_point3D()})
        self.sift = cv2.SIFT_create(nfeatures=10000, contrastThreshold=0.008, edgeThreshold=20)

    def _feat(self, name: str):
        if name not in self.feats:
            K, cw, _, _ = self.cams[name]
            g = cv2.imread(str(self.dir / name), cv2.IMREAD_GRAYSCALE)
            p, d, K = np.zeros((0, 2)), np.zeros((0, 128), np.float32), K.copy()
            if g is not None:
                f = min(1.0, self.side / max(g.shape))
                g = cv2.createCLAHE(3, (8, 8)).apply(cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
                K[:2] *= g.shape[1] / cw
                kp, dd = self.sift.detectAndCompute(g, None)
                if dd is not None:
                    p, d = np.array([k.pt for k in kp]), np.sqrt(dd / np.maximum(dd.sum(1, keepdims=True), 1e-6)).astype(np.float32)
            self.feats[name] = (p, d, K)
        return self.feats[name]

    def _best(self, a: np.ndarray, b: np.ndarray, line: np.ndarray | None = None, pb: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Most similar row of b for every row of a (at most 2 px from `line`): index, similarity."""
        hp = None if line is None else np.c_[pb, np.ones(len(pb))].astype(np.float32)
        if self.gpu is None:
            sim = a @ b.T
            if hp is not None:
                sim[np.abs(line.astype(np.float32) @ hp.T) > 2.0] = -1
            j = sim.argmax(1)
            return j, sim[np.arange(len(a)), j]
        up = lambda x: self.gpu.from_numpy(np.ascontiguousarray(x)).float().cuda()  # noqa: E731
        sim = up(a) @ up(b).T
        if hp is not None:
            sim[(up(line) @ up(hp).T).abs() > 2.0] = -1
        v, j = sim.max(1)
        return j.cpu().numpy(), v.cpu().numpy()

    def count(self, name: str, mask: np.ndarray) -> int:
        """`mask`: bool outline at this class' picture size."""
        if name not in self.cams:
            return 0
        p, d, K = self._feat(name)
        _, _, M, seen = self.cams[name]
        if len(p) == 0:
            return 0
        inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))  # a detail on the outline may belong to the wall behind
        inside = np.flatnonzero(inner[np.clip(p[:, 1].astype(int), 0, mask.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, mask.shape[1] - 1)])
        if len(inside) < 6:
            return 0
        inside = inside[:: max(1, len(inside) // 700)]
        P, D = p[inside], d[inside]
        ray = np.c_[(P - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]], np.ones(len(P))]
        depth = []
        for other in sorted((n for n in self.cams if n != name), key=lambda n: -len(self.cams[n][3] & seen))[: self.nn]:
            p2, d2, K2 = self._feat(other)
            M2 = self.cams[other][2]
            R = M2[:, :3] @ M[:, :3].T
            t = M2[:, 3] - R @ M[:, 3]
            if len(p2) < 2 or np.linalg.norm(t) < 1e-6:
                continue
            E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
            line = ray @ E.T @ np.linalg.inv(K2)
            line /= np.linalg.norm(line[:, :2], axis=1, keepdims=True) + 1e-12
            j, score = self._best(D, d2, line, p2)  # the match must lie on the line the camera positions allow
            ok = score > 0.86
            if ok.any():
                ok[ok] = self._best(d2[j[ok]], d)[0] == inside[ok]  # and the match must choose this detail back
            x2 = np.c_[(p2[j] - K2[[0, 1], [2, 2]]) / K2[[0, 1], [0, 1]], np.ones(len(P))]
            A, B = np.cross(x2, ray @ R.T), -np.cross(x2, np.tile(t, (len(P), 1)))
            z = (A * B).sum(1) / np.maximum((A * A).sum(1), 1e-12)
            depth.append(np.where(ok & (z > 0), np.log(np.maximum(z, 1e-9)), np.nan))
        if len(depth) < 2:
            return 0
        Z = np.stack(depth, 1)
        near = np.abs(Z[:, :, None] - Z[:, None, :]) < 0.08  # two other photos agree on the distance within 8%
        return int((near.sum(2).max(1) >= 2).sum())


class PersonFinder:
    def __init__(self, device: str = "cuda", score: float = 0.22):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor

        self.torch, self.dev, self.score = torch, device, score
        self.gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
        self.gm = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").to(device).eval()
        self.sp = SamProcessor.from_pretrained("facebook/sam-vit-base")
        self.sm = SamModel.from_pretrained("facebook/sam-vit-base").to(device).eval()
        self.post = self.gp.post_process_grounded_object_detection
        self.kw = "threshold" if "threshold" in inspect.signature(self.post).parameters else "box_threshold"

    def _boxes(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        from PIL import Image

        x = self.gp(images=Image.fromarray(rgb), text=PROMPT, return_tensors="pt").to(self.dev)
        r = self.post(self.gm(**x), x.input_ids, **{self.kw: self.score}, text_threshold=0.2, target_sizes=[rgb.shape[:2]])[0]
        return r["boxes"].cpu().numpy().reshape(-1, 4), r["scores"].cpu().numpy(), list(r["text_labels"] if "text_labels" in r else r["labels"])

    def __call__(self, bgr: np.ndarray) -> list[tuple[np.ndarray, float, str]]:
        """[(HxW bool outline, score, label)] for one photo; the lower half is searched a second time, enlarged."""
        from PIL import Image

        rgb = bgr[:, :, ::-1].copy()
        h, w = rgb.shape[:2]
        with self.torch.no_grad():
            b, s, lab = self._boxes(rgb)
            y0 = h // 2
            b2, s2, lab2 = self._boxes(rgb[y0:].copy())
            b, s, lab = np.r_[b, b2 + [0, y0, 0, y0]], np.r_[s, s2], lab + lab2
            if len(b) == 0:
                return []
            pil = Image.fromarray(rgb)
            y = self.sp(pil, input_boxes=[b.tolist()], return_tensors="pt").to(self.dev)
            o = self.sm(**y)
            ms = self.sp.image_processor.post_process_masks(o.pred_masks.cpu(), y["original_sizes"].cpu(), y["reshaped_input_sizes"].cpu())[0].numpy()
            best = o.iou_scores[0].argmax(1).cpu().numpy()
        return [(ms[j][best[j]].astype(bool), float(s[j]), lab[j]) for j in range(len(b))]


def label_map(shape: tuple[int, int], found: list[tuple[np.ndarray, float, str]], pts: np.ndarray | None, min_area: float = 0.0008, max_area: float = 0.45, fixed=None, min_fixed: int = 4) -> tuple[np.ndarray, list[dict]]:
    """Merge outlines into one id map. Duplicates, giants, specks and spots holding 3D points are dropped."""
    lab, info, kept = np.zeros(shape, np.uint8), [], []
    grow = np.ones((max(3, shape[1] // 120) | 1,) * 2, np.uint8)  # SAM outlines end a little inside the blurry edge of a finger
    for m, s, name in sorted(found, key=lambda f: -f[1]):
        area = float(m.mean())
        if not min_area <= area <= max_area or is_real_surface(m.astype(np.uint8), pts):
            continue
        if area > 0.12 and s < 0.30:  # a plain carpet scored 0.23-0.27 as "trousers" in 8 photos, real big arms 0.32-0.34
            continue
        if any((m & k).sum() > 0.7 * (m | k).sum() for k, _, _ in kept):
            continue
        kept.append((m, s, name))
    if kept:
        # The photographer's own hand or foot always enters from the picture edge. A mark in the middle must be a visitor,
        # and those score high; the weak ones there were door handles and slippers.
        union = np.any([k[0] for k in kept], axis=0).astype(np.uint8)
        n, comp = cv2.connectedComponents(cv2.dilate(union, grow))
        e = max(4, max(shape) // 150)
        good = np.zeros(n, bool)
        good[np.unique(np.concatenate([comp[:e].ravel(), comp[-e:].ravel(), comp[:, :e].ravel(), comp[:, -e:].ravel()]))] = True
        for m, s, _ in kept:
            if s >= 0.4:
                good[np.unique(comp[m])] = True
        kept = [k for k in kept if good[comp[k[0]]].any()]
    if fixed is not None:  # the expensive question, asked once per spot
        kept = [k for k in kept if fixed(k[0]) < min_fixed]
    for m, s, name in sorted(kept, key=lambda k: -k[0].sum())[:250]:  # small ones on top of large ones
        i = len(info) + 1
        lab[cv2.dilate(m.astype(np.uint8), grow) > 0] = i
        info.append({"id": i, "label": name, "score": round(s, 2), "area_pct": round(100 * float(m.mean()), 2)})
    return lab, info


def judge(err: np.ndarray, alpha: np.ndarray, lab: np.ndarray, keep: np.ndarray, rel: float = 2.0, floor: float = 0.06) -> dict[int, dict]:
    """Decide every candidate of one photo. `err`: |model - photo| per pixel, from a model that never saw these spots here.

    hide = the other photos show something else there, or never saw the spot at all (then nothing may be invented).
    """
    ref = float(np.median(err[keep])) if keep.any() else 0.0
    out = {}
    for i in np.unique(lab[lab > 0]):
        m = lab == i
        e, a = float(err[m].mean()), float(alpha[m].mean())
        out[int(i)] = {"err": round(e, 4), "photo_err": round(ref, 4), "seen": round(a, 2), "hide": bool(e > max(floor, rel * ref) or a < 0.5)}
    return out


def other_photos(i: int, m: np.ndarray, depths: list, Ks: np.ndarray, w2cs: np.ndarray, labs: list) -> tuple[int, int]:
    """How many other photos see the spot under mark `m` of photo i: (without a mark there, with a mark there).

    `labs[j]` is a label map or None (no marks), all at the size of `depths[j]`.
    """
    ys, xs = np.nonzero(m)
    pick = np.linspace(0, len(ys) - 1, min(400, len(ys))).astype(int)
    ys, xs = ys[pick], xs[pick]
    z = depths[i][ys, xs]
    world = (np.linalg.inv(Ks[i]) @ np.stack([(xs + 0.5) * z, (ys + 0.5) * z, z]) - w2cs[i][:3, 3:4]).T @ w2cs[i][:3, :3]
    free = marked = 0
    for j, dj in enumerate(depths):
        if j == i:
            continue
        cam = world @ w2cs[j][:3, :3].T + w2cs[j][:3, 3]
        uv = cam @ Ks[j].T
        zc = np.maximum(cam[:, 2], 1e-6)
        u, v = np.floor(uv[:, 0] / zc).astype(np.int64), np.floor(uv[:, 1] / zc).astype(np.int64)
        ok = (cam[:, 2] > 0.05) & (u >= 0) & (u < dj.shape[1]) & (v >= 0) & (v < dj.shape[0])
        ok[ok] = np.abs(dj[v[ok], u[ok]] - cam[ok, 2]) < 0.1 * cam[ok, 2]  # something else in front: this photo does not see it
        if ok.sum() < 0.5 * len(z):
            continue
        covered = 0.0 if labs[j] is None else float((labs[j][v[ok], u[ok]] > 0).mean())
        free, marked = free + (covered < 0.5), marked + (covered >= 0.5)
    return free, marked


def find_candidates(img_dir: Path, out_dir: Path, sparse_dir: Path | None = None, max_side: int = 1200, finder=None, base_masks: Path | None = None) -> dict:
    paths = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for d in ("labels", "keep"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    pts = load_point_positions(sparse_dir)
    fixed = FixedDetails(img_dir, sparse_dir, max_side)
    finder = finder or PersonFinder()
    photos, tiles = {}, []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        f = min(1.0, max_side / max(im.shape[:2]))
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
        lab, info = label_map(im.shape[:2], finder(im), pts.get(p.name), fixed=(lambda m, n=p.name: fixed.count(n, m)) if fixed.cams else None)
        cv2.imwrite(str(out_dir / "labels" / f"{p.stem}.png"), lab)
        keep = lab == 0
        base = cv2.imread(str(Path(base_masks) / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE) if base_masks is not None else None
        if base is not None:
            keep &= cv2.resize(base, keep.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
        cv2.imwrite(str(out_dir / "keep" / f"{p.stem}.png"), keep.astype(np.uint8) * 255)
        if info:
            photos[p.name] = info
            vis = im.copy()
            vis[lab > 0] = (vis[lab > 0] * 0.4 + np.array([0, 140, 255]) * 0.6).astype(np.uint8)
            vis = cv2.resize(vis, (max(1, round(180 * im.shape[1] / im.shape[0])), 180))
            tiles.append(cv2.copyMakeBorder(cv2.putText(vis, p.stem[-6:], (4, 16), 0, 0.45, (0, 0, 255), 1), 0, 0, 0, max(0, 240 - vis.shape[1]), cv2.BORDER_CONSTANT)[:, :240])
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
        cv2.imwrite(str(out_dir / "preview.jpg"), np.vstack([np.hstack(tiles[i : i + 8]) for i in range(0, len(tiles), 8)]))
    rep = {"photos_checked": len(paths), "photos_with_candidates": len(photos), "candidates": sum(len(v) for v in photos.values()), "photos": photos}
    (out_dir / "candidates.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="El, ayak ve ziyaretci adaylarini isaretler; son karari egitim verir (--mask-candidates)")
    ap.add_argument("img_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--sparse", type=Path, default=None)
    ap.add_argument("--max-side", type=int, default=1200)
    ap.add_argument("--base-masks", type=Path, default=None, help="Kesin maskeler (mask_occluders.py); keep klasorune de islenir")
    a = ap.parse_args()
    rep = find_candidates(a.img_dir, a.out_dir, a.sparse, a.max_side, base_masks=a.base_masks)
    print(json.dumps({k: v for k, v in rep.items() if k != "photos"}, indent=2))


if __name__ == "__main__":
    main()
