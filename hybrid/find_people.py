"""Hands, feet, clothes and visitors in the photos: find *candidates*, let the 3D model decide.

A detector alone is not trusted: on the real corridor it also marks a hanging coat and a waste bin. So:
  1. `find_candidates` (Grounding DINO boxes + SAM outlines, both Apache-2.0) marks everything that looks like a person part.
  2. train_3dgs.py --mask-candidates hides them at first, and after a short while asks the model, which has only seen
     that spot in the *other* photos: can you draw what this photo shows here?
       yes -> it is a real object (coat, statue, portrait): shown again
       no  -> it was there in this photo only (hand, foot, visitor): stays hidden
Marks holding triangulated 3D points are real objects from the start and are not even candidates.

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
        return r["boxes"].cpu().numpy().reshape(-1, 4), r["scores"].cpu().numpy(), list(r.get("text_labels", r["labels"]))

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


def label_map(shape: tuple[int, int], found: list[tuple[np.ndarray, float, str]], pts: np.ndarray | None, min_area: float = 0.0008, max_area: float = 0.45) -> tuple[np.ndarray, list[dict]]:
    """Merge outlines into one id map. Duplicates, giants, specks and spots holding 3D points are dropped."""
    lab, info, kept = np.zeros(shape, np.uint8), [], []
    grow = np.ones((max(3, shape[1] // 120) | 1,) * 2, np.uint8)  # SAM outlines end a little inside the blurry edge of a finger
    for m, s, name in sorted(found, key=lambda f: -f[1]):
        area = float(m.mean())
        if not min_area <= area <= max_area or is_real_surface(m.astype(np.uint8), pts):
            continue
        if any((m & k).sum() > 0.7 * (m | k).sum() for k, _, _ in kept):
            continue
        kept.append((m, s, name))
    for m, s, name in sorted(kept, key=lambda k: -k[0].sum())[:250]:  # small ones on top of large ones
        i = len(info) + 1
        lab[cv2.dilate(m.astype(np.uint8), grow) > 0] = i
        info.append({"id": i, "label": name, "score": round(s, 2), "area_pct": round(100 * float(m.mean()), 2)})
    return lab, info


def judge(err: np.ndarray, alpha: np.ndarray, lab: np.ndarray, keep: np.ndarray, rel: float = 2.0, floor: float = 0.035) -> dict[int, dict]:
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


def find_candidates(img_dir: Path, out_dir: Path, sparse_dir: Path | None = None, max_side: int = 1200, finder=None) -> dict:
    paths = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for d in ("labels", "keep"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    pts = load_point_positions(sparse_dir)
    finder = finder or PersonFinder()
    photos, tiles = {}, []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        f = min(1.0, max_side / max(im.shape[:2]))
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
        lab, info = label_map(im.shape[:2], finder(im), pts.get(p.name))
        cv2.imwrite(str(out_dir / "labels" / f"{p.stem}.png"), lab)
        cv2.imwrite(str(out_dir / "keep" / f"{p.stem}.png"), np.where(lab > 0, 0, 255).astype(np.uint8))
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
    a = ap.parse_args()
    rep = find_candidates(a.img_dir, a.out_dir, a.sparse, a.max_side)
    print(json.dumps({k: v for k, v in rep.items() if k != "photos"}, indent=2))


if __name__ == "__main__":
    main()
