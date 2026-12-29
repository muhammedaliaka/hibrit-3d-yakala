"""Honest Uncaptured Opening / Portal Label Generator (NO Fake Museum Hallucination).

Reads `visual_gap_cards/gap_cards_report.json` and `sparse/0` camera poses to produce
`unseen_portals.json` — explicitly marking uncaptured dark doorways / voids as
"Taranmamis Alan — Fotografla Desteklenmedi" (`authentic: false`) instead of inventing
fake walls or historical artifacts.

With `--glb` each area is also located on the mesh by shooting rays through its photo cell. A position is
written (`placed: true`, `anchor_mesh`) only when the camera set provably belongs to that mesh and the rays
agree on one surface. Otherwise the area is listed without a position; no distance is ever guessed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from floorplan_svg import UNSEEN_LABEL_TR, read_glb_verts_and_colors  # noqa: E402
from museum_curator import _pinhole_params, recover_mesh_frame  # noqa: E402


def _find_sparse(recon_dir: Path) -> Path | None:
    for c in (recon_dir / "sparse" / "0", recon_dir / "sparse", recon_dir):
        if (c / "cameras.bin").is_file() or (c / "cameras.txt").is_file():
            return c
    return None


def _locate_cell_on_mesh(card: dict, frame: dict, max_dist_m: float = 8.0) -> list[float] | None:
    """Mesh position of a photo's 3x3 grid cell, or None when the rays miss or disagree."""
    pose = frame["poses"].get(str(card.get("image_name") or ""))
    try:
        row, col = int(card["grid_row"]), int(card["grid_col"])
    except (KeyError, TypeError, ValueError):
        return None
    if pose is None or not (0 <= row < 3 and 0 <= col < 3):
        return None
    M, cam = pose
    fx, fy, cx, cy = _pinhole_params(cam)
    R_cw, t_cw = M[:, :3], M[:, 3]
    to_mesh, s, shift = frame["R"], frame["s"], np.array([0.0, frame["floor_y"], 0.0])
    origin = s * (to_mesh @ (-R_cw.T @ t_cw)) - shift
    steps = np.arange(0.35, max_dist_m, 0.04)
    dists = []
    hits = []
    for dv in (0.3, 0.5, 0.7):
        for du in (0.3, 0.5, 0.7):
            u, v = (col + du) / 3.0 * cam.width, (row + dv) / 3.0 * cam.height
            ray = to_mesh @ (R_cw.T @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0]))
            path = origin + steps[:, None] * (ray / np.linalg.norm(ray))
            on = np.flatnonzero(frame["field"].hits(path))
            if len(on):
                dists.append(steps[on[0]])
                hits.append(path[on[0]])
    if len(dists) < 6 or float(np.ptp(np.percentile(dists, [20, 80]))) > 0.5:
        return None
    mid = int(np.argsort(dists)[len(dists) // 2])
    return [round(float(x), 3) for x in hits[mid]]


def build_unseen_portals(
    recon_dir: Path,
    mode: str = "honest_label",
    out_path: Path | None = None,
    glb_path: Path | None = None,
    sparse_dir: Path | None = None,
    floor_to_ceiling_m: float = 0.0,
) -> dict[str, Any]:
    """Emit structured honest portal annotations for uncaptured openings/dark voids."""
    gap_p = recon_dir / "visual_gap_cards" / "gap_cards_report.json"
    gap_rep = json.loads(gap_p.read_text(encoding="utf-8")) if gap_p.is_file() else {}
    cards = gap_rep.get("cards") or []

    frame = None
    if cards and glb_path is not None and Path(glb_path).is_file():
        verts, _ = read_glb_verts_and_colors(Path(glb_path))
        frame = recover_mesh_frame(verts, sparse_dir or _find_sparse(recon_dir), floor_to_ceiling_m or 2.70)

    portals = []
    for c in cards:
        anchor = _locate_cell_on_mesh(c, frame) if frame is not None and frame["proven"] else None
        is_dark = float(c.get("cell_luma") or 128.0) < 48.0
        portals.append(
            {
                "id": f"unseen_{c.get('rank', len(portals) + 1)}",
                "photo_number": c.get("photo_number"),
                "region_tr": c.get("region_tr"),
                "kind": "dark_opening" if is_dark else "low_coverage_zone",
                "placed": anchor is not None,
                "anchor_mesh": anchor,
                "authentic": False,
                "mode": mode,
                "label_tr": UNSEEN_LABEL_TR,
                "instruction_tr": c.get("instruction_tr"),
            }
        )

    out = {
        "schema": "hibrit-unseen-portals-v2",
        "mode": mode,
        "heritage_safe": mode != "optional_inpaint",
        "count": len(portals),
        "placed": sum(1 for p in portals if p["placed"]),
        "mesh_frame": None if frame is None else {"proven": frame["proven"], "support": frame["support"]},
        "portals": portals,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build honest unseen-portal annotations (no fake walls!)")
    ap.add_argument("--recon-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["none", "honest_label", "optional_inpaint"], default="honest_label")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--glb", type=Path, default=None, help="ODA_TSDF_MESH.glb: alanlari mesh uzerinde konumlandirmak icin")
    ap.add_argument("--sparse", type=Path, default=None, help="Mesh'in uretildigi COLMAP sparse klasoru")
    ap.add_argument("--floor-to-ceiling-m", type=float, default=0.0, help="tsdf_mesh.py'ye verilen yukseklik (0 = 2.70)")
    args = ap.parse_args()
    out_p = args.out or (args.recon_dir / "unseen_portals.json")
    rep = build_unseen_portals(
        args.recon_dir, args.mode, out_p, glb_path=args.glb, sparse_dir=args.sparse, floor_to_ceiling_m=args.floor_to_ceiling_m
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
