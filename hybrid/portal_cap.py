"""Honest Uncaptured Opening / Portal Label Generator (NO Fake Museum Hallucination).

Reads `visual_gap_cards/gap_cards_report.json` and `sparse/0` camera poses to produce
`unseen_portals.json` — explicitly marking uncaptured dark doorways / voids as
"Taranmamis Alan — Fotografla Desteklenmedi" (`authentic: false`) instead of inventing
fake walls or historical artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _find_sparse(recon_dir: Path) -> Path | None:
    for c in (recon_dir / "sparse" / "0", recon_dir / "sparse", recon_dir):
        if (c / "cameras.bin").is_file() or (c / "cameras.txt").is_file():
            return c
    return None


def build_unseen_portals(
    recon_dir: Path,
    mode: str = "honest_label",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Emit structured honest portal annotations for uncaptured openings/dark voids."""
    gap_p = recon_dir / "visual_gap_cards" / "gap_cards_report.json"
    gap_rep = json.loads(gap_p.read_text(encoding="utf-8")) if gap_p.is_file() else {}
    cards = gap_rep.get("cards") or []

    cam_pos: dict[str, np.ndarray] = {}
    cam_fwd: dict[str, np.ndarray] = {}
    sp_dir = _find_sparse(recon_dir)
    if sp_dir is not None:
        try:
            import pycolmap as pc

            rec = pc.Reconstruction(str(sp_dir))
            for iid in rec.reg_image_ids():
                im = rec.image(iid)
                cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                M = cfw.matrix()
                R, t = M[:3, :3], M[:3, 3]
                cam_pos[im.name] = -R.T @ t
                cam_fwd[im.name] = R.T @ np.array([0.0, 0.0, 1.0])
        except Exception:
            pass

    portals = []
    for c in cards:
        nm = str(c.get("image_name") or "")
        p_vec = cam_pos.get(nm)
        f_vec = cam_fwd.get(nm)
        anchor = (p_vec + f_vec * 1.8).round(3).tolist() if (p_vec is not None and f_vec is not None) else None
        is_dark = float(c.get("cell_luma") or 128.0) < 48.0
        portals.append(
            {
                "id": f"unseen_{c.get('rank', len(portals) + 1)}",
                "photo_number": c.get("photo_number"),
                "region_tr": c.get("region_tr"),
                "kind": "dark_opening" if is_dark else "low_coverage_zone",
                "anchor_xyz_approx": anchor,
                "authentic": False,
                "mode": mode,
                "label_tr": "Taranmamış Alan — Fotoğrafla Desteklenmedi",
                "instruction_tr": c.get("instruction_tr"),
            }
        )

    out = {
        "schema": "hibrit-unseen-portals-v1",
        "mode": mode,
        "heritage_safe": mode != "optional_inpaint",
        "count": len(portals),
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
    args = ap.parse_args()
    out_p = args.out or (args.recon_dir / "unseen_portals.json")
    print(json.dumps(build_unseen_portals(args.recon_dir, args.mode, out_p), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
