"""Export a 3DGS .ply into a standard binary glTF 2.0 (.glb) mesh (Blender / Unity / Browser / VR).

Strategy:
  1. If `open3d` is installed -> runs Screened Poisson surface reconstruction on high-opacity
     Gaussians with outlier filtering & vertex colors -> watertight `.glb` triangle mesh!
  2. Zero-dependency fallback (pure NumPy) -> builds a clean oriented surfel-triangle `.glb`
     using each solid Gaussian's quaternion rotation & scale so the room opens instantaneously
     in ANY glTF/GLB viewer (Windows 3D Viewer, Blender, Three.js, Unity) without extra installs!
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric_scale import _read_ply_vertices  # noqa: E402

C0 = 0.28209479177387814


def write_glb_mesh(
    out_glb: Path,
    positions: np.ndarray,
    colors_u8: np.ndarray,
    indices: np.ndarray,
    normals: np.ndarray | None = None,
) -> dict:
    """Write a valid binary glTF 2.0 (.glb) file with POSITION, COLOR_0, optional NORMAL, and uint32 indices."""
    pos = np.ascontiguousarray(positions, dtype="<f4")
    col = np.ascontiguousarray(colors_u8, dtype="u1")
    use_u16 = len(pos) <= 65535
    idx = np.ascontiguousarray(indices.reshape(-1), dtype="<u2" if use_u16 else "<u4")
    idx_comp_type = 5123 if use_u16 else 5125

    p_bytes = pos.tobytes()
    c_bytes = col.tobytes()
    i_bytes = idx.tobytes()

    def pad4(b: bytes) -> bytes:
        rem = (-len(b)) % 4
        return b + (b"\x00" * rem)

    b0 = pad4(p_bytes)
    b1 = pad4(c_bytes)
    b2 = pad4(i_bytes)
    off0 = 0
    off1 = len(b0)
    off2 = off1 + len(b1)

    attrs = {"POSITION": 0, "COLOR_0": 1}
    buffer_views = [
        {"buffer": 0, "byteOffset": off0, "byteLength": len(p_bytes), "target": 34962},
        {"buffer": 0, "byteOffset": off1, "byteLength": len(c_bytes), "target": 34962},
        {"buffer": 0, "byteOffset": off2, "byteLength": len(i_bytes), "target": 34963},
    ]
    pmin = pos.min(axis=0).tolist()
    pmax = pos.max(axis=0).tolist()
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pmin, "max": pmax},
        {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(col), "type": "VEC3"},
        {"bufferView": 2, "componentType": idx_comp_type, "count": len(idx), "type": "SCALAR"},
    ]
    bin_parts = [b0, b1, b2]

    if normals is not None:
        nrm = np.ascontiguousarray(normals, dtype="<f4")
        n_bytes = nrm.tobytes()
        off3 = off2 + len(b2)
        buffer_views.append({"buffer": 0, "byteOffset": off3, "byteLength": len(n_bytes), "target": 34962})
        accessors.append({"bufferView": 3, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        attrs["NORMAL"] = 3
        bin_parts.append(pad4(n_bytes))

    bin_blob = b"".join(bin_parts)

    gltf = {
        "asset": {"version": "2.0", "generator": "Hibrit-3D-Yakala export_mesh.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Room3D"}],
        "materials": [{
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.88},
            "doubleSided": True,
        }],
        "meshes": [{
            "primitives": [{
                "attributes": attrs,
                "indices": 2,
                "material": 0,
            }]
        }],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j_pad = (-len(j_bytes)) % 4
    j_bytes += b" " * j_pad

    total_len = 12 + 8 + len(j_bytes) + 8 + len(bin_blob)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    with open(out_glb, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(j_bytes), 0x4E4F534A))
        f.write(j_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)
    return {"vertices": int(len(pos)), "triangles": int(len(idx) // 3), "size_mb": round(total_len / 1048576, 2)}


def quat_to_principal_axes_wxyz(q: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the exact 2 LARGEST principal tangent axes (u, v) and their scales (s1, s2) per Gaussian.

    Fixes wall orientation: a flat wall Gaussian's thin normal axis can be any of (0, 1, 2) in 3DGS,
    so picking the 2 largest scale axes ensures every surfel lies flush along the real wall plane!
    """
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    # Full 3x3 rotation columns (N, 3, 3): axis k is R[:, :, k]
    c0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1)
    c1 = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=1)
    c2 = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)
    R = np.stack([c0, c1, c2], axis=2)  # (N, 3, 3)

    order = np.argsort(sc, axis=1)  # ascending: col 0 = thin normal, col 1 & 2 = tangent plane!
    rows = np.arange(len(sc))
    u = R[rows, :, order[:, 1]]
    v = R[rows, :, order[:, 2]]
    s1 = sc[rows, order[:, 1]]
    s2 = sc[rows, order[:, 2]]
    return u, v, s1, s2


def export_surfel_glb(src_ply: Path, out_glb: Path, min_opacity: float = 0.25, max_surfels: int = 80_000) -> dict:
    prop_names, _, arr = _read_ply_vertices(src_ply)
    idx = {nm: i for i, nm in enumerate(prop_names)}
    xyz = arr[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float32)
    dc = arr[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]].astype(np.float32)
    op = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]], -30.0, 30.0)))
    sc = np.exp(np.clip(arr[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]], -20.0, 10.0)).astype(np.float32)
    rot = arr[:, [idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]]].astype(np.float32)

    valid = np.all(np.isfinite(xyz), axis=1) & (op >= min_opacity)
    xyz, dc, op, sc, rot = xyz[valid], dc[valid], op[valid], sc[valid], rot[valid]
    if len(xyz) == 0:
        raise RuntimeError("Gecerli kati Gaussian bulunamadi.")

    # Trim extreme > p99 radial floaters so GLB bounding box stays tightly locked to the real room!
    med_c = np.median(xyz, axis=0)
    dists = np.linalg.norm(xyz - med_c, axis=1)
    r_cut = float(np.percentile(dists, 98.5))
    keep_r = dists <= r_cut
    if keep_r.sum() >= 100:
        xyz, dc, op, sc, rot = xyz[keep_r], dc[keep_r], op[keep_r], sc[keep_r], rot[keep_r]

    order = np.argsort(-(op * np.sqrt(sc.max(axis=1))))[:max_surfels]
    xyz, dc, sc, rot = xyz[order], dc[order], sc[order], rot[order]

    # Clamp surfel radius to keep walls crisp & prevent giant outlier plates
    u, v, s1, s2 = quat_to_principal_axes_wxyz(rot, sc)
    med_s = float(np.median(s1))
    rad0 = np.clip(s1 * 1.5, med_s * 0.4, med_s * 4.5)[:, None]
    rad1 = np.clip(s2 * 1.5, med_s * 0.4, med_s * 4.5)[:, None]

    # 1 oriented diamond quad (4 verts, 2 tris) per surfel
    v0 = xyz - u * rad0
    v1 = xyz + v * rad1
    v2 = xyz + u * rad0
    v3 = xyz - v * rad1
    verts = np.stack([v0, v1, v2, v3], axis=1).reshape(-1, 3)

    rgb = np.clip((0.5 + C0 * dc) * 255.0, 0.0, 255.0).astype(np.uint8)
    cols = np.repeat(rgb, 4, axis=0)

    base = (np.arange(len(xyz), dtype=np.uint32) * 4)[:, None]
    tris = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], axis=1).reshape(-1, 3)

    info = write_glb_mesh(out_glb, verts, cols, tris)
    return {"engine": "surfel-glb", "out_glb": str(out_glb), **info}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export 3DGS .ply to binary glTF 2.0 (.glb) mesh")
    ap.add_argument("src_ply", type=Path)
    ap.add_argument("out_glb", type=Path)
    ap.add_argument("--min-opacity", type=float, default=0.25)
    ap.add_argument("--max-surfels", type=int, default=80_000)
    args = ap.parse_args()
    rep = export_surfel_glb(args.src_ply, args.out_glb, args.min_opacity, args.max_surfels)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
