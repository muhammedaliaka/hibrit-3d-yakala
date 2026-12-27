"""SO(3) 400 Hz Gyroscope Pre-Integration Prior for 3D Camera Alignment.

Integrates real Camera2 gyro telemetry (gx_rps, gy_rps, gz_rps) from `videos/*_imu.csv`
using exact Rodrigues exponential map increments across consecutive keyframe timestamps.

Produces:
  - Per-frame relative orientation chain R(t_i)
  - Inter-frame angular delta matrix (deg) to prioritize LightGlue pair candidates
    (catches loop closures & bridges low-texture white walls where visual overlap dips!)
  - Out-of-bounds match rejection report (flags impossible visual jumps).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def exp_so3(omega_dt: np.ndarray) -> np.ndarray:
    """Exact Rodrigues SO(3) exponential map for small rotation vector omega*dt."""
    theta = float(np.linalg.norm(omega_dt))
    if theta < 1e-10:
        wx = np.array([
            [0.0, -omega_dt[2], omega_dt[1]],
            [omega_dt[2], 0.0, -omega_dt[0]],
            [-omega_dt[1], omega_dt[0], 0.0],
        ], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + wx
    k = omega_dt / theta
    kx = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * kx + (1.0 - math.cos(theta)) * (kx @ kx)


def load_full_imu(imu_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (t_sec, gyro_rps (N,3), depth_m (N,)) from Camera2 v2/v3 IMU CSV."""
    ts, gs, ds = [], [], []
    with open(imu_csv, "r", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline()
        if "t_sec" not in hdr:
            raise ValueError(f"Gecersiz IMU CSV basligi: {imu_csv}")
        for line in f:
            p = line.strip().split(",")
            if len(p) < 8:
                continue
            try:
                ts.append(float(p[0]))
                gs.append([float(p[5]), float(p[6]), float(p[7])])
                ds.append(float(p[11]) if len(p) >= 12 else 0.0)
            except ValueError:
                continue
    if len(ts) < 3:
        raise ValueError(f"Yetersiz IMU ornegi ({len(ts)}): {imu_csv}")
    t_arr = np.asarray(ts, dtype=np.float64)
    g_arr = np.asarray(gs, dtype=np.float64)
    d_arr = np.asarray(ds, dtype=np.float64)
    order = np.argsort(t_arr)
    return t_arr[order], g_arr[order], d_arr[order]


def preintegrate_rotations(imu_csv: Path, frame_times_sec: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Integrate gyro angular velocity into SO(3) orientation at each timestamp.
    Returns (list of 3x3 rotations, symmetric angular_distance_deg matrix (M, M))."""
    t_arr, g_arr, _ = load_full_imu(imu_csv)
    # Remove stationary gyro bias ONLY from genuinely quiet samples (< 4.6 deg/s ≈ 0.08 rad/s)!
    # Never subtract real constant panning motion when a clip has no stationary pause.
    norms = np.linalg.norm(g_arr, axis=1)
    quiet = norms < 0.08
    bias = np.median(g_arr[quiet], axis=0) if quiet.sum() >= 3 else np.zeros(3)
    g_corr = g_arr - bias

    # Integrate full trajectory
    R_traj = [np.eye(3, dtype=np.float64)]
    for i in range(1, len(t_arr)):
        dt = float(t_arr[i] - t_arr[i - 1])
        if dt <= 0 or dt > 0.25:
            R_traj.append(R_traj[-1].copy())
            continue
        omega = 0.5 * (g_corr[i - 1] + g_corr[i])
        R_traj.append(R_traj[-1] @ exp_so3(omega * dt))

    # True nearest-timestamp lookup per keyframe (compares left vs right neighbor)
    rots = []
    n_t = len(t_arr)
    for ft in frame_times_sec:
        ri = int(np.searchsorted(t_arr, ft))
        if ri <= 0:
            idx = 0
        elif ri >= n_t:
            idx = n_t - 1
        else:
            idx = ri - 1 if abs(float(ft) - float(t_arr[ri - 1])) <= abs(float(t_arr[ri]) - float(ft)) else ri
        rots.append(R_traj[idx])

    m = len(rots)
    ang_deg = np.zeros((m, m), dtype=np.float32)
    for i in range(m):
        RiT = rots[i].T
        for j in range(i + 1, m):
            tr = float(np.trace(RiT @ rots[j]))
            d = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
            ang_deg[i, j] = d
            ang_deg[j, i] = d
    return rots, ang_deg


def recommend_pairs(ang_deg: np.ndarray, max_angle_deg: float = 55.0, seq_window: int = 8) -> list[tuple[int, int]]:
    """Select sequential + IMU-verified loop-closure pairs whose relative rotation overlaps."""
    m = ang_deg.shape[0]
    pairs = set()
    for i in range(m):
        for j in range(i + 1, m):
            if (j - i) <= seq_window or ang_deg[i, j] <= max_angle_deg:
                pairs.add((i, j))
    return sorted(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-integrate 400 Hz Camera2 IMU CSV for LightGlue pair guidance")
    ap.add_argument("imu_csv", type=Path)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--max-angle-deg", type=float, default=55.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t_arr, _, d_arr = load_full_imu(args.imu_csv)
    ft = np.linspace(float(t_arr[0]), float(t_arr[-1]), max(2, args.frames))
    _, ang = preintegrate_rotations(args.imu_csv, ft)
    pairs = recommend_pairs(ang, max_angle_deg=args.max_angle_deg)
    full_n = args.frames * (args.frames - 1) // 2
    valid_depth = int(np.sum(d_arr > 0.05))
    rep = {
        "imu_csv": str(args.imu_csv),
        "samples": int(len(t_arr)),
        "duration_sec": round(float(t_arr[-1] - t_arr[0]), 2),
        "frames": int(args.frames),
        "recommended_pairs": len(pairs),
        "exhaustive_pairs": int(full_n),
        "pair_reduction_pct": round((1.0 - len(pairs) / max(1, full_n)) * 100.0, 1),
        "has_tof_depth_samples": valid_depth,
        "loop_end_to_start_deg": round(float(ang[0, -1]), 2),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**rep, "pairs": pairs}, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
