"""End-to-end local GPU 3D room reconstruction from a Native Camera2 MP4 session.

Steps:
1. Reads session_manifest.json (exact Camera2 focal length prior, e.g. f=863.2 px for 0.6x ultra-wide).
2. Uses FFmpeg (auto-handles rotation=-90!) + adaptive sharpness & parallax sampling to pick ~96 razor-sharp frames.
3. Extracts full-res GPU ALIKED keypoints and matches sequential + dense loop-closure pairs via LightGlue.
4. Verifies geometry with pycolmap 4.2.1 (verify_matches) and reconstructs with shared lens (OPENCV/SIMPLE_RADIAL).
5. Runs FUSED Stage-C robust pruning (>2.0 px outliers) + Cauchy Bundle Adjustment polish.
6. Exports COLMAP sparse/0, room_points.ply, and a self-contained WebGL 3D viewer (ODA_3D_ONIZLEME.html).
"""

from __future__ import annotations

import argparse
import html as _html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import torch
from lightglue import ALIKED, LightGlue


def detect_rotation_deg(video_path: Path) -> int:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream_tags=rotate:stream_side_data=rotation",
                "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        for line in out.splitlines():
            line = line.strip()
            if line:
                return int(round(float(line)))
    except Exception:
        pass
    return 0


def load_imu_csv(imu_path: Path | None) -> tuple[np.ndarray, np.ndarray, dict] | tuple[None, None, None]:
    """Load Camera2 v2.0 synchronized 400 Hz gyro telemetry CSV (t_sec, gyro_mag_dps)."""
    if imu_path is None or not imu_path.is_file():
        return None, None, None
    t_vals, g_vals = [], []
    with open(imu_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
        if "t_sec" not in header:
            return None, None, None
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            try:
                t_vals.append(float(parts[0]))
                g_vals.append(float(parts[4]))
            except ValueError:
                continue
    if len(t_vals) < 5:
        return None, None, None
    t_arr = np.asarray(t_vals, dtype=np.float64)
    g_arr = np.asarray(g_vals, dtype=np.float64)
    order = np.argsort(t_arr)
    t_arr, g_arr = t_arr[order], g_arr[order]
    stats = {
        "file": imu_path.name,
        "samples": int(len(t_arr)),
        "duration_sec": round(float(t_arr[-1] - t_arr[0]), 2),
        "median_dps": round(float(np.median(g_arr)), 1),
        "peak_dps": round(float(np.max(g_arr)), 1),
        "whip_pan_pct": round(float(np.mean(g_arr > 70.0) * 100.0), 1),
    }
    return t_arr, g_arr, stats


def extract_adaptive_keyframes(
    video_path: Path,
    out_dir: Path,
    target_frames: int = 96,
    max_side: int = 1600,
    imu_csv: Path | None = None,
) -> tuple[list[Path], dict | None, list[float]]:
    """Full-FPS streaming sharpness scan with optional 400 Hz IMU rolling-shutter penalty."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imu_t, imu_g, imu_stats = load_imu_csv(imu_csv)
    rot = detect_rotation_deg(video_path)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video acilamadi: {video_path}")

    n_buckets = min(target_frames, total)
    bucket_size = total / n_buckets
    imu_msg = f" + IMU ({imu_stats['samples']} ornek, med={imu_stats['median_dps']}°/s)" if imu_stats else ""
    print(f"[1/5] Tam {fps:.1f}fps akilli tarama: {total} kare -> {n_buckets} keskin tepe (rotation={rot}){imu_msg}...")

    best_score = [-1.0] * n_buckets
    best_sharp = [0.0] * n_buckets
    best_gyro = [0.0] * n_buckets
    best_frame_idx = [-1] * n_buckets
    best_img: list[np.ndarray | None] = [None] * n_buckets

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        b = min(n_buckets - 1, int(idx / bucket_size))
        h, w = frame.shape[:2]
        # Score sharpness on fast 640px proxy; resize to full max_side ONLY when beating the bucket peak!
        ps = min(1.0, 640.0 / max(h, w))
        proxy = cv2.resize(frame, (round(w * ps), round(h * ps)), interpolation=cv2.INTER_AREA) if ps < 1.0 else frame
        sh = float(cv2.Laplacian(cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        g_dps = 0.0
        eff_score = sh
        if imu_t is not None and imu_g is not None:
            t_sec = idx / max(fps, 1.0)
            g_dps = float(np.interp(t_sec, imu_t, imu_g))
            # Penalize rapid panning (>20 deg/s) to suppress rolling-shutter skew in 3D BA!
            eff_score = sh / (1.0 + max(0.0, g_dps - 20.0) / 25.0)
        if eff_score > best_score[b]:
            best_score[b] = eff_score
            best_sharp[b] = sh
            best_gyro[b] = g_dps
            best_frame_idx[b] = idx
            s = min(1.0, max_side / max(h, w))
            best_img[b] = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else frame.copy()
        idx += 1
    cap.release()

    selected: list[Path] = []
    sharp_kept: list[float] = []
    gyro_kept: list[float] = []
    times_kept: list[float] = []
    for b in range(n_buckets):
        img = best_img[b]
        if img is None:
            continue
        # Only rotate if OpenCV didn't already apply displaymatrix
        ih, iw = img.shape[:2]
        if iw > ih and rot in (-90, 270):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif iw > ih and rot in (90, -270):
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        dst_p = out_dir / f"frame_{len(selected):04d}.jpg"
        cv2.imwrite(str(dst_p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        selected.append(dst_p)
        sharp_kept.append(best_sharp[b])
        gyro_kept.append(best_gyro[b])
        times_kept.append(best_frame_idx[b] / max(fps, 1.0))

    if imu_stats is not None and gyro_kept:
        imu_stats["selected_median_dps"] = round(float(np.median(gyro_kept)), 1)
        imu_stats["selected_max_dps"] = round(float(np.max(gyro_kept)), 1)
    g_summary = f" | Secili gyro med: {np.median(gyro_kept):.1f}°/s" if imu_stats and gyro_kept else ""
    print(
        f"      Secilen keskin kare: {len(selected)}/{n_buckets} | "
        f"Medyan netlik: {np.median(sharp_kept):.1f} (min {min(sharp_kept):.1f}, max {max(sharp_kept):.1f}){g_summary}"
    )
    return selected, imu_stats, times_kept


def build_html_viewer(rec: pc.Reconstruction, out_html: Path, title: str) -> None:
    pts = []
    cols = []
    for p3d in rec.points3D.values():
        if p3d.error > 2.5 or p3d.track.length() < 2:
            continue
        xyz = p3d.xyz
        rgb = p3d.color
        pts.append([round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)])
        cols.append([round(float(rgb[0]) / 255.0, 3), round(float(rgb[1]) / 255.0, 3), round(float(rgb[2]) / 255.0, 3)])

    cams = []
    for iid in sorted(rec.reg_image_ids()):
        im = rec.image(iid)
        c = im.projection_center()
        cams.append([round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)])

    # Robust center & scale around point cloud median
    if not pts:
        out_html.write_text("<!doctype html><html><body>Bos nokta bulutu.</body></html>", encoding="utf-8")
        return
    arr = np.array(pts, dtype=np.float64)
    center = np.median(arr, axis=0)
    dists = np.linalg.norm(arr - center, axis=1)
    # Trim extreme outliers for clean framing
    keep_mask = dists <= np.percentile(dists, 96)
    arr_k = arr[keep_mask]
    cols_k = [cols[i] for i, ok in enumerate(keep_mask) if ok]
    radius = float(np.percentile(np.linalg.norm(arr_k - center, axis=1), 90)) or 1.0

    # Flip Y/Z for intuitive upright WebGL preview
    norm_pts = ((arr_k - center) / radius).round(4).tolist()
    norm_cams = (((np.array(cams) - center) / radius)).round(4).tolist()

    data_json = json.dumps({"pts": norm_pts, "cols": cols_k, "cams": norm_cams})
    html = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{_html.escape(title)}</title>
<style>
  html,body{{margin:0;width:100%;height:100%;overflow:hidden;background:#070a10;color:#e2e8f0;font-family:system-ui,sans-serif;}}
  canvas{{display:block;width:100%;height:100%;cursor:grab;}}
  canvas:active{{cursor:grabbing;}}
  .hud{{position:fixed;top:14px;left:14px;background:rgba(11,16,28,.82);border:1px solid rgba(34,211,238,.35);border-radius:12px;padding:10px 14px;backdrop-filter:blur(8px);font-size:13px;line-height:1.45;}}
  .hud b{{color:#67e8f9;}}
  .btns{{position:fixed;bottom:14px;left:50%;transform:translateX(-50%);display:flex;gap:8px;}}
  button{{background:#132036;color:#e2e8f0;border:1px solid rgba(34,211,238,.4);border-radius:999px;padding:8px 14px;font-size:12px;font-weight:700;cursor:pointer;}}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <b>{_html.escape(title)}</b><br/>
  3D Nokta: {len(norm_pts):,} • Kamera Pozu: {len(norm_cams)}<br/>
  Sürükle: döndür • Tekerlek: yakınlaş • Sağ tık: kaydır
</div>
<div class="btns">
  <button onclick="resetView()">↺ Sıfırla</button>
  <button onclick="toggleCams()">📷 Kameralar</button>
  <button onclick="ptSize = ptSize===3?5:ptSize===5?2:3">● Nokta Boyutu</button>
</div>
<script>
const D = {data_json};
const c = document.getElementById('gl');
const gl = c.getContext('webgl');
let showCams = true, ptSize = 3;
let yaw = 0.4, pitch = -0.25, dist = 2.6, panX = 0, panY = 0;
function resize(){{ c.width = innerWidth * devicePixelRatio; c.height = innerHeight * devicePixelRatio; gl.viewport(0,0,c.width,c.height); }}
resize(); addEventListener('resize', resize);
function resetView(){{ yaw=0.4; pitch=-0.25; dist=2.6; panX=0; panY=0; }}
function toggleCams(){{ showCams=!showCams; }}

const vs = `attribute vec3 aPos; attribute vec3 aCol; uniform mat4 uMVP; uniform float uSize; varying vec3 vCol;
void main(){{ gl_Position = uMVP * vec4(aPos, 1.0); gl_PointSize = uSize; vCol = aCol; }}`;
const fs = `precision mediump float; varying vec3 vCol;
void main(){{ vec2 d = gl_PointCoord - 0.5; if(dot(d,d)>0.25) discard; gl_FragColor = vec4(vCol, 1.0); }}`;
function sh(t, s){{ const x=gl.createShader(t); gl.shaderSource(x,s); gl.compileShader(x); return x; }}
const prog = gl.createProgram();
gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);

const pArr = new Float32Array(D.pts.flat());
const cArr = new Float32Array(D.cols.flat());
const camArr = new Float32Array(D.cams.flat());
const camColArr = new Float32Array(D.cams.flatMap(()=>[0.13,0.83,0.93]));

const pBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.bufferData(gl.ARRAY_BUFFER, pArr, gl.STATIC_DRAW);
const cBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.bufferData(gl.ARRAY_BUFFER, cArr, gl.STATIC_DRAW);
const camBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, camBuf); gl.bufferData(gl.ARRAY_BUFFER, camArr, gl.STATIC_DRAW);
const camCBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, camCBuf); gl.bufferData(gl.ARRAY_BUFFER, camColArr, gl.STATIC_DRAW);

const aPos = gl.getAttribLocation(prog, 'aPos'), aCol = gl.getAttribLocation(prog, 'aCol');
const uMVP = gl.getUniformLocation(prog, 'uMVP'), uSize = gl.getUniformLocation(prog, 'uSize');
gl.enableVertexAttribArray(aPos); gl.enableVertexAttribArray(aCol);
gl.enable(gl.DEPTH_TEST); gl.clearColor(0.027, 0.039, 0.063, 1);

function mul(a,b){{ const o=new Float32Array(16); for(let i=0;i<4;i++) for(let j=0;j<4;j++){{ let s=0; for(let k=0;k<4;k++) s+=a[i+k*4]*b[k+j*4]; o[i+j*4]=s; }} return o; }}
function makeMVP(){{
  const asp = c.width / c.height, f = 1/Math.tan(0.6), n=0.05, fa=50;
  const P = new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(fa+n)/(n-fa),-1, 0,0,2*fa*n/(n-fa),0]);
  const T = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, panX,panY,-dist,1]);
  const cx=Math.cos(pitch), sx=Math.sin(pitch), cy=Math.cos(yaw), sy=Math.sin(yaw);
  const RX = new Float32Array([1,0,0,0, 0,cx,sx,0, 0,-sx,cx,0, 0,0,0,1]);
  const RY = new Float32Array([cy,0,-sy,0, 0,1,0,0, sy,0,cy,0, 0,0,0,1]);
  const Flip = new Float32Array([1,0,0,0, 0,-1,0,0, 0,0,-1,0, 0,0,0,1]);
  return mul(P, mul(T, mul(RX, mul(RY, Flip))));
}}

let drag=false, mode=0, lx=0, ly=0;
c.oncontextmenu = e => e.preventDefault();
c.onmousedown = e => {{ drag=true; mode=e.button; lx=e.clientX; ly=e.clientY; }};
addEventListener('mouseup', ()=> drag=false);
addEventListener('mousemove', e => {{
  if(!drag) return;
  const dx=e.clientX-lx, dy=e.clientY-ly; lx=e.clientX; ly=e.clientY;
  if(mode===2){{ panX += dx*0.003*dist; panY -= dy*0.003*dist; }}
  else {{ yaw += dx*0.006; pitch += dy*0.006; pitch = Math.max(-1.5, Math.min(1.5, pitch)); }}
}});
c.onwheel = e => {{ dist *= (1 + e.deltaY*0.001); dist = Math.max(0.25, Math.min(15, dist)); }};

function draw(){{
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.uniformMatrix4fv(uMVP, false, makeMVP());
  gl.uniform1f(uSize, ptSize * devicePixelRatio);
  gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.POINTS, 0, D.pts.length);
  if(showCams && D.cams.length){{
    gl.uniform1f(uSize, 8.0 * devicePixelRatio);
    gl.bindBuffer(gl.ARRAY_BUFFER, camBuf); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, camCBuf); gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.POINTS, 0, D.cams.length);
  }}
  requestAnimationFrame(draw);
}}
draw();
</script>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def dense_second_look(rec, frames: list[Path], names: list[str], rots: dict, frame_meta: dict, camera_of: dict, mode: str):
    """(map, report): follow plain walls too and re-place loosely tied photos; the old map stays unless independent points prefer the new one."""
    if mode == "off" or len(names) > 240:
        return rec, {"used": False, "reason": "kapali" if mode == "off" else "kare sayisi fazla"}
    import dense_align as da
    from match_guard import candidate_pairs, check_reconstruction, phone_up, quarter_turns

    t0 = time.perf_counter()
    try:
        model, why = da.load_matcher(allow_download=mode == "on")
        if model is None:
            print(f"[4b/5] Sik hizalama atlandi: {why}")
            return rec, {"used": False, "reason": why}
        look = [rots.get(n) for n in names]
        pairs = candidate_pairs(look, seq=4, max_look=60.0) if sum(r is not None for r in look) >= 0.8 * len(names) else [(i, j) for i in range(len(names)) for j in range(i + 1, min(len(names), i + 13))]
        print(f"[4b/5] Sik hizalama (RoMa v2): {len(pairs)} cift...")
        m = da.match_photos(model, frames, [quarter_turns(phone_up(frame_meta.get(n))) for n in names], pairs)
        del model
        torch.cuda.empty_cache()
        new, report = da.refine(rec, m, names, rots, camera_of)
        if new is rec:
            return rec, {"used": False, "reason": report["skipped"]}
        judge = da.sift_pairs(frames, pairs)
        ok, verdict = da.better(da.independent_error(rec, names, judge), da.independent_error(new, names, judge), rec.num_reg_images(), new.num_reg_images())
        wrong = check_reconstruction(new, rots, names)[0] if sum(r is not None for r in look) >= 5 else []
        ok = ok and not wrong
        print(f"      [Sik] bagimsiz SIFT hakemi: {verdict} | telefonla celisen {wrong or 'yok'} -> {'yeni harita' if ok else 'eski harita kaldi'} ({time.perf_counter() - t0:.0f} sn)")
        if ok:
            new.extract_colors_for_all_images(str(frames[0].parent))
        return (new if ok else rec), {"used": ok, "judge": verdict, "wrong_direction": wrong, "seconds": round(time.perf_counter() - t0, 1), **report}
    except Exception as exc:  # the first map is complete; a failing extra step must not cost the whole run
        print(f"      [Sik] atlandi: {exc}")
        return rec, {"used": False, "reason": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--photo-side", type=int, default=0, help="Hizalamadan sonra egitime verilecek fotograf boyu (0=--max-side ile ayni)")
    parser.add_argument("--out-subdir", default="recon_3d", help="Alt cikti klasoru (or. recon_3d_v2)")
    parser.add_argument("--fresh", action="store_true", help="Mevcut kareleri yoksay ve videodan yeniden cikar")
    parser.add_argument("--floor-to-ceiling-m", type=float, default=0.0, help="Gercek oda yuksekligi (m) ile otomatik metrik olcekleme")
    parser.add_argument("--no-auto-cam", action="store_true", help="Otomatik BIC kamera bozulma modeli secimini kapat")
    parser.add_argument("--dense-match", choices=("auto", "on", "off"), default="auto", help="RoMa v2 ile ikinci, sik hizalama: auto=model bilgisayarda varsa, on=yoksa indir (~1.1 GB, DINOv3 lisansi), off=kapali")
    parser.add_argument("--include-stale-videos", action="store_true", help="Fotograflardan >6 saat uzak videolarin da karistirilmasina izin ver")
    args = parser.parse_args()

    t_all = time.perf_counter()
    sdir = args.session_dir.resolve()
    manifest_p = sdir / "session_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    vids_meta = list(manifest.get("videos") or [])
    if not vids_meta and (sdir / "videos").is_dir():
        vids_meta = [{"path": f"videos/{p.name}"} for p in sorted((sdir / "videos").iterdir()) if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"}]
    cluster_photos = sorted(
        p for p in (sdir / "clusters").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ) if (sdir / "clusters").is_dir() else []

    # Guard against stale gallery videos from earlier sessions leaking into a fresh photo session!
    photo_meta_list = [ph for cl in (manifest.get("clusters") or []) for ph in (cl.get("photos") or [])]
    if vids_meta and photo_meta_list and not args.include_stale_videos:
        import datetime as _dt
        def _parse_iso(ts_s: str | None) -> float | None:
            if not ts_s:
                return None
            try:
                return _dt.datetime.fromisoformat(str(ts_s).replace("Z", "+00:00")).timestamp()
            except Exception:
                return None
        p_times = [t for t in (_parse_iso(pm.get("ts")) for pm in photo_meta_list) if t is not None]
        if p_times:
            p_min, p_max = min(p_times), max(p_times)
            kept_vids = []
            for vm in vids_meta:
                vt = _parse_iso(vm.get("ts"))
                if vt is not None and (vt < p_min - 21600 or vt > p_max + 21600):
                    print(f"[stale-guard] Eski/farkli oturum videosu atlandi: {vm.get('path')} (ts={vm.get('ts')})")
                    continue
                kept_vids.append(vm)
            vids_meta = kept_vids

    vid_meta = vids_meta[0] if vids_meta else (photo_meta_list[0] if photo_meta_list else {})
    intr = vid_meta.get("intrinsics") or {}

    intr_by_file = {
        Path(str(pm.get("path") or pm.get("nativeFile") or "")).name: {**(pm.get("intrinsics") or {}), "telemetry": pm.get("telemetry"), "source": pm.get("source")}
        for pm in photo_meta_list
    }
    frame_meta: dict[str, dict] = {}
    work = sdir / args.out_subdir
    img_dir = work / "images"
    sparse_raw = work / "sparse_raw"
    sparse_fused = work / "sparse" / "0"
    db_path = work / "hybrid.db"
    work.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    if sparse_raw.exists():
        shutil.rmtree(sparse_raw)
    sparse_raw.mkdir(parents=True, exist_ok=True)
    sparse_fused.mkdir(parents=True, exist_ok=True)

    # 1) Reuse already extracted keyframes, OR extract from 1+ video(s) AND/OR cluster photos!
    imu_stats = None
    single_vid_imu_csv: Path | None = None
    single_vid_times: list[float] = []
    photo_src: dict[str, Path] = {}
    existing_frames = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if img_dir.exists() else []
    # Frames swapped for finer ones by --photo-side are for training; matching starts again from the originals
    reusable = len(existing_frames) >= 24 and all(max(cv2.imread(str(p)).shape[:2]) <= args.max_side for p in existing_frames[:1])
    if reusable and not args.fresh:
        print(f"[1/5] Mevcut {len(existing_frames)} keskin kare yeniden kullanılıyor (bulanık olanlar eleniyor)...")
        kept = []
        shs = []
        for p in existing_frames:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            sh = float(cv2.Laplacian(g, cv2.CV_64F).var())
            if sh >= 5.0:
                kept.append(p)
                shs.append(sh)
        frames = kept
        fm_p = work / "frame_lenses.json"
        frame_meta = json.loads(fm_p.read_text(encoding="utf-8")) if fm_p.is_file() else {}
        if shs:
            print(f"      Temiz kare: {len(frames)}/{len(existing_frames)} | Medyan netlik: {np.median(shs):.1f} (min {min(shs):.1f}, max {max(shs):.1f})")
        else:
            print(f"      Temiz kare: 0/{len(existing_frames)}")
    else:
        if img_dir.exists():
            shutil.rmtree(img_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        if vids_meta:
            per_vid = max(12, args.frames // len(vids_meta))
            imu_list = []
            for vi, vm in enumerate(vids_meta):
                vp = sdir / vm["path"]
                if not vp.is_file():
                    continue
                imu_nm = vm.get("imuFile") or f"{vp.stem}_imu.csv"
                imu_c = vp.parent / imu_nm
                tmp_dir = work / f"_tmp_v{vi}"
                imu_ok = imu_c if imu_c.is_file() else None
                vf, v_imu, v_times = extract_adaptive_keyframes(vp, tmp_dir, target_frames=per_vid, max_side=args.max_side, imu_csv=imu_ok)
                if len(vids_meta) == 1 and not cluster_photos and imu_ok is not None:
                    single_vid_imu_csv = imu_ok
                    single_vid_times = v_times
                if v_imu:
                    imu_list.append(v_imu)
                for p in vf:
                    dst_nm = p.name if len(vids_meta) == 1 and not cluster_photos else f"v{vi}_{p.name}"
                    dst_p = img_dir / dst_nm
                    shutil.move(str(p), str(dst_p))
                    frames.append(dst_p)
                    frame_meta[dst_p.name] = {"lens": f"video{vi}", **{k: v for k, v in (vm.get("intrinsics") or {}).items() if k != "lens"}, "width": vm.get("width") or (vm.get("intrinsics") or {}).get("width"), "height": vm.get("height") or (vm.get("intrinsics") or {}).get("height")}
                shutil.rmtree(tmp_dir, ignore_errors=True)
            if imu_list:
                imu_stats = imu_list[0] if len(imu_list) == 1 else {"videos": imu_list}
        if cluster_photos:
            print(f"[1b/5] Fotoğraf kümelerinden {len(cluster_photos)} kare ekleniyor...")
            for pi, p in enumerate(cluster_photos):
                im = cv2.imread(str(p))
                if im is None:
                    continue
                h_p, w_p = im.shape[:2]
                sc_p = min(1.0, args.max_side / max(h_p, w_p))
                if sc_p < 1.0:
                    im = cv2.resize(im, (round(w_p * sc_p), round(h_p * sc_p)), interpolation=cv2.INTER_AREA)
                dst_p = img_dir / f"photo_{pi:04d}.jpg"
                cv2.imwrite(str(dst_p), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                frames.append(dst_p)
                frame_meta[dst_p.name] = intr_by_file.get(p.name) or {}
                photo_src[dst_p.name] = p
        (work / "frame_lenses.json").write_text(json.dumps(frame_meta, ensure_ascii=False), encoding="utf-8")
    if len(frames) < 4:
        raise RuntimeError(f"3D icin en az 4 temiz kare gerekli, bulunan: {len(frames)}")
    sample_im = cv2.imread(str(frames[0]))
    H, W = sample_im.shape[:2]
    sizes = {}
    for p in frames:
        _im = cv2.imread(str(p))
        if _im is not None:
            sizes[p.name] = (_im.shape[1], _im.shape[0])
    frames = [p for p in frames if p.name in sizes]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lens_groups import group_frames_by_lens, upscale_solved_photos

    groups = group_frames_by_lens([p.name for p in frames], sizes, frame_meta)
    multi_cam = len(groups) > 1
    cam_model_name = "OPENCV"
    print(f"[2/5] Kare sayisi: {len(frames)} | {len(groups)} lens grubu | model={cam_model_name}")
    for key, g in groups.items():
        print(f"      {key[0]} f={key[1]}mm {g['size'][0]}x{g['size'][1]}: {len(g['names'])} kare | f0={g['f_init']:.1f} px{' (telefon verisi)' if g['has_prior'] else ' (tahmin)'}")

    # 2) Pre-create SQLite DB (required by pycolmap 4.2.1!) and import images, one shared camera per lens group
    db_init = pc.Database.open(str(db_path))
    db_init.close()
    cam_opts = pc.ImageReaderOptions()
    for g in groups.values():
        # Too few photos cannot support 8 lens parameters
        g["model"] = "OPENCV" if len(g["names"]) >= 15 or not multi_cam else "SIMPLE_RADIAL"
        cam_opts.camera_model = g["model"]
        pc.import_images(str(db_path), str(img_dir), camera_mode=pc.CameraMode.SINGLE, image_names=g["names"], options=cam_opts)

    db = pc.Database.open(str(db_path))
    cam_of = {im.name: im.camera_id for im in db.read_all_images()}
    for g in groups.values():
        cam = db.read_camera(cam_of[g["names"][0]])
        w_g, h_g, f_g = g["size"][0], g["size"][1], g["f_init"]
        cam.params = np.array([f_g, w_g * 0.5, h_g * 0.5, 0.0] if g["model"] == "SIMPLE_RADIAL" else [f_g, f_g, w_g * 0.5, h_g * 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cam.has_prior_focal_length = bool(g["has_prior"])
        db.update_camera(cam)  # write_camera() would add a second, unused camera and lose the phone's focal length
    name_to_id = {im.name: im.image_id for im in db.read_all_images()}

    # 3) Full-res GPU ALIKED + LightGlue
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3/5] GPU ALIKED + LightGlue ({device})...")
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    extractor = ALIKED(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features="aliked").eval().to(device)

    names = [p.name for p in frames]
    from match_guard import candidate_pairs, check_reconstruction, drop_photos, judge_pairs, look_alike, phone_rotation, phone_up, quarter_turns, quick_links, solve, unturn

    rots = {n: phone_rotation(frame_meta.get(n)) for n in names}
    n_rot = sum(r is not None for r in rots.values())
    f_px = {n: float(g["f_init"]) for g in groups.values() for n in g["names"]}
    feats, xy_px, alike = {}, {}, {}
    turned = 0
    with torch.inference_mode():
        for idx, p in enumerate(frames):
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            k_up = quarter_turns(phone_up(frame_meta.get(p.name)))  # the features do not survive a phone held sideways
            turned += k_up > 0
            t = torch.from_numpy(np.ascontiguousarray(np.rot90(rgb, k_up))).permute(2, 0, 1).float().to(device) / 255.0
            f = extractor.extract(t, resize=None)
            feats[p.name] = f
            kpts = f["keypoints"][0].detach().cpu().numpy().astype(np.float32) + 0.5
            kpts = unturn(kpts, k_up, rgb.shape[1], rgb.shape[0]).astype(np.float32)
            db.write_keypoints(name_to_id[p.name], kpts)
            xy_px[p.name], alike[p.name] = kpts.astype(np.float64), look_alike(f["descriptors"][0], f["keypoints"][0])
            if (idx + 1) % 24 == 0:
                print(f"      ALIKED: {idx+1}/{len(frames)}")

    # Smart pairs: use SO(3) IMU pre-integration when available (bridges blank walls + prunes opposite-wall waste!),
    # otherwise dense sequential window (±10) + loop closure stride across whole room
    N = len(names)
    pair_set = set()
    used_imu_pairs = False
    if single_vid_imu_csv is not None and len(single_vid_times) == N:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from imu_prior import preintegrate_rotations, recommend_pairs
            _, ang_deg = preintegrate_rotations(single_vid_imu_csv, np.asarray(single_vid_times, dtype=np.float64))
            pair_set.update(recommend_pairs(ang_deg, max_angle_deg=58.0, seq_window=9))
            used_imu_pairs = True
            print(f"      [IMU SO(3)] {len(pair_set)} yon-dogrulanmis cift secildi (dongu kapama dahil!)")
        except Exception as exc:
            print(f"      [IMU SO(3)] atlandi: {exc}")
    if not used_imu_pairs and n_rot >= 0.8 * N and N <= 160:
        pair_set.update(candidate_pairs([rots[n] for n in names]))
        used_imu_pairs = True
        print(f"      [Pusula] {n_rot}/{N} fotografin yonu biliniyor, {turned} yatik cekim dik cevrildi: {len(pair_set)} olasi cift")
    if not used_imu_pairs:
        # Corridor-grade visual loop-closure pre-ranking:
        # sequential ±12 + top-16 visually similar distant frames (catches corridor return passes!)
        # + light safety stride so even blank-wall sections stay linked.
        for i in range(N):
            for j in range(i + 1, min(N, i + 13)):
                pair_set.add((i, j))
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from adaptive_keyframes import _global_desc
            gdescs = []
            for p in frames:
                gr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                gdescs.append(_global_desc(gr) if gr is not None else np.zeros(1728, dtype=np.float32))
            Dmat = np.stack(gdescs, axis=0)
            sim = Dmat @ Dmat.T
            top_k = min(16, max(0, N - 13))
            for i in range(N):
                scores = sim[i].copy()
                lo_s, hi_s = max(0, i - 12), min(N, i + 13)
                scores[lo_s:hi_s] = -2.0
                if top_k > 0:
                    idxs = np.argpartition(scores, -top_k)[-top_k:]
                    for j in idxs:
                        if scores[j] > 0.15:
                            pair_set.add((min(i, int(j)), max(i, int(j))))
                for j in range(i + 13, N, 5):
                    pair_set.add((i, j))
            print(f"      [Visual-Loop] {len(pair_set)} dongu-destekli cift secildi (koridor donusu dahil!)")
        except Exception:
            for i in range(N):
                for j in range(i + 13, N, 3):
                    pair_set.add((i, j))
    pairs = sorted(pair_set)
    print(f"      Eşleştirilecek çift: {len(pairs)}")

    raw_pairs = []
    skipped = 0
    t_match = time.perf_counter()
    with torch.inference_mode():
        for pi, (i, j) in enumerate(pairs):
            fi, fj, ai, aj = feats[names[i]], feats[names[j]], alike[names[i]], alike[names[j]]
            # Accepted pairs had 17 or more; the slow matcher is not worth it below 8, except between neighbours
            if j - i > 3 and quick_links(fi["descriptors"][0], fj["descriptors"][0], ai, aj) < 8:
                skipped += 1
                continue
            m = matcher({"image0": fi, "image1": fj})["matches"][0]
            if len(m) >= 20:
                sim_ij = (fi["descriptors"][0][m[:, 0]] * fj["descriptors"][0][m[:, 1]]).sum(1)
                raw_pairs.append((i, j, m.cpu().numpy(), sim_ij.cpu().numpy(), torch.maximum(ai[m[:, 0]], aj[m[:, 1]]).cpu().numpy()))
            if (pi + 1) % 250 == 0:
                print(f"      LightGlue: {pi+1}/{len(pairs)} (eşleşen: {len(raw_pairs)})")
    db.close()
    links, guard_stats = judge_pairs(raw_pairs, xy_px, names, f_px, {n: np.array(sizes[n]) / 2 for n in names}, rots)
    guard_stats["on_eleme"] = skipped
    matched = sum(len(v) for v in links.values())

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    print(f"      Kabul edilen çift: {matched}/{len(pairs)} {guard_stats} | {time.perf_counter() - t_match:.0f} sn | Peak VRAM: {peak_vram:.3f} GiB")

    # 4) COLMAP TwoViewGeometry + Incremental Mapping + FUSED Stage-C BA
    print("[4/5] pycolmap verify_matches + incremental_mapping...")
    inc_opts = pc.IncrementalPipelineOptions()
    inc_opts.multiple_models = True
    # Corridor forward-walk rescue: slightly lower init triangle angle (8 deg vs 16 deg) prevents splits
    inc_opts.mapper.init_min_tri_angle = 8.0
    inc_opts.mapper.max_reg_trials = 5
    maps, maps_dir, rounds = solve(db_path, img_dir, work / "_kademe", links, name_to_id, rots, names, inc_opts)
    shutil.rmtree(sparse_raw)
    shutil.copytree(maps_dir, sparse_raw)
    shutil.rmtree(work / "_kademe", ignore_errors=True)
    best_id = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best_id]
    submap_merge_info = None
    submap_sidecar_ply: Path | None = None
    if len(maps) >= 2:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from submap_sim3 import merge_colmap_submaps
            rec, raw_merge = merge_colmap_submaps(maps)
            sx = raw_merge.pop("sidecar_xyz", None)
            sr = raw_merge.pop("sidecar_rgb", None)
            if sx is not None and sr is not None and len(sx) > 0:
                from seed_densify import write_colored_ply
                submap_sidecar_ply = work / "submap_sidecar_seeds.ply"
                write_colored_ply(submap_sidecar_ply, sx, sr)
                raw_merge["sidecar_ply"] = str(submap_sidecar_ply)
            submap_merge_info = raw_merge
            if submap_merge_info["merged_submaps"] > 0:
                print(f"      [Sim3] {submap_merge_info['merged_submaps']} alt-harita birlestirildi (+{submap_merge_info['added_points3d']} sidecar 3D nokta!)")
        except Exception as exc:
            print(f"      [Sim3] alt-harita birlestirme atlandi: {exc}")
    wrong = check_reconstruction(rec, rots, names)[0] if n_rot >= 5 else []
    clean_dir = work / "_temiz"  # a photo in the wrong place harms the model more than a missing one
    drop_photos(rec, wrong, clean_dir)
    kept = {rec.image(i).name for i in rec.reg_image_ids()}
    if n_rot:
        print(f"      [Pusula] yanlis yone yerlesip cikarilan fotograf: {wrong or 'yok'}")
    err_before = float(rec.compute_mean_reprojection_error())
    pts_before = int(rec.num_points3D())
    print(f"      Ana model: {rec.num_reg_images()}/{N} kare | {pts_before} 3D nokta | err={err_before:.3f} px | toplam {len(maps)} alt-harita")

    # FUSED Stage C: prune > 2.0 px outliers + Cauchy BA polish
    dropped = [pid for pid, p3d in rec.points3D.items() if p3d.error > 2.0]
    for pid in dropped:
        rec.delete_point3D(pid)

    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = True
    opts.refine_principal_point = False
    opts.refine_extra_params = True
    opts.refine_sensor_from_rig = False
    opts.print_summary = False
    ceres = opts.ceres if hasattr(opts, "ceres") else opts
    ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    ceres.loss_function_scale = 1.0
    ceres.solver_options.max_num_iterations = 60

    cfg = pc.BundleAdjustmentConfig()
    reg_ids = sorted(rec.reg_image_ids())
    # Fix 2 maximally separated anchor cameras to eliminate 7-DOF gauge/scale ambiguity (fixes CHOLMOD warnings!)
    centers_ba = np.stack([rec.image(iid).projection_center() for iid in reg_ids])
    anchor_idx = int(np.argmax(np.linalg.norm(centers_ba - centers_ba[0], axis=1)))
    for idx, iid in enumerate(reg_ids):
        cfg.add_image(iid)
        if idx in (0, anchor_idx):
            cfg.set_constant_rig_from_world_pose(rec.image(iid).frame_id)
    pc.create_default_bundle_adjuster(opts, cfg, rec).solve()
    rec.update_point_3d_errors()

    # Auto BIC camera distortion model selection for single-camera sweeps
    # (proved FULL_OPENCV drops 0.6x ultra-wide reproj error 0.956 -> 0.881 px & BIC 6587 -> 799!)
    cam_select_info = None
    if not multi_cam and not args.no_auto_cam:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from camera_model_select import select_best_camera_model
            tmp_sel = work / "_cam_sel"
            sel = select_best_camera_model(clean_dir, prune_px=2.0, refine_pp=False, out_dir=tmp_sel)
            w_name = sel["winner"]
            w_row = sel["winner_metrics"]
            base_mean = float(np.mean([p.error for p in rec.points3D.values()]))
            if w_row["mean_px"] < base_mean - 0.01 and w_row["pts"] >= int(0.95 * rec.num_points3D()) and tmp_sel.is_dir():
                rec = pc.Reconstruction(str(tmp_sel))
                reg_ids = sorted(rec.reg_image_ids())
                cam_model_name = w_name
                print(f"      [auto-cam] Kazanan model: {w_name} ({base_mean:.3f} -> {w_row['mean_px']:.3f} px | BIC={w_row['bic']})")
            shutil.rmtree(tmp_sel, ignore_errors=True)
            cam_select_info = sel
        except Exception as exc:
            print(f"      [auto-cam] atlandi: {exc}")

    shutil.rmtree(clean_dir, ignore_errors=True)
    final_names = {rec.image(i).name for i in rec.reg_image_ids()}
    if final_names != kept:
        raise RuntimeError(f"Cikarilan fotograflar geri geldi ya da fotograf kayboldu: {sorted(final_names ^ kept)}")

    rec, dense_info = dense_second_look(rec, frames, names, rots, frame_meta, {n: cam_of[n] for n in names}, args.dense_match)

    errs = np.array([p.error for p in rec.points3D.values()])
    reg_ids = sorted(rec.reg_image_ids())
    final_cam = rec.camera(rec.image(reg_ids[0]).camera_id)

    if args.photo_side > args.max_side and photo_src:
        n_hi = upscale_solved_photos(rec, img_dir, photo_src, args.photo_side)
        print(f"      Egitim icin {n_hi} fotograf {args.photo_side} px'e cikarildi (hizalama {args.max_side} px'te yapildi)")
    rec.write(str(sparse_fused))
    rec.write_text(str(sparse_fused))
    ply_path = work / "room_points.ply"
    rec.export_PLY(str(ply_path))

    # Optional metric real-world calibration from CLI or APK v2.0 session_manifest.json
    metric_info = None
    ref_m = float(args.floor_to_ceiling_m or manifest.get("referenceScaleM") or 0.0)
    if ref_m > 0:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from metric_scale import compute_scale_from_points, scale_colmap
            pts_m = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
            cam_m = np.array([
                (rec.image(i).cam_from_world() if callable(rec.image(i).cam_from_world) else rec.image(i).cam_from_world).matrix()
                for i in rec.reg_image_ids()
            ], dtype=np.float64)
            s_fac, up_v, h_bef = compute_scale_from_points(pts_m, cam_m, floor_to_ceiling_m=ref_m)
            scale_colmap(sparse_fused, work / "sparse_metric", s_fac)
            metric_info = {"floor_to_ceiling_m": ref_m, "reference_m": ref_m, "scale_factor": round(s_fac, 6), "span_before": round(h_bef, 4), "up_vec": [round(float(v), 4) for v in up_v]}
            (work / "metric_scale_report.json").write_text(json.dumps(metric_info, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[metric] Gercek olcek kalibre edildi: {h_bef:.3f} -> {ref_m:.2f} m (s={s_fac:.4f})")
        except Exception as exc:
            print(f"[metric] atlandi: {exc}")

    # 5) Standalone WebGL 3D viewer
    viewer_path = work / "ODA_3D_ONIZLEME.html"
    build_html_viewer(rec, viewer_path, f"3D Oda Modeli — {sdir.name}")

    report = {
        "session_id": sdir.name,
        "frames_extracted": N,
        "registered_frames": int(rec.num_reg_images()),
        "submaps_count": len(maps),
        "submap_merge": submap_merge_info,
        "pairs_tested": len(pairs),
        "pairs_matched": matched,
        "pair_guard": guard_stats,
        "phone_directions": n_rot,
        "turned_upright": int(turned),
        "rounds": rounds,
        "removed_wrong_direction": wrong,
        "unregistered": sorted(set(names) - {rec.image(i).name for i in rec.reg_image_ids()}),
        "peak_vram_gib": round(peak_vram, 3),
        "dense_match": dense_info,
        "points3d_before_prune": pts_before,
        "dropped_gt_2px": len(dropped),
        "final_points3d": int(rec.num_points3D()),
        "reproj_before_px": round(err_before, 4),
        "reproj_mean_px": round(float(errs.mean()), 4),
        "reproj_median_px": round(float(np.median(errs)), 4),
        "reproj_p95_px": round(float(np.percentile(errs, 95)), 4),
        "camera_model": cam_model_name,
        "lens_groups": [{"lens": k[0], "focal_mm": k[1], "size": list(g["size"]), "frames": len(g["names"]), "f_init_px": round(g["f_init"], 1), "phone_prior": g["has_prior"]} for k, g in groups.items()],
        "camera_params": [round(float(x), 5) for x in final_cam.params.tolist()],
        "camera_model_select": cam_select_info,
        "imu_stats": imu_stats,
        "metric_scale": metric_info,
        "total_sec": round(time.perf_counter() - t_all, 1),
        "submap_sizes": sorted([int(m.num_reg_images()) for m in maps.values()], reverse=True),
        "outputs": {
            "sparse": str(sparse_fused),
            "ply": str(ply_path),
            "viewer_html": str(viewer_path),
        },
    }
    (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 3D ODA REKONSTRÜKSİYON TAMAMLANDI ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
