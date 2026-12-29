"""PC LAN HTTPS Receiver & Control Panel for Hibrit 3D Yakala.

Features:
- Auto-generates a self-signed TLS certificate (with LAN IP + localhost SAN)
  so Android/iOS Chrome allows camera + gyro + motion sensors on the PWA.
- Serves yakala_app/ directly at `/` so the phone opens & installs it in 1 tap.
- Receives uploaded session `.zip` archives at `POST /api/upload?filename=...`
  with zip-slip protection, safe extraction into `gelen_oturumlar/<id>/`,
  and automatic RootSIFT cluster connectivity & blur validation.
- Provides a clean Turkish dashboard at `/pc` to inspect received sessions,
  run re-analysis, and download ZIPs for Google Colab L4.
"""

from __future__ import annotations

import argparse
import datetime
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "yakala_app"
SESSIONS_DIR = ROOT / "gelen_oturumlar"
CERTS_DIR = Path(__file__).resolve().parent / "certs"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety limit

mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("image/svg+xml", ".svg")


def detect_lan_ip() -> str:
    """Best-effort LAN IP detection without sending any real traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip:
            return host_ip
    except OSError:
        pass
    return "127.0.0.1"


def detect_all_lan_ips() -> list[str]:
    ips: list[str] = []
    primary = detect_lan_ip()
    if primary:
        ips.append(primary)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips or ["127.0.0.1"]


def ensure_tls_cert(lan_ip: str) -> tuple[Path, Path]:
    """Create or refresh a self-signed TLS cert with SAN matching ALL active LAN IPv4 addresses."""
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERTS_DIR / "cert.pem"
    key_path = CERTS_DIR / "key.pem"
    meta_path = CERTS_DIR / "meta.json"
    all_ips = detect_all_lan_ips()
    if lan_ip and lan_ip not in all_ips:
        all_ips.insert(0, lan_ip)
    ip_sig = ",".join(sorted(set(all_ips)))

    if cert_path.exists() and key_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("ip_sig") == ip_sig:
                return cert_path, key_path
        except Exception:
            pass

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "Hibrit 3D Yakala LAN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Local 3D Capture"),
        ]
    )
    now = datetime.datetime.now(datetime.timezone.utc)
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    for ip_str in sorted(set(all_ips)):
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            if str(ip_obj) != "127.0.0.1":
                san_entries.append(x509.IPAddress(ip_obj))
        except ValueError:
            pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    meta_path.write_text(
        json.dumps({"lan_ip": lan_ip, "ip_sig": ip_sig, "created_at": now.isoformat()}, indent=2),
        encoding="utf-8",
    )
    return cert_path, key_path


def safe_filename(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return clean or f"oturum_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"


def safe_extract_zip(zip_path: Path, dest_dir: Path, max_total_bytes: int = 6 * 1024 * 1024 * 1024) -> None:
    """Extract ZIP archive strictly inside dest_dir (blocks zip-slip paths & zip bombs)."""
    dest_resolved = dest_dir.resolve()
    total_out = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            total_out += max(0, int(member.file_size))
            if total_out > max_total_bytes:
                raise ValueError("ZIP açılmış boyutu güvenlik sınırını (6 GiB) aşıyor")
            member_path = (dest_dir / member.filename).resolve()
            if dest_resolved not in member_path.parents and member_path != dest_resolved:
                raise ValueError(f"Güvenli olmayan ZIP yolu engellendi: {member.filename}")
            if member.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
            else:
                member_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(member_path, "wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)


def analyze_session(session_dir: Path) -> dict[str, Any]:
    """Validate blur & cross-cluster visual overlap using OpenCV RootSIFT."""
    manifest_path = session_dir / "session_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    clusters_meta = manifest.get("clusters", [])
    videos_meta = manifest.get("videos", [])

    # Fallback discovery if manifest is missing
    if not clusters_meta and (session_dir / "clusters").exists():
        for cdir in sorted((session_dir / "clusters").iterdir()):
            if cdir.is_dir():
                imgs = [
                    {"path": f"clusters/{cdir.name}/{p.name}", "warnings": []}
                    for p in sorted(cdir.iterdir())
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                ]
                if imgs:
                    clusters_meta.append({"id": cdir.name, "name": cdir.name, "photos": imgs})

    report: dict[str, Any] = {
        "session_id": session_dir.name,
        "analyzed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "photos": 0,
        "videos": len(videos_meta),
        "clusters": len(clusters_meta),
        "blurry": 0,
        "weak_clusters": [],
        "cluster_details": [],
        "cross_cluster_bridges": [],
        "ready_for_colab": False,
        "engine": "manifest-only",
    }

    total_photos = 0
    blurry_count = 0
    for c in clusters_meta:
        photos = c.get("photos", [])
        total_photos += len(photos)
        for p in photos:
            if "bulanık" in (p.get("warnings") or []):
                blurry_count += 1
        lvl = (c.get("health") or {}).get("level", "")
        if lvl in ("warn", "danger"):
            report["weak_clusters"].append(c.get("name") or c.get("id"))

    report["photos"] = total_photos
    report["blurry"] = blurry_count

    # Run real OpenCV RootSIFT sharpness + cross-cluster bridge check if available
    try:
        import cv2
        import numpy as np

        report["engine"] = "opencv-rootsift"
        sift = cv2.SIFT_create(nfeatures=1200)
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        def load_desc(img_path: Path):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None, 0.0
            h, w = img.shape[:2]
            scale = min(1.0, 800.0 / max(h, w))
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            sharp = float(cv2.Laplacian(img, cv2.CV_64F).var())
            kp, desc = sift.detectAndCompute(img, None)
            if desc is not None and len(desc) > 0:
                desc /= desc.sum(axis=1, keepdims=True) + 1e-7
                desc = np.sqrt(desc).astype(np.float32)
            return desc, sharp

        def match_score(d1, d2) -> int:
            if d1 is None or d2 is None or len(d1) < 10 or len(d2) < 10:
                return 0
            pairs = bf.knnMatch(d1, d2, k=2)
            good = 0
            for pair in pairs:
                if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                    good += 1
            return good

        # Sample up to 6 images per cluster to keep analysis fast (~1-4s)
        cluster_descs: dict[str, list[Any]] = {}
        cv_blurry = 0
        for c in clusters_meta:
            cid = c.get("id", "c")
            cname = c.get("name", cid)
            photos = c.get("photos", [])
            descs = []
            sharp_vals = []
            for p in photos:
                p_path = session_dir / p.get("path", "")
                if not p_path.exists():
                    continue
                d, s = load_desc(p_path)
                sharp_vals.append(s)
                if s < 45.0:
                    cv_blurry += 1
                if len(descs) < 6 and d is not None:
                    descs.append(d)
            cluster_descs[cid] = descs
            # Quick sequential intra-cluster match count
            intra_scores = [
                match_score(descs[i], descs[i + 1]) for i in range(max(0, len(descs) - 1))
            ]
            report["cluster_details"].append(
                {
                    "id": cid,
                    "name": cname,
                    "count": len(photos),
                    "median_sharpness": round(float(np.median(sharp_vals)), 1) if sharp_vals else 0.0,
                    "min_intra_matches": min(intra_scores) if intra_scores else None,
                    "avg_intra_matches": round(float(np.mean(intra_scores)), 1) if intra_scores else None,
                }
            )

        report["blurry"] = max(blurry_count, cv_blurry)

        # Cross-cluster bridge check
        cids = list(cluster_descs.keys())
        weak_set = set(report["weak_clusters"])
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                a, b = cids[i], cids[j]
                best = 0
                for da in cluster_descs[a]:
                    for db in cluster_descs[b]:
                        sc = match_score(da, db)
                        if sc > best:
                            best = sc
                status = "strong" if best >= 35 else "weak" if best >= 15 else "disconnected"
                report["cross_cluster_bridges"].append(
                    {"from": a, "to": b, "best_matches": best, "status": status}
                )
                if status == "disconnected":
                    weak_set.add(f"{a} ↔ {b} (kopuk: {best} eşleşme)")
                elif status == "weak":
                    weak_set.add(f"{a} ↔ {b} (zayıf: {best} eşleşme)")
        report["weak_clusters"] = sorted(weak_set)
    except Exception as exc:
        report["analysis_warning"] = str(exc)

    report["ready_for_colab"] = (report["photos"] >= 2) or (report["videos"] >= 1)
    (session_dir / "cluster_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


# Lightweight background reconstruction job tracker for /pc 1-click button
RECON_JOBS: dict[str, dict[str, Any]] = {}
RECON_LOCK = threading.Lock()


def start_recon_job(session_dir: Path) -> dict[str, Any]:
    sid = session_dir.name
    with RECON_LOCK:
        cur = RECON_JOBS.get(sid)
        if cur and cur.get("status") == "running":
            return cur
        job = {"session_id": sid, "status": "running", "pct": 5, "started_at": datetime.datetime.now().isoformat(timespec="seconds"), "message": "Başlatılıyor..."}
        RECON_JOBS[sid] = job

    def _set_prog(pct: int, msg: str) -> None:
        with RECON_LOCK:
            RECON_JOBS[sid] = {**RECON_JOBS.get(sid, job), "status": "running", "pct": pct, "message": msg}

    def worker() -> None:
        py = str(ROOT / ".venv" / "Scripts" / "python.exe")
        if not Path(py).exists():
            py = sys.executable
        try:
            proc = subprocess.Popen(
                [py, "-u", str(ROOT / "hybrid" / "reconstruct_video_local.py"), str(session_dir), "--frames", "96", "--max-side", "1600"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            tail_lines: list[str] = []
            assert proc.stdout is not None
            for raw_ln in proc.stdout:
                ln = raw_ln.strip()
                if not ln:
                    continue
                tail_lines.append(ln)
                tail_lines = tail_lines[-12:]
                if "[1/5]" in ln:
                    _set_prog(15, "1/5 Keskin kareler & IMU taranıyor...")
                elif "[1b/5]" in ln:
                    _set_prog(22, "1b/5 Fotoğraf kümeleri ekleniyor...")
                elif "[2/5]" in ln:
                    _set_prog(30, "2/5 Kamera kalibrasyonu hazırlanıyor...")
                elif "[3/5]" in ln:
                    _set_prog(42, "3/5 GPU ALIKED + LightGlue eşleşiyor...")
                elif "LightGlue:" in ln:
                    _set_prog(62, ln[:80])
                elif "[4/5]" in ln:
                    _set_prog(78, "4/5 COLMAP + Cauchy Bundle Adjustment...")
                elif "TAMAMLANDI" in ln:
                    _set_prog(88, "5/5 Eksiklik analizi hazırlanıyor...")
            rc = proc.wait(timeout=900)
            if rc != 0:
                raise RuntimeError("\n".join(tail_lines)[-400:])
            recon_dir = session_dir / "recon_3d"
            _set_prog(92, "Eksiklik raporu & görsel kartlar üretiliyor...")
            subprocess.run([py, str(ROOT / "hybrid" / "analyze_completeness.py"), str(recon_dir)], capture_output=True, text=True, timeout=120)
            mf_p = session_dir / "session_manifest.json"
            sc_type = "space"
            if mf_p.is_file():
                try:
                    sc_type = "object" if json.loads(mf_p.read_text(encoding="utf-8")).get("sceneType") == "object" else "space"
                except Exception:
                    pass
            subprocess.run([py, str(ROOT / "hybrid" / "visual_gap_cards.py"), "--recon-dir", str(recon_dir), "--scene-type", sc_type], capture_output=True, text=True, timeout=120)
            with RECON_LOCK:
                RECON_JOBS[sid] = {**job, "status": "done", "pct": 100, "message": "3D oda + eksiklik kartları hazır!"}
        except Exception as exc:
            with RECON_LOCK:
                RECON_JOBS[sid] = {**job, "status": "error", "pct": 0, "message": str(exc)[:300]}

    threading.Thread(target=worker, daemon=True).start()
    return job


def _is_recon_dir(p: Path) -> bool:
    return p.is_dir() and (p.name.startswith("recon_3d") or p.name.startswith("recon_res_"))


def best_recon_dir(session_dir: Path) -> Path:
    """Pick the highest-scoring recon_3d* / recon_res_* directory (prefers scored sparse/0 models)."""
    candidates = [p for p in session_dir.iterdir() if _is_recon_dir(p)]
    if not candidates:
        return session_dir / "recon_3d"
    best = candidates[0]
    best_score = -1.0
    for c in sorted(candidates, reverse=True):
        cj = c / "completeness_report.json"
        if cj.is_file():
            try:
                sc = float(json.loads(cj.read_text(encoding="utf-8")).get("overall_score", 0.0))
                if sc > best_score:
                    best_score = sc
                    best = c
            except Exception:
                pass
        elif best_score < 0 and (c / "sparse" / "0").is_dir():
            best = c
    return best


def find_session_file(session_dir: Path, fname: str) -> Path | None:
    cand = (best_recon_dir(session_dir) / fname).resolve()
    if cand.is_file() and SESSIONS_DIR.resolve() in cand.parents:
        return cand
    for sub in sorted((p for p in session_dir.iterdir() if _is_recon_dir(p)), reverse=True):
        alt = (sub / fname).resolve()
        if alt.is_file() and SESSIONS_DIR.resolve() in alt.parents:
            return alt
    return None


def calibrate_session_metric(session_dir: Path, floor_to_ceiling_m: float) -> dict[str, Any]:
    """Scale session's best 3DGS .ply into real meters:
      - ODA_3DGS_METRIK.ply (OpenCV Y-down, aligned with sparse_metric/)
      - ODA_3DGS_SUPERSPLAT.ply (PlayCanvas Y-up, floor at Y=0, right-side up in SuperSplat!)"""
    if floor_to_ceiling_m <= 0 or floor_to_ceiling_m > 50:
        raise ValueError("Geçerli bir yükseklik değeri gir (ör. 2.70 metre).")
    ply_in = find_session_file(session_dir, "ODA_3DGS_TEMIZ.ply") or find_session_file(session_dir, "ODA_3DGS_MODELI.ply")
    if ply_in is None:
        raise FileNotFoundError("Önce 3DGS .ply modeli (ODA_3DGS_TEMIZ.ply) gerekli.")
    out_dir = ply_in.parent
    ply_out = out_dir / "ODA_3DGS_METRIK.ply"
    ply_ss_out = out_dir / "ODA_3DGS_SUPERSPLAT.ply"
    sparse_in = best_recon_dir(session_dir) / "sparse" / "0"
    if not sparse_in.is_dir():
        sparse_in = out_dir / "sparse" / "0"
    rep_path = out_dir / "metric_scale_report.json"

    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    if not Path(py).exists():
        py = sys.executable
    cmd = [py, str(ROOT / "hybrid" / "metric_scale.py"), "--ply-in", str(ply_in), "--ply-out", str(ply_out), "--floor-to-ceiling-m", str(floor_to_ceiling_m), "--level-gravity", "--report", str(rep_path)]
    if sparse_in.is_dir():
        cmd.extend(["--sparse-in", str(sparse_in), "--sparse-out", str(out_dir / "sparse_metric")])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout)[-400:])

    # Also emit Y-up floor-grounded PLY + <15MB .splat + .glb mesh for SuperSplat / Mobile / Blender / Unity!
    splat_out = out_dir / "ODA_3DGS_KOMPAKT.splat"
    glb_out = out_dir / "ODA_MESH.glb"
    if sparse_in.is_dir():
        cmd_ss = [py, str(ROOT / "hybrid" / "metric_scale.py"), "--sparse-in", str(sparse_in), "--ply-in", str(ply_in), "--ply-out", str(ply_ss_out), "--floor-to-ceiling-m", str(floor_to_ceiling_m), "--yup", "--ransac-floor"]
        subprocess.run(cmd_ss, capture_output=True, text=True, timeout=180)
    src_for_export = ply_ss_out if ply_ss_out.is_file() else ply_out
    if src_for_export.is_file():
        subprocess.run([py, str(ROOT / "hybrid" / "compress_splat.py"), str(src_for_export), str(splat_out), "--min-opacity", "0.08", "--max-gaussians", "440000"], capture_output=True, text=True, timeout=120)
        subprocess.run([py, str(ROOT / "hybrid" / "export_mesh.py"), str(src_for_export), str(glb_out), "--min-opacity", "0.25", "--max-surfels", "60000"], capture_output=True, text=True, timeout=120)

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["supersplat_ply"] = str(ply_ss_out) if ply_ss_out.is_file() else None
    rep["kompakt_splat"] = str(splat_out) if splat_out.is_file() else None
    rep["mesh_glb"] = str(glb_out) if glb_out.is_file() else None
    return rep


def is_allowed_origin(origin: str | None) -> bool:
    """Allow empty origin (direct/native) and strictly loopback / private-LAN origins; block public websites!"""
    if not origin:
        return True
    try:
        u = urllib.parse.urlparse(origin)
        if u.scheme not in ("http", "https"):
            return False
        host = (u.hostname or "").lower()
    except Exception:
        return False
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return False


DEMO_EXHIBITS = Path(__file__).resolve().parent / "museum_data" / "topkapi_demo_exhibits.json"


def load_session_exhibits(sdir: Path, demo: bool = False) -> tuple[dict, Path | None]:
    """A session's own exhibits, or an empty museum. The Topkapı sample is only ever used on explicit request
    (`?demo=1`), so its artefacts can never appear on the walls of a real scanned room."""
    src = DEMO_EXHIBITS if demo else sdir / "museum_exhibits.json"
    if src.is_file():
        data = json.loads(src.read_text(encoding="utf-8"))
        if not demo and isinstance(data, dict) and data.get("demo_template"):
            # Older versions saved the sample into real sessions: keep only what the curator added
            sample = {e["id"] for e in json.loads(DEMO_EXHIBITS.read_text(encoding="utf-8"))["exhibits"]} if DEMO_EXHIBITS.is_file() else set()
            own = [e for e in data.get("exhibits") or [] if isinstance(e, dict) and e.get("id") not in sample]
            data = {**data, "demo_template": False, "demo_note": "", "museum_title": "Taranan Oda", "museum_subtitle": "", "exhibits": own}
        return data, src
    return {"museum_title": "Taranan Oda", "museum_subtitle": "Henüz eser eklenmedi", "exhibits": []}, None


def wants_demo(query: str) -> bool:
    return urllib.parse.parse_qs(query).get("demo", ["0"])[0] == "1"


def resolve_floor_to_ceiling_m(session_dir: Path, recon_dir: Path) -> float:
    """Read real room ceiling height from metric_scale_report.json or session_manifest.json (no blind 2.70!)."""
    rep_p = recon_dir / "metric_scale_report.json"
    if rep_p.is_file():
        try:
            v = float(json.loads(rep_p.read_text(encoding="utf-8")).get("floor_to_ceiling_m") or 0.0)
            if 0.5 <= v <= 50.0:
                return v
        except Exception:
            pass
    mf_p = session_dir / "session_manifest.json"
    if mf_p.is_file():
        try:
            v = float(json.loads(mf_p.read_text(encoding="utf-8")).get("referenceScaleM") or 0.0)
            if 0.5 <= v <= 50.0:
                return v
        except Exception:
            pass
    return 2.70


def carve_session_floaters(session_dir: Path) -> dict[str, Any]:
    """One-click clean-up of a session PLY. Every deleting step is judged through the real cameras and undone
    when the photos match worse afterwards, so the button can never punch holes into walls."""
    ply_ss = find_session_file(session_dir, "ODA_3DGS_SUPERSPLAT.ply")
    # The un-levelled model still lies in the camera frame of sparse/0; only there can it be compared with the photos
    ply_cam = find_session_file(session_dir, "ODA_3DGS_TEMIZ.ply") or find_session_file(session_dir, "ODA_3DGS_MODELI.ply")
    src_ply = ply_cam or ply_ss
    if src_ply is None:
        raise FileNotFoundError("Temizlenecek 3DGS .ply dosyasi bulunamadi.")
    out_dir = src_ply.parent
    sparse_dir = out_dir / "sparse" / "0"
    img_dir = out_dir / "images"
    depths_dir = out_dir / "depths"
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    if not Path(py).exists():
        py = sys.executable
    can_check = ply_cam is not None and sparse_dir.is_dir() and img_dir.is_dir()

    def tool(name: str, *a: Any, timeout: int = 180) -> subprocess.CompletedProcess:
        return subprocess.run([py, str(ROOT / "hybrid" / name), *map(str, a)], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, env={**os.environ, "PYTHONUTF8": "1"})

    if can_check and (not depths_dir.is_dir() or not any(depths_dir.glob("*.npy"))):
        r_d = tool("depth_priors.py", img_dir, depths_dir, timeout=240)
        if r_d.returncode != 0:
            raise RuntimeError((r_d.stderr or r_d.stdout)[-300:])

    ply_out = out_dir / "ODA_3DGS_HAVASIZ_TEMIZ.ply"
    splat_out = out_dir / "ODA_3DGS_HAVASIZ_KOMPAKT.splat"
    glb_out = out_dir / "ODA_MESH.glb"
    audit_rep = out_dir / "audit_3dgs_report.json"
    real_h = resolve_floor_to_ceiling_m(session_dir, out_dir)
    gates: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="_temizlik_") as td:
        tmp = Path(td)
        cur = src_ply
        steps: list[tuple[str, str, list[Any]]] = []
        if can_check and any(depths_dir.glob("*.npy")):
            steps.append(("kamera_onu_boslugu", "space_carve.py", ["--sparse", sparse_dir, "--depths", depths_dir, "--margin-ratio", "0"]))
        steps.append(("hayalet_ve_kopuk_ada", "prune_ply.py", ["--min-opacity", "0.02", "--max-scale-mult", "60", "--remove-islands"] if can_check else ["--min-opacity", "0.005", "--max-scale-mult", "1e9"]))
        for i, (label, script, extra) in enumerate(steps):
            cand = tmp / f"aday_{i}.ply"
            r_s = tool(script, cur, cand, *extra)
            if r_s.returncode != 0 or not cand.is_file():
                gates.append({"step": label, "accepted": False, "reason": (r_s.stderr or r_s.stdout)[-200:]})
                continue
            if can_check:
                g_rep = tmp / f"kapi_{i}.json"
                r_g = tool("splat_render.py", "gate", cur, cand, "--data", out_dir, "--views", 8, "--long-side", 320, "--min-baseline", 12, "--report", g_rep, timeout=300)
                if r_g.returncode != 0 or not g_rep.is_file():
                    gates.append({"step": label, "accepted": False, "reason": (r_g.stderr or r_g.stdout)[-200:]})
                    continue
                g = json.loads(g_rep.read_text(encoding="utf-8"))
                gates.append({"step": label, "accepted": g["accepted"], "reason": g["reason"], "psnr_db": [g["before"]["psnr_db"], g["after"]["psnr_db"]], "hole_pct": [g["before"]["hole_pct"], g["after"]["hole_pct"]]})
                if not g["accepted"]:
                    continue
            else:
                gates.append({"step": label, "accepted": True, "reason": "fotograf/kamera yok: yalnizca gorunmeyen parcalar silindi"})
            cur = cand
        if can_check:
            # Audited here, in the camera frame, so the score includes how well the model matches the photos
            tool("audit_3dgs.py", cur, "--data", out_dir, "--report", audit_rep)
        if ply_cam is not None:
            r_r = tool("repair_ply.py", cur, ply_out, *(["--sparse", sparse_dir] if sparse_dir.is_dir() else []), "--target-frame", "ydown", "--floor-to-ceiling-m", real_h)
            if r_r.returncode != 0:
                raise RuntimeError((r_r.stderr or r_r.stdout)[-300:])
        else:
            shutil.copy2(cur, ply_out)

    subprocess.run([py, str(ROOT / "hybrid" / "compress_splat.py"), str(ply_out), str(splat_out), "--min-opacity", "0.02", "--max-gaussians", "380000"], capture_output=True, text=True, timeout=120)
    subprocess.run([py, str(ROOT / "hybrid" / "export_mesh.py"), str(ply_out), str(glb_out), "--min-opacity", "0.25", "--max-surfels", "60000"], capture_output=True, text=True, timeout=120)
    tsdf_glb = out_dir / "ODA_TSDF_MESH.glb"
    if sparse_dir.is_dir() and img_dir.is_dir() and depths_dir.is_dir() and any(depths_dir.glob("*.npy")):
        real_h = resolve_floor_to_ceiling_m(session_dir, out_dir)
        cmd_t = [py, str(ROOT / "hybrid" / "tsdf_mesh.py"), "--sparse", str(sparse_dir), "--images", str(img_dir), "--depths", str(depths_dir), "--out", str(tsdf_glb), "--floor-to-ceiling-m", str(real_h), "--voxel-res", "148", "--min-weight", "2.0"]
        masks_dir = out_dir / "masks"
        if masks_dir.is_dir():
            cmd_t.extend(["--masks", str(masks_dir)])
        subprocess.run(cmd_t, capture_output=True, text=True, timeout=180)
        if tsdf_glb.is_file():
            subprocess.run([py, str(ROOT / "hybrid" / "floorplan_svg.py"), str(tsdf_glb), str(out_dir / "ODA_KAT_PLANI.svg"), "--unseen", str(out_dir / "unseen_portals.json"), "--floor-to-ceiling-m", str(real_h)], capture_output=True, text=True, timeout=60)
    if not can_check:
        tool("audit_3dgs.py", ply_out, "--report", audit_rep)
    aud = json.loads(audit_rep.read_text(encoding="utf-8")) if audit_rep.is_file() else {}
    return {
        "ply_out": str(ply_out),
        "splat_out": str(splat_out),
        "glb_out": str(glb_out),
        "audit": aud,
        "quality_gates": gates,
    }


def list_sessions() -> list[dict[str, Any]]:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for d in sorted(SESSIONS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        rep_path = d / "cluster_report.json"
        zip_path = d / "session.zip"
        manifest_path = d / "session_manifest.json"
        v2_meta: dict[str, Any] = {"scene_type": "space", "dome_cells": None, "ref_scale_m": None, "video_codecs": [], "imu_samples_total": 0, "loop_closed": False, "device_profile": None}
        if manifest_path.is_file():
            try:
                mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                v2_meta["scene_type"] = "object" if mf.get("sceneType") == "object" else "space"
                v2_meta["dome_cells"] = mf.get("domeFilledCells")
                v2_meta["ref_scale_m"] = mf.get("referenceScaleM")
                v2_meta["device_profile"] = mf.get("deviceProfile")
                vids = mf.get("videos") or []
                v2_meta["video_codecs"] = sorted({str(v.get("codec") or "") for v in vids if v.get("codec")})
                v2_meta["imu_samples_total"] = sum(int(v.get("imuSamples") or 0) for v in vids)
                v2_meta["loop_closed"] = any(bool(v.get("loopClosed")) for v in vids)
            except Exception:
                pass
        recon_dir = best_recon_dir(d)
        comp_json = recon_dir / "completeness_report.json"
        has_viewer = find_session_file(d, "ODA_3D_ONIZLEME.html") is not None
        has_comp = find_session_file(d, "EKSIKLIK_ANALIZ_RAPORU.html") is not None
        has_sparse = (recon_dir / "sparse" / "0").is_dir()
        has_gap_cards = (recon_dir / "EKSIK_CEKIM_KARTLARI.html").is_file()
        gap_cards_count = None
        gap_rep = recon_dir / "visual_gap_cards" / "gap_cards_report.json"
        if gap_rep.is_file():
            try:
                gap_cards_count = len(json.loads(gap_rep.read_text(encoding="utf-8")).get("cards") or [])
            except Exception:
                pass
        director_summary = None
        dp_file = recon_dir / "director_plan.json"
        if dp_file.is_file():
            try:
                dp_obj = json.loads(dp_file.read_text(encoding="utf-8"))
                dec = dp_obj.get("decision") or {}
                director_summary = f"{int(dec.get('steps', 0)) // 1000}k/SH{dec.get('sh_degree', 3)}/{dp_obj.get('backend_used', 'rules').split(':')[0]}"
            except Exception:
                pass
        has_clean_ply = find_session_file(d, "ODA_3DGS_TEMIZ.ply") is not None
        has_metric_ply = find_session_file(d, "ODA_3DGS_METRIK.ply") is not None
        has_supersplat_ply = find_session_file(d, "ODA_3DGS_SUPERSPLAT.ply") is not None
        has_kompakt_splat = find_session_file(d, "ODA_3DGS_KOMPAKT.splat") is not None
        has_havasiz_splat = find_session_file(d, "ODA_3DGS_HAVASIZ_KOMPAKT.splat") is not None
        has_mesh_glb = find_session_file(d, "ODA_MESH.glb") is not None
        tsdf_glb_p = find_session_file(d, "ODA_TSDF_MESH.glb")
        has_tsdf_glb = tsdf_glb_p is not None
        tsdf_lite_p = find_session_file(d, "ODA_TSDF_MESH_LITE.glb")
        has_tsdf_lite_glb = tsdf_lite_p is not None
        tsdf_lite_mb = round(tsdf_lite_p.stat().st_size / 1048576, 2) if tsdf_lite_p else None
        has_floorplan_svg = find_session_file(d, "ODA_KAT_PLANI.svg") is not None
        has_masked_zip = find_session_file(d, "ODA_V2_ULTRA_MASKELI_HAZIR.zip") is not None
        has_v3_zip = find_session_file(d, "ODA_COLMAP_GSPLAT_V3_HAZIR.zip") is not None
        has_v2_zip = any(recon_dir.glob("ODA_COLMAP_GSPLAT*.zip"))
        with RECON_LOCK:
            job = RECON_JOBS.get(d.name)
        comp_score = None
        if comp_json.is_file():
            try:
                comp_score = json.loads(comp_json.read_text(encoding="utf-8")).get("overall_score")
            except Exception:
                pass
        size_mb = round(zip_path.stat().st_size / 1048576, 2) if zip_path.exists() else 0.0
        extra_meta = {
            "zip_mb": size_mb,
            "recon_name": recon_dir.name if recon_dir.is_dir() else None,
            "has_viewer": has_viewer,
            "has_comp_report": has_comp,
            "has_sparse": has_sparse,
            "has_gap_cards": has_gap_cards,
            "gap_cards_count": gap_cards_count,
            "director_summary": director_summary,
            "has_clean_ply": has_clean_ply,
            "has_metric_ply": has_metric_ply,
            "has_supersplat_ply": has_supersplat_ply,
            "has_kompakt_splat": has_kompakt_splat,
            "has_havasiz_splat": has_havasiz_splat,
            "has_mesh_glb": has_mesh_glb,
            "has_tsdf_glb": has_tsdf_glb,
            "has_tsdf_lite_glb": has_tsdf_lite_glb,
            "tsdf_lite_mb": tsdf_lite_mb,
            "has_floorplan_svg": has_floorplan_svg,
            "has_masked_zip": has_masked_zip,
            "has_v3_zip": has_v3_zip,
            "has_colmap_zip": has_v2_zip,
            "comp_score": comp_score,
            "recon_job": job,
            **v2_meta,
        }
        if rep_path.exists():
            try:
                data = json.loads(rep_path.read_text(encoding="utf-8"))
                data.update(extra_meta)
                items.append(data)
                continue
            except Exception:
                pass
        items.append(
            {
                "session_id": d.name,
                "analyzed_at": None,
                "photos": 0,
                "videos": 0,
                "clusters": 0,
                "blurry": 0,
                "weak_clusters": [],
                "cross_cluster_bridges": [],
                "ready_for_colab": False,
                **extra_meta,
            }
        )
    return items


def build_dashboard_html(app_url: str, https_enabled: bool) -> str:
    tls_note = (
        "Android Chrome ilk açılışta <b>\"Bağlantınız gizli değil\"</b> uyarısı gösterebilir: "
        "<b>Gelişmiş → Devam et</b> de. Bu yerel sertifika kamera ve jiroskop sensörleri için şarttır."
        if https_enabled
        else "⚠️ HTTP modunda çalışıyor. Telefonda canlı kamera/jiroskop için HTTPS önerilir."
    )
    return f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Hibrit 3D Yakala — PC Alıcı Paneli</title>
<style>
  :root {{ --bg:#0b0f17; --card:#131b2b; --line:#24324a; --txt:#e2e8f0; --muted:#94a3b8; --acc:#38bdf8; --ok:#10b981; --warn:#f59e0b; --bad:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); padding:20px; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  .top {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }}
  h1 {{ font-size:22px; margin:0; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px; margin-bottom:16px; }}
  .url-box {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; background:#09101c; border:1px solid var(--line); padding:10px 14px; border-radius:10px; margin-top:10px; }}
  .url-box code {{ color:#7dd3fc; font-size:15px; flex:1; word-break:break-all; }}
  button, a.btn {{ background:#1e293b; color:var(--txt); border:1px solid var(--line); padding:8px 13px; border-radius:9px; font-size:13px; font-weight:600; cursor:pointer; text-decoration:none; display:inline-flex; align-items:center; gap:6px; }}
  button.primary, a.btn.primary {{ background:#0284c7; border-color:#0284c7; color:#fff; }}
  .note {{ margin-top:10px; font-size:12px; color:#cbd5e1; line-height:1.45; }}
  .sess {{ border-top:1px solid var(--line); padding-top:14px; margin-top:14px; }}
  .sess:first-child {{ border-top:none; padding-top:0; margin-top:0; }}
  .row {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }}
  .b {{ font-size:12px; padding:4px 9px; border-radius:999px; background:#0f172a; border:1px solid var(--line); }}
  .b.ok {{ color:#6ee7b7; border-color:#065f46; }}
  .b.warn {{ color:#fde68a; border-color:#92400e; }}
  .b.bad {{ color:#fca5a5; border-color:#991b1b; }}
  .bridge-list {{ font-size:12px; color:var(--muted); margin-top:8px; line-height:1.5; }}
  .empty {{ color:var(--muted); font-size:14px; text-align:center; padding:26px 10px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1>Hibrit 3D Yakala — PC Alıcı Paneli</h1>
      <div class="sub">Telefonla aynı Wi-Fi ağındayken gelen oturumları anında doğrular ve Colab L4 için hazırlar.</div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <a class="btn" href="/">📱 Uygulamayı Aç</a>
      <a class="btn" href="/api/export_campus_html" title="Tüm 3D salonları tek çevrimdışı çok-salonlu kampüs HTML dosyasında birleştir">🏛 Kampüs HTML</a>
      <button onclick="loadSessions()">↻ Yenile</button>
    </div>
  </div>

  <div class="card">
    <div style="font-weight:700;font-size:15px;">1) Telefonunu Bağla</div>
    <div class="url-box">
      <code id="phoneUrl">{app_url}</code>
      <button class="primary" onclick="copyUrl()">Adresi Kopyala</button>
    </div>
    <div class="note">{tls_note}</div>
  </div>

  <div class="card">
    <div class="row">
      <div style="font-weight:700;font-size:15px;">2) Gelen Oturumlar (gelen_oturumlar/)</div>
      <span class="sub" id="countLbl">Yükleniyor...</span>
    </div>
    <div id="sessionsWrap" class="empty">Henüz oturum yok.</div>
  </div>
</div>

<!-- Küme Bilgi Havuzu & LLM Yönetmen Modalı -->
<div id="ctxModal" style="display:none;position:fixed;inset:0;background:rgba(2,6,14,0.82);z-index:50;align-items:center;justify-content:center;padding:16px;">
  <div style="background:#0f172a;border:1px solid #334155;border-radius:14px;padding:18px;width:min(640px,100%);max-height:90vh;overflow:auto;color:#e2e8f0;">
    <div class="row" style="margin-bottom:10px;">
      <strong style="font-size:16px;">🧠 Küme Bilgi Havuzu &amp; LLM Yönetmen</strong>
      <button onclick="closeCtxModal()">✕</button>
    </div>
    <div class="sub" id="ctxSidLbl" style="margin-bottom:10px;"></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;">
      <label class="sub">Tavan–taban yüksekliği (m)<br/><input id="ctxCeil" type="number" step="0.01" style="width:100%;margin-top:4px;padding:7px;border-radius:8px;border:1px solid #334155;background:#09101c;color:#fff;" placeholder="ör. 2.75" /></label>
      <label class="sub">En uzak 2 duvar arası (m)<br/><input id="ctxSpan" type="number" step="0.1" style="width:100%;margin-top:4px;padding:7px;border-radius:8px;border:1px solid #334155;background:#09101c;color:#fff;" placeholder="ör. 11.4" /></label>
    </div>
    <label class="sub">Karanlık / fotoğrafsız kapı ağızları<br/><input id="ctxDoors" type="text" style="width:100%;margin:4px 0 8px;padding:7px;border-radius:8px;border:1px solid #334155;background:#09101c;color:#fff;" placeholder="ör. 9. görseldeki sol kapı karanlık depo" /></label>
    <label class="sub">Ek saha notu<br/><textarea id="ctxNote" rows="2" style="width:100%;margin:4px 0 8px;padding:7px;border-radius:8px;border:1px solid #334155;background:#09101c;color:#fff;" placeholder="ör. Sağ duvarda boy aynası var, ışık loş"></textarea></label>
    <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-bottom:10px;">
      <label><input id="ctxMirror" type="checkbox" /> Ayna / cam var</label>
      <label><input id="ctxBlank" type="checkbox" /> Geniş düz beyaz duvar var</label>
      <label><input id="ctxHeritage" type="checkbox" checked /> Müze doğruluk kilidi (AI duvar uydurmasın)</label>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
      <button class="primary" onclick="saveCtxAndPlan('rules')">💾 Kaydet &amp; Kural Planı Üret</button>
      <input id="ctxApiBase" type="text" placeholder="Opsiyonel /v1 URL (Ollama / FreeLLMAPI)" style="flex:1;min-width:180px;padding:7px;border-radius:8px;border:1px solid #334155;background:#09101c;color:#fff;font-size:12px;" />
      <button onclick="saveCtxAndPlan('openai_compat')">🤖 LLM ile Planla</button>
    </div>
    <pre id="ctxOut" style="white-space:pre-wrap;background:#060a12;border:1px solid #1e293b;border-radius:10px;padding:10px;font-size:11.5px;max-height:280px;overflow:auto;color:#bae6fd;"></pre>
  </div>
</div>

<script>
async function copyUrl() {{
  const t = document.getElementById('phoneUrl').textContent.trim();
  try {{ await navigator.clipboard.writeText(t); alert('Kopyalandı: ' + t); }} catch {{ prompt('Adresi kopyala:', t); }}
}}

async function runRecon(id, btn) {{
  btn.disabled = true; btn.textContent = 'Başlatılıyor...';
  try {{
    const r = await fetch('/api/reconstruct/' + encodeURIComponent(id), {{ method: 'POST' }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    await loadSessions();
  }} catch (e) {{
    alert('3D başlatma hatası: ' + e.message);
    btn.disabled = false; btn.textContent = '🧠 Yerel 3D Çıkar';
  }}
}}

async function runMetricScale(id, defaultM, btn) {{
  const val = prompt('Tavan yüksekliği (metre) — 3DGS .ply gerçek metreye ölçeklenir:', defaultM || '2.70');
  if (!val) return;
  const num = parseFloat(val.replace(',', '.'));
  if (!Number.isFinite(num) || num <= 0) {{ alert('Geçerli bir sayı gir (ör. 2.70).'); return; }}
  btn.disabled = true; btn.textContent = 'Ölçekleniyor...';
  try {{
    const r = await fetch('/api/scale/' + encodeURIComponent(id), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ floor_to_ceiling_m: num }})
    }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    alert(`Metrik ölçek hazır! s=${{d.scale_factor}} (${{num}} m)`);
    await loadSessions();
  }} catch (e) {{
    alert('Ölçekleme hatası: ' + e.message);
    btn.disabled = false; btn.textContent = '📏 Metrik Ölçekle';
  }}
}}

async function runCarve(id, btn) {{
  btn.disabled = true; btn.textContent = 'Işın oyması sürüyor...';
  try {{
    const r = await fetch('/api/carve/' + encodeURIComponent(id), {{ method: 'POST' }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    const sc = d.audit && d.audit.air_cleanliness_score != null ? d.audit.air_cleanliness_score : '?';
    alert(`Işın oyması bitti! Hava temizlik skoru: ${{sc}}/100`);
    await loadSessions();
  }} catch (e) {{
    alert('Temizleme hatası: ' + e.message);
    btn.disabled = false; btn.textContent = '🧹 Işın Oymalı Temizle';
  }}
}}

async function runProposeExhibits(id, btn) {{
  if (!confirm('Bu oturumun 3D oda yüzeyinden otomatik eser noktaları önerilip kaydedilsin mi?')) return;
  btn.disabled = true; btn.textContent = 'Öneriliyor...';
  try {{
    const r = await fetch('/api/propose_exhibits/' + encodeURIComponent(id), {{ method: 'POST' }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    alert(`Otomatik kürasyon hazır! ${{d.audit?.count || 0}} eser noktası ve ${{d.audit?.photo_thumbs || 0}} fotoğraf kırpımı oluşturuldu.`);
    await loadSessions();
  }} catch (e) {{
    alert('Öneri hatası: ' + e.message);
    btn.disabled = false; btn.textContent = '✨ Nokta Öner';
  }}
}}

let _ctxSid = '';
function closeCtxModal() {{ document.getElementById('ctxModal').style.display = 'none'; }}
async function openCtxModal(id) {{
  _ctxSid = id;
  document.getElementById('ctxSidLbl').textContent = id;
  document.getElementById('ctxOut').textContent = 'Bilgi havuzu yükleniyor...';
  document.getElementById('ctxModal').style.display = 'flex';
  try {{
    const r = await fetch('/api/scene_context/' + encodeURIComponent(id));
    const d = await r.json();
    const n = d.user_notes || {{}};
    document.getElementById('ctxCeil').value = n.ceiling_height_m || '';
    document.getElementById('ctxSpan').value = n.max_wall_span_m || '';
    document.getElementById('ctxDoors').value = n.dark_doorways || '';
    document.getElementById('ctxNote').value = n.free_note || '';
    document.getElementById('ctxMirror').checked = Boolean(n.has_mirror);
    document.getElementById('ctxBlank').checked = Boolean(n.has_blank_walls);
    document.getElementById('ctxHeritage').checked = n.heritage_strict !== false;
    document.getElementById('ctxOut').textContent = JSON.stringify({{ risk_flags: d.risk_flags, est_scale_m_per_unit: d.est_scale_m_per_unit, sparse: d.sparse_geometry, coverage: d.coverage }}, null, 2);
  }} catch (e) {{
    document.getElementById('ctxOut').textContent = 'Hata: ' + e.message;
  }}
}}
async function saveCtxAndPlan(backend) {{
  const payload = {{
    ceiling_height_m: document.getElementById('ctxCeil').value,
    max_wall_span_m: document.getElementById('ctxSpan').value,
    dark_doorways: document.getElementById('ctxDoors').value,
    free_note: document.getElementById('ctxNote').value,
    has_mirror: document.getElementById('ctxMirror').checked,
    has_blank_walls: document.getElementById('ctxBlank').checked,
    heritage_strict: document.getElementById('ctxHeritage').checked,
    backend,
    api_base: document.getElementById('ctxApiBase').value.trim(),
  }};
  document.getElementById('ctxOut').textContent = 'Kaydediliyor ve plan hesaplanıyor...';
  try {{
    const r = await fetch('/api/director_plan/' + encodeURIComponent(_ctxSid), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(payload),
    }});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    document.getElementById('ctxOut').textContent = JSON.stringify(d, null, 2);
    await loadSessions();
  }} catch (e) {{
    document.getElementById('ctxOut').textContent = 'Hata: ' + e.message;
  }}
}}

async function runAnalyze(id, btn) {{
  btn.disabled = true; btn.textContent = 'Analiz ediliyor...';
  try {{
    const r = await fetch('/api/analyze/' + encodeURIComponent(id), {{ method: 'POST' }});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    await loadSessions();
  }} catch (e) {{
    alert('Hata: ' + e.message);
    btn.disabled = false; btn.textContent = 'Küme Analizi';
  }}
}}

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

async function loadSessions() {{
  const r = await fetch('/api/sessions');
  const list = await r.json();
  document.getElementById('countLbl').textContent = list.length + ' oturum';
  const wrap = document.getElementById('sessionsWrap');
  if (!list.length) {{
    wrap.className = 'empty';
    wrap.textContent = 'Henüz telefondan gönderilen bir oturum yok.';
    return;
  }}
  wrap.className = '';
  wrap.innerHTML = list.map(s => {{
    const weak = s.weak_clusters || [];
    const bridges = (s.cross_cluster_bridges || []).map(br => {{
      const ico = br.status === 'strong' ? '🟢' : br.status === 'weak' ? '🟡' : '🔴';
      return `${{ico}} ${{esc(br.from)}} ↔ ${{esc(br.to)}}: ${{br.best_matches}} RootSIFT eşleşmesi (${{esc(br.status)}})`;
    }}).join(' • ');
    return `<div class="sess">
      <div class="row">
        <div>
          <strong style="font-size:15px;">${{esc(s.session_id)}}</strong>
          <span class="sub" style="margin-left:8px;">${{esc(s.zip_mb || 0)}} MB • ${{esc(s.engine || 'hazır')}}</span>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          ${{s.has_tsdf_glb || s.has_havasiz_splat ? `<a class="btn primary" href="/museum/${{encodeURIComponent(s.session_id)}}" target="_blank" title="Tıklanabilir tarihçeli, 3 cihaz profilli + 2D Plan yedekli sanal müze">🏛 Sanal Müze</a><a class="btn" href="/api/export_museum_html/${{encodeURIComponent(s.session_id)}}?quality=lite" title="Tek dosya çevrimdışı akıllı tahta / WhatsApp HTML (~1 MB Smartboard LOD)">📦 Tahta HTML (~1MB)</a><a class="btn" href="/api/export_museum_html/${{encodeURIComponent(s.session_id)}}?quality=full" title="Yüksek detaylı tam mesh tek-dosya PC arşiv HTML">📦 PC Tam HTML</a><a class="btn" href="/api/export_museum_booklet/${{encodeURIComponent(s.session_id)}}" target="_blank" title="Yazdırılabilir A4 müze kitapçığı / PDF rehber">📄 PDF Rehber</a>` : ''}}
          ${{s.has_tsdf_glb ? `<button onclick="runProposeExhibits('${{esc(s.session_id)}}', this)" title="3D yüzey renk ve doku analizinden otomatik eser noktaları öner">✨ Nokta Öner</button>` : ''}}
          ${{s.has_tsdf_lite_glb ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_TSDF_MESH_LITE.glb" title="Akıllı tahta/mobil ultra-hafif QEM LOD .glb">⚡ LOD .glb (${{s.tsdf_lite_mb}} MB)</a>` : ''}}
          ${{s.has_havasiz_splat || s.has_kompakt_splat ? `<a class="btn primary" href="/viewer/${{encodeURIComponent(s.session_id)}}" target="_blank">🌐 3DGS İçinde Gez</a>` : ''}}
          ${{s.has_viewer ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_3D_ONIZLEME.html" target="_blank">🧊 Nokta Bulutu</a>` : ''}}
          ${{s.has_sparse || s.has_gap_cards ? `<a class="btn primary" href="/gap_cards/${{encodeURIComponent(s.session_id)}}/" target="_blank" title="Hangi görselin hangi köşesi eksik — siyah/beyaz görsel çekim kartları">🃏 Eksik Kartları${{s.gap_cards_count != null ? ' ('+s.gap_cards_count+')' : ''}}</a>` : ''}}
          ${{s.has_comp_report ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/EKSIKLIK_ANALIZ_RAPORU.html" target="_blank">📊 Eksiklik Raporu${{s.comp_score != null ? ' ('+s.comp_score+')' : ''}}</a>` : ''}}
          ${{s.has_clean_ply ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_3DGS_TEMIZ.ply" title="SuperSplat: File -> Import (Open DEĞİL!)">⬇ Temiz 3DGS .ply</a>` : ''}}
          ${{s.has_supersplat_ply ? `<a class="btn primary" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_3DGS_SUPERSPLAT.ply" title="SuperSplat: File -> Import (Open DEĞİL!)">⬇ SuperSplat .ply (Düz)</a>` : (s.has_metric_ply ? `<a class="btn primary" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_3DGS_METRIK.ply" title="SuperSplat: File -> Import (Open DEĞİL!)">⬇ Metrik .ply</a>` : '')}}
          ${{s.has_havasiz_splat ? `<a class="btn primary" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_3DGS_HAVASIZ_KOMPAKT.splat">✨ Havasız .splat (Işın Oymalı)</a>` : (s.has_kompakt_splat ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_3DGS_KOMPAKT.splat">⚡ Mobil .splat</a>` : '')}}
          ${{s.has_tsdf_glb ? `<a class="btn primary" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_TSDF_MESH.glb">🏛 Katı Oda Mesh (.glb)</a>` : ''}}
          ${{s.has_floorplan_svg ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_KAT_PLANI.svg" target="_blank">🗺️ Kat Planı (.svg)</a>` : ''}}
          ${{s.has_mesh_glb ? `<a class="btn" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_MESH.glb">🧊 Surfel .glb</a>` : ''}}
          ${{s.has_clean_ply ? `<button onclick="runMetricScale('${{esc(s.session_id)}}', '${{esc(s.ref_scale_m || '')}}', this)">📏 Metrik Ölçekle</button>` : ''}}
          ${{s.has_clean_ply ? `<button onclick="runCarve('${{esc(s.session_id)}}', this)">🧹 Işın Oymalı Temizle</button>` : ''}}
          ${{s.has_v3_zip ? `<a class="btn primary" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_COLMAP_GSPLAT_V3_HAZIR.zip">🚀 v3 Colab ZIP (33MB)</a><a class="btn" href="https://colab.research.google.com/github/muhammedaliaka/hibrit-3d-yakala/blob/main/colab/TEK_TIK_3DGS.ipynb" target="_blank">⚡ Colab L4 Aç</a><a class="btn" href="https://colab.research.google.com/github/muhammedaliaka/hibrit-3d-yakala/blob/main/colab/FEEDFORWARD_360_L4.ipynb" target="_blank" title="Opsiyonel 360° / dokusuz alan FeedForward L4 notebook">🌐 360°/FF L4</a>` : (s.has_masked_zip ? `<a class="btn primary" href="/api/recon_file/${{encodeURIComponent(s.session_id)}}/ODA_V2_ULTRA_MASKELI_HAZIR.zip">⬇ Ultra+Maskeli ZIP</a>` : '')}}
          ${{(s.videos > 0 || s.photos >= 4) && !(s.recon_job && s.recon_job.status === 'running') ? `<button onclick="runRecon('${{esc(s.session_id)}}', this)">🧠 Yerel 3D Çıkar</button>` : ''}}
          ${{s.recon_job && s.recon_job.status === 'running' ? `<span class="b warn">⏳ %${{s.recon_job.pct || 0}} — ${{esc(s.recon_job.message || 'Çalışıyor...')}}</span>` : ''}}
          <button onclick="openCtxModal('${{esc(s.session_id)}}')" title="Tavan/duvar ölçüsü, ayna/karanlık oda notu gir ve LLM/kural planını üret">🧠 Bilgi &amp; LLM</button>
          <button onclick="runAnalyze('${{esc(s.session_id)}}', this)">🔍 Küme Analizi</button>
          <a class="btn" href="/api/download/${{encodeURIComponent(s.session_id)}}">⬇ Ham ZIP</a>
        </div>
      </div>
      <div class="badges">
        <span class="b ${{s.scene_type === 'object' ? 'warn' : 'ok'}}">${{s.scene_type === 'object' ? '🍾 MODEL (Nesne)' : '🏛 MEKAN (Oda/Koridor)'}}</span>
        ${{s.device_profile ? `<span class="b ${{s.device_profile.tier === 'ULTRA' || s.device_profile.tier === 'PRO' ? 'ok' : 'warn'}}">${{s.device_profile.tier === 'ULTRA' ? '💎' : s.device_profile.tier === 'PRO' ? '🚀' : s.device_profile.tier === 'BALANCED' ? '⚡' : '🪶'}} ${{esc(s.device_profile.tierLabel || s.device_profile.tier)}} ${{s.device_profile.capScore != null ? s.device_profile.capScore + '/100' : ''}}${{s.device_profile.model ? ' • ' + esc(s.device_profile.model) : ''}}</span>` : ''}}
        ${{s.device_profile && s.device_profile.hasHardwareDepth ? `<span class="b ok">📡 ToF DEPTH16</span>` : ''}}
        ${{s.device_profile && s.device_profile.has4k60 ? `<span class="b ok">🎬 4K60</span>` : ''}}
        ${{s.device_profile && s.device_profile.hasTele ? `<span class="b ok">🔭 Tele</span>` : ''}}
        ${{s.device_profile && s.device_profile.hasOis ? `<span class="b ok">🛡️ OIS</span>` : ''}}
        ${{s.device_profile && s.device_profile.hasRaw ? `<span class="b ok">🎞 RAW</span>` : ''}}
        <span class="b ok">📷 ${{s.photos}} foto</span>
        <span class="b">🎥 ${{s.videos}} video</span>
        <span class="b">🗂 ${{s.clusters}} küme</span>
        <span class="b ${{s.blurry ? 'warn' : 'ok'}}">Bulanık: ${{s.blurry}}</span>
        ${{(s.video_codecs || []).length ? `<span class="b ok">🎬 ${{esc(s.video_codecs.join('/'))}}</span>` : ''}}
        ${{s.imu_samples_total > 0 ? `<span class="b ok">📡 ${{s.imu_samples_total}} IMU</span>` : ''}}
        ${{s.dome_cells != null ? `<span class="b ${{s.dome_cells >= 24 ? 'ok' : 'warn'}}">🌐 ${{s.dome_cells}}/36 kubbe</span>` : ''}}
        ${{s.loop_closed ? `<span class="b ok">🔁 Döngü Kapalı</span>` : ''}}
        ${{s.director_summary ? `<span class="b ok">🧠 Plan: ${{esc(s.director_summary)}}</span>` : ''}}
        ${{s.ref_scale_m ? `<span class="b ok">📏 Ref: ${{s.ref_scale_m}} m</span>` : ''}}
        <span class="b ${{weak.length ? 'bad' : 'ok'}}">${{weak.length ? '⚠️ ' + weak.length + ' zayıf/kopuk uyarı' : '✅ Bağlantılar sağlam'}}</span>
      </div>
      ${{s.has_supersplat_ply || s.has_clean_ply || s.has_metric_ply ? `<div class="bridge-list" style="color:#93c5fd;">💡 <strong>SuperSplat İpucu:</strong> <code>.ply</code> / <code>.splat</code> açarken <strong>File → Open değil</strong>, <strong>File → Import</strong> (veya sürükle-bırak) kullanın — <em>Open</em> yalnızca <code>.ssproj</code> ZIP dosyalarını okur.</div>` : ''}}
      ${{weak.length ? `<div class="bridge-list" style="color:#fca5a5;">Uyarı: ${{weak.map(esc).join(' | ')}}</div>` : ''}}
      ${{bridges ? `<div class="bridge-list">${{bridges}}</div>` : ''}}
    </div>`;
  }}).join('');
  schedulePoll(list);
}}

let _pollTimer = null;
function schedulePoll(list) {{
  if (_pollTimer) clearTimeout(_pollTimer);
  const busy = Array.isArray(list) && list.some(s => s.recon_job && s.recon_job.status === 'running');
  _pollTimer = setTimeout(loadSessions, busy ? 2000 : 8000);
}}
loadSessions();
</script>
</body>
</html>"""


class YakalaHandler(BaseHTTPRequestHandler):
    server_version = "Hibrit3DYakala/1.0"
    app_url = "http://127.0.0.1:8443"
    https_enabled = False
    _museum_lock = threading.Lock()
    _museum_cache: dict[Any, Any] = {}

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {fmt % args}")

    def _origin_ok(self) -> bool:
        return is_allowed_origin(self.headers.get("Origin"))

    def _cors(self) -> None:
        origin = self.headers.get("Origin")
        if origin and is_allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(self, code: int, payload: dict[str, Any] | list[Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, code: int, data: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, code: int, fpath: Path, content_type: str, extra: dict[str, str] | None = None) -> None:
        size = fpath.stat().st_size
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self._cors()
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        with open(fpath, "rb") as f:
            shutil.copyfileobj(f, self.wfile, length=1024 * 1024)

    def do_OPTIONS(self) -> None:
        if not self._origin_ok():
            self._send_json(403, {"error": "Harici origin engellendi"})
            return
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/api/") and not self._origin_ok():
            self._send_json(403, {"error": "Harici web sitesinden API erişimi engellendi"})
            return
        path = parsed.path

        if path == "/api/health":
            self._send_json(200, {"ok": True, "app": "Hibrit3DYakala", "url": self.app_url, "https": self.https_enabled})
            return

        if path == "/museum" or path.startswith("/museum/"):
            mp = Path(__file__).resolve().parent / "museum_viewer.html"
            if not mp.is_file():
                self._send_json(404, {"error": "museum_viewer.html bulunamadı"})
                return
            self._send_bytes(200, mp.read_bytes(), "text/html; charset=utf-8")
            return

        if path.startswith("/api/exhibits/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/exhibits/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                demo = wants_demo(parsed.query)
                raw_ex, src_file = load_session_exhibits(sdir, demo)
                unseen_p = find_session_file(sdir, "unseen_portals.json")
                glb_p = find_session_file(sdir, "ODA_TSDF_MESH.glb")
                rdir = glb_p.parent if glb_p else best_recon_dir(sdir)
                real_h = resolve_floor_to_ceiling_m(sdir, rdir)
                cache_key = (
                    sid,
                    str(src_file),
                    src_file.stat().st_mtime_ns if src_file else 0,
                    unseen_p.stat().st_mtime_ns if unseen_p else 0,
                    glb_p.stat().st_mtime_ns if glb_p and glb_p.is_file() else 0,
                    real_h,
                )
                with YakalaHandler._museum_lock:
                    cached = YakalaHandler._museum_cache.get(cache_key)
                if cached is not None:
                    self._send_json(200, cached)
                    return
                sys.path.insert(0, str(ROOT / "hybrid"))
                from export_museum_html import load_unseen_json
                from floorplan_svg import scale_source_for
                from museum_curator import validate_and_enrich_exhibits
                sp_dir = next((c for c in (rdir / "sparse" / "0", rdir / "sparse_metric") if c.is_dir()), None)
                im_dir = (rdir / "images") if (rdir / "images").is_dir() else None
                enriched = validate_and_enrich_exhibits(
                    raw_ex,
                    glb_path=glb_p,
                    reorder_tour=demo,
                    sparse_dir=sp_dir,
                    images_dir=im_dir,
                    floor_to_ceiling_m=real_h,
                    scale_source=scale_source_for(real_h),
                    unseen_data=load_unseen_json(unseen_p, None),
                )
                with YakalaHandler._museum_lock:
                    if len(YakalaHandler._museum_cache) > 16:
                        YakalaHandler._museum_cache.clear()
                    YakalaHandler._museum_cache[cache_key] = enriched
                self._send_json(200, enriched)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/api/export_campus_html":
            try:
                sys.path.insert(0, str(ROOT / "hybrid"))
                from museum_campus import export_campus_html
                demo = wants_demo(parsed.query)
                rooms_spec = []
                if SESSIONS_DIR.is_dir():
                    sessions_root = SESSIONS_DIR.resolve()
                    for d in sorted(SESSIONS_DIR.iterdir(), reverse=True):
                        if not d.is_dir() or sessions_root not in d.resolve().parents:
                            continue
                        glb_p = find_session_file(d, "ODA_TSDF_MESH.glb")
                        if glb_p is None:
                            continue
                        try:
                            raw_ex, src_f = load_session_exhibits(d, demo)
                        except (OSError, ValueError):
                            raw_ex, src_f = {"exhibits": []}, None
                        if src_f is None:
                            raw_ex["museum_title"] = d.name
                        unseen_p = find_session_file(d, "unseen_portals.json")
                        rooms_spec.append({
                            "id": d.name,
                            "label": str(raw_ex.get("museum_title") or d.name)[:48],
                            "glb_path": str(glb_p),
                            "exhibits_data": raw_ex,
                            "unseen_json": str(unseen_p) if unseen_p else None,
                            "floor_to_ceiling_m": resolve_floor_to_ceiling_m(d, glb_p.parent),
                        })
                if not rooms_spec:
                    self._send_json(404, {"error": "Kampüs paketi için en az 1 adet TSDF 3D oda (.glb) bulunmalı"})
                    return
                out_html = SESSIONS_DIR / "SANAL_MUZE_KAMPUS.html"
                with YakalaHandler._museum_lock:
                    export_campus_html(out_html, rooms_spec, smartboard_lite=True)
                self._send_file(200, out_html, "text/html; charset=utf-8", {"Content-Disposition": 'attachment; filename="SANAL_MUZE_KAMPUS.html"'})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/export_museum_booklet/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/export_museum_booklet/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                raw_ex, _ = load_session_exhibits(sdir, wants_demo(parsed.query))
                glb_p = find_session_file(sdir, "ODA_TSDF_MESH.glb")
                out_dir = best_recon_dir(sdir)
                out_html = out_dir / "SANAL_MUZE_KITAPCIK.html"
                sys.path.insert(0, str(ROOT / "hybrid"))
                from export_museum_booklet import export_museum_booklet_html
                real_h = resolve_floor_to_ceiling_m(sdir, glb_p.parent if glb_p else out_dir)
                with YakalaHandler._museum_lock:
                    export_museum_booklet_html(out_html, raw_ex, glb_path=glb_p, floor_to_ceiling_m=real_h, unseen_json=find_session_file(sdir, "unseen_portals.json"))
                self._send_file(200, out_html, "text/html; charset=utf-8")
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/export_museum_html/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/export_museum_html/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            qparams = urllib.parse.parse_qs(parsed.query)
            full_mesh = (qparams.get("quality", ["lite"])[0] == "full")
            try:
                raw_ex, _ = load_session_exhibits(sdir, wants_demo(parsed.query))
                glb_p = find_session_file(sdir, "ODA_TSDF_MESH.glb")
                out_dir = best_recon_dir(sdir)
                out_name = "SANAL_MUZE_TAM_DETAY.html" if full_mesh else "SANAL_MUZE_CEVRIMDISI.html"
                out_html = out_dir / out_name
                sys.path.insert(0, str(ROOT / "hybrid"))
                from export_museum_html import export_offline_museum_html
                real_h = resolve_floor_to_ceiling_m(sdir, glb_p.parent if glb_p else out_dir)
                splat_p = None if full_mesh else find_session_file(sdir, "ODA_3DGS_YUP.ply")
                with YakalaHandler._museum_lock:
                    export_offline_museum_html(
                        out_html,
                        raw_ex,
                        glb_path=glb_p,
                        max_embed_glb_mb=8.0,
                        smartboard_lite=not full_mesh,
                        floor_to_ceiling_m=real_h,
                        splat_ply=splat_p,
                        unseen_json=find_session_file(sdir, "unseen_portals.json"),
                    )
                self._send_file(200, out_html, "text/html; charset=utf-8", {"Content-Disposition": f'attachment; filename="{sid}_{out_name}"'})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/gap_cards/"):
            rest = path.removeprefix("/gap_cards/").strip("/")
            parts = rest.split("/")
            if not parts or not parts[0]:
                self._send_json(400, {"error": "Geçersiz oturum"})
                return
            sid = safe_filename(urllib.parse.unquote(parts[0]))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            rdir = best_recon_dir(sdir)
            if not rdir.is_dir():
                self._send_json(404, {"error": "Önce yerel 3D çıkarımı gerekli"})
                return
            if len(parts) == 1:
                if not path.endswith("/"):
                    self.send_response(302)
                    self.send_header("Location", f"/gap_cards/{urllib.parse.quote(sid)}/")
                    self.end_headers()
                    return
                html_p = rdir / "EKSIK_CEKIM_KARTLARI.html"
                if not html_p.is_file() and (rdir / "sparse" / "0").is_dir():
                    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
                    if not Path(py).exists():
                        py = sys.executable
                    sc_type = "space"
                    mf_p = sdir / "session_manifest.json"
                    if mf_p.is_file():
                        try:
                            sc_type = "object" if json.loads(mf_p.read_text(encoding="utf-8")).get("sceneType") == "object" else "space"
                        except Exception:
                            pass
                    with YakalaHandler._museum_lock:
                        if not html_p.is_file():
                            subprocess.run(
                                [py, str(ROOT / "hybrid" / "visual_gap_cards.py"), "--recon-dir", str(rdir), "--scene-type", sc_type],
                                capture_output=True, text=True, timeout=120,
                            )
                if not html_p.is_file():
                    self._send_json(404, {"error": "Eksik çekim kartları üretilemedi (sparse/0 eksik)"})
                    return
                self._send_file(200, html_p, "text/html; charset=utf-8")
                return
            if len(parts) == 3 and parts[1] == "visual_gap_cards":
                fname = safe_filename(urllib.parse.unquote(parts[2]))
                cards_root = (rdir / "visual_gap_cards").resolve()
                target = (cards_root / fname).resolve()
                if cards_root not in target.parents or not target.is_file() or target.suffix.lower() not in {".jpg", ".jpeg", ".png", ".json"}:
                    self._send_json(404, {"error": "Kart dosyası bulunamadı"})
                    return
                ctype = "application/json; charset=utf-8" if target.suffix.lower() == ".json" else ("image/png" if target.suffix.lower() == ".png" else "image/jpeg")
                self._send_file(200, target, ctype)
                return
            self._send_json(404, {"error": "Geçersiz kart yolu"})
            return

        if path == "/viewer" or path.startswith("/viewer/"):
            vp = Path(__file__).resolve().parent / "splat_viewer.html"
            if not vp.is_file():
                self._send_json(404, {"error": "splat_viewer.html bulunamadı"})
                return
            self._send_bytes(200, vp.read_bytes(), "text/html; charset=utf-8")
            return

        if path.startswith("/api/scene_context/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/scene_context/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                sys.path.insert(0, str(ROOT / "hybrid"))
                from scene_context import build_scene_context
                rdir = best_recon_dir(sdir)
                ctx = build_scene_context(rdir, session_dir=sdir, write_path=(rdir / "scene_context.json") if rdir.is_dir() else None)
                self._send_json(200, ctx)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/progress/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/progress/")))
            with RECON_LOCK:
                job = RECON_JOBS.get(sid) or {"session_id": sid, "status": "idle", "message": "Hazır"}
            self._send_json(200, job)
            return

        if path == "/api/jobs":
            with RECON_LOCK:
                self._send_json(200, list(RECON_JOBS.values()))
            return

        if path == "/api/sessions":
            self._send_json(200, list_sessions())
            return

        if path.startswith("/api/recon_file/"):
            rest = path.removeprefix("/api/recon_file/").split("/", 1)
            if len(rest) != 2:
                self._send_json(400, {"error": "Geçersiz dosya yolu"})
                return
            sid = safe_filename(urllib.parse.unquote(rest[0]))
            fname = safe_filename(urllib.parse.unquote(rest[1]))
            allowed = {
                "ODA_3D_ONIZLEME.html", "EKSIKLIK_ANALIZ_RAPORU.html", "EKSIK_CEKIM_KARTLARI.html", "ODA_3DGS_TEMIZ.ply", "ODA_3DGS_METRIK.ply", "ODA_3DGS_SUPERSPLAT.ply",
                "ODA_3DGS_SH0.ply", "ODA_3DGS_KOMPAKT.splat", "ODA_3DGS_HAVASIZ_TEMIZ.ply", "ODA_3DGS_HAVASIZ_KOMPAKT.splat", "ODA_MESH.glb", "ODA_TSDF_MESH.glb", "ODA_TSDF_MESH_LITE.glb", "ODA_KAT_PLANI.svg",
                "ODA_3DGS_MODELI.ply", "room_points.ply", "ODA_COLMAP_GSPLAT_HAZIR.zip",
                "ODA_COLMAP_GSPLAT_V2_HAZIR.zip", "ODA_COLMAP_GSPLAT_V3_HAZIR.zip", "ODA_V2_ULTRA_HAZIR.zip", "ODA_V2_ULTRA_MASKELI_HAZIR.zip", "ODA_V3_FUSED_HAZIR.zip",
                "completeness_report.json", "report.json", "metric_scale_report.json", "occlusion_preview.jpg", "occlusion_report.json",
                "scene_context.json", "director_plan.json", "director_critic.json", "unseen_portals.json", "repair_ply_report.json",
            }
            if fname not in allowed:
                self._send_json(403, {"error": "Bu dosya paylaşıma kapalı"})
                return
            sdir = (SESSIONS_DIR / sid).resolve()
            fpath = find_session_file(sdir, fname)
            if fpath is None:
                self._send_json(404, {"error": "Dosya bulunamadı"})
                return
            ctype = (
                "text/html; charset=utf-8" if fname.endswith(".html")
                else "application/json; charset=utf-8" if fname.endswith(".json")
                else "image/jpeg" if fname.endswith((".jpg", ".jpeg"))
                else "model/gltf-binary" if fname.endswith(".glb")
                else "image/svg+xml; charset=utf-8" if fname.endswith(".svg")
                else "application/octet-stream"
            )
            extra = {"Content-Disposition": f'attachment; filename="{fname}"'} if fname.endswith((".ply", ".zip")) else None
            self._send_file(200, fpath, ctype, extra)
            return

        if path.startswith("/api/download/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/download/")))
            zpath = (SESSIONS_DIR / sid / "session.zip").resolve()
            if not zpath.exists() or SESSIONS_DIR.resolve() not in zpath.parents:
                self._send_json(404, {"error": "ZIP bulunamadı"})
                return
            self._send_file(
                200,
                zpath,
                "application/zip",
                {"Content-Disposition": f'attachment; filename="{sid}.zip"'},
            )
            return

        if path in ("/pc", "/pc/"):
            html = build_dashboard_html(self.app_url, self.https_enabled).encode("utf-8")
            self._send_bytes(200, html, "text/html; charset=utf-8")
            return

        # Serve static PWA files from yakala_app/
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        file_path = (APP_DIR / rel).resolve()
        if APP_DIR.resolve() not in file_path.parents or not file_path.is_file():
            self._send_json(404, {"error": "Dosya bulunamadı"})
            return
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith(("text/", "application/javascript", "application/json", "application/manifest")):
            ctype += "; charset=utf-8"
        self._send_bytes(200, file_path.read_bytes(), ctype)

    def do_POST(self) -> None:
        if not self._origin_ok():
            self._send_json(403, {"error": "Harici web sitesinden POST erişimi engellendi"})
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/reconstruct/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/reconstruct/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            job = start_recon_job(sdir)
            self._send_json(202, job)
            return

        if path.startswith("/api/scale/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/scale/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 65536:
                    raise ValueError("Gecersiz govde boyutu")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                target_m = float(body.get("floor_to_ceiling_m") or 0.0)
            except Exception:
                self._send_json(400, {"error": "Geçersiz JSON veya yükseklik değeri"})
                return
            if target_m <= 0 and (sdir / "session_manifest.json").is_file():
                try:
                    mf = json.loads((sdir / "session_manifest.json").read_text(encoding="utf-8"))
                    target_m = float(mf.get("referenceScaleM") or 0.0)
                except Exception:
                    pass
            if target_m <= 0:
                target_m = 2.70
            try:
                rep = calibrate_session_metric(sdir, target_m)
                self._send_json(200, {"ok": True, **rep})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/exhibits/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/exhibits/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4194304:
                    raise ValueError("Geçersiz müze JSON boyutu (max 4 MB)")
                raw_ex = json.loads(self.rfile.read(length).decode("utf-8"))
                if isinstance(raw_ex, dict) and raw_ex.get("demo_template"):
                    raise ValueError("Örnek müze içeriği gerçek oturuma kaydedilmez")
                sys.path.insert(0, str(ROOT / "hybrid"))
                from export_museum_html import load_unseen_json
                from floorplan_svg import scale_source_for
                from museum_curator import validate_and_enrich_exhibits
                glb_p = find_session_file(sdir, "ODA_TSDF_MESH.glb")
                rdir = glb_p.parent if glb_p else best_recon_dir(sdir)
                real_h = resolve_floor_to_ceiling_m(sdir, rdir)
                sp_dir = next((c for c in (rdir / "sparse" / "0", rdir / "sparse_metric") if c.is_dir()), None)
                im_dir = (rdir / "images") if (rdir / "images").is_dir() else None
                enriched = validate_and_enrich_exhibits(
                    raw_ex, glb_path=glb_p, reorder_tour=False, sparse_dir=sp_dir, images_dir=im_dir, floor_to_ceiling_m=real_h,
                    scale_source=scale_source_for(real_h), unseen_data=load_unseen_json(find_session_file(sdir, "unseen_portals.json"), None),
                )
                ex_file = sdir / "museum_exhibits.json"
                tmp_file = sdir / "museum_exhibits.json.tmp"
                tmp_file.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_file.replace(ex_file)
                with YakalaHandler._museum_lock:
                    YakalaHandler._museum_cache.clear()
                self._send_json(200, enriched)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/propose_exhibits/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/propose_exhibits/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            glb_p = find_session_file(sdir, "ODA_TSDF_MESH.glb")
            if glb_p is None:
                self._send_json(404, {"error": "Öneri için önce 3D TSDF oda modeli (.glb) üretilmeli"})
                return
            try:
                sys.path.insert(0, str(ROOT / "hybrid"))
                from export_museum_html import load_unseen_json
                from floorplan_svg import scale_source_for
                from museum_curator import propose_museum_hotspots, validate_and_enrich_exhibits
                rdir = glb_p.parent
                real_h = resolve_floor_to_ceiling_m(sdir, rdir)
                sp_dir = next((c for c in (rdir / "sparse" / "0", rdir / "sparse_metric") if c.is_dir()), None)
                im_dir = (rdir / "images") if (rdir / "images").is_dir() else None
                prop = validate_and_enrich_exhibits(
                    propose_museum_hotspots(glb_p, max_hotspots=5), glb_path=glb_p, sparse_dir=sp_dir, images_dir=im_dir,
                    floor_to_ceiling_m=real_h, scale_source=scale_source_for(real_h),
                    unseen_data=load_unseen_json(find_session_file(sdir, "unseen_portals.json"), None),
                )
                ex_file = sdir / "museum_exhibits.json"
                tmp_file = sdir / "museum_exhibits.json.tmp"
                tmp_file.write_text(json.dumps(prop, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_file.replace(ex_file)
                with YakalaHandler._museum_lock:
                    YakalaHandler._museum_cache.clear()
                self._send_json(200, prop)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/carve/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/carve/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                rep = carve_session_floaters(sdir)
                self._send_json(200, {"ok": True, **rep})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/director_plan/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/director_plan/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 65536:
                    raise ValueError("Geçersiz gövde boyutu")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                sys.path.insert(0, str(ROOT / "hybrid"))
                from scene_context import build_scene_context, save_user_notes
                from llm_director import run_director
                save_user_notes(sdir, body)
                rdir = best_recon_dir(sdir)
                ctx = build_scene_context(rdir, session_dir=sdir, write_path=(rdir / "scene_context.json") if rdir.is_dir() else None)
                backend = str(body.get("backend") or "rules")
                if backend not in ("auto", "rules", "openai_compat"):
                    backend = "rules"
                res = run_director(
                    "plan",
                    ctx,
                    backend=backend,
                    api_base=str(body.get("api_base") or ""),
                    api_model=str(body.get("api_model") or ""),
                    cache_path=(rdir / "director_plan.ctx.zlib") if rdir.is_dir() else None,
                )
                if rdir.is_dir():
                    (rdir / "director_plan.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/analyze/"):
            sid = safe_filename(urllib.parse.unquote(path.removeprefix("/api/analyze/")))
            sdir = (SESSIONS_DIR / sid).resolve()
            if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
                self._send_json(404, {"error": "Oturum bulunamadı"})
                return
            report = analyze_session(sdir)
            self._send_json(200, report)
            return

        if path != "/api/upload":
            self._send_json(404, {"error": "Bilinmeyen endpoint"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Geçersiz Content-Length"})
            return

        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._send_json(413, {"error": f"Geçersiz boyut: {length} bayt"})
            return

        qs = urllib.parse.parse_qs(parsed.query)
        raw_name = qs.get("filename", ["yakala3d.zip"])[0]
        stem = Path(safe_filename(raw_name)).stem
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{stamp}_{stem[:40]}"
        session_dir = SESSIONS_DIR / session_id
        suffix_n = 2
        while session_dir.exists():
            session_id = f"{stamp}_{stem[:36]}_{suffix_n}"
            session_dir = SESSIONS_DIR / session_id
            suffix_n += 1
        session_dir.mkdir(parents=True, exist_ok=True)
        zip_path = session_dir / "session.zip"

        remaining = length
        with open(zip_path, "wb") as out:
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                out.write(chunk)
                remaining -= len(chunk)

        if remaining != 0:
            shutil.rmtree(session_dir, ignore_errors=True)
            self._send_json(400, {"error": "Yükleme yarıda kesildi"})
            return

        try:
            safe_extract_zip(zip_path, session_dir)
        except (zipfile.BadZipFile, ValueError) as exc:
            shutil.rmtree(session_dir, ignore_errors=True)
            self._send_json(400, {"error": f"Geçersiz ZIP: {exc}"})
            return

        report = analyze_session(session_dir)
        print(
            f"✅ Oturum alındı: {session_id} | "
            f"{report['photos']} foto, {report['videos']} video, "
            f"{report['clusters']} küme, {len(report['weak_clusters'])} uyarı"
        )
        self._send_json(200, {"ok": True, **report})


def start_udp_discovery(app_url: str, port: int, https_enabled: bool, udp_port: int = 8444) -> None:
    """Reply to LAN UDP broadcast beacons so the phone APK auto-discovers this PC in <1s."""
    def loop() -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", udp_port))
        except OSError as exc:
            print(f"ℹ️ UDP keşif portu açılamadı ({exc})")
            sock.close()
            return
        reply = json.dumps(
            {"ok": True, "app": "Hibrit3DYakala", "url": app_url, "port": port, "https": https_enabled}
        ).encode("utf-8")
        while True:
            try:
                data, addr = sock.recvfrom(512)
                if data.startswith(b"YAKALA3D_DISCOVER"):
                    sock.sendto(reply, addr)
            except OSError:
                break

    t = threading.Thread(target=loop, daemon=True)
    t.start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Hibrit 3D Yakala PC Alıcı Sunucusu")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--http-only", action="store_true", help="HTTPS kapalı başlat (test için)")
    args = parser.parse_args()

    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    lan_ip = detect_lan_ip()
    use_https = not args.http_only

    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((args.host, args.port), YakalaHandler)

    if use_https:
        try:
            cert_path, key_path = ensure_tls_cert(lan_ip)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        except Exception as exc:
            print(f"⚠️ TLS sertifikası oluşturulamadı ({exc}); HTTP moduna geçiliyor.")
            use_https = False

    proto = "https" if use_https else "http"
    app_url = f"{proto}://{lan_ip}:{args.port}"
    YakalaHandler.app_url = app_url
    YakalaHandler.https_enabled = use_https
    start_udp_discovery(app_url, args.port, use_https)

    print("=" * 64)
    print("  HIBRIT 3D YAKALA — PC ALICI SUNUCUSU HAZIR")
    print("=" * 64)
    print(f"  📱 Telefon uygulaması : {app_url}/")
    print(f"  💻 PC Kontrol Paneli  : {proto}://127.0.0.1:{args.port}/pc")
    print(f"  📂 Gelen oturumlar    : {SESSIONS_DIR}")
    if use_https:
        print("  ℹ️  Telefonda uyarı çıkarsa: Gelişmiş → Devam et")
    print("  Durdurmak için: Ctrl + C")
    print("=" * 64)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatılıyor...")
        httpd.server_close()


if __name__ == "__main__":
    main()
