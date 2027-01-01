"""v6.8 capture side: exposure plan, burst pick, photo gate, coverage and coach. Synthetic data only, no phone.

  python benchmarks/test_capture_v68.py

JavaScript runs in node. The Java class needs javac; without a JDK those checks are skipped and say so.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "yakala_app"
JAVA = ROOT / "android_apk" / "src" / "com" / "hibrit3d" / "yakala"


# ---------------------------------------------------------------- synthetic photos
def wall(seed: int, w: int = 1500, h: int = 1100) -> np.ndarray:
    """A painted wall with many flat patches (BGR). Bluish, so nothing in it can pass for skin."""
    r = np.random.default_rng(seed)
    im = np.full((h, w, 3), (185, 172, 160), np.uint8)
    for _ in range(420):
        x, y, s, g = int(r.integers(0, w)), int(r.integers(0, h)), int(r.integers(10, 80)), int(r.integers(40, 200))
        cv2.rectangle(im, (x, y), (x + s, y + int(r.integers(10, 80))), (min(255, g + 30), g, max(0, g - 15)), -1)
    return im


def with_hand(im: np.ndarray) -> np.ndarray:
    out, (h, w) = im.copy(), im.shape[:2]
    cv2.ellipse(out, (int(w * 0.8), h), (int(w * 0.22), int(h * 0.2)), 0, 0, 360, (118, 142, 205), -1)
    return cv2.GaussianBlur(out, (0, 0), w / 160)


def js_images() -> dict[str, np.ndarray]:
    scene = wall(1)
    crop = lambda x, y=0: scene[y : y + 960, x : x + 720]  # noqa: E731
    noise = np.random.default_rng(0).normal(0, 2, (960, 720, 3))
    return {
        "a": crop(0),
        "b": crop(250, 60),  # same wall, stepped aside
        "a_turned": cv2.rotate(scene[100:820, 0:960], cv2.ROTATE_90_CLOCKWISE),
        "other": wall(2)[:960, :720],
        "hand": with_hand(crop(0)),
        "blank": np.clip(np.full((960, 720, 3), 190.0) + noise, 0, 255).astype(np.uint8),
        "warm_wall": np.clip(np.full((960, 720, 3), (120.0, 160.0, 205.0)) + noise, 0, 255).astype(np.uint8),
    }


JS = r"""
const fs = require('fs'), path = require('path'), [app, tmp] = process.argv.slice(2);
let cur; global.window = {};
global.document = { createElement: () => ({ getContext: () => ({ drawImage() {}, getImageData: () => ({ data: cur }) }) }) };
for (const f of ['vision.js', 'matcher.js', 'capture_logic.js']) eval(fs.readFileSync(path.join(app, f), 'utf8'));
const V = window.VisionAnalyzer, M = window.FeatureMatcher, L = window.CaptureLogic, out = {}, img = {};
for (const n of JSON.parse(fs.readFileSync(path.join(tmp, 'names.json')))) {
  cur = fs.readFileSync(path.join(tmp, n + '.rgba'));
  img[n] = { ...V.analyzeFrame(null), features: M.fromGray(fs.readFileSync(path.join(tmp, n + '.gray')), 360, 480) };
}
const ycc = V.analyzePlanes(fs.readFileSync(path.join(tmp, 'a.ycc')));
out.texture = { blank: img.blank.textureScore, warm: img.warm_wall.textureScore, wall: img.a.textureScore };
out.hand = Object.fromEntries(Object.entries(img).map(([k, v]) => [k, v.fingerAlert]));
out.live = { score: V.compareDescriptors(ycc, img.a).direct, texture: Math.abs(ycc.textureScore - img.a.textureScore) };
out.links = { step: M.links(img.a.features, img.b.features), turned: M.links(img.a.features, img.a_turned.features),
  other: M.links(img.a.features, img.other.features), blank: M.links(img.a.features, img.blank.features) };

const sharp = { width: 2448, height: 3264, fxPx: 1467.5, edgeN: 500, edgeW20: 2.8, edgeW50: 3.5, motionBlurPx: 0.5, meanLuma: 120, darkShare: 0.02 };
const linked = { links: 60 }, gate = (c, o = {}) => L.gatePhoto({ capture: { ...sharp, ...c }, vision: img.a, overlap: linked, elev: 0, ...o }).reasons.join();
out.gate = {
  good: gate({}), blur: gate({ edgeW20: 4.5, edgeW50: 6.5 }), shake: gate({ edgeW50: 5, motionBlurPx: 4 }), sideways: gate({ edgeWorst: 14, motionBlurPx: 9 }), shadow: gate({ edgeWorst: 14 }), steadied: gate({ edgeWorst: 3.6, motionBlurPx: 9 }), focus: gate({ edgeW50: 5, focus: 'fail' }),
  plainCeiling: gate({ edgeN: 12, edgeW20: 9, edgeW50: 14, motionBlurPx: 4 }), noEdgesMeasured: gate({ edgeN: -1 }),
  bigSensor: gate({ width: 6120, height: 8160, edgeW20: 6, edgeW50: 8 }),
  dark: gate({ meanLuma: 45, darkShare: 0.35 }), feet: gate({}, { elev: -56 }), floorOk: gate({}, { elev: -45 }), mainLensFloor: gate({ fxPx: 2700 }, { elev: -56 }),
  hand: gate({}, { vision: img.hand }), apart: gate({}, { overlap: { links: 3 } }), detail: gate({}, { overlap: { links: 3 }, enforceOverlap: false }),
  first: gate({}, { overlap: { links: null } }), browser: L.gatePhoto({ capture: {}, vision: img.a, overlap: linked, elev: null }).reasons.join(),
  handFirst: L.gatePhoto({ capture: { ...sharp, edgeW20: 4.5, edgeW50: 6.5 }, vision: img.hand, overlap: linked, elev: 0 }).message === L.MESSAGES.hand,
  oneLine: Object.values(L.MESSAGES).every(m => m.length <= 72 && !m.includes('\n')) };

const aim = az => ({ az, elev: 0 });
let t = L.nextTry(null, aim(10), 'ultra'); const first = t.mayKeep;
t = L.nextTry(t, aim(14), 'ultra'); const second = t.mayKeep;
out.tries = { first, second, moved: L.nextTry(t, aim(60), 'ultra').mayKeep, lens: L.nextTry(t, aim(14), 'wide').mayKeep };

const photo = (n, az, x = {}) => ({ vision: img[n], telemetry: { camAzDeg: az, camElevDeg: x.elev || 0 }, intrinsics: { lens: x.lens || 'ultra' }, ...x });
const best = (n, az, list) => L.bestOverlap(img[n], aim(az), 'ultra', list, M.links, V.compareDescriptors).links;
out.overlap = { near: best('b', 20, [photo('a', 10)]), facingAway: best('b', 200, [photo('a', 10)]), otherLens: best('b', 20, [photo('a', 10, { lens: 'wide' })]),
  unlinked: best('b', 20, [photo('other', 10), photo('a', 10, { unlinked: true })]) };
const island = [photo('other', 10), photo('a', 15, { unlinked: true })], freed = L.relink(photo('b', 20), island, M.links);
out.relink = { freed: freed.length, now: island[1].unlinked, still: L.relink(photo('other', 20), [photo('a', 15, { unlinked: true })], M.links).length };

const old = (alphaDeg, pitchDeg, tiltDeg) => ({ telemetry: { alphaDeg, pitchDeg, tiltDeg } });
const row = p => { const g = L.coverageFromPhotos([p]).grid; return g.findIndex(r => r.some(v => v)); };
const ring = (elev, from = 0, to = 12, x = {}) => Array.from({ length: to - from }, (_, i) => photo('a', (from + i) * 30 + 15, { elev, ...x }));
const full = L.coverageFromPhotos([...ring(0), ...ring(35), ...ring(-35)]), part = L.coverageFromPhotos([...ring(0), ...ring(-35, 0, 6)]);
out.coverage = { leaning: row(old(0, 90, 80)), up: row(old(0, -40, 0)), down: row(old(0, 40, 0)), full: L.countGrid(full.grid).strong, fullGaps: L.coverageGaps(full.grid, full.startAz).length,
  part: L.coverageGaps(part.grid, part.startAz).map(g => g.text), forced: L.countGrid(L.coverageFromPhotos(ring(0, 0, 12, { forcedKeep: true })).grid),
  zenith: L.countGrid(L.coverageFromPhotos([photo('a', 0, { elev: 86 })]).grid).rows[0] };

let s = L.spinState(null, aim(0), 5); s = L.spinState(s, aim(35), 5);
out.spin = { still: L.spinWarning(s, 5, aim(35)), stepped: L.spinWarning(s, 6, aim(35)), small: L.spinWarning(L.spinState(L.spinState(null, aim(0), 5), aim(8), 5), 5, aim(8)) };
const step = x => L.nextStep({ sceneType: 'space', hasUltra: true, lens: 'ultra', skeletonGrid: full.grid, startAz: 15, skeletonPhotos: 80, detailPhotos: 0, ...x });
out.lens = { early: step({ lens: 'wide', skeletonGrid: L.emptyGrid(), skeletonPhotos: 0 }).action, detail: step({}).action, noUltra: step({ hasUltra: false, lens: 'wide', skeletonPhotos: 120 }).done, done: step({ lens: 'wide', detailPhotos: 40 }).done,
  passes: [L.passOf('space', true, 'ultra'), L.passOf('space', true, 'wide'), L.passOf('space', false, 'wide'), L.passOf('object', true, 'wide')].join() };
// A whole room, one photo at a time, doing what the bar says: when does each instruction start?
const walk = hasUltra => {
  const log = []; let lens = 'wide', wide = 0, near = 0;
  for (let n = 0; n <= 130; n++) {
    let i = step({ hasUltra, lens, skeletonPhotos: wide, detailPhotos: near });
    if (i.action && !i.done) { log.push(`${n}>${i.action}`); lens = i.action; i = step({ hasUltra, lens, skeletonPhotos: wide, detailPhotos: near }); }
    const text = i.text.replace(/ \(.*/, '');
    if (!log.length || log[log.length - 1].split('|')[1] !== text) log.push(`${n}|${text}`);
    if (i.done) break;
    if (hasUltra && lens === 'wide') near++; else wide++;
  }
  return log;
};
out.walk = { two: walk(true), one: walk(false), count: [step({ skeletonPhotos: 12 }).text, step({ skeletonPhotos: 52 }).text, step({ lens: 'wide', detailPhotos: 7 }).text],
  sideMissing: step({ skeletonPhotos: 60, skeletonGrid: part.grid }), video: step({ recording: true, skeletonPhotos: 0, loopClosed: true, detailPhotos: 40 }).done, goal: L.ROOM_GOAL };
const noon = Date.parse('2027-01-01T12:00:00Z'), shot = min => ({ ts: new Date(noon - min * 60000).toISOString() });
out.room = { yesterday: L.isOldRoom([shot(4000), shot(3990)], 0, noon), stillShooting: L.isOldRoom([shot(50), shot(2)], 0, noon), answered: L.isOldRoom([shot(4000)], noon - 60000, noon),
  askedLongAgo: L.isOldRoom([shot(4000)], noon - 3600000, noon), empty: L.isOldRoom([], 0, noon), noTime: L.isOldRoom([{}], 0, noon), clockBack: L.isOldRoom([shot(-600)], 0, noon),
  next: step({ lens: 'wide', detailPhotos: 40 }).action, object: step({ sceneType: 'object' }).action || '' };
const appSrc = fs.readFileSync(process.argv[2] + '/app.js', 'utf8').replace(/\r/g, ''), at = appSrc.indexOf('function confirmTap(');
let now = 1000, timer = null;
const confirmTap = at < 0 ? null : new Function('Date', 'setTimeout', 'clearTimeout', `${appSrc.slice(at, appSrc.indexOf('\n  }\n', at) + 5)}; return confirmTap;`)(
  { now: () => now }, fn => { timer = fn; return 1; }, () => { timer = null; });
const taps = waits => { // one tap after each wait; a wait over 4 s lets the question expire
  let deleted = 0; const seen = [], b = { textContent: '×', classList: { add() {}, remove() {} } };
  timer = null; confirmTap(b, () => 'Sil?', () => deleted++);
  for (const w of waits) { now += w; if (w > 4000 && timer) { const f = timer; timer = null; f(); } b.onclick(); seen.push(b.textContent); }
  return `${deleted} ${seen.join(',')}`;
};
out.confirm = confirmTap && { one: taps([0]), two: taps([0, 900]), bounce: taps([0, 120]), late: taps([0, 5000]) };
const say = x => { const i = L.pickInstruction({ rotSpeed: 0, vision: img.a, ...x }); return i && i.text; };
out.say = { calm: say({}), all: say({ rotSpeed: 90, faces: 1, feet: true, spin: true }), person: say({ faces: 1, spin: true }), spin: say({ spin: true }), wall: say({ vision: img.blank }), dark: say({ dark: true, brace: true }), noVision: say({ vision: null }) };
const e1 = L.lookFromEuler(0, 90, 0), e2 = L.lookFromEuler(270, 125, 0), e3 = L.lookFromEuler(0, 50, 0);
out.euler = [e1.az, e1.elev, e2.az, e2.elev, e3.elev].map(v => Math.round(v));
console.log(JSON.stringify(out));
"""

JAVA_TEST = r"""
import com.hibrit3d.yakala.CaptureMath;
import java.nio.ByteBuffer;
import java.nio.file.*;
public class CaptureMathTest {
  static void p(String k, Object v) { System.out.println(k + "=" + v); }
  static CaptureMath.ExposurePlan plan(double ms, int iso, double hand, double fx, int isoMax, boolean manual) {
    return CaptureMath.planExposure((long) (ms * 1e6), iso, 100, hand, CaptureMath.pxPerDeg(fx), 50, isoMax, 100_000L, 500_000_000L, manual);
  }
  static void show(String k, CaptureMath.ExposurePlan e) {
    p(k, String.format(java.util.Locale.US, "%.2f %d %.2f %b %.2f %s", e.expNs / 1e6, e.iso, e.blurPx, e.brace, e.underEv, e.mode));
  }
  public static void main(String[] a) throws Exception {
    show("dim", plan(30, 400, 3, 1467, 6400, true));
    show("bright", plan(2, 100, 3, 1467, 6400, true));
    show("fast", plan(30, 400, 12, 1467, 6400, true));
    show("tele", plan(30, 400, 3, 6000, 6400, true));
    show("darkSteady", plan(60, 1600, 0.5, 1467, 3200, true));
    show("darkShaky", plan(60, 1600, 9, 1467, 3200, true));
    show("noManual", plan(30, 400, 3, 1467, 6400, false));

    CaptureMath.GyroRing g = new CaptureMath.GyroRing(400);
    float spin = (float) Math.toRadians(100);
    for (int i = 0; i <= 200; i++) g.add(i * 2_000_000L, 0, i >= 100 && i < 110 ? spin : 0, 0);
    p("gyroBefore", g.rotationDeg(100_000_000L, 110_000_000L));
    p("gyroDuring", g.rotationDeg(200_000_000L, 220_000_000L));
    p("gyroRolling", g.worstRowDeg(180_000_000L, 10_000_000L, 30_000_000L));
    p("gyroMissing", g.rotationDeg(900_000_000L, 910_000_000L));

    int w = Integer.parseInt(a[1]), h = Integer.parseInt(a[2]);
    for (String n : new String[]{"sharp", "soft", "smear", "plain"}) {
      CaptureMath.EdgeStats s = CaptureMath.edgeStats(Files.readAllBytes(Paths.get(a[0], n + ".luma")), w, h);
      p("edge_" + n, String.format(java.util.Locale.US, "%d %.2f %.2f %.2f %.2f %.2f", s.n, s.w20, s.w50, s.score, s.best, s.worst));
    }
    p("pick", CaptureMath.pickBest(new double[]{20, 31, 30.8, 25}, new double[]{0.1, 1.2, 0.3, 0.1}) + " "
        + CaptureMath.pickBest(new double[]{10, 40, 20}, new double[]{0.1, 3, 0.1}) + " " + CaptureMath.pickBest(new double[]{0, 0, 0}, new double[]{2, -1, 0.4}));
    p("burst", CaptureMath.burstCount("LITE") + " " + CaptureMath.burstCount("BALANCED") + " " + CaptureMath.burstCount("ULTRA"));

    CaptureMath.ConvergenceTracker c = new CaptureMath.ConvergenceTracker(8, 700);
    int at = -1;
    for (int i = 0; i < 60 && at < 0; i++) if (c.feed(i < 20 ? 0 : 1, 1, i < 25 ? 100 + i * 10 : 340, i * 33L)) at = i;
    p("lockAt", at);
    CaptureMath.ZoneWatcher z = new CaptureMath.ZoneWatcher();
    z.onLocked(0);
    boolean early = z.feed(20, 0.8, 0, 2, 1000) || z.feed(20, 0.8, 0, 2, 2500);
    boolean fine = z.feed(120, 0, 0, 2, 4000) || z.feed(120, 0, 0, 2, 9000);
    boolean moving = z.feed(20, 0.8, 0, 60, 10000) || z.feed(20, 0.8, 0, 60, 12000);
    z.feed(20, 0.8, 0, 2, 13000);
    p("zone", early + " " + fine + " " + moving + " " + z.feed(20, 0.8, 0, 2, 14000));
    // {stops missing, live luma, shutter control}: both lenses face down on a table, a dim room, a window behind, no shutter control.
    p("tooDark", CaptureMath.tooDarkToLock(1.32, 74, true) + " " + CaptureMath.tooDarkToLock(0.32, 44, true) + " " + CaptureMath.tooDarkToLock(0.32, 80, true)
        + " " + CaptureMath.tooDarkToLock(0, 40, true) + " " + CaptureMath.tooDarkToLock(0, 12, false) + " " + CaptureMath.tooDarkToLock(0, 90, false));
    CaptureMath.StepCounter st = new CaptureMath.StepCounter();
    for (int i = 0; i < 100; i++) st.feed(0, 9.81 + 0.3 * Math.sin(i), 0, 5, i * 20L);
    int calm = st.steps();
    for (int i = 100; i < 300; i++) st.feed(0, 9.81 + (i % 30 == 0 ? 4 : 0), 0, 5, i * 20L);
    p("steps", calm + " " + st.steps());

    // 640x480 sensor frame, bright in its left third: upright (90 degrees clockwise) that is the top third.
    int W = 640, H = 480;
    ByteBuffer y = ByteBuffer.allocate(W * H), uv = ByteBuffer.allocate(W * H / 2 + 2);
    for (int i = 0; i < W * H; i++) y.put(i, (byte) (i % W < W / 3 ? 200 : 60));
    for (int i = 0; i < uv.capacity(); i++) uv.put(i, (byte) (i % 2 == 0 ? 100 : 160));
    ByteBuffer v = uv.duplicate(); v.position(1);
    byte[] out = new byte[160 * 120 * 3];
    CaptureMath.yccGrid(y, W, 1, uv, W, 2, v.slice(), W, 2, W, H, 90, out);
    p("grid", (out[80] & 255) + " " + (out[119 * 160 + 80] & 255) + " " + (out[19200 + 5000] & 255) + " " + (out[38400 + 5000] & 255));
    // Phone upright facing north, then leaning back by 40 degrees (camera looks up).
    double r = Math.toRadians(40);
    double[] n = CaptureMath.lookDirection(new float[]{1, 0, 0, 0, 0, -1, 0, 1, 0});
    double[] u = CaptureMath.lookDirection(new float[]{1, 0, 0, 0, (float) -Math.sin(r), (float) -Math.cos(r), 0, (float) Math.cos(r), (float) -Math.sin(r)});
    p("look", Math.round(n[0]) + " " + Math.round(n[1]) + " " + Math.round(n[2]) + " " + Math.round(u[0]) + " " + Math.round(u[1]));
    p("focal", Math.round(CaptureMath.focalPx(5.0, 6.0, 4000, 4000, 4000, 0)) + " " + Math.round(CaptureMath.focalPx(5.0, 6.0, 4000, 4000, 4000, 3400)) + " " + Math.round(CaptureMath.focalPx(5.0, 6.0, 4000, 4000, 4000, 900)));
  }
}
"""


def find_javac() -> str | None:
    cands = [shutil.which("javac"), *(str(Path(os.environ["JAVA_HOME"]) / "bin" / n) for n in ("javac", "javac.exe") if os.environ.get("JAVA_HOME")),
             *glob.glob(r"C:\Program Files\Microsoft\jdk-*\bin\javac.exe")]
    return next((c for c in cands if c and Path(c).exists()), None)


def run_js(tp: Path) -> dict:
    imgs = js_images()
    for n, im in imgs.items():
        rgba = cv2.cvtColor(cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGBA)
        (tp / f"{n}.rgba").write_bytes(rgba.tobytes())
        (tp / f"{n}.gray").write_bytes(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (360, 480), interpolation=cv2.INTER_AREA).tobytes())
    rgb = cv2.cvtColor(cv2.resize(imgs["a"], (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    planes = [0.299 * r + 0.587 * g + 0.114 * b, 128 - 0.1687 * r - 0.3313 * g + 0.5 * b, 128 + 0.5 * r - 0.4187 * g - 0.0813 * b]
    (tp / "a.ycc").write_bytes(np.clip(np.round(np.stack(planes)), 0, 255).astype(np.uint8).tobytes())
    (tp / "names.json").write_text(json.dumps(list(imgs)))
    (tp / "t.js").write_text(JS, encoding="utf-8")
    p = subprocess.run(["node", str(tp / "t.js"), str(APP), str(tp)], capture_output=True, text=True, encoding="utf-8", timeout=120)
    if p.returncode:
        raise RuntimeError(p.stderr[-800:])
    return json.loads(p.stdout)


def run_java(tp: Path, javac: str) -> dict[str, str]:
    im = cv2.GaussianBlur(cv2.cvtColor(wall(5, 1600, 1200), cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    k = np.zeros((25, 25), np.float32)
    k[12, :] = 1 / 25
    plain = np.clip(np.full(im.shape, 190.0) + np.random.default_rng(1).normal(0, 2, im.shape), 0, 255).astype(np.uint8)
    for n, a in {"sharp": im, "soft": cv2.GaussianBlur(im, (0, 0), 3.5), "smear": cv2.filter2D(im, -1, k), "plain": plain}.items():
        (tp / f"{n}.luma").write_bytes(a.tobytes())
    (tp / "CaptureMathTest.java").write_text(JAVA_TEST, encoding="utf-8")
    subprocess.run([javac, "-encoding", "UTF-8", "-d", str(tp / "cls"), str(JAVA / "CaptureMath.java"), str(tp / "CaptureMathTest.java")], check=True, capture_output=True, timeout=120)
    java = str(Path(javac).with_name("java.exe" if javac.endswith(".exe") else "java"))
    p = subprocess.run([java, "-cp", str(tp / "cls"), "CaptureMathTest", str(tp), "1600", "1200"], check=True, capture_output=True, text=True, timeout=120)
    return dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)


def run(record, tp: Path) -> None:
    tp = Path(tp) / "capture_v68"
    tp.mkdir(parents=True, exist_ok=True)

    def check(name: str, ok: bool, detail) -> None:
        record("v68_cekim " + name.replace(":", " -"), bool(ok), detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False))

    o = run_js(tp)
    t = o["texture"]
    check("bos duvar dokusuz, desenli duvar dokulu", t["blank"] < 18 and t["warm"] < 18 and t["wall"] > 40, t)
    check("el uyarisi yalniz elde", o["hand"].pop("hand") and not any(o["hand"].values()), o["hand"])
    check("canli YUV karesi fotografla ayni olculuyor", o["live"]["score"] > 0.98 and o["live"]["texture"] <= 3, o["live"])
    k = o["links"]
    check("eslestirici ortak yuzeyi buluyor, yabanciyi baglamiyor", k["step"] >= 30 and k["turned"] >= 8 and k["other"] < 8 and k["blank"] < 8, k)
    g = o["gate"]
    want = {"good": "", "blur": "blur", "shake": "shake", "sideways": "shake", "shadow": "", "steadied": "", "focus": "focus", "plainCeiling": "", "noEdgesMeasured": "", "bigSensor": "", "dark": "dark",
            "feet": "feet", "floorOk": "", "mainLensFloor": "", "hand": "hand", "apart": "overlap", "detail": "", "first": "", "browser": "",
            "handFirst": True, "oneLine": True}
    check("kabul/ret kapisi (duz tavan bulanik sayilmaz)", g == want, {n: (g.get(n), v) for n, v in want.items() if g.get(n) != v} or f"{len(want)} durum")
    check("iki retten sonra saklama hakki, yer/lens degisince sifirlanir", o["tries"] == {"first": False, "second": True, "moved": False, "lens": False}, o["tries"])
    v = o["overlap"]
    check("ortusme: ters yone bakan, baska lens ve kopuk kare sayilmaz", v["near"] >= 30 and v["facingAway"] == 0 and v["otherLens"] is None and v["unlinked"] < 8, v)
    check("kopuk kare kopru fotografla baglanir", o["relink"] == {"freed": 1, "now": False, "still": 0}, o["relink"])
    c = o["coverage"]
    check("kapsama egime gore duzeltilir ve eksikleri soyler",
          (c["leaning"], c["up"], c["down"], c["full"], c["fullGaps"]) == (1, 0, 2, 36, 0) and c["part"][0] == "Tavan hiç çekilmedi" and len(c["part"]) == 2
          and c["forced"]["strong"] == 0 and c["forced"]["weak"] == 12 and c["zenith"] == 12, c)
    check("yerinde donus uyarisi", o["spin"] == {"still": True, "stepped": False, "small": False}, o["spin"])
    check("lens sirasi: once genis, sonra ana lens", o["lens"] == {"early": "ultra", "detail": "wide", "noUltra": True, "done": True, "passes": "skeleton,detail,skeleton,object"}, o["lens"])
    w = o["walk"]
    at = lambda log: [(x.split("|")[0], x.split("|")[1].split(":")[0]) if "|" in x else x for x in log]
    check("oda hedefi 120 kare: iki genis tur, sonra yakin cekim", at(w["two"]) == ["0>ultra", ("0", "1. tur, göğüs hizası"), ("40", "2. tur, baş hizası"), "80>wide", ("80", "Ayrıntı"), ("120", "Çekim tamam. Yeni oda için dokun.")]
          and at(w["one"]) == [("0", "1. tur, göğüs hizası"), ("40", "2. tur, baş hizası"), ("80", "Ayrıntı"), ("120", "Çekim tamam. Yeni oda için dokun.")] and w["goal"] == 120, w)
    check("sayac her turda 40'a sayar, eksik yon varken tur bitmez", [x[x.rindex("("):] for x in w["count"]] == ["(12/40)", "(12/40)", "(7/40)"]
          and "done" not in w["sideMissing"] and "tavan" in w["sideMissing"]["text"] and w["video"] is True, w)
    check("eski cekim duruyorsa sorar, cekim surerken ya da cevaptan sonra sormaz", o["room"] == {"yesterday": True, "stillShooting": False, "answered": False, "askedLongAgo": True,
          "empty": False, "noTime": False, "clockBack": False, "next": "room", "object": ""}, o["room"])
    s = o["say"]
    check("tek seferde tek yonerge, oncelik sirali", s["calm"] is None and s["noVision"] is None and s["all"].startswith("Çok hızlı") and "biri var" in s["person"]
          and "adım yana" in s["spin"] and "Düz duvar" in s["wall"], s)
    check("silmek iki dokunus ister, titreyen parmak silmez", o["confirm"] == {"one": "0 Sil?", "two": "1 Sil?,×", "bounce": "0 Sil?,Sil?", "late": "0 Sil?,Sil?"}, o["confirm"])
    check("karanlik uyarisi cekimden once gelir", s["dark"].startswith("Çok karanlık"), s["dark"])
    check("tarayici yon acilari", o["euler"] == [0, 0, 90, 35, -40], o["euler"])

    # release consistency and capture rules that only exist as Android calls
    ctl, man = (JAVA / "NativeCamera2Controller.java").read_text(encoding="utf-8"), (ROOT / "android_apk" / "AndroidManifest.xml").read_text(encoding="utf-8")
    sw, html = (APP / "sw.js").read_text(encoding="utf-8"), (APP / "index.html").read_text(encoding="utf-8")
    core, tags = re.findall(r"'\./([\w.]+)'", sw), re.findall(r'<script src="([\w.]+)"', html)
    check("surum ve cevrimdisi dosya listesi tutarli", 'versionCode="28"' in man and 'versionName="3.7.0"' in man and "yakala-3d-v22" in sw
          and "Hibrit3DYakalaAPK/3.7.0" in (JAVA / "MainActivity.java").read_text(encoding="utf-8")
          and all((APP / f).exists() for f in core) and set(tags) <= set(core), ", ".join(tags))
    still = ctl[ctl.index("ImageFormat.JPEG, CaptureMath.burstCount") :][:1400]
    check("odak asla dondurulmuyor, seri cekimde kare dusmuyor", "CONTROL_AF_MODE_OFF" not in ctl and "acquireNextImage" in still and "acquireLatestImage" not in still
          and "captureBurst(" in ctl and "deviceTier) + 2" in still, "AF acik, ImageReader = seri + 2")
    video = ctl[ctl.index("videoBuilder = req;") :][:400]
    check("video isigi izler: foto kilidi kayda tasinmaz", "if (autoLock) aeAwLock = false;" in video.split("applyPhotogrammetryControls(req)")[0], "yalniz renk kilitli")

    check("telefon puani lensle dusmez", "capScore = Math.max(capScore, computeCapabilityScore(" in ctl, "en iyi lensin puani kalir")
    check("isik kilidi karanlikta kurulmaz, cekim de onu beklemez", re.search(r"if \(settled && !tooDark\) lockExposureNow\(\);", ctl) and "!aeAwLock && !tooDark &&" in ctl, "kilit ve bekleme ayni kosulda")
    css, app_js = (APP / "styles.css").read_text(encoding="utf-8"), (APP / "app.js").read_text(encoding="utf-8")
    rule = lambda sel: css[css.index("\n" + sel + " {") :].split("}", 1)[0]
    tools = re.findall(r'id="(\w+)"', html[html.index('class="hud-right"') : html.index('id="recIndicator"')])
    check("uyari cikinca dugmeler yerinden oynamaz", "position: absolute" in rule(".alert-banner") and all("top: 72px" in rule(x) for x in (".hud-left", ".hud-right"))
          and tools[-1] == "qualityToggleBtn", " ".join(tools))
    check("galeri kucuk resimleri yalniz gorununce yukler, silme dugmeleri onaylidir", 'loading="lazy"' in app_js and app_js.count("confirmTap(") == 5
          and not re.search(r"clearSessionBtn'\)\.onclick", app_js), f"{app_js.count('confirmTap(')} kullanim")
    switch = app_js[app_js.index("async function switchRoom(") :].split("\n  }\n", 1)[0]
    check("yeni oda eskisini silmez: saklama ve bosaltma tek islemde", switch.count("db.transaction(") == 1 and switch.index("`room:") < switch.index("'current'")
          and "DELETE" not in switch and "deleteMedia" not in switch and re.search(r"shutterBtn'\)\.onclick = \(\) => \{\s+if \(roomUndecided\(\)\) return;", app_js), "once sakla, sonra bosalt")
    srv = (JAVA / "LocalBridgeServer.java").read_text(encoding="utf-8")
    check("galeri tam boy fotograf acmaz", app_js.count("thumbUrl(") == 2 and '"1".equals(q.get("thumb"))' in srv and "inSampleSize" in srv, "kucuk resim telefonda uretilir")
    check("hayalet kare yalniz ayni lensten gelir", re.search(r"ghostPhoto = [^;]*lensOf\(lastPhoto\) === cam2State\.lens", app_js), "baska lensin karesi hizalamayi yaniltir")
    javac = find_javac()
    if not javac:
        check("Java pozlama/seri/jiroskop", True, "ATLANDI: javac bulunamadi, Java testleri calismadi")
        return
    j = run_java(tp, javac)
    e = {n: j[n].split() for n in ("dim", "bright", "fast", "tele", "darkSteady", "darkShaky", "noManual")}
    ms, iso, blur, brace = (lambda n: float(e[n][0])), (lambda n: int(e[n][1])), (lambda n: float(e[n][2])), (lambda n: e[n][3] == "true")
    check("Java pozlama plani", ms("dim") == 10 and iso("dim") == 1200 and not brace("dim") and ms("bright") == 2 and iso("bright") == 100
          and ms("fast") < 10 and ms("tele") < 10 and all(blur(n) <= 1.51 for n in e if n != "noManual")
          and ms("darkSteady") == 30 and brace("darkSteady") and brace("darkShaky") and float(e["darkShaky"][4]) > 0.5 and e["noManual"][5] == "auto" and brace("noManual"),
          {n: j[n] for n in e})
    check("Java jiroskop yalniz pozlama anini sayiyor", float(j["gyroBefore"]) == 0 and abs(float(j["gyroDuring"]) - 2) < 0.05 and 0.9 < float(j["gyroRolling"]) < 1.05
          and float(j["gyroMissing"]) == -1, {n: j[n] for n in j if n.startswith("gyro")})
    d = {n: [float(x) for x in j["edge_" + n].split()] for n in ("sharp", "soft", "smear", "plain")}
    check("Java tam cozunurluk netlik", d["sharp"][0] >= 60 and d["sharp"][2] < 4 and d["soft"][2] > 5.4 and d["smear"][3] < d["sharp"][3] and d["smear"][5] > 10 > 5 > d["sharp"][5]
          and d["plain"][0] < 60, d)
    check("Java en net kare secimi", j["pick"] == "2 1 2" and j["burst"] == "4 5 6", j["pick"] + " / " + j["burst"])
    calm, walked = map(int, j["steps"].split())
    check("Java isik kilidi, bolge ve adim", 30 <= int(j["lockAt"]) <= 40 and j["zone"] == "false false false true" and calm == 0 and walked >= 5,
          f"kilit karesi {j['lockAt']}, bolge {j['zone']}, adim {j['steps']}")
    check("Java karanlikta isik ve renk kilitlenmez", j["tooDark"] == "true true false false true false", j["tooDark"])
    top, bottom, cb, cr = map(int, j["grid"].split())
    check("Java canli kare, yon ve odak uzakligi", top > 190 and bottom < 70 and (cb, cr) == (100, 160) and j["look"] == "0 0 0 0 40" and j["focal"] == "3333 3400 3333",
          f"{j['grid']} / {j['look']} / {j['focal']}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    res: list[bool] = []
    with tempfile.TemporaryDirectory() as td:
        run(lambda n, ok, d: (res.append(ok), print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}", flush=True)), Path(td))
    sys.exit(0 if all(res) else 1)
