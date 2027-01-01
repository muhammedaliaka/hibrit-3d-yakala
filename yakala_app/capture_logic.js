/* Capture decisions without DOM or camera: photo gate, coverage, gaps, coach and the single live instruction.
 * Runs in the APK, in the browser and in node tests. */
window.CaptureLogic = (() => {
  const RAD = Math.PI / 180;
  const ROWS = ['Tavan', 'Göz hizası', 'Zemin'];
  const LIMITS = {
    // Edge widths in pixels on a 3264 px long photo; scaled for other sizes.
    refLong: 3264, minEdges: 60, blurW20: 3.8, blurW50: 5.4, shakenW50: 4.8, shakePx: 3,
    // Below this luma with this share of near-black pixels, walls carry no usable detail.
    darkMean: 62, darkShare: 0.25,
    // Consistent feature matches needed with at least one photo that looks roughly the same way.
    minLinks: 8, goodLinks: 30, neighbourDeg: 60, maxNeighbours: 12,
    // Frame edge this far below the horizon always contains the photographer's own feet.
    feetDeg: 99,
    maxTries: 2, rowDeg: 18, spinDeg: 30, spinPhotos: 2,
    // One room takes about a quarter of an hour; photos this much older belong to a room that was left.
    roomGapMs: 30 * 60 * 1000
  };

  // Photos for one room: two walks with the wide lens (chest, then head height), then one close walk with the main lens.
  const GOALS = { round: 40, detail: 40 };
  const ROOM_GOAL = GOALS.round * 2 + GOALS.detail;

  const MESSAGES = {
    hand: 'Elin kadrajda. Parmağını alt kenardan çek, tekrar çek.',
    feet: 'Ayakların kadrajda. Telefonu biraz yukarı kaldır, tekrar çek.',
    dark: 'Çok karanlık. Işığı aç ya da aydınlık tarafa dön, tekrar çek.',
    shake: 'Bulanık: elin oynadı. Kollarını gövdene yasla, tekrar çek.',
    focus: 'Bulanık: netleyemedi. Yarım adım geri git, tekrar çek.',
    blur: 'Bulanık çıktı. Telefonu iki elle sabit tut, tekrar çek.',
    overlap: 'Önceki karelerden koptun. Biraz geri dön, yarısı ortak olsun.'
  };

  function dir(azDeg, elevDeg) {
    const c = Math.cos(elevDeg * RAD);
    return [c * Math.sin(azDeg * RAD), c * Math.cos(azDeg * RAD), Math.sin(elevDeg * RAD)];
  }

  function angleBetween(a, b) {
    const x = dir(a.az, a.elev), y = dir(b.az, b.elev);
    return Math.acos(Math.max(-1, Math.min(1, x[0] * y[0] + x[1] * y[1] + x[2] * y[2]))) / RAD;
  }

  function signedAngle(a) {
    return ((a + 540) % 360 + 360) % 360 - 180;
  }

  /* Look direction from browser deviceorientation angles (W3C Z-X-Y order). */
  function lookFromEuler(alpha, beta, gamma) {
    const a = alpha * RAD, b = beta * RAD, g = gamma * RAD;
    const m13 = Math.cos(a) * Math.sin(g) + Math.sin(a) * Math.sin(b) * Math.cos(g);
    const m23 = Math.sin(a) * Math.sin(g) - Math.cos(a) * Math.sin(b) * Math.cos(g);
    const m33 = Math.cos(b) * Math.cos(g);
    const m31 = -Math.cos(b) * Math.sin(g), m32 = Math.sin(b);
    return {
      az: ((Math.atan2(-m13, -m23) / RAD) + 360) % 360,
      elev: Math.asin(Math.max(-1, Math.min(1, -m33))) / RAD,
      roll: Math.hypot(m31, m32) < 0.35 ? 0 : Math.atan2(m31, m32) / RAD
    };
  }

  /* Camera direction of a saved photo. Older sessions only stored pitch and tilt: combine them, because pitch alone
   * reads "ceiling" or "floor" whenever the phone leans sideways. */
  function aimOf(photo) {
    const t = photo && photo.telemetry;
    if (!t) return null;
    if (Number.isFinite(t.camAzDeg) && Number.isFinite(t.camElevDeg)) return { az: t.camAzDeg, elev: t.camElevDeg };
    if (!Number.isFinite(t.alphaDeg) || !Number.isFinite(t.pitchDeg) || photo.source === 'gallery') return null;
    const elev = -Math.asin(Math.cos((t.tiltDeg || 0) * RAD) * Math.sin(t.pitchDeg * RAD)) / RAD;
    return { az: t.alphaDeg, elev };
  }

  function lensOf(photo) {
    return (photo && photo.intrinsics && photo.intrinsics.lens) || 'wide';
  }

  /* Strongest link to a saved photo of the same lens that looks the same way. Photos facing another way do not count:
   * on a repeating wall they match by accident. Likely neighbours go first and a strong link ends the search.
   * links: FeatureMatcher.links, similarity: quick colour-grid score used only for the order. */
  function bestOverlap(vision, aim, lens, photos, links, similarity) {
    const pool = photos.filter(p => !p.unlinked && lensOf(p) === lens && p.vision && p.vision.features);
    if (!pool.length || !vision.features) return { links: null, similarity: 0, direct: 0, candidates: 0 };
    const near = pool.filter(p => {
      const a = aim && aimOf(p);
      return !a || angleBetween(a, aim) <= LIMITS.neighbourDeg;
    });
    const ranked = near.map((p, i) => {
      const c = similarity(vision, p.vision);
      return { p, c, rank: i >= near.length - 3 ? 2 + i / near.length : c.score };
    }).sort((x, y) => y.rank - x.rank);
    const out = { links: 0, similarity: 0, direct: 0, candidates: near.length };
    for (const r of ranked) {
      out.similarity = Math.max(out.similarity, r.c.score);
      out.direct = Math.max(out.direct, r.c.direct);
    }
    for (const r of ranked.slice(0, LIMITS.maxNeighbours)) {
      out.links = Math.max(out.links, links(vision.features, r.p.vision.features));
      if (out.links >= LIMITS.goodLinks) break;
    }
    return out;
  }

  function overlapHealth(ov) {
    if (ov.links == null) return { level: 'root', label: 'İlk fotoğraf (Kök)', bestIntra: 1, bestBridge: null };
    const base = { bestIntra: ov.similarity, bestBridge: null, links: ov.links };
    if (ov.direct > 0.97) return { level: 'warn', label: 'Neredeyse aynı kare: biraz yana kay', ...base };
    if (ov.links >= LIMITS.goodLinks) return { level: 'good', label: 'Güçlü örtüşme', ...base };
    if (ov.links >= LIMITS.minLinks) return { level: 'warn', label: 'Zayıf örtüşme: bir ara kare iyi olur', ...base };
    return { level: 'danger', label: 'Önceki karelerden kopuk', ...base };
  }

  /* A photo kept without overlap stays out of later comparisons until a linked photo connects it; returns those freed. */
  function relink(photo, photos, links) {
    const freed = [], queue = photo.unlinked ? [] : [photo];
    while (queue.length) {
      const a = queue.pop(), aim = aimOf(a);
      for (const u of photos) {
        if (!u.unlinked || lensOf(u) !== lensOf(a) || !u.vision || !u.vision.features || !a.vision.features) continue;
        const ua = aimOf(u);
        if (aim && ua && angleBetween(aim, ua) > LIMITS.neighbourDeg) continue;
        if (links(a.vision.features, u.vision.features) < LIMITS.minLinks) continue;
        u.unlinked = false;
        freed.push(u);
        queue.push(u);
      }
    }
    return freed;
  }

  /* Reads blur from full-resolution edges. Plain walls and ceilings have too few edges to judge and are never blurry. */
  function blurVerdict(c) {
    const k = Math.max(c.width || 0, c.height || 0) / LIMITS.refLong || 1;
    if (!(c.edgeN >= LIMITS.minEdges)) return null;
    const w20 = c.edgeW20 / k, w50 = c.edgeW50 / k;
    const shaken = c.motionBlurPx / k > LIMITS.shakePx;
    const soft = w20 >= LIMITS.blurW20 && w50 >= LIMITS.blurW50;
    // A sideways smear leaves the edges along it sharp, so with proven movement the widest direction counts too.
    if (shaken && Math.max(w50, (c.edgeWorst || 0) / k) >= LIMITS.shakenW50) return 'shake';
    if (c.focus === 'fail' && w50 >= LIMITS.shakenW50) return 'focus';
    return soft ? 'blur' : null;
  }

  function feetInFrame(elev, halfVerticalFovDeg) {
    return Number.isFinite(elev) && halfVerticalFovDeg > 0 && halfVerticalFovDeg - elev >= LIMITS.feetDeg;
  }

  function halfFov(width, height, fxPx) {
    return fxPx > 0 ? Math.atan(Math.max(width || 0, height || 0) / 2 / fxPx) / RAD : 0;
  }

  /* capture: measurements reported by the camera (may be null in the browser), vision: analyzeFrame result,
   * overlap: bestOverlap result, enforceOverlap: false for detail and object photos. */
  function gatePhoto({ capture, vision, overlap, elev, enforceOverlap = true }) {
    const c = capture || {}, v = vision || {};
    const reasons = [];
    if (v.fingerAlert) reasons.push('hand');
    if (feetInFrame(elev, halfFov(c.width, c.height, c.fxPx))) reasons.push('feet');
    const luma = Number.isFinite(c.meanLuma) && c.meanLuma > 0 ? c.meanLuma : v.meanLuma;
    const dark = Number.isFinite(c.darkShare) ? luma < LIMITS.darkMean && c.darkShare >= LIMITS.darkShare : v.exposureLabel === 'dark';
    if (dark) reasons.push('dark');
    const blur = blurVerdict(c);
    if (blur) reasons.push(blur);
    if (enforceOverlap && overlap && overlap.links != null && overlap.links < LIMITS.minLinks) reasons.push('overlap');
    return { ok: !reasons.length, reasons, message: reasons.length ? MESSAGES[reasons[0]] : '' };
  }

  /* Two rejections in a row at the same place let the user keep the photo; aiming elsewhere starts again. */
  function nextTry(prev, aim, lens) {
    const moved = !prev || prev.lens !== lens || (aim && prev.aim && angleBetween(prev.aim, aim) > 30);
    const count = moved ? 1 : prev.count + 1;
    return { count, aim: moved ? aim : prev.aim, lens, mayKeep: count >= LIMITS.maxTries };
  }

  function emptyGrid() {
    return [0, 1, 2].map(() => new Array(12).fill(0));
  }

  function rowOf(elev) {
    return elev > LIMITS.rowDeg ? 0 : elev < -LIMITS.rowDeg ? 2 : 1;
  }

  /* 12 x 3 direction grid from saved photos: 2 = covered, 1 = only a doubtful photo, 0 = missing. */
  function coverageFromPhotos(photos) {
    const grid = emptyGrid();
    let startAz = null;
    for (const p of photos) {
      const a = aimOf(p);
      if (!a) continue;
      if (startAz == null) startAz = a.az;
      const q = p.forcedKeep || p.unlinked ? 1 : 2;
      const row = rowOf(a.elev);
      // Near the zenith or nadir one photo spans several compass sectors.
      const half = Math.abs(a.elev) >= 60 ? Math.min(180, 15 / Math.max(0.05, Math.cos(a.elev * RAD))) : 0;
      for (let s = 0; s < 12; s++) {
        const inside = half ? Math.abs(signedAngle(s * 30 + 15 - a.az)) <= half : Math.floor((((a.az % 360) + 360) % 360) / 30) === s;
        if (inside && grid[row][s] < q) grid[row][s] = q;
      }
    }
    return { grid, startAz };
  }

  function mergeGrids(a, b) {
    return a.map((row, r) => row.map((v, s) => Math.max(v, b[r][s])));
  }

  function countGrid(grid) {
    const rows = grid.map(r => r.filter(v => v === 2).length);
    return { rows, strong: rows[0] + rows[1] + rows[2], weak: grid.reduce((n, r) => n + r.filter(v => v === 1).length, 0) };
  }

  const SIDES = ['ön', 'sağ', 'arka', 'sol'];

  /* Missing sides per row, named relative to the first photo. A side counts as missing when at most one of its three
   * sectors is covered. */
  function coverageGaps(grid, startAz) {
    const out = [];
    for (const r of [1, 0, 2]) {
      if (grid[r].every(v => v < 2)) {
        out.push({ row: r, sides: SIDES.slice(), text: r === 1 ? 'Göz hizası hiç çekilmedi' : `${ROWS[r]} hiç çekilmedi` });
        continue;
      }
      const have = [0, 0, 0, 0], all = [0, 0, 0, 0];
      for (let s = 0; s < 12; s++) {
        const side = Math.floor((((s * 30 + 15 - (startAz || 0) + 45) % 360) + 360) % 360 / 90);
        all[side]++;
        if (grid[r][s] === 2) have[side]++;
      }
      const sides = SIDES.filter((_, i) => all[i] && have[i] <= 1);
      if (sides.length) out.push({ row: r, sides, text: `${ROWS[r]}: ${sides.length === 4 ? 'çoğu yön' : `${sides.join(', ')} taraf`} eksik` });
    }
    return out;
  }

  /* Rotation without stepping aside gives no depth. Feed after every saved photo. */
  function spinState(prev, aim, steps) {
    if (!prev || !aim || steps !== prev.steps) return { steps, aim, photos: 1, spin: 0 };
    return { ...prev, photos: prev.photos + 1, spin: Math.max(prev.spin, angleBetween(prev.aim || aim, aim)) };
  }

  function spinWarning(s, steps, liveAim) {
    if (!s || steps !== s.steps || s.photos < LIMITS.spinPhotos) return false;
    const live = liveAim && s.aim ? angleBetween(s.aim, liveAim) : 0;
    return Math.max(s.spin, live) >= LIMITS.spinDeg;
  }

  function passOf(sceneType, hasUltra, lens) {
    if (sceneType === 'object') return 'object';
    return !hasUltra || lens === 'ultra' ? 'skeleton' : 'detail';
  }

  /* True when the stored photos are from an earlier visit. keptAt: when the user last said "same room". */
  function isOldRoom(shots, keptAt, now) {
    const last = Math.max(0, ...shots.map(s => Date.parse(s.ts) || 0));
    return last > 0 && now - Math.max(last, keptAt || 0) > LIMITS.roomGapMs;
  }

  /* What to shoot next, and which lens it needs. action: what a tap on the instruction does, a lens id or 'room'. */
  function nextStep({ sceneType, hasUltra, lens, skeletonGrid, startAz, skeletonPhotos, detailPhotos, recording, loopClosed }) {
    const { rows } = countGrid(skeletonGrid);
    if (sceneType === 'object') {
      if (rows[1] < 10) return { text: `Nesnenin çevresinde adım adım dön (${rows[1]}/12)` };
      if (rows[2] < 8) return { text: `Yukarıdan bakarak çevresini dön (${rows[2]}/12)` };
      if (rows[0] < 6) return { text: `Alçaktan bakarak çevresini dön (${rows[0]}/12)` };
      return { text: 'Nesne tamam. Bitirebilirsin.', done: true };
    }
    const covered = rows[1] >= 10 && rows[0] >= 6 && rows[2] >= 6;
    const wide = GOALS.round * 2, more = n => (n < GOALS.round ? ` (${n}/${GOALS.round})` : '');
    if (!covered || (!recording && skeletonPhotos < wide)) {
      if (hasUltra && lens !== 'ultra' && !recording) return { text: 'Önce geniş çekim: dokun, 0.6x lense geç', action: 'ultra' };
      const n = recording ? '' : more(skeletonPhotos);
      if (rows[1] < 10) return { text: recording ? `1/3 Duvar boyunca yavaş yürü (${rows[1]}/12)` : `1. tur, göğüs hizası: duvar boyunca her adımda dur, çek${n}` };
      if (rows[0] < 6) return { text: `Telefonu 35° yukarı kaldır, tavanı çek${n}` };
      if (rows[2] < 6) return { text: `Telefonu 35° aşağı eğ, zemini çek${n}` };
      const gap = coverageGaps(skeletonGrid, startAz)[0];
      if (gap) return { text: gap.text };
      if (n) return { text: `1. tur, göğüs hizası: her adımda dur, çek${n}` };
      return { text: `2. tur, baş hizası: telefonu kaldır, aynı yolu yürü${more(skeletonPhotos - GOALS.round)}` };
    }
    if (recording && !loopClosed) return { text: 'Başladığın köşeye yürü, turu kapat' };
    // Without a second lens the close photos are counted with the wide ones.
    const near = hasUltra ? detailPhotos : skeletonPhotos - wide;
    if (!recording && near < GOALS.detail) {
      if (hasUltra && lens === 'ultra') return { text: 'Geniş çekim tamam: dokun, 1x lensle ayrıntıya geç', action: 'wide' };
      return { text: `Ayrıntı: duvar, kapı ve tabloları 1-2 m'den dik çek (${near}/${GOALS.detail})` };
    }
    return { text: 'Çekim tamam. Yeni oda için dokun.', done: true, action: 'room' };
  }

  /* One instruction at a time: the first problem that applies wins. */
  function pickInstruction(s) {
    const v = s.vision || {};
    if (s.rotSpeed > 70) return { level: 'danger', text: 'Çok hızlı dönüyorsun. Dur, yavaşla.' };
    if (s.thermal >= 3) return { level: 'danger', text: 'Telefon çok ısındı. Kısa bir mola ver.' };
    if (v.fingerAlert) return { level: 'danger', text: 'Elin kadrajda. Parmağını alt kenardan çek.' };
    if (s.distanceM > 0.05 && s.distanceM < 0.65) return { level: 'warn', text: 'Çok yakınsın. Bir adım geri git.' };
    if (s.feet) return { level: 'warn', text: 'Ayakların kadrajda. Telefonu biraz yukarı kaldır.' };
    if (s.faces > 0) return { level: 'warn', text: 'Kadrajda biri var. Çıkmasını bekle.' };
    if (s.rotSpeed > 35) return { level: 'warn', text: 'Biraz yavaşla.' };
    if (v.exposureLabel === 'dark' || s.dark) return { level: 'warn', text: 'Çok karanlık. Işığı aç ya da aydınlık tarafa dön.' };
    if (s.brace) return { level: 'warn', text: 'Ortam loş. Kollarını gövdene yasla, nefesini tut, çek.' };
    if (s.spin) return { level: 'warn', text: 'Yerinde dönüyorsun. Bir adım yana kay, sonra çek.' };
    if (v.exposureLabel === 'bright') return { level: 'warn', text: 'Işık patlıyor. Pencereden biraz yana dön.' };
    if (Math.abs(s.roll || 0) > 22 && Math.abs(s.roll) < 60) return { level: 'warn', text: 'Telefon yamuk. Çizgiye göre düz tut.' };
    if (v.textureScore < 18) return { level: 'warn', text: 'Düz duvar. Köşe, kapı ya da tablo da kadraja girsin.' };
    if (s.error) return { level: 'warn', text: s.error };
    return null;
  }

  return {
    LIMITS, ROOM_GOAL, MESSAGES, angleBetween, lookFromEuler, aimOf, lensOf, bestOverlap, overlapHealth, relink, blurVerdict, feetInFrame,
    halfFov, gatePhoto, nextTry, emptyGrid, rowOf, coverageFromPhotos, mergeGrids, countGrid, coverageGaps, spinState,
    spinWarning, passOf, isOldRoom, nextStep, pickInstruction
  };
})();
