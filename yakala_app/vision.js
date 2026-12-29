/* Real-time on-device vision quality & cluster compatibility analyzer.
 * Computes:
 *  - Laplacian sharpness variance (blur / motion-blur detection)
 *  - Exposure health (over/under-exposed pixel ratio)
 *  - Multi-scale spatial luminance + gradient descriptor for overlap & cluster link scoring
 *  - Patch-based shift-tolerant overlap (handles camera rotation / pan between shots!)
 */
window.VisionAnalyzer = (() => {
  const workCanvas = document.createElement('canvas');
  const W = 160;
  const H = 120;
  workCanvas.width = W;
  workCanvas.height = H;
  const ctx = workCanvas.getContext('2d', { willReadFrequently: true });
  const TEXTURE_GAIN = 4;

  function lumaStats(gray, cb, cr) {
    let dark = 0, bright = 0, sum = 0;
    for (let i = 0; i < gray.length; i++) {
      const g = gray[i];
      sum += g;
      if (g < 18) dark++;
      else if (g > 242) bright++;
    }
    return { gray, cb, cr, mean: sum / gray.length, darkRatio: dark / gray.length, brightRatio: bright / gray.length };
  }

  function extractFrame(source) {
    ctx.drawImage(source, 0, 0, W, H);
    const { data } = ctx.getImageData(0, 0, W, H);
    const gray = new Float32Array(W * H);
    const cb = new Float32Array(W * H);
    const cr = new Float32Array(W * H);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      const r = data[p], gr = data[p + 1], b = data[p + 2];
      gray[i] = 0.299 * r + 0.587 * gr + 0.114 * b;
      cb[i] = -0.1687 * r - 0.3313 * gr + 0.5 * b;
      cr[i] = 0.5 * r - 0.4187 * gr - 0.0813 * b;
    }
    return lumaStats(gray, cb, cr);
  }

  // Live frame from the APK: 160x120 planar Y, Cb, Cr bytes, already upright.
  function extractPlanes(bytes) {
    const n = W * H;
    const gray = new Float32Array(n), cb = new Float32Array(n), cr = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      gray[i] = bytes[i];
      cb[i] = bytes[n + i] - 128;
      cr[i] = bytes[2 * n + i] - 128;
    }
    return lumaStats(gray, cb, cr);
  }

  /* Hand in front of the lens: a smooth skin-coloured blob that touches the bottom edge and differs clearly from
   * what surrounds it. Warm walls fail the contrast test, lamps fail brightness, brass and yellow fail the Cb limit. */
  function findHandBlob(gray, cb, cr) {
    const n = W * H;
    const seen = new Uint8Array(n);
    const skin = i => gray[i] > 50 && cr[i] >= 15 && cr[i] <= 48 && cb[i] <= -3 && cb[i] >= -52
      && 1.402 * cr[i] - 1.772 * cb[i] > 18;
    const stack = [];
    let found = null;
    for (let x0 = 0; x0 < W; x0++) {
      const s0 = (H - 1) * W + x0;
      if (seen[s0] || !skin(s0)) continue;
      const cells = [];
      stack.push(s0);
      seen[s0] = 1;
      while (stack.length) {
        const i = stack.pop();
        cells.push(i);
        const x = i % W, y = (i - x) / W;
        if (x > 0 && !seen[i - 1] && skin(i - 1)) { seen[i - 1] = 1; stack.push(i - 1); }
        if (x < W - 1 && !seen[i + 1] && skin(i + 1)) { seen[i + 1] = 1; stack.push(i + 1); }
        if (y > 0 && !seen[i - W] && skin(i - W)) { seen[i - W] = 1; stack.push(i - W); }
        if (y < H - 1 && !seen[i + W] && skin(i + W)) { seen[i + W] = 1; stack.push(i + W); }
      }
      if (cells.length < 60) continue;
      const inside = new Uint8Array(n);
      let bottom = 0, sCr = 0, sCb = 0, sY = 0, grad = 0, gn = 0;
      for (const i of cells) {
        inside[i] = 1;
        if (i >= (H - 1) * W) bottom++;
        sCr += cr[i]; sCb += cb[i]; sY += gray[i];
      }
      let ringCr = 0, rn = 0;
      for (const i of cells) {
        const x = i % W, y = (i - x) / W;
        if (x > 0 && x < W - 1 && y > 0 && y < H - 1 && inside[i - 1] && inside[i + 1] && inside[i - W] && inside[i + W]) {
          grad += (Math.abs(gray[i + 1] - gray[i - 1]) + Math.abs(gray[i + W] - gray[i - W])) / 2;
          gn++;
          continue;
        }
        for (const [dx, dy] of [[-3, 0], [3, 0], [0, -3], [0, 3]]) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= W || ny >= H || inside[ny * W + nx]) continue;
          ringCr += cr[ny * W + nx];
          rn++;
        }
      }
      const a = cells.length;
      const contrast = rn ? sCr / a - ringCr / rn : 0;
      const hit = bottom >= 12 && contrast >= 9 && sCb / a >= -39 && sY / a <= 205 && (!gn || grad / gn <= 8);
      if (hit && (!found || a > found.area)) found = { area: a, share: a / n, contrast };
    }
    return found;
  }

  function laplacianStats(gray) {
    let sum = 0, sq = 0, count = 0;
    let lxSq = 0, lySq = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        const dx2 = gray[i - 1] - 2 * gray[i] + gray[i + 1];
        const dy2 = gray[i - W] - 2 * gray[i] + gray[i + W];
        const v = dx2 + dy2;
        sum += v;
        sq += v * v;
        lxSq += dx2 * dx2;
        lySq += dy2 * dy2;
        count++;
      }
    }
    const mean = sum / count;
    const variance = Math.max(0, sq / count - mean * mean);
    const hi = Math.max(lxSq, lySq, 1e-6);
    const lo = Math.min(lxSq, lySq);
    const dirRatio = lo / hi; // <0.38 indicates strong directional smear/motion blur
    const motionAniso = (hi - lo) / (hi + lo + 1e-6);
    return { variance, dirRatio, motionAniso };
  }

  function buildPatchDescriptor(gray, cb, cr) {
    // Downsample to 24x18 and store L2-normalized [luma, signed gx, signed gy, chroma]
    // Signed gradients + chroma prevent false corridor aliasing between plain beige doors/walls!
    const pw = 24, ph = 18, cells = pw * ph;
    const grid = new Float32Array(cells);
    const cbG = new Float32Array(cells);
    const crG = new Float32Array(cells);
    const bx = W / pw, by = H / ph;
    for (let y = 0; y < ph; y++) {
      const y0 = Math.floor(y * by), y1 = Math.floor((y + 1) * by);
      for (let x = 0; x < pw; x++) {
        const x0 = Math.floor(x * bx), x1 = Math.floor((x + 1) * bx);
        let s = 0, scb = 0, scr = 0, n = 0;
        for (let yy = y0; yy < y1; yy++) {
          for (let xx = x0; xx < x1; xx++) {
            const idx = yy * W + xx;
            s += gray[idx]; scb += cb[idx]; scr += cr[idx]; n++;
          }
        }
        const invN = 1 / Math.max(1, n);
        const ci = y * pw + x;
        grid[ci] = s * invN;
        cbG[ci] = scb * invN;
        crG[ci] = scr * invN;
      }
    }
    let mean = 0;
    for (let i = 0; i < cells; i++) mean += grid[i];
    mean /= cells;

    const vec = new Float32Array(cells * 5);
    let norm = 0;
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const i = y * pw + x;
        const g = (grid[i] - mean) * 0.75;
        const gx = (x + 1 < pw ? grid[i + 1] : grid[i]) - (x > 0 ? grid[i - 1] : grid[i]);
        const gy = (y + 1 < ph ? grid[i + pw] : grid[i]) - (y > 0 ? grid[i - pw] : grid[i]);
        const cbi = cbG[i] * 0.45;
        const cri = crG[i] * 0.45;
        vec[i] = g;
        vec[cells + i] = gx;
        vec[2 * cells + i] = gy;
        vec[3 * cells + i] = cbi;
        vec[4 * cells + i] = cri;
        norm += g * g + gx * gx + gy * gy + cbi * cbi + cri * cri;
      }
    }
    const inv = 1 / Math.sqrt(norm + 1e-8);
    for (let i = 0; i < vec.length; i++) vec[i] *= inv;
    // Mean gradient in real grey levels, taken before normalisation: a blank wall must stay near zero.
    let rawGrad = 0;
    for (let i = 0; i < cells; i++) rawGrad += Math.hypot(vec[cells + i], vec[2 * cells + i]);
    rawGrad = rawGrad * Math.sqrt(norm + 1e-8) / cells;
    return { vec, grid, pw, ph, ch: 5, rawGrad };
  }

  function cosine(a, b) {
    let dot = 0;
    for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
    return dot;
  }

  // Shift-tolerant horizontal overlap score (handles 5-channel signed-gradient + chroma descriptors!)
  function panOverlapScore(descA, descB) {
    const pw = descA.pw, ph = descA.ph, cells = pw * ph;
    const ch = descA.ch || Math.round(descA.vec.length / cells);
    if (descA.vec.length !== descB.vec.length) {
      return { score: 0, direct: 0, shiftRatio: 0 };
    }
    const direct = Math.max(0, cosine(descA.vec, descB.vec));
    let best = direct;
    let bestShift = 0;

    // Test horizontal shifts (left/right panning up to 65% of frame width)
    for (let shift = -14; shift <= 14; shift += 2) {
      if (shift === 0) continue;
      let num = 0, na = 0, nb = 0;
      const xStart = Math.max(0, shift);
      const xEnd = Math.min(pw, pw + shift);
      if (xEnd - xStart < 6) continue;
      for (let y = 0; y < ph; y++) {
        for (let x = xStart; x < xEnd; x++) {
          const ia = y * pw + x;
          const ib = y * pw + (x - shift);
          for (let c = 0; c < ch; c++) {
            const off = c * cells;
            const a = descA.vec[off + ia], b = descB.vec[off + ib];
            num += a * b; na += a * a; nb += b * b;
          }
        }
      }
      const sim = num / (Math.sqrt(na * nb) + 1e-8);
      if (sim > best) {
        best = sim;
        bestShift = shift;
      }
    }
    return { score: Math.max(0, Math.min(1, best)), direct, shiftRatio: Math.abs(bestShift) / pw };
  }

  function analyzeFrame(source) {
    return analyzeChannels(extractFrame(source));
  }

  function analyzePlanes(bytes) {
    return analyzeChannels(extractPlanes(bytes));
  }

  function analyzeChannels({ gray, cb, cr, mean, darkRatio, brightRatio }) {
    const lap = laplacianStats(gray);
    const sharpness = lap.variance;
    const desc = buildPatchDescriptor(gray, cb, cr);

    let exposureLabel = 'ok';
    if (darkRatio > 0.45 || mean < 38) exposureLabel = 'dark';
    else if (brightRatio > 0.35 || mean > 218) exposureLabel = 'bright';

    const textureScore = Math.min(100, Math.round(desc.rawGrad * TEXTURE_GAIN));
    // Directional streak blur detection (forward corridor walk / fast pan smear!)
    const motionBlur = sharpness < 140 && lap.motionAniso > 0.46 && lap.dirRatio < 0.37 && textureScore >= 14;

    const hand = findHandBlob(gray, cb, cr);
    const fingerAlert = Boolean(hand);

    // Fast 3x3 quadrant brightness scan (<0.1ms on 160x120) — flags local pitch-dark corners/doorways!
    const qNames = [
      'Sol Üst', 'Üst Orta', 'Sağ Üst',
      'Sol Orta', 'Orta', 'Sağ Orta',
      'Sol Alt', 'Alt Orta', 'Sağ Alt'
    ];
    let worstMean = 255, worstIdx = 4;
    const cw = Math.floor(W / 3), ch = Math.floor(H / 3);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        let qs = 0, qn = 0;
        const y0 = r * ch, y1 = r === 2 ? H : (r + 1) * ch;
        const x0 = c * cw, x1 = c === 2 ? W : (c + 1) * cw;
        for (let y = y0; y < y1; y += 2) {
          for (let x = x0; x < x1; x += 2) {
            qs += gray[y * W + x];
            qn++;
          }
        }
        const qm = qs / Math.max(1, qn);
        if (qm < worstMean) {
          worstMean = qm;
          worstIdx = r * 3 + c;
        }
      }
    }
    const worstQuad = {
      name: qNames[worstIdx],
      mean: Math.round(worstMean),
      dark: worstMean < 34 && mean >= 44
    };

    return {
      sharpness: Math.round(sharpness),
      motionAniso: Number(lap.motionAniso.toFixed(2)),
      motionBlur,
      meanLuma: Math.round(mean),
      darkRatio: Number(darkRatio.toFixed(3)),
      brightRatio: Number(brightRatio.toFixed(3)),
      exposureLabel,
      textureScore,
      lowTextureWall: textureScore < 18,
      fingerAlert,
      fingerRatio: hand ? Number(hand.share.toFixed(3)) : 0,
      worstQuad,
      desc: Array.from(desc.vec),
      pw: desc.pw,
      ph: desc.ph,
      ch: desc.ch
    };
  }

  // Lightweight parallax estimator: compares center vs side shifts across frames (detects pure in-place rotation!)
  function estimateParallaxHint(prev, cur) {
    if (!prev || !cur || !prev.desc || !cur.desc) return { ok: true, mode: 'idle', score: 1 };
    const cmp = compareDescriptors(prev, cur);
    if (cmp.direct > 0.94) return { ok: true, mode: 'static', score: cmp.direct };
    if (cmp.score > 0.52 && cmp.shiftRatio >= 0.08 && cmp.shiftRatio <= 0.28) {
      return { ok: true, mode: 'good_step', score: cmp.score };
    }
    if (cmp.score < 0.30) return { ok: false, mode: 'too_fast', score: cmp.score };
    return { ok: true, mode: 'ok', score: cmp.score };
  }

  function compareDescriptors(dA, dB) {
    if (!dA || !dB) return { score: 0, direct: 0, shiftRatio: 0, status: 'none' };
    const a = { vec: dA.desc || dA, pw: dA.pw || 24, ph: dA.ph || 18, ch: dA.ch };
    const b = { vec: dB.desc || dB, pw: dB.pw || 24, ph: dB.ph || 18, ch: dB.ch };
    const res = panOverlapScore(a, b);
    let status = 'disconnected';
    if (res.direct > 0.96 && res.shiftRatio < 0.05) status = 'duplicate';
    else if (res.score >= 0.48) status = 'good';
    else if (res.score >= 0.30) status = 'weak';
    return { ...res, status };
  }

  function assessClusterCompatibility(photoDesc, clusterPhotos, otherClusters) {
    if (!clusterPhotos.length) {
      // First photo in a new cluster: check if it bridges to ANY previous cluster!
      if (!otherClusters.length) {
        return { level: 'root', label: 'İlk fotoğraf (Kök)', bestIntra: 1, bestBridge: null };
      }
      let bestBridge = { score: 0, clusterName: '', clusterId: null };
      for (const oc of otherClusters) {
        for (const p of oc.photos) {
          const cmp = compareDescriptors(photoDesc, p.vision);
          if (cmp.score > bestBridge.score) {
            bestBridge = { score: cmp.score, clusterName: oc.name, clusterId: oc.id };
          }
        }
      }
      if (bestBridge.score >= 0.40) {
        return { level: 'good', label: `Köprü OK: ${bestBridge.clusterName} (%${Math.round(bestBridge.score * 100)})`, bestIntra: 0, bestBridge };
      }
      return { level: 'danger', label: '⚠️ Küme bağıntısı yok! Önceki kümeden ortak açı çek', bestIntra: 0, bestBridge };
    }

    let bestIntra = 0;
    let bestDirect = 0;
    // Sample up to 32 photos across the ENTIRE cluster (not just last 12!) to detect corridor loop closures!
    const recent = clusterPhotos.slice(-16);
    const earlier = clusterPhotos.slice(0, Math.max(0, clusterPhotos.length - 16));
    const stride = Math.max(1, Math.ceil(earlier.length / 16));
    const sampleSet = recent.slice();
    for (let i = 0; i < earlier.length; i += stride) sampleSet.push(earlier[i]);
    for (const p of sampleSet) {
      const cmp = compareDescriptors(photoDesc, p.vision);
      if (cmp.score > bestIntra) bestIntra = cmp.score;
      if (cmp.direct > bestDirect) bestDirect = cmp.direct;
    }
    if (bestDirect > 0.97) {
      return { level: 'warn', label: 'Neredeyse aynı kare — biraz yana kay', bestIntra, bestBridge: null };
    }
    if (bestIntra >= 0.48) {
      return { level: 'good', label: `Güçlü örtüşme (%${Math.round(bestIntra * 100)})`, bestIntra, bestBridge: null };
    }
    if (bestIntra >= 0.30) {
      return { level: 'warn', label: `Zayıf bağıntı (%${Math.round(bestIntra * 100)}) — ara kare önerilir`, bestIntra, bestBridge: null };
    }
    return { level: 'danger', label: `Küme kopuk (%${Math.round(bestIntra * 100)}) — önceki açıya dön!`, bestIntra, bestBridge: null };
  }

  return { analyzeFrame, analyzePlanes, compareDescriptors, assessClusterCompatibility, estimateParallaxHint };
})();
