/* Real-time on-device vision quality & cluster compatibility analyzer.
 * Computes:
 *  - Laplacian sharpness variance (blur / motion-blur detection)
 *  - Exposure health (over/under-exposed pixel ratio)
 *  - Multi-scale spatial luminance + gradient descriptor for overlap & cluster link scoring
 *  - Patch-based shift-tolerant overlap (handles camera rotation / pan between shots!)
 */
window.VisionAnalyzer = (() => {
  const workCanvas = document.createElement('canvas');
  const W = 96;
  const H = 72;
  workCanvas.width = W;
  workCanvas.height = H;
  const ctx = workCanvas.getContext('2d', { willReadFrequently: true });

  function extractGray(source) {
    ctx.drawImage(source, 0, 0, W, H);
    const { data } = ctx.getImageData(0, 0, W, H);
    const gray = new Float32Array(W * H);
    let dark = 0;
    let bright = 0;
    let sum = 0;
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      const g = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      gray[i] = g;
      sum += g;
      if (g < 18) dark++;
      else if (g > 242) bright++;
    }
    return { gray, mean: sum / gray.length, darkRatio: dark / gray.length, brightRatio: bright / gray.length };
  }

  function laplacianVariance(gray) {
    let sum = 0;
    let sq = 0;
    let count = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        const v = -4 * gray[i] + gray[i - 1] + gray[i + 1] + gray[i - W] + gray[i + W];
        sum += v;
        sq += v * v;
        count++;
      }
    }
    const mean = sum / count;
    return Math.max(0, sq / count - mean * mean);
  }

  function buildPatchDescriptor(gray) {
    // Downsample to 24x18 and store L2-normalized gradient+intensity vector
    const pw = 24, ph = 18;
    const grid = new Float32Array(pw * ph);
    const bx = W / pw, by = H / ph;
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        let s = 0, n = 0;
        for (let yy = Math.floor(y * by); yy < Math.floor((y + 1) * by); yy++) {
          for (let xx = Math.floor(x * bx); xx < Math.floor((x + 1) * bx); xx++) {
            s += gray[yy * W + xx];
            n++;
          }
        }
        grid[y * pw + x] = s / Math.max(1, n);
      }
    }
    let mean = 0;
    for (let i = 0; i < grid.length; i++) mean += grid[i];
    mean /= grid.length;

    const vec = new Float32Array(grid.length * 2);
    let norm = 0;
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const i = y * pw + x;
        const g = grid[i] - mean;
        const gx = (x + 1 < pw ? grid[i + 1] : grid[i]) - (x > 0 ? grid[i - 1] : grid[i]);
        const gy = (y + 1 < ph ? grid[i + pw] : grid[i]) - (y > 0 ? grid[i - pw] : grid[i]);
        const grad = Math.hypot(gx, gy);
        vec[i] = g;
        vec[grid.length + i] = grad;
        norm += g * g + grad * grad;
      }
    }
    const inv = 1 / Math.sqrt(norm + 1e-8);
    for (let i = 0; i < vec.length; i++) vec[i] *= inv;
    return { vec, grid, pw, ph };
  }

  function cosine(a, b) {
    let dot = 0;
    for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
    return dot;
  }

  // Shift-tolerant horizontal overlap score (detects 30%-85% overlap even after panning!)
  function panOverlapScore(descA, descB) {
    const pw = descA.pw, ph = descA.ph;
    const direct = Math.max(0, cosine(descA.vec, descB.vec));
    let best = direct;
    let bestShift = 0;

    // Test horizontal shifts (left/right panning up to 65% of frame width)
    for (let shift = -14; shift <= 14; shift += 2) {
      if (shift === 0) continue;
      let num = 0, na = 0, nb = 0, cols = 0;
      const xStart = Math.max(0, shift);
      const xEnd = Math.min(pw, pw + shift);
      if (xEnd - xStart < 6) continue;
      for (let y = 0; y < ph; y++) {
        for (let x = xStart; x < xEnd; x++) {
          const ia = y * pw + x;
          const ib = y * pw + (x - shift);
          const a = descA.vec[ia], b = descB.vec[ib];
          num += a * b; na += a * a; nb += b * b;
          const ga = descA.vec[pw * ph + ia], gb = descB.vec[pw * ph + ib];
          num += ga * gb; na += ga * ga; nb += gb * gb;
        }
        cols++;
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
    const { gray, mean, darkRatio, brightRatio } = extractGray(source);
    const sharpness = laplacianVariance(gray);
    const desc = buildPatchDescriptor(gray);

    let exposureLabel = 'ok';
    if (darkRatio > 0.45 || mean < 38) exposureLabel = 'dark';
    else if (brightRatio > 0.35 || mean > 218) exposureLabel = 'bright';

    // Simple texture richness check (flags blank white walls!)
    let gradSum = 0;
    for (let i = desc.pw * desc.ph; i < desc.vec.length; i++) gradSum += Math.abs(desc.vec[i]);
    const textureScore = Math.min(100, Math.round(gradSum * 4.2));

    // Bottom-edge finger/case occluder check (skin-warm + blurry/out-of-focus bottom 16% band!)
    const { data: rgba } = ctx.getImageData(0, Math.floor(H * 0.84), W, H - Math.floor(H * 0.84));
    let skinPixels = 0;
    const bandTotal = rgba.length / 4;
    for (let p = 0; p < rgba.length; p += 4) {
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      const cr = 128 + 0.5 * r - 0.4187 * g - 0.0813 * b;
      const cb = 128 - 0.1687 * r - 0.3313 * g + 0.5 * b;
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      if (y > 65 && cr >= 133 && cr <= 175 && cb >= 77 && cb <= 128 && r > b + 8) skinPixels++;
    }
    const fingerRatio = skinPixels / Math.max(1, bandTotal);
    let bottomGrad = 0, bn = 0;
    for (let y = Math.floor(H * 0.85); y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        bottomGrad += Math.abs(gray[i + 1] - gray[i - 1]) + Math.abs(gray[i + W] - gray[i - W]);
        bn++;
      }
    }
    const bottomSharp = bn ? bottomGrad / bn : 50;
    const fingerAlert = fingerRatio > 0.28 && bottomSharp < 18;

    return {
      sharpness: Math.round(sharpness),
      meanLuma: Math.round(mean),
      darkRatio: Number(darkRatio.toFixed(3)),
      brightRatio: Number(brightRatio.toFixed(3)),
      exposureLabel,
      textureScore,
      fingerAlert,
      fingerRatio: Number(fingerRatio.toFixed(2)),
      desc: Array.from(desc.vec),
      pw: desc.pw,
      ph: desc.ph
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
    const a = { vec: dA.desc || dA, pw: dA.pw || 24, ph: dA.ph || 18 };
    const b = { vec: dB.desc || dB, pw: dB.pw || 24, ph: dB.ph || 18 };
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
    for (const p of clusterPhotos.slice(-12)) {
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

  return { analyzeFrame, compareDescriptors, assessClusterCompatibility, estimateParallaxHint };
})();
