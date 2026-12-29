/* Small feature matcher: tells whether two photos really share a surface. Corners on three scales, oriented binary
 * descriptors, mutual matching and an affine consistency check. The 24x18 colour grid in vision.js cannot do this:
 * repeating walls look alike there. */
window.FeatureMatcher = (() => {
  const LONG = 480;
  const MAX_FEATURES = 600;
  const MARGIN = 16;
  const CELL = 12;
  const ANGLES = 32;
  const MIN_CORNER = 6;
  const RATIO = 0.8;
  const MAX_DISTANCE = 64;
  const TOLERANCE_PX = 14;

  function lcg(seed) {
    let s = seed;
    return () => (s = (s * 1103515245 + 12345) & 0x7fffffff);
  }

  // 256 fixed point pairs, pre-rotated for every orientation step.
  const PATTERNS = (() => {
    const rnd = lcg(12345);
    const base = new Float32Array(1024);
    for (let i = 0; i < 1024; i++) {
      let t = 0;
      for (let k = 0; k < 6; k++) t += rnd() / 0x7fffffff;
      base[i] = Math.max(-14, Math.min(14, Math.round((t - 3) * 9)));
    }
    const lim = v => Math.max(-15, Math.min(15, Math.round(v)));
    return Array.from({ length: ANGLES }, (_, o) => {
      const c = Math.cos(o * 2 * Math.PI / ANGLES), s = Math.sin(o * 2 * Math.PI / ANGLES);
      const p = new Int8Array(1024);
      for (let i = 0; i < 1024; i += 2) {
        p[i] = lim(c * base[i] - s * base[i + 1]);
        p[i + 1] = lim(s * base[i] + c * base[i + 1]);
      }
      return p;
    });
  })();

  function box(src, w, h, r) {
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h), k = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
      const o = y * w;
      let s = 0;
      for (let x = -r; x <= r; x++) s += src[o + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) {
        tmp[o + x] = s * k;
        s += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let y = -r; y <= r; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = s * k;
        s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
      }
    }
    return out;
  }

  function resize(src, w, h, W, H) {
    const out = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      const fy = Math.min(h - 1.001, Math.max(0, (y + 0.5) * h / H - 0.5)), y0 = fy | 0, ay = fy - y0;
      for (let x = 0; x < W; x++) {
        const fx = Math.min(w - 1.001, Math.max(0, (x + 0.5) * w / W - 0.5)), x0 = fx | 0, ax = fx - x0;
        const i = y0 * w + x0;
        out[y * W + x] = (src[i] * (1 - ax) + src[i + 1] * ax) * (1 - ay) + (src[i + w] * (1 - ax) + src[i + w + 1] * ax) * ay;
      }
    }
    return out;
  }

  function describe(smooth, w, x, y) {
    let mx = 0, my = 0;
    for (let v = -12; v <= 12; v++) {
      for (let u = -12; u <= 12; u++) {
        if (u * u + v * v > 150) continue;
        const z = smooth[(y + v) * w + x + u];
        mx += u * z;
        my += v * z;
      }
    }
    const p = PATTERNS[(Math.round(Math.atan2(my, mx) * ANGLES / (2 * Math.PI)) + ANGLES) % ANGLES];
    const d = new Int32Array(8);
    for (let k = 0; k < 256; k++) {
      const a = smooth[(y + p[4 * k + 1]) * w + x + p[4 * k]];
      const b = smooth[(y + p[4 * k + 3]) * w + x + p[4 * k + 2]];
      if (a < b) d[k >> 5] |= 1 << (k & 31);
    }
    return d;
  }

  /* gray: w*h luma values, long side about 480 px. */
  function fromGray(gray, W, H) {
    const base = box(gray, W, H, 1);
    const pts = [];
    for (const scale of [1, 0.7, 0.5]) {
      const w = Math.round(W * scale), h = Math.round(H * scale), n = w * h;
      const im = scale === 1 ? base : resize(base, W, H, w, h);
      const smooth = box(im, w, h, 2);
      const xx = new Float32Array(n), yy = new Float32Array(n), xy = new Float32Array(n);
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = y * w + x, gx = im[i + 1] - im[i - 1], gy = im[i + w] - im[i - w];
          xx[i] = gx * gx;
          yy[i] = gy * gy;
          xy[i] = gx * gy;
        }
      }
      const A = box(xx, w, h, 2), B = box(yy, w, h, 2), C = box(xy, w, h, 2);
      // One corner per cell keeps features spread over the whole photo.
      for (let cy = MARGIN; cy < h - MARGIN; cy += CELL) {
        for (let cx = MARGIN; cx < w - MARGIN; cx += CELL) {
          let best = MIN_CORNER, bx = -1, by = 0;
          for (let y = cy; y < Math.min(h - MARGIN, cy + CELL); y++) {
            for (let x = cx; x < Math.min(w - MARGIN, cx + CELL); x++) {
              const i = y * w + x, half = (A[i] - B[i]) / 2;
              const e = (A[i] + B[i]) / 2 - Math.sqrt(half * half + C[i] * C[i]);
              if (e > best) { best = e; bx = x; by = y; }
            }
          }
          if (bx >= 0) pts.push({ s: best, x: bx / scale, y: by / scale, d: describe(smooth, w, bx, by) });
        }
      }
    }
    pts.sort((a, b) => b.s - a.s);
    const n = Math.min(MAX_FEATURES, pts.length);
    const xy = new Float32Array(2 * n), d = new Int32Array(8 * n);
    for (let i = 0; i < n; i++) {
      xy[2 * i] = pts[i].x;
      xy[2 * i + 1] = pts[i].y;
      d.set(pts[i].d, 8 * i);
    }
    return { n, xy, d };
  }

  let canvas = null;
  function fromImage(source) {
    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;
    if (!sw || !sh) return null;
    const k = LONG / Math.max(sw, sh), w = Math.max(64, Math.round(sw * k)), h = Math.max(64, Math.round(sh * k));
    canvas = canvas || document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);
    const gray = new Float32Array(w * h);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    return fromGray(gray, w, h);
  }

  function bits(v) {
    v = v - ((v >>> 1) & 0x55555555);
    v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
    return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
  }

  function mutualMatches(a, b) {
    const D = a.d, E = b.d;
    const back = new Int16Array(b.n).fill(999), backAt = new Int16Array(b.n).fill(-1), to = new Int16Array(a.n).fill(-1);
    for (let i = 0; i < a.n; i++) {
      const o = 8 * i;
      let d1 = 999, d2 = 999, at = -1;
      for (let j = 0; j < b.n; j++) {
        const q = 8 * j;
        let s = bits(D[o] ^ E[q]) + bits(D[o + 1] ^ E[q + 1]) + bits(D[o + 2] ^ E[q + 2]) + bits(D[o + 3] ^ E[q + 3]);
        if (s >= d2 && s >= back[j]) continue;
        s += bits(D[o + 4] ^ E[q + 4]) + bits(D[o + 5] ^ E[q + 5]) + bits(D[o + 6] ^ E[q + 6]) + bits(D[o + 7] ^ E[q + 7]);
        if (s < d1) { d2 = d1; d1 = s; at = j; } else if (s < d2) d2 = s;
        if (s < back[j]) { back[j] = s; backAt[j] = i; }
      }
      if (d1 <= MAX_DISTANCE && d1 < RATIO * d2) to[i] = at;
    }
    const m = [];
    for (let i = 0; i < a.n; i++) {
      const j = to[i];
      if (j >= 0 && backAt[j] === i) m.push(a.xy[2 * i], a.xy[2 * i + 1], b.xy[2 * j], b.xy[2 * j + 1]);
    }
    return m;
  }

  /* Largest set of matches that one affine map explains. */
  function consistent(m) {
    const n = m.length / 4;
    if (n < 6) return 0;
    const rnd = lcg(777), lim = TOLERANCE_PX * TOLERANCE_PX;
    let best = 0;
    for (let t = 0; t < 200; t++) {
      const i = 4 * (rnd() % n), j = 4 * (rnd() % n), k = 4 * (rnd() % n);
      if (i === j || j === k || i === k) continue;
      const x0 = m[i], y0 = m[i + 1], u0 = m[i + 2], v0 = m[i + 3];
      const x1 = m[j] - x0, y1 = m[j + 1] - y0, x2 = m[k] - x0, y2 = m[k + 1] - y0;
      const det = x1 * y2 - x2 * y1;
      if (Math.abs(det) < 400) continue;
      const u1 = m[j + 2] - u0, v1 = m[j + 3] - v0, u2 = m[k + 2] - u0, v2 = m[k + 3] - v0;
      const a = (u1 * y2 - u2 * y1) / det, b = (u2 * x1 - u1 * x2) / det;
      const c = (v1 * y2 - v2 * y1) / det, d = (v2 * x1 - v1 * x2) / det;
      const area = a * d - b * c;
      if (area < 0.3 || area > 3.3) continue;
      let g = 0;
      for (let p = 0; p < m.length; p += 4) {
        const X = m[p] - x0, Y = m[p + 1] - y0;
        const ex = u0 + a * X + b * Y - m[p + 2], ey = v0 + c * X + d * Y - m[p + 3];
        if (ex * ex + ey * ey < lim) g++;
      }
      if (g > best) best = g;
    }
    return best;
  }

  /* Number of consistent matches: below about 8 two photos cannot be joined reliably. */
  function links(a, b) {
    if (!a || !b || a.n < 8 || b.n < 8) return 0;
    return consistent(mutualMatches(a, b));
  }

  return { fromGray, fromImage, links, LONG };
})();
