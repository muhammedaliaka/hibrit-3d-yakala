package com.hibrit3d.yakala;

/**
 * Pure capture math: exposure planning, gyro blur, full-resolution edge sharpness, burst pick, lock convergence.
 * Zero Android dependency, so the same class runs in the APK and in host-JVM tests.
 */
public final class CaptureMath {
    private CaptureMath() {}

    /** Shutter cap for handheld stills. 10 ms is also one full 100 Hz light cycle, so mains lamps do not band. */
    public static final long SHUTTER_CAP_NS = 10_000_000L;
    public static final double MAX_BLUR_PX = 1.5;
    /** Hand tremor floor: a gyro reading of zero is never trusted to mean zero blur. */
    public static final double MIN_HAND_DEG_S = 0.8;

    public static double pxPerDeg(double fxPx) {
        return fxPx * Math.PI / 180.0;
    }

    public static final class ExposurePlan {
        public long expNs;
        public int iso;
        /** Blur predicted at the measured hand speed, in full-resolution pixels. */
        public double blurPx;
        /** True when the user must brace the phone (ISO ran out, or no shutter control and blur is predicted). */
        public boolean brace;
        /** How many stops darker than the metered exposure this plan is (0 = same brightness). */
        public double underEv;
        /** "manual" = shutter and ISO are ours, "auto" = the phone has no MANUAL_SENSOR. */
        public String mode;
    }

    /**
     * Splits the metered exposure (shutter x ISO x boost) into the shortest shutter the sensor can afford.
     * When ISO runs out the shutter grows only up to the longest value that keeps blur at MAX_BLUR_PX.
     */
    public static ExposurePlan planExposure(long aeExpNs, int aeIso, int aeBoost100, double gyroDegS, double pxPerDeg,
                                            int isoMin, int isoMax, long expMinNs, long expMaxNs, boolean manual) {
        ExposurePlan p = new ExposurePlan();
        double hand = Math.max(MIN_HAND_DEG_S, gyroDegS);
        double pxPerNs = hand * Math.max(1.0, pxPerDeg) * 1e-9;
        long meteredExp = Math.max(1L, aeExpNs);
        if (!manual || aeIso <= 0 || isoMax <= 0) {
            p.mode = "auto";
            p.expNs = meteredExp;
            p.iso = Math.max(0, aeIso);
            p.blurPx = meteredExp * pxPerNs;
            p.brace = p.blurPx > MAX_BLUR_PX;
            return p;
        }
        p.mode = "manual";
        int lo = Math.max(1, isoMin);
        int hi = Math.max(lo, isoMax);
        double total = (double) meteredExp * aeIso * (aeBoost100 > 0 ? aeBoost100 / 100.0 : 1.0);
        double blurLimitNs = MAX_BLUR_PX / pxPerNs;
        double capNs = Math.min(SHUTTER_CAP_NS, blurLimitNs);
        double exp = Math.min(meteredExp, capNs);
        double iso = total / exp;
        if (iso > hi) {
            // Longer shutter than the cap is allowed only while the hands are steady enough for it.
            exp = Math.min(total / hi, Math.max(capNs, blurLimitNs));
            if (exp > SHUTTER_CAP_NS) {
                double cycles = Math.floor(exp / SHUTTER_CAP_NS);
                exp = cycles * SHUTTER_CAP_NS;
            }
            iso = hi;
            p.brace = true;
        } else if (iso < lo) {
            iso = lo;
            exp = total / lo;
        }
        long expClamped = Math.round(Math.max(expMinNs, Math.min(expMaxNs > 0 ? expMaxNs : exp, exp)));
        p.expNs = expClamped;
        p.iso = (int) Math.round(Math.max(lo, Math.min(hi, total / expClamped)));
        p.blurPx = expClamped * pxPerNs;
        p.underEv = Math.max(0.0, Math.log(total / ((double) expClamped * p.iso)) / Math.log(2.0));
        return p;
    }

    /** Timestamped gyro history. Written by the sensor thread, read by the capture thread. */
    public static final class GyroRing {
        private final long[] t;
        private final float[] x, y, z;
        private int head = 0, size = 0;

        public GyroRing(int capacity) {
            t = new long[capacity];
            x = new float[capacity];
            y = new float[capacity];
            z = new float[capacity];
        }

        public synchronized void add(long tsNs, float gx, float gy, float gz) {
            t[head] = tsNs;
            x[head] = gx;
            y[head] = gy;
            z[head] = gz;
            head = (head + 1) % t.length;
            if (size < t.length) size++;
        }

        private int at(int i) {
            return (head - size + i + 2 * t.length) % t.length;
        }

        /** Net rotation in degrees between two sensor times, or -1 when the ring does not cover the interval. */
        public synchronized double rotationDeg(long t0, long t1) {
            if (size < 2 || t1 <= t0) return -1.0;
            if (t[at(0)] > t0 || t[at(size - 1)] < t1 - 12_000_000L) return -1.0;
            double sx = 0, sy = 0, sz = 0;
            for (int i = 0; i < size; i++) {
                int k = at(i);
                long a = t[k];
                long b = i + 1 < size ? t[at(i + 1)] : t1;
                double dt = (Math.min(b, t1) - Math.max(a, t0)) * 1e-9;
                if (dt <= 0) continue;
                sx += x[k] * dt;
                sy += y[k] * dt;
                sz += z[k] * dt;
            }
            return Math.toDegrees(Math.sqrt(sx * sx + sy * sy + sz * sz));
        }

        /** Worst rotation any sensor row sees: slides the exposure window across the rolling-shutter readout. */
        public double worstRowDeg(long startNs, long expNs, long skewNs) {
            double worst = -1.0;
            int steps = skewNs > 0 ? 8 : 0;
            for (int i = 0; i <= steps; i++) {
                long t0 = startNs + (steps == 0 ? 0 : skewNs * i / steps);
                worst = Math.max(worst, rotationDeg(t0, t0 + Math.max(1L, expNs)));
            }
            return worst;
        }

        /** 80th percentile hand speed over the last window, in deg/s (robust to one spike, honest about shake). */
        public synchronized double recentDegS(long windowNs) {
            if (size == 0) return 0.0;
            long newest = t[at(size - 1)];
            double[] v = new double[size];
            int n = 0;
            for (int i = size - 1; i >= 0; i--) {
                int k = at(i);
                if (newest - t[k] > windowNs) break;
                v[n++] = Math.sqrt(x[k] * x[k] + y[k] * y[k] + z[k] * z[k]);
            }
            java.util.Arrays.sort(v, 0, n);
            return Math.toDegrees(v[Math.min(n - 1, (int) (n * 0.8))]);
        }
    }

    /** 10-90 style edge widths measured on full-resolution pixels. */
    public static final class EdgeStats {
        /** Number of usable high-contrast edges. Few edges = plain wall or ceiling, which is not blur. */
        public int n;
        /** 20th percentile width over all edges (px). */
        public double w20;
        public double w50;
        /** Sharpest and most smeared edge orientation (20th percentile width, 30 degree bins; 0 = not measurable). */
        public double best, worst;
        /** Share of measurable orientation bins, 0..6. */
        public int bins;
        /** Ranking score for frames of the same scene: 100 x mean(1/width). */
        public double score;
        public double mean;
        /** Share of pixels below 32 of 255. */
        public double darkShare;
        /** Share of pixels at or above 250. */
        public double clipShare;
    }

    private static final int TILE = 48;
    private static final int HALF = 40;
    private static final int[] TANGENT = {-4, -2, 0, 2, 4};

    private static double px(byte[] y, int w, double fx, double fy) {
        int x0 = (int) fx, y0 = (int) fy;
        double ax = fx - x0, ay = fy - y0;
        int i = y0 * w + x0;
        double top = (y[i] & 255) * (1 - ax) + (y[i + 1] & 255) * ax;
        double bot = (y[i + w] & 255) * (1 - ax) + (y[i + w + 1] & 255) * ax;
        return top * (1 - ay) + bot * ay;
    }

    public static EdgeStats edgeStats(byte[] y, int w, int h) {
        EdgeStats s = new EdgeStats();
        long sum = 0;
        int dark = 0, clip = 0, cnt = 0;
        for (int yy = 0; yy < h; yy += 4) {
            for (int xx = 0; xx < w; xx += 4) {
                int v = y[yy * w + xx] & 255;
                sum += v;
                if (v < 32) dark++;
                if (v >= 250) clip++;
                cnt++;
            }
        }
        s.mean = cnt > 0 ? (double) sum / cnt : 0;
        s.darkShare = cnt > 0 ? (double) dark / cnt : 0;
        s.clipShare = cnt > 0 ? (double) clip / cnt : 0;

        int m = HALF + 6;
        int cols = (w - 2 * m) / TILE, rows = (h - 2 * m) / TILE;
        if (cols <= 0 || rows <= 0) return s;
        double[] width = new double[cols * rows];
        int[] bin = new int[cols * rows];
        int n = 0;
        double[] prof = new double[2 * HALF + 1];
        double[] raw = new double[2 * HALF + 1];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int bx = 0, by = 0;
                double bgx = 0, bgy = 0, bm = 0;
                int xe = m + (c + 1) * TILE, ye = m + (r + 1) * TILE;
                for (int yy = m + r * TILE; yy < ye; yy += 2) {
                    for (int xx = m + c * TILE; xx < xe; xx += 2) {
                        int i = yy * w + xx;
                        int gx = (y[i + 3] & 255) + (y[i + 3 - 2 * w] & 255) + (y[i + 3 + 2 * w] & 255)
                                - (y[i - 3] & 255) - (y[i - 3 - 2 * w] & 255) - (y[i - 3 + 2 * w] & 255);
                        int gy = (y[i + 3 * w] & 255) + (y[i + 3 * w - 2] & 255) + (y[i + 3 * w + 2] & 255)
                                - (y[i - 3 * w] & 255) - (y[i - 3 * w - 2] & 255) - (y[i - 3 * w + 2] & 255);
                        double g = (double) gx * gx + (double) gy * gy;
                        if (g > bm) {
                            bm = g;
                            bx = xx;
                            by = yy;
                            bgx = gx;
                            bgy = gy;
                        }
                    }
                }
                double mag = Math.sqrt(bm);
                if (mag < 36) continue;
                double dx = bgx / mag, dy = bgy / mag;
                for (int k = -HALF; k <= HALF; k++) {
                    double a = 0;
                    for (int o : TANGENT) a += px(y, w, bx + dx * k - dy * o, by + dy * k + dx * o);
                    raw[k + HALF] = a / TANGENT.length;
                }
                for (int k = 0; k < raw.length; k++) {
                    double l = raw[Math.max(0, k - 1)], u = raw[Math.min(raw.length - 1, k + 1)];
                    prof[k] = 0.25 * l + 0.5 * raw[k] + 0.25 * u;
                }
                int hi = HALF, lo = HALF;
                double peak = 0;
                while (hi < 2 * HALF && prof[hi + 1] - prof[hi] >= 0.35) {
                    peak = Math.max(peak, prof[hi + 1] - prof[hi]);
                    hi++;
                }
                while (lo > 0 && prof[lo] - prof[lo - 1] >= 0.35) {
                    peak = Math.max(peak, prof[lo] - prof[lo - 1]);
                    lo--;
                }
                double contrast = prof[hi] - prof[lo];
                if (contrast < 30 || peak <= 0) continue;
                width[n] = contrast / peak;
                double ang = Math.toDegrees(Math.atan2(dy, dx));
                bin[n] = (int) Math.floor((((ang + 15) % 180) + 180) % 180 / 30.0) % 6;
                n++;
            }
        }
        s.n = n;
        if (n == 0) return s;
        double[] all = java.util.Arrays.copyOf(width, n);
        java.util.Arrays.sort(all);
        s.w20 = all[(int) (0.2 * (n - 1))];
        s.w50 = all[(int) (0.5 * (n - 1))];
        double inv = 0;
        for (int i = 0; i < n; i++) inv += 1.0 / width[i];
        s.score = 100.0 * inv / n;
        double[] tmp = new double[n];
        for (int b = 0; b < 6; b++) {
            int k = 0;
            for (int i = 0; i < n; i++) if (bin[i] == b) tmp[k++] = width[i];
            if (k < 15) continue;
            java.util.Arrays.sort(tmp, 0, k);
            double q = tmp[(int) (0.2 * (k - 1))];
            s.worst = Math.max(s.worst, q);
            s.best = s.best == 0 ? q : Math.min(s.best, q);
            s.bins++;
        }
        return s;
    }

    /**
     * Index of the frame to keep. Sharpness decides; when two frames are within 3 % (or the scene has no edges)
     * the one with less measured hand rotation during its own exposure wins. blurPx below 0 means unknown.
     */
    public static int pickBest(double[] score, double[] blurPx) {
        int best = -1;
        for (int i = 0; i < score.length; i++) {
            if (best < 0) {
                best = i;
                continue;
            }
            double hi = Math.max(score[i], score[best]);
            boolean tie = hi <= 0 || Math.abs(score[i] - score[best]) <= 0.03 * hi;
            if (!tie) {
                if (score[i] > score[best]) best = i;
            } else if (blurPx[i] >= 0 && (blurPx[best] < 0 || blurPx[i] < blurPx[best])) {
                best = i;
            }
        }
        return best;
    }

    /** Burst length by device tier: 4 on weak phones, 6 on strong ones. */
    public static int burstCount(String tier) {
        if ("LITE".equals(tier)) return 4;
        return "BALANCED".equals(tier) ? 5 : 6;
    }

    /** Decides when AE/AWB have settled long enough to be locked, from per-frame capture results. */
    public static final class ConvergenceTracker {
        private final int needFrames;
        private final long minMs;
        private int stable = 0;
        private long firstMs = -1L;
        /** Exposure at the start of the steady run: a slow drift must not pass as settled. */
        private double refProduct = -1;

        public ConvergenceTracker(int needFrames, long minMs) {
            this.needFrames = needFrames;
            this.minMs = minMs;
        }

        public void reset() {
            stable = 0;
            firstMs = -1L;
            refProduct = -1;
        }

        /** aeOk/awbOk: 1 converged, 0 still searching, -1 not reported (then exposure stability alone decides). */
        public boolean feed(int aeOk, int awbOk, double exposureProduct, long nowMs) {
            if (firstMs < 0) firstMs = nowMs;
            boolean steady = refProduct > 0 && Math.abs(exposureProduct - refProduct) <= 0.04 * refProduct;
            if (!steady) refProduct = exposureProduct;
            stable = steady && aeOk != 0 && awbOk != 0 ? stable + 1 : 0;
            return stable >= needFrames && nowMs - firstMs >= minMs;
        }
    }

    /** Asks for a new AE lock when the locked exposure no longer fits the zone the phone points at. */
    public static final class ZoneWatcher {
        private long badSinceMs = -1L;
        private long quietUntilMs = 0L;

        public void onLocked(long nowMs) {
            badSinceMs = -1L;
            quietUntilMs = nowMs + 3000L;
        }

        public boolean feed(double meanLuma, double darkShare, double clipShare, double handDegS, long nowMs) {
            boolean bad = meanLuma < 55 || darkShare > 0.45 || meanLuma > 205 || clipShare > 0.35;
            if (!bad || handDegS > 25 || nowMs < quietUntilMs) {
                badSinceMs = -1L;
                return false;
            }
            if (badSinceMs < 0) badSinceMs = nowMs;
            return nowMs - badSinceMs >= 900L;
        }
    }

    /**
     * Near darkness (in a pocket, face down on a table) the meter settles on sensor noise. Locked there, the wrong white
     * balance would stay for every later photo. underEv: stops a photo falls short of the metered exposure.
     */
    public static boolean tooDarkToLock(double underEv, double liveLuma, boolean manual) {
        if (!manual) return liveLuma < 35;
        return underEv >= 1.0 || (underEv > 0.2 && liveLuma < 52);
    }

    /** Step-like body motion from the accelerometer, for phones where the step detector is not permitted. */
    public static final class StepCounter {
        private double grav = 9.81;
        private long lastMs = 0L;
        private int steps = 0;

        public void feed(double ax, double ay, double az, double handDegS, long nowMs) {
            double mag = Math.sqrt(ax * ax + ay * ay + az * az);
            grav = grav * 0.92 + mag * 0.08;
            if (Math.abs(mag - grav) > 1.3 && handDegS < 45 && nowMs - lastMs > 420L) {
                lastMs = nowMs;
                steps++;
            }
        }

        public int steps() {
            return steps;
        }
    }

    public static final int GRID_W = 160;
    public static final int GRID_H = 120;

    /**
     * Averages a YUV_420_888 frame into an upright 160x120 planar Y,Cb,Cr grid: the same squash vision.js applies to
     * the saved photo, so live and saved descriptors can be compared. rot = clockwise degrees needed to stand upright.
     */
    public static void yccGrid(java.nio.ByteBuffer yb, int yRow, int yPix, java.nio.ByteBuffer ub, int uRow, int uPix,
                               java.nio.ByteBuffer vb, int vRow, int vPix, int w, int h, int rot, byte[] out) {
        int cells = GRID_W * GRID_H;
        boolean side = rot == 90 || rot == 270;
        int dw = side ? h : w, dh = side ? w : h;
        int nx = Math.max(1, Math.min(4, dw / GRID_W)), ny = Math.max(1, Math.min(6, dh / GRID_H));
        for (int gy = 0; gy < GRID_H; gy++) {
            for (int gx = 0; gx < GRID_W; gx++) {
                int sum = 0, su = 0, sv = 0;
                for (int j = 0; j < ny; j++) {
                    int dy = Math.min(dh - 1, (int) ((gy + (j + 0.5) / ny) * dh / GRID_H));
                    for (int i = 0; i < nx; i++) {
                        int dx = Math.min(dw - 1, (int) ((gx + (i + 0.5) / nx) * dw / GRID_W));
                        int sx, sy;
                        if (rot == 90) {
                            sx = dy;
                            sy = h - 1 - dx;
                        } else if (rot == 270) {
                            sx = w - 1 - dy;
                            sy = dx;
                        } else if (rot == 180) {
                            sx = w - 1 - dx;
                            sy = h - 1 - dy;
                        } else {
                            sx = dx;
                            sy = dy;
                        }
                        sum += yb.get(sy * yRow + sx * yPix) & 255;
                        su += ub.get((sy >> 1) * uRow + (sx >> 1) * uPix) & 255;
                        sv += vb.get((sy >> 1) * vRow + (sx >> 1) * vPix) & 255;
                    }
                }
                int n = nx * ny, k = gy * GRID_W + gx;
                out[k] = (byte) (sum / n);
                out[cells + k] = (byte) (su / n);
                out[2 * cells + k] = (byte) (sv / n);
            }
        }
    }

    /** Mean, share below 18 and share above 242 of the live luma grid. */
    public static double[] lumaHealth(byte[] ycc) {
        int cells = GRID_W * GRID_H, dark = 0, clip = 0;
        long sum = 0;
        for (int i = 0; i < cells; i++) {
            int v = ycc[i] & 255;
            sum += v;
            if (v < 18) dark++;
            if (v > 242) clip++;
        }
        return new double[]{(double) sum / cells, (double) dark / cells, (double) clip / cells};
    }

    /**
     * Camera look direction from an Android rotation matrix: {azimuth 0..360, elevation -90..90, roll}.
     * Roll is the horizon tilt of an upright phone; it reads 0 when the camera points almost straight up or down.
     */
    public static double[] lookDirection(float[] r) {
        double e = -r[2], n = -r[5], u = -r[8];
        double az = Math.toDegrees(Math.atan2(e, n));
        double roll = Math.hypot(r[6], r[7]) < 0.35 ? 0 : Math.toDegrees(Math.atan2(r[6], r[7]));
        return new double[]{az < 0 ? az + 360 : az, Math.toDegrees(Math.asin(Math.max(-1, Math.min(1, u)))), roll};
    }

    /**
     * Focal length in output pixels. Uses the pixel pitch and the active array the JPEG is cropped from;
     * a factory calibration is used only when it agrees with the physical value within 10 %.
     */
    public static double focalPx(double focalMm, double sensorWmm, int pixelArrayW, int activeW, int photoLong, double calibFx) {
        if (focalMm <= 0 || sensorWmm <= 0 || photoLong <= 0) return 0;
        double pixW = pixelArrayW > 0 ? pixelArrayW : 1.0;
        double actW = activeW > 0 ? activeW : pixW;
        double physical = focalMm * (pixW / sensorWmm) * (photoLong / actW);
        if (calibFx > 0) {
            double c = calibFx * (photoLong / actW);
            if (Math.abs(c - physical) <= 0.10 * physical) return c;
        }
        return physical;
    }
}
