package com.hibrit3d.yakala;

/**
 * Pure zero-Android-dependency hardware tier, scoring, bitrate, and DEPTH16 math.
 * Compiled identically into the APK and directly unit-tested on the host JVM.
 */
public final class DeviceCapabilityMath {
    private DeviceCapabilityMath() {}

    /** Pure DEPTH16 Android spec decoder: returns meters or -1 if invalid/low confidence. */
    public static float decodeDepth16Meters(int rawUnsigned16) {
        int mm = rawUnsigned16 & 0x1FFF;
        int conf = (rawUnsigned16 >>> 13) & 0x7;
        if (mm < 80 || mm > 8000 || conf > 3) return -1f;
        return mm / 1000f;
    }

    /** Weighted 3D photogrammetry capability score (0..100). */
    public static int computeCapabilityScore(
            float ramGb, int cpuCores, String hwLevel,
            boolean has4k, boolean has4k60, boolean has60fps,
            boolean hasUltra, boolean hasTele, boolean hasDepth,
            boolean hasOis, String focusCalib,
            boolean hasRaw, boolean hasManual, boolean hasHwStep, boolean hasGyro) {
        int s = 0;
        s += ramGb >= 11f ? 14 : (ramGb >= 8f ? 11 : (ramGb >= 6f ? 8 : (ramGb >= 4f ? 5 : 2)));
        s += cpuCores >= 8 ? 10 : (cpuCores >= 6 ? 7 : 4);
        if ("LEVEL_3".equals(hwLevel)) s += 14;
        else if ("FULL".equals(hwLevel)) s += 10;
        else if ("LIMITED".equals(hwLevel)) s += 5;
        else s += 1;
        s += has4k60 ? 16 : (has4k ? 11 : (has60fps ? 7 : 2));
        if (hasUltra) s += 8;
        if (hasTele) s += 6;
        if (hasDepth) s += 14;
        if (hasOis) s += 6;
        if ("calibrated".equals(focusCalib)) s += 4;
        else if ("approx".equals(focusCalib)) s += 2;
        if (hasRaw) s += 2;
        if (hasManual) s += 2;
        if (hasHwStep) s += 2;
        if (hasGyro) s += 2;
        return Math.max(0, Math.min(100, s));
    }

    public static String classifyTier(int score) {
        if (score >= 78) return "ULTRA";
        if (score >= 58) return "PRO";
        if (score >= 36) return "BALANCED";
        return "LITE";
    }

    public static String tierLabelTr(String tier) {
        if ("ULTRA".equals(tier)) return "Amiral Gemisi";
        if ("PRO".equals(tier)) return "Üst Sınıf";
        if ("BALANCED".equals(tier)) return "Orta Sınıf";
        return "Ekonomik";
    }

    public static int recommendVideoBitrate(String quality, String tier, int thermalStatus) {
        if ("4k60".equals(quality)) {
            if (thermalStatus >= 2) return 45_000_000;
            return "ULTRA".equals(tier) ? 70_000_000 : 55_000_000;
        }
        if ("4k".equals(quality)) {
            if (thermalStatus >= 2) return 28_000_000;
            if ("ULTRA".equals(tier)) return 60_000_000;
            if ("PRO".equals(tier)) return 40_000_000;
            return 30_000_000;
        }
        if ("1080p60".equals(quality)) {
            if ("ULTRA".equals(tier)) return 36_000_000;
            if ("PRO".equals(tier)) return 28_000_000;
            return 22_000_000;
        }
        if ("ULTRA".equals(tier)) return 24_000_000;
        if ("PRO".equals(tier)) return 20_000_000;
        if ("BALANCED".equals(tier)) return 16_000_000;
        return 12_000_000;
    }
}
