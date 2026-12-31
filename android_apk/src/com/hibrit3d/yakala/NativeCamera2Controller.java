package com.hibrit3d.yakala;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.Face;
import android.hardware.camera2.params.RggbChannelVector;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.media.MediaRecorder;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Range;
import android.util.Size;
import android.view.Surface;
import android.app.ActivityManager;
import android.os.Build;
import android.os.PowerManager;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.ViewGroup;
import android.widget.FrameLayout;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Hardware-accelerated Camera2 controller built for 3D photogrammetry / 3DGS capture:
 * - Auto-discovers Back Main (1x) + Ultra-Wide (0.6x) + Front lenses via real focal length
 * - Disables digital EIS (keeps camera intrinsics rigid for COLMAP / FUSED BA!)
 * - Locks AE / AWB per lens and per light zone once they converge; focus always stays live
 * - Captures short-shutter bursts of full-res JPEGs and keeps the sharpest, with real focal/fx intrinsics
 * - Records hardware H.264/MP4 at 1920x1080 30 FPS 20 Mbps (no WebView VP9 frame drops!)
 * - Reads real hardware Gyroscope + Gravity sensors for angular speed & horizon tilt telemetry
 */
public class NativeCamera2Controller implements SensorEventListener {
    private final Context context;
    private final SurfaceView surfaceView;
    private final CameraManager cameraManager;
    private final SensorManager sensorManager;
    private final PowerManager powerManager;
    private final File mediaDir;
    private volatile boolean surfaceReady = false;

    private HandlerThread camThread;
    private Handler camHandler;
    private final java.util.concurrent.ExecutorService ioExecutor = java.util.concurrent.Executors.newSingleThreadExecutor();
    private final StringBuilder imuBuf = new StringBuilder(16384);
    private int imuBufLines = 0;

    private final Object camLock = new Object();
    private volatile int cameraEpoch = 0;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CaptureRequest.Builder previewBuilder;
    private CaptureRequest.Builder videoBuilder;
    private ImageReader jpegReader;
    private ImageReader depthReader;
    private ImageReader analysisReader;
    private MediaRecorder mediaRecorder;

    private String wideCamId = null;
    private String ultraCamId = null;
    private String teleCamId = null;
    private String frontCamId = null;
    private float mainFocalMm = 0f;
    private float teleFocalMm = 0f;
    private float teleZoomRatio = 2.0f;
    private volatile String currentLens = "wide"; // "wide" | "ultra" | "tele" | "front"
    private String activeCamId = null;

    // Live camera intrinsics & specs
    private float focalMm = 0f;
    private float sensorW = 0f;
    private float sensorH = 0f;
    private int photoW = 1920;
    private int photoH = 1080;
    private float maxSensorMp = 0f;
    private int photoJpegQuality = 96;
    private int videoW = 1920;
    private int videoH = 1080;
    private String videoQuality = "1080p"; // "1080p" | "1080p60" | "4k" | "4k60"
    private int targetVideoFps = 30;
    private boolean useHevc = false;
    private boolean has4k = false;
    private boolean has4k60 = false;
    private int videoBitrate = 20_000_000;
    private int sensorOrientation = 90;
    private boolean hasHardwareDepth = false;
    private Size depthSize = null;
    private volatile float tofDistanceM = 0f;
    private volatile long lastDepthTsMs = 0L;
    private boolean hasOis = false;
    private boolean hasAntibanding50Hz = false;
    private boolean has60fps = false;
    private boolean hasRaw = false;
    private boolean hasManualSensor = false;
    private boolean hasLogicalMultiCam = false;
    private boolean hasGyro = false;
    private boolean hasRotVec = false;
    private String hwLevel = "UNKNOWN";
    private String deviceTier = "PRO";
    private String tierLabel = "Üst Sınıf";
    private int capScore = 0;
    private int imuSampleDiv = 2;
    private float totalRamGb = 0f;
    private int cpuCores = 0;
    private String focusCalib = "uncalibrated";
    private Range<Integer> lockedFpsRange = new Range<>(30, 30);
    private volatile float lastFocusDistance = 0f;
    private volatile float estDistanceM = 0f;
    private volatile long lastExposureNs = 0L;
    private volatile int lastIso = 0;
    private volatile int camFrameTicks = 0;
    private volatile long lastCamFpsTs = 0L;
    private volatile int measuredCamFps = 0;

    // State
    private volatile boolean active = false;
    private volatile boolean aeAwLock = false;
    private volatile boolean recording = false;
    private volatile long recStartMs = 0L;
    private volatile long recStartNs = 0L;
    private volatile String currentVideoName = null;
    private volatile File currentVideoFile = null;
    private volatile String currentImuName = null;
    private BufferedWriter imuWriter = null;
    private volatile long imuSampleCount = 0L;
    private volatile float maxRecSpeedDegS = 0f;
    private volatile int walkSteps = 0;
    private long lastStepMs = 0L;
    private float gravMagEma = 9.81f;
    private boolean hasHwStepDetector = false;
    private volatile int photoCount = 0;
    private volatile int videoCount = 0;
    private volatile String lastError = "";
    private volatile int lastSharpness = 0;
    private volatile int lastLuma = 128;

    // Live IMU telemetry (400 Hz hardware gyro + accel + rotation vector azimuth!)
    private volatile float gyroDegS = 0f;
    private volatile float lastGx = 0f, lastGy = 0f, lastGz = 0f;
    private volatile float lastAx = 0f, lastAy = 0f, lastAz = 0f;
    private volatile float tiltDeg = 0f;
    private volatile float pitchDeg = 0f;
    private volatile float azimuthDeg = 0f;
    private final float[] rotMat = new float[9];
    private final float[] remapMat = new float[9];
    private final float[] orientAngles = new float[3];
    private volatile int frameTicks = 0;
    private volatile long lastFpsTs = 0L;
    private volatile int measuredFps = 0;

    // Still capture
    private final java.util.concurrent.atomic.AtomicBoolean photoInFlight = new java.util.concurrent.atomic.AtomicBoolean(false);
    private boolean surfaceCallbackAdded = false;
    private volatile BurstJob burstJob;
    private Bitmap decodeBitmap;

    // Per-lens facts, read once from the characteristics
    private final java.util.LinkedHashMap<String, LensInfo> lensInfos = new java.util.LinkedHashMap<>();
    private volatile LensInfo lens = new LensInfo();

    // AE/AWB lock: automatic after convergence, AE renewed per light zone
    private final Object previewLock = new Object();
    private volatile boolean autoLock = true;
    private volatile boolean awbLock = false;
    private volatile boolean tooDark = false;
    private volatile int exposureZone = 0;
    private volatile long lockedExpNs = 0L;
    private volatile int lockedIso = 0;
    private volatile int lockedBoost = 100;
    private volatile int lastBoost = 100;
    private volatile int lastAfState = -1;
    private volatile RggbChannelVector lastGains = null;
    private volatile int faceCount = 0;
    private final CaptureMath.ConvergenceTracker convergence = new CaptureMath.ConvergenceTracker(8, 700L);
    private final CaptureMath.ZoneWatcher zoneWatcher = new CaptureMath.ZoneWatcher();

    // Live analysis stream (about 4 fps, 160x120 Y/Cb/Cr for vision.js)
    private static final long ANALYSIS_PERIOD_MS = 240L;
    private final Object frameLock = new Object();
    private final byte[] liveGrid = new byte[CaptureMath.GRID_W * CaptureMath.GRID_H * 3];
    private int liveSeq = 0;
    private long lastAnalysisMs = 0L;
    private volatile double liveLuma = 128;
    private int sessionFallback = 0;

    // Motion
    private final CaptureMath.GyroRing gyroRing = new CaptureMath.GyroRing(2400);
    private final CaptureMath.StepCounter accSteps = new CaptureMath.StepCounter();
    private volatile int hwSteps = 0;
    private boolean hwStepsUsable = false;
    private boolean useGameVec = false;
    private volatile float camAzDeg = 0f;
    private volatile float camElevDeg = 0f;
    private volatile float camRollDeg = 0f;
    private final float[] lookMat = new float[9];
    /** Magnetic heading minus gyro heading, taken once, so sectors still line up after the app restarts. */
    private double headingOffset = Double.NaN;
    private double magneticAz = Double.NaN;

    /** Everything the capture code needs to know about one physical lens. */
    private static final class LensInfo {
        String id = "", label = "", hwLevel = "UNKNOWN";
        float focalMm = 0f, sensorW = 0f, sensorH = 0f;
        int photoW = 0, photoH = 0;
        double fxPx = 0;
        boolean ois = false, manual = false, hasAf = false, contPicture = false, contVideo = false;
        boolean aeLockable = true, awbLockable = true, realtimeTs = false, boostRange = false;
        int isoMin = 0, isoMax = 0;
        long expMinNs = 0L, expMaxNs = 0L;
        int faceMode = CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF;
        int tonemapMode = -1, nrStill = -1, edgeStill = -1;
        Range<Integer> photoFps = null;
        Size analysisSize = null;
    }

    /** Collects one burst: every Image is copied and closed at once, results are matched by sensor timestamp. */
    private static final class BurstJob {
        final int expected;
        final CountDownLatch done = new CountDownLatch(1);
        final java.util.TreeMap<Long, byte[]> jpegs = new java.util.TreeMap<>();
        final java.util.HashMap<Long, TotalCaptureResult> results = new java.util.HashMap<>();
        int lost = 0;

        BurstJob(int expected) {
            this.expected = expected;
        }

        synchronized void onJpeg(long ts, byte[] data) {
            jpegs.put(ts, data);
            check();
        }

        synchronized void onResult(TotalCaptureResult r) {
            Long ts = r.get(CaptureResult.SENSOR_TIMESTAMP);
            if (ts != null) results.put(ts, r);
            check();
        }

        synchronized void onLost() {
            lost++;
            check();
        }

        private void check() {
            if (jpegs.size() + lost >= expected && results.size() + lost >= expected) done.countDown();
        }
    }

    private final SurfaceHolder.Callback surfaceCallback = new SurfaceHolder.Callback() {
        @Override
        public void surfaceCreated(SurfaceHolder holder) {
            surfaceReady = true;
            configureTransform(surfaceView.getWidth(), surfaceView.getHeight());
            openCameraInternal();
        }

        @Override
        public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
            surfaceReady = true;
            configureTransform(width, height);
        }

        @Override
        public void surfaceDestroyed(SurfaceHolder holder) {
            surfaceReady = false;
            closeCameraInternal();
        }
    };

    public NativeCamera2Controller(Context ctx, SurfaceView sv) {
        this.context = ctx.getApplicationContext();
        this.surfaceView = sv;
        this.cameraManager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.sensorManager = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        this.powerManager = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
        this.mediaDir = new File(context.getFilesDir(), "native_media");
        if (!mediaDir.exists()) mediaDir.mkdirs();
        detectDeviceProfile();
        discoverLenses();
    }

    private static class LensEntry {
        final String id;
        final float focalMm;
        final int maxW;
        final int maxH;
        final float maxMp;
        LensEntry(String id, float focalMm, int maxW, int maxH) {
            this.id = id;
            this.focalMm = focalMm;
            this.maxW = maxW;
            this.maxH = maxH;
            this.maxMp = (maxW * (float) maxH) / 1_000_000f;
        }
    }

    public static int computeCapabilityScore(
            float ramGb, int cpuCores, String hwLevel,
            boolean has4k, boolean has4k60, boolean has60fps,
            boolean hasUltra, boolean hasTele, boolean hasDepth,
            boolean hasOis, String focusCalib,
            boolean hasRaw, boolean hasManual, boolean hasHwStep, boolean hasGyro) {
        return DeviceCapabilityMath.computeCapabilityScore(
                ramGb, cpuCores, hwLevel, has4k, has4k60, has60fps,
                hasUltra, hasTele, hasDepth, hasOis, focusCalib,
                hasRaw, hasManual, hasHwStep, hasGyro);
    }

    public static String classifyTier(int score) {
        return DeviceCapabilityMath.classifyTier(score);
    }

    public static String tierLabelTr(String tier) {
        return DeviceCapabilityMath.tierLabelTr(tier);
    }

    public static int recommendVideoBitrate(String quality, String tier, int thermalStatus) {
        return DeviceCapabilityMath.recommendVideoBitrate(quality, tier, thermalStatus);
    }

    private void refreshTierAndProfile() {
        // The score rates the phone: a simpler ultra-wide lens must not cost it burst frames, JPEG quality or gyro rate.
        capScore = Math.max(capScore, computeCapabilityScore(
                totalRamGb, cpuCores, hwLevel,
                has4k, has4k60, has60fps,
                ultraCamId != null, teleCamId != null, hasHardwareDepth,
                hasOis, focusCalib,
                hasRaw, hasManualSensor, hasHwStepDetector, hasGyro));
        deviceTier = classifyTier(capScore);
        tierLabel = tierLabelTr(deviceTier);
        if ("ULTRA".equals(deviceTier)) {
            photoJpegQuality = 98;
            imuSampleDiv = 1;
        } else if ("PRO".equals(deviceTier)) {
            photoJpegQuality = 96;
            imuSampleDiv = 2;
        } else if ("BALANCED".equals(deviceTier)) {
            photoJpegQuality = 94;
            imuSampleDiv = 4;
        } else {
            photoJpegQuality = 90;
            imuSampleDiv = 8;
        }
    }

    private void detectDeviceProfile() {
        try {
            cpuCores = Runtime.getRuntime().availableProcessors();
            ActivityManager am = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
            if (am != null) {
                ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
                am.getMemoryInfo(mi);
                totalRamGb = mi.totalMem / (1024f * 1024f * 1024f);
            }
            if (sensorManager != null) {
                hasGyro = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null;
                hasRotVec = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR) != null;
                hasHwStepDetector = sensorManager.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR) != null;
            }
            refreshTierAndProfile();
        } catch (Exception ignored) {}
    }

    private int getThermalStatus() {
        try {
            if (Build.VERSION.SDK_INT >= 29 && powerManager != null) {
                return powerManager.getCurrentThermalStatus();
            }
        } catch (Exception ignored) {}
        return 0;
    }

    public File getMediaDir() {
        return mediaDir;
    }

    private void discoverLenses() {
        try {
            List<LensEntry> backLenses = new ArrayList<>();
            List<String> candidates = new ArrayList<>(Arrays.asList(cameraManager.getCameraIdList()));
            // Xiaomi/HyperOS hides aux lenses (like ultra-wide "3") from getCameraIdList() on some builds.
            for (String extra : new String[]{"2", "3", "4", "5"}) {
                if (!candidates.contains(extra)) candidates.add(extra);
            }
            for (String id : candidates) {
                CameraCharacteristics cc;
                try {
                    cc = cameraManager.getCameraCharacteristics(id);
                } catch (Exception skip) {
                    continue;
                }
                Integer facing = cc.get(CameraCharacteristics.LENS_FACING);
                float[] focals = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
                if (facing == null || focals == null || focals.length == 0) continue;
                float f = focals[0];
                StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                if (map == null) continue;
                Size[] jpegSizes = map.getOutputSizes(ImageFormat.JPEG);
                int maxW = 0, maxH = 0;
                if (jpegSizes != null) {
                    for (Size s : jpegSizes) {
                        if ((long) s.getWidth() * s.getHeight() > (long) maxW * maxH) {
                            maxW = s.getWidth();
                            maxH = s.getHeight();
                        }
                    }
                }
                if (facing == CameraCharacteristics.LENS_FACING_FRONT) {
                    if (frontCamId == null) frontCamId = id;
                } else if (facing == CameraCharacteristics.LENS_FACING_BACK && maxW >= 1920) {
                    backLenses.add(new LensEntry(id, f, maxW, maxH));
                }
            }
            if (!backLenses.isEmpty()) {
                Collections.sort(backLenses, (a, b) -> Float.compare(a.focalMm, b.focalMm));
                // Pick true 1x main lens (focal ~3.5..7.5mm preferred, never accidentally selecting a 3x telephoto!)
                LensEntry main = backLenses.get(0);
                int bestMainScore = -1;
                for (LensEntry le : backLenses) {
                    int sc = (le.focalMm >= 3.5f && le.focalMm <= 7.8f ? 100 : (le.focalMm >= 3.2f ? 50 : 10));
                    sc += Math.min(40, Math.round(le.maxMp));
                    if (sc > bestMainScore) {
                        bestMainScore = sc;
                        main = le;
                    }
                }
                wideCamId = main.id;
                mainFocalMm = main.focalMm;
                maxSensorMp = main.maxMp;
                // Ultra-wide (0.6x): shortest focal < 3.2mm distinct from main
                for (LensEntry le : backLenses) {
                    if (!le.id.equals(wideCamId) && le.focalMm < 3.2f && le.maxW >= 2500) {
                        ultraCamId = le.id;
                        break;
                    }
                }
                // Telephoto (2x..5x): longest focal >= 1.55x main distinct from main & ultra
                for (int i = backLenses.size() - 1; i >= 0; i--) {
                    LensEntry le = backLenses.get(i);
                    if (!le.id.equals(wideCamId) && !le.id.equals(ultraCamId)
                            && mainFocalMm > 0f && le.focalMm >= mainFocalMm * 1.55f && le.maxW >= 2500) {
                        teleCamId = le.id;
                        teleFocalMm = le.focalMm;
                        teleZoomRatio = Math.round((teleFocalMm / mainFocalMm) * 10f) / 10f;
                        break;
                    }
                }
            }
            activeCamId = wideCamId != null ? wideCamId : frontCamId;
            if (activeCamId != null) readCharacteristics(activeCamId);
            addLensInfo("ultra", ultraCamId);
            addLensInfo("wide", wideCamId);
            addLensInfo("tele", teleCamId);
        } catch (Exception e) {
            lastError = "discoverLenses: " + e.getMessage();
        }
    }

    private void addLensInfo(String label, String id) {
        if (id == null) return;
        try {
            LensInfo li = readLensInfo(id);
            li.label = label;
            lensInfos.put(label, li);
        } catch (Exception e) {
            lastError = "lens " + label + ": " + e.getMessage();
        }
    }

    private static boolean has(int[] modes, int want) {
        if (modes == null) return false;
        for (int m : modes) if (m == want) return true;
        return false;
    }

    private LensInfo readLensInfo(String id) throws CameraAccessException {
        CameraCharacteristics cc = cameraManager.getCameraCharacteristics(id);
        LensInfo li = new LensInfo();
        li.id = id;
        float[] focals = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        if (focals != null && focals.length > 0) li.focalMm = focals[0];
        android.util.SizeF phys = cc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        if (phys != null) {
            li.sensorW = phys.getWidth();
            li.sensorH = phys.getHeight();
        }
        li.ois = has(cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION),
                CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON);
        li.manual = has(cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES),
                CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR);
        Range<Integer> iso = cc.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
        Range<Long> exp = cc.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        if (iso != null && exp != null) {
            li.isoMin = iso.getLower();
            li.isoMax = iso.getUpper();
            li.expMinNs = exp.getLower();
            li.expMaxNs = exp.getUpper();
        } else {
            li.manual = false;
        }
        li.manual = li.manual && has(cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES), CaptureRequest.CONTROL_AE_MODE_OFF);
        li.boostRange = cc.get(CameraCharacteristics.CONTROL_POST_RAW_SENSITIVITY_BOOST_RANGE) != null;
        int[] af = cc.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
        li.contPicture = has(af, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        li.contVideo = has(af, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
        Float minFocus = cc.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        li.hasAf = li.contPicture && (minFocus == null || minFocus > 0f);
        li.aeLockable = !Boolean.FALSE.equals(cc.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE));
        li.awbLockable = !Boolean.FALSE.equals(cc.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE));
        Integer tsSrc = cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
        li.realtimeTs = tsSrc != null && tsSrc == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME;
        int[] faces = cc.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES);
        if (has(faces, CaptureRequest.STATISTICS_FACE_DETECT_MODE_SIMPLE)) {
            li.faceMode = CaptureRequest.STATISTICS_FACE_DETECT_MODE_SIMPLE;
        } else if (has(faces, CaptureRequest.STATISTICS_FACE_DETECT_MODE_FULL)) {
            li.faceMode = CaptureRequest.STATISTICS_FACE_DETECT_MODE_FULL;
        }
        int[] tone = cc.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES);
        Integer curvePts = cc.get(CameraCharacteristics.TONEMAP_MAX_CURVE_POINTS);
        if (has(tone, CaptureRequest.TONEMAP_MODE_PRESET_CURVE)) li.tonemapMode = CaptureRequest.TONEMAP_MODE_PRESET_CURVE;
        else if (has(tone, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE) && curvePts != null && curvePts >= 16) {
            li.tonemapMode = CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE;
        }
        // FAST instead of HIGH_QUALITY: heavy denoise and sharpening paint a different fake texture into every view.
        if (has(cc.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES), CaptureRequest.NOISE_REDUCTION_MODE_FAST)) {
            li.nrStill = CaptureRequest.NOISE_REDUCTION_MODE_FAST;
        }
        if (has(cc.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES), CaptureRequest.EDGE_MODE_FAST)) {
            li.edgeStill = CaptureRequest.EDGE_MODE_FAST;
        }
        // Photo preview may drop its frame rate, otherwise AE cannot meter a dark hall beyond 33 ms.
        Range<Integer>[] fps = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
        if (fps != null) {
            for (Range<Integer> r : fps) {
                if (r.getUpper() > 30 || r.getUpper() < 24 || r.getLower() < 7) continue;
                if (li.photoFps == null || r.getUpper() > li.photoFps.getUpper()
                        || (r.getUpper().equals(li.photoFps.getUpper()) && r.getLower() < li.photoFps.getLower())) {
                    li.photoFps = r;
                }
            }
        }
        StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map != null) {
            Size ps = chooseBestPhotoSize(map);
            li.photoW = ps.getWidth();
            li.photoH = ps.getHeight();
            Size[] yuv = map.getOutputSizes(ImageFormat.YUV_420_888);
            if (yuv != null) {
                double want = li.photoW / (double) Math.max(1, li.photoH);
                double bestCost = Double.MAX_VALUE;
                for (Size z : yuv) {
                    if (z.getWidth() < 320 || z.getWidth() > 1300) continue;
                    double cost = Math.abs(z.getWidth() / (double) z.getHeight() - want) * 4000 + Math.abs(z.getWidth() - 640);
                    if (cost < bestCost) {
                        bestCost = cost;
                        li.analysisSize = z;
                    }
                }
            }
        }
        android.graphics.Rect act = cc.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        Size pix = cc.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE);
        float[] calib = Build.VERSION.SDK_INT >= 23 ? cc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION) : null;
        li.fxPx = CaptureMath.focalPx(li.focalMm, Math.max(li.sensorW, li.sensorH),
                pix != null ? Math.max(pix.getWidth(), pix.getHeight()) : 0,
                act != null ? Math.max(act.width(), act.height()) : 0,
                Math.max(li.photoW, li.photoH), calib != null && calib.length > 0 ? calib[0] : 0);
        return li;
    }

    public synchronized void start() {
        if (camThread == null) {
            camThread = new HandlerThread("NativeCam2");
            camThread.start();
            camHandler = new Handler(camThread.getLooper());
        }
        Sensor gyro = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        Sensor accel = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        Sensor rotVec = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        Sensor stepDet = sensorManager.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR);
        if (gyro != null) sensorManager.registerListener(this, gyro, SensorManager.SENSOR_DELAY_FASTEST);
        if (accel != null) sensorManager.registerListener(this, accel, SensorManager.SENSOR_DELAY_GAME);
        if (rotVec != null) sensorManager.registerListener(this, rotVec, SensorManager.SENSOR_DELAY_GAME);
        // Android 10+ silently delivers no step events without ACTIVITY_RECOGNITION: trust the chip only when allowed.
        hwStepsUsable = stepDet != null && (Build.VERSION.SDK_INT < 29
                || context.checkSelfPermission("android.permission.ACTIVITY_RECOGNITION") == android.content.pm.PackageManager.PERMISSION_GRANTED);
        if (hwStepsUsable) sensorManager.registerListener(this, stepDet, SensorManager.SENSOR_DELAY_FASTEST);
        // Compass-free orientation: iron and display cases in a museum bend the magnetic heading.
        Sensor gameVec = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
        useGameVec = gameVec != null;
        headingOffset = Double.NaN;
        magneticAz = Double.NaN;
        if (gameVec != null) sensorManager.registerListener(this, gameVec, SensorManager.SENSOR_DELAY_GAME);

        if (!surfaceCallbackAdded) {
            surfaceView.getHolder().addCallback(surfaceCallback);
            surfaceCallbackAdded = true;
        }
        if (surfaceReady || (surfaceView.getHolder().getSurface() != null && surfaceView.getHolder().getSurface().isValid())) {
            surfaceReady = true;
            configureTransform(surfaceView.getWidth(), surfaceView.getHeight());
            openCameraInternal();
        }
    }

    public synchronized void stop() {
        try { sensorManager.unregisterListener(this); } catch (Exception ignored) {}
        if (recording) {
            stopVideo();
        }
        closeCameraInternal();
        if (camThread != null) {
            camThread.quitSafely();
            try { camThread.join(1200); } catch (InterruptedException ignored) {}
            camThread = null;
            camHandler = null;
        }
        if (!photoInFlight.get()) decodeBitmap = null;
    }

    private void configureTransform(int viewW, int viewH) {
        // Zero-copy SurfaceView aspect fit (sizes the SurfaceView LayoutParams instead of GPU shader Matrix copy!)
        surfaceView.post(() -> {
            ViewGroup parent = (ViewGroup) surfaceView.getParent();
            if (parent == null || parent.getWidth() <= 0 || parent.getHeight() <= 0) return;
            int pw = parent.getWidth();
            int ph = parent.getHeight();
            float bufW = (sensorOrientation == 90 || sensorOrientation == 270) ? videoH : videoW;
            float bufH = (sensorOrientation == 90 || sensorOrientation == 270) ? videoW : videoH;
            float scale = Math.max(pw / bufW, ph / bufH);
            int tw = Math.round(bufW * scale);
            int th = Math.round(bufH * scale);
            FrameLayout.LayoutParams lp = (FrameLayout.LayoutParams) surfaceView.getLayoutParams();
            if (lp.width != tw || lp.height != th) {
                lp.width = tw;
                lp.height = th;
                lp.gravity = android.view.Gravity.CENTER;
                surfaceView.setLayoutParams(lp);
            }
        });
    }

    private Size chooseBestPhotoSize(StreamConfigurationMap map) {
        Size[] sizes = map.getOutputSizes(ImageFormat.JPEG);
        if (sizes == null || sizes.length == 0) return new Size(1920, 1080);
        // Adapt safe capture cap by device RAM/tier: Flagship/Pro 12MP (4160px), Balanced 4096px, Lite 3264px!
        int maxCapW = "LITE".equals(deviceTier) ? 3264 : ("BALANCED".equals(deviceTier) ? 4096 : 4160);
        Size best = sizes[0];
        long bestArea = 0;
        for (Size s : sizes) {
            long area = (long) s.getWidth() * s.getHeight();
            if (s.getWidth() <= maxCapW && area > bestArea) {
                bestArea = area;
                best = s;
            }
        }
        return best;
    }

    private Size chooseBestVideoSize(StreamConfigurationMap map) {
        Size[] sizes = map.getOutputSizes(MediaRecorder.class);
        if (sizes == null || sizes.length == 0) return new Size(1920, 1080);
        has4k = false;
        has4k60 = false;
        Size found4k = null;
        Size found1080 = null;
        for (Size s : sizes) {
            if (s.getWidth() == 3840 && s.getHeight() == 2160) {
                has4k = true;
                found4k = s;
                if (has60fps) {
                    try {
                        long minDurNs = map.getOutputMinFrameDuration(MediaRecorder.class, s);
                        if (minDurNs > 0L && minDurNs <= 17_500_000L) {
                            has4k60 = true;
                        }
                    } catch (Exception ignored) {}
                }
            }
            if (s.getWidth() == 1920 && s.getHeight() == 1080) {
                found1080 = s;
            }
        }
        if ("4k60".equals(videoQuality) && has4k60 && found4k != null) {
            useHevc = true;
            targetVideoFps = 60;
            videoBitrate = recommendVideoBitrate("4k60", deviceTier, getThermalStatus());
            return found4k;
        }
        if ("4k".equals(videoQuality) && found4k != null) {
            useHevc = true;
            targetVideoFps = 30;
            videoBitrate = recommendVideoBitrate("4k", deviceTier, getThermalStatus());
            return found4k;
        }
        if ("1080p60".equals(videoQuality) && has60fps && found1080 != null) {
            useHevc = false;
            targetVideoFps = 60;
            videoBitrate = recommendVideoBitrate("1080p60", deviceTier, getThermalStatus());
            return found1080;
        }
        useHevc = false;
        targetVideoFps = 30;
        videoBitrate = recommendVideoBitrate("1080p", deviceTier, getThermalStatus());
        if (found1080 != null) return found1080;
        Size best = sizes[0];
        long bestArea = 0;
        for (Size s : sizes) {
            long area = (long) s.getWidth() * s.getHeight();
            if (s.getWidth() <= 1920 && s.getHeight() <= 1440 && area > bestArea) {
                bestArea = area;
                best = s;
            }
        }
        return best;
    }

    public String setQuality(String mode) {
        if (recording) return "{\"ok\":false,\"error\":\"Kayıt sırasında kalite değiştirilemez\"}";
        if ("4k60".equalsIgnoreCase(mode)) {
            videoQuality = has4k60 ? "4k60" : (has4k ? "4k" : "1080p");
        } else if ("4k".equalsIgnoreCase(mode)) {
            videoQuality = has4k ? "4k" : "1080p";
        } else if ("1080p60".equalsIgnoreCase(mode)) {
            videoQuality = has60fps ? "1080p60" : "1080p";
        } else {
            videoQuality = "1080p";
        }
        openCameraInternal();
        return getStatusJson();
    }

    public static float decodeDepth16Meters(int rawUnsigned16) {
        return DeviceCapabilityMath.decodeDepth16Meters(rawUnsigned16);
    }

    private void readCharacteristics(String id) {
        try {
            CameraCharacteristics cc = cameraManager.getCameraCharacteristics(id);
            float[] focals = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            if (focals != null && focals.length > 0) focalMm = focals[0];
            android.util.SizeF phys = cc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
            if (phys != null) {
                sensorW = phys.getWidth();
                sensorH = phys.getHeight();
            }
            Integer orient = cc.get(CameraCharacteristics.SENSOR_ORIENTATION);
            sensorOrientation = orient != null ? orient : 90;

            // Hardware level telemetry
            Integer hwl = cc.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL);
            if (hwl != null) {
                hwLevel = hwl == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 ? "LEVEL_3"
                        : hwl == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL ? "FULL"
                        : hwl == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED ? "LIMITED"
                        : "LEGACY";
            }

            // Probe hardware DEPTH16 / RAW / MANUAL_SENSOR / LOGICAL_MULTI_CAM capabilities
            hasHardwareDepth = false;
            hasRaw = false;
            hasManualSensor = false;
            hasLogicalMultiCam = false;
            depthSize = null;
            int[] caps = cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
            if (caps != null) {
                for (int c : caps) {
                    if (c == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_DEPTH_OUTPUT) hasHardwareDepth = true;
                    if (c == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW) hasRaw = true;
                    if (c == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) hasManualSensor = true;
                    if (Build.VERSION.SDK_INT >= 28 && c == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) {
                        hasLogicalMultiCam = true;
                    }
                }
            }
            if (hasHardwareDepth) {
                StreamConfigurationMap dm = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                if (dm != null) {
                    Size[] ds = dm.getOutputSizes(ImageFormat.DEPTH16);
                    if (ds != null && ds.length > 0) depthSize = ds[0];
                    else hasHardwareDepth = false;
                }
            }
            // Probe physical OIS (used strictly on STILL photos to stop hand shake without cropping FOV!)
            hasOis = false;
            int[] oisModes = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
            if (oisModes != null) {
                for (int m : oisModes) {
                    if (m == CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON) {
                        hasOis = true;
                        break;
                    }
                }
            }
            // Prefer 50 Hz antibanding (Turkish indoor LED/fluorescent corridors) to avoid flicker bands!
            hasAntibanding50Hz = false;
            int[] abModes = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_ANTIBANDING_MODES);
            if (abModes != null) {
                for (int m : abModes) {
                    if (m == CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_50HZ) {
                        hasAntibanding50Hz = true;
                        break;
                    }
                }
            }
            // Probe AF focus-distance calibration (powers FREE zero-FPS-cost optical wall distance meter!)
            Integer fcal = cc.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION);
            if (fcal != null && fcal == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED) {
                focusCalib = "calibrated";
            } else if (fcal != null && fcal == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE) {
                focusCalib = "approx";
            } else {
                focusCalib = "uncalibrated";
            }
            // Pick rock-solid constant FPS range (60-60 in 1080p60 mode, else 30-30!)
            Range<Integer>[] fpsRanges = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            has60fps = false;
            int wantFps = ("1080p60".equals(videoQuality) || "4k60".equals(videoQuality)) ? 60 : 30;
            lockedFpsRange = new Range<>(30, 30);
            if (fpsRanges != null && fpsRanges.length > 0) {
                Range<Integer> best = null;
                for (Range<Integer> r : fpsRanges) {
                    if (r.getUpper() >= 60) has60fps = true;
                    if (r.getLower() == wantFps && r.getUpper() == wantFps) {
                        best = r;
                    }
                }
                if (best == null) {
                    for (Range<Integer> r : fpsRanges) {
                        if (r.getLower() == 30 && r.getUpper() == 30) {
                            best = r;
                            break;
                        }
                    }
                }
                if (best == null) {
                    for (Range<Integer> r : fpsRanges) {
                        if (r.getUpper() == 30 && r.getLower() >= 24) {
                            if (best == null || r.getLower() > best.getLower()) best = r;
                        }
                    }
                }
                if (best == null) {
                    for (Range<Integer> r : fpsRanges) {
                        if (r.getUpper() >= 24 && r.getUpper() <= 30) {
                            if (best == null || r.getLower() > best.getLower()) best = r;
                        }
                    }
                }
                if (best != null) lockedFpsRange = best;
            }

            StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map != null) {
                Size pSz = chooseBestPhotoSize(map);
                photoW = pSz.getWidth();
                photoH = pSz.getHeight();
                Size vSz = chooseBestVideoSize(map);
                videoW = vSz.getWidth();
                videoH = vSz.getHeight();
            }
            refreshTierAndProfile();
        } catch (Exception e) {
            lastError = "chars: " + e.getMessage();
        }
    }

    @SuppressLint("MissingPermission")
    private void openCameraInternal() {
        final int myEpoch;
        final String targetId;
        synchronized (camLock) {
            if (camHandler == null || activeCamId == null) return;
            closeCameraInternalLocked();
            myEpoch = ++cameraEpoch;
            targetId = activeCamId;
        }
        readCharacteristics(targetId);
        try {
            LensInfo li = readLensInfo(targetId);
            li.label = currentLens;
            li.hwLevel = hwLevel;
            lens = li;
            if (li.photoW > 0) {
                photoW = li.photoW;
                photoH = li.photoH;
            }
        } catch (Exception e) {
            lastError = "lens: " + e.getMessage();
        }
        sessionFallback = 0;
        configureTransform(surfaceView.getWidth(), surfaceView.getHeight());
        try {
            cameraManager.openCamera(targetId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    synchronized (camLock) {
                        if (myEpoch != cameraEpoch) {
                            try { camera.close(); } catch (Exception ignored) {}
                            return;
                        }
                        cameraDevice = camera;
                        active = true;
                        lastError = "";
                    }
                    startPreviewSession(myEpoch);
                }

                @Override
                public void onDisconnected(CameraDevice camera) {
                    try { camera.close(); } catch (Exception ignored) {}
                    synchronized (camLock) {
                        if (myEpoch == cameraEpoch) {
                            cameraDevice = null;
                            active = false;
                        }
                    }
                }

                @Override
                public void onError(CameraDevice camera, int error) {
                    try { camera.close(); } catch (Exception ignored) {}
                    synchronized (camLock) {
                        if (myEpoch == cameraEpoch) {
                            cameraDevice = null;
                            active = false;
                            lastError = "Camera2 error " + error;
                        }
                    }
                }
            }, camHandler);
        } catch (SecurityException se) {
            synchronized (camLock) {
                if (myEpoch == cameraEpoch) {
                    lastError = "Kamera izni verilmedi";
                    active = false;
                }
            }
        } catch (CameraAccessException | IllegalStateException e) {
            synchronized (camLock) {
                if (myEpoch == cameraEpoch) {
                    lastError = "CameraAccess: " + e.getMessage();
                    active = false;
                }
            }
        }
    }

    private void closeCameraInternal() {
        synchronized (camLock) {
            closeCameraInternalLocked();
        }
    }

    private void closeCameraInternalLocked() {
        cameraEpoch++;
        active = false;
        CameraCaptureSession sess = captureSession;
        captureSession = null;
        CameraDevice dev = cameraDevice;
        cameraDevice = null;
        ImageReader jr = jpegReader;
        jpegReader = null;
        ImageReader dr = depthReader;
        depthReader = null;
        ImageReader ar = analysisReader;
        analysisReader = null;
        try { if (sess != null) sess.close(); } catch (Exception ignored) {}
        try { if (dev != null) dev.close(); } catch (Exception ignored) {}
        try { if (jr != null) jr.close(); } catch (Exception ignored) {}
        try { if (dr != null) dr.close(); } catch (Exception ignored) {}
        try { if (ar != null) ar.close(); } catch (Exception ignored) {}
    }

    private void applyPhotogrammetryControls(CaptureRequest.Builder b) {
        applyPhotogrammetryControls(b, false);
    }

    private void applyPhotogrammetryControls(CaptureRequest.Builder b, boolean isStillPhoto) {
        // Turn OFF digital EIS so lens principal point & focal length stay rigidly fixed for COLMAP / 3DGS!
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE,
                hasAntibanding50Hz ? CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_50HZ
                                   : CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO);
        LensInfo li = lens;
        if (recording || b == videoBuilder) {
            // Locked constant FPS + FAST ISP modes guarantee zero frame drops during video!
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, lockedFpsRange);
            b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_FAST);
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_FAST);
            if (hasOis) {
                b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
            }
            if (li.contVideo) b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
        } else {
            if (!isStillPhoto) {
                b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, li.manual && li.photoFps != null ? li.photoFps : lockedFpsRange);
                b.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, li.faceMode);
            } else if (!li.manual) {
                // Without shutter control the frame rate is the only thing that keeps the exposure short.
                b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, lockedFpsRange);
            }
            // Same mild ISP and the same fixed tone curve for metering and for the photo, in every view.
            if (li.nrStill >= 0) b.set(CaptureRequest.NOISE_REDUCTION_MODE, li.nrStill);
            if (li.edgeStill >= 0) b.set(CaptureRequest.EDGE_MODE, li.edgeStill);
            if (li.tonemapMode == CaptureRequest.TONEMAP_MODE_PRESET_CURVE) {
                b.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_PRESET_CURVE);
                b.set(CaptureRequest.TONEMAP_PRESET_CURVE, CaptureRequest.TONEMAP_PRESET_CURVE_SRGB);
            } else if (li.tonemapMode == CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE) {
                float[] c = srgbCurve(16);
                b.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE);
                b.set(CaptureRequest.TONEMAP_CURVE, new android.hardware.camera2.params.TonemapCurve(c, c, c));
            }
            // OIS runs in the photo preview too, so it is already settled when the burst starts.
            if (li.ois) {
                b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON);
            }
            if (li.contPicture) b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        }
        // Light and colour are locked; focus never is, because one frozen distance blurs every other wall.
        if (li.aeLockable) b.set(CaptureRequest.CONTROL_AE_LOCK, aeAwLock);
        if (li.awbLockable) b.set(CaptureRequest.CONTROL_AWB_LOCK, awbLock);
    }

    private static float[] srgbCurve(int points) {
        float[] c = new float[points * 2];
        for (int i = 0; i < points; i++) {
            // Denser near black, where the sRGB curve bends.
            double x = Math.pow(i / (double) (points - 1), 2.0);
            double y = x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
            c[2 * i] = (float) x;
            c[2 * i + 1] = (float) Math.max(0.0, Math.min(1.0, y));
        }
        return c;
    }

    /** Pushes the current lock flags into the running preview. */
    private void refreshPreview() {
        synchronized (previewLock) {
            CameraCaptureSession sess = captureSession;
            if (previewBuilder == null || sess == null) return;
            try {
                applyPhotogrammetryControls(previewBuilder);
                sess.setRepeatingRequest(previewBuilder.build(), metaCallback, camHandler);
            } catch (Exception e) {
                lastError = "lock: " + e.getMessage();
            }
        }
    }

    private void lockExposureNow() {
        lockedExpNs = lastExposureNs;
        lockedIso = lastIso;
        lockedBoost = lastBoost;
        aeAwLock = true;
        awbLock = true;
        zoneWatcher.onLocked(System.currentTimeMillis());
        refreshPreview();
    }

    /** New light zone: brightness is metered again, white balance stays as it is so colours keep matching. */
    private void relockForZone() {
        exposureZone++;
        aeAwLock = false;
        convergence.reset();
        refreshPreview();
    }

    private final CameraCaptureSession.CaptureCallback metaCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            // Measure REAL hardware Camera2 ISP arrival FPS (immune to UI/WebView stalls!)
            camFrameTicks++;
            long now = System.currentTimeMillis();
            if (lastCamFpsTs == 0L) lastCamFpsTs = now;
            if (now - lastCamFpsTs >= 1000L) {
                measuredCamFps = Math.round(camFrameTicks * 1000f / (now - lastCamFpsTs));
                measuredFps = measuredCamFps;
                camFrameTicks = 0;
                lastCamFpsTs = now;
            }
            Float fd = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
            if (fd != null) {
                lastFocusDistance = fd;
                // Only estimate optical meters on calibrated/approx AF lenses!
                if (!"uncalibrated".equals(focusCalib)) {
                    float rawM = fd > 0.08f ? Math.min(20f, 1.0f / fd) : 0f;
                    estDistanceM = estDistanceM <= 0f ? rawM : (estDistanceM * 0.72f + rawM * 0.28f);
                } else {
                    estDistanceM = 0f;
                }
            }
            Long exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            if (exp != null) lastExposureNs = exp;
            Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
            if (iso != null) lastIso = iso;
            Integer boost = result.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST);
            lastBoost = boost != null && boost > 0 ? boost : 100;
            Integer af = result.get(CaptureResult.CONTROL_AF_STATE);
            lastAfState = af != null ? af : -1;
            RggbChannelVector gains = result.get(CaptureResult.COLOR_CORRECTION_GAINS);
            if (gains != null) lastGains = gains;
            Face[] faces = result.get(CaptureResult.STATISTICS_FACES);
            int sure = 0;
            if (faces != null) for (Face f : faces) if (f.getScore() >= 50) sure++;
            faceCount = sure;
            if (autoLock && !aeAwLock && !recording && videoBuilder == null && photoReady()) {
                Integer ae = result.get(CaptureResult.CONTROL_AE_STATE);
                Integer awb = result.get(CaptureResult.CONTROL_AWB_STATE);
                int aeOk = ae == null ? -1 : (ae == CaptureResult.CONTROL_AE_STATE_CONVERGED
                        || ae == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED ? 1 : 0);
                int awbOk = awb == null || awbLock ? -1 : (awb == CaptureResult.CONTROL_AWB_STATE_CONVERGED ? 1 : 0);
                double product = (double) lastExposureNs * Math.max(1, lastIso) * lastBoost;
                boolean settled = convergence.feed(aeOk, awbOk, product, now);
                CaptureMath.ExposurePlan plan = planNow();
                tooDark = settled && CaptureMath.tooDarkToLock(plan.underEv, liveLuma, "manual".equals(plan.mode));
                if (settled && !tooDark) lockExposureNow();
            }
        }
    };

    private boolean photoReady() {
        return active && jpegReader != null && captureSession != null;
    }

    private int uprightRotation() {
        return ((sensorOrientation % 360) + 360) % 360;
    }

    /** Small YUV stream for live warnings. Frames are dropped, never queued, and every Image is closed. */
    private void attachAnalysisReader(List<Surface> surfaces, CaptureRequest.Builder req) {
        Size z = lens.analysisSize;
        if (z == null) return;
        analysisReader = ImageReader.newInstance(z.getWidth(), z.getHeight(), ImageFormat.YUV_420_888, 2);
        analysisReader.setOnImageAvailableListener(reader -> {
            Image img = null;
            try {
                img = reader.acquireLatestImage();
                if (img == null) return;
                long now = System.currentTimeMillis();
                if (now - lastAnalysisMs < ANALYSIS_PERIOD_MS || photoInFlight.get()) return;
                lastAnalysisMs = now;
                Image.Plane[] p = img.getPlanes();
                double[] health;
                synchronized (frameLock) {
                    CaptureMath.yccGrid(p[0].getBuffer(), p[0].getRowStride(), p[0].getPixelStride(),
                            p[1].getBuffer(), p[1].getRowStride(), p[1].getPixelStride(),
                            p[2].getBuffer(), p[2].getRowStride(), p[2].getPixelStride(),
                            img.getWidth(), img.getHeight(), uprightRotation(), liveGrid);
                    liveSeq++;
                    health = CaptureMath.lumaHealth(liveGrid);
                }
                liveLuma = health[0];
                if (autoLock && aeAwLock && !recording
                        && zoneWatcher.feed(health[0], health[1], health[2], gyroDegS, now)) {
                    relockForZone();
                }
            } catch (IllegalStateException ignored) {
                // Reader closed while the camera was switching.
            } finally {
                if (img != null) img.close();
            }
        }, camHandler);
        surfaces.add(analysisReader.getSurface());
        req.addTarget(analysisReader.getSurface());
    }

    /** Latest live frame: 4-byte little-endian sequence number, then 160x120 Y, Cb and Cr planes. */
    public byte[] getLiveFrame() {
        byte[] out = new byte[4 + liveGrid.length];
        synchronized (frameLock) {
            ByteBuffer.wrap(out).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(liveSeq);
            System.arraycopy(liveGrid, 0, out, 4, liveGrid.length);
        }
        return out;
    }

    private void attachDepthReaderIfSupported(List<Surface> surfaces, CaptureRequest.Builder reqBuilder) {
        if (!hasHardwareDepth || depthSize == null) return;
        try {
            if (depthReader != null) depthReader.close();
            depthReader = ImageReader.newInstance(depthSize.getWidth(), depthSize.getHeight(), ImageFormat.DEPTH16, 2);
            depthReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireLatestImage();
                if (img == null) return;
                try {
                    long now = System.currentTimeMillis();
                    if (now - lastDepthTsMs < 150L) return;
                    lastDepthTsMs = now;
                    Image.Plane plane = img.getPlanes()[0];
                    ByteBuffer buf = plane.getBuffer().order(java.nio.ByteOrder.LITTLE_ENDIAN);
                    int w = img.getWidth(), h = img.getHeight();
                    int rs = plane.getRowStride(), ps = plane.getPixelStride();
                    float[] samples = new float[25];
                    int cnt = 0;
                    for (int dy = -2; dy <= 2; dy++) {
                        int y = Math.max(0, Math.min(h - 1, h / 2 + dy * Math.max(1, h / 20)));
                        for (int dx = -2; dx <= 2; dx++) {
                            int x = Math.max(0, Math.min(w - 1, w / 2 + dx * Math.max(1, w / 20)));
                            int off = y * rs + x * ps;
                            if (off + 2 <= buf.limit()) {
                                float dm = decodeDepth16Meters(buf.getShort(off) & 0xFFFF);
                                if (dm > 0f) {
                                    samples[cnt++] = dm;
                                }
                            }
                        }
                    }
                    if (cnt >= 3) {
                        Arrays.sort(samples, 0, cnt);
                        tofDistanceM = samples[cnt / 2];
                    }
                } finally {
                    img.close();
                }
            }, camHandler);
            surfaces.add(depthReader.getSurface());
            reqBuilder.addTarget(depthReader.getSurface());
        } catch (Exception e) {
            hasHardwareDepth = false;
            depthReader = null;
        }
    }

    private void startPreviewSession(final int myEpoch) {
        final CameraDevice dev;
        synchronized (camLock) {
            if (myEpoch != cameraEpoch || cameraDevice == null || !surfaceReady) return;
            dev = cameraDevice;
        }
        try {
            videoBuilder = null;
            if (autoLock) {
                aeAwLock = false;
                awbLock = false;
                tooDark = false;
                convergence.reset();
            }
            if (jpegReader != null) jpegReader.close();
            if (analysisReader != null) {
                analysisReader.close();
                analysisReader = null;
            }
            // Room for the whole burst plus two, so no frame of a burst can be dropped.
            jpegReader = ImageReader.newInstance(photoW, photoH, ImageFormat.JPEG, CaptureMath.burstCount(deviceTier) + 2);
            jpegReader.setOnImageAvailableListener(reader -> {
                try {
                    Image img;
                    while ((img = reader.acquireNextImage()) != null) {
                        try {
                            ByteBuffer buf = img.getPlanes()[0].getBuffer();
                            byte[] bytes = new byte[buf.remaining()];
                            buf.get(bytes);
                            BurstJob job = burstJob;
                            if (job != null) job.onJpeg(img.getTimestamp(), bytes);
                        } finally {
                            img.close();
                        }
                    }
                } catch (IllegalStateException ignored) {
                    // Reader closed while the camera was switching.
                }
            }, camHandler);

            Surface previewSurface = surfaceView.getHolder().getSurface();
            final CaptureRequest.Builder req = dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            req.addTarget(previewSurface);
            applyPhotogrammetryControls(req);
            previewBuilder = req;

            List<Surface> surfaces = new ArrayList<>();
            surfaces.add(previewSurface);
            surfaces.add(jpegReader.getSurface());
            // Fewer extra streams on each retry: phones only guarantee preview + YUV + JPEG together.
            if (sessionFallback < 2) attachAnalysisReader(surfaces, req);
            if (sessionFallback < 1) attachDepthReaderIfSupported(surfaces, req);
            synchronized (camLock) {
                if (myEpoch != cameraEpoch || dev != cameraDevice || !active) return;
            }
            dev.createCaptureSession(surfaces, new CameraCaptureSession.StateCallback() {
                @Override
                public void onConfigured(CameraCaptureSession session) {
                    synchronized (camLock) {
                        if (myEpoch != cameraEpoch || dev != cameraDevice || !active) {
                            try { session.close(); } catch (Exception ignored) {}
                            return;
                        }
                        captureSession = session;
                    }
                    try {
                        session.setRepeatingRequest(req.build(), metaCallback, camHandler);
                    } catch (CameraAccessException | IllegalStateException e) {
                        synchronized (camLock) {
                            if (myEpoch == cameraEpoch) lastError = "repeating: " + e.getMessage();
                        }
                    }
                }

                @Override
                public void onConfigureFailed(CameraCaptureSession session) {
                    synchronized (camLock) {
                        if (myEpoch != cameraEpoch) return;
                        if (sessionFallback >= 2) {
                            lastError = "Preview session failed";
                            return;
                        }
                        sessionFallback = hasHardwareDepth && sessionFallback == 0 ? 1 : 2;
                    }
                    startPreviewSession(myEpoch);
                }
            }, camHandler);
        } catch (Exception e) {
            synchronized (camLock) {
                if (myEpoch == cameraEpoch) lastError = "startPreview: " + e.getMessage();
            }
        }
    }

    /** Full-resolution luma of a JPEG, or null when memory does not allow it. dims receives {w, h}. */
    private byte[] decodeLuma(byte[] jpeg, int[] dims, byte[] reuse) {
        try {
            BitmapFactory.Options o = new BitmapFactory.Options();
            o.inMutable = true;
            o.inPreferredConfig = Bitmap.Config.ARGB_8888;
            o.inBitmap = decodeBitmap;
            Bitmap bmp;
            try {
                bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, o);
            } catch (IllegalArgumentException sizeChanged) {
                o.inBitmap = null;
                bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, o);
            }
            if (bmp == null) return null;
            decodeBitmap = bmp;
            int w = bmp.getWidth(), h = bmp.getHeight();
            dims[0] = w;
            dims[1] = h;
            byte[] y = reuse != null && reuse.length == w * h ? reuse : new byte[w * h];
            int rows = 64;
            int[] px = new int[w * rows];
            for (int r = 0; r < h; r += rows) {
                int n = Math.min(rows, h - r);
                bmp.getPixels(px, 0, w, 0, r, w, n);
                int off = r * w;
                for (int i = 0; i < n * w; i++) {
                    int c = px[i];
                    y[off + i] = (byte) ((77 * ((c >> 16) & 255) + 150 * ((c >> 8) & 255) + 29 * (c & 255)) >> 8);
                }
            }
            return y;
        } catch (OutOfMemoryError oom) {
            decodeBitmap = null;
            return null;
        }
    }

    private static int exifOrientation(byte[] jpeg) {
        try {
            return new android.media.ExifInterface(new java.io.ByteArrayInputStream(jpeg))
                    .getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 0);
        } catch (Exception e) {
            return 0;
        }
    }

    private long sensorToBootOffsetNs() {
        return lens.realtimeTs ? 0L : android.os.SystemClock.elapsedRealtimeNanos() - System.nanoTime();
    }

    /** Waits for the automatic light lock and for calm hands, but never long enough to feel stuck. */
    private void waitUntilReady(boolean smartWait) {
        long lockDeadline = System.currentTimeMillis() + 1500L;
        while (autoLock && !aeAwLock && !tooDark && System.currentTimeMillis() < lockDeadline) {
            try { Thread.sleep(25); } catch (InterruptedException e) { return; }
        }
        double calm = CaptureMath.MAX_BLUR_PX / (CaptureMath.pxPerDeg(lens.fxPx) * CaptureMath.SHUTTER_CAP_NS * 1e-9 + 1e-9);
        long calmDeadline = System.currentTimeMillis() + 600L;
        while (smartWait && gyroRing.recentDegS(120_000_000L) > calm && System.currentTimeMillis() < calmDeadline) {
            try { Thread.sleep(15); } catch (InterruptedException e) { return; }
        }
    }

    private void sendAfTrigger(int trigger) {
        synchronized (previewLock) {
            CameraCaptureSession sess = captureSession;
            if (sess == null || previewBuilder == null) return;
            try {
                previewBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, trigger);
                sess.capture(previewBuilder.build(), metaCallback, camHandler);
            } catch (Exception ignored) {
            } finally {
                previewBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE);
            }
        }
    }

    /** Lets autofocus finish on this wall and holds it only for the burst. Returns "ok", "fail" or "fixed". */
    private String settleFocus() {
        if (!lens.hasAf) return "fixed";
        lastAfState = -1;
        sendAfTrigger(CaptureRequest.CONTROL_AF_TRIGGER_START);
        long deadline = System.currentTimeMillis() + 1000L;
        while (System.currentTimeMillis() < deadline) {
            int st = lastAfState;
            if (st == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED) return "ok";
            if (st == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED) return "fail";
            try { Thread.sleep(15); } catch (InterruptedException e) { break; }
        }
        return "fail";
    }

    private CaptureMath.ExposurePlan planNow() {
        LensInfo li = lens;
        boolean lk = aeAwLock && lockedExpNs > 0;
        return CaptureMath.planExposure(lk ? lockedExpNs : lastExposureNs, lk ? lockedIso : lastIso,
                li.boostRange ? (lk ? lockedBoost : lastBoost) : 100,
                gyroRing.recentDegS(200_000_000L), CaptureMath.pxPerDeg(li.fxPx),
                li.isoMin, li.isoMax, li.expMinNs, li.expMaxNs, li.manual && lastExposureNs > 0);
    }

    private final CameraCaptureSession.CaptureCallback burstCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            BurstJob job = burstJob;
            if (job != null) job.onResult(result);
        }

        @Override
        public void onCaptureFailed(CameraCaptureSession session, CaptureRequest request, CaptureFailure failure) {
            BurstJob job = burstJob;
            if (job != null) job.onLost();
        }
    };

    public String capturePhoto() {
        return capturePhoto(false);
    }

    private int clampEncoderBitrate(boolean hevc, int desiredBps) {
        try {
            String mime = hevc ? "video/hevc" : "video/avc";
            android.media.MediaCodecList list = new android.media.MediaCodecList(android.media.MediaCodecList.REGULAR_CODECS);
            int bestMax = 0;
            for (android.media.MediaCodecInfo info : list.getCodecInfos()) {
                if (!info.isEncoder()) continue;
                for (String t : info.getSupportedTypes()) {
                    if (t.equalsIgnoreCase(mime)) {
                        android.media.MediaCodecInfo.VideoCapabilities vc = info.getCapabilitiesForType(t).getVideoCapabilities();
                        if (vc != null && vc.getBitrateRange() != null) {
                            bestMax = Math.max(bestMax, vc.getBitrateRange().getUpper());
                        }
                    }
                }
            }
            if (bestMax > 0) return Math.min(desiredBps, bestMax);
        } catch (Exception ignored) {}
        return desiredBps;
    }

    private boolean hasHardwareEncoder(String mime) {
        try {
            android.media.MediaCodecList list = new android.media.MediaCodecList(android.media.MediaCodecList.REGULAR_CODECS);
            for (android.media.MediaCodecInfo info : list.getCodecInfos()) {
                if (!info.isEncoder()) continue;
                for (String t : info.getSupportedTypes()) {
                    if (t.equalsIgnoreCase(mime)) return true;
                }
            }
        } catch (Exception ignored) {}
        return false;
    }

    public String capturePhoto(boolean smartWait) {
        if (!active || cameraDevice == null || captureSession == null || jpegReader == null) {
            return "{\"ok\":false,\"error\":\"Native Camera2 hazır değil\"}";
        }
        if (recording) {
            return "{\"ok\":false,\"error\":\"Video kaydı sırasında fotoğraf çekilemez\"}";
        }
        if (!photoInFlight.compareAndSet(false, true)) {
            return "{\"ok\":false,\"error\":\"Önceki kare kaydediliyor, 1 sn bekle\"}";
        }
        try {
            waitUntilReady(smartWait);
            String focus = settleFocus();
            CaptureMath.ExposurePlan plan = planNow();
            int n = CaptureMath.burstCount(deviceTier);
            BurstJob job = new BurstJob(n);
            burstJob = job;
            List<CaptureRequest> burst = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                CaptureRequest.Builder sb = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
                sb.addTarget(jpegReader.getSurface());
                applyPhotogrammetryControls(sb, true);
                if (Build.VERSION.SDK_INT >= 26) sb.set(CaptureRequest.CONTROL_ENABLE_ZSL, false);
                if ("manual".equals(plan.mode)) {
                    sb.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                    sb.set(CaptureRequest.SENSOR_EXPOSURE_TIME, plan.expNs);
                    sb.set(CaptureRequest.SENSOR_SENSITIVITY, plan.iso);
                    sb.set(CaptureRequest.SENSOR_FRAME_DURATION, Math.max(33_333_333L, plan.expNs));
                    if (lens.boostRange) sb.set(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, 100);
                }
                sb.set(CaptureRequest.JPEG_QUALITY, (byte) photoJpegQuality);
                sb.set(CaptureRequest.JPEG_ORIENTATION, sensorOrientation);
                burst.add(sb.build());
            }
            float az = camAzDeg, elev = camElevDeg, roll = camRollDeg, tilt = tiltDeg, pitch = pitchDeg;
            captureSession.captureBurst(burst, burstCallback, camHandler);
            job.done.await(7000, TimeUnit.MILLISECONDS);
            if (lens.hasAf) sendAfTrigger(CaptureRequest.CONTROL_AF_TRIGGER_CANCEL);
            return finishBurst(job, plan, focus, az, elev, roll, tilt, pitch);
        } catch (Exception e) {
            return "{\"ok\":false,\"error\":\"" + safeEsc(e.getMessage()) + "\"}";
        } finally {
            burstJob = null;
            photoInFlight.set(false);
        }
    }

    /** Measures every frame of the burst, writes only the sharpest one and reports what was really exposed. */
    private String finishBurst(BurstJob job, CaptureMath.ExposurePlan plan, String focus,
                               float az, float elev, float roll, float tilt, float pitch) throws java.io.IOException {
        List<Long> stamps = new ArrayList<>();
        List<byte[]> jpegs = new ArrayList<>();
        java.util.HashMap<Long, TotalCaptureResult> results;
        synchronized (job) {
            stamps.addAll(job.jpegs.keySet());
            jpegs.addAll(job.jpegs.values());
            results = new java.util.HashMap<>(job.results);
        }
        int n = jpegs.size();
        if (n == 0) return "{\"ok\":false,\"error\":\"Zaman aşımı\"}";
        LensInfo li = lens;
        double ppd = CaptureMath.pxPerDeg(li.fxPx);
        long off = sensorToBootOffsetNs();
        double[] score = new double[n], blur = new double[n], degS = new double[n];
        CaptureMath.EdgeStats[] edges = new CaptureMath.EdgeStats[n];
        int[] dims = {photoW, photoH};
        byte[] luma = null;
        for (int i = 0; i < n; i++) {
            TotalCaptureResult r = results.get(stamps.get(i));
            Long expR = r != null ? r.get(CaptureResult.SENSOR_EXPOSURE_TIME) : null;
            Long skew = r != null ? r.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW) : null;
            long exp = expR != null ? expR : plan.expNs;
            double deg = gyroRing.worstRowDeg(stamps.get(i) + off, exp, skew != null ? Math.min(skew, 60_000_000L) : 0L);
            blur[i] = deg < 0 ? -1 : deg * ppd;
            degS[i] = deg < 0 ? -1 : deg / (exp * 1e-9);
        }
        for (int i = 0; i < n; i++) {
            luma = decodeLuma(jpegs.get(i), dims, luma);
            edges[i] = luma != null ? CaptureMath.edgeStats(luma, dims[0], dims[1]) : new CaptureMath.EdgeStats();
            score[i] = edges[i].n >= 30 ? edges[i].score : 0;
        }
        int k = CaptureMath.pickBest(score, blur);
        CaptureMath.EdgeStats e = edges[k];
        TotalCaptureResult res = results.get(stamps.get(k));
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(jpegs.get(k), 0, jpegs.get(k).length, bounds);
        if (bounds.outWidth > 0) {
            dims[0] = bounds.outWidth;
            dims[1] = bounds.outHeight;
        }
        double fx = li.fxPx * Math.max(dims[0], dims[1]) / Math.max(1, Math.max(li.photoW, li.photoH));
        String fname = "cam2_" + new SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(new Date()) + ".jpg";
        try (FileOutputStream fos = new FileOutputStream(new File(mediaDir, fname))) {
            fos.write(jpegs.get(k));
        }
        photoCount++;
        if (e.mean > 0) lastLuma = (int) Math.round(e.mean);
        lastSharpness = (int) Math.round(e.score * 10);

        Long expR = res != null ? res.get(CaptureResult.SENSOR_EXPOSURE_TIME) : null;
        Integer isoR = res != null ? res.get(CaptureResult.SENSOR_SENSITIVITY) : null;
        Float fd = res != null ? res.get(CaptureResult.LENS_FOCUS_DISTANCE) : null;
        RggbChannelVector g = res != null ? res.get(CaptureResult.COLOR_CORRECTION_GAINS) : null;
        if (g == null) g = lastGains;
        StringBuilder frames = new StringBuilder();
        for (int i = 0; i < n; i++) {
            frames.append(i > 0 ? "," : "").append(String.format(Locale.US, "[%.2f,%.2f]", score[i], blur[i]));
        }
        String json = String.format(Locale.US,
                "{\"ok\":true,\"filename\":\"%s\",\"bytes\":%d,\"width\":%d,\"height\":%d,\"exifOrientation\":%d,"
                        + "\"sharpness\":%d,\"meanLuma\":%d,\"darkShare\":%.3f,\"clipShare\":%.3f,\"lens\":\"%s\",\"locked\":%s,"
                        + "\"focalMm\":%.3f,\"fxPx\":%.1f,\"fyPx\":%.1f,\"sensorW\":%.3f,\"sensorH\":%.3f,"
                        + "\"focusDistance\":%.3f,\"focus\":\"%s\",\"iso\":%d,\"exposureNs\":%d,\"gyroDegS\":%.1f,",
                fname, jpegs.get(k).length, dims[0], dims[1], exifOrientation(jpegs.get(k)),
                lastSharpness, lastLuma, e.darkShare, e.clipShare, currentLens, aeAwLock ? "true" : "false",
                li.focalMm, fx, fx, li.sensorW, li.sensorH,
                fd != null ? fd : lastFocusDistance, focus, isoR != null ? isoR : plan.iso, expR != null ? expR : plan.expNs, degS[k])
                + String.format(Locale.US,
                "\"edgeN\":%d,\"edgeW20\":%.2f,\"edgeW50\":%.2f,\"edgeBest\":%.2f,\"edgeWorst\":%.2f,\"motionBlurPx\":%.2f,"
                        + "\"burst\":{\"asked\":%d,\"got\":%d,\"picked\":%d,\"frames\":[%s]},"
                        + "\"exposureMode\":\"%s\",\"brace\":%s,\"underEv\":%.2f,\"exposureZone\":%d,\"ois\":%s,",
                luma != null ? e.n : -1, e.w20, e.w50, e.best, e.worst, blur[k],
                job.expected, n, k, frames, plan.mode, plan.brace ? "true" : "false", plan.underEv, exposureZone, li.ois ? "true" : "false")
                + (g != null ? String.format(Locale.US, "\"awbGains\":[%.4f,%.4f,%.4f,%.4f],",
                g.getRed(), g.getGreenEven(), g.getGreenOdd(), g.getBlue()) : "")
                + String.format(Locale.US,
                "\"isp\":{\"tonemap\":\"%s\",\"nr\":\"%s\",\"edge\":\"%s\"},\"faces\":%d,"
                        + "\"tiltDeg\":%.1f,\"pitchDeg\":%.1f,\"camAzDeg\":%.1f,\"camElevDeg\":%.1f,\"camRollDeg\":%.1f,\"steps\":%d,\"url\":\"/__cam/media/%s\"}",
                li.tonemapMode >= 0 ? "srgb" : "auto", li.nrStill >= 0 ? "fast" : "auto", li.edgeStill >= 0 ? "fast" : "auto", faceCount,
                tilt, pitch, az, elev, roll, stepCount(), fname);
        return json;
    }

    private int stepCount() {
        return hwStepsUsable ? hwSteps : accSteps.steps();
    }

    public String switchLens(String target) {
        if (recording) return "{\"ok\":false,\"error\":\"Kayıt sırasında lens değiştirilemez\"}";
        String desiredId = wideCamId;
        String label = "wide";
        if ("ultra".equals(target) && ultraCamId != null) {
            desiredId = ultraCamId;
            label = "ultra";
        } else if ("tele".equals(target) && teleCamId != null) {
            desiredId = teleCamId;
            label = "tele";
        } else if ("front".equals(target) && frontCamId != null) {
            desiredId = frontCamId;
            label = "front";
        }
        if (desiredId == null) {
            return "{\"ok\":false,\"error\":\"Bu lens telefonda bulunamadı\"}";
        }
        if (photoInFlight.get()) return "{\"ok\":false,\"error\":\"Önceki kare kaydediliyor, 1 sn bekle\"}";
        currentLens = label;
        activeCamId = desiredId;
        aeAwLock = false;
        awbLock = false;
        lockedExpNs = 0L;
        exposureZone++;
        lastFocusDistance = 0f;
        openCameraInternal();
        return getStatusJson();
    }

    /** on = lock once light and colour settle (default), or meter again if already locked; off = leave them running. */
    public String setLock(boolean on) {
        autoLock = on;
        if (on && aeAwLock && !recording) {
            relockForZone();
            return getStatusJson();
        }
        if (!on) {
            aeAwLock = false;
            awbLock = false;
            refreshPreview();
        } else if (recording) {
            lockExposureNow();
        } else {
            convergence.reset();
        }
        return getStatusJson();
    }

    public String startVideo() {
        if (!active || cameraDevice == null) {
            return "{\"ok\":false,\"error\":\"Camera2 hazır değil\"}";
        }
        if (recording) {
            return "{\"ok\":false,\"error\":\"Zaten kayıtta\"}";
        }
        if (photoInFlight.get()) return "{\"ok\":false,\"error\":\"Önceki kare kaydediliyor, 1 sn bekle\"}";
        try {
            if (captureSession != null) {
                captureSession.close();
                captureSession = null;
            }
            String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            currentVideoName = "vid2_" + stamp + ".mp4";
            currentVideoFile = new File(mediaDir, currentVideoName);
            currentImuName = "vid2_" + stamp + "_imu.csv";
            maxRecSpeedDegS = 0f;
            walkSteps = 0;
            lastStepMs = 0L;
            gravMagEma = 9.81f;
            imuSampleCount = 0L;

            try {
                File imuFile = new File(mediaDir, currentImuName);
                imuWriter = new BufferedWriter(new FileWriter(imuFile));
                imuWriter.write("t_sec,az_deg,pitch_deg,tilt_deg,gyro_mag_dps,gx_rps,gy_rps,gz_rps,ax,ay,az,depth_m\n");
            } catch (Exception ignored) {
                imuWriter = null;
            }

            boolean realHevc = useHevc && hasHardwareEncoder("video/hevc");
            int safeBitrate = clampEncoderBitrate(realHevc, videoBitrate);
            videoBitrate = safeBitrate;
            mediaRecorder = new MediaRecorder();
            mediaRecorder.setVideoSource(MediaRecorder.VideoSource.SURFACE);
            mediaRecorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4);
            mediaRecorder.setOutputFile(currentVideoFile.getAbsolutePath());
            mediaRecorder.setVideoEncoder(realHevc ? MediaRecorder.VideoEncoder.HEVC : MediaRecorder.VideoEncoder.H264);
            useHevc = realHevc;
            mediaRecorder.setVideoEncodingBitRate(safeBitrate);
            mediaRecorder.setVideoFrameRate(targetVideoFps);
            mediaRecorder.setVideoSize(videoW, videoH);
            mediaRecorder.setOrientationHint(sensorOrientation);
            mediaRecorder.prepare();

            Surface previewSurface = surfaceView.getHolder().getSurface();
            Surface recSurface = mediaRecorder.getSurface();

            final int myEpoch;
            final CameraDevice dev;
            synchronized (camLock) {
                myEpoch = cameraEpoch;
                dev = cameraDevice;
                if (dev == null) {
                    releaseRecorder();
                    return "{\"ok\":false,\"error\":\"Camera2 hazır değil\"}";
                }
            }
            final CaptureRequest.Builder req = dev.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            req.addTarget(previewSurface);
            req.addTarget(recSurface);
            videoBuilder = req;
            // A walk crosses rooms with different light and nothing meters a locked video again: only colour stays locked.
            if (autoLock) aeAwLock = false;
            applyPhotogrammetryControls(req);
            previewBuilder = req;

            CountDownLatch ready = new CountDownLatch(1);
            AtomicReference<String> err = new AtomicReference<>(null);
            List<Surface> recSurfaces = new ArrayList<>();
            recSurfaces.add(previewSurface);
            recSurfaces.add(recSurface);
            attachDepthReaderIfSupported(recSurfaces, req);
            dev.createCaptureSession(recSurfaces, new CameraCaptureSession.StateCallback() {
                @Override
                public void onConfigured(CameraCaptureSession session) {
                    synchronized (camLock) {
                        if (myEpoch != cameraEpoch || dev != cameraDevice || !active) {
                            try { session.close(); } catch (Exception ignored) {}
                            err.set("Kamera değişti");
                            ready.countDown();
                            return;
                        }
                        captureSession = session;
                    }
                    try {
                        session.setRepeatingRequest(req.build(), metaCallback, camHandler);
                        mediaRecorder.start();
                        recStartMs = System.currentTimeMillis();
                        recStartNs = android.os.SystemClock.elapsedRealtimeNanos();
                        recording = true;
                    } catch (Exception e) {
                        err.set(e.getMessage());
                    }
                    ready.countDown();
                }

                @Override
                public void onConfigureFailed(CameraCaptureSession session) {
                    err.set("Video session failed");
                    ready.countDown();
                }
            }, camHandler);

            ready.await(4000, TimeUnit.MILLISECONDS);
            if (err.get() != null) {
                releaseRecorder();
                startPreviewSession(cameraEpoch);
                return "{\"ok\":false,\"error\":\"" + safeEsc(err.get()) + "\"}";
            }
            return String.format(Locale.US,
                    "{\"ok\":true,\"filename\":\"%s\",\"imuFile\":\"%s\",\"width\":%d,\"height\":%d,\"fps\":%d,\"codec\":\"%s\",\"bitrateMbps\":%d,\"lens\":\"%s\",\"locked\":%s}",
                    currentVideoName, currentImuName != null ? currentImuName : "", videoW, videoH, targetVideoFps,
                    useHevc ? "HEVC" : "H264", videoBitrate / 1_000_000, currentLens, aeAwLock ? "true" : "false");
        } catch (Exception e) {
            releaseRecorder();
            startPreviewSession(cameraEpoch);
            return "{\"ok\":false,\"error\":\"" + safeEsc(e.getMessage()) + "\"}";
        }
    }

    public String stopVideo() {
        if (!recording) {
            return "{\"ok\":false,\"error\":\"Kayıt açık değil\"}";
        }
        long durSec = Math.max(1L, Math.round((System.currentTimeMillis() - recStartMs) / 1000.0));
        String fname = currentVideoName;
        File vf = currentVideoFile;
        float maxSpd = maxRecSpeedDegS;
        recording = false;
        try {
            if (captureSession != null) {
                captureSession.stopRepeating();
                captureSession.abortCaptures();
            }
        } catch (Exception ignored) {}
        try {
            if (mediaRecorder != null) {
                mediaRecorder.stop();
            }
        } catch (Exception e) {
            lastError = "recStop: " + e.getMessage();
        } finally {
            releaseRecorder();
        }
        startPreviewSession(cameraEpoch);
        long sizeBytes = (vf != null && vf.exists()) ? vf.length() : 0L;
        if (sizeBytes > 0) videoCount++;
        String imuOut = currentImuName != null ? currentImuName : "";
        long imuSamples = imuSampleCount;
        closeImuWriter();
        double fxPx = sensorW > 0 ? (focalMm * Math.max(videoW, videoH) / Math.max(sensorW, sensorH)) : 0;
        double fyPx = fxPx;
        return String.format(Locale.US,
                "{\"ok\":true,\"filename\":\"%s\",\"imuFile\":\"%s\",\"imuSamples\":%d,\"bytes\":%d,\"durationSec\":%d,\"width\":%d,\"height\":%d,"
                        + "\"fps\":%d,\"codec\":\"%s\",\"bitrateMbps\":%d,\"maxSpeedDegS\":%.1f,\"lens\":\"%s\",\"locked\":%s,"
                        + "\"focalMm\":%.3f,\"fxPx\":%.1f,\"fyPx\":%.1f,\"sensorW\":%.3f,\"sensorH\":%.3f,"
                        + "\"url\":\"/__cam/media/%s\"}",
                fname, imuOut, imuSamples, sizeBytes, durSec, videoW, videoH, targetVideoFps,
                useHevc ? "HEVC" : "H264", videoBitrate / 1_000_000, maxSpd, currentLens, aeAwLock ? "true" : "false",
                focalMm, fxPx, fyPx, sensorW, sensorH, fname);
    }

    private synchronized void closeImuWriter() {
        final BufferedWriter wRef = imuWriter;
        imuWriter = null;
        if (wRef == null) return;
        final String tail;
        synchronized (imuBuf) {
            tail = imuBuf.length() > 0 ? imuBuf.toString() : "";
            imuBuf.setLength(0);
            imuBufLines = 0;
        }
        // Drain all earlier async IMU chunks on the single-threaded ioExecutor BEFORE closing!
        try {
            ioExecutor.submit(() -> {
                try {
                    if (!tail.isEmpty()) wRef.write(tail);
                    wRef.flush();
                    wRef.close();
                } catch (Exception ignored) {}
            }).get(1500, TimeUnit.MILLISECONDS);
        } catch (Exception ignored) {}
    }

    private void releaseRecorder() {
        closeImuWriter();
        try {
            if (mediaRecorder != null) {
                mediaRecorder.reset();
                mediaRecorder.release();
                mediaRecorder = null;
            }
        } catch (Exception ignored) {}
    }

    public String getStatusJson() {
        double fxPx = lens.fxPx;
        CaptureMath.ExposurePlan plan = planNow();
        int recSec = recording ? (int) ((System.currentTimeMillis() - recStartMs) / 1000L) : 0;
        String devModel = safeEsc((Build.MANUFACTURER == null ? "" : Build.MANUFACTURER) + " " + (Build.MODEL == null ? "" : Build.MODEL)).trim();
        String recMode = has4k60 ? "4k60" : (has4k ? "4k" : (has60fps ? "1080p60" : "1080p"));
        int unlockedCnt = (ultraCamId != null ? 1 : 0) + (teleCamId != null ? 1 : 0)
                + (has4k ? 1 : 0) + (has4k60 ? 1 : 0) + (has60fps ? 1 : 0)
                + (hasHardwareDepth ? 1 : 0) + (hasOis ? 1 : 0)
                + (!"uncalibrated".equals(focusCalib) ? 1 : 0)
                + (hasRaw ? 1 : 0) + (hasManualSensor ? 1 : 0)
                + (hasHwStepDetector ? 1 : 0) + (hasGyro ? 1 : 0);
        return String.format(Locale.US,
                "{\"active\":%s,\"native\":true,\"lens\":\"%s\",\"hasUltra\":%s,\"hasTele\":%s,\"teleZoomRatio\":%.1f,\"hasFront\":%s,"
                        + "\"has4k\":%s,\"has4k60\":%s,\"has60fps\":%s,\"hasHardwareDepth\":%s,\"tofDistanceM\":%.2f,"
                        + "\"hasOis\":%s,\"hasRaw\":%s,\"hasManualSensor\":%s,\"hasLogicalMultiCam\":%s,"
                        + "\"hasHwStep\":%s,\"hasGyro\":%s,\"hasRotVec\":%s,\"focusCalib\":\"%s\","
                        + "\"hwLevel\":\"%s\",\"deviceTier\":\"%s\",\"tierLabel\":\"%s\",\"capScore\":%d,\"unlockedCount\":%d,"
                        + "\"recommendedMode\":\"%s\",\"deviceModel\":\"%s\",\"androidSdk\":%d,"
                        + "\"ramGb\":%.1f,\"cpuCores\":%d,\"thermalStatus\":%d,\"jpegQuality\":%d,\"imuDiv\":%d,\"maxSensorMp\":%.1f,"
                        + "\"fpsRange\":\"%d-%d\",\"quality\":\"%s\",\"codec\":\"%s\",\"bitrateMbps\":%d,"
                        + "\"locked\":%s,\"recording\":%s,\"recSec\":%d,\"fps\":%d,\"camFps\":%d,\"exposureMs\":%.1f,\"imuSamples\":%d,"
                        + "\"photoW\":%d,\"photoH\":%d,\"videoW\":%d,\"videoH\":%d,"
                        + "\"focalMm\":%.3f,\"fxPx\":%.1f,\"sensorW\":%.3f,\"sensorH\":%.3f,"
                        + "\"focusDistance\":%.3f,\"estDistanceM\":%.2f,\"iso\":%d,\"sharpness\":%d,\"meanLuma\":%d,"
                        + "\"gyroDegS\":%.1f,\"tiltDeg\":%.1f,\"pitchDeg\":%.1f,\"azimuthDeg\":%.1f,\"walkSteps\":%d,"
                        + "\"photoCount\":%d,\"videoCount\":%d,\"lastError\":\"%s\"",
                active ? "true" : "false", currentLens, ultraCamId != null ? "true" : "false",
                teleCamId != null ? "true" : "false", teleZoomRatio, frontCamId != null ? "true" : "false",
                has4k ? "true" : "false", has4k60 ? "true" : "false", has60fps ? "true" : "false",
                hasHardwareDepth ? "true" : "false", tofDistanceM,
                hasOis ? "true" : "false", hasRaw ? "true" : "false", hasManualSensor ? "true" : "false",
                hasLogicalMultiCam ? "true" : "false",
                hwStepsUsable ? "true" : "false", hasGyro ? "true" : "false", hasRotVec ? "true" : "false", focusCalib,
                hwLevel, deviceTier, safeEsc(tierLabel), capScore, unlockedCnt,
                recMode, devModel, Build.VERSION.SDK_INT,
                totalRamGb, cpuCores, getThermalStatus(), photoJpegQuality, imuSampleDiv, maxSensorMp,
                lockedFpsRange.getLower(), lockedFpsRange.getUpper(),
                videoQuality, useHevc ? "HEVC" : "H264", videoBitrate / 1_000_000,
                aeAwLock ? "true" : "false", recording ? "true" : "false", recSec, measuredFps, measuredCamFps,
                lastExposureNs / 1e6f, imuSampleCount,
                photoW, photoH, videoW, videoH,
                focalMm, fxPx, sensorW, sensorH, lastFocusDistance, estDistanceM, lastIso, lastSharpness, lastLuma,
                gyroDegS, tiltDeg, pitchDeg, azimuthDeg, walkSteps, photoCount, videoCount, safeEsc(lastError))
                + String.format(Locale.US,
                ",\"lockState\":\"%s\",\"tooDark\":%s,\"exposureZone\":%d,\"planExpMs\":%.1f,\"planIso\":%d,\"planBlurPx\":%.2f,\"planBrace\":%s,"
                        + "\"exposureMode\":\"%s\",\"camAzDeg\":%.1f,\"camElevDeg\":%.1f,\"camRollDeg\":%.1f,\"steps\":%d,\"liveSeq\":%d,\"liveLuma\":%.0f,"
                        + "\"faces\":%d,\"faceDetect\":%s,\"lenses\":[%s]}",
                aeAwLock ? "locked" : (autoLock ? "searching" : "off"), tooDark && !aeAwLock ? "true" : "false", exposureZone,
                plan.expNs / 1e6, plan.iso, plan.blurPx, plan.brace ? "true" : "false", plan.mode,
                camAzDeg, camElevDeg, camRollDeg, stepCount(), liveSeq, liveLuma, faceCount,
                lens.faceMode != CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF ? "true" : "false", lensesJson());
    }

    private String lensesJson() {
        StringBuilder sb = new StringBuilder();
        for (LensInfo li : lensInfos.values()) {
            if (sb.length() > 0) sb.append(',');
            sb.append(String.format(Locale.US,
                    "{\"lens\":\"%s\",\"focalMm\":%.3f,\"photoW\":%d,\"photoH\":%d,\"fxPx\":%.1f,\"ois\":%s,\"autofocus\":%s,"
                            + "\"manual\":%s,\"isoMin\":%d,\"isoMax\":%d,\"faceDetect\":%s}",
                    li.label, li.focalMm, li.photoW, li.photoH, li.fxPx, li.ois ? "true" : "false", li.hasAf ? "true" : "false",
                    li.manual ? "true" : "false", li.isoMin, li.isoMax,
                    li.faceMode != CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF ? "true" : "false"));
        }
        return sb.toString();
    }

    private String safeEsc(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\') sb.append("\\\\");
            else if (c == '"') sb.append('\'');
            else if (c < 0x20) sb.append(' ');
            else sb.append(c);
        }
        return sb.toString();
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        int t = event.sensor.getType();
        if (t == Sensor.TYPE_GYROSCOPE) {
            lastGx = event.values[0];
            lastGy = event.values[1];
            lastGz = event.values[2];
            double radS = Math.sqrt(lastGx * lastGx + lastGy * lastGy + lastGz * lastGz);
            float degS = (float) Math.toDegrees(radS);
            gyroDegS = gyroDegS * 0.65f + degS * 0.35f;
            gyroRing.add(event.timestamp, lastGx, lastGy, lastGz);
            if (recording) {
                if (gyroDegS > maxRecSpeedDegS) maxRecSpeedDegS = gyroDegS;
                if (imuWriter != null && (imuSampleCount % Math.max(1, imuSampleDiv) == 0)) {
                    double tSec = (android.os.SystemClock.elapsedRealtimeNanos() - recStartNs) / 1e9;
                    synchronized (imuBuf) {
                        imuBuf.append(Math.round(tSec * 10000.0) / 10000.0).append(',')
                              .append(Math.round(azimuthDeg * 10f) / 10f).append(',')
                              .append(Math.round(pitchDeg * 10f) / 10f).append(',')
                              .append(Math.round(tiltDeg * 10f) / 10f).append(',')
                              .append(Math.round(degS * 10f) / 10f).append(',')
                              .append(Math.round(lastGx * 10000f) / 10000f).append(',')
                              .append(Math.round(lastGy * 10000f) / 10000f).append(',')
                              .append(Math.round(lastGz * 10000f) / 10000f).append(',')
                              .append(Math.round(lastAx * 1000f) / 1000f).append(',')
                              .append(Math.round(lastAy * 1000f) / 1000f).append(',')
                              .append(Math.round(lastAz * 1000f) / 1000f).append(',')
                              .append(Math.round(tofDistanceM * 100f) / 100f).append('\n');
                        imuBufLines++;
                        if (imuBufLines >= 100) {
                            final String chunk = imuBuf.toString();
                            imuBuf.setLength(0);
                            imuBufLines = 0;
                            final BufferedWriter wRef = imuWriter;
                            ioExecutor.execute(() -> {
                                try { wRef.write(chunk); } catch (Exception ignored) {}
                            });
                        }
                    }
                }
                imuSampleCount++;
            }
        } else if (t == Sensor.TYPE_ACCELEROMETER) {
            lastAx = event.values[0];
            lastAy = event.values[1];
            lastAz = event.values[2];
            tiltDeg = (float) Math.toDegrees(Math.atan2(lastAx, Math.sqrt(lastAy * lastAy + lastAz * lastAz)));
            pitchDeg = (float) Math.toDegrees(Math.atan2(lastAz, lastAy));
            accSteps.feed(lastAx, lastAy, lastAz, gyroDegS, System.currentTimeMillis());
            if (recording && !hwStepsUsable) {
                // EMA-smoothed high-pass peak + human walking cadence (420..1400 ms) rejects hand shakes!
                float accMag = (float) Math.sqrt(lastAx * lastAx + lastAy * lastAy + lastAz * lastAz);
                gravMagEma = gravMagEma * 0.92f + accMag * 0.08f;
                float hp = Math.abs(accMag - gravMagEma);
                if (hp > 2.1f && gyroDegS < 45f) {
                    long nowMs = System.currentTimeMillis();
                    long dt = nowMs - lastStepMs;
                    if (dt > 420L) {
                        lastStepMs = nowMs;
                        if (dt < 1600L || walkSteps == 0) walkSteps++;
                    }
                }
            }
        } else if (t == Sensor.TYPE_STEP_DETECTOR) {
            hwSteps++;
            if (recording) walkSteps++;
        } else if (t == Sensor.TYPE_GAME_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(lookMat, event.values);
            double[] look = CaptureMath.lookDirection(lookMat);
            if (Double.isNaN(headingOffset) && !Double.isNaN(magneticAz)) headingOffset = magneticAz - look[0];
            double off = Double.isNaN(headingOffset) ? 0 : headingOffset;
            camAzDeg = (float) (((look[0] + off) % 360 + 360) % 360);
            camElevDeg = (float) look[1];
            camRollDeg = (float) look[2];
        } else if (t == Sensor.TYPE_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotMat, event.values);
            double[] look = CaptureMath.lookDirection(rotMat);
            if (Math.abs(look[1]) < 60) magneticAz = look[0];
            if (!useGameVec) {
                camAzDeg = (float) look[0];
                camElevDeg = (float) look[1];
                camRollDeg = (float) look[2];
            }
            // Zero-GC pre-allocated matrix remap to back camera look-out axes!
            SensorManager.remapCoordinateSystem(rotMat, SensorManager.AXIS_X, SensorManager.AXIS_Z, remapMat);
            SensorManager.getOrientation(remapMat, orientAngles);
            float az = (float) Math.toDegrees(orientAngles[0]);
            if (az < 0) az += 360f;
            azimuthDeg = az;
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {}
}
