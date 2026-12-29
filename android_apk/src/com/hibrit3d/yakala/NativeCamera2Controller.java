package com.hibrit3d.yakala;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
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
 * - Supports true AF / AE / AWB hardware Lock (locks live LENS_FOCUS_DISTANCE)
 * - Captures full-res native JPEGs (up to 4080x3060 / 3264x2448) with real focal/fx intrinsics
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
    private ImageReader jpegReader;
    private ImageReader depthReader;
    private MediaRecorder mediaRecorder;

    private String wideCamId = null;
    private String ultraCamId = null;
    private String teleCamId = null;
    private String frontCamId = null;
    private float mainFocalMm = 0f;
    private float teleFocalMm = 0f;
    private float teleZoomRatio = 2.0f;
    private String currentLens = "wide"; // "wide" | "ultra" | "tele" | "front"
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

    // Still capture latch
    private final Object photoLock = new Object();
    private final java.util.concurrent.atomic.AtomicBoolean photoInFlight = new java.util.concurrent.atomic.AtomicBoolean(false);
    private boolean surfaceCallbackAdded = false;
    private CountDownLatch pendingPhotoLatch;
    private AtomicReference<String> pendingPhotoResult;
    private String pendingPhotoName;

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
        capScore = computeCapabilityScore(
                totalRamGb, cpuCores, hwLevel,
                has4k, has4k60, has60fps,
                ultraCamId != null, teleCamId != null, hasHardwareDepth,
                hasOis, focusCalib,
                hasRaw, hasManualSensor, hasHwStepDetector, hasGyro);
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
        } catch (Exception e) {
            lastError = "discoverLenses: " + e.getMessage();
        }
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
        hasHwStepDetector = stepDet != null;
        if (stepDet != null) sensorManager.registerListener(this, stepDet, SensorManager.SENSOR_DELAY_FASTEST);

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
        try { if (sess != null) sess.close(); } catch (Exception ignored) {}
        try { if (dev != null) dev.close(); } catch (Exception ignored) {}
        try { if (jr != null) jr.close(); } catch (Exception ignored) {}
        try { if (dr != null) dr.close(); } catch (Exception ignored) {}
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
        if (!isStillPhoto) {
            // Locked constant FPS + FAST ISP modes guarantee zero frame drops during preview/video!
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, lockedFpsRange);
            b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_FAST);
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_FAST);
            if (hasOis) {
                b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
            }
        } else {
            // Maximum optical & ISP crispness on still photos (OIS ON prevents hand-shake blur without cropping FOV!)
            b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_HIGH_QUALITY);
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY);
            if (hasOis) {
                b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON);
            }
        }

        if (aeAwLock) {
            b.set(CaptureRequest.CONTROL_AE_LOCK, true);
            b.set(CaptureRequest.CONTROL_AWB_LOCK, true);
            if (lastFocusDistance > 0.01f) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, lastFocusDistance);
            } else {
                b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
            }
        } else {
            b.set(CaptureRequest.CONTROL_AE_LOCK, false);
            b.set(CaptureRequest.CONTROL_AWB_LOCK, false);
            b.set(CaptureRequest.CONTROL_AF_MODE,
                    recording ? CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO
                              : CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        }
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
                if (!aeAwLock) lastFocusDistance = fd;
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
        }
    };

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
            if (jpegReader != null) jpegReader.close();
            jpegReader = ImageReader.newInstance(photoW, photoH, ImageFormat.JPEG, 2);
            jpegReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireLatestImage();
                if (img == null) return;
                try {
                    ByteBuffer buf = img.getPlanes()[0].getBuffer();
                    byte[] bytes = new byte[buf.remaining()];
                    buf.get(bytes);
                    ioExecutor.execute(() -> saveCapturedJpeg(bytes));
                } finally {
                    img.close();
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
            attachDepthReaderIfSupported(surfaces, req);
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
                        if (myEpoch == cameraEpoch) lastError = "Preview session failed";
                    }
                }
            }, camHandler);
        } catch (Exception e) {
            synchronized (camLock) {
                if (myEpoch == cameraEpoch) lastError = "startPreview: " + e.getMessage();
            }
        }
    }

    private void saveCapturedJpeg(byte[] bytes) {
        synchronized (photoLock) {
            try {
                String fname = pendingPhotoName != null
                        ? pendingPhotoName
                        : ("cam2_" + new SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(new Date()) + ".jpg");
                File out = new File(mediaDir, fname);
                try (FileOutputStream fos = new FileOutputStream(out)) {
                    fos.write(bytes);
                }
                photoCount++;

                // Fast sharpness + brightness check on tiny downsampled thumbnail
                BitmapFactory.Options opts = new BitmapFactory.Options();
                opts.inSampleSize = 16;
                Bitmap bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.length, opts);
                int sharp = 0;
                int luma = 128;
                if (bmp != null) {
                    int w = bmp.getWidth(), h = bmp.getHeight();
                    int[] px = new int[w * h];
                    bmp.getPixels(px, 0, w, 0, 0, w, h);
                    float[] g = new float[w * h];
                    double sumL = 0;
                    for (int i = 0; i < px.length; i++) {
                        int c = px[i];
                        float lum = 0.299f * ((c >> 16) & 255) + 0.587f * ((c >> 8) & 255) + 0.114f * (c & 255);
                        g[i] = lum;
                        sumL += lum;
                    }
                    luma = (int) Math.round(sumL / Math.max(1, px.length));
                    double sumLap = 0, sqLap = 0;
                    int cnt = 0;
                    for (int y = 1; y < h - 1; y++) {
                        for (int x = 1; x < w - 1; x++) {
                            int i = y * w + x;
                            double v = -4 * g[i] + g[i - 1] + g[i + 1] + g[i - w] + g[i + w];
                            sumLap += v;
                            sqLap += v * v;
                            cnt++;
                        }
                    }
                    if (cnt > 0) {
                        double m = sumLap / cnt;
                        sharp = (int) Math.round(Math.max(0, sqLap / cnt - m * m));
                    }
                    bmp.recycle();
                }
                lastSharpness = sharp;
                lastLuma = luma;

                // Square-pixel focal length accounting for 4:3 -> 16:9 sensor center crop!
                double fxPx = sensorW > 0 ? (focalMm * Math.max(photoW, photoH) / Math.max(sensorW, sensorH)) : 0;
                double fyPx = fxPx;
                String json = String.format(Locale.US,
                        "{\"ok\":true,\"filename\":\"%s\",\"bytes\":%d,\"width\":%d,\"height\":%d,"
                                + "\"sharpness\":%d,\"meanLuma\":%d,\"lens\":\"%s\",\"locked\":%s,"
                                + "\"focalMm\":%.3f,\"fxPx\":%.1f,\"fyPx\":%.1f,\"sensorW\":%.3f,\"sensorH\":%.3f,"
                                + "\"focusDistance\":%.3f,\"iso\":%d,\"exposureNs\":%d,\"gyroDegS\":%.1f,"
                                + "\"tiltDeg\":%.1f,\"pitchDeg\":%.1f,\"url\":\"/__cam/media/%s\"}",
                        fname, bytes.length, photoW, photoH, sharp, luma, currentLens, aeAwLock ? "true" : "false",
                        focalMm, fxPx, fyPx, sensorW, sensorH, lastFocusDistance, lastIso, lastExposureNs,
                        gyroDegS, tiltDeg, pitchDeg, fname);
                if (pendingPhotoResult != null) pendingPhotoResult.set(json);
            } catch (Exception e) {
                if (pendingPhotoResult != null) {
                    pendingPhotoResult.set("{\"ok\":false,\"error\":\"" + safeEsc(e.getMessage()) + "\"}");
                }
            } finally {
                if (pendingPhotoLatch != null) pendingPhotoLatch.countDown();
            }
        }
    }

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
        // Smart sharp shutter: if moving fast (>20 deg/s), wait up to 450 ms for shake to settle!
        if (smartWait && gyroDegS > 20f) {
            long deadline = System.currentTimeMillis() + 450L;
            while (gyroDegS > 18f && System.currentTimeMillis() < deadline) {
                try { Thread.sleep(25); } catch (InterruptedException ignored) { break; }
            }
        }
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<String> ref = new AtomicReference<>("{\"ok\":false,\"error\":\"Zaman aşımı\"}");
        synchronized (photoLock) {
            pendingPhotoLatch = latch;
            pendingPhotoResult = ref;
            pendingPhotoName = "cam2_" + new SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(new Date()) + ".jpg";
        }
        try {
            CaptureRequest.Builder sb = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
            sb.addTarget(jpegReader.getSurface());
            applyPhotogrammetryControls(sb, true);
            sb.set(CaptureRequest.JPEG_QUALITY, (byte) photoJpegQuality);
            sb.set(CaptureRequest.JPEG_ORIENTATION, sensorOrientation);
            captureSession.capture(sb.build(), metaCallback, camHandler);
            latch.await(6000, TimeUnit.MILLISECONDS);
        } catch (Exception e) {
            return "{\"ok\":false,\"error\":\"" + safeEsc(e.getMessage()) + "\"}";
        } finally {
            photoInFlight.set(false);
        }
        return ref.get();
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
        currentLens = label;
        activeCamId = desiredId;
        aeAwLock = false;
        lastFocusDistance = 0f;
        openCameraInternal();
        return getStatusJson();
    }

    public String setLock(boolean on) {
        aeAwLock = on;
        if (previewBuilder != null && captureSession != null) {
            try {
                applyPhotogrammetryControls(previewBuilder);
                captureSession.setRepeatingRequest(previewBuilder.build(), metaCallback, camHandler);
            } catch (Exception e) {
                lastError = "lock: " + e.getMessage();
            }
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
        double fxPx = sensorW > 0 ? (focalMm * Math.max(photoW, photoH) / Math.max(sensorW, sensorH)) : 0;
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
                        + "\"photoCount\":%d,\"videoCount\":%d,\"lastError\":\"%s\"}",
                active ? "true" : "false", currentLens, ultraCamId != null ? "true" : "false",
                teleCamId != null ? "true" : "false", teleZoomRatio, frontCamId != null ? "true" : "false",
                has4k ? "true" : "false", has4k60 ? "true" : "false", has60fps ? "true" : "false",
                hasHardwareDepth ? "true" : "false", tofDistanceM,
                hasOis ? "true" : "false", hasRaw ? "true" : "false", hasManualSensor ? "true" : "false",
                hasLogicalMultiCam ? "true" : "false",
                hasHwStepDetector ? "true" : "false", hasGyro ? "true" : "false", hasRotVec ? "true" : "false", focusCalib,
                hwLevel, deviceTier, safeEsc(tierLabel), capScore, unlockedCnt,
                recMode, devModel, Build.VERSION.SDK_INT,
                totalRamGb, cpuCores, getThermalStatus(), photoJpegQuality, imuSampleDiv, maxSensorMp,
                lockedFpsRange.getLower(), lockedFpsRange.getUpper(),
                videoQuality, useHevc ? "HEVC" : "H264", videoBitrate / 1_000_000,
                aeAwLock ? "true" : "false", recording ? "true" : "false", recSec, measuredFps, measuredCamFps,
                lastExposureNs / 1e6f, imuSampleCount,
                photoW, photoH, videoW, videoH,
                focalMm, fxPx, sensorW, sensorH, lastFocusDistance, estDistanceM, lastIso, lastSharpness, lastLuma,
                gyroDegS, tiltDeg, pitchDeg, azimuthDeg, walkSteps, photoCount, videoCount, safeEsc(lastError));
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
            if (recording && !hasHwStepDetector) {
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
            if (recording) walkSteps++;
        } else if (t == Sensor.TYPE_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotMat, event.values);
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
