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
import android.view.TextureView;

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
    private final TextureView textureView;
    private final CameraManager cameraManager;
    private final SensorManager sensorManager;
    private final File mediaDir;

    private HandlerThread camThread;
    private Handler camHandler;
    private final java.util.concurrent.ExecutorService ioExecutor = java.util.concurrent.Executors.newSingleThreadExecutor();
    private final StringBuilder imuBuf = new StringBuilder(16384);
    private int imuBufLines = 0;

    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CaptureRequest.Builder previewBuilder;
    private ImageReader jpegReader;
    private MediaRecorder mediaRecorder;

    private String wideCamId = null;
    private String ultraCamId = null;
    private String frontCamId = null;
    private String currentLens = "wide"; // "wide" | "ultra" | "front"
    private String activeCamId = null;

    // Live camera intrinsics & specs
    private float focalMm = 0f;
    private float sensorW = 0f;
    private float sensorH = 0f;
    private int photoW = 1920;
    private int photoH = 1080;
    private int videoW = 1920;
    private int videoH = 1080;
    private String videoQuality = "1080p"; // "1080p" | "4k"
    private boolean useHevc = false;
    private boolean has4k = false;
    private int videoBitrate = 20_000_000;
    private int sensorOrientation = 90;
    private boolean hasHardwareDepth = false;
    private boolean hasOis = false;
    private String focusCalib = "uncalibrated";
    private Range<Integer> lockedFpsRange = new Range<>(30, 30);
    private volatile float lastFocusDistance = 0f;
    private volatile float estDistanceM = 0f;
    private volatile long lastExposureNs = 0L;
    private volatile int lastIso = 0;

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
    private final float[] orientAngles = new float[3];
    private volatile int frameTicks = 0;
    private volatile long lastFpsTs = 0L;
    private volatile int measuredFps = 0;

    // Still capture latch
    private final Object photoLock = new Object();
    private CountDownLatch pendingPhotoLatch;
    private AtomicReference<String> pendingPhotoResult;
    private String pendingPhotoName;

    private final TextureView.SurfaceTextureListener surfaceListener = new TextureView.SurfaceTextureListener() {
        @Override
        public void onSurfaceTextureAvailable(SurfaceTexture surface, int width, int height) {
            configureTransform(width, height);
            openCameraInternal();
        }

        @Override
        public void onSurfaceTextureSizeChanged(SurfaceTexture surface, int width, int height) {
            configureTransform(width, height);
        }

        @Override
        public boolean onSurfaceTextureDestroyed(SurfaceTexture surface) {
            closeCameraInternal();
            return true;
        }

        @Override
        public void onSurfaceTextureUpdated(SurfaceTexture surface) {
            frameTicks++;
            long now = System.currentTimeMillis();
            if (lastFpsTs == 0L) lastFpsTs = now;
            if (now - lastFpsTs >= 1000L) {
                measuredFps = Math.round(frameTicks * 1000f / (now - lastFpsTs));
                frameTicks = 0;
                lastFpsTs = now;
            }
        }
    };

    public NativeCamera2Controller(Context ctx, TextureView tv) {
        this.context = ctx.getApplicationContext();
        this.textureView = tv;
        this.cameraManager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.sensorManager = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        this.mediaDir = new File(context.getFilesDir(), "native_media");
        if (!mediaDir.exists()) mediaDir.mkdirs();
        discoverLenses();
    }

    public File getMediaDir() {
        return mediaDir;
    }

    private void discoverLenses() {
        try {
            float maxBackFocal = -1f;
            float minBackFocal = 999f;
            List<String> candidates = new ArrayList<>(Arrays.asList(cameraManager.getCameraIdList()));
            // Xiaomi/HyperOS hides aux lenses (like ultra-wide "3") from getCameraIdList() on some builds.
            for (String extra : new String[]{"2", "3", "4"}) {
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
                int maxW = 0;
                if (jpegSizes != null) {
                    for (Size s : jpegSizes) if (s.getWidth() > maxW) maxW = s.getWidth();
                }
                if (facing == CameraCharacteristics.LENS_FACING_FRONT) {
                    if (frontCamId == null) frontCamId = id;
                } else if (facing == CameraCharacteristics.LENS_FACING_BACK && maxW >= 2000) {
                    if (f > maxBackFocal) {
                        maxBackFocal = f;
                        wideCamId = id;
                    }
                    if (f < minBackFocal && f < 3.2f && maxW >= 2500) {
                        minBackFocal = f;
                        ultraCamId = id;
                    }
                }
            }
            if (ultraCamId != null && ultraCamId.equals(wideCamId)) {
                ultraCamId = null;
            }
            activeCamId = wideCamId != null ? wideCamId : frontCamId;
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
        if (gyro != null) sensorManager.registerListener(this, gyro, SensorManager.SENSOR_DELAY_FASTEST);
        if (accel != null) sensorManager.registerListener(this, accel, SensorManager.SENSOR_DELAY_GAME);
        if (rotVec != null) sensorManager.registerListener(this, rotVec, SensorManager.SENSOR_DELAY_GAME);

        textureView.setSurfaceTextureListener(surfaceListener);
        if (textureView.isAvailable()) {
            configureTransform(textureView.getWidth(), textureView.getHeight());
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
        if (viewW <= 0 || viewH <= 0) return;
        textureView.post(() -> {
            // Keep preview centered and properly scaled for portrait 4:3/16:9 camera buffer
            Matrix m = new Matrix();
            RectF viewRect = new RectF(0, 0, viewW, viewH);
            float bufW = (sensorOrientation == 90 || sensorOrientation == 270) ? videoH : videoW;
            float bufH = (sensorOrientation == 90 || sensorOrientation == 270) ? videoW : videoH;
            float scale = Math.max(viewW / bufW, viewH / bufH);
            m.setScale(scale * bufW / viewW, scale * bufH / viewH, viewRect.centerX(), viewRect.centerY());
            textureView.setTransform(m);
        });
    }

    private Size chooseBestPhotoSize(StreamConfigurationMap map) {
        Size[] sizes = map.getOutputSizes(ImageFormat.JPEG);
        if (sizes == null || sizes.length == 0) return new Size(1920, 1080);
        // Prefer crisp ~12 MP (max width <= 4096) for fast storage + huge 3D detail
        Size best = sizes[0];
        long bestArea = 0;
        for (Size s : sizes) {
            long area = (long) s.getWidth() * s.getHeight();
            if (s.getWidth() <= 4160 && area > bestArea) {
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
        Size found4k = null;
        Size found1080 = null;
        for (Size s : sizes) {
            if (s.getWidth() == 3840 && s.getHeight() == 2160) {
                has4k = true;
                found4k = s;
            }
            if (s.getWidth() == 1920 && s.getHeight() == 1080) {
                found1080 = s;
            }
        }
        if ("4k".equals(videoQuality) && found4k != null) {
            useHevc = true;
            videoBitrate = 40_000_000;
            return found4k;
        }
        useHevc = false;
        videoBitrate = 20_000_000;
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
        if ("4k".equalsIgnoreCase(mode)) {
            videoQuality = "4k";
        } else {
            videoQuality = "1080p";
        }
        openCameraInternal();
        return getStatusJson();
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

            // Probe hardware DEPTH16 / LiDAR / ToF capability (true only on phones with physical depth output!)
            hasHardwareDepth = false;
            int[] caps = cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
            if (caps != null) {
                for (int c : caps) {
                    if (c == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_DEPTH_OUTPUT) {
                        hasHardwareDepth = true;
                        break;
                    }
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
            // Probe AF focus-distance calibration (powers FREE zero-FPS-cost optical wall distance meter!)
            Integer fcal = cc.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION);
            if (fcal != null && fcal == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED) {
                focusCalib = "calibrated";
            } else if (fcal != null && fcal == CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE) {
                focusCalib = "approx";
            } else {
                focusCalib = "uncalibrated";
            }
            // Pick rock-solid constant FPS range (prefers [30,30] so FPS NEVER drops/hunts!)
            Range<Integer>[] fpsRanges = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            lockedFpsRange = new Range<>(30, 30);
            if (fpsRanges != null && fpsRanges.length > 0) {
                Range<Integer> best = null;
                for (Range<Integer> r : fpsRanges) {
                    if (r.getLower() == 30 && r.getUpper() == 30) {
                        best = r;
                        break;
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
        } catch (Exception e) {
            lastError = "chars: " + e.getMessage();
        }
    }

    @SuppressLint("MissingPermission")
    private void openCameraInternal() {
        if (camHandler == null || activeCamId == null) return;
        closeCameraInternal();
        readCharacteristics(activeCamId);
        configureTransform(textureView.getWidth(), textureView.getHeight());
        try {
            cameraManager.openCamera(activeCamId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    cameraDevice = camera;
                    active = true;
                    lastError = "";
                    startPreviewSession();
                }

                @Override
                public void onDisconnected(CameraDevice camera) {
                    camera.close();
                    cameraDevice = null;
                    active = false;
                }

                @Override
                public void onError(CameraDevice camera, int error) {
                    camera.close();
                    cameraDevice = null;
                    active = false;
                    lastError = "Camera2 error " + error;
                }
            }, camHandler);
        } catch (SecurityException se) {
            lastError = "Kamera izni verilmedi";
            active = false;
        } catch (CameraAccessException e) {
            lastError = "CameraAccess: " + e.getMessage();
            active = false;
        }
    }

    private void closeCameraInternal() {
        active = false;
        try {
            if (captureSession != null) {
                captureSession.close();
                captureSession = null;
            }
        } catch (Exception ignored) {}
        try {
            if (cameraDevice != null) {
                cameraDevice.close();
                cameraDevice = null;
            }
        } catch (Exception ignored) {}
        try {
            if (jpegReader != null) {
                jpegReader.close();
                jpegReader = null;
            }
        } catch (Exception ignored) {}
    }

    private void applyPhotogrammetryControls(CaptureRequest.Builder b) {
        applyPhotogrammetryControls(b, false);
    }

    private void applyPhotogrammetryControls(CaptureRequest.Builder b, boolean isStillPhoto) {
        // Turn OFF digital EIS so lens principal point & focal length stay rigidly fixed for COLMAP / 3DGS!
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO);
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
            Float fd = result.get(CaptureResult.LENS_FOCUS_DISTANCE);
            if (fd != null) {
                if (!aeAwLock) lastFocusDistance = fd;
                // Convert AF diopters (1/m) -> live optical distance meter (smooth low-pass filter, 0 FPS cost!)
                float rawM = fd > 0.08f ? Math.min(20f, 1.0f / fd) : 0f;
                estDistanceM = estDistanceM <= 0f ? rawM : (estDistanceM * 0.72f + rawM * 0.28f);
            }
            Long exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            if (exp != null) lastExposureNs = exp;
            Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
            if (iso != null) lastIso = iso;
        }
    };

    private void startPreviewSession() {
        if (cameraDevice == null || !textureView.isAvailable()) return;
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
                    // Offload disk write + Bitmap sharpness analysis OFF camHandler so Camera2 FPS NEVER stalls!
                    ioExecutor.execute(() -> saveCapturedJpeg(bytes));
                } finally {
                    img.close();
                }
            }, camHandler);

            SurfaceTexture st = textureView.getSurfaceTexture();
            st.setDefaultBufferSize(videoW, videoH);
            Surface previewSurface = new Surface(st);

            previewBuilder = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            previewBuilder.addTarget(previewSurface);
            applyPhotogrammetryControls(previewBuilder);

            List<Surface> surfaces = Arrays.asList(previewSurface, jpegReader.getSurface());
            cameraDevice.createCaptureSession(surfaces, new CameraCaptureSession.StateCallback() {
                @Override
                public void onConfigured(CameraCaptureSession session) {
                    captureSession = session;
                    try {
                        session.setRepeatingRequest(previewBuilder.build(), metaCallback, camHandler);
                    } catch (CameraAccessException e) {
                        lastError = "repeating: " + e.getMessage();
                    }
                }

                @Override
                public void onConfigureFailed(CameraCaptureSession session) {
                    lastError = "Preview session failed";
                }
            }, camHandler);
        } catch (Exception e) {
            lastError = "startPreview: " + e.getMessage();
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

    public String capturePhoto(boolean smartWait) {
        if (!active || cameraDevice == null || captureSession == null || jpegReader == null) {
            return "{\"ok\":false,\"error\":\"Native Camera2 hazır değil\"}";
        }
        if (recording) {
            return "{\"ok\":false,\"error\":\"Video kaydı sırasında fotoğraf çekilemez\"}";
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
            sb.set(CaptureRequest.JPEG_QUALITY, (byte) 96);
            sb.set(CaptureRequest.JPEG_ORIENTATION, sensorOrientation);
            captureSession.capture(sb.build(), metaCallback, camHandler);
            latch.await(6000, TimeUnit.MILLISECONDS);
        } catch (Exception e) {
            return "{\"ok\":false,\"error\":\"" + safeEsc(e.getMessage()) + "\"}";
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
            imuSampleCount = 0L;

            try {
                File imuFile = new File(mediaDir, currentImuName);
                imuWriter = new BufferedWriter(new FileWriter(imuFile));
                imuWriter.write("t_sec,az_deg,pitch_deg,tilt_deg,gyro_mag_dps,gx_rps,gy_rps,gz_rps,ax,ay,az\n");
            } catch (Exception ignored) {
                imuWriter = null;
            }

            mediaRecorder = new MediaRecorder();
            mediaRecorder.setVideoSource(MediaRecorder.VideoSource.SURFACE);
            mediaRecorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4);
            mediaRecorder.setOutputFile(currentVideoFile.getAbsolutePath());
            mediaRecorder.setVideoEncoder(useHevc ? MediaRecorder.VideoEncoder.HEVC : MediaRecorder.VideoEncoder.H264);
            mediaRecorder.setVideoEncodingBitRate(videoBitrate);
            mediaRecorder.setVideoFrameRate(30);
            mediaRecorder.setVideoSize(videoW, videoH);
            mediaRecorder.setOrientationHint(sensorOrientation);
            mediaRecorder.prepare();

            SurfaceTexture st = textureView.getSurfaceTexture();
            st.setDefaultBufferSize(videoW, videoH);
            Surface previewSurface = new Surface(st);
            Surface recSurface = mediaRecorder.getSurface();

            previewBuilder = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
            previewBuilder.addTarget(previewSurface);
            previewBuilder.addTarget(recSurface);
            applyPhotogrammetryControls(previewBuilder);

            CountDownLatch ready = new CountDownLatch(1);
            AtomicReference<String> err = new AtomicReference<>(null);
            cameraDevice.createCaptureSession(Arrays.asList(previewSurface, recSurface), new CameraCaptureSession.StateCallback() {
                @Override
                public void onConfigured(CameraCaptureSession session) {
                    captureSession = session;
                    try {
                        session.setRepeatingRequest(previewBuilder.build(), metaCallback, camHandler);
                        mediaRecorder.start();
                        recording = true;
                        recStartMs = System.currentTimeMillis();
                        recStartNs = android.os.SystemClock.elapsedRealtimeNanos();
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
                startPreviewSession();
                return "{\"ok\":false,\"error\":\"" + safeEsc(err.get()) + "\"}";
            }
            return String.format(Locale.US,
                    "{\"ok\":true,\"filename\":\"%s\",\"imuFile\":\"%s\",\"width\":%d,\"height\":%d,\"fps\":30,\"codec\":\"%s\",\"bitrateMbps\":%d,\"lens\":\"%s\",\"locked\":%s}",
                    currentVideoName, currentImuName != null ? currentImuName : "", videoW, videoH,
                    useHevc ? "HEVC" : "H264", videoBitrate / 1_000_000, currentLens, aeAwLock ? "true" : "false");
        } catch (Exception e) {
            releaseRecorder();
            startPreviewSession();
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
        startPreviewSession();
        long sizeBytes = (vf != null && vf.exists()) ? vf.length() : 0L;
        if (sizeBytes > 0) videoCount++;
        String imuOut = currentImuName != null ? currentImuName : "";
        long imuSamples = imuSampleCount;
        closeImuWriter();
        double fxPx = sensorW > 0 ? (focalMm * Math.max(videoW, videoH) / Math.max(sensorW, sensorH)) : 0;
        double fyPx = fxPx;
        return String.format(Locale.US,
                "{\"ok\":true,\"filename\":\"%s\",\"imuFile\":\"%s\",\"imuSamples\":%d,\"bytes\":%d,\"durationSec\":%d,\"width\":%d,\"height\":%d,"
                        + "\"fps\":30,\"codec\":\"%s\",\"bitrateMbps\":%d,\"maxSpeedDegS\":%.1f,\"lens\":\"%s\",\"locked\":%s,"
                        + "\"focalMm\":%.3f,\"fxPx\":%.1f,\"fyPx\":%.1f,\"sensorW\":%.3f,\"sensorH\":%.3f,"
                        + "\"url\":\"/__cam/media/%s\"}",
                fname, imuOut, imuSamples, sizeBytes, durSec, videoW, videoH,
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
        return String.format(Locale.US,
                "{\"active\":%s,\"native\":true,\"lens\":\"%s\",\"hasUltra\":%s,\"hasFront\":%s,\"has4k\":%s,"
                        + "\"hasHardwareDepth\":%s,\"hasOis\":%s,\"focusCalib\":\"%s\",\"fpsRange\":\"%d-%d\","
                        + "\"quality\":\"%s\",\"codec\":\"%s\",\"bitrateMbps\":%d,"
                        + "\"locked\":%s,\"recording\":%s,\"recSec\":%d,\"fps\":%d,\"imuSamples\":%d,"
                        + "\"photoW\":%d,\"photoH\":%d,\"videoW\":%d,\"videoH\":%d,"
                        + "\"focalMm\":%.3f,\"fxPx\":%.1f,\"sensorW\":%.3f,\"sensorH\":%.3f,"
                        + "\"focusDistance\":%.3f,\"estDistanceM\":%.2f,\"iso\":%d,\"sharpness\":%d,\"meanLuma\":%d,"
                        + "\"gyroDegS\":%.1f,\"tiltDeg\":%.1f,\"pitchDeg\":%.1f,\"azimuthDeg\":%.1f,"
                        + "\"photoCount\":%d,\"videoCount\":%d,\"lastError\":\"%s\"}",
                active ? "true" : "false", currentLens, ultraCamId != null ? "true" : "false",
                frontCamId != null ? "true" : "false", has4k ? "true" : "false",
                hasHardwareDepth ? "true" : "false", hasOis ? "true" : "false", focusCalib,
                lockedFpsRange.getLower(), lockedFpsRange.getUpper(),
                videoQuality, useHevc ? "HEVC" : "H264", videoBitrate / 1_000_000,
                aeAwLock ? "true" : "false", recording ? "true" : "false", recSec, measuredFps, imuSampleCount,
                photoW, photoH, videoW, videoH,
                focalMm, fxPx, sensorW, sensorH, lastFocusDistance, estDistanceM, lastIso, lastSharpness, lastLuma,
                gyroDegS, tiltDeg, pitchDeg, azimuthDeg, photoCount, videoCount, safeEsc(lastError));
    }

    private String safeEsc(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "'").replace("\n", " ");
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
                if (imuWriter != null && (imuSampleCount % 2 == 0)) {
                    double tSec = (android.os.SystemClock.elapsedRealtimeNanos() - recStartNs) / 1e9;
                    synchronized (imuBuf) {
                        imuBuf.append(String.format(Locale.US,
                                "%.4f,%.1f,%.1f,%.1f,%.1f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
                                tSec, azimuthDeg, pitchDeg, tiltDeg, degS, lastGx, lastGy, lastGz, lastAx, lastAy, lastAz));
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
        } else if (t == Sensor.TYPE_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotMat, event.values);
            // Remap to camera look-out axes (back camera pointing forward when held portrait!)
            float[] remapped = new float[9];
            SensorManager.remapCoordinateSystem(rotMat, SensorManager.AXIS_X, SensorManager.AXIS_Z, remapped);
            SensorManager.getOrientation(remapped, orientAngles);
            float az = (float) Math.toDegrees(orientAngles[0]);
            if (az < 0) az += 360f;
            azimuthDeg = az;
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {}
}
