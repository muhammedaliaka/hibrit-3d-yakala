package com.hibrit3d.yakala;

import android.content.Context;
import android.content.Intent;
import android.content.res.AssetManager;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.NetworkInterface;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.security.cert.X509Certificate;
import java.util.Collections;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;
import org.json.JSONArray;
import org.json.JSONObject;

import javax.net.ssl.HostnameVerifier;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSession;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

/**
 * Tiny loopback HTTP server (127.0.0.1) serving embedded assets/www/ as a true Secure Context
 * so camera getUserMedia, gyro/motion sensors, and IndexedDB work offline natively in WebView.
 * Also provides streaming endpoints:
 *   POST /__native_share?filename=...          -> opens Android Share Sheet (Drive/WhatsApp/Files)
 *   POST /__native_upload?pc=...&filename=...  -> uploads raw ZIP directly to LAN PC receiver
 */
public class LocalBridgeServer {
    private final Context context;
    private final AssetManager assets;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final ExecutorService pool = Executors.newCachedThreadPool();
    private NativeCamera2Controller cam2;
    private ServerSocket serverSocket;
    private volatile boolean running = false;
    private int port = 18443;

    public LocalBridgeServer(Context ctx) {
        this.context = ctx.getApplicationContext();
        this.assets = ctx.getAssets();
    }

    public void setCameraController(NativeCamera2Controller ctrl) {
        this.cam2 = ctrl;
    }

    public int start() throws IOException {
        try {
            serverSocket = new ServerSocket(18443, 32, InetAddress.getByName("127.0.0.1"));
        } catch (IOException busy) {
            serverSocket = new ServerSocket(0, 32, InetAddress.getByName("127.0.0.1"));
        }
        port = serverSocket.getLocalPort();
        running = true;
        pool.execute(() -> {
            while (running) {
                try {
                    Socket sock = serverSocket.accept();
                    sock.setTcpNoDelay(true);
                    pool.execute(() -> handleClient(sock));
                } catch (IOException e) {
                    if (!running) break;
                }
            }
        });
        return port;
    }

    public int getPort() {
        return port;
    }

    public void stop() {
        running = false;
        try {
            if (serverSocket != null) serverSocket.close();
        } catch (IOException ignored) {}
        pool.shutdownNow();
    }

    private String readLine(BufferedInputStream in) throws IOException {
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        int prev = -1;
        int c;
        while ((c = in.read()) != -1) {
            if (c == '\n') {
                byte[] b = buf.toByteArray();
                int len = b.length;
                if (len > 0 && b[len - 1] == '\r') len--;
                return new String(b, 0, len, StandardCharsets.ISO_8859_1);
            }
            buf.write(c);
            prev = c;
            if (buf.size() > 16384) break;
        }
        return buf.size() == 0 ? null : buf.toString(StandardCharsets.ISO_8859_1.name());
    }

    private Map<String, String> parseQuery(String query) {
        Map<String, String> map = new HashMap<>();
        if (query == null || query.isEmpty()) return map;
        for (String pair : query.split("&")) {
            int eq = pair.indexOf('=');
            if (eq > 0) {
                try {
                    String k = URLDecoder.decode(pair.substring(0, eq), "UTF-8");
                    String v = URLDecoder.decode(pair.substring(eq + 1), "UTF-8");
                    map.put(k, v);
                } catch (Exception ignored) {}
            }
        }
        return map;
    }

    private void sendResponse(OutputStream out, int code, String status, String ctype, byte[] body) throws IOException {
        String headers = "HTTP/1.1 " + code + " " + status + "\r\n"
                + "Content-Type: " + ctype + "\r\n"
                + "Content-Length: " + body.length + "\r\n"
                + "Cache-Control: no-store\r\n"
                + "Connection: close\r\n\r\n";
        out.write(headers.getBytes(StandardCharsets.ISO_8859_1));
        out.write(body);
        out.flush();
    }

    private void handleClient(Socket sock) {
        try (Socket s = sock;
             BufferedInputStream in = new BufferedInputStream(s.getInputStream());
             OutputStream out = s.getOutputStream()) {
            String reqLine = readLine(in);
            if (reqLine == null || reqLine.isEmpty()) return;
            String[] parts = reqLine.split(" ");
            if (parts.length < 2) return;
            String method = parts[0].toUpperCase(Locale.ROOT);
            String fullTarget = parts[1];

            long contentLength = 0;
            String reqOrigin = null;
            String line;
            while ((line = readLine(in)) != null && !line.isEmpty()) {
                int colon = line.indexOf(':');
                if (colon > 0) {
                    String hk = line.substring(0, colon).trim().toLowerCase(Locale.ROOT);
                    String hv = line.substring(colon + 1).trim();
                    if ("content-length".equals(hk)) {
                        try { contentLength = Long.parseLong(hv); } catch (NumberFormatException ignored) {}
                    } else if ("origin".equals(hk)) {
                        reqOrigin = hv;
                    }
                }
            }
            // Strict loopback host equality blocks spoofed origins like "http://localhost.evil.com"!
            if (reqOrigin != null && !reqOrigin.isEmpty() && !isLoopbackOrigin(reqOrigin)) {
                sendResponse(out, 403, "Forbidden", "application/json; charset=utf-8", "{\"error\":\"Harici origin engellendi\"}".getBytes(StandardCharsets.UTF_8));
                return;
            }

            String path = fullTarget;
            String query = "";
            int qIdx = fullTarget.indexOf('?');
            if (qIdx >= 0) {
                path = fullTarget.substring(0, qIdx);
                query = fullTarget.substring(qIdx + 1);
            }

            if (path.startsWith("/__cam/")) {
                handleCameraRoute(method, path, in, out, contentLength, parseQuery(query));
                return;
            }
            if ("GET".equals(method) && "/__native_discover".equals(path)) {
                handleNativeDiscover(out);
                return;
            }
            if ("POST".equals(method) && "/__native_battery".equals(path)) {
                mainHandler.post(() -> {
                    try {
                        Intent i = new Intent(android.provider.Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS);
                        i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                        context.startActivity(i);
                    } catch (Exception e) {
                        try {
                            Intent fb = new Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                    Uri.parse("package:" + context.getPackageName()));
                            fb.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                            context.startActivity(fb);
                        } catch (Exception ignored) {}
                    }
                });
                sendResponse(out, 200, "OK", "application/json; charset=utf-8", "{\"ok\":true}".getBytes(StandardCharsets.UTF_8));
                return;
            }
            if ("POST".equals(method) && "/__native_share".equals(path)) {
                handleNativeShare(in, out, contentLength, parseQuery(query));
                return;
            }
            if ("POST".equals(method) && "/__native_upload".equals(path)) {
                handleNativeUpload(in, out, contentLength, parseQuery(query));
                return;
            }

            if ("GET".equals(method) || "HEAD".equals(method)) {
                serveAsset(out, path, "HEAD".equals(method));
                return;
            }
            sendResponse(out, 405, "Method Not Allowed", "text/plain", "405".getBytes(StandardCharsets.UTF_8));
        } catch (Exception ignored) {
        }
    }

    /**
     * Small copy for the gallery: full-size photos by the hundred would use up the phone's memory.
     * Returns null (send the original) when the file cannot be read or only its EXIF tag turns it upright.
     */
    private static byte[] thumbnail(File f) {
        try {
            if (new android.media.ExifInterface(f.getPath()).getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 0) > 1) return null;
            android.graphics.BitmapFactory.Options o = new android.graphics.BitmapFactory.Options();
            o.inJustDecodeBounds = true;
            android.graphics.BitmapFactory.decodeFile(f.getPath(), o);
            o.inJustDecodeBounds = false;
            o.inSampleSize = Math.max(1, Integer.highestOneBit(Math.max(1, Math.max(o.outWidth, o.outHeight) / 400)));
            android.graphics.Bitmap b = android.graphics.BitmapFactory.decodeFile(f.getPath(), o);
            if (b == null) return null;
            ByteArrayOutputStream jpg = new ByteArrayOutputStream(48 * 1024);
            b.compress(android.graphics.Bitmap.CompressFormat.JPEG, 82, jpg);
            b.recycle();
            return jpg.toByteArray();
        } catch (Exception e) {
            return null;
        }
    }

    private File saveBodyToCache(BufferedInputStream in, long contentLength, String rawName) throws IOException {
        String safe = (rawName == null ? "yakala3d.zip" : rawName).replaceAll("[^A-Za-z0-9._-]", "_");
        if (!safe.endsWith(".zip")) safe += ".zip";
        File dir = new File(context.getCacheDir(), "shared_zips");
        if (!dir.exists()) dir.mkdirs();
        // Clean old temp zips to keep phone storage tidy
        File[] olds = dir.listFiles();
        if (olds != null && olds.length > 5) {
            long cutoff = System.currentTimeMillis() - 3600_000L;
            for (File f : olds) {
                if (f.lastModified() < cutoff) f.delete();
            }
        }
        File outFile = new File(dir, safe);
        long remaining = Math.min(contentLength, 2L * 1024L * 1024L * 1024L);
        byte[] buf = new byte[65536];
        try (FileOutputStream fos = new FileOutputStream(outFile)) {
            while (remaining > 0) {
                int toRead = (int) Math.min(buf.length, remaining);
                int r = in.read(buf, 0, toRead);
                if (r <= 0) break;
                fos.write(buf, 0, r);
                remaining -= r;
            }
        } catch (IOException e) {
            outFile.delete();
            throw e;
        }
        return outFile;
    }

    private void handleNativeShare(BufferedInputStream in, OutputStream out, long contentLength, Map<String, String> q) throws IOException {
        String filename = q.getOrDefault("filename", "yakala3d.zip");
        File zipFile = saveBodyToCache(in, contentLength, filename);
        Uri uri = Uri.parse("content://" + ZipShareProvider.AUTHORITY + "/" + zipFile.getName());
        mainHandler.post(() -> {
            Intent intent = new Intent(Intent.ACTION_SEND);
            intent.setType("application/zip");
            intent.putExtra(Intent.EXTRA_STREAM, uri);
            intent.putExtra(Intent.EXTRA_TITLE, zipFile.getName());
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            Intent chooser = Intent.createChooser(intent, "Oturumu Paylaş (Drive / WhatsApp / Dosyalar)");
            chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            context.startActivity(chooser);
        });
        String json = "{\"ok\":true,\"filename\":\"" + zipFile.getName() + "\",\"bytes\":" + zipFile.length() + "}";
        sendResponse(out, 200, "OK", "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
    }

    private boolean isLoopbackOrigin(String origin) {
        try {
            URL u = new URL(origin);
            String sch = u.getProtocol().toLowerCase(Locale.ROOT);
            if (!"http".equals(sch) && !"https".equals(sch)) return false;
            String host = u.getHost().toLowerCase(Locale.ROOT);
            return "127.0.0.1".equals(host) || "localhost".equals(host);
        } catch (Exception e) {
            return false;
        }
    }

    private boolean isPrivateLanHost(String host) {
        if (host == null) return false;
        String h = host.toLowerCase(Locale.ROOT).trim();
        if (h.equals("localhost")) return true;
        // Strict IPv4 literal parsing blocks spoofed hostnames like "192.168.1.evil.com"!
        String[] parts = h.split("\\.");
        if (parts.length != 4) return false;
        int[] o = new int[4];
        try {
            for (int i = 0; i < 4; i++) {
                if (parts[i].isEmpty() || parts[i].length() > 3) return false;
                o[i] = Integer.parseInt(parts[i]);
                if (o[i] < 0 || o[i] > 255) return false;
            }
        } catch (NumberFormatException e) {
            return false;
        }
        return o[0] == 127 || o[0] == 10 || (o[0] == 192 && o[1] == 168) || (o[0] == 172 && o[1] >= 16 && o[1] <= 31);
    }

    private String getPhoneLanIp() {
        try {
            Enumeration<NetworkInterface> ifaces = NetworkInterface.getNetworkInterfaces();
            for (NetworkInterface ni : Collections.list(ifaces)) {
                if (!ni.isUp() || ni.isLoopback()) continue;
                String name = ni.getName().toLowerCase(Locale.ROOT);
                if (name.contains("wlan") || name.contains("eth") || name.contains("ap")) {
                    for (InetAddress addr : Collections.list(ni.getInetAddresses())) {
                        String s = addr.getHostAddress();
                        if (s != null && s.indexOf(':') < 0 && isPrivateLanHost(s)) {
                            return s;
                        }
                    }
                }
            }
        } catch (Exception ignored) {}
        return null;
    }

    private String probeHealthUrl(String baseUrl) {
        try {
            URL url = new URL(baseUrl + "/api/health");
            HttpURLConnection conn = (HttpURLConnection) url.openConnection();
            if (conn instanceof HttpsURLConnection && isPrivateLanHost(url.getHost())) {
                trustPrivateLan((HttpsURLConnection) conn);
            }
            conn.setConnectTimeout(450);
            conn.setReadTimeout(700);
            int code = conn.getResponseCode();
            if (code == 200) {
                InputStream is = conn.getInputStream();
                ByteArrayOutputStream buf = new ByteArrayOutputStream();
                byte[] b = new byte[512];
                int r;
                while ((r = is.read(b)) > 0) buf.write(b, 0, r);
                is.close();
                String body = buf.toString("UTF-8");
                if (body.contains("\"ok\": true") || body.contains("\"ok\":true")) {
                    conn.disconnect();
                    return baseUrl;
                }
            }
            conn.disconnect();
        } catch (Exception ignored) {}
        return null;
    }

    private void handleNativeDiscover(OutputStream out) throws IOException {
        // 1) Fast UDP broadcast beacon (port 8444)
        try (DatagramSocket ds = new DatagramSocket()) {
            ds.setBroadcast(true);
            ds.setSoTimeout(700);
            byte[] q = "YAKALA3D_DISCOVER".getBytes(StandardCharsets.UTF_8);
            ds.send(new DatagramPacket(q, q.length, InetAddress.getByName("255.255.255.255"), 8444));
            byte[] rb = new byte[1024];
            DatagramPacket rp = new DatagramPacket(rb, rb.length);
            ds.receive(rp);
            String txt = new String(rp.getData(), 0, rp.getLength(), StandardCharsets.UTF_8);
            if (txt.contains("\"url\"")) {
                sendResponse(out, 200, "OK", "application/json; charset=utf-8", txt.getBytes(StandardCharsets.UTF_8));
                return;
            }
        } catch (Exception ignored) {}

        // 2) Parallel /24 subnet scan on TCP 8443 (works even if UDP broadcast is filtered by router)
        String myIp = getPhoneLanIp();
        if (myIp != null) {
            String prefix = myIp.substring(0, myIp.lastIndexOf('.') + 1);
            AtomicReference<String> found = new AtomicReference<>(null);
            ExecutorService scanPool = Executors.newFixedThreadPool(36);
            try {
                for (int i = 1; i <= 254; i++) {
                    final String ip = prefix + i;
                    if (ip.equals(myIp)) continue;
                    scanPool.execute(() -> {
                        if (found.get() != null) return;
                        try (Socket test = new Socket()) {
                            test.connect(new InetSocketAddress(ip, 8443), 260);
                        } catch (Exception e) {
                            return;
                        }
                        String ok = probeHealthUrl("https://" + ip + ":8443");
                        if (ok == null) ok = probeHealthUrl("http://" + ip + ":8443");
                        if (ok != null) found.compareAndSet(null, ok);
                    });
                }
                scanPool.shutdown();
                scanPool.awaitTermination(2800, TimeUnit.MILLISECONDS);
            } catch (Exception ignored) {
                scanPool.shutdownNow();
            }
            if (found.get() != null) {
                String json = "{\"ok\":true,\"url\":\"" + found.get() + "\",\"method\":\"lan-scan\"}";
                sendResponse(out, 200, "OK", "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
                return;
            }
        }
        sendResponse(out, 404, "Not Found", "application/json; charset=utf-8",
                "{\"ok\":false,\"error\":\"Aynı Wi-Fi ağında açık PC alıcısı bulunamadı\"}".getBytes(StandardCharsets.UTF_8));
    }

    private void trustPrivateLan(HttpsURLConnection hconn) throws Exception {
        SSLContext sslCtx = SSLContext.getInstance("TLS");
        sslCtx.init(null, new TrustManager[]{new X509TrustManager() {
            @Override public void checkClientTrusted(X509Certificate[] c, String a) {}
            @Override public void checkServerTrusted(X509Certificate[] c, String a) {}
            @Override public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
        }}, new SecureRandom());
        hconn.setSSLSocketFactory(sslCtx.getSocketFactory());
        hconn.setHostnameVerifier(new HostnameVerifier() {
            @Override public boolean verify(String hostname, SSLSession session) { return isPrivateLanHost(hostname); }
        });
    }

    private void handleCameraRoute(String method, String path, BufferedInputStream in, OutputStream out,
                                   long contentLength, Map<String, String> q) throws IOException {
        if (cam2 == null) {
            sendResponse(out, 503, "Unavailable", "application/json; charset=utf-8",
                    "{\"ok\":false,\"error\":\"Native Camera2 aktif değil\"}".getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("GET".equals(method) && "/__cam/status".equals(path)) {
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.getStatusJson().getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("GET".equals(method) && "/__cam/frame".equals(path)) {
            sendResponse(out, 200, "OK", "application/octet-stream", cam2.getLiveFrame());
            return;
        }
        if ("POST".equals(method) && "/__cam/lens".equals(path)) {
            String target = q.getOrDefault("id", "wide");
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.switchLens(target).getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("POST".equals(method) && "/__cam/lock".equals(path)) {
            boolean on = "1".equals(q.get("on")) || "true".equalsIgnoreCase(q.get("on"));
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.setLock(on).getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("POST".equals(method) && "/__cam/quality".equals(path)) {
            String mode = q.getOrDefault("mode", "1080p");
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.setQuality(mode).getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("POST".equals(method) && "/__cam/photo".equals(path)) {
            boolean smart = "1".equals(q.get("smart")) || "true".equalsIgnoreCase(q.get("smart"));
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.capturePhoto(smart).getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("POST".equals(method) && "/__cam/video/start".equals(path)) {
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.startVideo().getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("POST".equals(method) && "/__cam/video/stop".equals(path)) {
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    cam2.stopVideo().getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("DELETE".equals(method) && path.startsWith("/__cam/media/")) {
            String name = path.substring("/__cam/media/".length()).replaceAll("[^A-Za-z0-9._-]", "_");
            File f = new File(cam2.getMediaDir(), name);
            boolean deleted = f.exists() && f.isFile() && f.delete();
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    ("{\"ok\":" + (deleted ? "true" : "false") + ",\"deleted\":\"" + name + "\"}").getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("GET".equals(method) && path.startsWith("/__cam/media/")) {
            String name = path.substring("/__cam/media/".length()).replaceAll("[^A-Za-z0-9._-]", "_");
            File f = new File(cam2.getMediaDir(), name);
            if (!f.exists() || !f.isFile()) {
                sendResponse(out, 404, "Not Found", "text/plain", "404".getBytes(StandardCharsets.UTF_8));
                return;
            }
            byte[] small = "1".equals(q.get("thumb")) && name.endsWith(".jpg") ? thumbnail(f) : null;
            if (small != null) {
                sendResponse(out, 200, "OK", "image/jpeg", small);
                return;
            }
            String mime = name.endsWith(".mp4") ? "video/mp4" : (name.endsWith(".csv") ? "text/csv; charset=utf-8" : "image/jpeg");
            String hdr = "HTTP/1.1 200 OK\r\nContent-Type: " + mime + "\r\nContent-Length: " + f.length()
                    + "\r\nCache-Control: public, max-age=3600\r\nConnection: close\r\n\r\n";
            out.write(hdr.getBytes(StandardCharsets.ISO_8859_1));
            try (FileInputStream fis = new FileInputStream(f)) {
                byte[] buf = new byte[65536];
                int r;
                while ((r = fis.read(buf)) > 0) out.write(buf, 0, r);
            }
            out.flush();
            return;
        }
        if ("POST".equals(method) && "/__cam/stage".equals(path)) {
            String rawName = q.getOrDefault("name", "gal_item.bin").replaceAll("[^A-Za-z0-9._-]", "_");
            File dst = new File(cam2.getMediaDir(), rawName);
            long rem = Math.min(Math.max(0L, contentLength), 2L * 1024L * 1024L * 1024L);
            byte[] buf = new byte[65536];
            try (FileOutputStream fos = new FileOutputStream(dst)) {
                while (rem > 0) {
                    int r = in.read(buf, 0, (int) Math.min(buf.length, rem));
                    if (r <= 0) break;
                    fos.write(buf, 0, r);
                    rem -= r;
                }
            } catch (IOException e) {
                dst.delete();
                throw e;
            }
            sendResponse(out, 200, "OK", "application/json; charset=utf-8",
                    ("{\"ok\":true,\"nativeFile\":\"" + rawName + "\",\"bytes\":" + dst.length() + "}").getBytes(StandardCharsets.UTF_8));
            return;
        }
        if ("POST".equals(method) && ("/__cam/pack_share".equals(path) || "/__cam/pack_upload".equals(path))) {
            handlePackExport(path.endsWith("share"), in, out, contentLength, q);
            return;
        }
        sendResponse(out, 404, "Not Found", "application/json; charset=utf-8",
                "{\"ok\":false,\"error\":\"Bilinmeyen kamera endpoint\"}".getBytes(StandardCharsets.UTF_8));
    }

    private void addFileStored(ZipOutputStream zos, String entryName, File file) throws IOException {
        CRC32 crc = new CRC32();
        byte[] buf = new byte[65536];
        try (FileInputStream fis = new FileInputStream(file)) {
            int r;
            while ((r = fis.read(buf)) > 0) crc.update(buf, 0, r);
        }
        ZipEntry ze = new ZipEntry(entryName);
        ze.setMethod(ZipEntry.STORED);
        ze.setSize(file.length());
        ze.setCompressedSize(file.length());
        ze.setCrc(crc.getValue());
        zos.putNextEntry(ze);
        try (FileInputStream fis = new FileInputStream(file)) {
            int r;
            while ((r = fis.read(buf)) > 0) zos.write(buf, 0, r);
        }
        zos.closeEntry();
    }

    private void addBytesStored(ZipOutputStream zos, String entryName, byte[] data) throws IOException {
        CRC32 crc = new CRC32();
        crc.update(data);
        ZipEntry ze = new ZipEntry(entryName);
        ze.setMethod(ZipEntry.STORED);
        ze.setSize(data.length);
        ze.setCompressedSize(data.length);
        ze.setCrc(crc.getValue());
        zos.putNextEntry(ze);
        zos.write(data);
        zos.closeEntry();
    }

    /** Zero-RAM streaming packager: zips native Camera2 photos/videos directly from disk. */
    private void handlePackExport(boolean isShare, BufferedInputStream in, OutputStream out,
                                  long contentLength, Map<String, String> q) throws IOException {
        ByteArrayOutputStream reqBuf = new ByteArrayOutputStream();
        long rem = contentLength;
        byte[] tmp = new byte[8192];
        while (rem > 0) {
            int r = in.read(tmp, 0, (int) Math.min(tmp.length, rem));
            if (r <= 0) break;
            reqBuf.write(tmp, 0, r);
            rem -= r;
        }
        String filename = q.getOrDefault("filename", "yakala3d_native.zip").replaceAll("[^A-Za-z0-9._-]", "_");
        if (!filename.endsWith(".zip")) filename += ".zip";
        File dir = new File(context.getCacheDir(), "shared_zips");
        if (!dir.exists()) dir.mkdirs();
        File zipFile = new File(dir, filename);

        try {
            JSONObject manifest = new JSONObject(reqBuf.toString("UTF-8"));
            java.util.Set<String> seenEntries = new java.util.HashSet<>();
            try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(zipFile))) {
                addBytesStored(zos, "session_manifest.json", manifest.toString(2).getBytes(StandardCharsets.UTF_8));
                seenEntries.add("session_manifest.json");
                JSONArray clusters = manifest.optJSONArray("clusters");
                if (clusters != null) {
                    for (int ci = 0; ci < clusters.length(); ci++) {
                        JSONObject c = clusters.getJSONObject(ci);
                        JSONArray photos = c.optJSONArray("photos");
                        if (photos == null) continue;
                        for (int pi = 0; pi < photos.length(); pi++) {
                            JSONObject p = photos.getJSONObject(pi);
                            String nf = p.optString("nativeFile", "");
                            String ep = p.optString("path", "");
                            if (!nf.isEmpty() && !ep.isEmpty() && seenEntries.add(ep)) {
                                File src = new File(cam2.getMediaDir(), nf.replaceAll("[^A-Za-z0-9._-]", "_"));
                                if (src.exists()) addFileStored(zos, ep, src);
                            }
                        }
                    }
                }
                JSONArray videos = manifest.optJSONArray("videos");
                if (videos != null) {
                    for (int vi = 0; vi < videos.length(); vi++) {
                        JSONObject v = videos.getJSONObject(vi);
                        String nf = v.optString("nativeFile", "");
                        String ep = v.optString("path", "");
                        if (!nf.isEmpty() && !ep.isEmpty() && seenEntries.add(ep)) {
                            File src = new File(cam2.getMediaDir(), nf.replaceAll("[^A-Za-z0-9._-]", "_"));
                            if (src.exists()) addFileStored(zos, ep, src);
                        }
                        if (v.has("imuFile")) {
                            String imf = v.optString("imuFile", "").replaceAll("[^A-Za-z0-9._-]", "_");
                            String imEp = "videos/" + imf;
                            if (!imf.isEmpty() && seenEntries.add(imEp)) {
                                File imSrc = new File(cam2.getMediaDir(), imf);
                                if (imSrc.exists()) addFileStored(zos, imEp, imSrc);
                            }
                        }
                    }
                }
            }
            if (isShare) {
                Uri uri = Uri.parse("content://" + ZipShareProvider.AUTHORITY + "/" + zipFile.getName());
                mainHandler.post(() -> {
                    Intent intent = new Intent(Intent.ACTION_SEND);
                    intent.setType("application/zip");
                    intent.putExtra(Intent.EXTRA_STREAM, uri);
                    intent.putExtra(Intent.EXTRA_TITLE, zipFile.getName());
                    intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    Intent chooser = Intent.createChooser(intent, "Oturumu Paylaş (Drive / WhatsApp / Dosyalar)");
                    chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    context.startActivity(chooser);
                });
                String json = "{\"ok\":true,\"filename\":\"" + zipFile.getName() + "\",\"bytes\":" + zipFile.length() + "}";
                sendResponse(out, 200, "OK", "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
            } else {
                String pcBase = q.get("pc");
                uploadZipFileToPc(zipFile, pcBase, out);
            }
        } catch (Exception e) {
            zipFile.delete();
            String msg = (e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage()).replace("\"", "'");
            sendResponse(out, 502, "Bad Gateway", "application/json; charset=utf-8",
                    ("{\"error\":\"" + msg + "\"}").getBytes(StandardCharsets.UTF_8));
        }
    }

    private void uploadZipFileToPc(File zipFile, String pcBase, OutputStream out) throws IOException {
        if (pcBase == null || pcBase.isEmpty()) {
            sendResponse(out, 400, "Bad Request", "application/json; charset=utf-8", "{\"error\":\"PC adresi boş\"}".getBytes(StandardCharsets.UTF_8));
            return;
        }
        if (pcBase.contains("127.0.0.1") || pcBase.toLowerCase(Locale.ROOT).contains("localhost")) {
            sendResponse(out, 400, "Bad Request", "application/json; charset=utf-8",
                    "{\"error\":\"Bu telefonun kendi adresi (127.0.0.1). 'Bul' butonuna bas!\"}".getBytes(StandardCharsets.UTF_8));
            return;
        }
        try {
            String cleanBase = pcBase.replaceAll("/+$", "");
            URL url = new URL(cleanBase + "/api/upload?filename=" + URLEncoder.encode(zipFile.getName(), "UTF-8"));
            HttpURLConnection conn = (HttpURLConnection) url.openConnection();
            if (conn instanceof HttpsURLConnection && isPrivateLanHost(url.getHost())) {
                trustPrivateLan((HttpsURLConnection) conn);
            }
            conn.setRequestMethod("POST");
            conn.setDoOutput(true);
            conn.setConnectTimeout(10000);
            conn.setReadTimeout(180000);
            conn.setFixedLengthStreamingMode(zipFile.length());
            conn.setRequestProperty("Content-Type", "application/zip");
            try (FileInputStream fis = new FileInputStream(zipFile);
                 OutputStream cout = conn.getOutputStream()) {
                byte[] buf = new byte[65536];
                int r;
                while ((r = fis.read(buf)) > 0) cout.write(buf, 0, r);
            }
            int code = conn.getResponseCode();
            InputStream respStream = (code >= 200 && code < 400) ? conn.getInputStream() : conn.getErrorStream();
            ByteArrayOutputStream respBuf = new ByteArrayOutputStream();
            if (respStream != null) {
                byte[] buf = new byte[4096];
                int r;
                while ((r = respStream.read(buf)) > 0) respBuf.write(buf, 0, r);
                respStream.close();
            }
            conn.disconnect();
            sendResponse(out, code, code == 200 ? "OK" : "Upstream Error", "application/json; charset=utf-8", respBuf.toByteArray());
        } catch (Exception e) {
            String msg = (e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage()).replace("\"", "'");
            sendResponse(out, 502, "Bad Gateway", "application/json; charset=utf-8", ("{\"error\":\"" + msg + "\"}").getBytes(StandardCharsets.UTF_8));
        }
    }

    private void handleNativeUpload(BufferedInputStream in, OutputStream out, long contentLength, Map<String, String> q) throws IOException {
        String pcBase = q.get("pc");
        String filename = q.getOrDefault("filename", "yakala3d.zip");
        if (pcBase == null || pcBase.isEmpty()) {
            sendResponse(out, 400, "Bad Request", "application/json; charset=utf-8", "{\"error\":\"PC adresi boş\"}".getBytes(StandardCharsets.UTF_8));
            return;
        }
        // Prevent self-loopback bug when user leaves localhost/127.0.0.1 in the URL field
        if (pcBase.contains("127.0.0.1") || pcBase.toLowerCase(Locale.ROOT).contains("localhost")) {
            sendResponse(out, 400, "Bad Request", "application/json; charset=utf-8",
                    "{\"error\":\"Bu telefonun kendi adresi (127.0.0.1). 'Bul' butonuna bas veya PC IP yaz (ör. https://192.168.1.248:8443)\"}".getBytes(StandardCharsets.UTF_8));
            return;
        }
        File zipFile = saveBodyToCache(in, contentLength, filename);
        uploadZipFileToPc(zipFile, pcBase, out);
    }

    private String guessMime(String path) {
        String p = path.toLowerCase(Locale.ROOT);
        if (p.endsWith(".html")) return "text/html; charset=utf-8";
        if (p.endsWith(".css")) return "text/css; charset=utf-8";
        if (p.endsWith(".js")) return "application/javascript; charset=utf-8";
        if (p.endsWith(".webmanifest") || p.endsWith(".json")) return "application/manifest+json; charset=utf-8";
        if (p.endsWith(".svg")) return "image/svg+xml";
        if (p.endsWith(".png")) return "image/png";
        if (p.endsWith(".jpg") || p.endsWith(".jpeg")) return "image/jpeg";
        return "application/octet-stream";
    }

    private void serveAsset(OutputStream out, String rawPath, boolean headOnly) throws IOException {
        String rel = ("/".equals(rawPath) || rawPath.isEmpty()) ? "index.html" : rawPath.replaceFirst("^/+", "");
        if (rel.contains("..")) {
            sendResponse(out, 403, "Forbidden", "text/plain", "403".getBytes(StandardCharsets.UTF_8));
            return;
        }
        try (InputStream is = assets.open("www/" + rel)) {
            ByteArrayOutputStream buf = new ByteArrayOutputStream();
            byte[] tmp = new byte[16384];
            int r;
            while ((r = is.read(tmp)) > 0) buf.write(tmp, 0, r);
            byte[] body = buf.toByteArray();
            if (headOnly) {
                String hdr = "HTTP/1.1 200 OK\r\nContent-Type: " + guessMime(rel) + "\r\nContent-Length: " + body.length + "\r\nConnection: close\r\n\r\n";
                out.write(hdr.getBytes(StandardCharsets.ISO_8859_1));
                out.flush();
            } else {
                sendResponse(out, 200, "OK", guessMime(rel), body);
            }
        } catch (IOException e) {
            sendResponse(out, 404, "Not Found", "text/plain", "404".getBytes(StandardCharsets.UTF_8));
        }
    }
}
