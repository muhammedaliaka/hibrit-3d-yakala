/* Hibrit 3D Yakala — Mobile Capture App (Photo Clustering + Video + Sensors + Transfer) */
(() => {
  const DB_NAME = 'yakala3d_db_v1';
  const STORE = 'session';

  const state = {
    mode: 'photo', // 'photo' | 'video'
    sceneType: localStorage.getItem('yakala_scene_type') === 'object' ? 'object' : 'space', // 'space' (Mekan) | 'object' (Model/Şişe)
    facing: 'environment',
    stream: null,
    cameraReady: false,
    ghostEnabled: true,
    ringEnabled: false,
    sensorsEnabled: false,
    recording: false,
    mediaRecorder: null,
    recChunks: [],
    recStartTs: 0,
    recTimerId: null,
    // Motion telemetry
    rotSpeed: 0,
    maxRecSpeed: 0,
    whipPanCount: 0,
    lastVibeTs: 0,
    tiltDeg: 0,
    pitchDeg: 0,
    alphaDeg: 0,
    gripMode: 'dikey',
    ringFilled: new Array(12).fill(false),
    domeFilled: [new Array(12).fill(0), new Array(12).fill(0), new Array(12).fill(0)], // 0=empty, 1=weak(amber), 2=strong(green)
    tourEnabled: false,
    prevLiveVision: null,
    startAzimuthDeg: null,
    loopClosed: false,
    referenceScaleM: localStorage.getItem('yakala_ref_scale_m') || '',
    maxWallSpanM: localStorage.getItem('yakala_wall_span_m') || '',
    sceneNote: localStorage.getItem('yakala_scene_note') || '',
    hasMirror: localStorage.getItem('yakala_has_mirror') === '1',
    heritageStrict: localStorage.getItem('yakala_heritage_strict') !== '0',
    // Session data
    clusters: [{ id: 'c1', name: 'Küme 1: Ana Açı', photos: [], health: { level: 'root', label: 'İlk fotoğraf (Kök)' } }],
    activeClusterId: 'c1',
    videos: [],
    nextClusterNum: 2,
    pcUrl: localStorage.getItem('yakala_pc_url') || ''
  };

  // DOM refs
  const $ = id => document.getElementById(id);
  const videoEl = $('cameraVideo');
  const ghostEl = $('ghostOverlay');
  const fallbackEl = $('cameraFallback');
  const captureCanvas = $('captureCanvas');
  const alertBanner = $('alertBanner');
  const sharpChip = $('sharpChip');
  const speedChip = $('speedChip');
  const distChip = $('distChip');
  const overlapChip = $('overlapChip');
  const horizonBar = $('horizonBar');
  const ring360El = $('ring360');
  const recIndicator = $('recIndicator');
  const recTimer = $('recTimer');
  const shotToast = $('shotToast');
  const clusterTabs = $('clusterTabs');
  const clusterHealthText = $('clusterHealthText');
  const totalCountBadge = $('totalCountBadge');
  const lastThumbImg = $('lastThumbImg');
  const lastThumbFallback = $('lastThumbFallback');
  const shutterBtn = $('shutterBtn');
  const pcUrlInput = $('pcUrlInput');
  const videoListMini = $('videoListMini');

  // Build 360° 12×3 Coverage Dome (Tavan / Göz / Zemin)
  const domeGrid = $('domeGrid');
  const domeHint = $('domeHint');
  const DOME_ROWS = ['T', 'G', 'Z'];
  const DOME_NAMES = ['Tavan', 'Göz', 'Zemin'];
  if (domeGrid) {
    for (let r = 0; r < 3; r++) {
      const lbl = document.createElement('div');
      lbl.className = 'dome-row-lbl';
      lbl.textContent = DOME_ROWS[r];
      domeGrid.appendChild(lbl);
      for (let c = 0; c < 12; c++) {
        const d = document.createElement('div');
        d.className = 'ring-dot';
        d.dataset.row = String(r);
        d.dataset.sec = String(c);
        domeGrid.appendChild(d);
      }
    }
  }

  function angDiffDeg(a, b) {
    return Math.abs(((a - b + 540) % 360) - 180);
  }

  function updateDome(azDeg, pitchDeg, rotSpeed, tiltDeg, sharpVal = 60, texVal = 50) {
    if (!domeGrid) return;
    const row = pitchDeg > 18 ? 0 : (pitchDeg < -18 ? 2 : 1);
    const sec = Math.floor((((azDeg % 360) + 360) % 360) / 30);
    domeGrid.querySelectorAll('.ring-dot.cursor').forEach(el => el.classList.remove('cursor'));
    const cur = domeGrid.querySelector(`[data-row="${row}"][data-sec="${sec}"]`);
    if (cur) cur.classList.add('cursor');

    // Quality-weighted fill: 2=strong (green), 1=weak (amber, never downgrades 2->1!)
    const isStrong = rotSpeed < 30 && Math.abs(tiltDeg) < 18 && sharpVal >= 25 && texVal >= 16;
    const isWeak = !isStrong && rotSpeed < 55 && Math.abs(tiltDeg) < 28;
    const prevQ = state.domeFilled[row][sec];
    if (isStrong && prevQ < 2) {
      state.domeFilled[row][sec] = 2;
      if (row === 1) state.ringFilled[sec] = true;
      if (cur) { cur.classList.remove('weak'); cur.classList.add('filled'); }
    } else if (isWeak && prevQ === 0) {
      state.domeFilled[row][sec] = 1;
      if (cur) cur.classList.add('weak');
    }

    let strong = 0, weak = 0, missing = '';
    const rowCounts = [0, 0, 0];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 12; c++) {
        if (state.domeFilled[r][c] === 2) { strong++; rowCounts[r]++; }
        else if (state.domeFilled[r][c] === 1) weak++;
        else if (!missing) missing = `${DOME_NAMES[r]} ${c * 30}° eksik`;
      }
    }
    if (domeHint) {
      const modeLbl = state.sceneType === 'object' ? 'nesne turu' : 'yön bölgesi';
      domeHint.textContent = strong >= 36
        ? `✅ 360° tüm yönler tamam! (36/36 ${modeLbl})`
        : `${strong}/36 ${modeLbl} ✅${weak ? ` • ${weak} zayıf` : ''} • ${missing || 'sarıları tekrar geç'}`;
    }
    // Auto-advance guided room/object tour bar (dynamic shots — NO 36-photo cap!)
    const tb = $('tourBar');
    if (tb && state.tourEnabled) {
      if (state.sceneType === 'object') {
        if (rowCounts[1] < 10) tb.textContent = `1/3 Nesne Göz Hizası (${rowCounts[1]}/12 yön) — etrafında adım adım dön`;
        else if (rowCounts[0] < 8) tb.textContent = `2/3 Nesne Üst Açı +35° (${rowCounts[0]}/12) — üstünü tara`;
        else if (rowCounts[2] < 6) tb.textContent = `3/3 Nesne Alt/Detay Açı (${rowCounts[2]}/12) — taban kenarını al`;
        else tb.textContent = '✅ Model (Nesne) 360° taraması hazır!';
      } else {
        if (rowCounts[1] < 10) tb.textContent = `1/4 Duvar Boyunca Yürü (${rowCounts[1]}/12 yön) — 2 adım yana kay!`;
        else if (rowCounts[0] < 8) tb.textContent = `2/4 Tavan +35° eğ (${rowCounts[0]}/12 yön) — yürüyerek yukarı bak`;
        else if (rowCounts[2] < 8) tb.textContent = `3/4 Zemin -30° eğ (${rowCounts[2]}/12 yön) — yürüyerek aşağı bak`;
        else if (!state.loopClosed && state.recording) tb.textContent = '4/4 Başlangıç köşesine yürü (döngüyü kapat)';
        else tb.textContent = '✅ Mekan turu hazır! Eksik köşe kalmadıysa bitir';
      }
    }
  }

  function resetDomeUI() {
    state.ringFilled.fill(false);
    state.domeFilled = [new Array(12).fill(0), new Array(12).fill(0), new Array(12).fill(0)];
    domeGrid?.querySelectorAll('.ring-dot').forEach(d => d.classList.remove('filled', 'weak', 'cursor'));
    if (domeHint) domeHint.textContent = 'Tavan / Göz / Zemin — yavaşça dön';
  }

  const isNativeApk = navigator.userAgent.includes('Hibrit3DYakalaAPK') || new URLSearchParams(location.search).get('native') === '1';
  const isNativeCam2 = new URLSearchParams(location.search).get('cam2') === '1' || navigator.userAgent.includes('NativeCam2');
  if (isNativeCam2) {
    document.documentElement.classList.add('native-cam2');
  }
  const cam2State = {
    active: false, lens: 'wide', hasUltra: false, hasTele: false, teleZoomRatio: 2.0,
    has4k: false, has4k60: false, has60fps: false, hasHardwareDepth: false, hasOis: false,
    hasRaw: false, hasManualSensor: false, hasLogicalMultiCam: false, hasHwStep: false, hasGyro: false, hasRotVec: false,
    focusCalib: 'uncalibrated', hwLevel: 'UNKNOWN', deviceTier: 'BALANCED', tierLabel: 'Orta Sınıf',
    capScore: 0, unlockedCount: 0, recommendedMode: '1080p', deviceModel: '', androidSdk: 0,
    ramGb: 0, cpuCores: 0, jpegQuality: 94, imuDiv: 4, maxSensorMp: 0,
    quality: '1080p', codec: 'H264', bitrateMbps: 16, locked: false, fps: 0, photoW: 0, photoH: 0,
    focalMm: 0, fxPx: 0, azimuthDeg: 0, imuSamples: 0
  };
  let tierToastShown = false;

  function tierMeta(tier) {
    if (tier === 'ULTRA') return { icon: '💎', label: 'Amiral Gemisi', cls: 'tier-ultra' };
    if (tier === 'PRO') return { icon: '🚀', label: 'Üst Sınıf', cls: 'tier-pro' };
    if (tier === 'BALANCED') return { icon: '⚡', label: 'Orta Sınıf', cls: 'tier-balanced' };
    return { icon: '🪶', label: 'Ekonomik', cls: 'tier-lite' };
  }

  function escHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function getActiveDeviceProfile() {
    if (isNativeCam2 && cam2State.capScore > 0) return cam2State;
    // Honest web-browser capability probe (works even before installing APK!)
    const cores = navigator.hardwareConcurrency || 4;
    const ram = navigator.deviceMemory || 4;
    const track = state.stream?.getVideoTracks?.()[0];
    const caps = track?.getCapabilities?.() || {};
    const has4k = Boolean((caps.width?.max || 0) >= 3840);
    const has60 = Boolean((caps.frameRate?.max || 0) >= 58);
    const hasZoom = Boolean(caps.zoom && caps.zoom.max > caps.zoom.min);
    const hasFocus = Boolean(caps.focusMode?.includes?.('manual') || caps.focusDistance);
    const hasGyro = typeof DeviceMotionEvent !== 'undefined';
    const score = Math.min(100,
      (ram >= 8 ? 11 : ram >= 6 ? 8 : ram >= 4 ? 5 : 2) +
      (cores >= 8 ? 10 : cores >= 6 ? 7 : 4) +
      (has4k ? 11 : has60 ? 7 : 4) +
      (hasZoom ? 6 : 0) + (hasFocus ? 4 : 0) + (hasGyro ? 4 : 0) + 5);
    const tier = score >= 78 ? 'ULTRA' : score >= 58 ? 'PRO' : score >= 36 ? 'BALANCED' : 'LITE';
    const tm = tierMeta(tier);
    return {
      native: false,
      deviceTier: tier, tierLabel: tm.label, capScore: score,
      deviceModel: 'Web Tarayıcı Modu',
      ramGb: ram, cpuCores: cores, hwLevel: 'WEB',
      has4k, has4k60: false, has60fps: has60,
      hasUltra: false, hasTele: hasZoom, teleZoomRatio: 2.0,
      hasHardwareDepth: false, hasOis: false, hasRaw: false, hasManualSensor: hasFocus,
      hasHwStep: false, hasGyro, focusCalib: hasFocus ? 'approx' : 'uncalibrated',
      recommendedMode: has4k ? '4k' : (has60 ? '1080p60' : '1080p'),
      quality: '1080p', codec: 'VP9/MP4', bitrateMbps: 6, jpegQuality: 92, imuDiv: 0, maxSensorMp: 0,
      unlockedCount: [has4k, has60, hasZoom, hasFocus, hasGyro].filter(Boolean).length
    };
  }

  function updateDeviceTierPill(profile) {
    const btn = $('deviceTierBtn');
    if (!btn) return;
    const tm = tierMeta(profile.deviceTier);
    const perks = [];
    if (profile.hasHardwareDepth) perks.push('ToF');
    if (profile.has4k60) perks.push('4K60');
    else if (profile.has4k) perks.push('4K');
    else if (profile.has60fps) perks.push('60fps');
    if (profile.hasOis) perks.push('OIS');
    const txt = `${tm.icon} ${tm.label} ${profile.capScore}` + (perks.length ? ` • ${perks.slice(0, 2).join('•')}` : '');
    if (btn.textContent !== txt) btn.textContent = txt;
    const cls = `hud-chip tier-pill ${tm.cls}`;
    if (btn.className !== cls) btn.className = cls;

    if (!tierToastShown && profile.capScore > 0 && (!isNativeCam2 || profile.native)) {
      tierToastShown = true;
      const hi = [];
      if (profile.hasHardwareDepth) hi.push('ToF DEPTH16');
      if (profile.has4k60) hi.push('4K60 70M');
      else if (profile.has4k) hi.push(`4K ${profile.deviceTier === 'ULTRA' ? '60M' : profile.deviceTier === 'PRO' ? '40M' : '30M'}`);
      if (profile.hasUltra) hi.push('0.6x');
      if (profile.hasTele) hi.push(`${profile.teleZoomRatio || 2}x Tele`);
      if (profile.hasOis) hi.push('OIS');
      if (profile.hasRaw) hi.push('RAW');
      showToast(`${tm.icon} ${tm.label} (${profile.capScore}/100): ${hi.length ? hi.join(' • ') + ' açıldı!' : 'Güvenli 1080p profili aktif'}`, 3800);
    }
  }

  function renderDeviceModal() {
    const body = $('deviceModalBody');
    if (!body) return;
    const p = getActiveDeviceProfile();
    const tm = tierMeta(p.deviceTier);
    const recText = p.recommendedMode === '4k60' ? '4K 60 FPS HEVC (70 Mbps)'
      : p.recommendedMode === '4k' ? `4K 30 FPS HEVC (${p.deviceTier === 'ULTRA' ? 60 : p.deviceTier === 'PRO' ? 40 : 30} Mbps)`
      : p.recommendedMode === '1080p60' ? `1080p 60 FPS (${p.deviceTier === 'ULTRA' ? 36 : p.deviceTier === 'PRO' ? 28 : 22} Mbps)`
      : `1080p 30 FPS H.264 (${p.deviceTier === 'BALANCED' ? 16 : 12} Mbps)`;

    const feats = [
      { on: p.hasHardwareDepth, name: 'ToF / LiDAR (DEPTH16)', ok: 'Canlı lazer derinlik & metre CSV', off: 'Bu cihazda yok — AF/Colab Depth V2 kullanılır' },
      { on: p.has4k60, name: '4K 60 FPS HEVC', ok: 'Akıcı sinematik keskin kayıt (70M)', off: 'Desteklenmiyor — 4K30/1080p güvenli mod' },
      { on: p.has4k, name: '4K 30 FPS HEVC', ok: p.deviceTier === 'ULTRA' ? 'Açık — 60 Mbps yüksek detay' : 'Açık — 30-40 Mbps HEVC', off: 'Yok — 1080p H.264 kullanılıyor' },
      { on: p.has60fps, name: '1080p 60 FPS', ok: 'Hızlı yürüyüşte hareket bulanıklığı azalır', off: 'Yok — sabit 30 FPS kilitli' },
      { on: p.hasUltra, name: '0.6x Ultra-Geniş', ok: 'Dar odada tüm duvarları tek karede alır', off: 'Yok — ana 1x lens kullanılıyor' },
      { on: p.hasTele, name: `Telefoto (${p.teleZoomRatio || 2}x)`, ok: 'Uzak detay & tablo için optik yakınlaşma', off: 'Bu cihazda ayrı tele lens yok' },
      { on: p.hasOis, name: 'Optik Sabitleme (OIS)', ok: 'Fotoğrafta el titremesini sıfırlar', off: 'Yok — akıllı net deklanşör devrede' },
      { on: p.focusCalib === 'calibrated' || p.focusCalib === 'approx', name: 'Kalibreli AF Mesafe', ok: `Canlı metre ölçümü (${p.focusCalib})`, off: 'Kalibresiz — sahte mesafe gösterilmez' },
      { on: p.hasManualSensor, name: 'Manuel ISP / Sensör', ok: 'Sabit ISO/odak kilidi tam destekli', off: 'Otomatik AE/AWB kilidi kullanılıyor' },
      { on: p.hasRaw, name: 'RAW / DNG Sensör', ok: 'Sensörde ham veri mevcut (pro rozet)', off: 'Standart yüksek kalite JPEG aktif' },
      { on: p.hasHwStep, name: 'Donanım Adım Sayacı', ok: 'Paralaks koçunda hassas yürüyüş ölçümü', off: 'İvmeölçer EMA adım filtresi devrede' },
      { on: p.hasGyro, name: 'Jiroskop & Pusula', ok: p.native ? `${Math.round(400 / Math.max(1, p.imuDiv || 2))} Hz IMU CSV kaydı` : 'Tarayıcı sensör izleme', off: 'Hareket sensörü algılanamadı' }
    ];

    const unlockedReal = feats.filter(f => f.on).length;
    const imuHzLbl = p.native ? `${Math.round(400 / Math.max(1, p.imuDiv || 2))} Hz` : 'Web';
    body.innerHTML = `
      <div class="device-hero ${tm.cls}">
        <div class="device-hero-top">
          <div>
            <div class="device-tier-name">${tm.icon} ${tm.label}</div>
            <div class="device-model">${escHtml(p.deviceModel || 'Bilinmeyen Cihaz')} • ${p.ramGb ? p.ramGb.toFixed(1) + ' GB RAM' : '?'} • ${p.cpuCores || '?'} çekirdek • ${escHtml(p.hwLevel || '')}${p.maxSensorMp ? ' • ' + Math.round(p.maxSensorMp) + 'MP sensör' : ''}</div>
          </div>
          <div class="device-score-big">${p.capScore}<span style="font-size:12px;color:#94a3b8;">/100</span></div>
        </div>
        <div class="score-track"><div class="score-fill" style="width:${Math.max(4, p.capScore)}%;"></div></div>
        <div class="transfer-status">${unlockedReal}/12 donanım özelliği açık • ${isNativeCam2 ? 'Gerçek Camera2 donanım ölçümü' : 'Tam donanım kilidi & yüksek bitrate için Android APK önerilir.'}</div>
      </div>

      <div class="profile-strip">
        <div class="prof-box"><div class="prof-val">${p.bitrateMbps || 16} Mbps</div><div class="prof-lbl">Aktif Bitrate</div></div>
        <div class="prof-box"><div class="prof-val">JPEG ${p.jpegQuality || 94}</div><div class="prof-lbl">Foto Kalitesi</div></div>
        <div class="prof-box"><div class="prof-val">${imuHzLbl}</div><div class="prof-lbl">IMU Kaydı</div></div>
      </div>

      ${isNativeCam2 ? `<button type="button" class="btn-primary" id="applyRecQualityBtn">⚡ Önerilen Kaliteyi Uygula: ${recText}</button>` : ''}

      <div class="feat-grid">
        ${feats.map(f => `
          <div class="feat-card ${f.on ? 'on' : 'off'}">
            <div class="feat-head"><span>${f.name}</span><span class="feat-status">${f.on ? '✅ AÇIK' : '🔒 YOK'}</span></div>
            <div class="feat-desc">${escHtml(f.on ? f.ok : f.off)}</div>
          </div>
        `).join('')}
      </div>
    `;
    const ab = $('applyRecQualityBtn');
    if (ab) {
      ab.onclick = async () => {
        const mode = p.recommendedMode || '1080p';
        const r = await fetch(`/__cam/quality?mode=${mode}`, { method: 'POST' });
        const st = await r.json();
        if (st.error) showToast(`⚠️ ${st.error}`);
        else {
          Object.assign(cam2State, st);
          updateDeviceTierPill(cam2State);
          renderDeviceModal();
          showToast(`⚡ ${recText} uygulandı!`, 2400);
        }
      };
    }
  }

  const isLoopbackHost = ['localhost', '127.0.0.1'].includes(location.hostname);
  const cleanSavedUrl = (u) => (!u || u.includes('127.0.0.1') || u.includes('localhost')) ? '' : u;
  pcUrlInput.value = cleanSavedUrl(state.pcUrl) || (!isNativeApk && location.protocol.startsWith('http') && !isLoopbackHost ? location.origin : '');

  // IndexedDB lightweight persistence (stores blobs safely on phone)
  function openDB() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function saveSession() {
    try {
      const db = await openDB();
      const tx = db.transaction(STORE, 'readwrite');
      const cleanClusters = state.clusters.map(c => ({
        ...c,
        photos: c.photos.map(({ url, ...rest }) => rest)
      }));
      const cleanVideos = state.videos.map(({ url, ...rest }) => rest);
      tx.objectStore(STORE).put({ clusters: cleanClusters, activeClusterId: state.activeClusterId, nextClusterNum: state.nextClusterNum, videos: cleanVideos }, 'current');
      tx.oncomplete = () => db.close();
      tx.onerror = () => db.close();
      tx.onabort = () => db.close();
    } catch (e) {
      console.warn('Kayıt uyarısı:', e);
    }
  }

  async function loadSession() {
    try {
      const db = await openDB();
      const data = await new Promise((res, rej) => {
        const tx = db.transaction(STORE, 'readonly');
        const req = tx.objectStore(STORE).get('current');
        req.onsuccess = () => res(req.result);
        req.onerror = () => rej(req.error);
      });
      if (!data || !data.clusters?.length) return;
      state.clusters = data.clusters.map(c => ({
        ...c,
        photos: c.photos.map(p => ({
          ...p,
          url: p.nativeFile ? `/__cam/media/${p.nativeFile}` : (p.blob ? URL.createObjectURL(p.blob) : '')
        }))
      }));
      state.videos = (data.videos || []).map(v => ({
        ...v,
        url: v.nativeFile ? `/__cam/media/${v.nativeFile}` : (v.blob ? URL.createObjectURL(v.blob) : '')
      }));
      state.activeClusterId = data.activeClusterId || state.clusters[0].id;
      state.nextClusterNum = data.nextClusterNum || (state.clusters.length + 1);
    } catch (e) {
      console.warn('Oturum okuma uyarısı:', e);
    }
  }

  function getActiveCluster() {
    return state.clusters.find(c => c.id === state.activeClusterId) || state.clusters[0];
  }

  function showToast(msg, ms = 2200) {
    shotToast.textContent = msg;
    shotToast.classList.remove('hidden');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => shotToast.classList.add('hidden'), ms);
  }

  function setAlert(msg, level = 'warn') {
    if (!msg) {
      alertBanner.classList.add('hidden');
      return;
    }
    alertBanner.className = `alert-banner ${level}`;
    alertBanner.textContent = msg;
  }

  // Camera startup
  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      showToast('Bu tarayıcı kamerayı HTTPS olmadan açmaz — Galeriden ekleyebilirsin.', 3800);
      return;
    }
    try {
      if (state.stream) state.stream.getTracks().forEach(t => t.stop());
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: state.facing },
          width: { ideal: 1920 },
          height: { ideal: 1080 }
        },
        audio: false
      });
      state.stream = stream;
      state.cameraReady = true;
      videoEl.srcObject = stream;
      fallbackEl.classList.add('hidden');
      await enableSensors();
      startLiveLoop();
      updateDeviceTierPill(getActiveDeviceProfile());
    } catch (err) {
      console.warn('Kamera hatası:', err);
      showToast('Kamera izni verilmedi veya cihazda kamera yok.', 3200);
    }
  }

  // Motion & Orientation sensors (detect whip-pan, tilt, grip!)
  async function enableSensors() {
    try {
      if (typeof DeviceMotionEvent?.requestPermission === 'function') {
        await DeviceMotionEvent.requestPermission();
      }
      if (typeof DeviceOrientationEvent?.requestPermission === 'function') {
        await DeviceOrientationEvent.requestPermission();
      }
    } catch (_) {}

    if (state.sensorsEnabled) return;
    state.sensorsEnabled = true;
    $('sensorPermBtn').classList.add('active');
    $('sensorBtnLbl').textContent = 'Açık';

    window.addEventListener('devicemotion', e => {
      const rr = e.rotationRate;
      if (!rr) return;
      const spd = Math.hypot(rr.alpha || 0, rr.beta || 0, rr.gamma || 0);
      state.rotSpeed = state.rotSpeed * 0.6 + spd * 0.4;
      if (state.recording && state.rotSpeed > state.maxRecSpeed) {
        state.maxRecSpeed = state.rotSpeed;
      }
      speedChip.textContent = `Hız: ${Math.round(state.rotSpeed)}°/s`;
      speedChip.className = 'hud-chip ' + (state.rotSpeed > 70 ? 'danger' : state.rotSpeed > 35 ? 'warn' : 'good');

      if (state.rotSpeed > 70) {
        setAlert('⛔ ÇOK HIZLI ÇEVİRİYORSUN! Dur ve daha yavaş dön (kayma riski)', 'danger');
      } else if (state.rotSpeed > 35) {
        setAlert('⚠️ Biraz yavaşla — sabit tutarsan 3D model çok daha keskin çıkar', 'warn');
      }
    });

    window.addEventListener('deviceorientation', e => {
      if (e.gamma == null || e.beta == null) return;
      state.pitchDeg = Math.round(e.beta);
      state.tiltDeg = Math.round(e.gamma);
      state.alphaDeg = Math.round(e.alpha || 0);

      // Estimate portrait vs landscape grip
      state.gripMode = Math.abs(e.gamma) > 55 && Math.abs(e.beta) < 40 ? 'yatay' : 'dikey';
      const roll = state.gripMode === 'dikey' ? e.gamma : (e.beta - 90);
      const clamped = Math.max(-35, Math.min(35, roll));
      horizonBar.style.transform = `rotate(${-clamped}deg)`;

      const absR = Math.abs(roll);
      horizonBar.className = 'horizon-bar ' + (absR > 22 ? 'danger' : absR > 10 ? 'warn' : '');
      if (state.rotSpeed <= 35) {
        if (absR > 22) setAlert(`⚠️ Telefon eğik (${Math.round(absR)}°) — çizgiye göre düz tut`, 'warn');
        else setAlert('', 'good');
      }

      if (state.ringEnabled && state.alphaDeg >= 0) {
        updateDome(state.alphaDeg, state.pitchDeg - 90, state.rotSpeed, absR, state.prevLiveVision?.sharpness || 60, state.prevLiveVision?.textureScore || 50);
      }
      if (state.recording && state.startAzimuthDeg != null && !state.loopClosed) {
        const elapsedSec = (Date.now() - state.recStartTs) / 1000;
        if (elapsedSec >= 12 && angDiffDeg(state.alphaDeg, state.startAzimuthDeg) < 18) {
          state.loopClosed = true;
          navigator.vibrate?.([40, 40, 40]);
          showToast('✅ Döngü kapandı! Kaydı güvenle bitirebilirsin', 3500);
        }
      }
    });
  }

  // Live viewfinder sharpness + cluster overlap check (~2.5 Hz)
  let liveLoopStarted = false;
  function startLiveLoop() {
    if (liveLoopStarted) return;
    liveLoopStarted = true;
    setInterval(() => {
      if (document.hidden || !state.cameraReady || videoEl.readyState < 2) return;
      const v = window.VisionAnalyzer.analyzeFrame(videoEl);
      sharpChip.textContent = `Netlik: ${v.sharpness}`;
      sharpChip.className = 'hud-chip ' + (v.sharpness < 35 ? 'danger' : v.sharpness < 65 ? 'warn' : 'good');

      if (state.mode === 'photo') {
        const active = getActiveCluster();
        const others = state.clusters.filter(c => c.id !== active.id);
        const h = window.VisionAnalyzer.assessClusterCompatibility(v, active.photos, others);
        overlapChip.textContent = active.photos.length
          ? `Bağıntı: %${Math.round(h.bestIntra * 100)}`
          : (h.bestBridge ? `Köprü: %${Math.round(h.bestBridge.score * 100)}` : 'İlk Kare');
        overlapChip.className = 'hud-chip ' + (h.level === 'good' || h.level === 'root' ? 'good' : h.level === 'warn' ? 'warn' : 'danger');
      } else {
        overlapChip.textContent = v.textureScore < 20 ? '⚠️ Düz duvar!' : `Doku: ${v.textureScore}`;
        overlapChip.className = 'hud-chip ' + (v.textureScore < 20 ? 'warn' : 'good');
      }

      if (state.rotSpeed <= 35 && Math.abs(state.tiltDeg) <= 22) {
        if (v.fingerAlert) setAlert('✋ Parmağın alt kenarda (0.6x) — biraz aşağı çek!', 'danger');
        else if (v.motionBlur) setAlert('💨 Yönlü hareket bulanıklığı! Yürüme/dönme hızını yavaşlat', 'danger');
        else if (v.exposureLabel === 'dark') setAlert('💡 Ortam çok karanlık — biraz daha ışığa dön', 'warn');
        else if (v.worstQuad && v.worstQuad.dark) setAlert(`🌑 ${v.worstQuad.name} köşesi çok karanlık — ışığı aç veya açı değiştir`, 'warn');
        else if (v.exposureLabel === 'bright') setAlert('☀️ Aşırı parlama — pencereden hafif açı değiştir', 'warn');
        else if (v.textureScore < 18) setAlert('🧱 Düz/boş duvar! Köşe, tablo veya eşya da kadraja girsin', 'warn');
      }
      if (state.prevLiveVision && state.mode === 'video' && state.recording) {
        const px = window.VisionAnalyzer.estimateParallaxHint(state.prevLiveVision, v);
        if (!px.ok && px.mode === 'too_fast') setAlert('⛔ Görüntü çok hızlı kayıyor — yavaşla!', 'danger');
      }
      state.prevLiveVision = v;
    }, 420);
  }

  // Add photo blob to active cluster & run full compatibility check
  function registerPhotoBlob(blob, vision, source = 'camera') {
    const active = getActiveCluster();
    const others = state.clusters.filter(c => c.id !== active.id);
    const health = window.VisionAnalyzer.assessClusterCompatibility(vision, active.photos, others);

    const warnings = [];
    if (vision.sharpness < 35) warnings.push('bulanık');
    if (vision.motionBlur) warnings.push('hareket_bulanikligi');
    if (state.rotSpeed > 45) warnings.push('hızlı_dönüş');
    if (health.level === 'danger') warnings.push('kopuk_küme');
    if (vision.textureScore < 18) warnings.push('düz_duvar');

    const url = URL.createObjectURL(blob);
    active.nextPhotoSeq = Math.max(active.nextPhotoSeq || 0, active.photos.length) + 1;
    const photo = {
      id: `p_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      name: `img_${String(active.nextPhotoSeq).padStart(4, '0')}.jpg`,
      ts: new Date().toISOString(),
      source,
      blob,
      url,
      vision,
      telemetry: {
        rotSpeedDegS: Math.round(state.rotSpeed),
        pitchDeg: state.pitchDeg,
        tiltDeg: state.tiltDeg,
        alphaDeg: state.alphaDeg,
        grip: state.gripMode
      },
      health,
      warnings
    };
    active.photos.push(photo);
    active.health = health;
    if (state.alphaDeg >= 0 && state.ringEnabled) {
      const sec = Math.floor((state.alphaDeg % 360) / 30);
      state.ringFilled[sec] = true;
      ring360El.querySelector(`[data-row="1"][data-sec="${sec}"]`)?.classList.add('filled');
    }

    if (warnings.includes('bulanık')) {
      showToast('⚠️ Bulanık kare kaydedildi — bir kez daha sabit çek!', 3200);
    } else if (health.level === 'danger') {
      showToast('⚠️ Küme bağıntısı kopuk! Ortak açıdan 1 köprü çek', 3500);
    } else {
      showToast(`✅ Kaydedildi (${active.photos.length}) • ${health.label}`, 2200);
    }

    saveSession();
    renderUI();
  }

  async function startNativeCam2Loop() {
    $('lensToggleBtn').classList.remove('hidden');
    $('lockToggleBtn').classList.remove('hidden');
    $('sensorPermBtn').classList.add('active');
    $('sensorBtnLbl').textContent = '400Hz';
    state.cameraReady = true;
    state.sensorsEnabled = true;

    const setTxt = (el, v) => { if (el && el.textContent !== v) el.textContent = v; };
    const setCls = (el, v) => { if (el && el.className !== v) el.className = v; };

    // Non-overlapping adaptive poll: dirty-checked DOM updates prevent Chromium style/layout thrash!
    const tick = async () => {
      if (document.hidden) { setTimeout(tick, 600); return; }
      try {
        const r = await fetch('/__cam/status', { cache: 'no-store' });
        if (r.ok) {
          const st = await r.json();
          Object.assign(cam2State, st);
          state.rotSpeed = st.gyroDegS || 0;
          state.tiltDeg = Math.round(st.tiltDeg || 0);
          state.pitchDeg = Math.round(st.pitchDeg || 0);
          state.alphaDeg = Math.round(st.azimuthDeg || 0);
          if (state.recording && state.rotSpeed > state.maxRecSpeed) state.maxRecSpeed = state.rotSpeed;
          if (state.recording && state.rotSpeed > 70 && Date.now() - state.lastVibeTs > 1200) {
            state.whipPanCount++;
            state.lastVibeTs = Date.now();
            navigator.vibrate?.(60);
          }

          if (state.ringEnabled || state.recording || state.tourEnabled) {
            // Native pitchDeg is positive when facing floor (+Z up); negate so ceiling -> row 0, floor -> row 2!
            updateDome(st.azimuthDeg || 0, -(st.pitchDeg || 0), state.rotSpeed, st.tiltDeg || 0, st.sharpness || 40, 50);
          }

          // Anti-spin parallax coach using REAL elapsed dt (fixes 0.25s vs 0.38s poll undercount!)
          const nowSpinMs = Date.now();
          const dtSec = state.lastSpinTickTs ? Math.min(1.5, Math.max(0.05, (nowSpinMs - state.lastSpinTickTs) / 1000)) : 0.38;
          state.lastSpinTickTs = nowSpinMs;
          if (state.recording) {
            state.recSpinDeg = (state.recSpinDeg || 0) + (state.rotSpeed || 0) * dtSec;
            if (state.recSpinDeg > 90 && (st.walkSteps || 0) < 2 && nowSpinMs - (state.lastWalkWarnTs || 0) > 6500) {
              state.lastWalkWarnTs = nowSpinMs;
              setAlert('🚶 Yerinde dönme! Duvarlar havada kalmasın diye 2 adım yana yürü', 'warn');
            }
          } else {
            state.recSpinDeg = 0;
          }
          // Honest low-light ISO warning (0.6x has no OIS -> high ISO smears frames!)
          if ((st.iso || 0) >= 6400 && !st.recording && nowSpinMs - (state.lastIsoWarnTs || 0) > 9000) {
            state.lastIsoWarnTs = nowSpinMs;
            setAlert(`💡 Ortam loş (ISO ${st.iso}) — daha net 3D için ışıkları aç!`, 'warn');
          }

          let loopJustClosed = false;
          if (state.recording && state.startAzimuthDeg != null) {
            const recElapsed = (Date.now() - state.recStartTs) / 1000;
            if (!state.loopClosed && recElapsed >= 12 && angDiffDeg(st.azimuthDeg || 0, state.startAzimuthDeg) < 18) {
              state.loopClosed = true;
              loopJustClosed = true;
              navigator.vibrate?.([40, 40, 40]);
              showToast('✅ Döngü kapandı! Kaydı güvenle bitirebilirsin', 3600);
            }
          }

          const qBtn = $('qualityToggleBtn');
          if (qBtn) {
            qBtn.classList.toggle('hidden', !st.has4k && !st.has60fps);
            const qLblShort = st.quality === '4k60' ? '4K60' : (st.quality === '4k' ? '4K' : (st.quality === '1080p60' ? '60' : 'HD'));
            setTxt(qBtn, qLblShort);
            qBtn.classList.toggle('active', st.quality !== '1080p');
          }

          updateDeviceTierPill(cam2State);
          setTxt($('sensorBtnLbl'), `${Math.round(400 / Math.max(1, st.imuDiv || 2))}Hz`);
          const lensLbl = st.lens === 'ultra' ? '0.6x' : (st.lens === 'tele' ? `${st.teleZoomRatio || 2}x` : (st.lens === 'front' ? 'Ön' : '1x'));
          const mp = st.photoW && st.photoH ? `${((st.photoW * st.photoH) / 1e6).toFixed(1)}MP` : '';
          const qLbl = st.quality === '4k60' ? `4K60 ${st.bitrateMbps || 70}M`
            : (st.quality === '4k' ? `4K ${st.bitrateMbps || 40}M`
            : (st.quality === '1080p60' ? `60fps ${st.bitrateMbps || 28}M` : `${st.bitrateMbps || 20}M MP4`));
          setTxt($('camModeChip'), `${lensLbl} • ${st.recording ? `${qLbl} (${st.imuSamples || 0} IMU)` : `${mp} • ${qLbl}`} ${st.locked ? '🔒' : ''}`);
          setCls($('camModeChip'), 'hud-chip ' + (st.locked ? 'good' : 'warn'));
          setTxt($('lensToggleBtn'), lensLbl);
          $('lensToggleBtn').classList.toggle('active', st.lens === 'ultra' || st.lens === 'tele');
          $('fingerGuard')?.classList.toggle('hidden', st.lens !== 'ultra');
          setTxt($('lockToggleBtn'), st.locked ? '🔒' : '🔓');
          $('lockToggleBtn').classList.toggle('active', Boolean(st.locked));

          setTxt(speedChip, `Hız: ${Math.round(state.rotSpeed)}°/s`);
          setCls(speedChip, 'hud-chip ' + (state.rotSpeed > 70 ? 'danger' : state.rotSpeed > 35 ? 'warn' : 'good'));
          const realFps = st.camFps || st.fps || 0;
          const thTag = (st.thermalStatus || 0) >= 2 ? ' 🔥' : '';
          setTxt(sharpChip, `Netlik: ${st.sharpness || '—'} | ${realFps}fps${thTag}`);
          setCls(sharpChip, 'hud-chip ' + ((st.thermalStatus || 0) >= 3 || realFps < 22 ? 'danger' : realFps < 28 ? 'warn' : 'good'));

          // Real ToF/DEPTH16 first; calibrated/approx AF optical meter fallback; honest '—' on uncalibrated lenses!
          const tofM = Number(st.tofDistanceM || 0);
          const afOk = st.focusCalib === 'calibrated' || st.focusCalib === 'approx';
          const afM = afOk ? Number(st.estDistanceM || 0) : 0;
          const dM = tofM > 0.05 ? tofM : afM;
          if (distChip) {
            if (dM > 0.05 && dM < 19.5) {
              const srcTag = tofM > 0.05 ? 'ToF' : 'AF';
              setTxt(distChip, `Mesafe(${srcTag}): ~${dM.toFixed(1)}m`);
              setCls(distChip, 'hud-chip ' + (dM < 0.70 ? 'danger' : dM < 1.15 ? 'warn' : 'good'));
            } else {
              setTxt(distChip, st.hasHardwareDepth ? 'Mesafe(ToF): —' : 'Mesafe: AF Yok');
              setCls(distChip, 'hud-chip');
            }
          }

          const clamped = Math.max(-35, Math.min(35, st.tiltDeg || 0));
          const rotTf = `rotate(${-clamped}deg)`;
          if (horizonBar.style.transform !== rotTf) horizonBar.style.transform = rotTf;
          const absR = Math.abs(st.tiltDeg || 0);
          setCls(horizonBar, 'horizon-bar ' + (absR > 22 ? 'danger' : absR > 10 ? 'warn' : ''));

          const expMs = Number(st.exposureMs || 0);
          if (state.rotSpeed > 70) setAlert('⛔ ÇOK HIZLI ÇEVİRİYORSUN! Dur ve daha yavaş dön', 'danger');
          else if ((st.thermalStatus || 0) >= 3) setAlert('🔥 Telefon çok ısındı — FPS düşmemesi için kısa mola ver', 'danger');
          else if (dM > 0.05 && dM < 0.65) setAlert(`🧱 Duvar/engel çok yakın (~${dM.toFixed(2)} m) — 1 adım geri git!`, 'warn');
          else if (expMs > 36 && !st.locked) setAlert(`💡 Karanlık (${expMs.toFixed(0)} ms pozlama) — ışığı aç, FPS korunur!`, 'warn');
          else if (state.rotSpeed > 35) setAlert('⚠️ Biraz yavaşla — sabit tutarsan 3D çok keskin çıkar', 'warn');
          else if (absR > 22) setAlert(`⚠️ Telefon eğik (${Math.round(absR)}°) — çizgiye göre düz tut`, 'warn');
          else if (state.loopClosed && state.recording) setAlert('✅ Döngü kapandı! Kaydı güvenle bitirebilirsin', 'good');
          else if (st.lastError) setAlert(`⚠️ ${st.lastError}`, 'warn');
          else if (!loopJustClosed) setAlert('', 'good');
        }
      } catch (_) {}
      setTimeout(tick, state.recording ? 380 : 500);
    };
    tick();
  }

  async function takePhoto() {
    if (isNativeCam2) {
      try {
        showToast('📸 Net an bekleniyor & çekiliyor...', 1200);
        const r = await fetch('/__cam/photo?smart=1', { method: 'POST' });
        const d = await r.json();
        if (!d.ok) { showToast(`⚠️ ${d.error || 'Çekim hatası'}`, 3000); return; }
        const active = getActiveCluster();
        const others = state.clusters.filter(c => c.id !== active.id);
        const url = d.url;
        // Run REAL VisionAnalyzer overlap, bridge & blank-wall check on captured native JPEG!
        let vision = { sharpness: d.sharpness, meanLuma: d.meanLuma, textureScore: 70, exposureLabel: d.meanLuma < 35 ? 'dark' : d.meanLuma > 220 ? 'bright' : 'ok' };
        let health = { level: 'good', label: `PRO ${d.width}×${d.height} • f=${d.focalMm.toFixed(2)}mm ${d.locked ? '🔒' : ''}` };
        try {
          const im = new Image();
          await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = url; });
          const va = window.VisionAnalyzer.analyzeFrame(im);
          im.onload = null; im.onerror = null; im.src = '';
          vision = { ...va, sharpness: d.sharpness || va.sharpness, meanLuma: d.meanLuma || va.meanLuma };
          const ch = window.VisionAnalyzer.assessClusterCompatibility(vision, active.photos, others);
          health = { ...ch, label: `${ch.label} • f=${d.focalMm.toFixed(2)}mm ${d.locked ? '🔒' : ''}` };
        } catch (_) {}

        const warnings = [];
        if ((d.sharpness || 0) < 30) warnings.push('bulanık');
        if (vision.motionBlur) warnings.push('hareket_bulanikligi');
        if ((d.gyroDegS || 0) > 45) warnings.push('hızlı_dönüş');
        if (health.level === 'danger') warnings.push('kopuk_küme');
        if (vision.textureScore < 18) warnings.push('düz_duvar');
        const photo = {
          id: `p_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          name: d.filename,
          nativeFile: d.filename,
          ts: new Date().toISOString(),
          source: 'camera2',
          url,
          vision,
          intrinsics: { width: d.width, height: d.height, focalMm: d.focalMm, fxPx: d.fxPx, fyPx: d.fyPx, sensorW: d.sensorW, sensorH: d.sensorH, lens: d.lens, locked: d.locked, focusDistance: d.focusDistance, iso: d.iso, exposureNs: d.exposureNs },
          telemetry: { rotSpeedDegS: Math.round(d.gyroDegS || 0), pitchDeg: Math.round(d.pitchDeg || 0), tiltDeg: Math.round(d.tiltDeg || 0), alphaDeg: state.alphaDeg, grip: state.gripMode },
          health,
          warnings
        };
        active.photos.push(photo);
        active.health = health;
        saveSession();
        renderUI();
        if (warnings.includes('kopuk_küme')) showToast('⚠️ Küme kopuk! Ortak açıdan 1 köprü çek', 3400);
        else if (warnings.includes('bulanık')) showToast('⚠️ Bulanık kare — sabit tutup tekrar çek!', 3200);
        else if (vision.worstQuad && vision.worstQuad.dark) showToast(`🌑 Kaydedildi — ama ${vision.worstQuad.name} köşesi karanlık, ek açı çek!`, 3200);
        else showToast(`✅ ${d.width}×${d.height} • ${health.label}`, 2400);
      } catch (err) {
        showToast(`❌ Hata: ${err.message}`, 3000);
      }
      return;
    }
    if (!state.cameraReady || videoEl.readyState < 2) {
      fallbackEl.classList.remove('hidden');
      showToast('Önce kamerayı başlat veya galeriden fotoğraf seç.');
      return;
    }
    const vw = videoEl.videoWidth || 1280;
    const vh = videoEl.videoHeight || 720;
    captureCanvas.width = vw;
    captureCanvas.height = vh;
    const cctx = captureCanvas.getContext('2d');
    cctx.drawImage(videoEl, 0, 0, vw, vh);
    const vision = window.VisionAnalyzer.analyzeFrame(captureCanvas);
    const blob = await new Promise(res => captureCanvas.toBlob(res, 'image/jpeg', 0.92));
    registerPhotoBlob(blob, vision, 'camera');
  }

  // Video recording (Hardware H.264 1080p 30FPS 20Mbps in Native Camera2 APK!)
  async function toggleVideoRecord() {
    if (isNativeCam2) {
      if (state.recording) {
        clearInterval(state.recTimerId);
        state.recording = false;
        shutterBtn.classList.remove('recording');
        recIndicator.classList.add('hidden');
        try {
          const r = await fetch('/__cam/video/stop', { method: 'POST' });
          const d = await r.json();
          if (!d.ok) { showToast(`⚠️ ${d.error}`, 3000); return; }
          state.videos.push({
            id: `v_${Date.now()}`,
            name: d.filename,
            nativeFile: d.filename,
            imuFile: d.imuFile || undefined,
            imuSamples: d.imuSamples || 0,
            codec: d.codec || 'H264',
            ts: new Date().toISOString(),
            durationSec: d.durationSec,
            bytes: d.bytes,
            width: d.width,
            height: d.height,
            fps: d.fps,
            bitrateMbps: d.bitrateMbps,
            maxSpeedDegS: Math.round(d.maxSpeedDegS || 0),
            whipPanCount: state.whipPanCount,
            loopClosed: state.loopClosed,
            intrinsics: { focalMm: d.focalMm, fxPx: d.fxPx, fyPx: d.fyPx, sensorW: d.sensorW, sensorH: d.sensorH, lens: d.lens, locked: d.locked },
            clusterStatus: 'pending_pipeline_clustering',
            url: d.url
          });
          state.startAzimuthDeg = null;
          state.loopClosed = false;
          saveSession();
          renderUI();
          const tip = state.whipPanCount > 0 ? ` (${state.whipPanCount} hızlı dönüş uyarısı)` : (d.imuSamples ? ` • ${d.imuSamples} IMU örneği` : '');
          showToast(`🎥 ${d.codec || 'MP4'} (${d.durationSec} sn • ${(d.bytes / 1048576).toFixed(1)} MB)${tip}`, 3800);
        } catch (err) {
          showToast(`❌ Video durdurma hatası: ${err.message}`, 3000);
        }
        return;
      }
      try {
        const r = await fetch('/__cam/video/start', { method: 'POST' });
        const d = await r.json();
        if (!d.ok) { showToast(`⚠️ ${d.error}`, 3000); return; }
        state.recording = true;
        state.recStartTs = Date.now();
        state.whipPanCount = 0;
        state.startAzimuthDeg = cam2State.azimuthDeg || state.alphaDeg || 0;
        state.loopClosed = false;
        shutterBtn.classList.add('recording');
        recIndicator.classList.remove('hidden');
        recTimer.textContent = '00:00';
        state.recTimerId = setInterval(() => {
          const s = Math.floor((Date.now() - state.recStartTs) / 1000);
          recTimer.textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
        }, 500);
        showToast(`🔴 ${d.width}×${d.height} • ${d.codec || 'H264'} • ${d.bitrateMbps || 20}Mbps başladı!`, 2200);
      } catch (err) {
        showToast(`❌ Kayıt başlatılamadı: ${err.message}`, 3000);
      }
      return;
    }
    if (!state.cameraReady) {
      showToast('Önce kamerayı başlat veya galeriden video seç.');
      return;
    }
    if (state.recording) {
      state.mediaRecorder?.stop();
      return;
    }
    const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4']
      .find(m => MediaRecorder.isTypeSupported?.(m)) || '';
    state.recChunks = [];
    state.maxRecSpeed = 0;
    state.mediaRecorder = new MediaRecorder(state.stream, mime ? { mimeType: mime, videoBitsPerSecond: 6_000_000 } : undefined);
    state.mediaRecorder.ondataavailable = e => { if (e.data.size) state.recChunks.push(e.data); };
    state.mediaRecorder.onstop = () => {
      state.recording = false;
      clearInterval(state.recTimerId);
      shutterBtn.classList.remove('recording');
      recIndicator.classList.add('hidden');
      const ext = (mime.includes('mp4') ? 'mp4' : 'webm');
      const blob = new Blob(state.recChunks, { type: mime || 'video/webm' });
      const durSec = Math.max(1, Math.round((Date.now() - state.recStartTs) / 1000));
      state.videos.push({
        id: `v_${Date.now()}`,
        name: `video_${String(state.videos.length + 1).padStart(3, '0')}.${ext}`,
        ts: new Date().toISOString(),
        durationSec: durSec,
        maxSpeedDegS: Math.round(state.maxRecSpeed),
        clusterStatus: 'pending_pipeline_clustering',
        blob,
        url: URL.createObjectURL(blob)
      });
      saveSession();
      renderUI();
      showToast(`🎥 Video kaydedildi (${durSec} sn)!`, 2600);
    };
    state.recStartTs = Date.now();
    state.recording = true;
    shutterBtn.classList.add('recording');
    recIndicator.classList.remove('hidden');
    recTimer.textContent = '00:00';
    state.recTimerId = setInterval(() => {
      const s = Math.floor((Date.now() - state.recStartTs) / 1000);
      recTimer.textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
    }, 500);
    state.mediaRecorder.start(400);
  }

  // Import existing photos/videos from phone gallery
  async function handleFileImport(files) {
    for (const file of files) {
      if (file.type.startsWith('image/')) {
        const img = new Image();
        const url = URL.createObjectURL(file);
        try {
          await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
          const vision = window.VisionAnalyzer.analyzeFrame(img);
          registerPhotoBlob(file, vision, 'gallery');
        } catch (_) {
          showToast(`⚠️ Görsel okunamadı: ${file.name}`);
        } finally {
          img.onload = null; img.onerror = null; img.src = '';
          URL.revokeObjectURL(url);
        }
      } else if (file.type.startsWith('video/')) {
        state.videos.push({
          id: `v_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
          name: file.name || `video_${state.videos.length + 1}.mp4`,
          ts: new Date().toISOString(),
          durationSec: null,
          maxSpeedDegS: null,
          clusterStatus: 'pending_pipeline_clustering',
          blob: file,
          url: URL.createObjectURL(file)
        });
        saveSession();
        renderUI();
        showToast(`🎥 Video eklendi: ${file.name}`);
      }
    }
  }

  function updateSceneTypeUI() {
    const isObj = state.sceneType === 'object';
    const btn = $('sceneTypeBtn');
    if (btn) {
      btn.textContent = isObj ? '🍾 Model' : '🏛 Mekan';
      btn.classList.toggle('model-mode', isObj);
    }
    $('objectGuideBox')?.classList.toggle('hidden', !isObj);
  }

  // Filter stale videos (>6h older than newest cluster photo) so old sessions never pollute fresh photo captures!
  function getActiveVideosForExport() {
    const allPhotos = state.clusters.flatMap(c => c.photos);
    if (!allPhotos.length || !state.videos.length) return { active: state.videos.slice(), skippedStale: 0 };
    const photoTs = allPhotos.map(p => Date.parse(p.ts || '')).filter(Number.isFinite);
    if (!photoTs.length) return { active: state.videos.slice(), skippedStale: 0 };
    const latestPhoto = Math.max(...photoTs);
    const SIX_HOURS_MS = 6 * 3600 * 1000;
    const active = [];
    let skippedStale = 0;
    for (const v of state.videos) {
      const vt = Date.parse(v.ts || '');
      if (Number.isFinite(vt) && (latestPhoto - vt) > SIX_HOURS_MS) {
        skippedStale++;
      } else {
        active.push(v);
      }
    }
    return { active, skippedStale };
  }

  // Render UI
  function renderUI() {
    updateSceneTypeUI();
    const active = getActiveCluster();
    const totalPhotos = state.clusters.reduce((s, c) => s + c.photos.length, 0);
    totalCountBadge.textContent = String(totalPhotos + state.videos.length);

    // Ghost overlay (shows last photo of active cluster)
    const lastPhoto = active.photos[active.photos.length - 1];
    if (state.mode === 'photo' && state.ghostEnabled && lastPhoto && state.cameraReady) {
      ghostEl.src = lastPhoto.url;
      ghostEl.classList.remove('hidden');
    } else {
      ghostEl.classList.add('hidden');
    }

    // Last thumbnail button
    if (lastPhoto) {
      lastThumbImg.src = lastPhoto.url;
      lastThumbImg.classList.remove('hidden');
      lastThumbFallback.classList.add('hidden');
    } else {
      lastThumbImg.classList.add('hidden');
      lastThumbFallback.classList.remove('hidden');
    }

    // Cluster tabs
    clusterTabs.innerHTML = '';
    for (const c of state.clusters) {
      const btn = document.createElement('button');
      btn.type = 'button';
      const lvl = c.health?.level || 'root';
      btn.className = `cluster-tab ${c.id === active.id ? 'active' : ''} ${lvl === 'warn' || lvl === 'danger' ? lvl : ''}`;
      const icon = lvl === 'danger' ? '🔴' : lvl === 'warn' ? '🟡' : '🟢';
      btn.textContent = `${icon} ${c.name} (${c.photos.length})`;
      btn.onclick = () => { state.activeClusterId = c.id; saveSession(); renderUI(); };
      clusterTabs.appendChild(btn);
    }

    const dot = document.querySelector('.cluster-health .health-dot');
    dot.className = `health-dot ${active.health?.level || 'root'}`;
    clusterHealthText.textContent = active.photos.length
      ? `${active.name}: ${active.photos.length} foto • ${active.health?.label || ''}`
      : `${active.name} boş — önceki kümeyle ortak açıdan ilk köprü fotoğrafını çek!`;
    $('suggestClusterBtn')?.classList.toggle('hidden', active.health?.level !== 'danger');

    videoListMini.textContent = state.videos.length
      ? `Kaydedilen videolar (${state.videos.length}): ${state.videos.map(v => `${v.name}${v.codec === 'HEVC' ? ' [4K]' : ''}${v.imuSamples ? ' [IMU]' : ''}`).join(', ')}`
      : 'Henüz video kaydedilmedi.';
  }

  function renderGalleryModal() {
    const body = $('galleryBody');
    body.innerHTML = '';
    for (const c of state.clusters) {
      const box = document.createElement('div');
      box.className = 'gal-cluster';
      const head = document.createElement('div');
      head.className = 'gal-cluster-head';
      head.innerHTML = `<span>${escHtml(c.name)} (${c.photos.length} foto)</span><span style="font-size:11px;color:${c.health?.level === 'danger' ? '#fca5a5' : c.health?.level === 'warn' ? '#fde68a' : '#6ee7b7'}">${escHtml(c.health?.label || '')}</span>`;
      box.appendChild(head);

      const grid = document.createElement('div');
      grid.className = 'gal-grid';
      c.photos.forEach((p, idx) => {
        const item = document.createElement('div');
        item.className = 'gal-item';
        const tag = (p.warnings && p.warnings.length) ? `⚠️ ${escHtml(p.warnings[0])}` : `N:${escHtml(p.vision?.sharpness ?? '—')}`;
        item.innerHTML = `<img src="${escHtml(p.url)}" alt="" /><span class="gal-tag">${tag}</span>`;
        const del = document.createElement('button');
        del.className = 'gal-del';
        del.textContent = '×';
        del.onclick = () => {
          if (isNativeCam2 && p.nativeFile) fetch(`/__cam/media/${encodeURIComponent(p.nativeFile)}`, { method: 'DELETE' }).catch(() => {});
          if (p.url && p.url.startsWith('blob:')) URL.revokeObjectURL(p.url);
          c.photos.splice(idx, 1);
          if (!c.photos.length) c.health = { level: 'warn', label: 'Boş küme — köprü kare çek!' };
          saveSession();
          renderGalleryModal();
          renderUI();
        };
        item.appendChild(del);
        grid.appendChild(item);
      });
      box.appendChild(grid);
      body.appendChild(box);
    }
    if (state.videos.length) {
      const vbox = document.createElement('div');
      vbox.className = 'gal-cluster';
      vbox.innerHTML = `<div class="gal-cluster-head"><span>Videolar (${state.videos.length})</span><span style="font-size:11px;color:#fde68a">Kümeleme: Colab/PC</span></div>`;
      state.videos.forEach((v, idx) => {
        const row = document.createElement('div');
        row.style.cssText = 'display:flex;justify-content:space-between;align-items:center;font-size:12px;color:#cbd5e1;';
        row.innerHTML = `<span>🎥 ${escHtml(v.name)} ${v.durationSec ? `(${escHtml(v.durationSec)} sn)` : ''} ${v.codec === 'HEVC' ? '• 4K' : ''} ${v.imuSamples ? `• ${escHtml(v.imuSamples)} IMU` : ''}</span>`;
        const del = document.createElement('button');
        del.className = 'btn-secondary';
        del.style.cssText = 'padding:4px 8px;font-size:11px;';
        del.textContent = 'Sil';
        del.onclick = () => {
          if (isNativeCam2 && v.nativeFile) fetch(`/__cam/media/${encodeURIComponent(v.nativeFile)}`, { method: 'DELETE' }).catch(() => {});
          if (isNativeCam2 && v.imuFile) fetch(`/__cam/media/${encodeURIComponent(v.imuFile)}`, { method: 'DELETE' }).catch(() => {});
          if (v.url && v.url.startsWith('blob:')) URL.revokeObjectURL(v.url);
          state.videos.splice(idx, 1); saveSession(); renderGalleryModal(); renderUI();
        };
        row.appendChild(del);
        vbox.appendChild(row);
      });
      body.appendChild(vbox);
    }
  }

  function renderShareModal() {
    const totalPhotos = state.clusters.reduce((s, c) => s + c.photos.length, 0);
    const blurry = state.clusters.reduce((s, c) => s + c.photos.filter(p => p.warnings.includes('bulanık')).length, 0);
    const weakClusters = state.clusters.filter(c => c.photos.length && (c.health?.level === 'danger' || c.health?.level === 'warn'));

    $('shareSummaryGrid').innerHTML = `
      <div class="sum-card"><div class="sum-val">${totalPhotos}</div><div class="sum-lbl">Fotoğraf</div></div>
      <div class="sum-card"><div class="sum-val">${state.videos.length}</div><div class="sum-lbl">Video</div></div>
      <div class="sum-card"><div class="sum-val">${state.clusters.filter(c => c.photos.length).length}</div><div class="sum-lbl">Küme</div></div>
      <div class="sum-card"><div class="sum-val" style="color:${blurry ? '#f59e0b' : '#10b981'}">${blurry}</div><div class="sum-lbl">Bulanık</div></div>
    `;

    const wb = $('shareWarningsBox');
    const msgs = [];
    const { skippedStale } = getActiveVideosForExport();
    msgs.push(state.sceneType === 'object'
      ? '🍾 Mod: <strong>MODEL (Tek Nesne / Şişe)</strong> — Colab arka planı otomatik silip nesneyi 3D çıkarır.'
      : '🏛 Mod: <strong>MEKAN (Oda / Koridor / Müze)</strong> — Tam oda geometrisi + ışın oyması + eksik görsel kartları aktif.');
    if (skippedStale) msgs.push(`🧹 ${skippedStale} adet 6 saatten eski video yeni fotoğraf oturumunu bozmamak için paketten otomatik hariç tutuldu.`);
    if (weakClusters.length) msgs.push(`⚠️ Zayıf/kopuk küme: ${weakClusters.map(c => escHtml(c.name)).join(', ')}. Göndermeden önce ortak açıdan 1 köprü fotoğrafı çekersen 3D birleşme çok daha temiz olur.`);
    if (blurry) msgs.push(`⚠️ ${blurry} bulanık fotoğraf tespit edildi (PC/Colab hattı otomatik eleyebilir).`);
    if (msgs.length) {
      wb.innerHTML = msgs.join('<br/>');
      wb.classList.remove('hidden');
    } else {
      wb.classList.add('hidden');
    }
  }

  function buildManifestObject() {
    const inpEl = $('refScaleInput');
    const refRaw = inpEl ? inpEl.value.trim() : (state.referenceScaleM || '');
    const refVal = parseFloat(refRaw);
    const spanRaw = $('wallSpanInput') ? $('wallSpanInput').value.trim() : (state.maxWallSpanM || '');
    const spanVal = parseFloat(spanRaw);
    const noteStr = $('sceneNoteInput') ? $('sceneNoteInput').value.trim() : (state.sceneNote || '');
    const hasMirror = $('hasMirrorChk') ? Boolean($('hasMirrorChk').checked) : Boolean(state.hasMirror);
    const heritageStrict = $('heritageStrictChk') ? Boolean($('heritageStrictChk').checked) : Boolean(state.heritageStrict);
    const domeFilledCount = state.domeFilled.reduce((sum, row) => sum + row.filter(v => v >= 2).length, 0);
    const domeWeakCount = state.domeFilled.reduce((sum, row) => sum + row.filter(v => v === 1).length, 0);
    const { active: exportVideos } = getActiveVideosForExport();
    return {
      app: 'Hibrit-3D-Yakala',
      version: isNativeCam2 ? '3.5-camera2' : '3.5',
      sceneType: state.sceneType,
      createdAt: new Date().toISOString(),
      ring360FilledSectors: state.ringFilled.filter(Boolean).length,
      domeFilledCells: domeFilledCount,
      domeWeakCells: domeWeakCount,
      referenceScaleM: Number.isFinite(refVal) && refVal > 0 ? refVal : undefined,
      sceneNotes: {
        ceiling_height_m: Number.isFinite(refVal) && refVal > 0 ? refVal : undefined,
        max_wall_span_m: Number.isFinite(spanVal) && spanVal > 0 ? spanVal : undefined,
        has_mirror: hasMirror,
        heritage_strict: heritageStrict,
        free_note: noteStr || undefined
      },
      deviceProfile: (() => {
        const dp = getActiveDeviceProfile();
        return {
          tier: dp.deviceTier,
          tierLabel: dp.tierLabel,
          capScore: dp.capScore,
          model: dp.deviceModel,
          hwLevel: dp.hwLevel,
          ramGb: dp.ramGb,
          cpuCores: dp.cpuCores,
          hasHardwareDepth: Boolean(dp.hasHardwareDepth),
          hasOis: Boolean(dp.hasOis),
          has4k: Boolean(dp.has4k),
          has4k60: Boolean(dp.has4k60),
          has60fps: Boolean(dp.has60fps),
          hasUltra: Boolean(dp.hasUltra),
          hasTele: Boolean(dp.hasTele),
          hasRaw: Boolean(dp.hasRaw),
          focusCalib: dp.focusCalib || 'uncalibrated',
          bitrateMbps: dp.bitrateMbps,
          jpegQuality: dp.jpegQuality,
          unlockedCount: dp.unlockedCount
        };
      })(),
      clusters: state.clusters.filter(c => c.photos.length).map(c => ({
        id: c.id,
        name: c.name,
        health: c.health,
        photos: c.photos.map(p => ({
          path: `clusters/${c.id}/${p.name}`,
          nativeFile: p.nativeFile || undefined,
          ts: p.ts,
          source: p.source,
          sharpness: p.vision.sharpness,
          textureScore: p.vision.textureScore,
          exposureLabel: p.vision.exposureLabel,
          intrinsics: p.intrinsics || undefined,
          telemetry: p.telemetry,
          overlapStatus: p.health,
          warnings: p.warnings
        }))
      })),
      videos: exportVideos.map(v => ({
        path: `videos/${v.name}`,
        nativeFile: v.nativeFile || undefined,
        imuFile: v.imuFile || undefined,
        imuSamples: v.imuSamples || undefined,
        codec: v.codec || undefined,
        loopClosed: Boolean(v.loopClosed),
        ts: v.ts,
        durationSec: v.durationSec,
        width: v.width || undefined,
        height: v.height || undefined,
        fps: v.fps || undefined,
        bitrateMbps: v.bitrateMbps || undefined,
        maxSpeedDegS: v.maxSpeedDegS,
        whipPanCount: v.whipPanCount || 0,
        intrinsics: v.intrinsics || undefined,
        clusterStatus: v.clusterStatus
      }))
    };
  }

  // Ensure mixed gallery blobs also get staged to native mediaDir before disk-streaming ZIP pack (zero silent drop!)
  async function stageMixedBlobsForNative() {
    for (const c of state.clusters) {
      for (const p of c.photos) {
        if (!p.nativeFile && p.blob) {
          const fname = `gal_${p.id}_${p.name}`.replace(/[^A-Za-z0-9._-]/g, '_');
          const r = await fetch(`/__cam/stage?name=${encodeURIComponent(fname)}`, { method: 'POST', body: p.blob });
          if (!r.ok) throw new Error(`Foto hazırlanamadı (${p.name}): HTTP ${r.status}`);
          p.nativeFile = fname;
        }
      }
    }
    const { active: exportVideos } = getActiveVideosForExport();
    for (const v of exportVideos) {
      if (!v.nativeFile && v.blob) {
        const fname = `gal_${v.id}_${v.name}`.replace(/[^A-Za-z0-9._-]/g, '_');
        const r = await fetch(`/__cam/stage?name=${encodeURIComponent(fname)}`, { method: 'POST', body: v.blob });
        if (!r.ok) throw new Error(`Video hazırlanamadı (${v.name}): HTTP ${r.status}`);
        v.nativeFile = fname;
      }
    }
  }

  function hasNativeDiskItems() {
    return isNativeCam2 && (
      state.clusters.some(c => c.photos.some(p => p.nativeFile)) ||
      state.videos.some(v => v.nativeFile)
    );
  }

  // Build standard ZIP bundle containing photos + videos + rich session_manifest.json
  async function buildSessionZip() {
    const zb = new window.ZipBuilder();
    const manifest = buildManifestObject();

    zb.addText('session_manifest.json', JSON.stringify(manifest, null, 2));
    for (const c of state.clusters) {
      for (const p of c.photos) {
        if (p.blob) await zb.addBlob(`clusters/${c.id}/${p.name}`, p.blob);
      }
    }
    const { active: exportVideos } = getActiveVideosForExport();
    for (const v of exportVideos) {
      if (v.blob) await zb.addBlob(`videos/${v.name}`, v.blob);
    }
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const filename = `yakala3d_${stamp}.zip`;
    return { blob: zb.build(), filename };
  }

  // Wire events
  $('modePhotoBtn').onclick = () => {
    state.mode = 'photo';
    $('modePhotoBtn').classList.add('active');
    $('modeVideoBtn').classList.remove('active');
    $('photoClusterPanel').classList.remove('hidden');
    $('videoInfoPanel').classList.add('hidden');
    shutterBtn.classList.remove('video-mode');
    renderUI();
  };
  $('modeVideoBtn').onclick = () => {
    state.mode = 'video';
    $('modeVideoBtn').classList.add('active');
    $('modePhotoBtn').classList.remove('active');
    $('videoInfoPanel').classList.remove('hidden');
    $('photoClusterPanel').classList.add('hidden');
    shutterBtn.classList.add('video-mode');
    renderUI();
  };

  $('startCameraBtn').onclick = startCamera;
  $('sensorPermBtn').onclick = enableSensors;
  $('shutterBtn').onclick = () => (state.mode === 'photo' ? takePhoto() : toggleVideoRecord());

  $('ghostToggleBtn').onclick = () => {
    state.ghostEnabled = !state.ghostEnabled;
    $('ghostToggleBtn').classList.toggle('active', state.ghostEnabled);
    renderUI();
  };
  if ($('sceneTypeBtn')) {
    $('sceneTypeBtn').onclick = () => {
      state.sceneType = state.sceneType === 'space' ? 'object' : 'space';
      localStorage.setItem('yakala_scene_type', state.sceneType);
      updateSceneTypeUI();
      if (state.sceneType === 'object') {
        showToast('🍾 MODEL Modu: Tek nesne/şişe (1x lens + 360° etrafında dön, arka plan otomatik silinir)', 3400);
        if (isNativeCam2 && cam2State.lens === 'ultra') {
          fetch('/__cam/lens?id=wide', { method: 'POST' }).catch(() => {});
        }
      } else {
        showToast('🏛 MEKAN Modu: Oda/Koridor/Müze (0.6x/1x duvar boyunca yürüyerek + tavan/zemin çek)', 3400);
      }
    };
  }
  $('ringToggleBtn').onclick = () => {
    state.ringEnabled = !state.ringEnabled;
    $('ringToggleBtn').classList.toggle('active', state.ringEnabled);
    ring360El.classList.toggle('hidden', !state.ringEnabled);
    if (state.ringEnabled) enableSensors();
  };
  if ($('tourToggleBtn')) {
    $('tourToggleBtn').onclick = () => {
      state.tourEnabled = !state.tourEnabled;
      $('tourToggleBtn').classList.toggle('active', state.tourEnabled);
      $('tourBar')?.classList.toggle('hidden', !state.tourEnabled);
      if (state.tourEnabled && !state.ringEnabled) {
        state.ringEnabled = true;
        $('ringToggleBtn')?.classList.add('active');
        ring360El.classList.remove('hidden');
      }
      if (state.tourEnabled) enableSensors();
    };
  }
  if ($('batteryCard') && isNativeApk) {
    $('batteryCard').classList.remove('hidden');
    $('batteryOptBtn').onclick = () => fetch('/__native_battery', { method: 'POST' }).catch(() => {});
  }
  document.querySelectorAll('.preset-chip').forEach(ch => {
    ch.onclick = () => {
      const inp = $('refScaleInput');
      if (inp) {
        inp.value = ch.dataset.scale;
        state.referenceScaleM = ch.dataset.scale;
        localStorage.setItem('yakala_ref_scale_m', state.referenceScaleM);
        showToast(`📏 Ölçek seçildi: ${ch.dataset.scale} m`, 1600);
      }
    };
  });
  $('qualityToggleBtn').onclick = async () => {
    if (!isNativeCam2 || (!cam2State.has4k && !cam2State.has60fps)) return;
    const modes = ['1080p'];
    if (cam2State.has60fps) modes.push('1080p60');
    if (cam2State.has4k) modes.push('4k');
    if (cam2State.has4k60) modes.push('4k60');
    const curIdx = Math.max(0, modes.indexOf(cam2State.quality || '1080p'));
    const next = modes[(curIdx + 1) % modes.length];
    const r = await fetch(`/__cam/quality?mode=${next}`, { method: 'POST' });
    const st = await r.json();
    if (st.error) showToast(`⚠️ ${st.error}`);
    else {
      Object.assign(cam2State, st);
      showToast(next === '4k60' ? `🎬 4K 60 FPS HEVC ${st.bitrateMbps || 70} Mbps aktif!`
        : next === '4k' ? `🎬 4K HEVC ${st.bitrateMbps || 40} Mbps aktif!`
        : next === '1080p60' ? `⚡ 1080p 60 FPS (${st.bitrateMbps || 28} Mbps) aktif!`
        : `🎬 1080p 30 FPS H.264 (${st.bitrateMbps || 20} Mbps) aktif!`, 2100);
    }
  };
  $('lensToggleBtn').onclick = async () => {
    if (!isNativeCam2) return;
    const lenses = ['wide'];
    if (cam2State.hasUltra) lenses.push('ultra');
    if (cam2State.hasTele) lenses.push('tele');
    const curIdx = Math.max(0, lenses.indexOf(cam2State.lens || 'wide'));
    const next = lenses[(curIdx + 1) % lenses.length];
    const r = await fetch(`/__cam/lens?id=${next}`, { method: 'POST' });
    const st = await r.json();
    if (st.error) showToast(`⚠️ ${st.error}`);
    else showToast(next === 'ultra' ? '📐 Ultra-Geniş 0.6x aktif!'
      : next === 'tele' ? `🔭 Telefoto ${st.teleZoomRatio || 2}x aktif!`
      : '📷 Ana Lens 1x aktif!', 1800);
  };
  if ($('deviceTierBtn')) {
    $('deviceTierBtn').onclick = () => {
      renderDeviceModal();
      $('deviceModal')?.classList.remove('hidden');
    };
  }
  $('lockToggleBtn').onclick = async () => {
    if (!isNativeCam2) return;
    const next = !cam2State.locked;
    await fetch(`/__cam/lock?on=${next ? 1 : 0}`, { method: 'POST' });
    showToast(next ? '🔒 Odak + Işık + Beyaz Dengesi KİLİTLENDİ (3D sabit lens)' : '🔓 Otomatik odak/ışık açıldı', 2000);
  };
  $('switchCamBtn').onclick = async () => {
    if (isNativeCam2) {
      const next = cam2State.lens === 'front' ? 'wide' : 'front';
      await fetch(`/__cam/lens?id=${next}`, { method: 'POST' });
      return;
    }
    state.facing = state.facing === 'environment' ? 'user' : 'environment';
    if (state.cameraReady) startCamera();
  };

  $('fallbackFileInput').onchange = e => { handleFileImport([...e.target.files]); e.target.value = ''; };
  $('quickImportInput').onchange = e => { handleFileImport([...e.target.files]); e.target.value = ''; };

  $('addClusterBtn').onclick = () => {
    const num = state.nextClusterNum++;
    const name = `Küme ${num}: Yeni Açı`;
    const id = `c${num}`;
    state.clusters.push({ id, name, photos: [], health: { level: 'warn', label: 'İlk fotoğrafta önceki kümeyle ortak açı çek!' } });
    state.activeClusterId = id;
    saveSession();
    renderUI();
    showToast(`➕ ${name} oluşturuldu — köprü kareyle başla!`, 2500);
  };
  if ($('suggestClusterBtn')) {
    $('suggestClusterBtn').onclick = () => $('addClusterBtn').click();
  }
  if ($('refScaleInput')) {
    $('refScaleInput').value = state.referenceScaleM;
    $('refScaleInput').oninput = e => {
      state.referenceScaleM = e.target.value.trim();
      localStorage.setItem('yakala_ref_scale_m', state.referenceScaleM);
    };
  }
  if ($('wallSpanInput')) {
    $('wallSpanInput').value = state.maxWallSpanM;
    $('wallSpanInput').oninput = e => {
      state.maxWallSpanM = e.target.value.trim();
      localStorage.setItem('yakala_wall_span_m', state.maxWallSpanM);
    };
  }
  if ($('sceneNoteInput')) {
    $('sceneNoteInput').value = state.sceneNote;
    $('sceneNoteInput').oninput = e => {
      state.sceneNote = e.target.value;
      localStorage.setItem('yakala_scene_note', state.sceneNote);
    };
  }
  if ($('hasMirrorChk')) {
    $('hasMirrorChk').checked = Boolean(state.hasMirror);
    $('hasMirrorChk').onchange = e => {
      state.hasMirror = Boolean(e.target.checked);
      localStorage.setItem('yakala_has_mirror', state.hasMirror ? '1' : '0');
    };
  }
  if ($('heritageStrictChk')) {
    $('heritageStrictChk').checked = Boolean(state.heritageStrict);
    $('heritageStrictChk').onchange = e => {
      state.heritageStrict = Boolean(e.target.checked);
      localStorage.setItem('yakala_heritage_strict', state.heritageStrict ? '1' : '0');
    };
  }

  $('openGalleryBtn').onclick = () => { renderGalleryModal(); $('galleryModal').classList.remove('hidden'); };
  async function autoDiscoverPc(silent = false) {
    if (!isNativeApk) {
      if (!silent) $('pcStatus').textContent = 'Tarayıcı modunda PC adresini elle yaz (ör. https://192.168.1.248:8443).';
      return;
    }
    if (!silent) $('pcStatus').textContent = '🔍 Aynı Wi-Fi ağında açık PC aranıyor...';
    try {
      const r = await fetch('/__native_discover');
      const data = await r.json();
      if (r.ok && data.url) {
        pcUrlInput.value = data.url;
        localStorage.setItem('yakala_pc_url', data.url);
        $('pcStatus').textContent = `✅ PC bulundu: ${data.url} — şimdi Gönder'e basabilirsin!`;
      } else if (!silent) {
        $('pcStatus').textContent = '⚠️ Açık PC bulunamadı. Bilgisayarda BASLAT_PC_ALICI.bat açık ve aynı Wi-Fi ağında mı?';
      }
    } catch (e) {
      if (!silent) $('pcStatus').textContent = `⚠️ Arama hatası: ${e.message}`;
    }
  }

  $('openShareBtn').onclick = () => {
    renderShareModal();
    $('shareModal').classList.remove('hidden');
    if (isNativeApk && !cleanSavedUrl(pcUrlInput.value.trim())) {
      autoDiscoverPc(false);
    }
  };
  $('discoverPcBtn').onclick = () => autoDiscoverPc(false);
  document.querySelectorAll('[data-close]').forEach(b => {
    b.onclick = () => $(b.dataset.close).classList.add('hidden');
  });

  // Share as ZIP (Native Android Share Sheet in APK, Web Share Sheet / Download in browser)
  $('shareZipBtn').onclick = async () => {
    const total = state.clusters.reduce((s, c) => s + c.photos.length, 0) + state.videos.length;
    if (!total) { $('zipStatus').textContent = 'Önce en az 1 fotoğraf veya video çek/ekle.'; return; }
    $('zipStatus').textContent = 'ZIP hazırlanıyor...';
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const fname = `yakala3d_${stamp}.zip`;
    if (hasNativeDiskItems()) {
      try {
        await stageMixedBlobsForNative();
        const resp = await fetch(`/__cam/pack_share?filename=${encodeURIComponent(fname)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(buildManifestObject())
        });
        const d = await resp.json();
        if (!resp.ok || !d.ok) throw new Error(d.error || `HTTP ${resp.status}`);
        $('zipStatus').textContent = `✅ Paylaşım açıldı: ${d.filename} (${(d.bytes / 1048576).toFixed(2)} MB)`;
        return;
      } catch (err) {
        $('zipStatus').textContent = `⚠️ Paylaşım hatası: ${err.message}`;
        return;
      }
    }
    const { blob, filename } = await buildSessionZip();
    if (isNativeApk) {
      try {
        const resp = await fetch(`/__native_share?filename=${encodeURIComponent(filename)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/zip' },
          body: blob
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        $('zipStatus').textContent = `✅ Paylaşım açıldı: ${filename} (${(blob.size / 1048576).toFixed(2)} MB)`;
        return;
      } catch (err) {
        $('zipStatus').textContent = `⚠️ Paylaşım hatası: ${err.message}`;
        return;
      }
    }
    const file = new File([blob], filename, { type: 'application/zip' });
    if (navigator.canShare?.({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: 'Hibrit 3D Yakala Oturumu' });
        $('zipStatus').textContent = `✅ Paylaşıldı: ${filename} (${(blob.size / 1048576).toFixed(2)} MB)`;
        return;
      } catch (_) {}
    }
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = dlUrl;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(dlUrl), 10000);
    $('zipStatus').textContent = `✅ İndirildi: ${filename} (${(blob.size / 1048576).toFixed(2)} MB) — Drive’a atabilirsin!`;
  };

  // Send directly to open PC receiver (uses native LAN TLS proxy inside APK)
  $('sendPcBtn').onclick = async () => {
    let url = pcUrlInput.value.trim().replace(/\/+$/, '');
    if (!url || url.includes('127.0.0.1') || url.includes('localhost')) {
      if (isNativeApk) {
        await autoDiscoverPc(false);
        url = pcUrlInput.value.trim().replace(/\/+$/, '');
      }
    }
    if (!url || url.includes('127.0.0.1') || url.includes('localhost')) {
      $('pcStatus').textContent = 'Geçerli PC adresini gir (ör. https://192.168.1.248:8443) veya "🔍 Bul" butonuna bas.';
      return;
    }
    localStorage.setItem('yakala_pc_url', url);
    const total = state.clusters.reduce((s, c) => s + c.photos.length, 0) + state.videos.length;
    if (!total) { $('pcStatus').textContent = 'Önce en az 1 fotoğraf veya video çek/ekle.'; return; }
    $('pcStatus').textContent = `ZIP hazırlanıyor → ${url} ...`;
    try {
      let resp;
      if (hasNativeDiskItems()) {
        await stageMixedBlobsForNative();
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        const fname = `yakala3d_${stamp}.zip`;
        resp = await fetch(`/__cam/pack_upload?pc=${encodeURIComponent(url)}&filename=${encodeURIComponent(fname)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(buildManifestObject())
        });
      } else {
        const { blob, filename } = await buildSessionZip();
        if (isNativeApk) {
          resp = await fetch(`/__native_upload?pc=${encodeURIComponent(url)}&filename=${encodeURIComponent(filename)}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/zip' },
            body: blob
          });
        } else {
          resp = await fetch(`${url}/api/upload?filename=${encodeURIComponent(filename)}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/zip' },
            body: blob
          });
        }
      }
      const txt = await resp.text();
      let res = null;
      try { res = JSON.parse(txt); } catch (_) {}
      if (!resp.ok) throw new Error(res?.error || `HTTP ${resp.status}`);
      $('pcStatus').textContent = `✅ PC’ye ulaştı! Klasör: ${res.session_id} (${res.photos} foto, ${res.videos} video)`;
    } catch (err) {
      $('pcStatus').textContent = `❌ PC’ye bağlanılamadı: ${err.message}`;
    }
  };

  $('clearSessionBtn').onclick = () => {
    for (const c of state.clusters) {
      for (const p of c.photos) {
        if (p.url && p.url.startsWith('blob:')) URL.revokeObjectURL(p.url);
        if (isNativeCam2 && p.nativeFile) fetch(`/__cam/media/${encodeURIComponent(p.nativeFile)}`, { method: 'DELETE' }).catch(() => {});
      }
    }
    for (const v of state.videos) {
      if (v.url && v.url.startsWith('blob:')) URL.revokeObjectURL(v.url);
      if (isNativeCam2 && v.nativeFile) fetch(`/__cam/media/${encodeURIComponent(v.nativeFile)}`, { method: 'DELETE' }).catch(() => {});
      if (isNativeCam2 && v.imuFile) fetch(`/__cam/media/${encodeURIComponent(v.imuFile)}`, { method: 'DELETE' }).catch(() => {});
    }
    state.clusters = [{ id: 'c1', name: 'Küme 1: Ana Açı', photos: [], health: { level: 'root', label: 'İlk fotoğraf (Kök)' } }];
    state.activeClusterId = 'c1';
    state.videos = [];
    state.nextClusterNum = 2;
    state.loopClosed = false;
    state.startAzimuthDeg = null;
    state.recSpinDeg = 0;
    state.whipPanCount = 0;
    state.maxRecSpeed = 0;
    resetDomeUI();
    saveSession();
    renderUI();
    $('shareModal').classList.add('hidden');
    showToast('🗑️ Yeni oturum başlatıldı.');
  };

  // Register Service Worker for offline installable PWA (skip inside native APK loopback)
  if (!isNativeApk && 'serviceWorker' in navigator && /^https?:$/.test(location.protocol)) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  // Boot
  loadSession().then(() => {
    renderUI();
    if (isNativeCam2) startNativeCam2Loop();
    else updateDeviceTierPill(getActiveDeviceProfile());
  });
})();
