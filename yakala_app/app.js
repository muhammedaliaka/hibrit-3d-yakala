/* Hibrit 3D Yakala — Mobile Capture App (Photo Clustering + Video + Sensors + Transfer) */
(() => {
  const DB_NAME = 'yakala3d_db_v1';
  const STORE = 'session';
  const Vision = window.VisionAnalyzer;
  const Matcher = window.FeatureMatcher;
  const Logic = window.CaptureLogic;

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
    aim: null, // live camera direction {az, elev, roll}
    sweepGrid: Logic.emptyGrid(), // directions seen while recording video
    coverage: { grid: Logic.emptyGrid(), skeleton: Logic.emptyGrid(), startAz: null }, // 0=empty, 1=weak, 2=covered
    tourEnabled: true,
    prevLiveVision: null,
    busy: false, // a photo is being taken or checked
    tries: null, // consecutive rejected photos at one spot
    pending: null, // rejected photo waiting for "keep" or "retake"
    asking: false, // "new room or same room?" is on screen
    spin: null, // rotation without stepping aside
    holdAlertUntil: 0,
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

  function allPhotos() {
    return state.clusters.flatMap(c => c.photos);
  }

  // Coverage comes from the saved photos, so deleting a photo opens its gap again.
  function refreshCoverage() {
    const photos = allPhotos();
    const all = Logic.coverageFromPhotos(photos);
    const skeleton = Logic.coverageFromPhotos(photos.filter(p => p.pass !== 'detail'));
    state.coverage = {
      grid: Logic.mergeGrids(all.grid, state.sweepGrid),
      skeleton: Logic.mergeGrids(skeleton.grid, state.sweepGrid),
      startAz: all.startAz
    };
    paintDome();
  }

  function markSweep() {
    if (!state.aim || state.rotSpeed >= 30) return;
    const row = Logic.rowOf(state.aim.elev), sec = Math.floor(state.aim.az / 30) % 12;
    if (state.sweepGrid[row][sec] === 2) return;
    state.sweepGrid[row][sec] = 2;
    refreshCoverage();
  }

  function paintDome() {
    if (domeGrid) {
      const { grid } = state.coverage;
      const cr = state.aim ? Logic.rowOf(state.aim.elev) : -1;
      const cs = state.aim ? Math.floor(state.aim.az / 30) % 12 : -1;
      domeGrid.querySelectorAll('.ring-dot').forEach(d => {
        const r = Number(d.dataset.row), c = Number(d.dataset.sec), q = grid[r][c];
        const cls = `ring-dot${q === 2 ? ' filled' : q === 1 ? ' weak' : ''}${r === cr && c === cs ? ' cursor' : ''}`;
        if (d.className !== cls) d.className = cls;
      });
      const gaps = Logic.coverageGaps(grid, state.coverage.startAz);
      const txt = `${Logic.countGrid(grid).strong}/36 yön${gaps.length ? ` • ${gaps[0].text}` : ' • eksik taraf yok'}`;
      if (domeHint && domeHint.textContent !== txt) domeHint.textContent = txt;
    }
    updateTourBar();
  }

  // The tour bar gives the next target; it steps aside whenever a warning is on screen, so only one instruction shows.
  function updateTourBar() {
    const tb = $('tourBar');
    if (!tb) return;
    const photos = allPhotos();
    const detail = photos.filter(p => p.pass === 'detail').length;
    const step = Logic.nextStep({
      sceneType: state.sceneType, hasUltra: isNativeCam2 && cam2State.hasUltra, lens: cam2State.lens,
      skeletonGrid: state.coverage.skeleton, startAz: state.coverage.startAz,
      skeletonPhotos: photos.length - detail, detailPhotos: detail,
      recording: state.mode === 'video', loopClosed: state.loopClosed
    });
    if (tb.textContent !== step.text) tb.textContent = step.text;
    tb.dataset.action = step.action || '';
    tb.classList.toggle('tappable', Boolean(step.action));
    tb.classList.toggle('hidden', !state.tourEnabled || !state.cameraReady || Boolean(state.pending) || state.asking
      || !alertBanner.classList.contains('hidden'));
  }

  function resetCaptureState() {
    state.sweepGrid = Logic.emptyGrid();
    state.tries = null;
    state.spin = null;
    state.prevLiveVision = null;
    refreshCoverage();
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
    quality: '1080p', codec: 'H264', bitrateMbps: 16, locked: false, lockState: 'searching', lenses: [], fps: 0, photoW: 0, photoH: 0,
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
      { on: p.hasOis, name: 'Optik Sabitleme (OIS)', ok: 'Fotoğrafta el titremesini azaltır', off: 'Yok — kısa enstantane ve seri çekim devrede' },
      { on: p.focusCalib === 'calibrated' || p.focusCalib === 'approx', name: 'Kalibreli AF Mesafe', ok: `Canlı metre ölçümü (${p.focusCalib})`, off: 'Kalibresiz — sahte mesafe gösterilmez' },
      { on: p.hasManualSensor, name: 'Manuel ISP / Sensör', ok: 'Kısa enstantane (10 ms) destekli', off: 'Enstantane seçilemiyor — ışık ve renk kilidi kullanılıyor' },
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

  function sessionRecord() {
    return {
      clusters: state.clusters.map(c => ({ ...c, photos: c.photos.map(({ url, ...rest }) => rest) })),
      activeClusterId: state.activeClusterId, nextClusterNum: state.nextClusterNum,
      videos: state.videos.map(({ url, ...rest }) => rest), sweepGrid: state.sweepGrid
    };
  }

  async function saveSession() {
    try {
      const db = await openDB();
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).put(sessionRecord(), 'current');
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
      if (data && data.clusters?.length) adoptRecord(data);
    } catch (e) {
      console.warn('Oturum okuma uyarısı:', e);
    }
  }

  function adoptRecord(data) {
    const mediaUrl = m => (m.nativeFile ? `/__cam/media/${m.nativeFile}` : (m.blob ? URL.createObjectURL(m.blob) : ''));
    state.clusters = data.clusters.map(c => ({ ...c, photos: c.photos.map(p => ({ ...p, url: mediaUrl(p) })) }));
    state.videos = (data.videos || []).map(v => ({ ...v, url: mediaUrl(v) }));
    state.activeClusterId = data.activeClusterId || state.clusters[0].id;
    state.nextClusterNum = data.nextClusterNum || (state.clusters.length + 1);
    if (data.sweepGrid) state.sweepGrid = data.sweepGrid;
  }

  const emptyRecord = () => ({
    clusters: [{ id: 'c1', name: 'Küme 1: Ana Açı', photos: [], health: { level: 'root', label: 'İlk fotoğraf (Kök)' } }],
    activeClusterId: 'c1', nextClusterNum: 2, videos: [], sweepGrid: Logic.emptyGrid()
  });

  /* Shows another session on screen: an empty one or a stored room. */
  function useRecord(data) {
    for (const m of [...allPhotos(), ...state.videos]) if (m.url && m.url.startsWith('blob:')) URL.revokeObjectURL(m.url);
    state.loopClosed = false;
    state.startAzimuthDeg = null;
    state.recSpinDeg = 0;
    state.whipPanCount = 0;
    state.maxRecSpeed = 0;
    resetCaptureState();
    adoptRecord(data);
    setSceneNotes(data.scene || {});
    refreshCoverage();
    saveSession();
    renderUI();
    meterAfresh();
  }

  /* Another room has its own light and colour, and an empty one starts on the widest lens again. */
  function meterAfresh() {
    if (!isNativeCam2) return;
    state.autoLensDone = false;
    const lock = on => fetch(`/__cam/lock?on=${on}`, { method: 'POST' });
    // Off then on: "on" alone meters brightness again but keeps the white balance of the last room.
    if (cam2State.lockState !== 'off') lock(0).then(() => lock(1)).catch(() => {});
  }

  // Ceiling height, notes and mirrors describe one room, so they are stored with it and never carried to the next.
  const SCENE_FIELDS = [
    ['referenceScaleM', 'yakala_ref_scale_m', 'refScaleInput'], ['maxWallSpanM', 'yakala_wall_span_m', 'wallSpanInput'],
    ['sceneNote', 'yakala_scene_note', 'sceneNoteInput'], ['hasMirror', 'yakala_has_mirror', 'hasMirrorChk']
  ];
  const sceneNotes = () => Object.fromEntries(SCENE_FIELDS.map(([k]) => [k, state[k]]));

  function setSceneNotes(scene) {
    for (const [k, key, id] of SCENE_FIELDS) {
      const flag = k === 'hasMirror';
      state[k] = flag ? Boolean(scene[k]) : scene[k] || '';
      localStorage.setItem(key, flag ? (state[k] ? '1' : '0') : state[k]);
      if (flag) $(id).checked = state[k]; else $(id).value = state[k];
    }
  }

  /* Starts an empty room, or opens a stored one. The room on screen is stored in the same transaction that replaces it:
   * if the app is closed half way, either both happened or neither. Photo files are not touched. */
  async function switchRoom(openKey) {
    if (state.busy || state.recording) return false;
    state.busy = true;
    try {
      if (state.pending) discardPhoto(closeRetakePanel());
      const db = await openDB();
      const next = await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, 'readwrite'), store = tx.objectStore(STORE);
        let data = emptyRecord();
        if (allPhotos().length || state.videos.length) store.put({ ...sessionRecord(), scene: sceneNotes() }, `room:${Date.now()}`);
        if (openKey) {
          store.get(openKey).onsuccess = e => {
            data = e.target.result;
            if (!data) { tx.abort(); return; }
            store.put(data, 'current');
            store.delete(openKey);
          };
        } else {
          store.put(data, 'current');
        }
        tx.oncomplete = () => resolve(data);
        tx.onerror = tx.onabort = () => reject(tx.error || new Error('oda bulunamadı'));
      }).finally(() => db.close());
      useRecord(next);
      return true;
    } catch (e) {
      showToast(`Oda değiştirilemedi, çekimin yerinde: ${e.message || e}`, 3500);
      return false;
    } finally {
      state.busy = false;
    }
  }

  async function storedRooms() {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const rooms = [], req = db.transaction(STORE, 'readonly').objectStore(STORE).openCursor(IDBKeyRange.bound('room:', 'room;'), 'prev');
      req.onsuccess = () => {
        const c = req.result;
        if (!c) { resolve(rooms); return; }
        rooms.push({ key: c.key, photos: c.value.clusters.flatMap(x => x.photos), videos: c.value.videos || [] });
        c.continue();
      };
      req.onerror = () => reject(req.error);
    }).finally(() => db.close());
  }

  async function deleteRoom(room) {
    const db = await openDB();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).delete(room.key);
      tx.oncomplete = resolve;
      tx.onerror = tx.onabort = () => reject(tx.error);
    }).finally(() => db.close());
    deleteMedia([...room.photos, ...room.videos]);
  }

  function deleteMedia(items) {
    if (!isNativeCam2) return;
    for (const f of items.flatMap(m => [m.nativeFile, m.imuFile]).filter(Boolean)) {
      fetch(`/__cam/media/${encodeURIComponent(f)}`, { method: 'DELETE' }).catch(() => {});
    }
  }

  function describeShots(photos, videos) {
    const last = Math.max(0, ...[...photos, ...videos].map(s => Date.parse(s.ts) || 0));
    const when = last ? new Date(last).toLocaleString('tr-TR', { day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' }) : '';
    return [`${photos.length} fotoğraf`, videos.length && `${videos.length} video`, when].filter(Boolean).join(', ');
  }

  function askRoom(lead) {
    const thing = state.sceneType === 'object' ? ['nesne', 'nesneye'] : ['oda', 'odaya'];
    $('roomMsg').textContent = `${lead}: ${describeShots(allPhotos(), state.videos)}. Yeni ${thing[0]} mı çekeceksin?`.replace('nesne mı', 'nesne mi');
    $('roomNewBtn').textContent = `Yeni ${thing[0]}`;
    $('roomSameBtn').textContent = `Aynı ${thing[1]} devam`;
    state.asking = true;
    $('roomPanel').classList.remove('hidden');
    updateTourBar();
  }

  function closeRoomPanel() {
    state.asking = false;
    $('roomPanel').classList.add('hidden');
    updateTourBar();
  }

  /* On start and on return to the app: photos of an earlier room must not mix with the next one. */
  function askIfOldRoom() {
    if (state.asking || state.pending || state.busy || state.recording || document.querySelector('.modal:not(.hidden)')) return;
    if (Logic.isOldRoom([...allPhotos(), ...state.videos], Number(localStorage.getItem('yakala_same_room_at')), Date.now())) askRoom('Önceki çekim duruyor');
  }

  function roomUndecided() {
    if (state.asking) showToast('Önce yukarıdan seç: yeni mi, aynı mı?', 2200);
    return state.asking;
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

  const thumbUrl = p => (p.nativeFile ? `${p.url}?thumb=1` : p.url);

  /* Deleting takes two taps: the first one asks, a trembling second tap does not count, and the question expires. */
  function confirmTap(btn, ask, action) {
    const plain = btn.textContent;
    let timer = null, askedAt = 0;
    const rest = () => { timer = null; btn.textContent = plain; btn.classList.remove('armed'); };
    btn.onclick = () => {
      if (timer == null) {
        askedAt = Date.now();
        btn.textContent = ask();
        btn.classList.add('armed');
        timer = setTimeout(rest, 4000);
      } else if (Date.now() - askedAt >= 400) {
        clearTimeout(timer);
        rest();
        action();
      }
    };
  }

  function setAlert(msg, level = 'warn') {
    if (!msg) {
      alertBanner.classList.add('hidden');
    } else {
      alertBanner.className = `alert-banner ${level}`;
      if (alertBanner.textContent !== msg) alertBanner.textContent = msg;
    }
    updateTourBar();
  }

  // A message about the last photo stays long enough to be read before live hints return.
  function holdAlert(msg, level, ms) {
    state.holdAlertUntil = Date.now() + ms;
    setAlert(msg, level);
  }

  function showInstruction(instruction) {
    if (state.busy || state.pending || Date.now() < state.holdAlertUntil) return;
    if (instruction) setAlert(instruction.text, instruction.level);
    else if (state.loopClosed && state.recording) setAlert('Tur kapandı. Kaydı bitirebilirsin.', 'good');
    else setAlert('');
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
      state.aim = null;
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
    });

    window.addEventListener('deviceorientation', e => {
      if (e.gamma == null || e.beta == null) return;
      state.pitchDeg = Math.round(e.beta);
      state.tiltDeg = Math.round(e.gamma);
      state.alphaDeg = Math.round(e.alpha || 0);

      state.aim = Logic.lookFromEuler(e.alpha || 0, e.beta, e.gamma);
      const roll = state.aim.roll;
      state.gripMode = Math.abs(roll) > 60 ? 'yatay' : 'dikey';
      const lean = state.gripMode === 'dikey' ? roll : roll - Math.sign(roll) * 90;
      horizonBar.style.transform = `rotate(${-Math.max(-35, Math.min(35, lean))}deg)`;
      const absR = Math.abs(lean);
      horizonBar.className = 'horizon-bar ' + (absR > 22 ? 'danger' : absR > 10 ? 'warn' : '');

      if (state.recording) markSweep();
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

  function updateOverlapChip(v, lens) {
    let txt, cls;
    if (state.mode === 'photo') {
      const active = getActiveCluster();
      const same = active.photos.filter(p => Logic.lensOf(p) === lens);
      const h = Vision.assessClusterCompatibility(v, same, active.photos.length ? [] : state.clusters.filter(c => c.id !== active.id));
      txt = same.length ? `Bağıntı: %${Math.round(h.bestIntra * 100)}`
        : (h.bestBridge ? `Köprü: %${Math.round(h.bestBridge.score * 100)}` : 'İlk Kare');
      cls = h.level === 'good' || h.level === 'root' ? 'good' : h.level === 'warn' ? 'warn' : 'danger';
    } else {
      txt = v.textureScore < 18 ? 'Düz duvar' : `Doku: ${v.textureScore}`;
      cls = v.textureScore < 18 ? 'warn' : 'good';
    }
    if (overlapChip.textContent !== txt) overlapChip.textContent = txt;
    if (overlapChip.className !== `hud-chip ${cls}`) overlapChip.className = `hud-chip ${cls}`;
  }

  // Live viewfinder sharpness + cluster overlap check (~2.5 Hz)
  let liveLoopStarted = false;
  function startLiveLoop() {
    if (liveLoopStarted) return;
    liveLoopStarted = true;
    setInterval(() => {
      if (document.hidden || !state.cameraReady || videoEl.readyState < 2) return;
      const v = Vision.analyzeFrame(videoEl);
      sharpChip.textContent = `Netlik: ${v.sharpness}`;
      sharpChip.className = 'hud-chip ' + (v.sharpness < 35 ? 'danger' : v.sharpness < 65 ? 'warn' : 'good');
      updateOverlapChip(v, 'wide');
      const px = state.recording && state.prevLiveVision ? Vision.estimateParallaxHint(state.prevLiveVision, v) : null;
      if (px && !px.ok) setAlert('Görüntü çok hızlı kayıyor. Yavaşla.', 'danger');
      else showInstruction(Logic.pickInstruction({ vision: v, rotSpeed: state.rotSpeed, roll: state.aim?.roll }));
      paintDome();
      state.prevLiveVision = v;
    }, 420);
  }

  const newId = () => `p_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;

  function discardPhoto(photo) {
    if (photo.nativeFile) fetch(`/__cam/media/${encodeURIComponent(photo.nativeFile)}`, { method: 'DELETE' }).catch(() => {});
    if (photo.url?.startsWith('blob:')) URL.revokeObjectURL(photo.url);
  }

  function storePhoto(photo) {
    const active = getActiveCluster();
    if (!photo.name) {
      active.nextPhotoSeq = Math.max(active.nextPhotoSeq || 0, active.photos.length) + 1;
      photo.name = `img_${String(active.nextPhotoSeq).padStart(4, '0')}.jpg`;
    }
    for (const freed of Logic.relink(photo, allPhotos(), Matcher.links)) {
      freed.warnings = freed.warnings.filter(w => w !== 'kopuk_küme');
      freed.health = { ...freed.health, level: 'warn', label: 'Sonradan bağlandı' };
    }
    active.photos.push(photo);
    active.health = photo.health;
    state.tries = null;
    if (photo.source !== 'gallery') state.spin = Logic.spinState(state.spin, Logic.aimOf(photo), photo.telemetry.steps || 0);
    saveSession();
    refreshCoverage();
    renderUI();
  }

  /* Every photo goes through here: measure overlap, decide, then store it or ask for another try. */
  function submitPhoto(photo, capture) {
    const aim = Logic.aimOf(photo), lens = Logic.lensOf(photo), prior = allPhotos();
    photo.pass = Logic.passOf(state.sceneType, isNativeCam2 && cam2State.hasUltra, lens);
    const overlap = Logic.bestOverlap(photo.vision, aim, lens, prior, Matcher.links, Vision.compareDescriptors);
    photo.health = Logic.overlapHealth(overlap);
    if (photo.pass === 'detail' && (overlap.links == null || photo.health.level === 'danger')) {
      photo.health = { ...photo.health, level: overlap.links == null ? 'good' : 'warn', label: 'Ayrıntı karesi' };
    }
    const gate = Logic.gatePhoto({
      capture, vision: photo.vision, overlap,
      elev: aim && state.sceneType !== 'object' ? aim.elev : null,
      enforceOverlap: photo.pass === 'skeleton'
    });
    const has = r => gate.reasons.includes(r);
    photo.warnings = [
      (has('blur') || has('shake') || has('focus')) && 'bulanık',
      (has('shake') || photo.vision.motionBlur) && 'hareket_bulanikligi',
      photo.telemetry.rotSpeedDegS > 45 && 'hızlı_dönüş',
      has('overlap') && 'kopuk_küme',
      photo.vision.textureScore < 18 && 'düz_duvar',
      has('dark') && 'karanlık',
      has('hand') && 'el_kadrajda',
      has('feet') && 'ayak_kadrajda',
      capture.faces > 0 && 'insan_var'
    ].filter(Boolean);

    if (gate.ok || photo.source === 'gallery') {
      storePhoto(photo);
      if (photo.source === 'gallery' && gate.reasons.length) showToast(`Eklendi, ama: ${gate.message}`, 3200);
      else showToast(`Kaydedildi (${allPhotos().length}) • ${photo.health.label}`, 1800);
      return;
    }
    navigator.vibrate?.([70, 60, 70]);
    state.tries = Logic.nextTry(state.tries, aim, lens);
    if (has('dark') && isNativeCam2) fetch('/__cam/lock?on=1', { method: 'POST' }).catch(() => {});
    photo.gateReasons = gate.reasons;
    if (!state.tries.mayKeep) {
      discardPhoto(photo);
      holdAlert(gate.message, 'danger', 4500);
      return;
    }
    state.pending = photo;
    $('retakeMsg').textContent = gate.message;
    $('retakePanel').classList.remove('hidden');
    setAlert('');
  }

  function closeRetakePanel() {
    const photo = state.pending;
    state.pending = null;
    $('retakePanel').classList.add('hidden');
    updateTourBar();
    return photo;
  }

  function addPhotoBlob(blob, vision, source, size = {}) {
    submitPhoto({
      id: newId(),
      name: '',
      ts: new Date().toISOString(),
      source,
      blob,
      url: URL.createObjectURL(blob),
      vision,
      telemetry: {
        rotSpeedDegS: source === 'gallery' ? 0 : Math.round(state.rotSpeed),
        pitchDeg: state.pitchDeg,
        tiltDeg: state.tiltDeg,
        alphaDeg: state.alphaDeg,
        camAzDeg: source !== 'gallery' && state.aim ? Math.round(state.aim.az * 10) / 10 : undefined,
        camElevDeg: source !== 'gallery' && state.aim ? Math.round(state.aim.elev * 10) / 10 : undefined,
        camRollDeg: source !== 'gallery' && state.aim ? Math.round(state.aim.roll * 10) / 10 : undefined,
        grip: state.gripMode
      }
    }, size);
  }

  // Small live frames from the APK: warnings come before the shutter is pressed, not after.
  function startLiveFrames() {
    let seq = -1, seenAt = Date.now();
    const loop = async () => {
      const slow = cam2State.deviceTier === 'LITE' || (cam2State.thermalStatus || 0) >= 2;
      if (!document.hidden && !state.recording && !state.busy && !state.pending) {
        try {
          const r = await fetch('/__cam/frame', { cache: 'no-store' });
          const buf = r.ok ? await r.arrayBuffer() : null;
          const now = buf ? new DataView(buf).getInt32(0, true) : seq;
          if (now !== seq) {
            seq = now;
            seenAt = Date.now();
            state.prevLiveVision = Vision.analyzePlanes(new Uint8Array(buf, 4));
            updateOverlapChip(state.prevLiveVision, cam2State.lens);
          } else if (Date.now() - seenAt > 2000) {
            state.prevLiveVision = null; // stream not available on this phone: say nothing rather than something old
          }
        } catch (_) {}
      }
      setTimeout(loop, slow ? 500 : 250);
    };
    loop();
  }

  async function setLens(id) {
    const r = await fetch(`/__cam/lens?id=${id}`, { method: 'POST' });
    const st = await r.json();
    if (st.error) { showToast(st.error, 2600); return false; }
    Object.assign(cam2State, st);
    state.prevLiveVision = null;
    renderUI();
    updateTourBar();
    return true;
  }

  async function startNativeCam2Loop() {
    $('lensToggleBtn').classList.remove('hidden');
    $('lockToggleBtn').classList.remove('hidden');
    $('sensorPermBtn').classList.add('active');
    $('sensorBtnLbl').textContent = '400Hz';
    state.cameraReady = true;
    state.sensorsEnabled = true;
    renderUI();
    startLiveFrames();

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

          state.aim = { az: st.camAzDeg || 0, elev: st.camElevDeg || 0, roll: st.camRollDeg || 0 };
          state.gripMode = Math.abs(state.aim.roll) > 60 ? 'yatay' : 'dikey';
          if (state.recording) markSweep();
          paintDome();

          // Widest lens first: it builds the skeleton that every detail photo hangs on.
          if (!state.autoLensDone && st.active && st.exposureMs > 0) {
            state.autoLensDone = true;
            if (state.sceneType === 'space' && st.hasUltra && st.lens === 'wide' && !allPhotos().length) setLens('ultra').catch(() => {});
          }

          // Anti-spin parallax coach using REAL elapsed dt (fixes 0.25s vs 0.38s poll undercount!)
          const nowSpinMs = Date.now();
          const dtSec = state.lastSpinTickTs ? Math.min(1.5, Math.max(0.05, (nowSpinMs - state.lastSpinTickTs) / 1000)) : 0.38;
          state.lastSpinTickTs = nowSpinMs;
          if (state.recording) {
            state.recSpinDeg = (state.recSpinDeg || 0) + (state.rotSpeed || 0) * dtSec;
          } else {
            state.recSpinDeg = 0;
          }

          if (state.recording && state.startAzimuthDeg != null) {
            const recElapsed = (Date.now() - state.recStartTs) / 1000;
            if (!state.loopClosed && recElapsed >= 12 && angDiffDeg(st.azimuthDeg || 0, state.startAzimuthDeg) < 18) {
              state.loopClosed = true;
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
          setTxt($('lockToggleBtn'), st.lockState === 'off' ? '🔓' : (st.locked ? '🔒' : '…'));
          $('lockToggleBtn').classList.toggle('active', st.lockState !== 'off');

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

          const roll = state.gripMode === 'dikey' ? state.aim.roll : state.aim.roll - Math.sign(state.aim.roll) * 90;
          const rotTf = `rotate(${-Math.max(-35, Math.min(35, roll))}deg)`;
          if (horizonBar.style.transform !== rotTf) horizonBar.style.transform = rotTf;
          const absR = Math.abs(roll);
          setCls(horizonBar, 'horizon-bar ' + (absR > 22 ? 'danger' : absR > 10 ? 'warn' : ''));

          const photoMode = state.mode === 'photo' && !state.recording;
          const inSpace = state.sceneType === 'space';
          showInstruction(Logic.pickInstruction({
            rotSpeed: state.rotSpeed,
            thermal: st.thermalStatus || 0,
            vision: photoMode ? state.prevLiveVision : null,
            distanceM: dM,
            feet: photoMode && inSpace && Logic.feetInFrame(state.aim.elev, Logic.halfFov(st.photoW, st.photoH, st.fxPx)),
            faces: photoMode ? st.faces : 0,
            dark: photoMode && st.tooDark,
            brace: photoMode && st.planBrace,
            spin: photoMode ? inSpace && Logic.spinWarning(state.spin, st.steps || 0, state.aim)
              : state.recording && state.recSpinDeg > 90 && (st.walkSteps || 0) < 2,
            roll,
            error: st.lastError
          }));
        }
      } catch (_) {}
      setTimeout(tick, state.recording ? 380 : 500);
    };
    tick();
  }

  async function takeNativePhoto() {
    if (state.busy) return;
    state.busy = true;
    shutterBtn.classList.add('busy');
    state.holdAlertUntil = 0;
    setAlert('Sabit tut…', 'good');
    try {
      const r = await fetch('/__cam/photo?smart=1', { method: 'POST' });
      const d = await r.json();
      if (!d.ok) { holdAlert(d.error || 'Çekim olmadı, tekrar dene.', 'warn', 3000); return; }
      const im = new Image();
      await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = d.url; });
      const vision = { ...Vision.analyzeFrame(im), features: Matcher.fromImage(im), sharpness: d.sharpness, meanLuma: d.meanLuma };
      im.onload = null; im.onerror = null; im.src = '';
      submitPhoto({
        id: newId(),
        name: d.filename,
        nativeFile: d.filename,
        ts: new Date().toISOString(),
        source: 'camera2',
        url: d.url,
        vision,
        intrinsics: {
          width: d.width, height: d.height, focalMm: d.focalMm, fxPx: d.fxPx, fyPx: d.fyPx, sensorW: d.sensorW, sensorH: d.sensorH,
          lens: d.lens, locked: d.locked, focusDistance: d.focusDistance, iso: d.iso, exposureNs: d.exposureNs,
          awbGains: d.awbGains, exposureZone: d.exposureZone, ois: d.ois
        },
        capture: {
          exposureMode: d.exposureMode, brace: d.brace, underEv: d.underEv, focus: d.focus, isp: d.isp, burst: d.burst,
          motionBlurPx: d.motionBlurPx, edgeN: d.edgeN, edgeW20: d.edgeW20, edgeW50: d.edgeW50, edgeWorst: d.edgeWorst,
          meanLuma: d.meanLuma, darkShare: d.darkShare, clipShare: d.clipShare, faces: d.faces, exifOrientation: d.exifOrientation
        },
        telemetry: {
          rotSpeedDegS: Math.round(Math.max(0, d.gyroDegS || 0)), pitchDeg: Math.round(d.pitchDeg || 0), tiltDeg: Math.round(d.tiltDeg || 0),
          alphaDeg: state.alphaDeg, camAzDeg: d.camAzDeg, camElevDeg: d.camElevDeg, camRollDeg: d.camRollDeg, steps: d.steps, grip: state.gripMode
        }
      }, d);
    } catch (err) {
      holdAlert(`Çekim hatası: ${err.message || 'fotoğraf okunamadı'}`, 'warn', 3000);
    } finally {
      state.busy = false;
      shutterBtn.classList.remove('busy');
      if (Date.now() >= state.holdAlertUntil) setAlert('');
    }
  }

  async function takePhoto() {
    if (state.pending) discardPhoto(closeRetakePanel());
    if (isNativeCam2) return takeNativePhoto();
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
    const vision = { ...Vision.analyzeFrame(captureCanvas), features: Matcher.fromImage(captureCanvas) };
    const blob = await new Promise(res => captureCanvas.toBlob(res, 'image/jpeg', 0.92));
    addPhotoBlob(blob, vision, 'camera', { width: vw, height: vh });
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
          const vision = { ...Vision.analyzeFrame(img), features: Matcher.fromImage(img) };
          addPhotoBlob(file, vision, 'gallery');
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

    // Ghost overlay: last photo of the active cluster, unless another lens took it (its size would mislead the aim)
    const lastPhoto = active.photos[active.photos.length - 1];
    const ghostPhoto = lastPhoto && (!isNativeCam2 || Logic.lensOf(lastPhoto) === cam2State.lens) ? lastPhoto : null;
    if (state.mode === 'photo' && state.ghostEnabled && ghostPhoto && state.cameraReady) {
      ghostEl.src = ghostPhoto.url;
      ghostEl.classList.remove('hidden');
    } else {
      ghostEl.classList.add('hidden');
    }

    // Last thumbnail button
    if (lastPhoto) {
      lastThumbImg.src = thumbUrl(lastPhoto);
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
        item.innerHTML = `<img src="${escHtml(thumbUrl(p))}" alt="" loading="lazy" decoding="async" /><span class="gal-tag">${tag}</span>`;
        const del = document.createElement('button');
        del.className = 'gal-del';
        del.textContent = '×';
        confirmTap(del, () => 'Sil?', () => {
          discardPhoto(p);
          c.photos.splice(idx, 1);
          if (!c.photos.length) c.health = { level: 'warn', label: 'Boş küme — köprü kare çek!' };
          saveSession();
          refreshCoverage();
          renderGalleryModal();
          renderUI();
        });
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
        confirmTap(del, () => 'Emin misin?', () => {
          if (isNativeCam2 && v.nativeFile) fetch(`/__cam/media/${encodeURIComponent(v.nativeFile)}`, { method: 'DELETE' }).catch(() => {});
          if (isNativeCam2 && v.imuFile) fetch(`/__cam/media/${encodeURIComponent(v.imuFile)}`, { method: 'DELETE' }).catch(() => {});
          if (v.url && v.url.startsWith('blob:')) URL.revokeObjectURL(v.url);
          state.videos.splice(idx, 1); saveSession(); renderGalleryModal(); renderUI();
        });
        row.appendChild(del);
        vbox.appendChild(row);
      });
      body.appendChild(vbox);
    }
  }

  async function renderRoomList() {
    const list = $('roomList');
    const rooms = await storedRooms().catch(() => []);
    list.innerHTML = '';
    for (const room of rooms) {
      const row = document.createElement('div'), name = document.createElement('span'), open = document.createElement('button'), del = document.createElement('button');
      row.className = 'room-row';
      name.textContent = describeShots(room.photos, room.videos);
      open.type = del.type = 'button';
      open.className = 'btn-secondary';
      open.textContent = 'Aç';
      open.onclick = async () => { if (await switchRoom(room.key)) { renderShareModal(); showToast('Oda açıldı. Şimdi gönderebilirsin.', 2400); } };
      del.className = 'btn-secondary';
      del.textContent = 'Sil';
      confirmTap(del, () => 'Emin misin?', () => deleteRoom(room).then(renderRoomList, () => showToast('Silinemedi.')));
      row.append(name, open, del);
      list.appendChild(row);
    }
  }

  function renderShareModal() {
    renderRoomList();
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
    const gaps = totalPhotos || state.videos.length ? Logic.coverageGaps(state.coverage.grid, state.coverage.startAz) : [];
    const todo = gaps.map(g => g.text);
    if (state.sceneType === 'space' && !state.videos.length && totalPhotos && totalPhotos < Logic.ROOM_GOAL) {
      todo.unshift(`Oda için ${Logic.ROOM_GOAL} kare hedefle: şu an ${totalPhotos}`);
    }
    if (todo.length) {
      msgs.push(`<strong>Göndermeden önce eksikleri çek:</strong><br/>${todo.map(x => `• ${escHtml(x)}`).join('<br/>')}`);
    }
    msgs.push(state.sceneType === 'object'
      ? '🍾 Mod: <strong>MODEL (Tek Nesne / Şişe)</strong> — Colab arka planı otomatik silip nesneyi 3D çıkarır.'
      : '🏛 Mod: <strong>MEKAN (Oda / Koridor / Müze)</strong> — Tam oda geometrisi + ışın oyması + eksik görsel kartları aktif.');
    if (skippedStale) msgs.push(`🧹 ${skippedStale} adet 6 saatten eski video yeni fotoğraf oturumunu bozmamak için paketten otomatik hariç tutuldu.`);
    if (weakClusters.length) msgs.push(`⚠️ Zayıf/kopuk küme: ${weakClusters.map(c => escHtml(c.name)).join(', ')}. Göndermeden önce ortak açıdan 1 köprü fotoğrafı çekersen 3D birleşme çok daha temiz olur.`);
    if (blurry) msgs.push(`⚠️ ${blurry} bulanık fotoğraf zorla saklandı (PC/Colab hattı eleyebilir).`);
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
    const { grid, startAz } = state.coverage;
    const counts = Logic.countGrid(grid);
    const { active: exportVideos } = getActiveVideosForExport();
    return {
      app: 'Hibrit-3D-Yakala',
      version: isNativeCam2 ? '3.6-camera2' : '3.6',
      sceneType: state.sceneType,
      createdAt: new Date().toISOString(),
      ring360FilledSectors: counts.rows[1],
      domeFilledCells: counts.strong,
      domeWeakCells: counts.weak,
      coverage: {
        rows: ['ceiling', 'eye', 'floor'], sectorDeg: 30, cells: grid,
        startAzDeg: startAz == null ? undefined : Math.round(startAz),
        missing: Logic.coverageGaps(grid, startAz).map(g => g.text)
      },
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
          hasOis: Boolean(dp.hasOis) || (dp.lenses || []).some(l => l.ois),
          lenses: dp.lenses?.length ? dp.lenses : undefined,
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
          pass: p.pass || undefined,
          capture: p.capture || undefined,
          forcedKeep: p.forcedKeep || undefined,
          gateReasons: p.gateReasons || undefined,
          unlinked: p.unlinked || undefined,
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
    updateTourBar();
  };
  $('modeVideoBtn').onclick = () => {
    state.mode = 'video';
    $('modeVideoBtn').classList.add('active');
    $('modePhotoBtn').classList.remove('active');
    $('videoInfoPanel').classList.remove('hidden');
    $('photoClusterPanel').classList.add('hidden');
    shutterBtn.classList.add('video-mode');
    if (state.pending) discardPhoto(closeRetakePanel());
    renderUI();
    updateTourBar();
  };

  $('startCameraBtn').onclick = startCamera;
  $('sensorPermBtn').onclick = enableSensors;
  $('shutterBtn').onclick = () => {
    if (roomUndecided()) return;
    if (state.mode === 'photo') takePhoto(); else toggleVideoRecord();
  };
  $('roomNewBtn').onclick = async () => {
    if (await switchRoom()) { closeRoomPanel(); showToast('Yeni oda başladı. Eskisi Paylaş ekranında duruyor.', 3000); }
  };
  $('roomSameBtn').onclick = () => {
    localStorage.setItem('yakala_same_room_at', String(Date.now()));
    closeRoomPanel();
  };
  $('newRoomBtn').onclick = async () => {
    if (!allPhotos().length && !state.videos.length) { showToast('Bu oda zaten boş, çekmeye başlayabilirsin.'); return; }
    if (await switchRoom()) { $('shareModal').classList.add('hidden'); showToast('Yeni oda başladı. Eskisi Paylaş ekranında duruyor.', 3000); }
  };
  document.addEventListener('visibilitychange', () => { if (!document.hidden) askIfOldRoom(); });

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
        if (isNativeCam2 && cam2State.lens === 'ultra') setLens('wide').catch(() => {});
      } else {
        if (isNativeCam2 && cam2State.hasUltra && cam2State.lens === 'wide' && !allPhotos().length) setLens('ultra').catch(() => {});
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
      if (state.tourEnabled) enableSensors();
      updateTourBar();
    };
  }
  $('tourBar').onclick = () => {
    const action = $('tourBar').dataset.action;
    if (action === 'room') askRoom('Bu oda tamam');
    else if (action && isNativeCam2 && !state.busy) setLens(action).catch(() => {});
  };
  $('retakeBtn').onclick = () => takePhoto();
  $('retakeKeepBtn').onclick = () => {
    const photo = closeRetakePanel();
    if (!photo) return;
    photo.forcedKeep = true;
    if (photo.gateReasons.includes('overlap')) photo.unlinked = true;
    storePhoto(photo);
    showToast(`Saklandı (${allPhotos().length}), ama kalite düşük.`, 2200);
  };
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
    if (await setLens(next)) {
      showToast(next === 'ultra' ? 'Geniş lens 0.6x' : next === 'tele' ? `Telefoto ${cam2State.teleZoomRatio || 2}x` : 'Ana lens 1x', 1600);
    }
  };
  if ($('deviceTierBtn')) {
    $('deviceTierBtn').onclick = () => {
      renderDeviceModal();
      $('deviceModal')?.classList.remove('hidden');
    };
  }
  $('lockToggleBtn').onclick = async () => {
    if (!isNativeCam2) return;
    const on = cam2State.lockState === 'off';
    const r = await fetch(`/__cam/lock?on=${on ? 1 : 0}`, { method: 'POST' });
    Object.assign(cam2State, await r.json());
    showToast(on ? 'Işık ve renk oturunca kilitlenecek (odak serbest)' : 'Işık ve renk kilidi kapandı', 2000);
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

  $('fallbackFileInput').onchange = $('quickImportInput').onchange = e => {
    if (!roomUndecided()) handleFileImport([...e.target.files]);
    e.target.value = '';
  };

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

  confirmTap($('clearSessionBtn'), () => `${allPhotos().length} fotoğraf ve ${state.videos.length} video silinecek. Silmek için tekrar bas.`, () => {
    if (state.pending) discardPhoto(closeRetakePanel());
    deleteMedia([...allPhotos(), ...state.videos]);
    useRecord(emptyRecord());
    $('shareModal').classList.add('hidden');
    showToast('🗑️ Bu çekim silindi.');
  });

  // Register Service Worker for offline installable PWA (skip inside native APK loopback)
  if (!isNativeApk && 'serviceWorker' in navigator && /^https?:$/.test(location.protocol)) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  // Boot
  $('tourToggleBtn')?.classList.toggle('active', state.tourEnabled);
  loadSession().then(() => {
    refreshCoverage();
    renderUI();
    if (isNativeCam2) startNativeCam2Loop();
    else updateDeviceTierPill(getActiveDeviceProfile());
    askIfOldRoom();
  });
})();
