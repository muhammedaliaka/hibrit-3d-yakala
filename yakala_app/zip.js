/* Zero-dependency pure JS ZIP writer (STORE method — perfect for already-compressed JPEG/WebM/MP4). */
window.ZipBuilder = class ZipBuilder {
  constructor() {
    this.entries = [];
    this.seenNames = new Set();
    this.encoder = new TextEncoder();
  }

  static _crcTable() {
    if (this._table) return this._table;
    const t = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      t[i] = c >>> 0;
    }
    this._table = t;
    return t;
  }

  static crc32(bytes) {
    const t = this._crcTable();
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = t[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  addBytes(name, uint8) {
    let finalName = String(name || 'item.bin');
    if (this.seenNames.has(finalName)) {
      const dot = finalName.lastIndexOf('.');
      const stem = dot > 0 ? finalName.slice(0, dot) : finalName;
      const ext = dot > 0 ? finalName.slice(dot) : '';
      let k = 2;
      while (this.seenNames.has(`${stem}_${k}${ext}`)) k++;
      finalName = `${stem}_${k}${ext}`;
    }
    this.seenNames.add(finalName);
    this.entries.push({ nameBytes: this.encoder.encode(finalName), data: uint8, crc: ZipBuilder.crc32(uint8) });
  }

  addText(name, text) {
    this.addBytes(name, this.encoder.encode(text));
  }

  async addBlob(name, blob) {
    const buf = new Uint8Array(await blob.arrayBuffer());
    this.addBytes(name, buf);
  }

  build() {
    const parts = [];
    const central = [];
    let offset = 0;

    for (const e of this.entries) {
      const nl = e.nameBytes.length;
      const dl = e.data.length;

      // Local file header (30 bytes + name)
      const lh = new Uint8Array(30 + nl);
      const lv = new DataView(lh.buffer);
      lv.setUint32(0, 0x04034b50, true);
      lv.setUint16(4, 20, true);
      lv.setUint16(6, 0x0800, true); // UTF-8
      lv.setUint16(8, 0, true);      // STORE
      lv.setUint16(10, 0, true);
      lv.setUint16(12, 0x5421, true);
      lv.setUint32(14, e.crc, true);
      lv.setUint32(18, dl, true);
      lv.setUint32(22, dl, true);
      lv.setUint16(26, nl, true);
      lv.setUint16(28, 0, true);
      lh.set(e.nameBytes, 30);

      parts.push(lh, e.data);

      // Central directory header (46 bytes + name)
      const ch = new Uint8Array(46 + nl);
      const cv = new DataView(ch.buffer);
      cv.setUint32(0, 0x02014b50, true);
      cv.setUint16(4, 20, true);
      cv.setUint16(6, 20, true);
      cv.setUint16(8, 0x0800, true);
      cv.setUint16(10, 0, true);
      cv.setUint16(12, 0, true);
      cv.setUint16(14, 0x5421, true);
      cv.setUint32(16, e.crc, true);
      cv.setUint32(20, dl, true);
      cv.setUint32(24, dl, true);
      cv.setUint16(28, nl, true);
      cv.setUint16(30, 0, true);
      cv.setUint16(32, 0, true);
      cv.setUint16(34, 0, true);
      cv.setUint16(36, 0, true);
      cv.setUint32(38, 0, true);
      cv.setUint32(42, offset, true);
      ch.set(e.nameBytes, 46);
      central.push(ch);

      offset += lh.length + dl;
    }

    const cdStart = offset;
    let cdSize = 0;
    for (const c of central) { parts.push(c); cdSize += c.length; }

    const end = new Uint8Array(22);
    const ev = new DataView(end.buffer);
    ev.setUint32(0, 0x06054b50, true);
    ev.setUint16(4, 0, true);
    ev.setUint16(6, 0, true);
    ev.setUint16(8, this.entries.length, true);
    ev.setUint16(10, this.entries.length, true);
    ev.setUint32(12, cdSize, true);
    ev.setUint32(16, cdStart, true);
    ev.setUint16(20, 0, true);
    parts.push(end);

    return new Blob(parts, { type: 'application/zip' });
  }
};
