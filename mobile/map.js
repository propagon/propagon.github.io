// The city map: buildings, antenna, receivers, signal paths and the coverage picture.
// One finger moves the map or drags a marker, two fingers zoom, a tap places or picks.
import { ramp } from './charts.js';

export const KIND_COLOR = { LOS: '#ffffff', reflection: '#4b9dff', diffraction: '#ff8a4c', scattering: '#2cc7a4', penetration: '#c79bff', 'random cluster': '#8d96a3', statistical: '#8d96a3', cluster: '#8d96a3' };
const HIT = 26;                                  // finger-sized target around a marker (px)

export class CityMap {
  /** on: {tap(xy), pick(i), move(kind, i, xy), read(dbm | null, xy)} */
  constructor(canvas, on) {
    Object.assign(this, { cv: canvas, on, map: null, tx: null, rx: [], sel: 0, rays: [], cov: null, inset: { top: 0, bottom: 0 } });
    this.c = canvas.getContext('2d');
    this.view = { x: 0, y: 0, k: 1 };              // centre (m) and pixels per metre
    this.ptr = new Map();
    canvas.addEventListener('pointerdown', e => this.down(e));
    canvas.addEventListener('pointermove', e => this.moved(e));
    ['pointerup', 'pointercancel'].forEach(n => canvas.addEventListener(n, e => this.up(e)));
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(-e.deltaY / 400), e.offsetX, e.offsetY); }, { passive: false });
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }
  resize() {
    const d = Math.min(3, devicePixelRatio || 1), { clientWidth: w, clientHeight: h } = this.cv;
    if (!w || !h) return;
    this.cv.width = w * d; this.cv.height = h * d; this.d = d; this.w = w; this.h = h;
    if (this.map && !this.touched) this.fit(); else this.draw();
  }
  setMap(m) { this.map = m; this.touched = false; this.setCoverage(null); this.rays = []; this.fit(); }
  fit() {
    if (!this.map || !this.w) return;
    const [x0, x1, y0, y1] = this.map.extent, { top, bottom } = this.inset, h = Math.max(80, this.h - top - bottom);
    const k = Math.min(this.w / (x1 - x0), h / (y1 - y0)) * 0.96;
    this.view = { k, x: (x0 + x1) / 2, y: (y0 + y1) / 2 - (bottom - top) / 2 / k };
    this.draw();
  }
  X(x) { return this.w / 2 + (x - this.view.x) * this.view.k; }
  Y(y) { return this.h / 2 - (y - this.view.y) * this.view.k; }
  at(px, py) { return [this.view.x + (px - this.w / 2) / this.view.k, this.view.y - (py - this.h / 2) / this.view.k]; }
  inside([x, y]) { const e = this.map.extent; return x >= e[0] && x <= e[1] && y >= e[2] && y <= e[3]; }
  /** The building that covers a point, or undefined. */
  building([x, y]) {
    return this.map.buildings.find(b => { let on = false; for (let i = 0, j = b.x.length - 1; i < b.x.length; j = i++) if ((b.y[i] > y) !== (b.y[j] > y) && x < (b.x[j] - b.x[i]) * (y - b.y[i]) / (b.y[j] - b.y[i]) + b.x[i]) on = !on; return on; });
  }
  zoom(f, px, py) {
    const [x, y] = this.at(px, py), v = this.view;
    v.k = Math.max(0.15, Math.min(30, v.k * f));
    v.x = x - (px - this.w / 2) / v.k; v.y = y + (py - this.h / 2) / v.k;
    this.touched = true; this.queue();
  }
  setCoverage(cov) {
    this.cov = cov; this.covImg = null;
    if (cov) {
      const nx = cov.x.length, ny = cov.y.length, vals = cov.z.flat().filter(v => v != null).sort((a, b) => a - b);
      cov.hi = vals.length ? vals[Math.floor(vals.length * 0.99)] : -60;
      cov.lo = Math.max(cov.hi - 90, vals.length ? vals[Math.floor(vals.length * 0.03)] : -120);
      const i = document.createElement('canvas'); i.width = nx; i.height = ny;
      const c = i.getContext('2d'), im = c.createImageData(nx, ny);
      cov.z.forEach((row, r) => row.forEach((v, q) => im.data.set(v == null ? [0, 0, 0, 0] : [...ramp((v - cov.lo) / (cov.hi - cov.lo || 1)), 235], ((ny - 1 - r) * nx + q) * 4)));
      c.putImageData(im, 0, 0); this.covImg = i;
    }
    this.queue();
  }
  covAt([x, y]) {
    const { x: gx, y: gy, z, indoor } = this.cov, i = Math.round((x - gx[0]) / (gx[1] - gx[0])), j = Math.round((y - gy[0]) / (gy[1] - gy[0]));
    return i < 0 || j < 0 || i >= gx.length || j >= gy.length ? null : { dbm: z[j][i], indoor: indoor[j][i] };
  }
  hit(px, py) {
    const near = (p, r) => p && Math.hypot(this.X(p[0]) - px, this.Y(p[1]) - py) < r;
    let best = null, bd = HIT;
    (this.cov ? [] : this.rx).forEach((p, i) => { const d = Math.hypot(this.X(p[0]) - px, this.Y(p[1]) - py); if (d < bd) { bd = d; best = ['rx', i]; } });
    if (near(this.tx, bd)) best = ['tx', 0];
    return best;
  }
  down(e) {
    if (!this.map) return;
    try { this.cv.setPointerCapture(e.pointerId); } catch { /* the finger is already up */ }
    this.ptr.set(e.pointerId, [e.offsetX, e.offsetY]);
    if (this.ptr.size === 1) this.g = { x: e.offsetX, y: e.offsetY, hit: this.hit(e.offsetX, e.offsetY), moved: false };
    else if (this.g) { this.g.moved = true; this.g.hit = null; }
  }
  moved(e) {
    const last = this.ptr.get(e.pointerId);
    if (!last || !this.g) return;
    const now = [e.offsetX, e.offsetY];
    if (this.ptr.size === 2) {
      const other = [...this.ptr.entries()].find(([k]) => k !== e.pointerId)[1];
      const d0 = Math.hypot(last[0] - other[0], last[1] - other[1]), d1 = Math.hypot(now[0] - other[0], now[1] - other[1]);
      this.view.x -= (now[0] - last[0]) / 2 / this.view.k; this.view.y += (now[1] - last[1]) / 2 / this.view.k;
      if (d0 > 8) this.zoom(d1 / d0, (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
    } else {
      if (!this.g.moved && Math.hypot(now[0] - this.g.x, now[1] - this.g.y) > 7) this.g.moved = true;
      if (this.g.moved && this.g.hit) {
        const p = this.at(...now), q = this.map.extent;
        const c = [Math.max(q[0], Math.min(q[1], p[0])), Math.max(q[2], Math.min(q[3], p[1]))].map(v => Math.round(v * 10) / 10);
        if (this.g.hit[0] === 'tx') this.tx = c; else this.rx[this.g.hit[1]] = c;
        if (!this.g.told) { this.g.told = true; this.on.move(...this.g.hit, c, false); }
        this.g.to = c; this.queue();
      } else if (this.g.moved) {
        this.view.x -= (now[0] - last[0]) / this.view.k; this.view.y += (now[1] - last[1]) / this.view.k;
        this.touched = true; this.queue();
      }
    }
    this.ptr.set(e.pointerId, now);
  }
  up(e) {
    if (!this.ptr.delete(e.pointerId) || this.ptr.size || !this.g) return;
    const g = this.g; this.g = null;
    if (e.type === 'pointercancel') { if (g.to) this.on.move(...g.hit, g.to, true); return; }
    if (g.moved) { if (g.to) this.on.move(...g.hit, g.to, true); return; }
    const p = this.at(g.x, g.y).map(v => Math.round(v * 10) / 10);
    if (this.cov && !g.hit) { this.readAt = p; this.on.read(this.covAt(p), p); this.queue(); return; }
    if (g.hit) { if (g.hit[0] === 'rx') this.on.pick(g.hit[1]); return; }
    if (this.inside(p)) this.on.tap(p);
  }
  queue() { this.raf ||= requestAnimationFrame(() => { this.raf = 0; this.draw(); }); }
  draw() {
    const { c, w, h, d } = this;
    if (!w) return;
    c.setTransform(d, 0, 0, d, 0, 0); c.fillStyle = '#05070a'; c.fillRect(0, 0, w, h);
    if (!this.map) return;
    const X = x => this.X(x), Y = y => this.Y(y), [x0, x1, y0, y1] = this.map.extent, k = this.view.k;
    c.fillStyle = '#10141b'; c.fillRect(X(x0), Y(y1), (x1 - x0) * k, (y1 - y0) * k);
    if (this.covImg) {
      const { x, y } = this.cov, sx = x[1] - x[0], sy = y[1] - y[0];
      c.imageSmoothingEnabled = false;
      c.drawImage(this.covImg, X(x[0] - sx / 2), Y(y.at(-1) + sy / 2), (x.at(-1) - x[0] + sx) * k, (y.at(-1) - y[0] + sy) * k);
    }
    const top = Math.max(...this.map.buildings.map(b => b.h), 1);
    c.lineWidth = 1;
    for (const b of this.map.buildings) {
      const g = Math.round(44 + 74 * Math.sqrt(b.h / top));
      c.beginPath(); b.x.forEach((v, i) => c[i ? 'lineTo' : 'moveTo'](X(v), Y(b.y[i]))); c.closePath();
      c.fillStyle = `rgb(${g},${g + 5},${g + 13})`; c.fill(); c.strokeStyle = '#8992a0'; c.stroke();
      const bw = (Math.max(...b.x) - Math.min(...b.x)) * k, bh = (Math.max(...b.y) - Math.min(...b.y)) * k;
      if (bw > 44 && bh > 22) { c.fillStyle = '#dfe4ea'; c.font = '500 11px Barlow, sans-serif'; c.textAlign = 'center'; c.fillText(`${Math.round(b.h)} m`, X((Math.max(...b.x) + Math.min(...b.x)) / 2), Y((Math.max(...b.y) + Math.min(...b.y)) / 2) + 4); }
    }
    const best = Math.max(...this.rays.map(r => r.db), -400);
    c.lineJoin = 'round';
    [...this.rays].reverse().forEach(r => {
      if (r.pts.length < 2) return;
      const a = Math.max(0.12, 1 - (best - r.db) / 45);
      c.globalAlpha = a; c.strokeStyle = KIND_COLOR[r.kind] || '#8d96a3'; c.lineWidth = 1 + 1.6 * a;
      c.beginPath(); r.pts.forEach((p, i) => c[i ? 'lineTo' : 'moveTo'](X(p[0]), Y(p[1]))); c.stroke();
    });
    c.globalAlpha = 1;
    if (this.map.me) { c.beginPath(); c.arc(X(this.map.me[0]), Y(this.map.me[1]), 5, 0, 7); c.fillStyle = '#2cc7a4'; c.fill(); c.strokeStyle = '#05070a'; c.lineWidth = 2; c.stroke(); }
    if (!this.cov) this.rx.forEach((p, i) => {
      const on = i === this.sel;
      c.beginPath(); c.arc(X(p[0]), Y(p[1]), on ? 13 : 11, 0, 7); c.fillStyle = on ? '#1f6fe0' : '#0f2f5e'; c.fill();
      c.lineWidth = on ? 2.5 : 1.5; c.strokeStyle = '#fff'; c.stroke();
      c.fillStyle = '#fff'; c.font = '600 12px Barlow, sans-serif'; c.textAlign = 'center'; c.fillText(String(i + 1), X(p[0]), Y(p[1]) + 4);
    });
    if (this.cov && this.readAt) { c.beginPath(); c.arc(X(this.readAt[0]), Y(this.readAt[1]), 7, 0, 7); c.lineWidth = 2; c.strokeStyle = '#fff'; c.stroke(); }
    if (this.tx) {                                  // antenna: white disc with a mast
      const x = X(this.tx[0]), y = Y(this.tx[1]);
      c.beginPath(); c.arc(x, y, 14, 0, 7); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = '#05070a'; c.lineWidth = 2; c.stroke();
      c.beginPath(); c.moveTo(x, y + 8); c.lineTo(x, y - 2); c.moveTo(x - 4, y + 8); c.lineTo(x + 4, y + 8); c.stroke();
      c.beginPath(); c.arc(x, y - 3, 1.5, 0, 7); c.fillStyle = '#05070a'; c.fill();
      [4, 7].forEach(r => { c.lineWidth = 1.5; c.beginPath(); c.arc(x, y - 3, r, -0.8, 0.8); c.stroke(); c.beginPath(); c.arc(x, y - 3, r, Math.PI - 0.8, Math.PI + 0.8); c.stroke(); });
    }
    if (k > 0) {                                   // scale bar
      const L = [5, 10, 20, 50, 100, 200, 500].find(v => v * k > 48) || 1000, y = this.inset.top + 14, x = 16;
      c.strokeStyle = '#c9ced6'; c.lineWidth = 2; c.beginPath(); c.moveTo(x, y); c.lineTo(x + L * k, y); c.stroke();
      c.fillStyle = '#c9ced6'; c.font = '500 12px Barlow, sans-serif'; c.textAlign = 'left'; c.fillText(`${L} m`, x + L * k + 6, y + 4);
    }
  }
}
