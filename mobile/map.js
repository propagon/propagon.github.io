// The city in 3D: buildings with shadows, antenna, receivers, signal paths and the coverage picture.
// Drawn with WebGL; the markers are drawn on a second canvas on top, so they stay sharp and readable.
// One finger moves the map or drags a marker, two fingers zoom, turn and tilt, a tap places or picks.
import { KIND_COLOR, isDark, ramp } from './charts.js';

const HIT = 28;                                  // finger-sized target around a marker (px)
const FOV = 1 / Math.tan(0.30), UE = 1.5;        // lens, and the height of a receiver (m)
const LIGHT = [0.62, -0.42];                     // how far a shadow reaches per metre of height
const LOOK = {
  light: { sky: '#dfe5ec', ground: '#f3f4f6', wall: '#d3d8df', roof: '#ffffff', edge: '#a9b1bd', shadow: [0.12, 0.17, 0.27, 0.16], pin: '#ffffff', ink: '#1c1c1e' },
  dark: { sky: '#0a0d13', ground: '#161b24', wall: '#2f3744', roof: '#4a5465', edge: '#6d788a', shadow: [0, 0, 0, 0.42], pin: '#ffffff', ink: '#1c1c1e' },
};
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);

const VS_SOLID = `attribute vec3 p; attribute vec3 n; uniform mat4 m; uniform vec4 shade; varying vec3 vn; varying float vz;
void main() { vec3 q = p; if (shade.w > .5) q = vec3(p.xy + shade.xy * p.z, .05); vn = n; vz = p.z; gl_Position = m * vec4(q, 1.); }`;
const FS_SOLID = `precision mediump float; uniform vec4 color; uniform vec3 roof; uniform float mode; varying vec3 vn; varying float vz;
void main() { if (mode > .5) { gl_FragColor = color; return; } float l = .88 + .16 * dot(vn, normalize(vec3(-.55, .55, .6))); vec3 c = vn.z > .5 ? roof : color.rgb * l * (.86 + .14 * min(vz / 30., 1.)); gl_FragColor = vec4(c, 1.); }`;
const VS_FLAT = 'attribute vec2 p; uniform mat4 m; varying vec2 xy; void main() { xy = p; gl_Position = m * vec4(p, 0., 1.); }';
const FS_FLAT = `precision highp float; uniform vec3 sky; uniform vec3 ground; uniform vec4 ext; uniform vec4 cov; uniform float has; uniform sampler2D pic; varying vec2 xy;
void main() { vec2 c = (ext.xy + ext.zw) / 2., r = (ext.zw - ext.xy) / 2.; vec2 o = max(abs(xy - c) - r, 0.); float d = length(o) / (length(r) * 1.1);
vec3 g = mix(ground, sky, smoothstep(0., 1., d)); if (has > .5) { vec2 t = (xy - cov.xy) / (cov.zw - cov.xy); if (t.x > 0. && t.x < 1. && t.y > 0. && t.y < 1.) { vec4 q = texture2D(pic, t); g = mix(g, q.rgb, q.a); } } gl_FragColor = vec4(g, 1.); }`;
const VS_RAY = `attribute vec3 a; attribute vec3 b; attribute vec2 s; attribute vec4 c; attribute vec2 l; uniform mat4 m; uniform vec2 size; uniform float width; varying vec4 vc; varying float vl; varying float vs;
void main() { vec4 p = m * vec4(a, 1.), q = m * vec4(b, 1.); vec2 d = (q.xy / max(q.w, .01) - p.xy / max(p.w, .01)) * size; d = length(d) > .001 ? normalize(d) : vec2(1., 0.);
vec4 o = s.x < .5 ? p : q; o.xy += vec2(-d.y, d.x) * s.y * width * (.55 + .45 * c.a) / size * o.w * 2.; vc = c; vl = mix(l.x, l.y, s.x); vs = s.y; gl_Position = o; }`;
const FS_RAY = `precision highp float; uniform float time; uniform float dim; varying vec4 vc; varying float vl; varying float vs;
void main() { float e = smoothstep(1., .6, abs(vs)), g = 0.; if (time >= 0.) { float u = fract((vl - time * 90.) / 130.); g = smoothstep(.80, 1., u); } gl_FragColor = vec4(mix(vc.rgb, vec3(1.), g * .55), e * dim * min(1., vc.a + g)); }`;

/** Triangles of a simple polygon (ear clipping); x, y counter-clockwise. */
function triangles(x, y) {
  const id = x.map((_, i) => i), out = [], area = (a, b, c) => (x[b] - x[a]) * (y[c] - y[a]) - (x[c] - x[a]) * (y[b] - y[a]);
  for (let guard = 0; id.length > 3 && guard < 4000; guard++) {
    const n = id.length; let cut = -1;
    for (let i = 0; i < n && cut < 0; i++) {
      const a = id[(i + n - 1) % n], b = id[i], c = id[(i + 1) % n];
      if (area(a, b, c) <= 1e-9) continue;
      if (!id.some(p => p !== a && p !== b && p !== c && area(a, b, p) >= 0 && area(b, c, p) >= 0 && area(c, a, p) >= 0)) cut = i;
    }
    if (cut < 0) cut = 0;                         // a broken outline: close it anyway
    out.push(id[(cut + n - 1) % n], id[cut], id[(cut + 1) % n]); id.splice(cut, 1);
  }
  if (id.length === 3) out.push(...id);
  return out;
}

export class CityMap {
  /** on: {tap(xy), roof(xy, building), pick(i), move(kind, i, xy, done), read(xy)} */
  constructor(canvas, top, on) {
    Object.assign(this, { cv: canvas, ov: top, on, map: null, tx: null, htx: 10, rx: [], sel: 0, rays: [], cov: null, inset: { top: 0, bottom: 0, left: 0 }, flat: false, me: null });
    this.c = top.getContext('2d'); this.ptr = new Map();
    this.view = { x: 0, y: 0, dist: 400, yaw: -0.5, tilt: 0.85, sx: 0, sy: 0 };
    this.start();
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); this.gl = null; });
    canvas.addEventListener('webglcontextrestored', () => { this.start(); if (this.map) { this.build(); this.setCoverage(this.cov); this.setRays(this.rays); } });
    canvas.addEventListener('pointerdown', e => this.down(e)); canvas.addEventListener('pointermove', e => this.moved(e));
    ['pointerup', 'pointercancel'].forEach(n => canvas.addEventListener(n, e => this.up(e)));
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(-e.deltaY / 400)); }, { passive: false });
    new ResizeObserver(() => this.resize()).observe(canvas); this.resize();
  }
  start() {
    const gl = this.gl = this.cv.getContext('webgl', { antialias: true, stencil: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error('This phone cannot draw 3D');
    const prog = (v, f) => {
      const p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); gl.attachShader(p, o); }
      gl.linkProgram(p); const u = {}, a = {};
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES); i++) { const n = gl.getActiveAttrib(p, i).name; a[n] = gl.getAttribLocation(p, n); }
      return { p, u, a };
    };
    this.solid = prog(VS_SOLID, FS_SOLID); this.plane = prog(VS_FLAT, FS_FLAT); this.ribbon = prog(VS_RAY, FS_RAY);
    this.buf = { solid: gl.createBuffer(), edge: gl.createBuffer(), plane: gl.createBuffer(), ray: gl.createBuffer() }; this.count = { solid: 0, edge: 0, ray: 0 }; this.tex = gl.createTexture();
  }
  resize() {
    const d = Math.min(3, devicePixelRatio || 1), { clientWidth: w, clientHeight: h } = this.cv;
    if (!w || !h) return;
    for (const c of [this.cv, this.ov]) { c.width = w * d; c.height = h * d; }
    this.d = d; this.w = w; this.h = h;
    if (this.map && !this.touched) this.fit(false); else this.draw();
  }

  // ---------------------------------------------------------------- content
  setMap(m) { this.map = m; this.touched = false; this.build(); this.setCoverage(null); this.setRays([]); this.fit(false); }
  build() {
    const gl = this.gl, S = [], E = []; if (!gl) return;
    for (const b of this.map.buildings) {
      let { x, y } = b, a = 0; const n = x.length, h = b.h;
      for (let i = 0; i < n; i++) { const j = (i + 1) % n; a += x[i] * y[j] - x[j] * y[i]; }
      if (a < 0) { x = [...x].reverse(); y = [...y].reverse(); }
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, L = Math.hypot(x[j] - x[i], y[j] - y[i]) || 1, N = [(y[j] - y[i]) / L, -(x[j] - x[i]) / L, 0];
        for (const [k, z] of [[i, 0], [j, 0], [j, h], [i, 0], [j, h], [i, h]]) S.push(x[k], y[k], z, ...N);
        E.push(x[i], y[i], h, 0, 0, 1, x[j], y[j], h, 0, 0, 1);
        const p = (i + n - 1) % n, turn = Math.abs(Math.sin(Math.atan2(y[j] - y[i], x[j] - x[i]) - Math.atan2(y[i] - y[p], x[i] - x[p])));
        if (turn > 0.3) E.push(x[i], y[i], 0, 0, 0, 1, x[i], y[i], h, 0, 0, 1);
      }
      for (const k of triangles(x, y)) S.push(x[k], y[k], h, 0, 0, 1);
    }
    const put = (b, v) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW); };
    put(this.buf.solid, S); put(this.buf.edge, E); this.count.solid = S.length / 6; this.count.edge = E.length / 6;
    const [x0, x1, y0, y1] = this.map.extent, q = 6 * Math.max(x1 - x0, y1 - y0), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    put(this.buf.plane, [cx - q, cy - q, cx + q, cy - q, cx - q, cy + q, cx + q, cy + q]);
  }
  setCoverage(cov) {
    this.cov = cov; const gl = this.gl;
    if (cov) {
      const nx = cov.x.length, ny = cov.y.length, vals = cov.z.flat().filter(v => v != null).sort((a, b) => a - b);
      cov.hi = vals.length ? vals[Math.floor(vals.length * 0.99)] : -60;
      cov.lo = Math.max(cov.hi - 90, vals.length ? vals[Math.floor(vals.length * 0.03)] : -120);
      if (gl) {
        const px = new Uint8Array(nx * ny * 4);
        cov.z.forEach((row, r) => row.forEach((v, q) => px.set(v == null ? [0, 0, 0, 0] : [...ramp((v - cov.lo) / (cov.hi - cov.lo || 1)), 245], (r * nx + q) * 4)));
        gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, nx, ny, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
        for (const [k, v] of [['MIN_FILTER', 'NEAREST'], ['MAG_FILTER', 'NEAREST'], ['WRAP_S', 'CLAMP_TO_EDGE'], ['WRAP_T', 'CLAMP_TO_EDGE']]) gl.texParameteri(gl.TEXTURE_2D, gl['TEXTURE_' + k], gl[v]);
      }
    }
    this.queue();
  }
  setRays(rays) {
    this.rays = rays; const gl = this.gl, V = []; if (!gl) return;
    const best = Math.max(...rays.map(r => r.db), -400);
    [...rays].reverse().forEach(r => {
      const a = Math.max(0.14, 1 - (best - r.db) / 45), c = [...rgb(KIND_COLOR(r.kind)), a]; let at = 0;
      for (let i = 1; i < r.pts.length; i++) {
        const p = r.pts[i - 1], q = r.pts[i], P = [p[0], p[1], p[2] ?? UE], Q = [q[0], q[1], q[2] ?? UE], L = Math.hypot(P[0] - Q[0], P[1] - Q[1], P[2] - Q[2]);
        for (const [e, s] of [[0, -1], [1, -1], [1, 1], [0, -1], [1, 1], [0, 1]]) V.push(...P, ...Q, e, s, ...c, at, at + L);
        at += L;
      }
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.ray); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(V), gl.DYNAMIC_DRAW); this.count.ray = V.length / 14;
    if (rays.length && !matchMedia('(prefers-reduced-motion: reduce)').matches) this.pulse = performance.now();   // light runs along the paths for a while
    this.queue();
  }

  // ---------------------------------------------------------------- camera
  basis(v = this.view) {
    const s = Math.sin(v.yaw), c = Math.cos(v.yaw), S = Math.sin(v.tilt), C = Math.cos(v.tilt);
    const r = [c, -s, 0], u = [s * C, c * C, S], f = [s * S, c * S, -C];
    return { r, u, f, e: [v.x - f[0] * v.dist, v.y - f[1] * v.dist, -f[2] * v.dist] };
  }
  matrix() {
    const { r, u, f, e } = this.basis(), v = this.view, n = Math.max(1, v.dist / 50), F = v.dist * 12, A = (F + n) / (F - n), B = -2 * F * n / (F - n), k = FOV * this.h / this.w, dot = a => -(a[0] * e[0] + a[1] * e[1] + a[2] * e[2]);
    const rows = [r.map((q, i) => q * k + f[i] * v.sx), u.map((q, i) => q * FOV + f[i] * v.sy), f.map(q => q * A), f], last = [dot(r) * k + dot(f) * v.sx, dot(u) * FOV + dot(f) * v.sy, dot(f) * A + B, dot(f)];
    return new Float32Array([0, 1, 2].flatMap(i => rows.map(q => q[i])).concat(last));
  }
  /** Where a point [x, y, z] of the city is on the screen (px); third value: distance from the eye. */
  project(p, v = this.view) {
    const { r, u, f, e } = this.basis(v), q = [p[0] - e[0], p[1] - e[1], (p[2] || 0) - e[2]], dot = a => a[0] * q[0] + a[1] * q[1] + a[2] * q[2], z = Math.max(dot(f), 0.01);
    return [this.w / 2 * (1 + FOV * this.h / this.w * dot(r) / z + v.sx), this.h / 2 * (1 - FOV * dot(u) / z - v.sy), z];
  }
  ray(px, py) {
    const { r, u, f, e } = this.basis(), v = this.view, a = (px / this.w * 2 - 1 - v.sx) * this.w / this.h / FOV, b = (1 - py / this.h * 2 - v.sy) / FOV;
    return { e, d: f.map((q, i) => q + r[i] * a + u[i] * b) };
  }
  /** The street point under a finger, at height z. */
  at(px, py, z = 0) { const { e, d } = this.ray(px, py), t = d[2] < -1e-4 ? (z - e[2]) / d[2] : this.view.dist * 5; return [e[0] + d[0] * t, e[1] + d[1] * t]; }
  /** The first building between the eye and `far` along a line; `t` is the distance along it. */
  blocked({ e, d }, far = Infinity) {
    let hit = null, best = far;
    for (const b of this.map.buildings) {
      const t = (b.h - e[2]) / d[2];
      if (t > 0 && t < best && covers(b, [e[0] + d[0] * t, e[1] + d[1] * t])) { best = t; hit = { b, t, roof: true }; }
      for (let i = 0, j = b.x.length - 1; i < b.x.length; j = i++) {
        const X = b.x[i] - b.x[j], Y = b.y[i] - b.y[j], q = d[0] * Y - d[1] * X; if (Math.abs(q) < 1e-9) continue;
        const wx = b.x[j] - e[0], wy = b.y[j] - e[1], s = (wx * Y - wy * X) / q, w = (wx * d[1] - wy * d[0]) / q;
        if (s > 0 && s < best && w >= 0 && w <= 1) { const z = e[2] + d[2] * s; if (z >= 0 && z <= b.h) { best = s; hit = { b, t: s, roof: false }; } }
      }
    }
    return hit && { ...hit, xy: [e[0] + d[0] * hit.t, e[1] + d[1] * hit.t] };
  }
  hidden(p) { const e = this.basis().e, d = p.map((q, i) => q - e[i]); return !!this.blocked({ e, d }, 0.995); }
  target() {
    const [x0, x1, y0, y1] = this.map.extent, { top, bottom, left } = this.inset, H = Math.max(120, this.h - top - bottom), W = this.w - left, zmax = Math.max(...this.map.buildings.map(b => b.h), 5);
    const v = { yaw: this.flat ? 0 : this.home ?? -0.5, tilt: this.flat ? 0 : this.cov ? 0.62 : 0.88, x: (x0 + x1) / 2, y: (y0 + y1) / 2, sx: left / this.w, sy: (bottom - top) / this.h, dist: 100 };
    const corners = [x0, x1].flatMap(x => [y0, y1].flatMap(y => [[x, y, 0], [x, y, zmax * 0.7]]));
    let lo = 20, hi = 20000;
    for (let i = 0; i < 26; i++) {                 // the closest view that still shows the whole map
      const m = v.dist = Math.sqrt(lo * hi), P = corners.map(p => this.project(p, v)), w = Math.max(...P.map(p => p[0])) - Math.min(...P.map(p => p[0])), h = Math.max(...P.map(p => p[1])) - Math.min(...P.map(p => p[1]));
      if (w > W * 1.12 || h > H * 1.02) lo = m; else hi = m;
    }
    v.dist = hi; const P = corners.map(p => this.project(p, v)[1]); v.sy += (((Math.min(...P) + Math.max(...P)) / 2) - (top + H / 2)) / this.h * 2;
    return v;
  }
  fit(slow = true) {
    if (!this.map || !this.w) return;
    this.touched = false; const to = this.target(), from = this.view;
    if (!slow || matchMedia('(prefers-reduced-motion: reduce)').matches) { this.move = null; this.view = to; this.draw(); return; }
    to.yaw = from.yaw + Math.atan2(Math.sin(to.yaw - from.yaw), Math.cos(to.yaw - from.yaw));
    this.move = { from: { ...from }, to, t0: performance.now(), ms: 520 }; this.queue();
  }
  /** The free part of the screen changed: aim again, without breaking a movement that is under way. */
  refit() { if (this.touched || !this.map) return; if (this.move) { const yaw = this.move.to.yaw; this.move.to = { ...this.target(), yaw }; } else this.fit(false); }
  zoom(f) { this.move = null; this.view.dist = Math.max(30, Math.min(6000, this.view.dist / f)); this.touched = true; this.queue(); }
  hold() { const e = this.map.extent, v = this.view; v.x = Math.max(e[0], Math.min(e[1], v.x)); v.y = Math.max(e[2], Math.min(e[3], v.y)); this.touched = true; this.move = null; this.queue(); }

  // ---------------------------------------------------------------- fingers
  inside([x, y]) { const e = this.map.extent; return x >= e[0] && x <= e[1] && y >= e[2] && y <= e[3]; }
  building(p) { return this.map.buildings.find(b => covers(b, p)); }
  covAt([x, y]) {
    const { x: gx, y: gy, z, indoor } = this.cov, i = Math.round((x - gx[0]) / (gx[1] - gx[0])), j = Math.round((y - gy[0]) / (gy[1] - gy[0]));
    return i < 0 || j < 0 || i >= gx.length || j >= gy.length ? null : { dbm: z[j][i], indoor: indoor[j][i] };
  }
  pinAt(p, z) { const q = this.project([p[0], p[1], z]); return [q[0], q[1] - 24]; }
  hit(px, py) {
    let best = null, bd = HIT; const near = (p, z, id) => { const q = this.pinAt(p, z), d = Math.hypot(q[0] - px, q[1] - py); if (d < bd) { bd = d; best = id; } };
    if (!this.cov) this.rx.forEach((p, i) => near(p, UE, ['rx', i]));
    if (this.tx) near(this.tx, this.htx, ['tx', 0]);
    return best;
  }
  down(e) {
    if (!this.map) return;
    try { this.cv.setPointerCapture(e.pointerId); } catch { /* the finger is already up */ }
    this.ptr.set(e.pointerId, [e.offsetX, e.offsetY]); this.move = null;
    if (this.ptr.size === 1) { const hit = this.hit(e.offsetX, e.offsetY); this.g = { x: e.offsetX, y: e.offsetY, hit, moved: false, z: hit?.[0] === 'tx' ? this.htx : hit ? UE : 0, off: 0 }; if (hit) this.g.off = 24; } else if (this.g) { this.g.moved = true; this.g.hit = null; this.g.two = null; }
  }
  moved(e) {
    const last = this.ptr.get(e.pointerId), g = this.g; if (!last || !g) return;
    const now = [e.offsetX, e.offsetY], v = this.view;
    if (this.ptr.size >= 2) {
      const o = [...this.ptr.entries()].find(([k]) => k !== e.pointerId)[1], d0 = Math.hypot(last[0] - o[0], last[1] - o[1]), d1 = Math.hypot(now[0] - o[0], now[1] - o[1]);
      const t0 = Math.atan2(last[1] - o[1], last[0] - o[0]), t1 = Math.atan2(now[1] - o[1], now[0] - o[0]), dt = Math.atan2(Math.sin(t1 - t0), Math.cos(t1 - t0)), dy = now[1] - last[1];
      if (d0 > 8) v.dist = Math.max(30, Math.min(6000, v.dist * d0 / d1));
      v.yaw -= dt;
      const flatHands = Math.abs(Math.cos(t1)) > 0.8 && Math.abs(dt) < 0.02 && Math.abs(d1 - d0) < Math.abs(dy) * 0.6;
      if (flatHands) { v.tilt = Math.max(0, Math.min(1.25, v.tilt - dy / 260)); this.flat = v.tilt < 0.05; this.on.tilt?.(); }
      this.hold();
    } else {
      if (!g.moved && Math.hypot(now[0] - g.x, now[1] - g.y) > 7) g.moved = true;
      if (g.moved && g.hit) {
        const p = this.at(now[0], now[1] + g.off, g.z), q = this.map.extent, c = [Math.max(q[0], Math.min(q[1], p[0])), Math.max(q[2], Math.min(q[3], p[1]))].map(t => Math.round(t * 10) / 10);
        if (g.hit[0] === 'tx') this.tx = c; else this.rx[g.hit[1]] = c;
        if (!g.told) { g.told = true; this.on.move(...g.hit, c, false); }
        g.to = c; this.queue();
      } else if (g.moved) { const a = this.at(...last), b = this.at(...now); if (Math.hypot(a[0] - b[0], a[1] - b[1]) < v.dist) { v.x += a[0] - b[0]; v.y += a[1] - b[1]; } this.hold(); }
    }
    this.ptr.set(e.pointerId, now);
  }
  up(e) {
    if (!this.ptr.delete(e.pointerId) || this.ptr.size || !this.g) return;
    const g = this.g; this.g = null;
    if (e.type === 'pointercancel' || g.moved) { if (g.to) this.on.move(...g.hit, g.to, true); return; }
    if (g.hit) { if (g.hit[0] === 'rx') this.on.pick(g.hit[1]); return; }
    const b = this.blocked(this.ray(g.x, g.y)), p = this.at(g.x, g.y, UE).map(v => Math.round(v * 10) / 10);
    if (b) {                                        // a wall counts as the roof just behind it
      let q = b.xy; if (!b.roof) { const { d } = this.ray(g.x, g.y), L = Math.hypot(d[0], d[1]) || 1; for (let s = 3; s > 0.2 && !covers(b.b, q); s -= 0.5) q = [b.xy[0] + d[0] / L * s, b.xy[1] + d[1] / L * s]; }
      this.on.roof(q.map(v => Math.round(v * 10) / 10), b.b);
    } else if (this.cov) { this.readAt = p; this.on.read(p); this.queue(); } else if (this.inside(p)) this.on.tap(p);
  }

  // ---------------------------------------------------------------- drawing
  queue() { this.raf ||= requestAnimationFrame(() => { this.raf = 0; this.draw(); }); }
  draw() {
    const { gl, w, h } = this, now = performance.now(); if (!w || !this.cv.isConnected) return;
    if (this.move) { const { from, to, t0, ms } = this.move, t = Math.min(1, (now - t0) / ms), k = 1 - (1 - t) ** 3; for (const q in to) this.view[q] = from[q] + (to[q] - from[q]) * k; if (t < 1) this.queue(); else this.move = null; }
    const L = LOOK[isDark() ? 'dark' : 'light'], sky = rgb(L.sky), alive = this.count.ray && this.pulse && now - this.pulse < 9000;
    if (gl) {
      gl.viewport(0, 0, this.cv.width, this.cv.height); gl.clearColor(...sky, 1); gl.clearStencil(0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      if (this.map) this.scene(gl, L, sky, alive ? (now - this.pulse) / 1000 : -1);
    }
    this.markers(L); if (alive && !document.hidden) this.queue();
  }
  use(q, buf, parts) {                             // parts: [attribute, size, offset], stride is the sum
    const gl = this.gl, stride = parts.reduce((s, p) => s + p[1], 0) * 4; let at = 0;
    for (let i = 0; i < 6; i++) gl.disableVertexAttribArray(i);
    gl.useProgram(q.p); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    for (const [n, k] of parts) { if (q.a[n] != null) { gl.enableVertexAttribArray(q.a[n]); gl.vertexAttribPointer(q.a[n], k, gl.FLOAT, false, stride, at); } at += k * 4; }
  }
  scene(gl, L, sky, time) {
    const M = this.matrix(), e = this.map.extent, P = this.plane, S = this.solid, R = this.ribbon, PN = [['p', 3], ['n', 3]];
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE); gl.disable(gl.DEPTH_TEST);
    this.use(P, this.buf.plane, [['p', 2]]); gl.uniformMatrix4fv(P.u.m, false, M); gl.uniform3fv(P.u.sky, sky); gl.uniform3fv(P.u.ground, rgb(L.ground)); gl.uniform4f(P.u.ext, e[0], e[2], e[1], e[3]); gl.uniform1f(P.u.has, this.cov ? 1 : 0);
    if (this.cov) { const { x, y } = this.cov, a = (x[1] - x[0]) / 2, b = (y[1] - y[0]) / 2; gl.uniform4f(P.u.cov, x[0] - a, y[0] - b, x.at(-1) + a, y.at(-1) + b); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.uniform1i(P.u.pic, 0); }
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    this.use(S, this.buf.solid, PN); gl.uniformMatrix4fv(S.u.m, false, M);
    if (!this.cov) {                               // shadows, left out where colours are data
      gl.enable(gl.STENCIL_TEST); gl.stencilFunc(gl.EQUAL, 0, 255); gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
      gl.uniform4f(S.u.shade, ...LIGHT, 0, 1); gl.uniform1f(S.u.mode, 1); gl.uniform4fv(S.u.color, L.shadow); gl.drawArrays(gl.TRIANGLES, 0, this.count.solid); gl.disable(gl.STENCIL_TEST);
    }
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    gl.uniform4f(S.u.shade, 0, 0, 0, 0); gl.uniform1f(S.u.mode, 0); gl.uniform4f(S.u.color, ...rgb(L.wall), 1); gl.uniform3fv(S.u.roof, rgb(L.roof)); gl.drawArrays(gl.TRIANGLES, 0, this.count.solid); gl.disable(gl.POLYGON_OFFSET_FILL);
    this.use(S, this.buf.edge, PN); gl.uniformMatrix4fv(S.u.m, false, M); gl.uniform1f(S.u.mode, 1); gl.uniform4f(S.u.color, ...rgb(L.edge), 0.8); gl.lineWidth(1); gl.drawArrays(gl.LINES, 0, this.count.edge);
    if (this.count.ray) {                          // behind a building a path is drawn faintly
      this.use(R, this.buf.ray, [['a', 3], ['b', 3], ['s', 2], ['c', 4], ['l', 2]]); gl.uniformMatrix4fv(R.u.m, false, M); gl.uniform2f(R.u.size, this.w, this.h); gl.uniform1f(R.u.width, 2.1); gl.uniform1f(R.u.time, time); gl.depthMask(false);
      gl.depthFunc(gl.GREATER); gl.uniform1f(R.u.dim, 0.3); gl.drawArrays(gl.TRIANGLES, 0, this.count.ray); gl.depthFunc(gl.LEQUAL); gl.uniform1f(R.u.dim, 1); gl.drawArrays(gl.TRIANGLES, 0, this.count.ray); gl.depthMask(true);
    }
  }
  markers(L) {
    const { c, w, h, d } = this; c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); if (!this.map) return;
    const dark = isDark(), accent = dark ? '#0a84ff' : '#0071eb', font = getComputedStyle(document.body).fontFamily;
    const pin = (foot, z, r, fill, ring, inner) => {
      const p = this.project([foot[0], foot[1], z]), y = p[1] - 24;
      c.globalAlpha = this.hidden([foot[0], foot[1], z]) ? 0.86 : 1;
      if (z > 3) { const b = this.building(foot), q = this.project([foot[0], foot[1], b && b.h < z ? b.h : 0]); c.strokeStyle = dark ? '#dfe5ee' : '#3b4350'; c.lineWidth = 2.5; c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke(); }
      c.shadowColor = 'rgba(0,0,0,.35)'; c.shadowBlur = 6 * d; c.shadowOffsetY = 2 * d; c.fillStyle = ring;
      c.beginPath(); c.arc(p[0], y, r + 2.5, 0.78 * Math.PI, 0.22 * Math.PI); c.lineTo(p[0], p[1]); c.closePath(); c.fill(); c.shadowColor = 'transparent';
      c.beginPath(); c.arc(p[0], y, r, 0, 7); c.fillStyle = fill; c.fill(); inner(p[0], y); c.globalAlpha = 1;
    };
    if (this.map.me) { const p = this.project([...this.map.me, 0]); c.beginPath(); c.arc(p[0], p[1], 9, 0, 7); c.fillStyle = '#fff'; c.fill(); c.beginPath(); c.arc(p[0], p[1], 6, 0, 7); c.fillStyle = accent; c.fill(); }
    if (!this.cov) this.rx.map((p, i) => [p, i, this.project([...p, UE])[2]]).sort((a, b) => b[2] - a[2]).forEach(([p, i]) => {
      const on = i === this.sel; pin(p, UE, on ? 14 : 11, on ? accent : dark ? '#3a4657' : '#5b6675', '#fff', (x, y) => { c.fillStyle = '#fff'; c.font = `600 ${on ? 15 : 12}px ${font}`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(String(i + 1), x, y + 0.5); });
    });
    if (this.cov && this.readAt) { const p = this.project([...this.readAt, 0]); c.beginPath(); c.arc(p[0], p[1], 8, 0, 7); c.lineWidth = 5; c.strokeStyle = 'rgba(0,0,0,.45)'; c.stroke(); c.lineWidth = 2.5; c.strokeStyle = '#fff'; c.stroke(); }
    if (this.tx) pin(this.tx, this.htx, 15, L.ink, L.pin, (x, y) => {   // a mast with waves
      c.strokeStyle = c.fillStyle = '#fff'; c.lineCap = 'round'; c.lineWidth = 2; c.beginPath(); c.moveTo(x, y + 8); c.lineTo(x, y - 1); c.stroke(); c.beginPath(); c.arc(x, y - 2, 2.2, 0, 7); c.fill();
      c.lineWidth = 1.7; [5.2, 8.6].forEach(r => { for (const a of [0, Math.PI]) { c.beginPath(); c.arc(x, y - 2, r, a - 0.75, a + 0.75); c.stroke(); } });
    });
  }
  /** A small picture of the map for the list of runs. */
  picture(size = 168) {
    this.draw(); const o = document.createElement('canvas'), k = Math.min(this.w, Math.max(140, this.h - this.inset.top - this.inset.bottom)) * this.d; o.width = o.height = size;
    const x = (this.cv.width + this.inset.left * this.d - k) / 2, y = this.inset.top * this.d; for (const s of [this.cv, this.ov]) o.getContext('2d').drawImage(s, x, y, k, k, 0, 0, size, size);
    return o.toDataURL('image/jpeg', 0.8);
  }
}
function covers(b, [x, y]) {
  let on = false; for (let i = 0, j = b.x.length - 1; i < b.x.length; j = i++) if ((b.y[i] > y) !== (b.y[j] > y) && x < (b.x[j] - b.x[i]) * (y - b.y[i]) / (b.y[j] - b.y[i]) + b.x[i]) on = !on; return on;
}
