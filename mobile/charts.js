// Charts sized for a phone: drawn at the real pixel width, read by touch.
const NS = 'http://www.w3.org/2000/svg';
const night = matchMedia('(prefers-color-scheme: dark)');
export const isDark = () => night.matches;
export const onTheme = f => night.addEventListener('change', f);
// series colours in fixed order: every pair stays apart for colour-blind readers (checked on white and on #1c1c1e)
const SERIES = [['#3b8ef5', '#eb6834', '#12a37f', '#a3307f'], ['#3b8ef5', '#eb6834', '#1baf7a', '#d6409f']];
const color = i => SERIES[+isDark()][i], other = () => (isDark() ? '#98989f' : '#6b6b70');
const KINDS = { reflection: 0, diffraction: 1, scattering: 2, penetration: 3 };
/** The colour of a kind of path; the direct path wears ink. */
export const KIND_COLOR = k => (k === 'LOS' ? (isDark() ? '#ffffff' : '#1c1c1e') : k in KINDS ? color(KINDS[k]) : other());
const el = (t, a, p, text) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (text != null) e.textContent = text; p && p.append(e); return e; };
const div = (cls, p, text) => { const e = document.createElement('div'); e.className = cls; if (text != null) e.textContent = text; p && p.append(e); return e; };
const ok = v => v != null && Number.isFinite(v);

export function fmt(v) {
  if (!ok(v)) return 'none';
  const a = Math.abs(v);
  if (a >= 1000) return Math.round(v).toLocaleString('en-US').replace('-', '−');
  return String(a !== 0 && a < 0.1 ? +v.toPrecision(2) : +v.toFixed(a < 10 ? 2 : 1)).replace('-', '−');
}
function ticks(lo, hi, n) {
  const span = hi - lo || 1, mag = 10 ** Math.floor(Math.log10(span / n));
  const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => span / s <= n) || mag * 10, out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
  return out;
}
function logTicks(lo, hi) {
  const out = [], dec = Math.log10(hi / lo);
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) for (const m of dec > 2 ? [1] : [1, 2, 5]) { const v = m * 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  return out;
}
const range = vs => { let a = Infinity, b = -Infinity; for (const v of vs) if (ok(v)) { if (v < a) a = v; if (v > b) b = v; } return a <= b ? [a, b] : [0, 1]; };

/** One blue: no signal fades into the background, a strong one stands out, in light and in dark. */
export function ramp(t) {
  const s = isDark() ? [[20, 28, 44], [23, 74, 150], [51, 140, 237], [214, 231, 255]] : [[226, 237, 252], [132, 185, 243], [35, 112, 205], [13, 50, 105]];
  t = Math.max(0, Math.min(1, t)) * 3; const i = Math.min(2, Math.floor(t)), f = t - i;
  return s[i].map((c, k) => Math.round(c + (s[i + 1][k] - c) * f));
}

/** The key of a heat map, painted with the ramp itself. */
export function bar(cls = 'key-bar') { const b = document.createElement('b'); b.className = cls; b.style.background = `linear-gradient(90deg, ${[0, 1, 2, 3, 4, 5, 6].map(i => `rgb(${ramp(i / 6)})`).join()})`; return b; }

function frame(host, o, H) {
  const box = div('chart', host);
  div('chart-t', box, o.title || '');
  const read = div('chart-read', box);
  const W = Math.max(280, box.clientWidth || host.clientWidth || 340), m = { l: 44, r: 10, t: 8, b: 38 };
  const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${o.title || 'Chart'}: ${o.y_label || ''} against ${o.x_label || ''}` }, box);
  return { box, read, svg, W, H, m };
}
function axes(f, o, X, Y, xt, yt) {
  const { svg, W, H, m } = f;
  yt.forEach(t => { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }, svg); el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end' }, svg, fmt(t)); });
  xt.forEach(t => el('text', { x: X(t), y: H - m.b + 16, 'text-anchor': X(t) > W - 24 ? 'end' : 'middle' }, svg, fmt(t)));
  el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' }, svg);
  el('text', { x: (m.l + W - m.r) / 2, y: H - 5, 'text-anchor': 'middle', class: 'lab' }, svg, o.x_label || '');
}
function touch(svg, f) {
  let on = false;
  const go = e => { const r = svg.getBoundingClientRect(); f(e.clientX - r.left, e.clientY - r.top); };
  svg.addEventListener('pointerdown', e => { on = true; go(e); });
  svg.addEventListener('pointermove', e => { if (on || e.pointerType === 'mouse') go(e); });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach(n => svg.addEventListener(n, () => { on = false; }));
}

function line(host, o) {
  const f = frame(host, o, 210), { svg, W, H, m, read } = f;
  let [x0, x1] = range(o.series.flatMap(s => s.x)), [y0, y1] = o.y_range || range(o.series.flatMap(s => s.y));
  if (!o.y_range && !o.y_log) { const p = (y1 - y0) * 0.06 || 1; y0 -= p; y1 += p; }
  const L = Math.log10, w = W - m.l - m.r, h = H - m.t - m.b;
  const X = o.x_log ? v => m.l + L(v / x0) / L(x1 / x0) * w : v => m.l + (v - x0) / (x1 - x0 || 1) * w;
  const Y = o.y_log ? v => H - m.b - L(v / y0) / L(y1 / y0) * h : v => H - m.b - (v - y0) / (y1 - y0 || 1) * h;
  axes(f, o, X, Y, o.x_log ? logTicks(x0, x1) : ticks(x0, x1, 5), o.y_log ? logTicks(y0, y1) : ticks(y0, y1, 4));
  o.series.forEach((s, i) => {
    let d = '', pen = false;
    s.x.forEach((x, j) => { if (!ok(s.y[j])) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(Math.max(y0, Math.min(y1, s.y[j]))).toFixed(1)}`; pen = true; });
    el('path', { d, fill: 'none', stroke: s.dash ? other() : color(i), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-dasharray': s.dash ? '5 4' : 'none' }, svg);
  });
  const cross = el('line', { y1: m.t, y2: H - m.b, class: 'cross', visibility: 'hidden' }, svg);
  const yu = (/\(([^)]*)\)/.exec(o.y_label) || [])[1] || '';
  const show = x => {
    read.textContent = '';
    if (x != null) div('rd', read, `${o.x_label.replace(/ \(.*/, '')} ${fmt(x)}`);
    o.series.forEach((s, i) => {
      const e = div('rd', read), k = document.createElement('i');
      k.style.background = s.dash ? other() : color(i); e.append(k);
      let j = 0; if (x != null) s.x.forEach((v, q) => { if (Math.abs(v - x) < Math.abs(s.x[j] - x)) j = q; });
      e.append(x == null ? s.name : `${s.name} ${fmt(s.y[j])} ${yu}`);
    });
    if (x != null) { cross.setAttribute('x1', X(x)); cross.setAttribute('x2', X(x)); cross.setAttribute('visibility', 'visible'); }
  };
  show(null);
  const xs = o.series[0].x;
  touch(svg, px => show(xs.reduce((b, v) => (Math.abs(X(v) - px) < Math.abs(X(b) - px) ? v : b), xs[0])));
}

function stems(host, o) {                      // o.points: {x, y, color, name}
  const f = frame(host, o, 190), { svg, H, m, W, read } = f;
  const [, xm] = range(o.points.map(p => p.x)), [ym, yM] = range(o.points.map(p => p.y));
  const x1 = Math.max(xm, 1) * 1.04, y1 = yM + 4, y0 = Math.max(ym, yM - 70) - 6, x0 = -x1 * 0.03;
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (Math.max(v, y0) - y0) / (y1 - y0) * (H - m.t - m.b);
  axes(f, o, X, Y, ticks(0, x1, 5), ticks(y0, y1, 4));
  o.points.forEach(p => { el('line', { x1: X(p.x), x2: X(p.x), y1: H - m.b, y2: Y(p.y), stroke: p.color, 'stroke-width': 2 }, svg); el('circle', { cx: X(p.x), cy: Y(p.y), r: 3.5, fill: p.color }, svg); });
  div('rd', read, 'Touch the chart to read a path');
  touch(svg, px => { const p = o.points.reduce((b, q) => (Math.abs(X(q.x) - px) < Math.abs(X(b.x) - px) ? q : b)); read.textContent = ''; div('rd', read, `${p.name}: ${fmt(p.y)} dB after ${fmt(p.x)} ns`); });
}

function bars(host, o) {
  const f = frame(host, o, 180), { svg, H, m, W, read } = f, [lo] = range(o.y), y0 = Math.min(lo, -1) * 1.1;
  const w = (W - m.l - m.r) / o.x.length, Y = v => m.t + v / y0 * (H - m.t - m.b);
  const X = i => m.l + (i + 0.5) * w;
  ticks(y0, 0, 4).forEach(t => { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }, svg); el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end' }, svg, fmt(t)); });
  o.y.forEach((v, i) => { el('rect', { x: X(i) - Math.min(22, w * 0.35), width: Math.min(44, w * 0.7), y: Y(v), height: Math.max(1, H - m.b - Y(v)), rx: 3, fill: color(0) }, svg); el('text', { x: X(i), y: H - m.b + 16, 'text-anchor': 'middle' }, svg, o.x[i]); });
  el('text', { x: (m.l + W - m.r) / 2, y: H - 5, 'text-anchor': 'middle', class: 'lab' }, svg, o.x_label);
  div('rd', read, o.y.map(fmt).join(', ') + ' dB');
}

function heat(host, o) {
  const f = frame(host, o, 280), { svg, W, H, m, read } = f, [a, hi] = range(o.z.flat()), lo = o.lo ?? a;
  const nx = o.x.length, ny = o.y.length, w = W - m.l - m.r, h = H - m.t - m.b;
  const cv = document.createElement('canvas'); cv.width = nx; cv.height = ny;
  const c = cv.getContext('2d'), im = c.createImageData(nx, ny);
  o.z.forEach((row, r) => row.forEach((v, k) => im.data.set([...(ok(v) ? ramp((v - lo) / (hi - lo || 1)) : (isDark() ? [58, 58, 60] : [209, 209, 214])), 255], ((ny - 1 - r) * nx + k) * 4)));
  c.putImageData(im, 0, 0);
  el('image', { href: cv.toDataURL(), x: m.l, y: m.t, width: w, height: h, preserveAspectRatio: 'none' }, svg);
  const [x0, x1, y0, y1] = [o.x[0], o.x[nx - 1], o.y[0], o.y[ny - 1]];
  const X = v => m.l + (v - x0) / (x1 - x0) * w, Y = v => H - m.b - (v - y0) / (y1 - y0) * h;
  const [ya, yb] = y0 < y1 ? [y0, y1] : [y1, y0], [xa, xb] = x0 < x1 ? [x0, x1] : [x1, x0];
  ticks(xa, xb, 5).forEach(t => el('text', { x: X(t), y: H - m.b + 16, 'text-anchor': X(t) > W - 24 ? 'end' : 'middle' }, svg, fmt(t)));
  ticks(ya, yb, 5).forEach(t => el('text', { x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end' }, svg, fmt(t)));
  el('text', { x: (m.l + W - m.r) / 2, y: H - 5, 'text-anchor': 'middle', class: 'lab' }, svg, o.x_label);
  (o.marks || []).forEach(p => { el('circle', { cx: X(p.x), cy: Y(p.y), r: 5, fill: '#000', stroke: '#fff', 'stroke-width': 2 }, svg); el('text', { x: X(p.x) + 9, y: Y(p.y) + 4, class: 'mark' }, svg, p.name); });
  div('rd', read, o.y_label);
  const sc = div('rd scale', read); sc.append(`${fmt(lo)} `, bar(), ` ${fmt(hi)} ${o.unit}`);
  const dot = el('circle', { r: 6, fill: 'none', stroke: '#fff', 'stroke-width': 2, visibility: 'hidden' }, svg);
  const val = div('rd', read);
  touch(svg, (px, py) => {
    const i = Math.max(0, Math.min(nx - 1, Math.floor((px - m.l) / w * nx))), j = Math.max(0, Math.min(ny - 1, Math.floor((H - m.b - py) / h * ny)));
    dot.setAttribute('cx', m.l + (i + 0.5) / nx * w); dot.setAttribute('cy', H - m.b - (j + 0.5) / ny * h); dot.setAttribute('visibility', 'visible');
    val.textContent = `here ${fmt(o.z[j][i])} ${o.unit}`;
  });
}

export function draw(host, o) { ({ line, heat, bars, stems })[o.type](host, o); }

/** The small preview on a Lab card, from values that the build computed (scripts/first.py). */
export function mini(cv, o) {
  const w = cv.clientWidth, h = cv.clientHeight, d = Math.min(3, devicePixelRatio || 1); if (!w) return;
  cv.width = w * d; cv.height = h * d; const c = cv.getContext('2d'); c.scale(d, d);
  if (o.z) {
    const ny = o.z.length, nx = o.z[0].length, p = document.createElement('canvas'); p.width = nx; p.height = ny; const g = p.getContext('2d'), im = g.createImageData(nx, ny);
    o.z.forEach((r, j) => r.forEach((v, i) => im.data.set([...ramp(v), 255], ((ny - 1 - j) * nx + i) * 4))); g.putImageData(im, 0, 0); c.imageSmoothingQuality = 'high'; c.drawImage(p, 0, 0, w, h); return;
  }
  const X = v => 2 + v * (w - 4), Y = v => h - 7 - v * (h - 16);
  if (o.bars) { const k = w / o.bars.length; c.fillStyle = color(0); o.bars.forEach((v, i) => { c.beginPath(); c.roundRect((i + 0.2) * k, Y(v), k * 0.6, h - Y(v), [4, 4, 0, 0]); c.fill(); }); return; }
  c.lineWidth = 2.5; c.lineJoin = c.lineCap = 'round';
  o.lines.forEach((s, i) => { c.strokeStyle = color(i % 4); c.beginPath(); let pen = false; s.forEach(([x, y]) => { if (y == null) { pen = false; return; } c[pen ? 'lineTo' : 'moveTo'](X(x), Y(y)); pen = true; }); c.stroke(); });
}
