// Small dependency-free SVG/canvas charts for the Propagon demos.
// Dark theme, one y-axis per chart, legend + direct labels, hover tooltips,
// and a data-table view for every chart.
(() => {
const PG_COLORS = ['#338ced', '#e76624', '#00a888'];
const NS = 'http://www.w3.org/2000/svg';
const el = (t, a = {}, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const fmt = v => Math.abs(v) >= 1e5 || (Math.abs(v) < 0.01 && v !== 0) ? (+v.toPrecision(3)).toString() : Math.abs(v) >= 1000 ? Math.round(v).toString() : (+v.toFixed(2)).toString();

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function logTicks(lo, hi) { const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= lo && v <= hi) out.push(v); } return out; }

function tableView(host, cols, rows) {
  const d = document.createElement('details'); d.className = 'tbl';
  d.innerHTML = '<summary>Data table</summary>';
  const t = document.createElement('table');
  t.innerHTML = '<thead><tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr></thead><tbody>' +
    rows.map(r => '<tr>' + r.map(v => `<td>${v == null ? '' : (typeof v === 'number' ? fmt(v) : v)}</td>`).join('') + '</tr>').join('') + '</tbody>';
  d.appendChild(t); host.appendChild(d);
}

function lineChart(host, o) {
  host.innerHTML = '';
  const W = 640, H = 340, m = { l: 58, r: 96, t: 16, b: 46 };
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': o.title || '' }, host);
  const xs = o.series.flatMap(s => s.x), ys = o.series.flatMap(s => s.y).filter(v => isFinite(v));
  let [x0, x1] = o.xRange || [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = o.yRange || [Math.min(...ys), Math.max(...ys)];
  if (!o.yRange && !o.yLog) { const pad = (y1 - y0) * 0.06 || 1; y0 -= pad; y1 += pad; }
  const X = o.xLog ? v => m.l + (Math.log10(v) - Math.log10(x0)) / (Math.log10(x1) - Math.log10(x0)) * (W - m.l - m.r)
                   : v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = o.yLog ? v => H - m.b - (Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) * (H - m.t - m.b)
                   : v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const g = el('g', {}, svg);
  for (const t of (o.yLog ? logTicks(y0, y1).filter(v => /^1/.test(v.toExponential())) : niceTicks(y0, y1))) { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }, g); el('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, g).textContent = fmt(t); }
  for (const t of (o.xLog ? logTicks(x0, x1) : niceTicks(x0, x1, 6))) { el('line', { x1: X(t), x2: X(t), y1: H - m.b, y2: H - m.b + 5, class: 'axis' }, g); el('text', { x: X(t), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick' }, g).textContent = fmt(t); }
  el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' }, g);
  el('text', { x: (m.l + W - m.r) / 2, y: H - 8, 'text-anchor': 'middle', class: 'lab' }, g).textContent = o.xLabel || '';
  el('text', { x: 14, y: (m.t + H - m.b) / 2, transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, 'text-anchor': 'middle', class: 'lab' }, g).textContent = o.yLabel || '';
  const ends = [];
  o.series.forEach((s, i) => {
    const c = s.color || PG_COLORS[i % PG_COLORS.length];
    const pts = s.x.map((x, j) => isFinite(s.y[j]) ? `${X(x).toFixed(1)},${Y(Math.max(y0, Math.min(y1, s.y[j]))).toFixed(1)}` : null).filter(Boolean);
    if (s.stems) s.x.forEach((x, j) => el('line', { x1: X(x), x2: X(x), y1: H - m.b, y2: Y(Math.max(y0, s.y[j])), stroke: c, 'stroke-width': 2 }, svg));
    else el('polyline', { points: pts.join(' '), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-dasharray': s.dash ? '6 4' : '', 'stroke-linejoin': 'round' }, svg);
    if (s.markers || s.stems) s.x.forEach((x, j) => el('circle', { cx: X(x), cy: Y(s.y[j]), r: 4, fill: c, stroke: '#0a0c0f', 'stroke-width': 2 }, svg));
    const j = s.x.length - 1; ends.push({ y: Y(s.y[j]), name: s.name, c });
  });
  if (o.series.length > 1 && o.series.length <= 4) {  // direct labels at line ends, de-overlapped
    ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    ends.forEach(e => el('text', { x: W - m.r + 8, y: e.y + 4, class: 'dl' }, svg).textContent = e.name);
  }
  if (o.series.length > 1) {
    const lg = document.createElement('div'); lg.className = 'legend';
    lg.innerHTML = o.series.map((s, i) => `<span><i style="background:${s.color || PG_COLORS[i]};${s.dash ? 'background:repeating-linear-gradient(90deg,' + (s.color || PG_COLORS[i]) + ' 0 6px,transparent 6px 10px)' : ''}"></i>${s.name}</span>`).join('');
    host.insertBefore(lg, svg);
  }
  // hover crosshair + tooltip
  const cross = el('line', { y1: m.t, y2: H - m.b, class: 'cross', visibility: 'hidden' }, svg);
  const tip = document.createElement('div'); tip.className = 'tip'; host.style.position = 'relative'; host.appendChild(tip);
  const hit = el('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' }, svg);
  hit.addEventListener('mousemove', ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    const s0 = o.series[0]; let best = 0, bd = 1e9; s0.x.forEach((x, j) => { const d = Math.abs(X(x) - px); if (d < bd) { bd = d; best = j; } });
    const xv = s0.x[best]; cross.setAttribute('x1', X(xv)); cross.setAttribute('x2', X(xv)); cross.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>${o.xLabel ? o.xLabel.split(' (')[0] : 'x'}: ${fmt(xv)}</b>` + o.series.map((s, i) => {
      let k = 0, kd = 1e9; s.x.forEach((x, j) => { const d = Math.abs(x - xv); if (d < kd) { kd = d; k = j; } });
      return `<div><i style="background:${s.color || PG_COLORS[i]}"></i>${s.name}: ${fmt(s.y[k])}${o.unit ? ' ' + o.unit : ''}</div>`;
    }).join('');
    tip.style.display = 'block'; const hx = (ev.clientX - host.getBoundingClientRect().left);
    tip.style.left = Math.min(hx + 14, host.clientWidth - 190) + 'px'; tip.style.top = '40px';
  });
  hit.addEventListener('mouseleave', () => { cross.setAttribute('visibility', 'hidden'); tip.style.display = 'none'; });
  const cols = [o.xLabel || 'x', ...o.series.map(s => s.name)];
  const s0 = o.series[0], every = Math.max(1, Math.floor(s0.x.length / 40));
  tableView(host, cols, s0.x.filter((_, j) => j % every === 0).map((x, jj) => [x, ...o.series.map(s => s.y[jj * every])]));
}

// sequential single-hue ramp (dark surface -> light blue) for magnitudes
function rampColor(t) {
  const stops = [[10, 12, 15], [16, 46, 102], [51, 140, 237], [207, 226, 255]];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1); const i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
  return stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * f));
}

function heatmap(host, o) {
  host.innerHTML = '';
  const W = 640, H = o.height || 340, m = { l: 58, r: 92, t: 16, b: 46 };
  const wrap = document.createElement('div'); wrap.style.position = 'relative'; host.appendChild(wrap);
  const cv = document.createElement('canvas'); cv.width = o.z[0].length; cv.height = o.z.length; cv.className = 'hm';
  const flat = o.z.flat(), hi = Math.max(...flat), lo = o.floor != null ? hi - o.floor : Math.min(...flat);
  const ctx = cv.getContext('2d'), img = ctx.createImageData(cv.width, cv.height);
  o.z.forEach((row, r) => row.forEach((v, c) => { const [R, G, B] = rampColor((v - lo) / (hi - lo)); const k = ((cv.height - 1 - r) * cv.width + c) * 4; img.data.set([R, G, B, 255], k); }));
  ctx.putImageData(img, 0, 0);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': o.title || '' }, wrap);
  const fo = el('foreignObject', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, svg);
  cv.style.width = '100%'; cv.style.height = '100%'; cv.style.imageRendering = 'pixelated'; fo.appendChild(cv);
  const [x0, x1] = [o.x[0], o.x[o.x.length - 1]], [y0, y1] = [o.y[0], o.y[o.y.length - 1]];
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  for (const t of niceTicks(x0, x1, 6)) el('text', { x: X(t), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick' }, svg).textContent = fmt(t);
  for (const t of niceTicks(y0, y1)) el('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, svg).textContent = fmt(t);
  el('text', { x: (m.l + W - m.r) / 2, y: H - 8, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = o.xLabel;
  el('text', { x: 14, y: (m.t + H - m.b) / 2, transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = o.yLabel;
  for (let i = 0; i < 40; i++) { const [R, G, B] = rampColor(i / 39); el('rect', { x: W - m.r + 16, y: H - m.b - (i + 1) * (H - m.t - m.b) / 40, width: 12, height: (H - m.t - m.b) / 40 + 0.5, fill: `rgb(${R},${G},${B})` }, svg); }
  if (o.points) o.points.x.forEach((px, i) => { const cx = X(px), cy = Y(o.points.y[i]);
    el('circle', { cx, cy, r: 4.5, fill: '#0a0c0f', stroke: '#fff', 'stroke-width': 2 }, svg); });
  if (o.points && o.points.name) el('text', { x: m.l, y: H - m.b + 34, class: 'tick' }, svg).textContent = '○ ' + o.points.name;
  el('text', { x: W - m.r + 32, y: m.t + 10, class: 'tick' }, svg).textContent = fmt(hi) + ' ' + (o.unit || '');
  el('text', { x: W - m.r + 32, y: H - m.b, class: 'tick' }, svg).textContent = fmt(lo);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  svg.addEventListener('mousemove', ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width, py = (ev.clientY - r.top) * H / r.height;
    const c = Math.floor((px - m.l) / (W - m.l - m.r) * o.z[0].length), rr = Math.floor((H - m.b - py) / (H - m.t - m.b) * o.z.length);
    if (c < 0 || rr < 0 || c >= o.z[0].length || rr >= o.z.length) { tip.style.display = 'none'; return; }
    tip.innerHTML = `${o.xLabel.split(' (')[0]}: ${fmt(o.x[c])}<br>${o.yLabel.split(' (')[0]}: ${fmt(o.y[rr])}<br><b>${fmt(o.z[rr][c])} ${o.unit || ''}</b>`;
    tip.style.display = 'block'; tip.style.left = Math.min(ev.clientX - r.left + 14, r.width - 170) + 'px'; tip.style.top = (ev.clientY - r.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => tip.style.display = 'none');
  const every = Math.max(1, Math.floor(o.y.length / 20));
  tableView(host, [o.yLabel + ' \\ ' + o.xLabel, ...o.x.filter((_, j) => j % 8 === 0).map(fmt)],
    o.y.map((y, r) => [y, ...o.z[r].filter((_, j) => j % 8 === 0)]).filter((_, r) => r % every === 0));
}

window.PGCharts = { lineChart, heatmap, PG_COLORS };
})();
