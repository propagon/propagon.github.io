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
function logTicks(lo, hi, decadesOnly) { const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) for (const m of (decadesOnly ? [1] : [1, 2, 5])) { const v = m * 10 ** e; if (v >= lo && v <= hi) out.push(v); } return out; }
const fmtSI = v => v >= 1e9 ? +(v / 1e9).toPrecision(3) + 'G' : v >= 1e6 ? +(v / 1e6).toPrecision(3) + 'M' : v >= 1e4 ? +(v / 1e3).toPrecision(3) + 'k' : fmt(v);   // log x-axis labels

function tableView(host, cols, rows) {
  const d = document.createElement('details'); d.className = 'tbl';
  d.innerHTML = '<summary>Data table</summary>';
  const t = document.createElement('table');
  t.innerHTML = '<thead><tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr></thead><tbody>' +
    rows.map(r => '<tr>' + r.map(v => `<td>${v == null ? '' : (typeof v === 'number' ? fmt(v) : v)}</td>`).join('') + '</tr>').join('') + '</tbody>';
  d.appendChild(t); host.appendChild(d);
}

// Marks of scatter series with a shape: ring, halo (around other marks), square or triangle. Returns [tag, attributes].
function mark(shape, x, y, c) {
  if (shape === 'halo') return ['circle', { cx: x, cy: y, r: 12, fill: 'none', stroke: c, 'stroke-width': 2 }];
  if (shape === 'ring') return ['circle', { cx: x, cy: y, r: 7, fill: '#0a0c0f', stroke: c, 'stroke-width': 2 }];
  if (shape === 'square') return ['rect', { x: x - 3.5, y: y - 3.5, width: 7, height: 7, fill: c }];
  return ['path', { d: `M${x} ${y - 7.5}L${x + 7} ${y + 5}H${x - 7}Z`, fill: c, stroke: '#0a0c0f', 'stroke-width': 1.5 }];
}
const swatch = (s, c) => { const [t, a] = mark(s.shape, 9, 9, c); if (s.shape === 'halo') a.r = 8; return `<svg width="18" height="18" viewBox="0 0 18 18" style="vertical-align:middle;margin-right:5px" aria-hidden="true"><${t} ${Object.entries(a).map(([k, v]) => `${k}="${v}"`).join(' ')}/></svg>`; };

// A series may bring "raw", the values for the tooltip and the table where "y" has gaps, and a scatter
// series a "shape" (ring, halo, square, triangle). refs: [{y, name}] draws dashed reference lines.
function lineChart(host, o) {
  host.innerHTML = '';
  const W = 640, H = 340, m = { l: 58, r: 96, t: 16, b: 46 };
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': o.title || '' }, host);
  const areas = o.areas || [];   // shaded polygons behind the lines: {x, y, color, name}
  const xs = o.series.flatMap(s => s.x).concat(areas.flatMap(a => a.x)).filter(v => isFinite(v)),
        ys = o.series.flatMap(s => s.y).concat(areas.flatMap(a => a.y)).filter(v => isFinite(v));
  let [x0, x1] = o.xRange || [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = o.yRange || [Math.min(...ys), Math.max(...ys)];
  if (!o.yRange && !o.yLog) { const pad = (y1 - y0) * 0.06 || 1; y0 -= pad; y1 += pad; }
  const X = o.xLog ? v => m.l + (Math.log10(v) - Math.log10(x0)) / (Math.log10(x1) - Math.log10(x0)) * (W - m.l - m.r)
                   : v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = o.yLog ? v => H - m.b - (Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) * (H - m.t - m.b)
                   : v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const g = el('g', {}, svg);
  for (const t of (o.yLog ? logTicks(y0, y1).filter(v => /^1/.test(v.toExponential())) : niceTicks(y0, y1))) { el('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }, g); el('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, g).textContent = fmt(t); }
  for (const t of (o.xLog ? logTicks(x0, x1, Math.log10(x1 / x0) > 3.5) : niceTicks(x0, x1, 6))) { el('line', { x1: X(t), x2: X(t), y1: H - m.b, y2: H - m.b + 5, class: 'axis' }, g); el('text', { x: X(t), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick' }, g).textContent = (o.xLog ? fmtSI : fmt)(t); }
  el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' }, g);
  el('text', { x: (m.l + W - m.r) / 2, y: H - 8, 'text-anchor': 'middle', class: 'lab' }, g).textContent = o.xLabel || '';
  el('text', { x: 14, y: (m.t + H - m.b) / 2, transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, 'text-anchor': 'middle', class: 'lab' }, g).textContent = o.yLabel || '';
  areas.forEach(a => el('polygon', { points: a.x.map((x, j) => `${X(Math.max(x0, Math.min(x1, x))).toFixed(1)},${Y(Math.max(y0, Math.min(y1, a.y[j]))).toFixed(1)}`).join(' '),
    fill: a.color || '#9aa3ae', 'fill-opacity': a.opacity || 0.22, stroke: 'none' }, svg));
  (o.refs || []).forEach(q => { el('line', { x1: m.l, x2: W - m.r, y1: Y(q.y), y2: Y(q.y), stroke: '#9aa3ae', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }, svg);
    el('text', { x: W - m.r + 8, y: Y(q.y) + 4, class: 'lab' }, svg).textContent = q.name; });
  const ends = [];
  o.series.forEach((s, i) => {
    const c = s.color || PG_COLORS[i % PG_COLORS.length];
    const runs = [[]];   // break the line at gaps (non-finite values)
    s.x.forEach((x, j) => { if (isFinite(s.y[j])) runs[runs.length - 1].push(`${X(x).toFixed(1)},${Y(Math.max(y0, Math.min(y1, s.y[j]))).toFixed(1)}`); else if (runs[runs.length - 1].length) runs.push([]); });
    if (s.stems) s.x.forEach((x, j) => el('line', { x1: X(x), x2: X(x), y1: H - m.b, y2: Y(Math.max(y0, s.y[j])), stroke: c, 'stroke-width': 2 }, svg));
    else if (!s.scatter) runs.filter(r => r.length).forEach(r => el('polyline', { points: r.join(' '), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-dasharray': s.dash ? '6 4' : '', 'stroke-linejoin': 'round' }, svg));
    if (s.shape) s.x.forEach((x, j) => { if (isFinite(s.y[j]) && s.y[j] >= y0) { const [t, a] = mark(s.shape, X(x), Y(Math.min(y1, s.y[j])), c); el(t, a, svg); } });
    else if (s.markers || s.stems || s.scatter) s.x.forEach((x, j) => { if (isFinite(s.y[j]) && s.y[j] >= y0) el('circle', { cx: X(x), cy: Y(Math.min(y1, s.y[j])), r: s.scatter ? 2.5 : 4, fill: c, 'fill-opacity': s.scatter ? 0.7 : 1, stroke: s.scatter ? 'none' : '#0a0c0f', 'stroke-width': 2 }, svg); });
    let j = s.x.length - 1; while (j > 0 && !isFinite(s.y[j])) j--; if (isFinite(s.y[j])) ends.push({ y: Y(Math.max(y0, Math.min(y1, s.y[j]))), name: s.name, c });
  });
  if (o.directLabels !== false && o.series.length > 1 && o.series.length <= 4) {  // direct labels at line ends, de-overlapped (directLabels: false = legend only)
    ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    ends.forEach(e => el('text', { x: W - m.r + 8, y: e.y + 4, class: 'dl' }, svg).textContent = e.name);
  }
  if (o.series.length + areas.length > 1) {
    const lg = document.createElement('div'); lg.className = 'legend';
    lg.innerHTML = o.series.map((s, i) => s.hideLegend ? '' : s.shape ? `<span>${swatch(s, s.color || PG_COLORS[i])}${s.name}</span>` : `<span><i style="background:${s.color || PG_COLORS[i]};${s.dash ? 'background:repeating-linear-gradient(90deg,' + (s.color || PG_COLORS[i]) + ' 0 6px,transparent 6px 10px)' : ''}"></i>${s.name}</span>`).join('')
      + areas.filter(a => a.name !== '').map(a => `<span><i style="background:${a.color || '#9aa3ae'};opacity:0.5;height:10px"></i>${a.name || ''}</span>`).join('');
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
      return `<div>${s.shape ? swatch(s, s.color || PG_COLORS[i]) : `<i style="background:${s.color || PG_COLORS[i]}"></i>`}${s.name}: ${fmt((s.raw || s.y)[k])}${o.unit ? ' ' + o.unit : ''}</div>`;
    }).join('');
    tip.style.display = 'block'; const hx = (ev.clientX - host.getBoundingClientRect().left);
    tip.style.left = Math.min(hx + 14, host.clientWidth - 190) + 'px'; tip.style.top = '40px';
  });
  hit.addEventListener('mouseleave', () => { cross.setAttribute('visibility', 'hidden'); tip.style.display = 'none'; });
  const cols = [o.xLabel || 'x', ...o.series.map(s => s.name)];
  const s0 = o.series[0], every = Math.max(1, Math.floor(s0.x.length / 40));
  const at = (s, x, j) => { const k = s === s0 || s.x === s0.x ? j : s.x.indexOf(x); const v = (s.raw || s.y)[k]; return k >= 0 && isFinite(v) ? v : null; };   // same x only
  tableView(host, cols, s0.x.map((x, j) => [x, j]).filter(([, j]) => j % every === 0).map(([x, j]) => [x, ...o.series.map(s => at(s, x, j))]));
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
  const flat = o.z.flat().filter(v => v != null && isFinite(v)), hi = o.hi != null ? o.hi : Math.max(...flat), lo = o.lo != null ? o.lo : o.floor != null ? hi - o.floor : Math.min(...flat);   // o.hi / o.lo pin the colour scale
  const ctx = cv.getContext('2d'), img = ctx.createImageData(cv.width, cv.height);
  o.z.forEach((row, r) => row.forEach((v, c) => { const k = ((cv.height - 1 - r) * cv.width + c) * 4;
    if (v == null || !isFinite(v)) { img.data.set([58, 63, 71, 255], k); return; }
    if (o.palette) { const P = o.palette[Math.max(0, Math.min(o.palette.length - 1, Math.round(v - lo)))]; img.data.set([P[0], P[1], P[2], 255], k); return; }   // categories lo, lo + 1, ...
    const t = o.reverse ? (hi - v) / (hi - lo) : (v - lo) / (hi - lo); const [R, G, B] = rampColor(t); img.data.set([R, G, B, 255], k); }));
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
  if (o.palette) o.palette.forEach((P, i) => { const yy = m.t + 4 + i * 22;      // categorical legend instead of the colour bar
    el('rect', { x: W - m.r + 8, y: yy, width: 12, height: 12, fill: `rgb(${P[0]},${P[1]},${P[2]})`, stroke: '#c9ced6', 'stroke-width': 0.5 }, svg);
    el('text', { x: W - m.r + 24, y: yy + 10, class: 'tick' }, svg).textContent = (o.categories || [])[i] || fmt(lo + i); });
  else if (flat.length) for (let i = 0; i < 40; i++) { const [R, G, B] = rampColor(i / 39); el('rect', { x: W - m.r + 16, y: H - m.b - (i + 1) * (H - m.t - m.b) / 40, width: 12, height: (H - m.t - m.b) / 40 + 0.5, fill: `rgb(${R},${G},${B})` }, svg); }
  if (o.polys) { const fx = v => Math.max(m.l, Math.min(W - m.r, X(v))), fy = v => Math.max(m.t, Math.min(H - m.b, Y(v)));
    o.polys.forEach(([px, py]) => el('polyline', { points: px.map((v, i) => fx(v) + ',' + fy(py[i])).join(' '), fill: 'none', stroke: o.polyColor || '#c9ced6', 'stroke-width': o.polyWidth || 0.8 }, svg)); }
  if (o.points) o.points.x.forEach((px, i) => { const cx = X(px), cy = Y(o.points.y[i]);
    el('circle', { cx, cy, r: 4.5, fill: '#0a0c0f', stroke: '#fff', 'stroke-width': 2 }, svg); });
  if (o.points && o.points.name) el('text', { x: m.l, y: H - m.b + 34, class: 'tick' }, svg).textContent = '○ ' + o.points.name;
  if (flat.length && !o.palette) el('text', { x: W - m.r + 32, y: m.t + 10, class: 'tick' }, svg).textContent = fmt(o.reverse ? lo : hi) + ' ' + (o.unit || '');
  if (flat.length && !o.palette) el('text', { x: W - m.r + 32, y: H - m.b, class: 'tick' }, svg).textContent = fmt(o.reverse ? hi : lo);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  svg.addEventListener('mousemove', ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width, py = (ev.clientY - r.top) * H / r.height;
    const c = Math.floor((px - m.l) / (W - m.l - m.r) * o.z[0].length), rr = Math.floor((H - m.b - py) / (H - m.t - m.b) * o.z.length);
    if (c < 0 || rr < 0 || c >= o.z[0].length || rr >= o.z.length) { tip.style.display = 'none'; return; }
    const zv = o.z[rr][c], zs = zv == null ? (o.nullLabel || 'n/a') : o.categories ? o.categories[Math.round(zv - lo)] : fmt(zv) + ' ' + (o.unit || '');
    tip.innerHTML = `${o.xLabel.split(' (')[0]}: ${fmt(o.x[c])}<br>${o.yLabel.split(' (')[0]}: ${fmt(o.y[rr])}<br><b>${zs}</b>`;
    tip.style.display = 'block'; tip.style.left = Math.min(ev.clientX - r.left + 14, r.width - 170) + 'px'; tip.style.top = (ev.clientY - r.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => tip.style.display = 'none');
  const every = Math.max(1, Math.floor(o.y.length / 20));
  tableView(host, [o.yLabel + ' \\ ' + o.xLabel, ...o.x.filter((_, j) => j % 8 === 0).map(fmt)],
    o.y.map((y, r) => [y, ...o.z[r].filter((_, j) => j % 8 === 0)]).filter((_, r) => r % every === 0));
}

// Tiles of a few kinds: one row per user, one column per block, say. o.z holds the kind of every tile (null:
// left out), o.kinds [{name, color, mark: 'dot' | 'ring'}], o.split {after, names} parts the rows in two groups,
// o.tip(row, column) gives the tooltip and o.table {cols, rows} the data table.
const tileMark = (k, x, y, a) => !k.mark ? '' : `<circle cx="${x + a / 2}" cy="${y + a / 2}" r="${a / 4.5}" ${k.mark === 'dot' ? 'fill="#0a0c0f"' : 'fill="none" stroke="#0a0c0f" stroke-width="2"'}/>`;
const tileLegend = kinds => kinds.map(k => `<span><svg width="14" height="14" viewBox="0 0 14 14" style="vertical-align:-2px;margin-right:7px" aria-hidden="true"><rect width="14" height="14" rx="2" fill="${k.color}"/>${tileMark(k, 0, 0, 14)}</svg>${k.name}</span>`).join('');
function tileMap(host, o) {
  host.innerHTML = ''; host.style.position = 'relative';
  const A = 16, P = 19, m = { l: 48, t: 4, b: 42 }, nr = o.z.length, nc = o.z[0].length, cut = o.split ? o.split.after : nr, gap = o.split ? 12 : 0;
  const X = c => m.l + c * P, Y = r => m.t + r * P + (r >= cut ? gap : 0), W = m.l + nc * P + 4, H = Y(nr - 1) + P + m.b;
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': o.title || '' }, host);
  const text = (x, y, t, cls, turn, anchor) => el('text', { x, y, class: cls, 'text-anchor': anchor || 'middle', ...(turn ? { transform: `rotate(-90 ${x} ${y})` } : {}) }, svg).textContent = t;
  o.z.forEach((row, r) => row.forEach((v, c) => { const k = v == null ? null : o.kinds[v], g = el('g', {}, svg);
    g.innerHTML = k ? `<rect x="${X(c)}" y="${Y(r)}" width="${A}" height="${A}" rx="2" fill="${k.color}"/>${tileMark(k, X(c), Y(r), A)}`
      : `<rect x="${X(c) + 0.5}" y="${Y(r) + 0.5}" width="${A - 1}" height="${A - 1}" rx="2" fill="none" stroke="#ffffff26"/>`; }));
  const marked = n => [...new Set([1, ...Array.from({ length: n }, (_, i) => i + 1).filter(i => i % (n > 12 ? 5 : 4) === 0), n])];
  marked(nr).forEach(i => text(m.l - 7, Y(i - 1) + 12, i, 'tick', false, 'end'));
  marked(nc).forEach(i => text(X(i - 1) + A / 2, H - m.b + 13, i, 'tick'));
  text(m.l + nc * P / 2, H - 6, o.colLabel, 'lab');
  if (o.split) { text(13, (Y(0) + Y(cut - 1) + P) / 2, o.split.names[0], 'lab', true); text(13, (Y(cut) + Y(nr - 1) + P) / 2, o.split.names[1], 'lab', true); }
  const tip = document.createElement('div'); tip.className = 'tip'; host.appendChild(tip);
  svg.addEventListener('mousemove', ev => { const b = svg.getBoundingClientRect(), x = (ev.clientX - b.left) * W / b.width, y = (ev.clientY - b.top) * H / b.height;
    const c = Math.floor((x - m.l) / P), r = o.z.findIndex((_, i) => y >= Y(i) && y < Y(i) + P);
    if (c < 0 || c >= nc || r < 0) { tip.style.display = 'none'; return; }
    tip.innerHTML = o.tip(r, c); tip.style.display = 'block'; tip.style.left = Math.max(0, Math.min(ev.clientX - b.left + 14, b.width - 170)) + 'px'; tip.style.top = (ev.clientY - b.top + 14) + 'px'; });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
  tableView(host, o.table.cols, o.table.rows);
}

// Extruded-building 3D view on a canvas: drag to rotate, wheel to zoom.
function scene3d(host, o) {
  host.innerHTML = '';
  const cv = document.createElement('canvas'); const W = 1280, H = 680; cv.width = W; cv.height = H;
  cv.style.width = '100%'; cv.style.cursor = 'grab'; cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', o.title || '3D view of the buildings');
  host.appendChild(cv);
  const note = document.createElement('p'); note.className = 'tick'; note.style.margin = '6px 0 0'; note.textContent = 'Drag to rotate, scroll to zoom.'; host.appendChild(note);
  const ctx = cv.getContext('2d');
  let az = o.az ?? -35, el3 = o.el ?? 32, zoom = o.zoom ?? 1;
  let logoImg = null, P = null; const cz = (o.center && o.center[2]) || 0;
  if (o.logo) { logoImg = { black: new Image(), white: new Image() };
    logoImg.black.onload = logoImg.white.onload = () => draw();
    logoImg.black.src = o.logo.black; logoImg.white.src = o.logo.white; }
  const B = o.buildings; let xs = [], ys = [], hmax = 1;
  B.forEach(b => { xs.push(...b.x); ys.push(...b.y); hmax = Math.max(hmax, b.h); });
  const cx = o.center ? o.center[0] : (Math.min(...xs) + Math.max(...xs)) / 2, cy = o.center ? o.center[1] : (Math.min(...ys) + Math.max(...ys)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1);
  function drawLogo(w) {             // the logo painted on a wall (orthographic view: affine map is exact)
    const img = logoImg && logoImg.black; if (!img || !img.complete || !img.naturalWidth) return;
    const ar = img.naturalHeight / img.naturalWidth, hgt = Math.min((w.h - w.b) * 0.3, w.L * 0.6 * ar, 50);
    const wid = hgt / ar, u0 = (w.L - wid) / 2 / w.L, u1 = 1 - u0, ex = w.x1 - w.x0, ey = w.y1 - w.y0;
    const zt = w.h - Math.min(6, (w.h - w.b) * 0.05);
    let TL = P(w.x0 + ex * u0, w.y0 + ey * u0, zt), TR = P(w.x0 + ex * u1, w.y0 + ey * u1, zt), BL = P(w.x0 + ex * u0, w.y0 + ey * u0, zt - hgt);
    let a1 = (TR[0] - TL[0]) / img.naturalWidth, b1 = (TR[1] - TL[1]) / img.naturalWidth;
    const c1 = (BL[0] - TL[0]) / img.naturalHeight, d1 = (BL[1] - TL[1]) / img.naturalHeight;
    if (a1 * d1 - b1 * c1 < 0) return;     // wall seen from behind
    ctx.save(); ctx.setTransform(a1, b1, c1, d1, TL[0], TL[1]); ctx.drawImage(img, 0, 0); ctx.restore();
  }
  function draw() {
    const a = az * Math.PI / 180, e = el3 * Math.PI / 180, s = zoom * 0.95 * Math.min(W, H * 1.6) / span;
    const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    P = (x, y, z) => { const u = (x - cx) * ca - (y - cy) * sa, v = (x - cx) * sa + (y - cy) * ca;
      return [W / 2 + u * s, H * 0.58 - (v * se + (z - cz) * ce) * s, v * ce - (z - cz) * se]; };   // [sx, sy, depth]
    ctx.fillStyle = '#0a0c0f'; ctx.fillRect(0, 0, W, H);
    // ground grid
    ctx.strokeStyle = '#1d2128'; ctx.lineWidth = 1;
    const g = Math.pow(10, Math.floor(Math.log10(span / 4))), r = span * 0.75;
    for (let t = -r; t <= r; t += g) { let p = P(cx + t, cy - r, 0), q = P(cx + t, cy + r, 0); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
      p = P(cx - r, cy + t, 0); q = P(cx + r, cy + t, 0); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
    const faces = [];
    const view = [sa * ce * 0 + Math.sin(a) * 0, 0, 0];
    B.forEach(b => { const n = b.x.length;
      let ar = 0; for (let i = 0; i < n; i++) { const j = (i + 1) % n; ar += b.x[i] * b.y[j] - b.x[j] * b.y[i]; }
      const sg = ar >= 0 ? 1 : -1;                      // outward normals for either winding
      let logoWall = -1, logoLen = 0;
      let logoRun = null;
      if (b.hl && logoImg) { let best = -1;     // widest east-facing wall, joining collinear edges
        for (let i = 0; i < n; i++) { const ang = k2 => Math.atan2(b.y[(k2 + 1) % n] - b.y[k2], b.x[(k2 + 1) % n] - b.x[k2]);
          const a0 = ang(i); let j = i; while (j - i < n - 1 && Math.abs(Math.sin(ang((j + 1) % n) - a0)) < 0.08 && Math.cos(ang((j + 1) % n) - a0) > 0) j++;
          const e = (j + 1) % n, ex = b.x[e] - b.x[i], ey = b.y[e] - b.y[i], L = Math.hypot(ex, ey), nx = sg * ey / (L || 1);
          const sc2 = L * Math.max(0, nx); if (sc2 > best) { best = sc2; logoWall = i; logoLen = j - i + 1; logoRun = { x0: b.x[i], y0: b.y[i], x1: b.x[e], y1: b.y[e], b: b.b, h: b.h, L }; } } }
      for (let i = 0; i < n; i++) { if (logoWall >= 0 && i !== logoWall && ((i - logoWall + n) % n) < logoLen) continue;
        const j = (i === logoWall ? i + logoLen : i + 1) % n, x0 = b.x[i], y0 = b.y[i], x1 = b.x[j], y1 = b.y[j];
        const pts = [P(x0, y0, b.b), P(x1, y1, b.b), P(x1, y1, b.h), P(x0, y0, b.h)];
        const nx = sg * (y1 - y0), ny = -sg * (x1 - x0), L = Math.hypot(nx, ny) || 1;
        const shade = 0.45 + 0.4 * Math.max(0, (nx * 0.6 + ny * 0.8) / L);
        faces.push({ pts, d: pts.reduce((s2, p) => s2 + p[2], 0) / 4, c: shade, h: b.h, hl: b.hl,
                     logo: i === logoWall ? logoRun : null }); }
      faces.push({ pts: b.x.map((x, i) => P(x, b.y[i], b.h)), d: Math.min(...b.x.map((x, i) => P(x, b.y[i], b.h)[2])) - 1e-3, c: 1.0, h: b.h, roof: true, hl: b.hl }); });
    faces.sort((p, q) => q.d - p.d);
    for (const f of faces) {
      const t = f.h / hmax, base = f.hl ? [246, 244, 238] : [51 + 100 * t, 140 + 50 * t, 237];
      const k = f.hl ? (f.roof ? 1.0 : 0.55 + 0.45 * f.c) : f.c * (f.roof ? 0.75 : 0.55);
      ctx.fillStyle = `rgb(${base.map(v => Math.round(Math.min(255, v * k))).join(',')})`;
      ctx.strokeStyle = f.hl ? (f.roof ? '#fbb315' : 'rgba(251,179,21,0.25)') : 'rgba(10,12,15,0.9)'; ctx.lineWidth = f.hl && f.roof ? 2 : 0.8;
      ctx.beginPath(); f.pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); ctx.fill(); ctx.stroke();
      if (f.logo) drawLogo(f.logo); }
    if (o.rays) { const RC = ['#ffffff', '#fbb315', '#ff6b6b', '#9b8cff', '#5fd3a5'];
      o.rays.slice().reverse().forEach(r => { ctx.strokeStyle = RC[r.kind] || '#fff'; ctx.globalAlpha = r.alpha ?? 0.85; ctx.lineWidth = r.w ?? (r.kind <= 1 ? 3.2 : 1.4);
        ctx.beginPath(); r.pts.forEach((q, i) => { const s2 = P(q[0], q[1], q[2]); i ? ctx.lineTo(s2[0], s2[1]) : ctx.moveTo(s2[0], s2[1]); }); ctx.stroke(); });
      ctx.globalAlpha = 1;
      if (o.probe) { const q = P(o.probe[0], o.probe[1], o.probe[2]); ctx.fillStyle = '#5fd3a5'; ctx.beginPath(); ctx.arc(q[0], q[1], 7, 0, 2 * Math.PI); ctx.fill();
        ctx.font = '22px Barlow, sans-serif'; ctx.fillText(o.probeLabel || 'UE', q[0] + 12, q[1] + 6); } }
    if (o.pin) { const p = P(o.pin.x, o.pin.y, o.pin.z), top = p[1] - 70;
      ctx.font = '600 21px Barlow, sans-serif'; const tw = ctx.measureText(o.pin.label).width, lw = logoImg ? 22 : 0;
      const bw = tw + lw + 30, bx = Math.min(W - bw - 8, Math.max(8, p[0] - bw / 2)), by = Math.max(8, top - 40);
      ctx.strokeStyle = '#fbb315'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(p[0], by + 40); ctx.stroke();
      ctx.fillStyle = 'rgba(10,12,15,0.92)'; ctx.fillRect(bx, by, bw, 40); ctx.strokeRect(bx, by, bw, 40);
      if (logoImg) ctx.drawImage(logoImg.white, bx + 10, by + 5, 18, 30);
      ctx.fillStyle = '#fff'; ctx.fillText(o.pin.label, bx + 16 + lw, by + 27); }
    if (o.tx) { const p = P(o.tx[0], o.tx[1], o.tx[2]), q = P(o.tx[0], o.tx[1], 0);
      ctx.strokeStyle = '#fbb315'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
      ctx.fillStyle = '#fbb315'; ctx.beginPath(); ctx.arc(p[0], p[1], 7, 0, 2 * Math.PI); ctx.fill();
      ctx.font = '22px Barlow, sans-serif'; ctx.fillText(o.txLabel || 'BS', p[0] + 12, p[1] - 8); }
    if (o.caption) { ctx.fillStyle = '#8b939e'; ctx.font = '20px Barlow, sans-serif'; ctx.fillText(o.caption, 16, H - 16); }
  }
  let drag = null;
  cv.addEventListener('pointerdown', ev => { drag = [ev.clientX, ev.clientY, az, el3]; cv.setPointerCapture(ev.pointerId); cv.style.cursor = 'grabbing'; });
  cv.addEventListener('pointermove', ev => { if (!drag) return; az = drag[2] + (ev.clientX - drag[0]) * 0.4; el3 = Math.max(8, Math.min(85, drag[3] + (ev.clientY - drag[1]) * 0.3)); draw(); });
  cv.addEventListener('pointerup', () => { drag = null; cv.style.cursor = 'grab'; });
  cv.addEventListener('wheel', ev => { ev.preventDefault(); zoom = Math.max(0.4, Math.min(5, zoom * (ev.deltaY < 0 ? 1.1 : 0.9))); draw(); }, { passive: false });
  draw();
}

window.PGCharts = { lineChart, heatmap, tileMap, tileLegend, scene3d, PG_COLORS };
})();
