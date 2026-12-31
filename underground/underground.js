// Under the ground: the 3D walk (tunnel3d.js), the places, and three demos (py/underground_demos.py).
(() => {
const $ = id => document.getElementById(id);
const BASE = new URL('../', document.currentScript.src), DATA = new URL('data/underground/', BASE);
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const { lineChart } = window.PGCharts;
const RAMP = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
const hz = f => f >= 1e9 ? +(f / 1e9).toFixed(2) + ' GHz' : f >= 1e6 ? +(f / 1e6).toFixed(1) + ' MHz' : f >= 1e3 ? +(f / 1e3).toFixed(1) + ' kHz' : f + ' Hz';
const open = (d, f) => 20 * Math.log10(4 * Math.PI * d * f / 299792458);
const esc = t => t.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const kept = {};
const place = id => kept[id] || (kept[id] = fetch(new URL(id + '.json', DATA)).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }));
const picture = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = new URL(src, DATA); });

// ---- the walk ----
let view = null, now = null, wanted = null;
const PAUSE = '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 2h4v12H3zM9 2h4v12H9z" fill="currentColor"/></svg>', PLAY = '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2l10 6-10 6z" fill="currentColor"/></svg>';
const lossAt = (p, d) => { const c = p.curve; if (d <= c.x[0]) return c.loss[0]; let i = 0; while (i < c.x.length - 2 && c.x[i + 1] < d) i++; return c.loss[i] + (c.loss[i + 1] - c.loss[i]) * (d - c.x[i]) / (c.x[i + 1] - c.x[i]); };
function moved(s, end, first) {
  $('u-x').value = 1000 * (s - first) / (end - 3 - first);
  if (!now) return;
  const d = Math.abs(s), far = d >= now.curve.x[0];
  $('u-at').textContent = far ? `${Math.round(d)} m away: ${Math.round(lossAt(now, d))} dB lost, open air ${Math.round(open(d, now.fc))} dB` : `${Math.round(d)} m from the antenna`;
}
function playing(on) { view.play(on); $('u-play').innerHTML = on ? PAUSE : PLAY; $('u-play').setAttribute('aria-label', on ? 'Pause' : 'Play'); }
const SIZE = p => p.id === 'sitarjevec' ? 'about 2.4 m wide and high, from a laser scan' : `${+p.size[0].toFixed(1)} m wide, ${+p.size[1].toFixed(1)} m high`;
const NOTE = {
  'mars-lava-tube': 'The size of the cave is our assumption: spacecraft saw seven openings of 100 to 225 m.', 'moon-settlement': 'The street is our own design. 3 m wide side streets open every 40 m.',
  sitarjevec: 'The shape is a real laser scan (Sitarjevec mine, Slovenia, CC BY 4.0). The signal is computed for a straight tunnel of the same mean size with walls as uneven as these.',
};
async function fly(id, run = true) {
  wanted = id;
  document.querySelectorAll('[data-go]').forEach(b => b.setAttribute('aria-pressed', b.dataset.go === id));
  try {
    const [p, img, scan] = await Promise.all([place(id), picture(id + '.png'), id === 'sitarjevec' ? fetch(new URL('mine.bin', DATA)).then(r => r.arrayBuffer()) : null]);
    if (wanted !== id) return;
    now = p; view.show(p, img, scan); view.mix(document.querySelector('[data-mix="0"]').getAttribute('aria-pressed') === 'true' ? 0 : 1);
    $('u-name').textContent = p.name; $('u-size').textContent = `${SIZE(p)}, ${hz(p.fc)}`; $('u-lo').textContent = p.range[0] + ' dB'; $('u-hi').textContent = p.range[1] + ' dB';
    $('u-note').textContent = `Drag to look around. The colour of the walls is the computed signal of one small antenna, the blue ball. Rocks and people are drawn for scale. ${NOTE[id] || ''}`;
    playing(run && !still);
  } catch (e) { console.error(e); $('u-name').textContent = 'This tunnel could not be loaded.'; }
}
view = window.TunnelView($('u-gl'), { onmove: moved, shift: (w, h) => w > 900 * (devicePixelRatio || 1) && w / h > 1.2 ? [.3, .06] : [0, 0] });
if (!view) { $('u-name').textContent = 'Your browser cannot show 3D.'; $('u-note').textContent = 'The places below show the same results as pictures and curves.'; }
else {
  document.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => fly(b.dataset.go)));
  document.querySelectorAll('[data-mix]').forEach(b => b.addEventListener('click', () => { document.querySelectorAll('[data-mix]').forEach(x => x.setAttribute('aria-pressed', x === b)); view.mix(Number(b.dataset.mix)); }));
  $('u-play').addEventListener('click', () => playing(!view.playing));
  $('u-x').addEventListener('input', e => { if (!now) return; playing(false); const [a, b] = view.range; view.go(a + e.target.value / 1000 * (b - a)); });
  fly('mars-lava-tube');
}

// ---- pictures ----
const color = t => { const k = Math.max(0, Math.min(.9999, t)) * 4, a = Math.floor(k); return RAMP[a].map((v, i) => v + (RAMP[a + 1][i] - v) * (k - a)); };
// a cross-section in grey (0: rock) to a canvas in colour
function paint(cv, w, h, grey, stretch) {
  const small = document.createElement('canvas'); small.width = w; small.height = h; const x = small.getContext('2d'), im = x.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { const g = grey(i); if (g) { im.data.set(color((g - 1) / 254), i * 4); im.data[i * 4 + 3] = 255; } }
  x.putImageData(im, 0, 0); cv.width = 480; cv.height = Math.round(480 * stretch); const y = cv.getContext('2d'); y.imageSmoothingQuality = 'high'; y.drawImage(small, 0, 0, cv.width, cv.height);
}

// ---- places ----
const GROUPS = [['all', 'All'], ['worlds', 'Moon and Mars'], ['roads', 'Trains and roads'], ['mines', 'Mines and caves'], ['soil', 'Soil and rescue']];
const KIND = { worlds: 'worlds', trains: 'roads', roads: 'roads', science: 'roads', mines: 'mines', caves: 'mines', soil: 'soil', rescue: 'soil' };
let list = [], group = 'all', chosen = null;
function filter(g) {
  group = g; document.querySelectorAll('#u-group button').forEach(b => b.setAttribute('aria-pressed', b.dataset.g === g));
  const here = list.filter(p => g === 'all' || KIND[p.group] === g);
  $('u-list').replaceChildren(...here.map(p => { const b = document.createElement('button'); b.type = 'button'; b.textContent = p.name; b.dataset.id = p.id; b.addEventListener('click', () => show(p.id)); return b; }));
  if (here.length) show(here.some(p => p.id === chosen) ? chosen : here[0].id);
}
$('u-group').replaceChildren(...GROUPS.map(([g, t]) => { const b = document.createElement('button'); b.type = 'button'; b.dataset.g = g; b.textContent = t; b.addEventListener('click', () => filter(g)); return b; }));
// These numbers change with the update that adds the waves scattered by uneven walls. Then this line goes.
const LATER = ['laerdal', 'sitarjevec', 'coal-mine', 'la-corona', 'moon-lava-tube', 'mars-lava-tube', 'moon-settlement'];
const links = p => p.source.length ? 'Sources: ' + p.source.map((s, i) => `<a href="${esc(s)}">${esc(new URL(s).hostname.replace(/^www\./, ''))}</a>`).join(', ') + '.' : 'No source: this is our own design.';
async function show(id) {
  chosen = id; document.querySelectorAll('#u-list button').forEach(b => b.setAttribute('aria-pressed', b.dataset.id === id));
  let p; try { p = await place(id); } catch { $('u-place').textContent = 'This place could not be loaded.'; return; }
  if (chosen !== id) return;
  const head = `<h3>${esc(p.name)}</h3><p class="wlead">${esc(p.what)}</p>`, foot = `<p class="wnote">${esc(p.sizes)} ${links(p)}</p>${LATER.includes(p.id) ? '<p class="wnote"><b>These numbers will change.</b> The waves that uneven walls scatter are not in them yet. An update in progress adds them: there will be more signal far away and behind corners.</p>' : ''}`;
  await (p.tunnel ? tunnel : ground)(p, head, foot);
}
async function tunnel(p, head, foot) {
  const end = p.length, whole = v => v >= Math.min(end, 3000) - 21 ? `${Math.round(Math.min(end, 3000)).toLocaleString('en-US')} m, all of it` : `${v.toLocaleString('en-US')} m`;
  const rows = [['Size', `${+p.size[0].toFixed(1)} m wide, ${+p.size[1].toFixed(1)} m high, ${Math.round(end).toLocaleString('en-US')} m long`], ['Usual frequency', hz(p.fc)]];
  if (p.roof) rows.push(['Through the roof', `${p.roof.thick} m of rock take ${Math.round(p.roof.loss[0])} dB at 450 MHz and ${Math.round(p.roof.loss[2])} dB at 2.4 GHz`]);
  if (p.corner) { const c = p.corner[1]; rows.push(['Around the corner', `${c.away} m into a side street the signal is ${Math.round(c.side - c.main)} dB weaker than straight on`]); }
  $('u-place').innerHTML = `<div>${head}<dl>${rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl><button type="button" class="btn" id="u-see">See it in 3D</button>
    <table class="ureach"><thead><tr><th>How far a radio reaches</th><th>Weak radio<small>can lose 100 dB, like Wi-Fi</small></th><th>Strong radio<small>can lose 140 dB, like a police radio</small></th></tr></thead><tbody>${p.reach.map(r => `<tr><th>${hz(r.fc)}</th><td>${whole(r.far[0])}</td><td>${whole(r.far[1])}</td></tr>`).join('')}</tbody></table>
    ${foot}</div><div><div class="ucuts">${p.cuts.map(c => `<figure><canvas role="img" aria-label="Signal across the tunnel ${c.at} m from the antenna"></canvas><figcaption>${c.at} m away</figcaption></figure>`).join('')}</div>
    <div class="wramp" style="margin:10px 0 24px"><span>30 dB weaker</span><i></i><span>strongest</span><small>signal across the tunnel, simulated</small></div><div class="card"><h4>Loss along the tunnel at ${hz(p.fc)}</h4><div id="u-loss"></div></div></div>`;
  $('u-see').hidden = !view;
  $('u-see').addEventListener('click', () => { fly(p.id); $('fly').scrollIntoView({ behavior: still ? 'auto' : 'smooth' }); });
  const c = p.curve, s = [{ name: 'In the tunnel', x: c.x, y: c.loss }, { name: 'Open air', x: c.x, y: c.open, color: '#9aa3ae' }];
  if (c.other) s.splice(1, 0, { name: 'With a train', x: c.x, y: c.other.loss, color: '#e76624' });
  lineChart($('u-loss'), { xLabel: 'Distance from the antenna (m)', yLabel: 'Loss (dB), mean over ' + c.window + ' m', unit: 'dB', series: s });
  if (c.other) $('u-loss').insertAdjacentHTML('beforeend', `<p class="wnote">Train: ${esc(c.other.name.replace('with a train ', ''))}, metal, in the middle of the tunnel.</p>`);
  const img = await picture(p.id + '-cuts.png'), k = document.createElement('canvas'), w = img.width / p.cuts.length; k.width = img.width; k.height = img.height;
  const x = k.getContext('2d'); x.drawImage(img, 0, 0); const d = x.getImageData(0, 0, k.width, k.height).data;
  if (chosen !== p.id) return;
  document.querySelectorAll('.ucuts canvas').forEach((cv, i) => paint(cv, w, img.height, j => d[((Math.floor(j / w)) * img.width + i * w + j % w) * 4], p.size[1] / p.size[0]));
}
async function ground(p, head, foot) {
  const n = Object.entries(p.points), rows = [['Usual frequency', hz(p.fc)]];
  if (p.call) {
    const word = q => q >= 45 ? 'voice' : q >= 20 ? 'short texts' : q >= 0 ? 'a slow beep' : 'nothing';
    for (const c of p.call) { const q = Math.max(...c.quality); rows.push([`From the ${esc(c.from)}`, `best near ${hz(c.best)}: ${Math.round(q)} dB over the noise in 1 Hz, enough for ${word(q)}`]); }
    rows.push(['Loops', `${p.coil[0]} m radius, ${p.coil[1]} turn${p.coil[1] > 1 ? 's' : ''}, ${p.power} W, the same at both ends`]);
  } else rows.push(['Loss', `${Math.round(p.loss)} dB from the ${esc(n[0][0])} to the ${esc(n[1][0])}`]);
  $('u-place').innerHTML = `<div>${head}<dl>${rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>${foot}</div><div>${cut(p)}<div class="card" style="margin-top:20px"><h4>${p.call ? 'Signal over noise, in 1 Hz' : 'Loss between antennas without gain'}</h4><div id="u-loss"></div></div></div>`;
  if (p.call) lineChart($('u-loss'), { xLabel: 'Frequency (Hz)', yLabel: 'Signal over noise (dB)', unit: 'dB', xLog: true, yRange: [-40, Math.max(...p.call.flatMap(c => c.quality)) + 8], series: p.call.map((c, i) => ({ name: i ? 'Up' : 'Down', color: i ? '#e76624' : undefined, x: c.fc.filter((_, j) => c.quality[j] >= -40), y: c.quality.filter(v => v >= -40) })) });
  else lineChart($('u-loss'), { xLabel: p.chart.xLabel, yLabel: 'Loss (dB)', unit: 'dB', xLog: !!p.chart.log, series: p.chart.series.map(s => ({ name: s.name, x: p.chart.x, y: s.y })) });
}
// The ground cut open: layers, both ends of the link. Heights and depths have scales of their own.
function cut(p) {
  const W = 640, H = 250, n = Object.entries(p.points), xs = n.map(q => q[1][0]), zs = n.map(q => q[1][2]), top = Math.max(...zs), low = Math.min(...zs), under = top < -1;
  const Y = under ? () => 130 : z => z >= 0 ? 78 - 48 * z / Math.max(top, 1e-9) * (top > 0 ? 1 : 0) : 78 + 120 * z / low, X = x => xs[0] === xs[1] ? 320 : 130 + 380 * (x - Math.min(...xs)) / (Math.max(...xs) - Math.min(...xs));
  const tone = { 'farm-field': '#4a3522', 'street-pipe': '#3b3128', glacier: '#2f5f7a', 'salt-mine': '#5b5f66', 'rescue-mine': '#46403a', 'cave-rescue': '#54503f', 'clay-laboratory': '#4d3a30' }[p.id];
  const how = z => under ? `${-z} m deep` : z >= 0 ? (p.call ? 'at the ground' : `${z} m high`) : z > -1 ? `${Math.round(-z * 100)} cm deep` : `${-z} m deep`;
  const dot = ([name, q], i) => {
    const x = X(q[0]), y = Y(q[2]), mast = q[2] > 0 && !p.call, right = x > 400;
    const [tx, ty] = under ? [x + (right ? 60 : -60), y + 46] : p.call ? [x + 74, y + 5] : [x + (right ? -14 : 14), y + (q[2] > 0 ? -4 : 6)];
    return `${mast ? `<path d="M${x} 78V${y}" stroke="#fff" stroke-width="2"/>` : ''}${p.call ? `<ellipse cx="${x}" cy="${y}" rx="60" ry="9" fill="none" stroke="#fff" stroke-width="2.4"/>` : `<circle cx="${x}" cy="${y}" r="6" fill="#5b9eff" stroke="#fff" stroke-width="2"/>`}
    <text x="${tx}" y="${ty}" ${right ? 'text-anchor="end" ' : ''}fill="#fff" font-size="15" font-weight="600" font-family="Barlow,sans-serif" style="paint-order:stroke;stroke:#04060a;stroke-width:4px">${esc(name)}, ${how(q[2])}</text>`;
  };
  const [a, b] = n.map(q => [X(q[1][0]), Y(q[1][2])]);
  const layers = p.id === 'street-pipe' ? `<rect x="0" y="78" width="${W}" height="10" fill="#1c1d20"/><rect x="0" y="88" width="${W}" height="32" fill="#6a665e"/>` : '';
  return `<svg class="uground" viewBox="0 0 ${W} ${H}" role="img" aria-label="A cut through the ground with both ends of the link">${under ? `<rect width="${W}" height="${H}" fill="${tone}"/><rect x="70" y="104" width="120" height="52" fill="#04060a"/><rect x="450" y="104" width="120" height="52" fill="#04060a"/>` : `<rect x="0" y="78" width="${W}" height="${H - 78}" fill="${tone}"/>${layers}`}
    <path d="M${a}L${b}" stroke="#fde725" stroke-width="2" stroke-dasharray="6 6"/>${n.map(dot).join('')}<text x="12" y="${H - 12}" fill="#c3cad3" font-size="13" font-family="Barlow,sans-serif">Not to scale</text></svg>`;
}
fetch(new URL('index.json', DATA)).then(r => r.json()).then(j => { list = j.places; filter('worlds'); }).catch(() => { $('u-list').textContent = 'The list of places could not be loaded.'; });

// ---- homes on the Moon and Mars, in numbers from the same files ----
Promise.all(['moon-settlement', 'mars-settlement', 'mars-lava-tube'].map(place)).then(([a, b, c]) => {
  const k = a.corner[1], roof = a.roof.loss, near = (p, key) => { const c = p.curve, v = c[key].filter((_, i) => c.x[i] >= 150 && c.x[i] <= 250); return -10 * Math.log10(v.reduce((t, l) => t + 10 ** (-l / 10), 0) / v.length); };
  const at = near(a, 'loss'), air = near(a, 'open');
  const facts = [[`${Math.round(at)} dB`, 'Down the street', `Lost over 200 m at 2.4 GHz, the mean from 150 to 250 m. Open air takes ${Math.round(air)} dB: the walls guide the signal. One Wi-Fi station can serve ${a.reach[2].far[0]} m of a straight street.`],
    [`${Math.round(k.side - k.main)} dB`, 'Around the corner', `What a phone loses ${k.away} m into a side street, on top of the loss straight on. Every side street needs a small station of its own.`],
    [`${Math.round(roof[0])} dB`, 'Through the roof', `What ${a.roof.thick} m of dry Moon rock take at 450 MHz. At 2.4 GHz it is ${Math.round(roof[2])} dB. On the Earth, ${a.roof.thick} m of wet clay would take about 190 dB at 450 MHz.`],
    [`${c.reach[2].far[0]} m`, 'In a great cave', `How far Wi-Fi reaches along a cave of ${Math.round(c.size[0])} by ${Math.round(c.size[1])} m on Mars. Its walls stand too far apart to guide the signal, and low antennas lose most over the ground.`]];
  $('u-facts').innerHTML = facts.map(([n, t, d]) => `<div><span class="big">${n}</span><b>${t}</b><span>${d}</span></div>`).join('');
  $('u-facts-note').textContent = 'All computed with Propagon for places of the list below. Moon rock after ITU-R P.2170, Mars rock from the radar of the Perseverance rover. Nobody has measured radio in a tunnel there yet.';
  $('u-roof1').textContent = `450 MHz: ${Math.round(roof[0])} dB through ${a.roof.thick} m of rock`; $('u-roof2').textContent = `2.4 GHz: ${Math.round(roof[2])} dB`;
  $('u-street').textContent = `2.4 GHz: ${Math.round(at)} dB lost over 200 m`;
}).catch(e => { console.error(e); $('u-facts').textContent = 'The numbers could not be loaded.'; });

// ---- measurements ----
fetch(new URL('checks.json', DATA)).then(r => r.json()).then(j => {
  lineChart($('ch-c1'), { xLabel: 'Distance from the antenna (m)', yLabel: 'Level (dB)', unit: 'dB', series: [{ name: 'Propagon', x: j.road.x, y: j.road.computed }, { name: 'Measured', x: j.road.x, y: j.road.measured, color: '#e76624' }] });
  $('ch-list').innerHTML = j.list.map(([a, b]) => `<li><b>${esc(a)}</b>${esc(b)}</li>`).join('');
}).catch(() => { $('ch-list').textContent = 'The comparison could not be loaded.'; });

// ---- demos ----
let ready = null;
async function call(fn, kw) {
  const py = await window.propagonRuntime();
  if (!ready) ready = py.runPython('import underground_demos; 1');
  py.globals.set('_kw', py.toPy(kw));
  return JSON.parse(py.runPython(`import json; json.dumps(underground_demos.${fn}(**_kw))`));
}
function runner(id, fn) {
  const b = $(id);
  b.addEventListener('click', async () => {
    const t = b.textContent; b.textContent = 'Running…'; b.disabled = true;
    try { await new Promise(r => setTimeout(r, 30)); await fn(); }
    catch (e) { console.error(e); const m = String(e.message).trim().split('\n').pop(); document.querySelectorAll('[data-runtime-status]').forEach(x => { x.textContent = 'Error: ' + m; }); }
    finally { b.textContent = t; b.disabled = false; }
  });
}
const kpi = (id, items) => { $(id).innerHTML = items.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join(''); }, num = id => Number($(id).value);
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), far = v => v >= 1000 ? (v / 1000).toFixed(1) + ' km' : Math.round(v) + ' m';
runner('tu-run', async () => {
  const r = await call('tunnel', { shape: $('tu-s').value, width: num('tu-w'), height: num('tu-h'), walls: $('tu-m').value, rough: num('tu-r'), fc_mhz: num('tu-f'), bend: num('tu-b') });
  kpi('tu-kpi', [[r.per_100m + ' dB', 'per 100 m for the wave that lasts longest'], [far(r.reach) + (r.whole ? ' or more' : ''), 'reach of a radio that can lose 100 dB'], [r.waves, 'waves followed'], [(r.ms / 1000).toFixed(1) + ' s', 'to compute']]);
  lineChart($('tu-c1'), { xLabel: 'Distance from the antenna (m)', yLabel: 'Loss (dB), mean over 10 m', unit: 'dB', series: [{ name: 'In the tunnel', x: r.x, y: r.loss }, { name: 'Open air', x: r.x, y: r.open, color: '#9aa3ae' }] });
  const g = bytes(r.cut.grey), cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Signal across the tunnel'); paint(cv, r.cut.w, r.cut.h, i => g[i], r.cut.high / r.cut.wide); $('tu-c2').replaceChildren(cv);
  $('tu-c2').insertAdjacentHTML('beforeend', '<div class="wramp" style="margin-top:12px"><span>30 dB weaker</span><i></i><span>strongest</span></div>');
  $('tu-note').textContent = r.note;
});
runner('bu-run', async () => {
  const r = await call('buried', { depth_cm: num('bu-d'), water: num('bu-w'), kind: $('bu-k').value, fc_mhz: num('bu-f'), height: num('bu-h') });
  kpi('bu-kpi', [[Math.round(r.at100) + ' dB', 'lost on the way to a mast 100 m away'], [Math.round(r.above100) + ' dB', 'without the soil, sensor on the ground'], [r.per_m + ' dB', 'per metre of this soil'], [far(r.reach), 'reach of a LoRa sensor that can lose 140 dB']]);
  lineChart($('bu-c1'), { xLabel: 'Distance (m)', yLabel: 'Loss (dB)', unit: 'dB', xLog: true, series: [{ name: 'Buried', x: r.x, y: r.loss }, { name: 'On the ground', x: r.x, y: r.surface, color: '#9aa3ae' }] });
  lineChart($('bu-c2'), { xLabel: 'Depth (cm)', yLabel: 'Loss at 100 m (dB)', unit: 'dB', series: [{ name: 'Loss', x: r.depths, y: r.deep }] });
});
runner('re-run', async () => {
  const r = await call('rescue', { depth: num('re-d'), ohm: num('re-s'), radius: num('re-r'), power: num('re-p') });
  const word = q => q >= 45 ? 'voice' : q >= 20 ? 'short texts' : q >= 0 ? 'a slow beep' : 'nothing gets through';
  kpi('re-kpi', [[word(r.down.top), `down, best near ${hz(r.down.best)}`], [word(r.up.top), `up from a loop of 0.5 m radius with 10 W, best near ${hz(r.up.best)}`], [r.skin + ' m', 'depth at which 1 kHz has shrunk to 37 %']]);
  const lo = Math.max(-40, Math.floor(Math.min(...r.down.quality, ...r.up.quality) / 10) * 10), over = (name, q, color) => ({ name, color, x: r.fc.filter((_, i) => q[i] >= lo), y: q.filter(v => v >= lo) });
  lineChart($('re-c1'), { xLabel: 'Frequency (Hz)', yLabel: 'Signal over noise (dB)', unit: 'dB', xLog: true, yRange: [lo, Math.max(50, ...r.down.quality, ...r.up.quality) + 5], refs: [{ y: 45, name: 'voice' }, { y: 20, name: 'text' }], series: [over('Down', r.down.quality), over('Up', r.up.quality, '#e76624')].filter(c => c.x.length > 1) });
});
})();
