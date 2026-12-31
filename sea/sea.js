// Under water and at sea: the globe, the places with their sound maps, the radio pictures, and three demos (py/sea_demos.py).
(() => {
const $ = id => document.getElementById(id), D = Math.PI / 180;
const BASE = new URL('../', document.currentScript.src);
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const { lineChart, heatmap } = window.PGCharts;
let places = [], chosen = null, lon = -20, lat = 25, held = false, spin = !still;

// ---- globe: one triangle, and a sphere in the shader ----
const cv = $('x-gl'), gl = cv.getContext('webgl', { alpha: true, premultipliedAlpha: true });
let tex = null; const U = {};
if (gl) {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, 'attribute vec2 p;varying vec2 q;void main(){q=p;gl_Position=vec4(p,0.,1.);}'));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `precision highp float;varying vec2 q;uniform sampler2D t;uniform float lo,la;
    void main(){vec2 u=q*1.12;float r=dot(u,u);
      if(r>1.){float g=.75*exp(-(sqrt(r)-1.)*34.);gl_FragColor=vec4(vec3(.25,.6,1.)*g,g);return;}
      vec3 n=vec3(u,sqrt(1.-r));float c=cos(la),s=sin(la);
      vec3 m=vec3(n.x,n.y*c+n.z*s,n.z*c-n.y*s);
      float a=atan(m.x,m.z)+lo,b=asin(clamp(m.y,-1.,1.));
      vec3 k=texture2D(t,vec2(fract(a/6.2831853+.5),.5-b/3.14159265)).rgb;
      float l=clamp(dot(n,normalize(vec3(-.55,.35,.75)))*1.3+.25,0.05,1.3);
      float e=smoothstep(1.,.985,r);
      gl_FragColor=vec4((k*l+vec3(.05,.16,.3)*pow(1.-n.z,2.5)*l)*e,e);}`));
  gl.linkProgram(prog); gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const p = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(p); gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
  for (const k of ['lo', 'la']) U[k] = gl.getUniformLocation(prog, k);
  const im = new Image();
  im.onload = () => {
    tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);          // no smaller copies: they show a seam at 180 degrees
    draw();
  };
  im.src = new URL('assets/sea/earth.jpg', BASE);
}
function draw() {
  if (gl) {
    const s = Math.round(cv.clientWidth * Math.min(devicePixelRatio || 1, 2));
    if (cv.width !== s) { cv.width = cv.height = s; gl.viewport(0, 0, s, s); }
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    if (tex) { gl.uniform1f(U.lo, lon * D); gl.uniform1f(U.la, lat * D); gl.drawArrays(gl.TRIANGLES, 0, 3); }
  }
  for (const b of $('x-dots').children) {
    const p = b.place, a = (p.lon - lon) * D, f = p.lat * D, c = Math.cos(lat * D), s = Math.sin(lat * D);
    const x = Math.cos(f) * Math.sin(a), y = Math.sin(f) * c - Math.cos(f) * Math.cos(a) * s, z = Math.sin(f) * s + Math.cos(f) * Math.cos(a) * c;
    b.style.display = z > 0.08 ? '' : 'none';
    b.style.left = 50 + 50 * x / 1.12 + '%'; b.style.top = 50 - 50 * y / 1.12 + '%';
    b.classList.toggle('left', x > 0.25);
  }
}
let last = 0;
function turn(t) {
  if (spin && !held && last) { lon += (t - last) * 0.004; draw(); }
  last = t; if (spin) requestAnimationFrame(turn);
}
let from = null;
cv.addEventListener('pointerdown', e => { from = [e.clientX, e.clientY, lon, lat]; spin = false; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => {
  if (!from) return;
  const k = 110 / cv.clientWidth; lon = from[2] - (e.clientX - from[0]) * k; lat = Math.max(-89, Math.min(89, from[3] + (e.clientY - from[1]) * k)); draw();
});
for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { from = null; });
cv.addEventListener('keydown', e => {
  const s = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 8], ArrowDown: [0, -8] }[e.key];
  if (s) { e.preventDefault(); spin = false; lon += s[0]; lat = Math.max(-89, Math.min(89, lat + s[1])); draw(); }
});

// ---- places ----
const num = v => Math.round(v).toLocaleString('en-US');
const few = v => v < 10 ? v.toFixed(1) : num(v);
const far = m => m >= 1e4 ? num(m / 1e3) + ' km' : m >= 1e3 ? (m / 1e3).toFixed(1) + ' km' : num(m) + ' m';
const rate = r => r >= 1e9 ? (r / 1e9).toFixed(0) + ' Gbit/s' : r >= 1e6 ? (r / 1e6).toFixed(r < 1e7 ? 1 : 0) + ' Mbit/s' : r >= 1e3 ? (r / 1e3).toFixed(r < 1e4 ? 1 : 0) + ' kbit/s' : r.toFixed(0) + ' bit/s';
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const RAMP = [[3, 16, 31], [11, 53, 102], [31, 111, 181], [88, 185, 216], [201, 242, 240]];
const WAY = { sound: ['Sound', '#338ced'], light: ['Light', '#e76624'], magnetic: ['Coils', '#00a888'], radio: ['Radio', '#d5dae1'] };
const LIGHT = { 'pure sea': 'as clear as the sea can be', 'clear ocean': 'clear ocean water', coastal: 'coastal water', harbour: 'murky harbour water' };
let from_ = 'ship', tone = '10', pair = 'side';
function dots() {
  $('x-dots').replaceChildren(...places.map(p => {
    const b = document.createElement('button'); b.type = 'button'; b.place = p; b.setAttribute('aria-label', p.name); b.tabIndex = -1;
    b.innerHTML = '<span></span>'; b.firstChild.textContent = p.name;
    b.addEventListener('mouseenter', () => { held = true; }); b.addEventListener('mouseleave', () => { held = false; });
    b.addEventListener('click', () => { open(p); $('places').scrollIntoView({ behavior: still ? 'auto' : 'smooth' }); });
    return b;
  }));
  $('x-list').replaceChildren(...places.map(p => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = p.name; b.place = p;
    b.addEventListener('click', () => { open(p); spin = false; lon = p.lon; lat = Math.max(-60, Math.min(60, p.lat)); draw(); }); return b;
  }));
  $('m-p').replaceChildren(...places.map(p => { const o = document.createElement('option'); o.value = p.id; o.textContent = p.name; return o; }));
  $('m-p').value = 'cartagena';
  draw();
}
async function open(p) {
  chosen = p;
  document.querySelectorAll('#x-list button, #x-dots button').forEach(b => { b.classList.toggle('sel', b.place === p); if (b.parentNode.id === 'x-list') b.setAttribute('aria-pressed', b.place === p); });
  $('p-name').textContent = p.name; $('p-sea').textContent = p.sea; $('p-what').textContent = p.what + '.';
  try {
    const d = p.data || (p.data = await (await fetch(new URL(`data/sea/${p.id}.json`, BASE))).json());
    if (chosen !== p) return;
    d.max = Math.max(...d.depths); d.grid = {};
    paint(); facts(d); ways(d); echoes(d);
  } catch (err) { console.error(err); $('p-src').textContent = 'The data of this place could not be loaded. Please try again in a moment.'; }
}
let area = null;
function paint() {
  // sky, water with the level of the sound, seabed; on the right the speed of sound over the same depths
  const d = chosen && chosen.data, c = $('p-map'); if (!d) return;
  const W = c.clientWidth, H = Math.round(Math.max(300, Math.min(500, W * 0.42))), q = Math.min(devicePixelRatio || 1, 2), wide = W > 640;
  c.style.height = H + 'px'; c.width = Math.round(W * q); c.height = Math.round(H * q);
  const x = c.getContext('2d'); x.scale(q, q); x.fillStyle = '#02060c'; x.fillRect(0, 0, W, H);
  const side = wide ? 170 : 74, a = area = { l: wide ? 62 : 50, t: 46, w: 0, h: H - 46 - 36, d }; a.w = W - a.l - side - 14;
  const full = a.full = d.max * 1.06, X = km => a.l + km / d.length_km * a.w, Y = z => a.t + z / full * a.h;
  const key = from_ + tone;
  if (!d.grid[key]) d.grid[key] = bytes(d.maps[from_][tone]);
  const g = a.g = d.grid[key], small = document.createElement('canvas'); small.width = d.columns; small.height = d.rows;
  const s = small.getContext('2d'), im = s.createImageData(d.columns, d.rows);
  for (let i = 0; i < d.columns; i++) {
    let hold = 253;
    for (let j = 0; j < d.rows; j++) {
      const o = j * d.columns + i, v = g[o] < 254 ? (hold = g[o]) : hold;       // under the ground go on with the last water, for a clean edge
      const k = Math.min(3.9999, Math.max(0, 1 - v / 253) * 4), n = Math.floor(k);
      for (let b = 0; b < 3; b++) im.data[4 * o + b] = RAMP[n][b] + (RAMP[n + 1][b] - RAMP[n][b]) * (k - n);
      im.data[4 * o + 3] = 255;
    }
  }
  s.putImageData(im, 0, 0);
  x.save(); x.beginPath(); x.rect(a.l, a.t, a.w, a.h); x.clip(); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
  x.drawImage(small, a.l, a.t, a.w, d.max / full * a.h);
  const n = d.depths.length;
  x.beginPath(); x.moveTo(a.l, a.t + a.h); d.depths.forEach((z, i) => x.lineTo(X(i / (n - 1) * d.length_km), Y(z))); x.lineTo(a.l + a.w, a.t + a.h); x.closePath();
  const f = x.createLinearGradient(0, a.t, 0, a.t + a.h); f.addColorStop(0, '#6b5a45'); f.addColorStop(1, '#221b14'); x.fillStyle = f; x.fill(); x.strokeStyle = '#c0a782'; x.lineWidth = 1.5; x.stroke();
  x.restore();
  // sky and axes
  const sky = x.createLinearGradient(0, 0, 0, a.t); sky.addColorStop(0, '#070d16'); sky.addColorStop(1, '#152438'); x.fillStyle = sky; x.fillRect(a.l, 0, a.w, a.t);
  x.strokeStyle = '#9fd3e8'; x.lineWidth = 1.2; x.beginPath(); x.moveTo(a.l, a.t); x.lineTo(a.l + a.w, a.t); x.stroke();
  x.font = '13px Barlow, sans-serif'; x.fillStyle = '#9aa3ae'; x.textBaseline = 'middle'; x.textAlign = 'right';
  const steps = (max, count) => { const r = max / count, m = 10 ** Math.floor(Math.log10(r)); return [1, 2, 2.5, 5, 10].map(v => v * m).find(v => max / v <= count); };
  const dz = steps(full, 5); for (let z = 0; z < full; z += dz) { x.fillText(num(z) + (wide ? ' m' : ''), a.l - 7, Y(z)); if (z) { x.fillStyle = '#ffffff22'; x.fillRect(a.l, Y(z), a.w, 1); x.fillStyle = '#9aa3ae'; } }
  x.textAlign = 'center'; const dx = steps(d.length_km, wide ? 7 : 4);
  for (let k = 0; k <= d.length_km; k += dx) x.fillText((dx < 1 ? k.toFixed(1) : num(k)) + ' km', Math.min(Math.max(X(k), a.l + 12), a.l + a.w - 16), a.t + a.h + 14);
  // a ship on top, the submarine or vehicle in the water; the one that sends has a ring
  const ship = (px, py) => { x.save(); x.translate(px, py); x.fillStyle = '#fff'; x.beginPath(); x.moveTo(-15, -7); x.lineTo(17, -7); x.lineTo(12, 2); x.lineTo(-12, 2); x.closePath(); x.fill(); x.fillRect(-9, -14, 11, 7); x.fillRect(-4, -20, 3, 6); x.restore(); };
  const sub = (px, py) => { x.save(); x.translate(px, py); x.fillStyle = '#fff'; x.beginPath(); x.ellipse(0, 0, 13, 4.4, 0, 0, 7); x.fill(); x.fillRect(-3, -9, 7, 6); x.restore(); };
  const px = a.l + 20, ys = Y(d.sub), show = Math.max(ys, a.t + 13);
  ship(px, a.t - 1); x.shadowColor = '#000'; x.shadowBlur = 5; sub(px, show); x.shadowBlur = 0;
  x.strokeStyle = '#e76624'; x.lineWidth = 2; x.beginPath(); x.arc(px, from_ === 'ship' ? a.t - 6 : show, 21, 0, 7); x.stroke();
  // speed of sound
  const L = a.l + a.w + 22, w = side - 24, v = d.speed.speed, lo = Math.min(...v), hi = Math.max(...v), pad = Math.max((hi - lo) * 0.08, 0.5);
  const S = u => L + (u - lo + pad) / (hi - lo + 2 * pad) * w;
  x.fillStyle = '#0a0c0f'; x.fillRect(L, a.t, w, a.h); x.strokeStyle = '#24282e'; x.lineWidth = 1; x.strokeRect(L + 0.5, a.t + 0.5, w - 1, a.h - 1);
  x.strokeStyle = '#e76624'; x.lineWidth = 2; x.beginPath(); v.forEach((u, i) => x[i ? 'lineTo' : 'moveTo'](S(u), Y(d.speed.depth[i]))); x.stroke();
  x.fillStyle = '#c3cad3'; x.textAlign = 'left'; x.fillText(wide ? 'Speed of sound' : 'Speed', L, a.t - 26); x.fillStyle = '#9aa3ae';
  x.fillText(wide ? `${num(lo)} to ${num(hi)} m/s` : 'of sound', L, a.t - 10);
  if (!wide) { x.font = '11.5px Barlow, sans-serif'; x.fillText(num(lo) + ' to', L, a.t + a.h + 14); x.fillText(num(hi) + ' m/s', L, a.t + a.h + 28); }
  $('p-high').textContent = 'The picture is stretched: depths look ' + num(d.length_km * 1e3 / a.w / (full / a.h)) + ' times as steep as they are.';
}
$('p-map').addEventListener('pointermove', e => {
  const a = area, t = $('p-tip'); if (!a) return;
  const r = e.currentTarget.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, d = a.d;
  const u = (px - a.l) / a.w, z = (py - a.t) / a.h * a.full;
  if (u < 0 || u > 1 || z < 0 || z > a.full) { t.style.display = 'none'; return; }
  const km = u * d.length_km, i = Math.min(d.columns - 1, Math.floor(u * d.columns)), j = Math.min(d.rows - 1, Math.floor(z / d.max * d.rows)), n = d.depths.length - 1;
  const k = Math.min(n - 1, Math.floor(u * n)), floor = d.depths[k] + (d.depths[k + 1] - d.depths[k]) * (u * n - k), v = a.g[j * d.columns + i];
  const lost = d.loss[0] + v / 253 * (d.loss[1] - d.loss[0]);
  t.textContent = z >= floor || v > 253 ? `Seabed, ${num(floor)} m deep, ${km.toFixed(1)} km away`
    : `${km.toFixed(1)} km away, ${num(z)} m deep: the sound is ${v >= 253 ? 'more than 140' : num(lost)} dB weaker than 1 m from its source. It arrives after about ${(km * 1e3 / 1500).toFixed(1)} s.`;
  t.style.display = 'block'; t.style.left = Math.max(0, Math.min(px + 14, r.width - 230)) + 'px'; t.style.top = Math.min(py + 14, r.height - 70) + 'px';
});
$('p-map').addEventListener('pointerleave', () => { $('p-tip').style.display = 'none'; });
function facts(d) {
  const w = d.water, t = w.temperature, deg = (v, a, b) => `${Math.abs(v).toFixed(2)}° ${v < 0 ? b : a}`, pos = p => `${deg(p[0], 'north', 'south')}, ${deg(p[1], 'east', 'west')}`;
  const warm = w.depth[w.depth.length - 1], cold = d.axis > 0.02 * d.max && d.axis < 0.9 * d.max;
  const rows = [['Line', `${pos(d.start)} to ${pos(d.end)}, ${num(d.length_km)} km`],
    ['Depth', `${num(Math.min(...d.depths))} to ${num(d.max)} m`],
    ['Water', `${t[0].toFixed(1)} °C at the top, ${t[t.length - 1].toFixed(1)} °C at ${num(warm)} m; salt ${w.salinity[0].toFixed(1)} g per kg`],
    ['Sound', `needs ${num(d.cross_s)} seconds for the whole line${cold ? `, and bends towards ${num(d.axis)} m depth, where it is slowest` : ''}`],
    ['Clearness', LIGHT[d.light] + ' (assumed)'], ['Seabed', d.seabed + ' (assumed)'],
    ['Station on land', `a submarine here hears a 500 kW station 5,000 km away down to ${d.hears['5000'].toFixed(0)} m, at 20 kHz by day`]];
  $('p-facts').innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('');
  $('p-src').textContent = `Depths: GEBCO_2024 Grid. Water: World Ocean Database of NOAA, cast ${w.cast} of ${w.date}, ${num(w.km_away)} km from the place. One day in one year: the sea changes with the season. Sound levels are simulated.`;
}
const PAIR = { side: 'Two underwater vehicles, both at', ship: 'A submarine or vehicle at', deck: 'Two ships, antennas at' };
function ways(d) {
  const w = d.ways[pair], r = d.reach[pair], use = Object.keys(r), end = d.far[d.far.length - 1];
  const say = pair === 'side' ? `${PAIR.side} ${w.source} m depth.` : pair === 'ship' ? `${PAIR.ship} ${w.source} m depth, and a ship that listens at ${w.receiver.toFixed(1).replace('.0', '')} m.` : `${PAIR.deck} ${-w.source} and ${-w.receiver} m above the water, 2.4 GHz, 1 W.`;
  $('p-who').textContent = say;
  const span = v => Math.max(0, Math.log10(Math.max(v, 1)) / 5 * 100);
  $('p-reach').innerHTML = use.map(k => `<span>${WAY[k][0]}</span><div class="bar" style="width:${r[k] ? span(r[k]).toFixed(1) : 0}%;background:${WAY[k][1]}"></div><b>${!r[k] ? 'no link' : r[k] >= 0.99 * end ? 'over ' + far(Math.floor(end / 1e3) * 1e3) : far(r[k])}</b>`).join('')
    + '<div class="xscale"><span>1 m</span><span>10 m</span><span>100 m</span><span>1 km</span><span>10 km</span><span>100 km</span></div>';
  const y = k => w[k].map(v => v >= 1 ? v : NaN);
  lineChart($('p-rate'), { title: 'Data rate over the distance', xLabel: 'Distance (m)', yLabel: 'Data rate (bit/s)', unit: 'kbit/s', xLog: true, yLog: true, xRange: [3, Math.max(end, 100)], yRange: [1, 2e9],
    series: use.map(k => ({ name: WAY[k][0], x: d.far, y: y(k), raw: w[k].map(v => v / 1e3), color: WAY[k][1] })) });
  for (const t of $('p-rate').querySelectorAll('text.tick[text-anchor="end"]')) t.textContent = { 1: '1', 1e3: '1 k', 1e6: '1 M', 1e9: '1 G' }[t.textContent] || '';
  $('p-rate').querySelector('summary').textContent = 'Data table, in kbit/s';
}
function echoes(d) {
  const c = d.clicks[from_], top = Math.min(...c.loss), n = c.late.length, last = Math.max(...c.late);
  const late = last >= 1000 ? (last / 1e3).toFixed(1) + ' seconds' : last < 10 ? last.toFixed(1) + ' milliseconds' : num(last) + ' milliseconds';
  $('p-echo-t').textContent = `One click, ${n} ${n === 1 ? 'arrival' : 'arrivals'}`;
  $('p-echo-w').textContent = `A short click from ${from_ === 'ship' ? 'the ship' : 'the submarine'} reaches the other one, ${far(c.distance)} away, after ${c.first.toFixed(2)} s. `
    + (n > 2 ? `Then come ${n - 1} echoes from the surface and the seabed, within ${late}. They blur a fast signal, as echoes in a church blur speech.` : n > 1 ? `One echo follows, ${late} later.` : 'No echo follows that matters.');
  lineChart($('p-echo'), { title: 'Arrivals after one click', xLabel: 'Milliseconds after the first', yLabel: 'Level (dB, strongest is 0)', unit: 'dB', yRange: [-40, 3], xRange: [-0.03 * Math.max(...c.late, 1), 1.03 * Math.max(...c.late, 1)],
    series: [{ name: 'Level', x: c.late, y: c.loss.map(v => top - v), stems: true }] });
}
function press(id, set) {
  $(id).addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $(id).querySelectorAll('button').forEach(o => o.setAttribute('aria-pressed', o === b)); set(b.dataset.v);
  });
}
press('p-from', v => { from_ = v; paint(); if (chosen && chosen.data) echoes(chosen.data); });
press('p-tone', v => { tone = v; paint(); });
press('p-pair', v => { pair = v; if (chosen && chosen.data) ways(chosen.data); });
let wait = 0;
addEventListener('resize', () => { draw(); clearTimeout(wait); wait = setTimeout(paint, 80); });

// ---- radio past the horizon ----
$('a-x').addEventListener('input', e => $('a-cmp').style.setProperty('--x', e.target.value + '%'));

// ---- demos ----
let ready = null;
async function call(fn, kw) {
  const py = await window.propagonRuntime();
  if (!ready) ready = py.runPython('import sea_demos; 1');
  py.globals.set('_kw', py.toPy(kw));
  return JSON.parse(py.runPython(`import json; json.dumps(sea_demos.${fn}(**_kw))`));
}
function runner(id, fn) {
  const b = $(id);
  b.addEventListener('click', async () => {
    const t = b.textContent; b.textContent = 'Running…'; b.disabled = true;
    try { await new Promise(r => setTimeout(r, 30)); await fn(); }
    catch (e) { console.error(e); document.querySelectorAll('[data-runtime-status]').forEach(x => { x.textContent = 'Error: ' + e.message; }); }
    finally { b.textContent = t; b.disabled = false; }
  });
}
const kpi = (id, items) => { $(id).innerHTML = items.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join(''); };
let audio = null, playing = null;
function sound(b64, hz) {
  const raw = new Int16Array(bytes(b64).buffer);
  audio = audio || new (window.AudioContext || window.webkitAudioContext)();
  audio.resume();
  const buf = audio.createBuffer(1, raw.length, hz), ch = buf.getChannelData(0);
  for (let i = 0; i < raw.length; i++) ch[i] = raw[i] / 32768 * 0.5;
  if (playing) playing.stop();
  playing = audio.createBufferSource(); playing.buffer = buf; playing.connect(audio.destination); playing.start();
}
runner('m-run', async () => {
  const r = await call('message', { text: $('m-t').value, place: $('m-p').value, distance: Number($('m-d').value), wind: Number($('m-w').value), power: Number($('m-a').value), speed: Number($('m-s').value) });
  const box = $('m-got'); box.hidden = false;
  const line = (id, v) => { $(id).textContent = v; };
  line('m-sent', r.sent);
  if (!r.paths) {
    line('m-heard', '(nothing)'); $('m-heard').className = 'bad'; $('m-more').hidden = true; $('m-kpi').innerHTML = '';
    line('m-say', `No sound arrives at ${far(r.distance)}: the water bends it down before it gets there. Try a shorter distance.`); return;
  }
  line('m-heard', r.received); $('m-heard').className = r.errors ? 'bad' : '';
  $('m-more').hidden = false;
  kpi('m-kpi', [[r.light_s.toFixed(2) + ' s', 'on the way'], [r.seconds.toFixed(1) + ' s', 'length of the message'], [r.paths, 'paths'], [r.snr + ' dB', 'over the noise'], [r.shift + ' Hz', 'shift of the tones by the motion']]);
  line('m-say', (r.errors ? `${Math.round(100 * r.errors)} % of the bits are wrong. ` : 'Every bit is right. ') + `From ${r.source} m depth to a ship that listens at ${r.receiver} m, ${far(r.distance)} away, at ${r.bits_per_second} bit/s.`);
  $('m-a1').onclick = () => sound(r.sent_sound, r.rate); $('m-a2').onclick = () => sound(r.heard_sound, r.rate);
  heatmap($('m-c1'), { title: 'Tones that arrive', x: r.times, y: r.freq, z: r.picture, xLabel: 'Time (s)', yLabel: 'Frequency (kHz)', unit: 'dB', lo: -45, hi: 0 });
  lineChart($('m-c2'), { title: 'Arrivals of one tone', xLabel: 'Milliseconds after the first', yLabel: 'Level (dB, strongest is 0)', unit: 'dB', yRange: [-40, 3], xRange: [-0.03 * Math.max(...r.late, 1), 1.03 * Math.max(...r.late, 1)], series: [{ name: 'Level', x: r.late, y: r.level, stems: true }] });
});
const deep = () => Number($('l-f').value) < 1;                                         // the station for deep water has a wire, not a mast
$('l-f').addEventListener('change', () => { $('l-p').parentNode.hidden = deep(); $('l-a').parentNode.hidden = !deep(); });
runner('l-run', async () => {
  const r = await call('listen', { khz: Number($('l-f').value), km: Number($('l-d').value), power: Number($('l-p').value), wire: Number($('l-a').value), night: Number($('l-n').value), ...JSON.parse($('l-w').value) });
  $('l-more').hidden = false;
  $('l-h').textContent = r.slow ? 'Signal over noise, 1 Hz wide, wire of 300 m' : 'Signal over noise, 200 Hz wide, wire of 100 m';
  kpi('l-kpi', [[r.deepest ? r.deepest.toFixed(r.slow ? 0 : 1) + ' m' : 'not at all', r.slow ? 'deepest place for one bit per minute' : 'deepest place to listen'],
    [r.field < 0.1 ? few(r.field * 1e3) + ' µV/m' : r.field.toFixed(2) + ' mV/m', 'strength in the air'],
    ...(r.slow ? [[few(r.bits), 'bits per minute at most, near the surface']] : []), [r.skin.toFixed(1) + ' m', 'of water take two thirds of the wave']]);
  const low = r.slow ? -40 : -30, best = Math.max(...r.usual, ...r.stormy);
  const end = Math.max(r.slow ? 100 : 5, ...r.depth.filter((_, i) => r.usual[i] >= low)), near = v => v.filter((_, i) => r.depth[i] <= end);           // to where the curve leaves the picture
  lineChart($('l-c1'), { title: 'Signal over noise by depth', xLabel: 'Depth of the antenna (m)', yLabel: 'Signal over noise (dB)', unit: 'dB', xRange: [0, end], directLabels: false, refs: [{ y: r.least, name: r.slow ? '1 bit/min' : 'limit' }],
    yRange: [low, Math.max(r.slow ? -5 : 30, 5 * Math.ceil(best / 5) + 5)],
    series: [{ name: 'usual hour', x: near(r.depth), y: near(r.usual) }, { name: 'stormy hour', x: near(r.depth), y: near(r.stormy), color: '#e76624' }] });
});
runner('r-run', async () => {
  const duct = Number($('r-h').value), r = await call('ships', { ghz: Number($('r-f').value), duct, wind: 8 });
  $('r-more').hidden = false;
  kpi('r-kpi', [[num(r.reach.usual) + ' km', 'reach in usual air'], ...(r.damp ? [[(r.reach.damp >= 100 ? 'over ' : '') + num(r.reach.damp) + ' km', 'reach in this damp air']] : []), [r.horizon.toFixed(0) + ' km', 'radio horizon of the two antennas']]);
  const top = 10 * Math.floor(Math.min(...r.free) / 10), low = 210, cut = v => v.map(q => q > low ? NaN : q);
  lineChart($('r-c1'), { title: 'Loss between two ships', xLabel: 'Distance (km)', yLabel: 'Loss (dB)', unit: 'dB', xRange: [0, 100], yRange: [top, low], directLabels: false, refs: [{ y: r.most, name: 'limit' }],
    series: [{ name: 'usual air', x: r.km, y: cut(r.usual), raw: r.usual }, ...(r.damp ? [{ name: 'damp air', x: r.km, y: cut(r.damp), raw: r.damp, color: '#e76624' }] : []), { name: 'empty space', x: r.km, y: r.free, color: '#9aa3ae', dash: true }] });
});

fetch(new URL('data/sea/index.json', BASE)).then(r => r.json()).then(j => { places = j.places; dots(); open(places.find(p => p.id === 'gibraltar') || places[0]); })
  .catch(e => { console.error(e); $('x-list').textContent = 'The list of places could not be loaded.'; });
draw(); requestAnimationFrame(turn);
})();
