// Mars and the Moon: the globe, the places with their radio maps, the landscapes, and the demos (py/world_demos.py).
(() => {
const $ = id => document.getElementById(id), D = Math.PI / 180;
const BASE = new URL('../', document.currentScript.src);
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const STATS = {
  mars: [['3 to 22 min', 'one way to the Earth'], ['8 km', 'to the horizon from a 10 m mast'], ['24 h 37 min', 'length of a day']],
  moon: [['1.3 s', 'one way to the Earth'], ['6 km', 'to the horizon from a 10 m mast'], ['29.5 days', 'from sunrise to sunrise']],
};
const CREDIT = { mars: 'Picture: USGS, NASA Viking orbiters. Colours softened.', moon: 'Picture: NASA, GSFC, Arizona State University (LROC); USGS.' };
let world = 'mars', places = [], chosen = null, lon = 40, lat = 12, held = false, spin = !still;

// ---- globe: one triangle, and a sphere in the shader ----
const cv = $('w-gl'), gl = cv.getContext('webgl', { alpha: true, premultipliedAlpha: true }), tex = {};
let prog = null, U = {};
if (gl) {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, 'attribute vec2 p;varying vec2 q;void main(){q=p;gl_Position=vec4(p,0.,1.);}'));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `precision highp float;varying vec2 q;uniform sampler2D t;uniform float lo,la,air;
    void main(){vec2 u=q*1.12;float r=dot(u,u);
      if(r>1.){float g=air*exp(-(sqrt(r)-1.)*38.);gl_FragColor=vec4(vec3(.95,.55,.35)*g,g);return;}
      vec3 n=vec3(u,sqrt(1.-r));float c=cos(la),s=sin(la);
      vec3 m=vec3(n.x,n.y*c+n.z*s,n.z*c-n.y*s);
      float a=atan(m.x,m.z)+lo,b=asin(clamp(m.y,-1.,1.));
      vec3 k=texture2D(t,vec2(fract(a/6.2831853+.5),.5-b/3.14159265)).rgb;
      float l=clamp(dot(n,normalize(vec3(-.55,.35,.75)))*1.5+.1,0.02,1.25);
      float e=smoothstep(1.,.985,r);
      gl_FragColor=vec4((k*l+air*vec3(.35,.18,.1)*pow(1.-n.z,3.)*l)*e,e);}`));
  gl.linkProgram(prog); gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const p = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(p); gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
  for (const k of ['lo', 'la', 'air']) U[k] = gl.getUniformLocation(prog, k);
}
function load(name) {
  if (!gl || tex[name]) return;
  tex[name] = 'loading';
  const im = new Image();
  im.onload = () => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);          // no smaller copies: they show a seam at 180 degrees
    tex[name] = t; draw();
  };
  im.src = new URL(`assets/worlds/${name}.jpg`, BASE);
}
function draw() {
  if (gl) {
    const s = Math.round(cv.clientWidth * Math.min(devicePixelRatio || 1, 2));
    if (cv.width !== s) { cv.width = cv.height = s; gl.viewport(0, 0, s, s); }
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    if (tex[world] && tex[world] !== 'loading') {
      gl.bindTexture(gl.TEXTURE_2D, tex[world]);
      gl.uniform1f(U.lo, lon * D); gl.uniform1f(U.la, lat * D); gl.uniform1f(U.air, world === 'mars' ? 0.5 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }
  for (const b of $('w-dots').children) {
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
addEventListener('resize', draw);

// ---- places ----
function show(name) {
  world = name; load(name);
  document.querySelectorAll('[data-world]').forEach(b => b.setAttribute('aria-pressed', b.dataset.world === name));
  $('w-stats').innerHTML = STATS[name].map(([a, b]) => `<span><b>${a}</b>${b}</span>`).join('');
  $('w-credit').textContent = CREDIT[name];
  const here = places.filter(p => p.world === name);
  $('w-dots').replaceChildren(...here.map(p => {
    const b = document.createElement('button'); b.type = 'button'; b.place = p; b.setAttribute('aria-label', p.name); b.tabIndex = -1;
    b.innerHTML = '<span></span>'; b.firstChild.textContent = p.name;
    b.addEventListener('mouseenter', () => { held = true; }); b.addEventListener('mouseleave', () => { held = false; });
    b.addEventListener('click', () => { open(p); $('places').scrollIntoView({ behavior: still ? 'auto' : 'smooth' }); });
    return b;
  }));
  $('w-list').replaceChildren(...here.map(p => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = p.name; b.place = p; b.addEventListener('click', () => { open(p); aim(p); }); return b;
  }));
  if (here.length) open(here[0]);
  draw();
}
function aim(p) { spin = false; lon = p.lon; lat = Math.max(-60, Math.min(60, p.lat)); draw(); }
const RAMP = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
function paint(c, e, band) {
  const n = e.cells, H = new Uint16Array(bytes(e.heights).buffer), G = bytes(e.gain[band]), step = e.size_m / n, dz = (e.height[1] - e.height[0]) / 65534;
  const small = document.createElement('canvas'); small.width = small.height = n;
  const x = small.getContext('2d'), im = x.createImageData(n, n);
  const h = (i, j) => H[Math.max(0, Math.min(n - 1, j)) * n + Math.max(0, Math.min(n - 1, i))] * dz;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const gx = (h(i + 1, j) - h(i - 1, j)) / (2 * step), gy = (h(i, j + 1) - h(i, j - 1)) / (2 * step);
    const light = Math.max(0.15, (0.55 * gx * 3 - 0.55 * gy * 3 + 0.63) / Math.hypot(gx * 3, gy * 3, 1) / 0.75);     // from the north-west, hills three times as steep
    const g = G[j * n + i] / 254 * 140 - 190, k = Math.max(0, Math.min(0.9999, (g + 150) / 70)) * 4, a = Math.floor(k), o = ((n - 1 - j) * n + i) * 4;
    for (let q = 0; q < 3; q++) im.data[o + q] = Math.min(255, (RAMP[a][q] * (1 - k + a) + RAMP[a + 1][q] * (k - a)) * light);
    im.data[o + 3] = 255;
  }
  x.putImageData(im, 0, 0);
  c.width = c.height = 800; const y = c.getContext('2d'); y.imageSmoothingQuality = 'high'; y.drawImage(small, 0, 0, 800, 800);
  y.strokeStyle = '#fff'; y.fillStyle = '#fff'; y.lineWidth = 3; y.beginPath(); y.moveTo(400, 412); y.lineTo(400, 380); y.moveTo(391, 412); y.lineTo(400, 384); y.lineTo(409, 412); y.stroke();
  y.font = '500 20px Barlow, sans-serif'; y.shadowColor = '#000'; y.shadowBlur = 6; y.fillText('Mast', 416, 398);
  y.fillRect(30, 762, 200, 4); y.fillText('2 km', 30, 750); y.fillText('N', 768, 34); y.shadowBlur = 0;
}
function horizon(p) {
  // the hills all around from north to north, and how high the Earth climbs
  const W = 720, H = 150, top = Math.max(16, ...p.skyline.map(v => v + 3)), low = Math.min(-5, ...p.skyline), Y = v => 118 - (v - low) / (top - low) * 104, X = a => a / 360 * W;
  const pts = [...p.skyline, p.skyline[0]].map((v, i) => `${X(i * 5).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
  const words = ['North', 'East', 'South', 'West', 'North'].map((t, i) => `<text x="${Math.min(W - 4, Math.max(4, i * W / 4))}" y="140" text-anchor="${i === 0 ? 'start' : i === 4 ? 'end' : 'middle'}" fill="#9aa3ae" font-size="13">${t}</text>`).join('');
  return `<svg class="whor" viewBox="0 0 ${W} ${H}" role="img" aria-label="Height of the hills around the place, up to ${Math.max(...p.skyline)} degrees"><line x1="0" x2="${W}" y1="${Y(0)}" y2="${Y(0)}" stroke="#ffffff33" stroke-dasharray="3 5"/>
    <line x1="0" x2="${W}" y1="${Y(10)}" y2="${Y(10)}" stroke="#ffffff1c" stroke-dasharray="3 5"/><text x="6" y="${Y(10) - 4}" fill="#9aa3ae" font-size="12">10°</text>
    <polygon points="0,122 ${pts} ${W},122" fill="${p.world === 'mars' ? '#8a4a2a' : '#6d7075'}"/>${words}</svg>`;
}
const pc = v => v > 0 && v < 0.01 ? 'under 1 %' : v > 0.99 && v < 1 ? 'over 99 %' : Math.round(100 * v) + ' %';
async function open(p) {
  chosen = p;
  document.querySelectorAll('#w-list button, #w-dots button').forEach(b => { b.classList.toggle('sel', b.place === p); if (b.parentNode.id === 'w-list') b.setAttribute('aria-pressed', b.place === p); });
  const deg = (v, a, b) => `${Math.abs(v).toFixed(2)}° ${v < 0 ? b : a}`, L = p.lon > 180 ? p.lon - 360 : p.lon;
  const rows = [['Position', `${deg(p.lat, 'north', 'south')}, ${deg(L, 'east', 'west')}`],
    ['Earth in the sky', p.earth_visible ? `${pc(p.earth_visible)} of the time, up to ${Math.round(p.earth_highest)}° high` : 'never'],
    ['Sun in the sky', `${pc(p.sun_visible)} of the time`]];
  if (p.world === 'mars') {
    rows.push(['Relays in low orbit', `one of the two at work is in view ${pc(p.relay.share)} of the time; the longest wait is ${p.relay.longest_gap_h} hours`]);
    rows.push(['Relay that stands still', p.stationary_elevation > 10 ? `a satellite 17,000 km over the equator would stand ${Math.round(p.stationary_elevation)}° high all day (none exists yet)` : 'too low or not in view']);
  } else rows.push(['Planned NASA relay', p.relay.share ? `in view ${pc(p.relay.share)} of the time; the longest wait is ${p.relay.longest_gap_h} hours` : 'not in view: its orbit serves the south']);
  const dash = 'one point every ' + (p.world === 'moon' && Math.abs(p.lat) > 60 ? Math.max(p.spacing_m, p.lat < -87 ? 0 : 118) : p.spacing_m) + ' m';   // the finer map of the Moon ends at 60 degrees
  $('w-place').innerHTML = `<div class="wmap"><div class="wmapbar"><label>Radio level at <select id="w-band"><option>2.4 GHz</option><option>450 MHz</option></select></label><span id="w-cov"></span></div>
    <canvas id="w-map" role="img" aria-label="Simulated radio level in 8 by 8 km around the mast"></canvas>
    <div class="wramp"><span>-150 dB</span><i></i><span>-80 dB</span><small>simulated; 8 by 8 km; hills shaded three times as steep</small></div></div>
    <div><h3></h3><p class="wlead"></p>${horizon(p)}<p class="wnote" style="margin-top:6px">The hills around the place, in degrees above the level.</p>
    <dl>${rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl><p class="wnote" id="w-src"></p></div>`;
  $('w-place').querySelector('h3').textContent = p.name; $('w-place').querySelector('.wlead').textContent = p.what + '.';
  $('w-src').textContent = `Heights: ${p.credit}, ${dash}.` + (p.spacing_m >= 60 ? ' Smaller hills and rocks are missing, so the real reach is shorter in places.' : '');
  try {
    const e = p.map || (p.map = await (await fetch(new URL(`data/worlds/${p.id}.json`, BASE))).json());
    if (chosen !== p) return;
    const go = () => { const b = $('w-band').value; paint($('w-map'), e, b); $('w-cov').textContent = `reaches ${pc(e.covered[b])} of the area, ${pc(e.in_view)} is in view of the mast`; };
    $('w-band').addEventListener('change', go); go();
  } catch (err) { $('w-cov').textContent = 'The map could not be loaded.'; }
}
document.querySelectorAll('[data-world]').forEach(b => b.addEventListener('click', () => { lat = b.dataset.world === 'mars' ? 12 : 0; lon = b.dataset.world === 'mars' ? 40 : 10; show(b.dataset.world); }));

// ---- landscapes ----
const VIEWS = {
  jezero: 'Jezero crater on Mars, seen from 620 m above the ground, looking to the north-west: the cliffs at the back are the edge of the old river delta. The mast stands 10 m high in the yellow part. Heights: NASA, JPL-Caltech, University of Arizona, HiRISE.',
  gale: 'Gale crater on Mars, seen from 560 m above the ground, looking to the south-east to the foot of the mountain. Heights: NASA, JPL-Caltech, University of Arizona, HiRISE.',
  apollo17: 'The valley where Apollo 17 landed, seen from 650 m above the ground, looking to the north-west. The purple holes are craters: the signal passes over them. Heights: NASA, GSFC, Arizona State University, LROC.',
};
const ALT = { jezero: 'Jezero crater', gale: 'Gale crater', apollo17: 'the valley of Apollo 17' };
function view(v) {
  $('v-a').src = new URL(`assets/worlds/${v}.jpg`, BASE); $('v-b').src = new URL(`assets/worlds/${v}_radio.jpg`, BASE);
  $('v-a').alt = `Computer picture of the ground in ${ALT[v]}, drawn from measured heights`;
  $('v-note').textContent = VIEWS[v] + ' This is a computer picture from measured heights with natural proportions, not a photograph. The colours of the ground and the sky are ours.';
  document.querySelectorAll('[data-v]').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === v));
}
document.querySelectorAll('[data-v]').forEach(b => b.addEventListener('click', () => view(b.dataset.v)));
$('v-x').addEventListener('input', e => $('v-cmp').style.setProperty('--x', e.target.value + '%'));
view('jezero');

// ---- demos ----
const { lineChart } = window.PGCharts;
let ready = null;
async function call(fn, kw) {
  const py = await window.propagonRuntime();
  if (!ready) ready = py.runPython('import world_demos; 1');
  py.globals.set('_kw', py.toPy(kw));
  return JSON.parse(py.runPython(`import json; json.dumps(world_demos.${fn}(**_kw))`));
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
const rate = r => r >= 1e9 ? (r / 1e9).toFixed(1) + ' Gbit/s' : r >= 1e6 ? (r / 1e6).toFixed(r < 1e7 ? 1 : 0) + ' Mbit/s' : r >= 1e3 ? (r / 1e3).toFixed(r < 1e4 ? 1 : 0) + ' kbit/s' : r.toFixed(0) + ' bit/s';
const NAMES = { 'as it is': 'As it is', 'bits mixed within each block': 'Bits mixed within each message', 'bits mixed over 10 seconds': 'Bits mixed over 10 seconds', 'lost blocks sent again': 'Lost messages sent again', '70 m antenna': '70 m dish on the Earth', 'four 34 m antennas': 'Four 34 m dishes together', 'Ka-band': 'The higher band, 32 or 26 GHz',
  'relay ahead of the Earth (L4)': 'Relay ahead of the Earth', 'relay behind the Earth (L5)': 'Relay behind the Earth' };
const bars = (rows, note) => {                                                    // [name, value, words, small text]; the first bar is grey
  const l = rows.map(q => Math.log10(Math.max(q[1], 1))), lo = Math.min(...l) - 0.3, hi = Math.max(...l);
  return rows.map((q, i) => `<div class="wbar${i ? '' : ' now'}"><span>${q[0]}</span><i style="width:${(100 * (l[i] - lo) / (hi - lo)).toFixed(1)}%"></i><b>${q[2]}</b>${q[3] ? `<small>${q[3]}</small>` : ''}</div>`).join('') + `<p class="wnote">${note}</p>`;
};
const FACTORS = 'The bars grow by factors: twice the length can mean a hundred times as much.';
const mbit = b => b >= 1e9 ? (b / 1e9).toFixed(b < 1e10 ? 1 : 0) + ' Gbit' : (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + ' Mbit';
const RELAYS = { one: 'One orbiter', two: 'Both orbiters', still: 'One that stands still' };
runner('rd-run', async () => {
  const kind = $('rd-r').value, r = await call('rover_day', { place: $('rd-p').value, relays: kind }), h = x => x >= 1 ? x.toFixed(x < 10 ? 1 : 0) + ' h' : Math.round(60 * x) + ' min';
  kpi('rd-kpi', [[mbit(r.volume), 'in one day'], [kind === 'still' ? 'always' : r.passes.toFixed(1), kind === 'still' ? 'in view' : 'passes a day'], [h(r.minutes / 60), 'of contact a day'], [r.gap_h ? h(r.gap_h) : 'none', 'longest wait']]);
  lineChart($('rd-c1'), { xLabel: 'Hours of one day on Mars', yLabel: 'Data rate (Mbit/s)', unit: 'Mbit/s', yRange: [0, 2.2], series: [{ name: RELAYS[kind], x: r.hours, y: r.rate.map(v => v / 1e6) }] });
  $('rd-c2').innerHTML = bars(r.ways.map(q => [q.name, q.bits, mbit(q.bits), q.note]), FACTORS);
  $('rd-note').textContent = (kind === 'still' ? 'A satellite 17,000 km over the equator turns with Mars and stays in view. None exists yet; we gave it an antenna of 25 dBi. ' : 'The orbits have the real height and tilt, but the time of each pass is made up. ')
    + 'Antennas of 3 dBi on the rover and 0 dBi on the orbiter, 3 dB in reserve, satellites used above 10°. JPL planned 100 to 1,150 Mbit a day for Curiosity through one orbiter.';
});
function bandNames() {
  const moon = $('pl-w').value === 'moon';
  $('pl-b').options[0].textContent = moon ? '8.5 GHz (X)' : '8.4 GHz (X)'; $('pl-b').options[1].textContent = moon ? '26 GHz (Ka)' : '32 GHz (Ka)';
}
$('pl-w').addEventListener('change', bandNames); bandNames();
runner('pl-run', async () => {
  const w = $('pl-w').value, day = $('pl-d').value || '2026-01-09';
  const r = await call('planet_link', { world: w, day, band: $('pl-b').value, station: $('pl-s').value, burst: Number($('pl-u').value), weather: Number($('pl-h').value) });
  kpi('pl-kpi', [[rate(r.rate), r.proven ? 'data rate' : 'data rate, at most'], [w === 'mars' ? (r.light_s / 60).toFixed(1) + ' min' : r.light_s.toFixed(2) + ' s', 'one way'], [r.sun_angle + '°', 'from the Sun in the sky'],
    [r.noise + ' K', 'noise in the receiver'], [r.margin + ' dB', 'kept back for fading']]);
  const y = r.rates.map(v => Math.max(v, 1) / 1e6), at = Date.parse(day + 'T00:00Z');
  lineChart($('pl-c1'), { xLabel: 'Days from ' + day, yLabel: 'Data rate (Mbit/s)', unit: 'Mbit/s', yLog: true, yRange: [10 ** Math.floor(Math.log10(Math.min(...y))), 10 ** Math.ceil(Math.log10(Math.max(...y)) + 1e-9)], series: [{ name: 'Data rate, quiet Sun', x: r.days, y }] });
  lineChart($('pl-c2'), { xLabel: 'Time (s)', yLabel: 'Level (dB)', unit: 'dB', yRange: [-40, 12], series: [{ name: 'Level', x: r.fading.map((_, i) => i / 10), y: r.fading }] });
  $('pl-fix').hidden = !r.remedies.length;
  if (r.remedies.length) $('pl-c3').innerHTML = bars(r.remedies.map(q => [NAMES[q.name] || q.name, q.rate, rate(q.rate), q.note ? q.note[0].toUpperCase() + q.note.slice(1) + '.' : '']), FACTORS);
  const n = r.conjunctions[0], says = [];
  if (r.behind && r.m > 0.3) says.push(`Mars stands behind the Sun, and the signal flickers strongly (index ${r.m} of at most 1).`);
  if (!r.proven) says.push('So close to the Sun real receivers lost the signal although it was strong enough: in 1997 the spacecraft NEAR got only half of its messages through at 1.3°. Take the data rates as upper limits.');
  if (n) says.push(`Mars is within 2.3° of the Sun from ${n.start} to ${n.end}, closest on ${n.day} at ${n.angle}°.`);
  says.push('Data rate with a code close to the limit of theory and 3 dB in reserve. The real orbiter is slower when Mars is near, because its radio stops at 6 Mbit/s.');
  if (w === 'moon') says[says.length - 1] = 'A lander with 5 W and a dish of 0.5 m, with a code close to the limit of theory and 3 dB in reserve. The warm Moon adds ' + Math.round(r.moon_noise) + ' K of noise.' + ($('pl-b').value === 'X' ? ' One mission may use only 10 MHz at 8.5 GHz, and this limits the data rate.' : '');
  $('pl-note').textContent = says.join(' ');
});
runner('ma-run', async () => {
  const z = Number($('ma-z').value), s = Number($('ma-s').value);
  const a = await call('mars_air', { zenith: z, storm: 0 }), b = s ? await call('mars_air', { zenith: z, storm: s }) : null, r = b || a;
  const low = f => { const i = r.freq.findIndex(v => v >= f); return r.loss[i]; }, five = low(5), db = v => v === null ? 'no way up' : v < 0.1 ? 'under 0.1 dB' : v.toFixed(v < 10 ? 1 : 0) + ' dB';
  kpi('ma-kpi', [[db(five), 'loss at 5 MHz'], [db(low(20)), 'loss at 20 MHz'], [db(r.one), 'loss at 400 MHz, the band of the relays'], [r.critical + ' MHz', 'lower waves come back down']]);
  const both = f => [{ name: 'Quiet', x: a.freq, y: f(a) }, ...(b ? [{ name: 'Storm', x: b.freq, y: f(b), color: '#e76624' }] : [])];
  lineChart($('ma-c1'), { xLabel: 'Height (km)', yLabel: 'Billion electrons per m³', unit: 'billion', yLog: true, yRange: [0.1, 1000], series: [{ name: 'Quiet', x: a.height, y: a.density.map(v => v / 1e9) }, ...(b ? [{ name: 'Storm', x: b.height, y: b.density.map(v => v / 1e9), color: '#e76624' }] : [])] });
  lineChart($('ma-c2'), { xLabel: 'Frequency (MHz)', yLabel: 'Loss (dB)', unit: 'dB', xLog: true, yLog: true, xRange: [1, 3000], yRange: [1e-4, 1e3], series: both(q => q.loss.map(v => v === null ? NaN : Math.max(v, 1e-4))) });
});
$('fl-l').addEventListener('change', e => { $('fl-b').value = ['Opportunity', 'Pathfinder'].includes(e.target.value) ? 'X' : 'relay'; });   // the radio they used in the air
runner('fl-run', async () => {
  const l = $('fl-l').value, b = $('fl-b').value, r = await call('way_down', { lander: l, band: b, air: Number($('fl-a').value) }), m = r.measured;
  const SIDE = '#e76624', BACK = '#00a888', long = s => s ? s[1] - s[0] + ' s' : 'none', words = s => s ? `${s[0]} to ${s[1]} s` : 'passes';
  const row = (name, bars, say, small) => `<div class="wspan"><span>${name}</span><i>${bars.map(([[a, z], c]) => `<u style="left:${100 * a / r.end}%;width:${100 * (z - a) / r.end}%;background:${c}"></u>`).join('')}</i><b>${say}</b>${small ? `<small>${small}</small>` : ''}</div>`;
  const way = (name, d, c) => row(name, d.span ? [[d.span, c]] : [], words(d.span), d.span ? `Stopped while it falls from ${d.height[0]} to ${d.height[1]} km.` : '');
  kpi('fl-kpi', [[long(r.back.span), 'silent to the back'], [long(r.side.span), 'silent to the side'], ...(m ? [[m.length ? m.length + ' s' : long(m.weak), 'weak or lost, measured']] : []),
    [r.worst + ' GHz', 'lower waves are stopped at the worst moment'], [r.braking + ' g', 'hardest braking']]);
  $('fl-t').innerHTML = way('To the side', r.side, SIDE) + way('To the back', r.back, BACK)
    + (m ? row('Measured', [...(m.weak ? [[m.weak, '#7d8794']] : []), ...(m.lost ? [[m.lost, '#fff']] : [])], m.length ? m.length + ' s' : m.weak ? words(m.weak) : 'passed', m.says) : row('Measured', [], '', 'We know of no measurement with this radio.'))
    + `<div class="wspan wtick"><span></span><i>${Array.from({ length: r.end / 30 + 1 }, (_, k) => `<em style="left:${3000 * k / r.end}%">${30 * k}${30 * k === r.end ? ' s' : ''}</em>`).join('')}</i></div>`;
  lineChart($('fl-c1'), { xLabel: 'Seconds after it meets the air', yLabel: 'Frequency (GHz)', unit: 'GHz', yLog: true, yRange: [0.003, 100], refs: [{ y: r.ghz, name: r.ghz < 1 ? '402 MHz' : r.ghz.toFixed(r.ghz < 10 ? 1 : 0) + ' GHz' }],
    series: [{ name: 'To the side', x: r.time, y: r.side.limit, color: SIDE }, { name: 'To the back', x: r.time, y: r.back.limit, color: BACK }] });
  $('fl-note').textContent = 'The real signal leaves somewhere between straight back and to the side. Nothing here was fitted to these landings. The formula for the electrons is JPL\'s and good to a factor of ten. This can move the start by up to 27 seconds and the end by up to 19. How much weaker the signal gets, it does not say. '
    + (l === 'Pathfinder' && b === 'X' ? 'Pathfinder is a warning: its antenna looked back, where the formula lets the waves pass, and yet they were lost. ' : '') + 'JPL calls a wave safe only at three times the limit. The time starts 133 km above the mean ground of Mars.';
});

const gaps = y => y.map(v => v ? v : NaN), month = (day, d) => new Date(Date.parse(day + 'T00:00Z') + d * 864e5).toISOString().slice(0, 7);
runner('ls-run', async () => {
  const day = $('ls-d').value || '2027-02-19', s = $('ls-s').value, r = await call('laser_day', { day, sender: s, telescope: $('ls-t').value }), on = r.rate > 0;
  const big = v => v >= 1e6 ? (v / 1e6).toFixed(v < 1e7 ? 1 : 0) + ' million' : Math.round(v / 1e3) + ' thousand', bits = b => b >= 1e12 ? (b / 1e12).toFixed(1) + ' Tbit' : b ? mbit(b) : 'nothing';
  kpi('ls-kpi', [[on ? rate(r.rate) : 'no link', 'at the best moment'], [big(r.photons), 'photons of the laser counted a second'], [r.spot_km.toLocaleString('en') + ' km', 'width of the spot on the Earth'],
    [bits(r.volume), 'in this day, clouds included'], [bits(r.radio_volume), 'by radio from an orbiter, 32 GHz']]);
  const mb = y => gaps(y).map(v => v / 1e6), pair = (x, a, b) => [{ name: 'Laser', x, y: mb(a) }, { name: 'Radio', x, y: mb(b), color: '#e76624' }], top = [0.01, 1000];
  lineChart($('ls-c1'), { xLabel: 'Hours of the day (UTC)', yLabel: 'Data rate (Mbit/s)', unit: 'Mbit/s', yLog: true, yRange: top, series: pair(r.hours, r.laser, r.radio) });
  lineChart($('ls-c2'), { xLabel: 'Days from ' + day, yLabel: 'Data rate (Mbit/s)', unit: 'Mbit/s', yLog: true, yRange: top, series: pair(r.days, r.laser_far, r.radio_far) });
  $('ls-note').textContent = (r.too_near ? `Mars stands ${r.sun_angle}° from the Sun in the sky. A telescope must not look closer than 12°, so the laser has to wait. ` : !on ? 'Too few photons arrive for a link. ' : '')
    + (on ? `The telescope sees Mars for ${r.contact} hours. The link needs ${r.per_bit} photons for one bit and keeps 3 dB in reserve. Clouds hide the sky for a third of the time. ` : '')
    + 'The laser has 4 W and a telescope of 22 cm, as on the spacecraft Psyche, and the losses that JPL planned. NASA\'s real link was up to 2 dB better. The radio has 35 W and a dish of 3 m, as on the Mars Reconnaissance Orbiter, and NASA\'s three stations with 34 m dishes that take turns.';
});
const EXTRA = { none: '', map: 'With the height from a map three satellites are enough. We gave the map an error of 5 m. ', station: 'The station measures the same satellites and sends their errors to the rover. What is left is the noise of both receivers. ' };
runner('mp-run', async () => {
  const f = $('mp-f').value, e = $('mp-e').value, r = await call('moon_place', { place: $('mp-p').value, fleet: f, extra: e }), m = v => v === null ? 'none' : v < 1 ? Math.round(100 * v) + ' cm' : v.toFixed(v < 10 ? 1 : 0) + ' m';
  const wait = r.wait_h >= 240 ? 'always' : r.wait_h ? r.wait_h + ' h' : 'none';
  kpi('mp-kpi', [[pc(r.share), 'of the time it knows its place'], [m(r.horizontal), 'error along the ground'], [m(r.vertical), 'error of the height'], [r.clock_ns === null ? 'none' : Math.round(r.clock_ns) + ' ns', 'error of its clock'], [wait, 'longest wait']]);
  lineChart($('mp-c1'), { xLabel: 'Hours', yLabel: 'Satellites', yRange: [0, Math.max(6, ...r.satellites) + 0.5], refs: [{ y: r.need, name: r.need + ' needed' }], series: [{ name: 'In view', x: r.hours, y: r.satellites }] });
  const nan = y => y.map(v => v === null ? NaN : v);
  lineChart($('mp-c2'), { xLabel: 'Hours', yLabel: 'Error (m)', unit: 'm', yLog: true, yRange: [0.1, 1000], series: [{ name: 'Ground', x: r.hours, y: nan(r.along) }, { name: 'Height', x: r.hours, y: nan(r.up), color: '#e76624' }] });
  $('mp-note').textContent = (r.share < 0.01 ? 'The first satellites serve the south. Here a receiver almost never hears four of them at a time. ' : '') + EXTRA[e]
    + { nasa: 'The five orbits are those that NASA published. ', two: 'NASA published its five orbits. Of ESA\'s four we know one and spread the others evenly. ', all: 'NASA published its five orbits. Of ESA\'s four and Japan\'s eight we know one each and spread the others evenly. ', own: 'Two orbits of 24 hours with three satellites each, evenly spaced in time. The pull of the Earth keeps their shape. ' }[f]
    + 'The errors are typical ones over ten days: half of the time they are smaller. Each distance is wrong by 4.5 m, which is what NASA demands of its satellites. The common standard would allow more than four times as much. The hills around the place are in it, echoes are not.';
});
runner('fs-run', async () => {
  const f = Number($('fs-f').value), h = Number($('fs-h').value), r = await call('far_side', { mhz: f, height_km: h });
  kpi('fs-kpi', [[r.edge + '°', 'behind the edge it is 80 dB weaker'], [r.km.toLocaleString('en') + ' km', 'along the ground'], [pc(r.share), h ? 'of the sky at that height is at least as quiet' : 'of the Moon is at least as quiet']]);
  lineChart($('fs-c1'), { xLabel: 'Degrees behind the edge', yLabel: 'Weaker by (dB)', unit: 'dB', yRange: [0, 160], xRange: [0, 30], refs: [{ y: 80, name: '80 dB' }], series: [{ name: 'Weaker by', x: r.angle, y: r.loss.map(v => v > 160 ? NaN : v) }] });
  $('fs-t').innerHTML = '<table><thead><tr><th>Place</th><th>Behind the edge</th><th>Weaker by</th></tr></thead><tbody>' + r.places.map(p => `<tr><th scope="row">${p.name}<small>${p.zone ? 'in the protected zone' : 'outside the protected zone'}</small></th><td data-l="Behind the edge">${p.behind > 0 ? p.behind + '°' : 'on the near side'}</td><td data-l="Weaker by">${p.loss > 150 ? 'more than 150 dB' : p.loss + ' dB'}</td></tr>`).join('') + '</tbody></table>';
});

fetch(new URL('data/worlds/index.json', BASE)).then(r => r.json()).then(j => {
  places = j.places; show(world);
  $('rd-p').replaceChildren(...places.filter(p => p.world === 'mars').map(p => new Option(p.name, p.id, p.id === 'gale', p.id === 'gale')));
  $('mp-p').replaceChildren(...places.filter(p => p.world === 'moon').map(p => new Option(p.name, p.id, p.id === 'southridge', p.id === 'southridge')));
}).catch(() => { $('w-list').textContent = 'The list of places could not be loaded.'; });
show(world); requestAnimationFrame(turn);
})();
