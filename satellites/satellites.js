// Satellites over real cities: the map of places, and a pass over one of them.
// The data come from tools/build_sky_site.py; pass() does in the browser what propagon.atlas.Sky.fly does in Python.
(() => {
const $ = id => document.getElementById(id), D = Math.PI / 180;
const BASE = new URL('../', document.currentScript.src);
const SEE = '#338ced', HID = '#e76624', LIGHT = 299792458, EARTH = 6371e3, GM = 3.986004418e14, LOW = 10, STEPS = 160;
const NS = 'http://www.w3.org/2000/svg';
const KIND = { 'dense-urban': 'City centre', urban: 'City', suburban: 'Suburb', rural: 'Small town' };
const COL = { 'dense-urban': '#3d7bff', urban: '#6fa3ff', suburban: '#30a46c', rural: '#fbb315' };
const label = e => e.city + (e.environment === 'suburban' ? ' (suburb)' : '');
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const bytes = b => { const s = atob(b), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; };
const small = matchMedia('(max-width: 620px)').matches ? 2 : 1;                      // larger dots on phones
let lib = null, city = null, P = null, person = 0, step = STEPS / 2, timer = 0, asked = 0;

// ---- the calculation ----
function unpack(d) {
  const n = d.users.length / 2, D0 = d.azimuth.length;
  const c = { name: d.name, view: d.view, blocks: d.blocks, users: d.users, n, dirs: D0, line: bytes(d.skyline), rest: {}, unit: [], seen: new Uint8Array(n * D0) };
  for (const k in d.rest) c.rest[k] = bytes(d.rest[k]);
  for (let i = 0; i < D0; i++) {
    const a = d.azimuth[i] * D, e = d.elevation[i] * D;
    c.unit.push([Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)]);
    for (let u = 0; u < n; u++) c.seen[u * D0 + i] = d.elevation[i] > top(c, u, d.azimuth[i]) ? 1 : 0;
  }
  return c;
}
const top = (c, u, az) => 0.4 * c.line[u * 360 + ((Math.round(az) % 360) + 360) % 360];      // height of the skyline (degrees)

// A straight pass over a round Earth. side: where its highest point is (degrees from east to north), high: its elevation there.
function pass(c, height, high, side, fc) {
  const r = EARTH + height * 1e3, w = Math.sqrt(GM / r ** 3);
  const arc = e => Math.acos(EARTH / r * Math.cos(e * D)) - e * D;                 // angle at the centre of the Earth
  const near = arc(high), T = Math.acos(Math.min(1, Math.cos(arc(LOW)) / Math.cos(near))) / w;
  const n = [Math.cos(side * D), Math.sin(side * D)], go = [-n[1], n[0]];          // towards the highest point, and along the way
  const out = { fc, t: [], az: [], el: [], dist: [], speed: [], see: [], extra: [], share: [], length: 2 * T };
  for (let k = 0; k <= STEPS; k++) {
    const t = (2 * k / STEPS - 1) * T, C = Math.cos(w * t), S = Math.sin(w * t), h = r * C * Math.sin(near), f = r * S;
    const p = [h * n[0] + f * go[0], h * n[1] + f * go[1], r * C * Math.cos(near) - EARTH];
    const v = [-r * w * S * Math.sin(near) * n[0] + r * w * C * go[0], -r * w * S * Math.sin(near) * n[1] + r * w * C * go[1], -r * w * S * Math.cos(near)];
    const d = Math.hypot(...p), e = p.map(x => x / d);
    out.t.push(t + T); out.dist.push(d); out.el.push(Math.asin(e[2]) / D); out.az.push(Math.atan2(e[1], e[0]) / D);
    out.speed.push(-(v[0] * e[0] + v[1] * e[1] + v[2] * e[2]));                    // m/s towards the user
    const apart = c.unit.map(q => Math.acos(Math.max(-1, Math.min(1, q[0] * e[0] + q[1] * e[1] + q[2] * e[2]))) / D);
    const see = new Uint8Array(c.n), extra = new Float32Array(c.n), rest = c.rest[fc];
    let many = 0;
    for (let u = 0; u < c.n; u++) {
      see[u] = out.el[k] > top(c, u, out.az[k]) ? 1 : 0; many += see[u];
      let best = 0, b = 1e9;                                                      // the closest traced direction with the same view, if near
      for (let i = 0; i < c.dirs; i++) { const x = apart[i] + (c.seen[u * c.dirs + i] === see[u] ? 0 : 20); if (x < b) { b = x; best = i; } }
      extra[u] = -10 * Math.log10(see[u] + 10 ** (-0.04 * rest[best * c.n + u]));
    }
    out.see.push(see); out.extra.push(extra); out.share.push(many / c.n);
  }
  return out;
}
window.PropagonSky = { unpack, pass };                                             // for tools/test_sky_page.js

// ---- drawing ----
function canvas(el) {
  const s = el.clientWidth, q = Math.min(devicePixelRatio || 1, 2);
  if (el.width !== Math.round(s * q)) el.width = el.height = Math.round(s * q);
  const g = el.getContext('2d'); g.setTransform(q, 0, 0, q, 0, 0); g.clearRect(0, 0, s, s);
  return [g, s];
}
function drawTop() {
  const [g, s] = canvas($('s-top-view')), R = 125, X = x => (x + R) / (2 * R) * s, Y = y => (R - y) / (2 * R) * s;
  for (const [h, q] of city.blocks) {
    const l = Math.min(1, h / 60);
    g.fillStyle = `rgb(${28 + 62 * l},${34 + 66 * l},${42 + 74 * l})`; g.strokeStyle = '#000'; g.lineWidth = 0.6;
    g.beginPath(); for (let i = 0; i < q.length; i += 2) g.lineTo(X(q[i] / 10), Y(q[i + 1] / 10)); g.closePath(); g.fill(); g.stroke();
  }
  const see = P.see[step], r = Math.max(3, s / 130);
  for (let u = 0; u < city.n; u++) {
    const x = X(city.users[2 * u] / 10), y = Y(city.users[2 * u + 1] / 10);
    g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = see[u] ? SEE : HID; g.fill();
    if (u === person) { g.beginPath(); g.arc(x, y, r + 4, 0, 7); g.strokeStyle = '#fff'; g.lineWidth = 2; g.stroke(); }
  }
  // where the satellite is, on the rim
  const a = P.az[step] * D, cx = s / 2 + Math.cos(a) * s * 0.45, cy = s / 2 - Math.sin(a) * s * 0.45;
  g.save(); g.translate(cx, cy); g.rotate(-a); g.beginPath(); g.moveTo(12, 0); g.lineTo(-7, 8); g.lineTo(-7, -8); g.closePath(); g.fillStyle = '#fff'; g.strokeStyle = '#000'; g.lineWidth = 2; g.stroke(); g.fill(); g.restore();
  g.font = '600 14px Barlow,sans-serif'; g.fillStyle = '#fff'; g.strokeStyle = '#000'; g.lineWidth = 3; g.textAlign = 'left';
  g.strokeText('N ↑', 10, 20); g.fillText('N ↑', 10, 20);
  const m = 50 / (2 * R) * s; g.fillRect(10, s - 14, m, 2); g.strokeText('50 m', 10, s - 20); g.fillText('50 m', 10, s - 20);
}
function drawDome() {
  const [g, s] = canvas($('s-dome')), c = s / 2, R = s / 2 - 22, at = (az, el) => [c + Math.cos(az * D) * R * (1 - el / 90), c - Math.sin(az * D) * R * (1 - el / 90)];
  g.fillStyle = '#8fa3bd'; g.beginPath(); g.arc(c, c, R, 0, 7); g.fill();
  g.fillStyle = '#0b0d11'; g.beginPath();                                          // everything below the skyline of this person
  for (let a = 0; a <= 360; a++) g.lineTo(...at(a, top(city, person, a)));
  g.arc(c, c, R, 0, 2 * Math.PI, false); g.fill('evenodd');
  g.strokeStyle = '#ffffff38'; g.lineWidth = 1; g.fillStyle = '#c3cad3'; g.font = '13px Barlow,sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  for (const e of [0, 30, 60]) { g.beginPath(); g.arc(c, c, R * (1 - e / 90), 0, 7); g.stroke(); }
  for (const [n, a] of [['N', 90], ['E', 0], ['S', -90], ['W', 180]]) g.fillText(n, c + Math.cos(a * D) * (R + 12), c - Math.sin(a * D) * (R + 12));
  g.lineWidth = 3;
  for (let k = 1; k <= STEPS; k++) { g.strokeStyle = P.see[k][person] ? SEE : HID; g.beginPath(); g.moveTo(...at(P.az[k - 1], P.el[k - 1])); g.lineTo(...at(P.az[k], P.el[k])); g.stroke(); }
  const [x, y] = at(P.az[step], P.el[step]);
  g.beginPath(); g.arc(x, y, 8, 0, 7); g.fillStyle = '#fff'; g.fill(); g.lineWidth = 2; g.strokeStyle = '#000'; g.stroke();
}
function chart(el, y, hi, ticks, unit, col) {
  const L = 52, R = 590, T = 12, B = 160, x = k => L + (R - L) * k / STEPS, q = v => B - (B - T) * Math.min(v, hi) / hi;
  const mins = P.length / 60, every = mins > 8 ? 4 : mins > 4 ? 2 : 1;
  let h = ticks.map(v => `<line x1="${L}" x2="${R}" y1="${q(v)}" y2="${q(v)}" stroke="#24282e"/><text x="${L - 8}" y="${q(v) + 5}" text-anchor="end">${v}${unit}</text>`).join('');
  for (let m = 0; m <= mins; m += every) h += `<text x="${L + (R - L) * m / mins}" y="182" text-anchor="${m ? 'middle' : 'start'}">${m} min</text>`;
  const pts = y.map((v, k) => `${x(k).toFixed(1)},${q(v).toFixed(1)}`);
  h += `<polyline points="${pts.join(' ')}" fill="none" stroke="${col}" stroke-width="2"/>`;
  h += `<line class="now" y1="${T}" y2="${B}" stroke="#fff" stroke-opacity=".6"/><circle class="now" r="5" fill="#fff" stroke="#000" stroke-width="2"/>`;
  el.innerHTML = h; el._at = k => { const [l, c] = el.querySelectorAll('.now'); l.setAttribute('x1', x(k)); l.setAttribute('x2', x(k)); c.setAttribute('cx', x(k)); c.setAttribute('cy', q(y[k])); };
  el.onpointermove = el.onpointerdown = ev => { if (ev.type === 'pointermove' && ev.pointerType !== 'mouse') return; const b = el.getBoundingClientRect(); stop(); go(Math.round(((ev.clientX - b.left) / b.width * 600 - L) / (R - L) * STEPS)); };
}
const clock = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
function go(k) {
  step = Math.max(0, Math.min(STEPS, k)); $('s-t').value = step;
  $('s-t').setAttribute('aria-valuetext', clock(P.t[step])); $('s-tv').textContent = clock(P.t[step]);
  drawTop(); drawDome(); $('s-c1')._at(step); $('s-c2')._at(step);
  const el = P.el[step], see = P.see[step][person], ex = P.extra[step][person], a = lib.air_db[P.fc], i = Math.min(88, Math.floor(el) - 1), air = a[i] + (a[i + 1] - a[i]) * (el - 1 - i);
  const free = 20 * Math.log10(4 * Math.PI * P.dist[step] * P.fc * 1e9 / LIGHT), dop = P.speed[step] / LIGHT * P.fc * 1e6;
  $('s-read').innerHTML = [[Math.round(100 * P.share[step]) + ' %', 'of people see it'], [see ? 'In view' : 'Blocked', 'where you stand'],
    [(free + ex + air).toFixed(0) + ' dB', 'loss on the way to you'], [Math.round(el) + '°', 'above the horizon'], [Math.round(P.dist[step] / 1e3).toLocaleString('en') + ' km', 'away'],
    [(dop > 0.5 ? '+' : '') + dop.toFixed(0) + ' kHz', 'Doppler shift']].map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');
}
function charts() {
  chart($('s-c1'), P.share.map(v => 100 * v), 100, [0, 50, 100], ' %', '#fff');
  const y = P.extra.map(e => Math.max(0, e[person])), m = Math.max(20, 20 * Math.ceil(Math.max(...y) / 20));
  chart($('s-c2'), y, m, [0, m / 2, m], ' dB', '#fff');
  $('s-domecap').textContent = 'The sky where you stand. The middle is straight up, the edge is the horizon.';
  $('s-domekey').textContent = 'Dark: buildings. Light: open sky. The line is the way of the satellite: blue in view, orange blocked.';
}
function fly() {
  if (!city) return;
  P = pass(city, +$('s-alt').value, +$('s-top').value, +$('s-dir').value, $('s-fc').value);
  $('s-topv').textContent = $('s-top').value + '°'; charts(); go(step);
}
function stop() { clearInterval(timer); timer = 0; $('s-play').textContent = 'Play'; }
function play() {
  if (timer) return stop();
  if (step >= STEPS) step = 0;
  $('s-play').textContent = 'Pause'; timer = setInterval(() => { if (step >= STEPS) return stop(); go(step + 1); }, 90);
}

// ---- places ----
async function map() {
  const W = 1200, H = 500, X = lon => (lon + 180) / 360 * W, Y = lat => (84 - lat) / 144 * H;
  const add = (t, at, to) => { const e = document.createElementNS(NS, t); for (const k in at) e.setAttribute(k, at[k]); to.appendChild(e); return e; };
  const svg = add('svg', { viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': 'World map with the places' }, $('s-map')), land = add('g', { fill: '#1b2027', stroke: '#2c333c', 'stroke-width': 0.6 }, svg);
  const tip = document.createElement('div'); tip.className = 'tip'; $('s-map').appendChild(tip);
  for (const n in lib.scenarios) {
    const e = lib.scenarios[n], c = add('circle', { cx: X(e.lon), cy: Y(e.lat), r: 6 * small, fill: COL[e.environment], stroke: '#000', class: 'dot', tabindex: 0, role: 'button', 'data-n': n, 'aria-label': `${label(e)}, ${e.country}` }, svg);
    c.onmousemove = ev => { const r = $('s-map').getBoundingClientRect(); tip.style.display = 'block'; tip.textContent = `${label(e)}, ${e.country}`; tip.style.left = Math.min(ev.clientX - r.left + 12, r.width - tip.offsetWidth - 4) + 'px'; tip.style.top = ev.clientY - r.top + 14 + 'px'; };
    c.onmouseleave = () => { tip.style.display = 'none'; };
    c.onclick = () => choose(n, true); c.onkeydown = ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); choose(n, true); } };
  }
  $('s-kinds').innerHTML = Object.keys(KIND).map(k => `<i style="background:${COL[k]}"></i>${KIND[k]}`).join('');
  try { for (const r of await (await fetch(new URL('data/atlas/world-land.json', BASE))).json()) add('polygon', { points: r.map(([x, y]) => X(x).toFixed(1) + ',' + Y(y).toFixed(1)).join(' ') }, land); } catch (e) { console.warn('no world map', e); }
}
async function choose(n, show) {
  const e = lib.scenarios[n], my = ++asked;
  stop();
  let d;
  try { const r = await fetch(new URL(`data/sky/${n}.json`, BASE)); if (!r.ok) throw Error(r.status); d = await r.json(); }
  catch (x) { if (my === asked) $('s-sub').textContent = 'This place could not be loaded. Check your connection and pick it again.'; return; }
  if (my !== asked) return;
  city = unpack(d); $('s-place').value = n;
  person = 0; let best = 1e9;                                                      // start with the person nearest to the centre
  for (let u = 0; u < city.n; u++) { const r = Math.hypot(city.users[2 * u], city.users[2 * u + 1]); if (r < best) { best = r; person = u; } }
  document.querySelectorAll('#s-map .dot').forEach(c => { const s = c.dataset.n === n; c.setAttribute('r', (s ? 9 : 6) * small); c.setAttribute('stroke', s ? '#fff' : '#000'); c.setAttribute('stroke-width', s ? 2.5 : 1); if (s) c.setAttribute('aria-current', 'true'); else c.removeAttribute('aria-current'); });
  $('s-name').textContent = `${label(e)}, ${e.country}`;
  const v = x => Math.round(100 * e.los_by_elevation[x]);
  $('s-sub').textContent = `${KIND[e.environment]}. ${v(30)} % of people see a satellite that is 30° above the horizon, and ${v(60)} % see one at 60°.`;
  $('s-code').textContent = `from propagon import atlas\n\nsky = atlas.Sky.open("${n}")${' '.repeat(Math.max(1, 23 - n.length))}# downloads the file once\nsats = atlas.example_constellation("leo-550")   # 1,584 satellites\nf = sky.fly(sats, 2e9, times=range(0, 600))     # ten minutes\nf.gain_db, f.los, f.doppler_hz                  # per person and second`;
  const dl = $('s-dl'); dl.href = `${lib.base_url}/${e.file}`; dl.textContent = `Download ${e.city} (${Math.round(e.bytes / 1e6)} MB)`;
  try { history.replaceState(null, '', '#' + n); } catch (x) { /* file: pages */ }
  fly();
  if (show) document.querySelector('.shead').scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
}
(async () => {
  try { lib = await (await fetch(new URL('data/sky/index.json', BASE))).json(); } catch (e) { $('s-name').textContent = 'The places could not be loaded'; return; }
  const S = lib.scenarios, names = Object.keys(S).sort((a, b) => S[a].city.localeCompare(S[b].city));
  $('s-stats').innerHTML = [[names.length, 'places'], [new Set(names.map(n => S[n].country)).size, 'countries and territories'], ['2, 20, 30', 'GHz'], [(lib.total_bytes / 1e9).toFixed(1) + ' GB', 'open data']].map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');
  $('s-place').innerHTML = names.map(n => `<option value="${esc(n)}">${esc(label(S[n]))}, ${esc(S[n].country)}</option>`).join('');
  $('s-rows').innerHTML = names.map(n => { const e = S[n]; return `<tr><th><button type="button" data-n="${esc(n)}">${esc(label(e))}</button></th><td>${esc(e.country)}</td><td>${KIND[e.environment]}</td><td>${Math.round(100 * e.los_by_elevation['30'])} %</td><td>${Math.round(e.bytes / 1e6)} MB</td><td><a href="${esc(lib.base_url)}/${esc(e.file)}">Download</a></td></tr>`; }).join('');
  $('s-rows').onclick = ev => { const b = ev.target.closest('button'); if (b) choose(b.dataset.n, true); };
  const pc = v => Math.round(100 * v) + ' %', els = [10, 30, 50, 70];
  $('s-cmp').innerHTML = `<thead><tr><th></th><th></th>${els.map(e => `<th>${e}°</th>`).join('')}</tr></thead><tbody>` + Object.entries(lib.models).map(([k, m]) => [['library', 'Our places'], ['tr38811', '3GPP'], ['p2108', 'ITU']].map(([f, t], i) => `<tr>${i ? '' : `<th rowspan="3">${KIND[k]} (${m.n})</th>`}<td>${t}</td>${els.map(e => `<td>${pc(m[f][e / 10 - 1])}</td>`).join('')}</tr>`).join('')).join('') + '</tbody>';
  $('s-credit').textContent = lib.attribution.join('. ') + `. The files are shared under ${lib.license}. World map: Natural Earth.`;
  $('s-place').onchange = () => choose($('s-place').value);
  for (const i of ['s-alt', 's-dir', 's-fc']) $(i).onchange = fly;
  $('s-top').oninput = fly; $('s-t').oninput = () => { stop(); if (P) go(+$('s-t').value); }; $('s-play').onclick = () => { if (P) play(); };
  $('s-top-view').onclick = ev => {
    if (!P) return;
    const b = ev.currentTarget.getBoundingClientRect(), x = ((ev.clientX - b.left) / b.width * 250 - 125) * 10, y = (125 - (ev.clientY - b.top) / b.height * 250) * 10;
    let best = 1e9; for (let u = 0; u < city.n; u++) { const r = Math.hypot(city.users[2 * u] - x, city.users[2 * u + 1] - y); if (r < best) { best = r; person = u; } }
    charts(); go(step);
  };
  addEventListener('resize', () => { if (P) go(step); });
  map();
  let want = ''; try { want = decodeURIComponent(location.hash.slice(1)); } catch (e) { /* not a name */ }
  choose(S[want] ? want : S['havana-sky'] ? 'havana-sky' : names[0], !!S[want]);
})();
})();
