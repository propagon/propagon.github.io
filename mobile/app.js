import * as engine from './engine.js';
import * as host from './host.js';
import * as store from './store.js';
import { CityMap, KIND_COLOR } from './map.js';
import { draw, fmt } from './charts.js';
import { LAB } from './lab.js';

const $ = id => document.getElementById(id);
/** h('button.btn', {type:'button', onclick: f}, 'text', child): text is always set as text, never as HTML. */
function h(tag, props, ...kids) {
  const [t, ...cls] = tag.split('.'), e = document.createElement(t || 'div');
  if (cls.length) e.className = cls.join(' ');
  for (const [k, v] of Object.entries(props || {})) { if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v); }
  e.append(...kids.flat().filter(k => k != null && k !== false)); return e;
}
const icon = d => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('aria-hidden', 'true'); const p = document.createElementNS('http://www.w3.org/2000/svg', 'path'); p.setAttribute('d', d); s.append(p); return s; };
const NEXT = 'M9 5l7 7-7 7', BACK = 'M15 5l-7 7 7 7', BIN = 'M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13';

// ------------------------------------------------------------------ state
const MODELS = [['raytrace', 'Ray tracing', 'Real reflections and corners from the map'], ['hybrid', 'Ray tracing + 3GPP', 'Adds the scatter that a map cannot show'], ['3gpp', '3GPP TR 38.901', 'The standard statistical model, ignores the buildings'], ['tcsl', 'Measured statistics', 'A model fitted to field measurements, ignores the buildings']];
const S = { mode: 'paths', model: 'raytrace', scenario: 'UMi', fc: 28, bw: 400, htx: 10, power: 30, depth: 2, diff: true, grid: 30, seed: 1 };
let map = null, osm = null, last = null, busy = false, extra = null;   // extra: parts of an opened setup that the form does not show
const cm = new CityMap($('map'), {
  tap(p) {
    if (busy) return;
    if (S.mode === 'coverage') { cm.tx = p; onRoof(); }
    else if (cm.building(p)) return toast('Receivers stand in the street. Tap between the buildings.');
    else if (cm.rx.length >= 20) return toast('20 receivers is the most the map can take');
    else { cm.rx.push(p); cm.sel = cm.rx.length - 1; }
    host.tap(); changed();
  },
  pick(i) { cm.sel = i; host.tap(); if (last && S.mode === 'paths') showResult(); else { cm.queue(); hint(); } },
  move(kind, i, p, done) { if (kind === 'rx') cm.sel = i; if (!done) return dropResult(); if (kind === 'tx') onRoof(); changed(); },
  read(c, p) { hint(c == null ? 'Outside the map' : c.indoor ? 'Inside a building' : c.dbm == null ? 'No signal gets here' : `${fmt(c.dbm)} dBm here, ${Math.round(Math.hypot(p[0] - cm.tx[0], p[1] - cm.tx[1]))} m from the antenna`); },
});

$('map').cityMap = cm;                           // for tests and the browser console
let street = null;                               // antenna height before it was lifted onto a roof
function onRoof() {
  const b = cm.building(cm.tx);
  if (b && S.htx <= b.h) { street ??= S.htx; S.htx = Math.ceil(b.h) + 3; toast(`Antenna placed on the roof, ${S.htx} m up`); }
  else if (!b && street != null) { S.htx = street; street = null; toast(`Antenna back at ${S.htx} m`); }
}

function toast(t) { const e = $('toast'); e.textContent = t; e.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { e.hidden = true; }, 3200); }
const failed = e => { if (!(e instanceof engine.Cancelled)) { console.error(e); hint(e.message, 'bad'); } };

function hint(t, cls) {
  const e = $('hint'); e.className = cls || ''; e.hidden = false;
  if (t) { e.textContent = t; return; }
  if (engine.state.phase === 'failed') { e.className = 'bad'; e.textContent = 'The simulator could not start: ' + engine.state.text; return; }
  if (engine.state.phase !== 'ready') { e.className = 'busy'; e.textContent = engine.state.text + '…'; return; }
  if (S.mode === 'coverage') e.textContent = last ? 'Touch the map to read the signal there.' : 'Tap a street or a roof to place the antenna.';
  else if (last) e.hidden = true;
  else e.textContent = cm.rx.length ? 'Tap to add a receiver, drag to move one.' : 'Tap a street to add a receiver.';
}
function dropResult() {
  if (!last && !cm.cov && !cm.rays.length) return;
  last = null; cm.rays = []; cm.setCoverage(null); cm.readAt = null; $('out').hidden = $('grab').hidden = true; $('out').replaceChildren(); inset();
}
function changed() { dropResult(); extra = extra && { ...extra, receivers: undefined }; cm.queue(); hint(); label(); }
function label() {
  const m = MODELS.find(x => x[0] === S.model)[1];
  $('set-t').textContent = `${fmt(S.fc)} GHz, ${S.mode === 'coverage' ? `${fmt(S.power)} dBm` : m}`;
  document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === S.mode));
  $('run').textContent = busy ? 'Stop' : 'Run';
  $('run').disabled = !busy && (!map || engine.state.phase !== 'ready' || (S.mode === 'paths' && !cm.rx.length));
}
function inset() {                               // keep the map centred in the free part of the screen
  const p = $('panel').getBoundingClientRect(), side = p.width < innerWidth - 40;
  cm.inset = { top: 64 + (parseFloat(getComputedStyle($('v-map').querySelector('.top')).top) || 12) - 12, bottom: side ? 0 : p.height };
  if (!cm.touched) cm.fit();
}

function setup() {
  const model = S.mode === 'coverage' ? 'coverage' : S.model;
  const s = { simulation: { model, scenario: S.scenario, fc: S.fc * 1e9, bandwidth: S.bw * 1e6, seed: S.seed } };
  if (model !== '3gpp' && model !== 'tcsl') { s.scene = map.scene; s.raytrace = { ...(extra?.raytrace), max_depth: S.depth, diffraction: S.diff }; }
  s.transmitters = [{ position: [...cm.tx, S.htx], power_dbm: S.power }];
  if (model === 'coverage') {
    const [x0, x1, y0, y1] = map.extent, big = Math.max(x1 - x0, y1 - y0), n = v => Math.max(8, Math.round(S.grid * v / big));
    s.receivers = extra?.receivers?.grid ? extra.receivers : { grid: { x: [x0, x1, n(x1 - x0)], y: [y0, y1, n(y1 - y0)], z: 1.5 } };
  } else s.receivers = { positions: cm.rx.map(p => [...p, 1.5]) };
  s.output = { dir: 'propagon-results', formats: ['json', 'csv', 'ns3-qd'] };
  return s;
}

async function run() {
  if (busy) { busy = false; engine.cancel(); hint(); label(); return; }
  busy = true; dropResult(); label();
  const t0 = Date.now(), what = S.mode === 'coverage' ? 'Mapping the coverage' : 'Tracing the paths';
  const tick = () => hint(`${what}, ${Math.round((Date.now() - t0) / 1000)} s`, 'busy'); tick();
  const timer = setInterval(tick, 1000), conf = setup();
  try {
    const r = await engine.call('run', { setup: conf, osm_text: osm });
    last = r; busy = false; hint(); label(); showResult(); host.tap();
    store.save({ id: Date.now(), place: map.name, conf, osm, tx: cm.tx.slice(), rx: cm.rx.map(p => p.slice()), result: r, version: r.version }).then(drawRuns)
      .catch(e => { console.error(e); toast('This run could not be saved: the phone storage is full'); });
  } catch (e) { busy = false; label(); hint(); failed(e); } finally { clearInterval(timer); }
}

// ------------------------------------------------------------------ results
const kpi = (v, t) => h('div', {}, h('b', {}, v.replace(/^-/, '−')), h('span', {}, t));
const share = r => h('div.two', {},
  h('button.btn', { type: 'button', onclick: () => host.shareFile('propagon-results.zip', r.zip, 'application/zip').catch(e => toast('Could not share: ' + e.message)) }, 'Share results'),
  h('button.btn', { type: 'button', onclick: () => tomlSheet(r.toml) }, 'Setup file'));

function showResult() {
  const out = $('out'), r = last, kids = [];
  out.hidden = $('grab').hidden = false;
  if (r.coverage) {
    const c = r.coverage; cm.setCoverage(c);
    kids.push(h('div.kpis', {}, kpi(c.median_dbm == null ? 'none' : `${fmt(c.median_dbm)} dBm`, 'median signal'), kpi(`${fmt(c.above_100)} %`, 'of the streets above −100 dBm')),
      h('div', {}, h('div.bar'), h('div.bar-l', {}, h('span', {}, `${Math.round(c.lo)} dBm`.replace('-', '−')), h('span', {}, `${Math.round(c.hi)} dBm`.replace('-', '−')))));
  } else {
    cm.sel = Math.min(cm.sel, r.links.length - 1);
    const L = r.links[cm.sel]; cm.rays = L.rays;
    if (r.links.length > 1) kids.push(h('div.chips', { role: 'group', 'aria-label': 'Receiver' }, r.links.map((q, i) => h('button.chip', { type: 'button', 'aria-pressed': String(i === cm.sel), 'aria-label': `Receiver ${i + 1}`, onclick: () => { cm.sel = i; showResult(); } }, String(i + 1)))));
    if (L.n_paths) {
      kids.push(h('div.kpis', {}, kpi(`${fmt(L.gain_db)} dB`, `path gain, ${L.los ? 'in sight' : 'blocked'}`), kpi(fmt(L.gain_db + S.power) + ' dBm', 'received power'), kpi(`${fmt(L.ds_ns)} ns`, 'delay spread'), kpi(String(L.n_paths), 'signal paths')));
      const names = [...new Set(L.rays.map(q => q.kind))], word = k => (k === 'LOS' ? 'Direct' : k[0].toUpperCase() + k.slice(1));
      const chart = h('div'); kids.push(chart);
      queueMicrotask(() => draw(chart, { type: 'stems', title: 'When each path arrives', x_label: 'Delay after the first path (ns)', y_label: 'Path gain (dB)', points: L.rays.map(q => ({ x: q.ns, y: q.db, color: KIND_COLOR[q.kind] || '#8d96a3', name: word(q.kind) })) }));
      kids.push(h('div.key', {}, names.map(k => { const i = h('i'); i.style.background = KIND_COLOR[k] || '#8d96a3'; return h('span', {}, i, word(k)); })));
      if (!L.rays.some(q => q.pts.length)) kids.push(h('p.credit', {}, 'This model does not follow the buildings, so there are no paths to draw on the map.'));
    } else kids.push(h('p', {}, cm.building(cm.rx[cm.sel]) ? 'This receiver is inside a building. Drag it to a street.' : 'No signal reaches this receiver. Try more reflections, a higher antenna, or a mix with the 3GPP model.'));
    kids.push(h('button.btn', { type: 'button', onclick: () => { cm.rx.splice(cm.sel, 1); cm.sel = 0; changed(); } }, `Remove receiver ${cm.sel + 1}`));
  }
  kids.push(share(r), h('p.credit', {}, `Computed on this device in ${r.ms < 1000 ? '1 s or less' : Math.round(r.ms / 1000) + ' s'} with Propagon ${r.version}.${map.credit ? ' ' + map.credit : ''}`));
  out.replaceChildren(...kids); hint(); inset(); cm.queue();
}
$('grab').onclick = () => { $('out').hidden = !$('out').hidden; inset(); };

// ------------------------------------------------------------------ sheets
let back = null;
function sheet(title, ...kids) {
  if ($('sheet').hidden) back = document.activeElement;
  $('sheet-t').textContent = title; $('sheet-b').replaceChildren(...kids); $('sheet').hidden = false; $('sheet').querySelector('.card').scrollTop = 0; $('sheet-x').focus({ preventScroll: true, focusVisible: false });
}
function closeSheet() { if ($('sheet').hidden) return false; $('sheet').hidden = true; if (back) back.focus({ preventScroll: true, focusVisible: false }); return true; }
$('sheet-x').onclick = $('sheet').querySelector('.shade').onclick = closeSheet;
addEventListener('keydown', e => { if (e.key === 'Escape') closeSheet(); });

function tomlSheet(t) {
  sheet('Setup file', h('p', {}, 'Open it in the desktop app, or run it on a computer with: propagon run setup.toml'), h('pre', {}, t),
    h('button.btn', { type: 'button', onclick: () => host.shareFile('setup.toml', host.textToB64(t), 'text/plain').catch(e => toast('Could not share: ' + e.message)) }, 'Share setup.toml'));
}

/** Form fields bound to `o`: f = {k, label, chips | range | options, unit, note} */
function field(f, o, on) {
  const out = h('output'), show = () => { out.textContent = f.options || f.chips ? '' : `${fmt(+o[f.k])}${f.unit ? (f.unit === '°' ? '°' : ' ' + f.unit) : ''}`; }, id = 'f-' + f.k;
  const set = v => { o[f.k] = v; show(); on && on(f.k); };
  let body;
  if (f.options) { body = h('select', { id, onchange: e => set(typeof o[f.k] === 'boolean' ? e.target.value === 'true' : e.target.value) }, f.options.map(([v, t]) => h('option', { value: v, selected: String(o[f.k]) === String(v) }, t))); }
  else if (f.chips) {
    const paint = () => [...body.children].forEach((b, i) => b.setAttribute('aria-pressed', String(f.chips[i] === +o[f.k])));
    body = h('div.chips', { role: 'group', 'aria-label': f.label }, f.chips.map(v => h('button.chip', { type: 'button', onclick: () => { set(v); paint(); } }, fmt(v)))); paint();
  } else body = h('input', { id, type: 'range', min: f.range[0], max: f.range[1], step: f.range[2], value: o[f.k], oninput: e => set(+e.target.value) });
  show();
  return h('div.f', {}, h(f.chips ? 'div.l' : 'label', { for: f.chips ? null : id }, f.chips && f.unit ? `${f.label} (${f.unit})` : f.label, out), body, f.note ? h('small', {}, f.note) : null);
}

function settings() {
  const cov = S.mode === 'coverage', on = k => { if (k === 'htx') street = null; changed(); if (k === 'model') settings(); };
  const traced = cov || S.model === 'raytrace' || S.model === 'hybrid', f = (x, w = true) => (w ? field(x, S, on) : null);
  sheet('Settings', ...[
    f({ k: 'model', label: 'Model', options: MODELS.map(m => [m[0], m[1]]), note: MODELS.find(m => m[0] === S.model)[2] + '.' }, !cov),
    f({ k: 'fc', label: 'Carrier', chips: [3.5, 7, 15, 28, 60, 140], unit: 'GHz' }),
    f({ k: 'scenario', label: 'Statistics for', options: S.model === 'tcsl' ? [['UMi', 'City street'], ['InH', 'Office']] : [['UMi', 'City street'], ['UMa', 'City, tall mast'], ['InH', 'Office']] }, !cov && S.model !== 'raytrace'),
    f({ k: 'htx', label: 'Antenna height', range: [2, 200, 1], unit: 'm', note: traced ? 'Above the ground. On a building, keep it above the roof.' : null }),
    f({ k: 'power', label: 'Transmit power', range: [0, 50, 1], unit: 'dBm' }),
    f({ k: 'depth', label: 'Reflections per path', chips: [0, 1, 2, 3], note: 'Three can take minutes on a dense map.' }, traced),
    f({ k: 'diff', label: 'Bending around corners', options: [['true', 'On'], ['false', 'Off, faster']] }, traced),
    f({ k: 'grid', label: 'Points per side', chips: [20, 30, 45, 60], note: 'More points take longer.' }, cov),
    f({ k: 'bw', label: 'Bandwidth', chips: [20, 100, 400, 1000], unit: 'MHz' }),
    f({ k: 'seed', label: 'Random seed', range: [1, 50, 1] }, !cov && S.model !== 'raytrace'),
  ].filter(Boolean));
}

// ------------------------------------------------------------------ places
function applyMap(m, keep) {
  map = m; extra = null; last = null; $('out').hidden = $('grab').hidden = true; cm.readAt = null;
  if (!keep) { cm.tx = m.tx; cm.rx = m.rx.map(p => p.slice()); cm.sel = 0; }
  $('place-n').textContent = m.name; inset(); cm.setMap(m); hint(); label();
}
async function builtin(key) { closeSheet(); try { const m = await engine.call('load_builtin', { key }); osm = null; applyMap(m); } catch (e) { failed(e); } }

const OVERPASS = 'https://overpass-api.de/api/interpreter';
async function buildings(lat, lon, radius) {
  const { query } = await engine.call('overpass_query', { lat, lon, radius_m: radius });
  const stop = new AbortController(), t = setTimeout(() => stop.abort(), 60000);
  let r;
  try { r = await fetch(OVERPASS, { method: 'POST', body: new URLSearchParams({ data: query }), signal: stop.signal }); if (r.ok) return await r.text(); }
  catch { throw new Error(navigator.onLine === false ? 'You are offline. The two built-in maps work without internet.' : 'The map server did not answer. Check the connection and try again.'); }
  finally { clearTimeout(t); }
  throw new Error(r.status === 429 || r.status >= 500 ? 'The map server is busy. Try again in a minute.' : `The map server answered with an error (${r.status}).`);
}
async function goTo(where, name, radius, btn) {
  const msg = $('place-msg'), old = btn.textContent; btn.disabled = true; msg.className = '';
  try {
    btn.textContent = 'Finding the place…'; const { lat, lon } = await where();
    btn.textContent = 'Downloading buildings…'; const text = await buildings(lat, lon, radius);
    btn.textContent = 'Building the map…'; const m = await engine.call('load_osm', { text, lat, lon, name });
    osm = text; applyMap(m); closeSheet();
  } catch (e) { console.error(e); msg.className = 'err'; msg.textContent = /no buildings/.test(e.message) ? 'OpenStreetMap has no buildings there. Try a wider area.' : e.message; } finally { btn.disabled = false; btn.textContent = old; }
}
function places() {
  if (busy) return toast('Stop the run first');
  const o = { r: 200 }, at = h('input', { type: 'text', placeholder: '41.8685, -87.6244', inputmode: 'text', autocomplete: 'off', 'aria-label': 'Latitude and longitude' });
  const coords = async () => { const v = at.value.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length !== 2 || v.some(Number.isNaN) || Math.abs(v[0]) > 85 || Math.abs(v[1]) > 180) throw new Error('Enter latitude and longitude, for example 41.8685, -87.6244'); return { lat: v[0], lon: v[1] }; };
  const item = (key, name, text) => h('button.item', { type: 'button', onclick: () => builtin(key) }, h('div', {}, h('b', {}, name), h('span', {}, text)), icon(NEXT));
  sheet('Choose a place',
    h('div.list', {}, item('city', 'City grid', 'Nine made-up blocks, works offline'), item('chicago', 'Chicago, South Loop', 'Real buildings, works offline')),
    field({ k: 'r', label: 'Area around a real place', chips: [150, 200, 300], unit: 'm' }, o),
    h('div.f', {}, h('button.btn.go', { type: 'button', style: 'width:100%', onclick: e => goTo(host.location, 'Around me', o.r, e.currentTarget) }, 'Use my location')),
    h('div.f', {}, h('div.l', {}, 'Or enter coordinates'), at, h('button.btn', { type: 'button', style: 'width:100%;margin-top:10px', onclick: e => goTo(coords, 'Chosen place', o.r, e.currentTarget) }, 'Load this place')),
    h('div.f', {}, h('p', { id: 'place-msg' }, 'The app sends this point to OpenStreetMap’s Overpass server to download the buildings, and to nobody else.')));
}

// ------------------------------------------------------------------ lab
function labList() {
  $('lab').replaceChildren(h('header', {}, h('h1', {}, 'Lab'), h('p', {}, 'Quick experiments that need no map.')),
    h('div.list', {}, LAB.map(x => h('button.item', { type: 'button', onclick: () => labOpen(x) }, h('div', {}, h('b', {}, x.name), h('span', {}, x.text)), icon(NEXT)))));
  $('v-lab').scrollTop = 0; labList.on = true;
}
function labOpen(x) {
  labList.on = false; x.now ||= { ...x.init };
  const res = h('div.lab-body'), more = h('div.lab-body'), o = x.now; let turn = 0, timer;
  const go = async () => {
    const me = ++turn; if (!res.children.length) res.replaceChildren(h('p', {}, 'Computing…')); res.style.opacity = more.style.opacity = res.querySelector('.chart') ? 0.5 : 1;
    try {
      const r = await engine.call(x.fn, x.place ? { ...o, epoch: new Date().toISOString().slice(0, 19) + 'Z' } : o);
      if (me !== turn || !res.isConnected) return;
      const cs = r.charts.map(() => h('div'));
      res.replaceChildren(h('div.kpis', {}, r.kpis.map(([v, t]) => kpi(v, t))), cs[0]); more.replaceChildren(...cs.slice(1)); r.charts.forEach((c, i) => draw(cs[i], c));
    } catch (e) { if (me === turn && !(e instanceof engine.Cancelled)) { res.replaceChildren(h('p.err', {}, e.message)); more.replaceChildren(); } }
    if (me === turn) res.style.opacity = more.style.opacity = 1;
  };
  const later = () => { clearTimeout(timer); timer = setTimeout(go, 250); };
  const where = h('p', {}, `Seen from ${fmt(o.lat)}, ${fmt(o.lon)}.`);
  $('lab').replaceChildren(h('button.back', { type: 'button', onclick: labList }, icon(BACK), 'Lab'), h('h1', {}, x.name), h('p', { style: 'margin-top:8px' }, x.about), res,
    ...(x.place ? [h('div.f', {}, where, h('button.btn', { type: 'button', style: 'margin-top:10px', onclick: async () => { try { const p = await host.location(); o.lat = +p.lat.toFixed(3); o.lon = +p.lon.toFixed(3); where.textContent = `Seen from ${fmt(o.lat)}, ${fmt(o.lon)}.`; go(); } catch (e) { toast(e.message); } } }, 'Use my location'))] : []),
    ...x.form.map(f => field(f, o, later)), more);
  $('v-lab').scrollTop = 0; go();
}

// ------------------------------------------------------------------ runs
async function drawRuns() {
  let all = []; try { all = await store.list(); } catch (e) { console.error(e); }
  $('runs').replaceChildren(...(all.length ? all.map(r => {
    const s = r.conf.simulation, cov = r.result.coverage, when = new Date(r.id).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
    const what = cov ? `coverage, median ${fmt(cov.median_dbm)} dBm` : `${r.result.links.length} ${r.result.links.length === 1 ? 'receiver' : 'receivers'}, ${MODELS.find(m => m[0] === s.model)[1]}`;
    return h('div.run', {}, h('button.item', { type: 'button', onclick: () => openRun(r) }, h('div', {}, h('b', {}, `${r.place}, ${fmt(s.fc / 1e9)} GHz`), h('span', {}, what), h('span', {}, when)), icon(NEXT)),
      h('button.round', { type: 'button', 'aria-label': `Delete the run from ${when}`, onclick: async () => { await store.remove(r.id); drawRuns(); } }, icon(BIN)));
  }) : [h('p.empty', {}, 'No runs yet. Press Run on the map and it shows up here.')]));
}
function form(c) {                               // a setup into the settings
  const s = c.simulation, t = c.transmitters[0];
  S.mode = s.model === 'coverage' ? 'coverage' : 'paths'; if (S.mode === 'paths') S.model = s.model;
  Object.assign(S, { fc: s.fc / 1e9, bw: s.bandwidth / 1e6, scenario: s.scenario, seed: s.seed, htx: t.position[2], power: t.power_dbm ?? 30 });
  if (c.raytrace) { S.depth = c.raytrace.max_depth ?? 2; S.diff = c.raytrace.diffraction ?? true; }
  cm.tx = t.position.slice(0, 2); cm.rx = (c.receivers.positions || []).map(p => p.slice(0, 2)); cm.sel = 0; street = null;
}
async function openRun(r) {
  if (busy) return toast('Stop the run first');
  try {
    const m = r.conf.scene ? await engine.call('load_scene', { scene: r.conf.scene, osm_text: r.osm }) : await engine.call('load_builtin', { key: 'city' });
    osm = r.osm; form(r.conf); cm.rx = r.rx; if (r.conf.scene) m.name = r.place; applyMap(m, true); last = r.result; view('map'); label(); showResult();
  } catch (e) { toast(e.message); }
}
$('open').onclick = () => { if (busy) return toast('Stop the run first'); $('file').click(); };
$('file').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    const b = new Uint8Array(await f.arrayBuffer()); let s = ''; b.forEach(c => { s += String.fromCharCode(c); });
    const r = await engine.call('open_file', { name: f.name, data: btoa(s) }), c = r.setup;
    const m = c.scene ? await engine.call('load_scene', { scene: c.scene, osm_text: r.osm }) : await engine.call('load_builtin', { key: 'city' });
    osm = r.osm; form(c); applyMap(m, true); extra = { raytrace: c.raytrace, receivers: c.receivers.grid ? c.receivers : null }; view('map'); label(); hint();
    if (c.transmitters.length > 1) toast('The phone shows the first antenna of this setup');
  } catch (err) { console.error(err); toast('Could not open this file: ' + err.message); }
};

// ------------------------------------------------------------------ about and navigation
function about() {
  const link = (u, t) => h('a', { href: u, target: '_blank', rel: 'noopener' }, t), i = engine.state.info;
  $('about').replaceChildren(h('div.ab', {}, h('div.mark', {}, icon('M3 20L12 4l9 16M8 20a4 4 0 0 1 8 0')), h('h1', {}, 'Propagon'),
    h('p', {}, 'The open-source 6G channel simulator, running on your phone. Nothing is sent to a server to compute: the full Python package runs on this device and works without internet.'),
    h('p', {}, i ? `Propagon ${i.version} with NumPy ${i.numpy}.` : 'The simulator is still starting.'),
    h('p.pw', {}, h('img', { src: 'icons/juliaspace.png', alt: '' }), 'Powered by JuliaSpace LLC'),
    h('p', {}, link('https://propagon.github.io/docs/', 'Documentation')), h('p', {}, link('https://github.com/propagon/propagon', 'Source code')), h('p', {}, link('https://github.com/propagon/propagon/issues', 'Report a problem')),
    h('p.credit', {}, 'Privacy: your runs stay on this device. Your location is used only when you ask for it, to download the buildings around you from OpenStreetMap or to find the satellites above you.'),
    h('p.credit', {}, 'Buildings © OpenStreetMap contributors and Overture Maps Foundation (ODbL). Python by Pyodide (MPL 2.0), NumPy (BSD), Barlow typeface (OFL). Propagon is licensed under Apache 2.0.')));
}
function view(v) {
  document.querySelectorAll('.view').forEach(e => e.classList.toggle('on', e.id === 'v-' + v));
  document.querySelectorAll('nav button').forEach(b => (b.dataset.v === v ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current')));
  if (v === 'about') about(); if (v === 'runs') drawRuns(); view.now = v;
}
document.querySelectorAll('nav button').forEach(b => { b.onclick = () => { if (b.dataset.v === 'lab' && view.now === 'lab') labList(); view(b.dataset.v); }; });
document.querySelectorAll('[data-mode]').forEach(b => { b.onclick = () => { if (busy || S.mode === b.dataset.mode) return; S.mode = b.dataset.mode; changed(); inset(); }; });
$('place').onclick = places; $('set').onclick = () => (busy ? toast('Stop the run first') : settings()); $('run').onclick = run;
$('fit').onclick = () => { cm.touched = false; cm.fit(); };
host.onBack(() => closeSheet() || (view.now === 'lab' && !labList.on && (labList(), true)) || (view.now !== 'map' && (view('map'), true)));
addEventListener('resize', () => inset());

labList(); view('map');
let first = true;
engine.onState(s => { if (!busy) hint(); label(); if (view.now === 'about') about(); if (s.phase === 'ready' && first) { first = false; builtin('city'); } });
engine.start();
new ResizeObserver(inset).observe($('panel'));
if (document.querySelector('link[rel=manifest]') && 'serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(console.error);
