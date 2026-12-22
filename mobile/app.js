import * as engine from './engine.js';
import * as host from './host.js';
import * as store from './store.js';
import { CityMap } from './map.js';
import { KIND_COLOR, bar, draw, fmt, mini, onTheme } from './charts.js';
import { ICONS } from './icons.js';
import { LAB } from './lab.js';
import { download } from './overpass.js';

const $ = id => document.getElementById(id);
/** h('button.btn', {type:'button', onclick: f}, 'text', child): text is always set as text, never as HTML. */
function h(tag, props, ...kids) {
  const [t, ...cls] = tag.split('.'), e = document.createElement(t || 'div');
  if (cls.length) e.className = cls.join(' ');
  for (const [k, v] of Object.entries(props || {})) { if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v); }
  e.append(...kids.flat(Infinity).filter(k => k != null && k !== false)); return e;
}
const IOS = host.look() === 'ios'; document.documentElement.classList.add(host.look());
const paint = e => { e.innerHTML = `<svg viewBox="${IOS ? '0 0 512 512' : '0 -960 960 960'}" aria-hidden="true">${ICONS[e.dataset.i][IOS ? 0 : 1]}</svg>`; return e; };   // our own constants, never data
const icon = (n, cls = '', c) => paint(h('i' + cls, { 'data-i': n, style: c && `--c:${c}` }));
document.querySelectorAll('i[data-i]').forEach(paint);

// ------------------------------------------------------------------ state
const MODELS = [['raytrace', 'Ray tracing', 'Real reflections and corners from the map'], ['hybrid', 'Ray tracing + 3GPP', 'Adds the scatter that a map cannot show'], ['3gpp', '3GPP TR 38.901', 'The standard statistical model, ignores the buildings'], ['tcsl', 'Measured statistics', 'A model fitted to field measurements, ignores the buildings']];
const S = { mode: 'paths', model: 'raytrace', scenario: 'UMi', fc: 28, bw: 400, htx: 10, power: 30, depth: 2, diff: true, grid: 30, seed: 1 };
let map = null, osm = null, last = null, busy = false, extra = null;   // extra: parts of an opened setup that the form does not show
const cm = new CityMap($('map'), $('pins'), {
  tap(p) {
    if (busy) return;
    if (S.mode === 'coverage') { cm.tx = p; onRoof(); }
    else if (cm.rx.length >= 20) return toast('20 receivers is the most the map can take');
    else { cm.rx.push(p); cm.sel = cm.rx.length - 1; }
    host.tap(); changed();
  },
  roof(p, b) {
    const name = !b.n || /^block \d/.test(b.n) ? 'This building' : b.n;
    if (busy) return;
    if (S.mode === 'coverage' && !last) { cm.tx = p; onRoof(); host.tap(); return changed(); }
    toast(S.mode === 'coverage' ? `${name}, ${Math.round(b.h)} m tall` : `${name} is ${Math.round(b.h)} m tall. Receivers stand in the street.`);
  },
  pick(i) { cm.sel = i; host.tap(); if (busy) return cm.queue(); if (last && S.mode === 'paths') showResult(); else { cm.queue(); hint(); } },
  move(kind, i, p, done) { if (kind === 'rx') cm.sel = i; if (!done) return dropResult(); if (kind === 'tx') onRoof(); else if (cm.building(p)) toast('This receiver is inside a building now. Drag it to a street.'); changed(); },
  tilt: () => tiltLabel(),
  read(p) { const c = cm.covAt(p); hint(c == null ? 'Outside the map' : c.indoor ? 'Inside a building' : c.dbm == null ? 'No signal gets here' : `${fmt(c.dbm)} dBm here, ${Math.round(Math.hypot(p[0] - cm.tx[0], p[1] - cm.tx[1]))} m from the antenna`); },
});

$('map').cityMap = cm;                           // for tests and the browser console
let street = null;                               // antenna height before it was lifted onto a roof
function onRoof() {
  const b = cm.building(cm.tx);
  if (b && S.htx <= b.h) { street ??= S.htx; S.htx = Math.ceil(b.h) + 3; toast(`Antenna placed on the roof, ${S.htx} m up`); }
  else if (!b && street != null) { S.htx = street; street = null; toast(`Antenna back at ${S.htx} m`); }
}
function tiltLabel() { $('tilt').textContent = cm.flat ? '3D' : '2D'; $('tilt').setAttribute('aria-label', cm.flat ? 'Show the city in 3D' : 'Look straight down'); }

function toast(t) { const e = $('toast'); e.textContent = t; e.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { e.hidden = true; }, 3200); }
const failed = e => { if (!(e instanceof engine.Cancelled)) { console.error(e); hint(e.message, 'bad'); } };

function hint(t, cls) {
  const e = $('hint'); e.className = cls || ''; e.hidden = false;
  if (t) { e.textContent = t; return; }
  if (engine.state.phase === 'failed') { e.className = 'bad'; e.textContent = 'The simulator could not start: ' + engine.state.text; return; }
  if (engine.state.phase !== 'ready') { e.className = 'busy'; e.textContent = engine.state.text + '…'; return; }
  if (S.mode === 'coverage') e.textContent = last ? 'Tap a street to read the signal there.' : 'Tap a street or a roof to place the antenna.';
  else if (last) e.hidden = true;
  else e.textContent = cm.rx.length ? 'Tap to add a receiver, drag to move one.' : 'Tap a street to add a receiver.';
}
function dropResult() {
  if (!last && !cm.cov && !cm.rays.length) return;
  const was = !!cm.cov; last = null; cm.setRays([]); cm.setCoverage(null); cm.readAt = null; $('out').replaceChildren(); detent('low'); if (was && !cm.touched) cm.fit();
}
function changed() { dropResult(); extra = extra && { ...extra, receivers: undefined }; cm.queue(); hint(); label(); }
function label() {
  const m = MODELS.find(x => x[0] === S.model)[1]; cm.htx = S.htx;
  $('set-t').textContent = `${fmt(S.fc)} GHz, ${S.mode === 'coverage' ? `${fmt(S.power)} dBm` : m}`;
  document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === S.mode));
  $('run').textContent = busy ? 'Stop' : 'Run';
  $('run').disabled = !busy && (!map || engine.state.phase !== 'ready' || (S.mode === 'paths' && !cm.rx.length));
}
function inset() {                               // keep the city centred in the free part of the screen
  const p = $('panel').getBoundingClientRect(), side = p.width < innerWidth * 0.6, top = $('place').getBoundingClientRect().top; if (!p.width) return;
  cm.inset = side ? { top: 0, bottom: 0, left: p.right } : { top: top - 4, bottom: $('map').clientHeight - p.top, left: 0 };
  cm.refit();
}

// the results open to three heights: low (closed), mid (the main numbers), high (everything)
let at = 'low';
const heights = () => { const hero = $('out').querySelector('.hero'), all = $('out').firstElementChild?.offsetHeight || 0, room = $('v-map').clientHeight - ($('panel').offsetHeight - ($('out').hidden ? 0 : $('out').offsetHeight)) - (innerHeight - $('panel').getBoundingClientRect().bottom) - $('place').getBoundingClientRect().bottom - 8; return { low: 0, mid: Math.min(all, hero ? hero.offsetTop + hero.offsetHeight + 4 : all), high: Math.min(all, room) }; };
function detent(to) {
  const o = $('out'); at = to; o.classList.remove('drag');
  if (to === 'low' && (o.hidden || !last)) { o.hidden = true; o.style.height = '0px'; } else { if (o.hidden) { o.hidden = false; o.style.height = '0px'; o.offsetHeight; } o.style.height = heights()[to] + 'px'; }
  $('grab').setAttribute('aria-expanded', String(to !== 'low')); inset();
}
{
  let g = null; const b = $('grab');
  b.addEventListener('pointerdown', e => { b.setPointerCapture(e.pointerId); g = { y: e.clientY, h: $('out').hidden ? 0 : $('out').offsetHeight, moved: false, v: 0, last: e.clientY }; });
  b.addEventListener('pointermove', e => { if (!g || !last) return; if (Math.abs(e.clientY - g.y) > 5) g.moved = true; if (!g.moved) return; g.v = e.clientY - g.last; g.last = e.clientY; const o = $('out'); o.hidden = false; o.classList.add('drag'); o.style.height = Math.max(0, Math.min(heights().high, g.h + g.y - e.clientY)) + 'px'; });
  const end = () => { if (!g) return; const { moved, v } = g, now = $('out').offsetHeight, H = heights(), order = ['low', 'mid', 'high']; g = null; b.skip = moved; if (!moved || !last) return; let to = order.reduce((p, q) => (Math.abs(H[q] - now) < Math.abs(H[p] - now) ? q : p)); if (Math.abs(v) > 6) to = v < 0 ? order.find(q => H[q] > now) || 'high' : [...order].reverse().find(q => H[q] < now) || 'low'; host.tap(); detent(to); };
  b.addEventListener('pointerup', end); b.addEventListener('pointercancel', end);
  b.onclick = () => { if (b.skip) { b.skip = false; return; } if (last) detent(at === 'high' ? 'low' : at === 'mid' ? 'high' : 'mid'); };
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

async function run(keep = true) {
  if (busy) { busy = false; engine.cancel(); hint(); label(); return; }
  busy = true; dropResult(); label();
  const t0 = Date.now(), what = S.mode === 'coverage' ? 'Mapping the coverage' : 'Tracing the paths';
  const tick = () => hint(`${what}, ${Math.round((Date.now() - t0) / 1000)} s`, 'busy'); tick();
  const timer = setInterval(tick, 1000), conf = setup();
  try {
    const r = await engine.call('run', { setup: conf, osm_text: osm });
    last = r; busy = false; hint(); label(); showResult(); host.tap();
    if (keep) store.save({ id: Date.now(), pic: picture(), place: map.name, conf, osm, tx: cm.tx.slice(), rx: cm.rx.map(p => p.slice()), result: r, version: r.version }).then(drawRuns)
      .catch(e => { console.error(e); toast('This run could not be saved: the phone storage is full'); });
  } catch (e) { busy = false; label(); hint(); failed(e); } finally { clearInterval(timer); }
}

const picture = () => { try { return cm.picture(); } catch (e) { console.warn(e); return null; } };

// ------------------------------------------------------------------ results
const minus = v => String(v).replace(/^-/, '−');
const stat = (v, t) => h('div.stat', {}, h('b', {}, minus(v)), h('span', {}, t));
/** One big number and smaller ones: [[value, unit, text], [value, text] ...] */
const kpis = ([v, u, t], ...rest) => h('div.kpis', {}, h('div.hero', {}, h('b', {}, minus(v)), u ? h('em', {}, u) : null, h('span', {}, t)), rest.length ? h('div.stats', {}, rest.map(r => stat(...r))) : null);
const share = r => h('div.two', {},
  h('button.btn', { type: 'button', onclick: () => host.shareFile('propagon-results.zip', r.zip, 'application/zip').catch(e => toast('Could not share: ' + e.message)) }, 'Share results'),
  h('button.btn', { type: 'button', onclick: () => tomlSheet(r.toml) }, 'Setup file'));

function showResult() {
  const out = $('out'), r = last, kids = [];
  if (r.coverage) {
    const c = r.coverage; cm.setCoverage(c);
    kids.push(kpis(c.median_dbm == null ? ['none', '', 'median signal'] : [fmt(c.median_dbm), 'dBm', 'median signal in the streets'], [`${fmt(c.above_100)} %`, 'of the streets above −100 dBm']),
      h('div', {}, bar('bar'), h('div.bar-l', {}, h('span', {}, `${minus(Math.round(c.lo))} dBm`), h('span', {}, `${minus(Math.round(c.hi))} dBm`))));
  } else {
    cm.sel = Math.min(cm.sel, r.links.length - 1);
    const L = r.links[cm.sel]; cm.setRays(L.rays);
    if (r.links.length > 1) kids.push(h('div.who', { role: 'group', 'aria-label': 'Receiver' }, r.links.map((q, i) => h('button.chip', { type: 'button', 'aria-pressed': String(i === cm.sel), 'aria-label': `Receiver ${i + 1}`, onclick: () => { cm.sel = i; host.tap(); showResult(); } }, String(i + 1)))));
    if (L.n_paths) {
      kids.push(kpis([fmt(L.gain_db + S.power), 'dBm', `received power, ${L.los ? 'antenna in sight' : 'antenna blocked'}`], [`${fmt(L.gain_db)} dB`, 'path gain'], [`${fmt(L.ds_ns)} ns`, 'delay spread'], [String(L.n_paths), 'signal paths']));
      const names = [...new Set(L.rays.map(q => q.kind))], word = k => (k === 'LOS' ? 'Direct' : k[0].toUpperCase() + k.slice(1));
      const chart = h('div'); kids.push(chart);
      queueMicrotask(() => draw(chart, { type: 'stems', title: 'When each path arrives', x_label: 'Delay after the first path (ns)', y_label: 'Path gain (dB)', points: L.rays.map(q => ({ x: q.ns, y: q.db, color: KIND_COLOR(q.kind), name: word(q.kind) })) }));
      kids.push(h('div.key', {}, names.map(k => { const i = h('i'); i.style.background = KIND_COLOR(k); return h('span', {}, i, word(k)); })));
      if (!L.rays.some(q => q.pts.length)) kids.push(h('p.note', {}, 'This model does not follow the buildings, so there are no paths to draw on the map.'));
    } else kids.push(h('p', {}, cm.building(cm.rx[cm.sel]) ? 'This receiver is inside a building. Drag it to a street.' : 'No signal reaches this receiver. Try more reflections, a higher antenna, or a mix with the 3GPP model.'));
    kids.push(h('button.btn.red', { type: 'button', onclick: () => { cm.rx.splice(cm.sel, 1); cm.sel = 0; changed(); } }, `Remove receiver ${cm.sel + 1}`));
  }
  kids.push(share(r), h('p.note', {}, `Computed on this device in ${r.ms < 1000 ? '1 s or less' : Math.round(r.ms / 1000) + ' s'} with Propagon ${r.version}.${map.credit ? ' ' + map.credit : ''}`));
  const box = h('div', {}, kids), was = at; out.replaceChildren(box); out.scrollTop = 0; hint(); cm.queue();
  requestAnimationFrame(() => detent(was === 'low' ? 'mid' : was)); if (r.coverage && was === 'low' && !cm.touched) cm.fit();
}

// ------------------------------------------------------------------ sheets
let back = null, closing;
function sheet(title, ...kids) {
  const e = $('sheet'), c = e.querySelector('.card'), y = c.scrollTop, same = !e.hidden && $('sheet-t').textContent === title; clearTimeout(closing);
  if (e.hidden) back = document.activeElement;
  $('sheet-t').textContent = title; $('sheet-b').replaceChildren(...kids); e.hidden = false; c.style.transform = ''; e.offsetHeight; e.classList.add('in'); c.scrollTop = same ? y : 0; if (!same) $('sheet-x').focus({ preventScroll: true, focusVisible: false });
}
function closeSheet() {
  const e = $('sheet'); if (!e.classList.contains('in')) return false;
  e.querySelector('.card').style.transform = ''; e.classList.remove('in'); closing = setTimeout(() => { e.hidden = true; }, 380); if (back) back.focus({ preventScroll: true, focusVisible: false }); return true;
}
$('sheet-x').onclick = $('sheet').querySelector('.shade').onclick = closeSheet;
addEventListener('keydown', e => { if (e.key === 'Escape') closeSheet(); });
{                                                // pull the sheet down by its title to close it
  const c = $('sheet').querySelector('.card'), t = c.querySelector('header'); let y0 = null, dy = 0;
  t.addEventListener('pointerdown', e => { if (e.target.id === 'sheet-x') return; y0 = e.clientY; dy = 0; t.setPointerCapture(e.pointerId); });
  t.addEventListener('pointermove', e => { if (y0 == null) return; dy = Math.max(0, e.clientY - y0); c.classList.add('drag'); c.style.transform = `translateY(${dy}px)`; });
  const end = () => { if (y0 == null) return; y0 = null; c.classList.remove('drag'); c.style.transform = ''; if (dy > 90) closeSheet(); }; t.addEventListener('pointerup', end); t.addEventListener('pointercancel', end);
}
const group = (title, note, ...rows) => [title && h('p.gl', {}, title), h('div.group', {}, rows), note && h('p.gn', {}, note)].filter(Boolean);
const link = (ic, c, name, small, o) => h((o.href ? 'a' : 'button') + '.row.ic', o.href ? { ...o, target: '_blank', rel: 'noopener' } : { type: 'button', ...o }, icon(ic, '.ico', c), h('div.t', {}, name, small ? h('small', {}, small) : null), icon('next', '.go-i'));

function tomlSheet(t) {
  sheet('Setup file', h('p.lead', {}, 'Open it in the desktop app, or run it on a computer with: propagon run setup.toml'), h('pre', {}, t),
    h('button.btn.go.wide', { type: 'button', onclick: () => host.shareFile('setup.toml', host.textToB64(t), 'text/plain').catch(e => toast('Could not share: ' + e.message)) }, 'Share setup.toml'));
}

/** A row of a form bound to `o`: f = {k, label, chips | range | options | toggle, unit, note} */
function field(f, o, on) {
  const id = 'f-' + f.k, set = v => { o[f.k] = v; host.tick(); on && on(f.k); }, note = f.note ? h('small', {}, f.note) : null;
  if (f.toggle) return h('label.row', {}, h('span.t', {}, f.label, note), h('input', { id, type: 'checkbox', switch: IOS, checked: o[f.k], onchange: e => set(e.target.checked) }));
  if (f.options) return h('label.row', {}, h('span.t', {}, f.label, note), h('span.pick', {}, h('select', { id, onchange: e => set(e.target.value) }, f.options.map(([v, t]) => h('option', { value: v, selected: String(o[f.k]) === String(v) }, t))), icon('down')));
  if (f.chips) {
    const mark = () => [...body.children].forEach((b, i) => b.setAttribute('aria-pressed', String(f.chips[i] === +o[f.k])));
    const body = h('div.seg', { role: 'group', 'aria-label': f.label }, f.chips.map(v => h('button.opt', { type: 'button', onclick: () => { set(v); mark(); } }, fmt(v)))); mark();
    return h('div.row.col', {}, h('div.h', {}, h('span', {}, f.label), f.unit ? h('span.v', {}, f.unit) : null), body, note);
  }
  const [lo, hi, step] = f.range, out = h('output.v'), r = h('input', { id, type: 'range', min: lo, max: hi, step, value: o[f.k], oninput: e => { o[f.k] = +e.target.value; show(); on && on(f.k); } });
  const show = () => { out.textContent = `${fmt(+o[f.k])}${f.unit ? (f.unit === '°' ? '°' : ' ' + f.unit) : ''}`; r.style.setProperty('--p', `${(o[f.k] - lo) / (hi - lo) * 100}%`); }; show();
  return h('div.row.col', {}, h('label.h', { for: id }, h('span', {}, f.label), out), r, note);
}

function settings() {
  const cov = S.mode === 'coverage', on = k => { if (k === 'htx') street = null; changed(); if (k === 'model') settings(); };
  const traced = cov || S.model === 'raytrace' || S.model === 'hybrid', stat = !cov && S.model !== 'raytrace', f = x => field(x, S, on);
  sheet('Settings', ...(cov ? [] : group(null, MODELS.find(m => m[0] === S.model)[2] + '.', f({ k: 'model', label: 'Model', options: MODELS.map(m => [m[0], m[1]]) }), stat && f({ k: 'scenario', label: 'Statistics for', options: S.model === 'tcsl' ? [['UMi', 'City street'], ['InH', 'Office']] : [['UMi', 'City street'], ['UMa', 'City, tall mast'], ['InH', 'Office']] }), stat && f({ k: 'seed', label: 'Random seed', range: [1, 50, 1] }))),
    ...group('Signal', null, f({ k: 'fc', label: 'Carrier', chips: [3.5, 7, 15, 28, 60, 140], unit: 'GHz' }), f({ k: 'bw', label: 'Bandwidth', chips: [20, 100, 400, 1000], unit: 'MHz' })),
    ...group('Antenna', traced ? 'Height is above the ground. On a building, keep it above the roof.' : null, f({ k: 'htx', label: 'Height', range: [2, 200, 1], unit: 'm' }), f({ k: 'power', label: 'Transmit power', range: [0, 50, 1], unit: 'dBm' })),
    ...(traced ? group('Ray tracing', cov ? 'More points and more reflections take longer.' : 'Three reflections can take minutes on a dense map.', f({ k: 'depth', label: 'Reflections per path', chips: [0, 1, 2, 3] }), f({ k: 'diff', label: 'Bending around corners', toggle: true }), cov && f({ k: 'grid', label: 'Points per side', chips: [20, 30, 45, 60] })) : []));
}

// ------------------------------------------------------------------ places
function applyMap(m, keep) {
  map = m; extra = null; last = null; $('out').replaceChildren(); detent('low'); cm.readAt = null;
  if (!keep) { cm.tx = m.tx; cm.rx = m.rx.map(p => p.slice()); cm.sel = 0; }
  label(); $('place-n').textContent = m.name; inset(); cm.setMap(m); hint();
}
async function builtin(key) { closeSheet(); try { const m = (await first).maps[key] || await engine.call('load_builtin', { key }); osm = null; applyMap(m); } catch (e) { failed(e); } }

async function buildings(lat, lon, radius) {
  const { query } = await engine.call('overpass_query', { lat, lon, radius_m: radius });
  return (await download(query)).text;
}
async function goTo(where, name, radius, btn) {
  const msg = $('place-msg'), old = btn.textContent; btn.disabled = true; msg.className = 'gn';
  try {
    btn.textContent = 'Finding the place…'; const { lat, lon } = await where();
    btn.textContent = 'Downloading buildings…'; const text = await buildings(lat, lon, radius);
    btn.textContent = 'Building the map…'; const m = await engine.call('load_osm', { text, lat, lon, name });
    osm = text; applyMap(m); closeSheet();
  } catch (e) { console.error(e); msg.className = 'gn err'; msg.textContent = /no buildings/.test(e.message) ? 'OpenStreetMap has no buildings there. Try a wider area.' : e.message; } finally { btn.disabled = false; btn.textContent = old; }
}
function places() {
  if (busy) return toast('Stop the run first');
  const o = { r: 200 }, at = h('input', { type: 'text', style: 'text-align:right', placeholder: '41.8685, -87.6244', inputmode: 'text', autocomplete: 'off', 'aria-label': 'Latitude and longitude' });
  const coords = async () => { const v = at.value.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length !== 2 || v.some(Number.isNaN) || Math.abs(v[0]) > 85 || Math.abs(v[1]) > 180) throw new Error('Enter latitude and longitude, for example 41.8685, -87.6244'); return { lat: v[0], lon: v[1] }; };
  const go = h('button.row.blue', { type: 'button' }, 'Load this place'), mine = h('button.row.blue', { type: 'button' }, 'Use my location');
  mine.onclick = () => goTo(host.location, 'Around me', o.r, mine); go.onclick = () => goTo(coords, 'Chosen place', o.r, go);
  sheet('Places', ...group('On this phone', null, link('grid', '#8e8e93', 'City grid', 'Nine made-up blocks', { onclick: () => builtin('city') }), link('city', '#ff9500', 'Chicago, South Loop', 'Real buildings', { onclick: () => builtin('chicago') })),
    ...group('Anywhere in the world', null, field({ k: 'r', label: 'Distance around the point', chips: [150, 200, 300], unit: 'm' }, o), mine, h('label.row', {}, h('span', {}, 'Coordinates'), at), go),
    h('p.gn', { id: 'place-msg' }, 'The app sends this point to a public OpenStreetMap server (Overpass) to download the buildings, and to nobody else.'));
}

// ------------------------------------------------------------------ lab
let first = fetch('first.json').then(r => r.json());
const minis = new Map();
async function labList() {
  $('lab').replaceChildren(...LAB.map(x => { const c = h('canvas', { 'aria-hidden': 'true' }); minis.set(x.fn, c); return h('button.item', { type: 'button', onclick: () => labOpen(x) }, c, h('div', {}, h('b', {}, x.name), h('span', {}, x.text))); }));
  paintMinis();
}
async function paintMinis() { const { labs } = await first; minis.forEach((c, k) => mini(c, labs[k])); }
let page = null;
function labClose() {
  if (!page) return false; const p = page; page = null; p.stop(); p.el.classList.remove('in', 'drag'); p.el.style.transform = ''; $('v-lab').querySelector('.scroll').classList.remove('under'); p.el.inert = true;
  setTimeout(() => p.el.remove(), 380); return true;
}
function labOpen(x) {
  x.now ||= { ...x.init }; host.tap();
  const res = h('div.lab-top', {}, h('p.wait', {}, 'Computing…')), more = h('div.lab-top'), o = x.now, el = h('div.scroll.page'); let turn = 0, timer;
  const show = r => { const cs = r.charts.map(() => h('div')), [[v, t], ...rest] = r.kpis, [, n, u] = /^([−-]?[\d.,]+) ?(.*)$/.exec(v) || [, v, '']; res.replaceChildren(kpis([n, u, t], ...rest), cs[0]); more.replaceChildren(...cs.slice(1)); r.charts.forEach((c, i) => draw(cs[i], c)); };
  const go = async () => {
    const me = ++turn; if (res.querySelector('.chart')) res.style.opacity = more.style.opacity = 0.55;
    try {
      const r = await engine.call(x.fn, x.place ? { ...o, epoch: new Date().toISOString().slice(0, 19) + 'Z' } : o);
      if (me !== turn || !el.isConnected) return; page && (page.again = () => show(r)); show(r);
    } catch (e) { if (me === turn && !(e instanceof engine.Cancelled)) { res.replaceChildren(h('p.err', {}, e.message)); more.replaceChildren(); } }
    if (me === turn) res.style.opacity = more.style.opacity = 1;
  };
  const later = () => { clearTimeout(timer); timer = setTimeout(go, 250); };
  const seen = () => `Seen from ${fmt(o.lat)}, ${fmt(o.lon)}`, where = h('small', {}, seen());
  const mine = x.place && h('button.row', { type: 'button', onclick: async () => { try { const p = await host.location(); o.lat = +p.lat.toFixed(3); o.lon = +p.lon.toFixed(3); where.textContent = seen(); go(); } catch (e) { toast(e.message); } } }, h('span.t', {}, h('span', { style: 'color:var(--tint)' }, 'Use my location'), where));
  el.append(h('header.top', {}, h('button.back', { type: 'button', onclick: labClose, 'aria-label': 'Back to the Lab' }, icon('back'), h('span', {}, 'Lab')), h('b', {}, x.name)), h('h1', {}, x.name), h('p.lead', {}, x.about), res, ...group('Try it', null, mine, x.form.map(f => field(f, o, later))), more);
  titles(el); $('v-lab').append(el); page = { el, stop: () => { turn++; clearTimeout(timer); } }; el.offsetHeight; el.classList.add('in'); $('v-lab').querySelector('.scroll').classList.add('under'); go();
  if (IOS) {                                     // swipe from the left edge to go back
    let x0 = null, dx = 0;
    el.addEventListener('touchstart', e => { x0 = e.touches[0].clientX < 28 ? e.touches[0].clientX : null; dx = 0; }, { passive: true });
    el.addEventListener('touchmove', e => { if (x0 == null) return; dx = Math.max(0, e.touches[0].clientX - x0); if (dx > 8) { e.preventDefault(); el.classList.add('drag'); el.style.transform = `translateX(${dx}px)`; } }, { passive: false });
    const end = () => { if (x0 == null) return; x0 = null; el.classList.remove('drag'); if (dx > innerWidth * 0.3) labClose(); else el.style.transform = ''; }; el.addEventListener('touchend', end); el.addEventListener('touchcancel', end);
  }
}
/** The large title shrinks into the bar when the page is scrolled. */
function titles(el) { el.addEventListener('scroll', () => el.classList.toggle('small', el.scrollTop > 44), { passive: true }); }
document.querySelectorAll('.scroll').forEach(titles);

// ------------------------------------------------------------------ runs
async function drawRuns() {
  let all = []; try { all = await store.list(); } catch (e) { console.error(e); }
  $('edit').hidden = !all.length; $('edit').textContent = 'Edit'; const shut = but => $('runs').querySelectorAll('.show').forEach(e => { if (e !== but) e.classList.remove('show'); });
  $('edit').onclick = () => { const on = $('edit').textContent === 'Edit'; $('edit').textContent = on ? 'Done' : 'Edit'; $('runs').querySelectorAll('.run').forEach(e => e.classList.toggle('show', on)); };
  $('runs').replaceChildren(all.length ? h('div.group', {}, all.map(r => {
    const s = r.conf.simulation, cov = r.result.coverage, when = new Date(r.id).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
    const what = cov ? `coverage, median ${fmt(cov.median_dbm)} dBm` : `${r.result.links.length} ${r.result.links.length === 1 ? 'receiver' : 'receivers'}, ${MODELS.find(m => m[0] === s.model)[1]}`;
    const row = h('button.row', { type: 'button', onclick: () => { if (row.skip) { row.skip = false; return; } if (box.classList.contains('show')) return shut(); openRun(r); } }, r.pic ? h('img', { src: r.pic, alt: '' }) : h('span.ph'), h('span.t', {}, h('b', {}, r.place), h('small', {}, `${fmt(s.fc / 1e9)} GHz, ${what}`), h('small', {}, when)), icon('next', '.go-i'));
    const box = h('div.run', {}, h('button.del', { type: 'button', 'aria-label': `Delete the run from ${when}`, onclick: async () => { host.tap(); await store.remove(r.id); drawRuns(); } }, 'Delete'), row);
    let x0 = null, dx = 0;                       // swipe left for Delete
    row.addEventListener('pointerdown', e => { x0 = e.clientX; dx = 0; row.skip = false; shut(box); });
    row.addEventListener('pointermove', e => { if (x0 == null) return; dx = e.clientX - x0; if (Math.abs(dx) > 10) row.skip = true; if (dx < -36) box.classList.add('show'); else if (dx > 36) box.classList.remove('show'); });
    ['pointerup', 'pointercancel'].forEach(n => row.addEventListener(n, () => { x0 = null; }));
    return box;
  })) : h('div.empty', {}, icon('runs'), h('b', {}, 'No runs yet'), 'Press Run on the map and it shows up here.'));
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
    osm = r.osm; form(r.conf); cm.rx = r.rx; if (r.conf.scene) m.name = r.place; view('map'); applyMap(m, true); last = r.result; showResult();
  } catch (e) { toast(e.message); }
}
$('open').onclick = () => { if (busy) return toast('Stop the run first'); $('file').click(); };
$('file').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    const b = new Uint8Array(await f.arrayBuffer()); let s = ''; b.forEach(c => { s += String.fromCharCode(c); });
    const r = await engine.call('open_file', { name: f.name, data: btoa(s) }), c = r.setup;
    const m = c.scene ? await engine.call('load_scene', { scene: c.scene, osm_text: r.osm }) : await engine.call('load_builtin', { key: 'city' });
    osm = r.osm; form(c); view('map'); applyMap(m, true); extra = { raytrace: c.raytrace, receivers: c.receivers.grid ? c.receivers : null }; label(); hint();
    if (c.transmitters.length > 1) toast('The phone shows the first antenna of this setup');
  } catch (err) { console.error(err); toast('Could not open this file: ' + err.message); }
};

// ------------------------------------------------------------------ about and navigation
function about() {
  const i = engine.state.info, web = !host.native() && !matchMedia('(display-mode: standalone)').matches && !navigator.standalone;
  $('about').replaceChildren(h('div.me', {}, h('img', { src: 'icons/icon-192.png', alt: '' }), h('div', {}, h('b', {}, 'Propagon'), h('small', {}, '6G channel simulator'), h('small', {}, i ? `Version ${i.version}, NumPy ${i.numpy}` : 'Starting the simulator…'))),
    ...(web ? group(null, IOS ? 'In Safari, tap Share, then Add to Home Screen. Propagon then opens full screen like any other app.' : 'In the browser menu, tap Add to Home screen. Propagon then opens full screen like any other app.', h('div.row.ic', {}, icon('info', '.ico', '#0071eb'), h('div.t', {}, 'Use it as an app'))) : []),
    ...group('Learn', null, link('book', '#ff9500', 'Documentation', null, { href: 'https://propagon.github.io/docs/' }), link('code', '#1c1c1e', 'Source code', null, { href: 'https://github.com/propagon/propagon' }), link('bug', '#34a853', 'Report a problem', null, { href: 'https://github.com/propagon/propagon/issues' })),
    ...group('Privacy', 'Your runs stay on this device. Your location is used only when you ask for it, to download the buildings around you from OpenStreetMap or to find the satellites above you.', h('div.row.ic', {}, icon('lock', '.ico', '#0071eb'), h('div.t', {}, 'Everything is computed on this phone'))),
    h('p.pw', {}, h('img', { src: 'icons/juliaspace.png', alt: '' }), 'Powered by JuliaSpace LLC'),
    h('p.note', { style: 'text-align:center' }, 'Buildings © OpenStreetMap contributors and Overture Maps Foundation (ODbL). Python by Pyodide (MPL 2.0), NumPy (BSD), icons by Ionicons (MIT) and Material Symbols (Apache 2.0). Propagon is licensed under Apache 2.0.'));
}
function view(v) {
  document.querySelectorAll('.view').forEach(e => e.classList.toggle('on', e.id === 'v-' + v));
  document.querySelectorAll('nav button').forEach(b => (b.dataset.v === v ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current')));
  if (v === 'about') about(); if (v === 'runs') drawRuns(); if (v === 'lab') paintMinis(); view.now = v;
}
document.querySelectorAll('nav button').forEach(b => { b.onclick = () => { const v = b.dataset.v; host.tick(); if (v === view.now && !(v === 'lab' && labClose())) document.querySelector(`#v-${v} .scroll`)?.scrollTo({ top: 0, behavior: 'smooth' }); view(v); }; });
document.querySelectorAll('[data-mode]').forEach(b => { b.onclick = () => { if (busy || S.mode === b.dataset.mode) return; S.mode = b.dataset.mode; host.tick(); changed(); }; });
$('place').onclick = places; $('set').onclick = () => (busy ? toast('Stop the run first') : settings()); $('run').onclick = () => run(); $('fit').onclick = () => cm.fit();
$('tilt').onclick = () => { cm.flat = !cm.flat; host.tick(); tiltLabel(); cm.fit(); };
host.onBack(() => closeSheet() || (view.now === 'lab' && labClose()) || (view.now !== 'map' && (view('map'), true)));
onTheme(() => { cm.setCoverage(cm.cov); cm.setRays(cm.rays); if (last) showResult(); paintMinis(); page?.again?.(); });
addEventListener('resize', () => detent(at));

labList(); builtin('city'); view('map');
let fresh = true;
engine.onState(s => {
  if (!busy) hint(); label(); if (view.now === 'about') about();
  if (s.phase !== 'ready' || !fresh) return; fresh = false;
  try { if (!localStorage.getItem('propagon-seen')) { localStorage.setItem('propagon-seen', '1'); run(false); } } catch { /* private window: no first run */ }   // the very first start shows a result by itself
});
engine.start();
new ResizeObserver(inset).observe($('panel'));
if (document.querySelector('link[rel=manifest]') && 'serviceWorker' in navigator) {
  const old = navigator.serviceWorker.controller; let told = false;
  navigator.serviceWorker.addEventListener('controllerchange', () => { if (!old || told) return; told = true; if (!busy && !cm.touched && performance.now() < 40000) location.reload(); else toast('Propagon was updated. Close and open it to see the new version.'); });
  navigator.serviceWorker.register('sw.js').catch(console.error);
}
