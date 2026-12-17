// Propagon web app: point-and-click setups, run in the browser, download setup and results.
const { lineChart, heatmap } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);
const SVGNS = 'http://www.w3.org/2000/svg';
const DEFAULTS = {
  city: { tx: [40, -40], rx: [[40, 80], [0, -40], [-40, 40], [80, 40]] },
  chicago: { tx: [12, -20], rx: [[40, 60], [60, 40], [40, -60], [-60, 40]] },
};
let scene = null, tx = [40, -40], rx = DEFAULTS.city.rx.map(p => p.slice()), last = null, sceneKey = null;

function status(msg) { document.querySelectorAll('[data-runtime-status]').forEach(e => e.textContent = msg); }

function setup() {
  const model = $('ap-model').value;
  const s = { simulation: { model, scenario: $('ap-scen').value, fc: num('ap-fc') * 1e9, bandwidth: num('ap-bw') * 1e6, seed: num('ap-seed') } };
  if (model !== '3gpp' && model !== 'tcsl') {
    s.scene = scene ? scene.scene : {};
    s.raytrace = { max_depth: num('ap-depth'), diffraction: $('ap-diff').value === '1' };
  }
  s.transmitters = [{ position: [tx[0], tx[1], num('ap-htx')] }];
  if (model === 'coverage') {
    const e = scene.extent;
    s.receivers = { grid: { x: [e[0], e[1], 25], y: [e[2], e[3], 25], z: 1.5 } };
  } else {
    s.receivers = { positions: rx.map(p => [p[0], p[1], 1.5]) };
  }
  s.output = { formats: ['json', 'csv', 'ns3-qd'] };
  return s;
}

async function call(fn, kw) { return pgCall(fn, kw); }

async function loadScene() {
  const key = $('ap-map').value;
  if (sceneKey === key && scene) return;
  status('Loading the map…');
  scene = await call('app_scene', { scene: key });
  if (sceneKey !== null && sceneKey !== key) { tx = DEFAULTS[key].tx.slice(); rx = DEFAULTS[key].rx.map(p => p.slice()); }
  sceneKey = key;
  drawMap();
}

function drawMap() {
  const host = $('ap-map-view');
  host.innerHTML = '';
  if (!scene) { host.textContent = 'Press Run (or change the map) to load the buildings.'; return; }
  const [x0, x1, y0, y1] = scene.extent;
  const W = 560, H = Math.round(W * (y1 - y0) / (x1 - x0));
  const X = v => (v - x0) / (x1 - x0) * W, Y = v => H - (v - y0) / (y1 - y0) * H;
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.width = '100%'; svg.style.cursor = 'crosshair';
  const bg = document.createElementNS(SVGNS, 'rect'); bg.setAttribute('width', W); bg.setAttribute('height', H); bg.setAttribute('fill', '#14181d'); svg.appendChild(bg);
  const hmax = Math.max(...scene.heights, 1);
  scene.polys.forEach(([px, py], i) => {
    const p = document.createElementNS(SVGNS, 'polygon');
    p.setAttribute('points', px.map((v, k) => X(v) + ',' + Y(py[k])).join(' '));
    const g = Math.round(60 + 120 * scene.heights[i] / hmax);
    p.setAttribute('fill', `rgb(${g},${g + 6},${g + 14})`); p.setAttribute('stroke', '#c9ced6'); p.setAttribute('stroke-width', '0.6');
    const t = document.createElementNS(SVGNS, 'title'); t.textContent = scene.heights[i] + ' m'; p.appendChild(t);
    svg.appendChild(p);
  });
  const dot = (x, y, r, fill, stroke, label) => {
    const c = document.createElementNS(SVGNS, 'circle'); c.setAttribute('cx', X(x)); c.setAttribute('cy', Y(y)); c.setAttribute('r', r);
    c.setAttribute('fill', fill); c.setAttribute('stroke', stroke); c.setAttribute('stroke-width', 2); svg.appendChild(c);
    if (label != null) { const t = document.createElementNS(SVGNS, 'text'); t.setAttribute('x', X(x) + 8); t.setAttribute('y', Y(y) - 6); t.setAttribute('fill', '#fff'); t.setAttribute('font-size', 12); t.textContent = label; svg.appendChild(t); }
  };
  if ($('ap-model').value !== 'coverage') rx.forEach((p, i) => dot(p[0], p[1], 6, '#2f7df6', '#fff', 'RX' + (i + 1)));
  dot(tx[0], tx[1], 8, '#fff', '#000', 'TX');
  svg.addEventListener('click', ev => {
    const r = svg.getBoundingClientRect();
    const x = x0 + (ev.clientX - r.left) / r.width * (x1 - x0), y = y0 + (1 - (ev.clientY - r.top) / r.height) * (y1 - y0);
    const p = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
    if ($('ap-place').value === 'tx') tx = p; else rx.push(p);
    drawMap(); showToml();
  });
  host.appendChild(svg);
  if (last && last.coverage) {
    // coverage drawn in the second card
  }
}

async function showToml() {
  try { const r = await call('app_toml', { setup: JSON.stringify(setup()) }); $('ap-toml').textContent = r.toml; }
  catch (e) { $('ap-toml').textContent = 'Setup not valid yet: ' + e.message; }
}

function showLink() {
  if (!last) return;
  const i = parseInt($('ap-link').value || '0');
  const L = last.links[i];
  if (!L) return;
  $('ap-c2-title').textContent = 'Paths of the selected link';
  lineChart($('ap-c2'), { xLabel: 'Excess delay (ns)', yLabel: 'Path gain (dB)', unit: 'dB', series: [{ name: 'paths', x: L.delay, y: L.power, stems: true }] });
}

function showResults(r) {
  last = r;
  const s = r.summary;
  const items = [[s.model, 'model'], [(s.fc / 1e9) + ' GHz', 'carrier'], [s.n_rx, 'receivers'], [r.files.length, 'output files'], [r.ms + ' ms', 'run time'], ['v' + r.version, 'Propagon']];
  if (s.coverage) items.splice(3, 0, [(100 * s.coverage.coverage_rx).toFixed(0) + ' %', 'locations above the threshold'], [s.coverage.median_rx_dbm.toFixed(1) + ' dBm', 'median received power']);
  $('ap-kpi').innerHTML = items.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');
  $('ap-toml').textContent = r.toml;
  const links = s.links || [];
  if (links.length) {
    const keys = Object.keys(links[0]);
    $('ap-table').innerHTML = '<div class="tbl"><table><tr>' + keys.map(k => `<th>${k.replace(/_/g, ' ')}</th>`).join('') + '</tr>' +
      links.map(L => '<tr>' + keys.map(k => `<td>${typeof L[k] === 'number' ? (Number.isInteger(L[k]) ? L[k] : L[k].toFixed(2)) : L[k]}</td>`).join('') + '</tr>').join('') + '</table></div>';
  } else $('ap-table').textContent = 'Coverage runs report the summary above; download the results for the full map.';
  $('ap-link').innerHTML = r.links.map((L, i) => `<option value="${i}">TX${L.tx + 1} → RX${L.rx + 1}</option>`).join('');
  if (r.coverage) {
    $('ap-c2-title').textContent = 'Best received power (dBm)';
    heatmap($('ap-c2'), { z: r.coverage.z, x: r.coverage.x, y: r.coverage.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dBm', polys: scene.polys, nullLabel: 'no path', points: { x: [tx[0]], y: [tx[1]], name: 'transmitter' } });
  } else showLink();
  $('ap-dl-res').disabled = false;
}

function download(name, data, type) {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function button(id, fn) {
  const b = $(id);
  b.addEventListener('click', async () => {
    const label = b.textContent; b.textContent = 'Working…'; b.disabled = true;
    try { await new Promise(r => setTimeout(r, 30)); await fn(); }
    catch (e) { console.error(e); status('Error: ' + e.message); }
    finally { b.textContent = label; b.disabled = id === 'ap-dl-res' ? !last : false; }
  });
}

button('ap-run', async () => {
  await loadScene();
  const r = await call('app_run', { setup: JSON.stringify(setup()) });
  showResults(r);
});
button('ap-dl-setup', async () => {
  if (!scene) await loadScene();
  const r = await call('app_toml', { setup: JSON.stringify(setup()) });
  download('setup.toml', r.toml, 'text/plain');
});
button('ap-dl-res', async () => {
  const bin = atob(last.zip); const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  download('propagon-results.zip', new Blob([u8], { type: 'application/zip' }));
});
$('ap-clear').addEventListener('click', () => { rx = []; drawMap(); });
$('ap-link').addEventListener('change', showLink);
$('ap-map').addEventListener('change', async () => { await loadScene(); showToml(); });
$('ap-model').addEventListener('change', () => { drawMap(); if (scene) showToml(); });
$('ap-load').addEventListener('change', async ev => {
  const f = ev.target.files[0]; if (!f) return;
  try {
    const r = await call('app_parse', { text: await f.text(), name: f.name });
    const c = r.setup, s = c.simulation;
    $('ap-model').value = s.model; $('ap-scen').value = s.scenario; $('ap-fc').value = s.fc / 1e9; $('ap-bw').value = s.bandwidth / 1e6; $('ap-seed').value = s.seed;
    if (c.raytrace) { if (c.raytrace.max_depth != null) $('ap-depth').value = c.raytrace.max_depth; if (c.raytrace.diffraction != null) $('ap-diff').value = c.raytrace.diffraction ? '1' : '0'; }
    if (c.scene && c.scene.geojson) $('ap-map').value = 'chicago'; else if (c.scene) $('ap-map').value = 'city';
    await loadScene();
    tx = c.transmitters[0].position.slice(0, 2); $('ap-htx').value = c.transmitters[0].position[2];
    if (c.receivers.positions) rx = c.receivers.positions.map(p => p.slice(0, 2));
    drawMap(); showToml(); status('Loaded ' + f.name + '. Press Run.');
  } catch (e) { status('Could not read the setup: ' + e.message); }
});
drawMap();
window.__app = { setup, loadScene };
