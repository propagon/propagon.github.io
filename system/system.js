// Propagon System page: wires the demo controls to py/system_demos.py.
const { lineChart, heatmap } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);
let sysReady = null;
async function sysCall(fn, kwargs) {
  const py = await window.propagonRuntime();
  if (!sysReady) sysReady = py.runPython('import system_demos, propagon.system as _s; _s.__version__');
  py.globals.set('_kw', py.toPy(kwargs));
  return JSON.parse(py.runPython(`import json; json.dumps(system_demos.${fn}(**_kw))`));
}
function runner(btnId, fn) {
  const b = $(btnId);
  b.addEventListener('click', async () => {
    const label = b.textContent; b.textContent = 'Running…'; b.disabled = true;
    try { await new Promise(r => setTimeout(r, 30)); await fn(); }
    catch (e) { console.error(e); document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Error: ' + e.message); }
    finally { b.textContent = label; b.disabled = false; }
  });
}
const kpi = (id, items) => $(id).innerHTML = items.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');

runner('sy-run', async () => {
  const r = await sysCall('layout', { preset: $('sy-preset').value, fc_ghz: num('sy-fc'), ues_per_cell: num('sy-n'),
    bias_db: num('sy-bias'), seed: num('sy-seed'), shadowing: $('sy-sf').value === 'on' });
  const s = r.summary;
  const layers = Object.entries(s.layers).map(([k, v]) => `${k} ${(100 * v.share).toFixed(0)} %`).join(', ');
  kpi('sy-kpi', [[r.n_cells, 'cells'], [r.n_ues, 'users'], [s.coupling_loss_db.p50 + ' dB', 'median coupling loss'],
    [s.geometry_db.p50 + ' dB', 'median geometry'], [s.sinr_db.p5 + ' / ' + s.sinr_db.p50 + ' dB', '5 % / median SINR'],
    [layers, 'users per layer'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const L = r.layout, ser = [];
  if (L.ue_in.x.length) ser.push({ name: 'Indoor users', x: L.ue_in.x, y: L.ue_in.y, scatter: true, color: '#9aa3ae' });
  if (L.ue_out.x.length) ser.push({ name: 'Outdoor users', x: L.ue_out.x, y: L.ue_out.y, scatter: true, color: '#e76624' });
  if (L.ue_micro.x.length) ser.push({ name: 'Users on micro cells', x: L.ue_micro.x, y: L.ue_micro.y, scatter: true, color: '#0aac23' });
  const sc = { macro: '#ffffff', indoor: '#ffffff', micro: '#3d8bfd' };
  for (const [k, v] of Object.entries(L.sites)) ser.push({ name: k + ' sites', x: v.x, y: v.y, markers: true, scatter: false, color: sc[k] || '#fff', noLine: true });
  // draw sites as markers only: break their polyline with NaNs
  ser.forEach(q => { if (q.noLine) { const xs = [], ys = []; q.x.forEach((x, i) => { xs.push(x, x); ys.push(q.y[i], NaN); }); q.x = xs; q.y = ys; } });
  lineChart($('sy-c1'), { xLabel: 'x (m)', yLabel: 'y (m)', unit: 'm', xRange: [-L.half, L.half], yRange: [-L.half, L.half], series: ser });
  heatmap($('sy-c2'), { z: r.map.z, x: r.map.x, y: r.map.y, xLabel: 'x (m)', yLabel: 'y (m)', unit: 'dB', polys: r.map.polys,
    points: { x: r.map_sites.x, y: r.map_sites.y, name: 'Sites' } });
  const c3 = [{ name: 'Propagon', x: r.cl.x, y: r.cl.y }];
  if (r.ref_cl) c3.push({ name: '3GPP average', x: r.ref_cl.x, y: r.ref_cl.y, dash: true, color: '#e76624' });
  lineChart($('sy-c3'), { xLabel: 'Coupling loss (dB)', yLabel: 'CDF', yRange: [0, 1], series: c3 });
  const c4 = [{ name: 'Geometry', x: r.geo.x, y: r.geo.y }];
  if (r.ref_geo) c4.push({ name: 'Geometry, 3GPP average', x: r.ref_geo.x, y: r.ref_geo.y, dash: true, color: '#e76624' });
  if (r.per_layer.length > 1) r.per_layer.forEach(p => c4.push({ name: 'SINR, ' + p.name, x: p.x, y: p.y }));
  else c4.push({ name: 'SINR (with noise)', x: r.sinr.x, y: r.sinr.y });
  lineChart($('sy-c4'), { xLabel: 'dB', yLabel: 'CDF', yRange: [0, 1], series: c4 });
  $('sy-src').textContent = 'Source: ' + r.source + '. Propagon ' + r.version + ', Propagon System ' + r.system_version + '.';
});
