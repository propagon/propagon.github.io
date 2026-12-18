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

runner('su-run', async () => {
  const r = await sysCall('users_traffic', { scenario: $('su-scen').value, fc_ghz: num('su-fc'), ues_per_cell: num('su-n'),
    traffic: $('su-tr').value, speed_kmh: num('su-v'), seed: num('su-seed') });
  const sgn = v => (v > 0 ? '+' : '') + v;
  const T = r.traffic, F = r.fading;
  kpi('su-kpi', [[r.n_ues, 'users'], [r.err.sir == null ? 'n/a' : sgn(r.err.sir) + ' dB', 'median SIR vs 3GPP'],
    [r.err.cl == null ? 'n/a' : sgn(r.err.cl) + ' dB', 'median coupling loss vs 3GPP'],
    [F.doppler_hz + ' Hz', 'max Doppler shift'], [T.per_cell_mbps + ' Mbps', 'offered load per cell'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const c1 = [{ name: 'Propagon', x: r.sir.x, y: r.sir.y }];
  if (r.ref_sir) c1.push({ name: '3GPP average', x: r.ref_sir.x, y: r.ref_sir.y, dash: true, color: '#e76624' });
  lineChart($('su-c1'), { xLabel: 'SIR (dB)', yLabel: 'CDF', yRange: [0, 1], series: c1 });
  const c2 = [{ name: 'Propagon', x: r.cl.x, y: r.cl.y }];
  if (r.ref_cl) c2.push({ name: '3GPP average', x: r.ref_cl.x, y: r.ref_cl.y, dash: true, color: '#e76624' });
  lineChart($('su-c2'), { xLabel: 'Coupling loss (dB)', yLabel: 'CDF', yRange: [0, 1], series: c2 });
  $('su-fad-t').textContent = `User ${F.user}, one antenna pair: gain over frequency and time (${F.speed} km/h, ${F.los ? 'LOS' : 'NLOS'}, delay spread ${F.ds_ns} ns)`;
  heatmap($('su-c3'), { z: F.z, x: F.x, y: F.y, xLabel: 'Frequency offset (MHz)', yLabel: 'Time (ms)', unit: 'dB', floor: 25 });
  lineChart($('su-c4'), { xLabel: 'Time (ms)', yLabel: 'User', unit: '', xRange: [0, T.duration_ms], yRange: [-0.5, T.n_show - 0.5],
    series: [{ name: T.name, x: T.t, y: T.ue, scatter: true, color: '#3d8bfd' }] });
  $('su-src').textContent = `${T.name}: ${T.summary.packets} packets for ${r.n_ues} users in ${T.duration_ms / 1000} s, mean ${(T.summary.mean_bytes / 1e3).toFixed(1)} kB. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// ---- module 3: scheduling ----
let scPrev = null;
const scSync = () => {                      // XR video is a downlink flow
  const ul = $('sc-dir').value === 'UL';
  [...$('sc-tr').options].forEach(o => { if (o.value === 'cg' || o.value === 'vr') o.disabled = ul; });
  if (ul && ['cg', 'vr'].includes($('sc-tr').value)) $('sc-tr').value = 'full';
};
$('sc-dir').addEventListener('change', scSync);
scSync();
$('sc-tr').addEventListener('change', () => {   // 0.5 MB files take tens of ms each: give FTP a longer run
  if ($('sc-tr').value === 'ftp3' && num('sc-slots') < 1000) $('sc-slots').value = 1000;
});
runner('sc-run', async () => {
  const r = await sysCall('scheduling', { direction: $('sc-dir').value, scheduler: $('sc-sch').value, traffic: $('sc-tr').value,
    ues_per_cell: num('sc-n'), slots: num('sc-slots'), bandwidth_mhz: num('sc-bw'), seed: num('sc-seed') });
  const s = r.summary, D = r.delay;
  const items = [[s.cell_throughput_mbps.toFixed(1) + ' Mbps', `per cell, ${r.se} b/s/Hz`]];
  if (!D) items.push([s.user_throughput_mbps.p5.toFixed(2) + ' Mbps', '5 % user throughput']);
  else if (D.kind === 'xr') items.push([D.within + ' %', `packets within ${D.pdb_ms} ms`]);
  else items.push([D.delivered + ' of ' + D.n, 'files completed']);
  if (r.offered_mbps != null) items.push([r.offered_mbps + ' Mbps', 'offered per cell']);
  items.push([(100 * s.initial_bler).toFixed(1) + ' %', 'initial BLER (target 10 %)'], [s.mean_mcs.toFixed(1), 'mean MCS'],
    [(100 * s.rbg_use).toFixed(0) + ' %', 'RBGs used'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']);
  kpi('sc-kpi', items);
  // 1: user throughput, packet delay or file transfer time, with the previous run of the same kind
  const kind = D ? D.kind : 'tp';
  const cur = kind === 'tp' ? r.tp : { x: D.x, y: D.y };
  const label = `${r.direction} ${r.scheduler}, ${r.traffic}, ${r.bandwidth_mhz} MHz, ${r.n_ues / r.n_cells} UEs/cell`;
  const c1 = [{ name: 'This run', x: cur.x, y: cur.y }];
  const prev = scPrev && scPrev.kind === kind && scPrev.label !== label ? scPrev : null;
  if (prev) c1.push({ name: 'Previous run', x: prev.x, y: prev.y, dash: true, color: '#e76624' });
  if (kind === 'xr') c1.push({ name: `Budget ${D.pdb_ms} ms`, x: [D.pdb_ms, D.pdb_ms], y: [0, 1], dash: true, color: '#9aa3ae' });
  const xl = { tp: 'User throughput (Mbps)', xr: 'Packet delay (ms)', file: 'File transfer time (ms)' }[kind];
  $('sc-t1').textContent = { tp: 'User throughput (CDF)', xr: 'Packet delay (CDF; undelivered packets keep it below 1)', file: 'File transfer time (CDF; unfinished files keep it below 1)' }[kind];
  lineChart($('sc-c1'), { xLabel: xl, yLabel: 'CDF', yRange: [0, 1], series: c1 });
  scPrev = { kind, label, x: cur.x, y: cur.y };
  // 2: link adaptation
  lineChart($('sc-c2'), { xLabel: 'Effective SINR of the first transmission (dB)', yLabel: 'MCS index', series: [
    { name: 'First try', x: r.tb.ok.x, y: r.tb.ok.y, scatter: true, color: '#3d8bfd' },
    { name: 'Retransmitted', x: r.tb.retx.x, y: r.tb.retx.y, scatter: true, color: '#e76624' },
    { name: '10 % BLER', x: r.thr.x, y: r.thr.y, color: '#ffffff' }] });
  // 3: throughput over time
  const c3 = [{ name: 'Delivered', x: r.time.x, y: r.time.y }];
  if (r.offered_mbps != null) c3.push({ name: 'Offered', x: [r.time.x[0], r.time.x[r.time.x.length - 1]], y: [r.offered_mbps, r.offered_mbps], dash: true, color: '#e76624' });
  const top = Math.max(...r.time.y, r.offered_mbps || 0) * 1.1 || 1;
  lineChart($('sc-c3'), { xLabel: 'Time (ms)', yLabel: 'Mbps per cell (5 ms average)', unit: 'Mbps', yRange: [0, top], series: c3 });
  // 4: resource grid
  const G = r.grid;
  $('sc-t4').textContent = `Resource grid of cell ${G.cell} (${G.users} users): colour = user, grey = idle`;
  heatmap($('sc-c4'), { z: G.z, x: G.x, y: G.y, xLabel: 'Time (ms)', yLabel: 'Resource block group', unit: '', floor: Math.max(G.users, 1), nullLabel: 'idle' });
  $('sc-src').textContent = `${r.n_cells} cells (7 sites with wrap-around), ${r.n_ues} users, ${r.n_prb} PRBs in ${r.n_rbg} RBGs of ${r.rbg}, ${r.n_slots} slots of ${r.slot_ms} ms. ` +
    (prev ? `Dashed in the first chart: previous run (${prev.label}). ` : '') +
    `Link adaptation chart: blue blocks were decoded at the first transmission, orange ones needed a retransmission; the white staircase is each MCS's 10 % BLER threshold over ${r.thr.n_prb} PRBs. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});
