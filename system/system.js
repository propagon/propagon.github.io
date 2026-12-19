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

// ---- module 4: KPIs ----
const KP_N = { se: 6, 'xr-cg30': 4, 'xr-cg': 8, 'xr-vr': 2 };     // a sensible default load per evaluation
const KP_TR = {   // TR 38.838 V17.0.0 Clause 7.3.1.1.3: FR1 urban macro downlink, 100 MHz, SU-MIMO, 64 TxRU base stations
  'xr-cg30': 'a mean of 8.36 UEs per cell (5.4 to 10.33 across companies)',
  'xr-cg': '17.5 to 32.9 UEs per cell across companies',
  'xr-vr': 'a mean of 6.26 UEs per cell (4.4 to 8 across companies)' };
let kpMode = $('kp-mode').value, kpPrev = null;
const kpSync = user => {
  const m = $('kp-mode').value, xr = m !== 'se';
  [...$('kp-dir').options].forEach(o => { if (o.value === 'UL') o.disabled = xr; });   // the XR streams are downlink
  if (xr) $('kp-dir').value = 'DL';
  $('kp-nl').textContent = xr ? 'UEs per cell (middle load)' : 'UEs per cell';
  if (user && m !== kpMode) $('kp-n').value = KP_N[m];
  kpMode = m;
};
$('kp-mode').addEventListener('change', () => kpSync(true));
kpSync(false);
const pct = v => v == null ? 'n/a' : (100 * v).toFixed(1) + ' %';
runner('kp-run', async () => {
  const mode = $('kp-mode').value;
  const r = await sysCall('kpi_demo', { mode, direction: $('kp-dir').value, ues_per_cell: num('kp-n'),
    slots: num('kp-slots'), seed: num('kp-seed') });
  const grey = '#9aa3ae';
  if (r.mode === 'se') {
    const s = r.summary, I = r.imt;
    kpi('kp-kpi', [[s.se_avg.toFixed(2), `bit/s/Hz/TRxP average spectral efficiency (IMT-2020 Dense Urban: ${I.se_avg.requirement})`],
      [s.se_user_p5.toFixed(3), `bit/s/Hz 5th percentile user spectral efficiency (requirement ${I.se_user_p5.requirement})`],
      [s.user_experienced_rate_mbps.toFixed(2) + ' Mbps', `user experienced data rate on ${r.bandwidth_mhz} MHz`],
      [s.cell_throughput_mbps.toFixed(1) + ' Mbps', 'served cell throughput'],
      [pct(s.initial_bler), 'initial BLER'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
    const req = I.se_user_p5.requirement, label = `${r.direction}, ${r.ues_per_cell} UEs/cell, ${r.n_slots} slots, seed ${num('kp-seed')}`;
    $('kp-t1').textContent = `User spectral efficiency (CDF) and the IMT-2020 Dense Urban 5th percentile requirement (${r.direction})`;
    const c1 = [{ name: 'This run', x: r.norm.x, y: r.norm.y }];
    const prev = kpPrev && kpPrev.label !== label ? kpPrev : null;
    if (prev) c1.push({ name: 'Previous run', x: prev.x, y: prev.y, dash: true, color: '#e76624' });
    c1.push({ name: 'Requirement', x: [req, req], y: [0, 1], dash: true, color: grey });
    c1.push({ name: '5 % of users', x: [0, Math.max(...r.norm.x, req)], y: [0.05, 0.05], dash: true, color: '#5c6670' });
    lineChart($('kp-c1'), { xLabel: 'User spectral efficiency (bit/s/Hz)', yLabel: 'CDF', yRange: [0, 1], xRange: [0, Math.max(...r.norm.x, req)], series: c1 });
    kpPrev = { label, x: r.norm.x, y: r.norm.y };
    $('kp-t2').textContent = 'User throughput (CDF)';
    lineChart($('kp-c2'), { xLabel: 'User throughput (Mbps)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'This run', x: r.tp.x, y: r.tp.y }] });
    $('kp-t3').textContent = 'Effective SINR of the transmissions (CDF)';
    lineChart($('kp-c3'), { xLabel: 'Effective SINR (dB)', yLabel: 'CDF', yRange: [0, 1], series: [{ name: 'All transport blocks', x: r.sinr.x, y: r.sinr.y }] });
    $('kp-t4').textContent = 'Users: median SINR against spectral efficiency';
    const p5 = s.se_user_p5, xs = r.scatter.x;
    lineChart($('kp-c4'), { xLabel: 'Median effective SINR of the user (dB)', yLabel: 'User spectral efficiency (bit/s/Hz)', series: [
      { name: 'Users', x: xs, y: r.scatter.y, scatter: true, color: '#3d8bfd' },
      { name: '5th percentile', x: [Math.min(...xs), Math.max(...xs)], y: [p5, p5], dash: true, color: '#e76624' }] });
    $('kp-src').textContent = `${r.n_cells} cells (7 sites with wrap-around, 3.5 GHz, BS antenna configuration 1), ${r.n_ues} users, full buffer, ${r.n_slots} slots of 0.5 ms, proportional fair. ` +
      `The IMT-2020 numbers are the minimum requirements of Report ITU-R M.2410-0 for the Dense Urban eMBB test environment (${I.se_avg.requirement} bit/s/Hz/TRxP average, ${req} bit/s/Hz 5th percentile in the ${r.direction === 'DL' ? 'downlink' : 'uplink'}). ` +
      (prev ? `Dashed in the first chart: previous run (${prev.label}). ` : '') + `Propagon ${r.version}, Propagon System ${r.system_version}.`;
    return;
  }
  const R = r.rows, mid = R[Math.floor(R.length / 2)], L = r.loads;
  const cap = r.capacity == null ? `below ${L[0]}` : r.capacity_is_bound ? `${L[L.length - 1]} or more` : r.capacity.toFixed(1);
  kpi('kp-kpi', [[cap, 'UEs per cell: XR capacity (90 % satisfied)'], ...R.map(w => [pct(w.satisfied), `UEs satisfied at ${w.load} per cell`]),
    [pct(mid.within), `frames within ${r.pdb_ms} ms at ${mid.load} UEs per cell`], [pct(mid.ru), `PRBs used at ${mid.load} UEs per cell`],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const xr = [0, L[L.length - 1] + 1];
  $('kp-t1').textContent = 'Satisfied UEs against load (TR 38.838 capacity)';
  const c1 = [{ name: 'Satisfied UEs', x: L, y: R.map(w => 100 * w.satisfied), markers: true },
    { name: '90 % target', x: xr, y: [90, 90], dash: true, color: grey }];
  if (r.capacity != null && !r.capacity_is_bound) c1.push({ name: 'Capacity', x: [r.capacity, r.capacity], y: [0, 90], dash: true, color: '#e76624' });
  lineChart($('kp-c1'), { xLabel: 'UEs per cell', yLabel: 'Satisfied UEs (%)', unit: '%', xRange: xr, yRange: [0, 100], series: c1 });
  $('kp-t2').textContent = 'Every UE: frames on time against its SINR (satisfied above 99 %)';
  const c2 = R.map(w => ({ name: `${w.load} UEs/cell`, x: w.ue.x, y: w.ue.y, scatter: true }));
  const sx = R.flatMap(w => w.ue.x);
  c2.push({ name: '99 %', x: [Math.min(...sx), Math.max(...sx)], y: [99, 99], dash: true, color: grey });
  lineChart($('kp-c2'), { xLabel: 'Median effective SINR of the UE (dB)', yLabel: 'Frames on time (%)', unit: '%', yRange: [0, 100], series: c2 });
  $('kp-t3').textContent = 'Frame delay (CDF; frames that missed the budget keep it below 1)';
  const c3 = R.map(w => ({ name: `${w.load} UEs/cell`, x: w.delay.x, y: w.delay.y }));
  c3.push({ name: `Budget ${r.pdb_ms} ms`, x: [r.pdb_ms, r.pdb_ms], y: [0, 1], dash: true, color: grey });
  lineChart($('kp-c3'), { xLabel: 'Frame delay (ms)', yLabel: 'CDF', yRange: [0, 1], xRange: [0, r.pdb_ms * 1.1], series: c3 });
  $('kp-t4').textContent = 'Load: PRBs used and frames on time (within the delay budget)';
  lineChart($('kp-c4'), { xLabel: 'UEs per cell', yLabel: 'Share (%)', unit: '%', xRange: xr, yRange: [0, 100], series: [
    { name: 'PRBs used', x: L, y: R.map(w => 100 * w.ru), markers: true },
    { name: 'Frames on time', x: L, y: R.map(w => 100 * w.within), markers: true, color: '#00a888' }] });
  $('kp-src').textContent = `${r.stream}, delay budget ${r.pdb_ms} ms, downlink on ${r.bandwidth_mhz} MHz: ${r.n_cells} cells (7 sites with wrap-around, 3.5 GHz, 4 antenna ports, one layer per user), ` +
    `${L.join(', ')} UEs per cell, ${r.n_slots} slots of 0.5 ms; ${R.map(w => w.judged).join(', ')} frames judged. ` +
    (R.some(w => w.ue.unserved) ? `UEs never scheduled (beyond the reach of MCS 0 with four transmissions) are missing from the second chart: ${R.map(w => w.ue.unserved).join(', ')}. ` : '') +
    `For this stream TR 38.838 reports ${KP_TR[mode]} in urban macro with 64-transceiver massive-MIMO base stations; this network has 4 antenna ports. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// ---- module 5: calibration against the 3GPP IMT-2020 self-evaluation ----
const cbSync = user => {
  const v = $('cb-env').value;
  $('cb-sites').disabled = v.startsWith('InH');
  if (user) $('cb-n').value = v === 'InH-A-12' ? 10 : 4;   // the small indoor layout is fast: more users
};
$('cb-env').addEventListener('change', () => cbSync(true));
cbSync(false);
const cbBand = (lo, hi, y) => ({ x: lo.concat(hi.slice().reverse()), y: y.concat(y.slice().reverse()) });
runner('cb-run', async () => {
  const r = await sysCall('imt2020', { case: $('cb-env').value, ues_per_trxp: num('cb-n'), sites: num('cb-sites'), seed: num('cb-seed') });
  const s = r.summary, cg = s.coupling_gain, g = s.geometry, orange = '#e76624', grey = '#9aa3ae';
  const trxp = Math.round(r.n_ues / r.ues_per_trxp);
  kpi('cb-kpi', [[r.n_ues, `users on ${trxp} TRxPs`],
    [cg.median_db.toFixed(1) + ' dB', `median coupling gain (3GPP average ${cg.ref_median_db.toFixed(1)} dB)`],
    [g.median_db.toFixed(1) + ' dB', `median geometry (3GPP average ${g.ref_median_db.toFixed(1)} dB)`],
    [Math.round(100 * g.within_company_range) + ' %', 'of the geometry percentiles 5 to 95 % inside the company range'],
    [g.max_error_5_95_db.toFixed(2) + ' dB', 'largest geometry difference to the average, 5 to 95 %'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const cdf = (id, m, xl) => {
    const M = r[m], k = [1, 100];   // company curves from 1 to 99 %
    const lo = M.lo.slice(...k), hi = M.hi.slice(...k), q = M.q.slice(...k);
    lineChart($(id), { xLabel: xl, yLabel: 'CDF', yRange: [0, 1],
      areas: [{ name: `${M.companies} companies: lowest to highest`, ...cbBand(lo, hi, q), color: grey }],
      series: [{ name: 'Propagon', x: M.x, y: M.y }, { name: '3GPP average', x: M.mean.slice(...k), y: q, dash: true, color: orange }] });
  };
  cdf('cb-c1', 'coupling_gain', 'Coupling gain, serving TRxP (dB)');
  cdf('cb-c2', 'geometry', 'Geometry, wideband SINR with noise (dB)');
  const pc = r.geometry.q.map(v => Math.round(100 * v)).slice(5, 96);
  const sl = a => a.slice(5, 96);
  lineChart($('cb-c3'), { xLabel: 'Percentile (%)', yLabel: 'Difference (dB)', unit: 'dB', xRange: [5, 95],
    areas: [{ name: 'Geometry: company range', x: pc.concat(pc.slice().reverse()), y: sl(r.geometry.err_lo).concat(sl(r.geometry.err_hi).reverse()), color: grey }],
    series: [{ name: 'Coupling gain', x: pc, y: sl(r.coupling_gain.err), color: '#00a888' }, { name: 'Geometry', x: pc, y: sl(r.geometry.err), color: '#338ced' },
      { name: '3GPP average', x: [5, 95], y: [0, 0], dash: true, color: orange }] });
  if (r.pattern) {
    const P = r.pattern, top = P.gmax + 3, bot = P.gmax - 40;
    $('cb-t4').textContent = `Base station port 0: vertical pattern (${P.gmax} dBi at zenith ${P.peak}°)`;
    lineChart($('cb-c4'), { xLabel: 'Zenith angle (°; 90 = horizon, 180 = straight down)', yLabel: 'Gain (dBi)', unit: 'dBi', xRange: [0, 180], yRange: [bot, top],
      series: [{ name: 'Port 0', x: P.x, y: P.y }, { name: `Peak ${P.peak}°`, x: [P.peak, P.peak], y: [bot, top], dash: true, color: orange }] });
  } else {
    $('cb-t4').textContent = 'Analog beams chosen by the users';
    const b = r.beams.map((_, i) => i + 1);
    lineChart($('cb-c4'), { xLabel: 'Beam (1 to 6: zenith 112.5°, 7 to 12: 157.5°; azimuth −56° to 56° in each row)', yLabel: 'Users', unit: '', xRange: [0.5, b.length + 0.5],
      yRange: [0, Math.max(...r.beams) * 1.1 + 1], series: [{ name: 'Users per beam', x: b, y: r.beams, stems: true }] });
  }
  const p = r.params, inh = r.case.startsWith('InH');
  const sites = inh ? 'fading channels to all sites' : r.n_sites >= 19 ? 'fading channels to all 19 sites (57 TRxPs, wrap-around)' :
    `fading channels to the ${r.n_sites} strongest sites (the others add their line-of-sight gain)`;
  $('cb-src').textContent = `${r.label}: ${r.n_ues} users, ${r.ues_per_trxp} per TRxP, one drop, seed ${num('cb-seed')}, ${sites}. ` +
    `${p.fc_ghz} GHz, ${p.power_dbm} dBm per TRxP${p.isd ? ', ISD ' + p.isd + ' m' : ''}, TR 38.901 ${p.scenario}; BS ${p.bs} elements (${p.element === 'ceiling' ? 'ceiling' : 'sector'} element) in ${p.txru} sub-arrays, ` +
    `${p.tilt == null ? '12 analog beams' : 'electrical tilt ' + p.tilt + '°'}; UE ${p.ue} elements. 3GPP: ${r.geometry.companies} companies (RP-180524, sheet ${p.sheet}). ` +
    `Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// ---- System 2.0, module 1: mobility (handover, radio link failure, NR beams) ----
const mbNaN = a => (a || []).map(v => v == null ? NaN : v);
// markers without connecting lines: break the polyline after every point
const mbDots = (xs, ys) => { const x = [], y = []; xs.forEach((v, i) => { x.push(v, v); y.push(ys[i], NaN); }); return { x, y }; };
// vertical segments (company ranges, event times) in one series
const mbBars = (xs, lo, hi) => { const x = [], y = []; xs.forEach((v, i) => { x.push(v, v, v); y.push(lo[i], hi[i], NaN); }); return { x, y }; };
const mbSync = user => {
  const c = $('mb-scen').value, large = c === 'large-area' || c === 'macro-only';
  $('mb-v').disabled = large; $('mb-set').disabled = large;   // TR 36.839 large area: 30 km/h, set 3
  if (large) { $('mb-v').value = '30'; $('mb-set').value = '3'; }
  if (user) {
    if (c === 'nr') { $('mb-n').value = 4; $('mb-dur').value = 30; $('mb-v').value = '60'; }
    else { $('mb-n').value = 6; $('mb-dur').value = 40; }
  }
};
$('mb-scen').addEventListener('change', () => mbSync(true));
mbSync(false);
runner('mb-run', async () => {
  const c = $('mb-scen').value;
  const r = await sysCall('mobility', { case: c, speed_kmh: num('mb-v'), trace_set: num('mb-set'), n_ues: num('mb-n'),
    duration: num('mb-dur'), seed: num('mb-seed') });
  const S = r.summary, k = r.trace_set - 1, sets = [1, 2, 3, 4, 5];
  const orange = '#e76624', grey = '#9aa3ae', blue = '#338ced';
  const pct = v => v == null || !isFinite(v) ? 'n/a' : v.toFixed(1) + ' %';
  const f3 = v => v == null || !isFinite(v) ? 'n/a' : v.toFixed(3);
  const who = `${r.n_ues} users × ${r.duration} s`;
  const perSet = (id, M, yl, title) => {
    const ymax = Math.max(5, ...mbNaN(M.hi).filter(isFinite), ...mbNaN(M.propagon).filter(isFinite)) * 1.08;
    $(id.replace('-c', '-t')).textContent = title;
    lineChart($(id), { xLabel: 'Parameter set (time-to-trigger and A3 offset fall from set 1 to set 5)', yLabel: yl, unit: '%',
      xRange: [0.7, 5.3], yRange: [0, ymax], series: [
        { name: 'Company range', ...mbBars(sets, mbNaN(M.lo), mbNaN(M.hi)), color: grey },
        { name: '3GPP average', x: sets, y: mbNaN(M.average), dash: true, markers: true, color: orange },
        { name: 'Propagon', x: sets, y: mbNaN(M.propagon), markers: true }] });
  };
  if (c === 'hotspot') {
    kpi('mb-kpi', [[who, `at ${r.speed_kmh} km/h`], [pct(r.hof.propagon[k]), `handover failures, set ${k + 1} (3GPP average ${pct(r.hof.average[k])})`],
      [pct(r.pingpong.propagon[k]), `ping-pongs, set ${k + 1} (3GPP average ${pct(r.pingpong.average[k])})`],
      [r.sets[k].ho, `handovers between macro and pico, set ${k + 1}`],
      [Math.round(100 * r.within) + ' %', 'of the values inside the company range (failures, ping-pongs, link failures)'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
    perSet('mb-c2', r.hof, 'Handover failures (%)', 'Handover failure rate per parameter set');
    perSet('mb-c3', r.pingpong, 'Ping-pongs (%)', 'Ping-pong rate per parameter set');
  } else if (c === 'nr') {
    const N = r.nr;
    kpi('mb-kpi', [[who, `at ${r.speed_kmh} km/h`], [pct(N.hof[k]), `handover failures, set ${k + 1}`], [pct(N.pingpong[k]), `ping-pongs, set ${k + 1}`],
      [N.switches[k].toFixed(2), 'beam switches per user per second'], [f3(N.failures[k]), 'beam failures per user per second'],
      [N.recovered[k] == null ? 'n/a' : N.recovered[k].toFixed(0) + ' %', 'of the beam failures recovered'],
      [f3(N.rlf[k]), `radio link failures per user per second (${N.rlf_ra[k]} after failed recovery, ${N.rlf_t310[k]} by T310)`],
      [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
    $('mb-t2').textContent = 'Handover failures and ping-pongs per parameter set';
    const ymax = Math.max(5, ...mbNaN(N.hof).filter(isFinite), ...mbNaN(N.pingpong).filter(isFinite)) * 1.08;
    lineChart($('mb-c2'), { xLabel: 'Parameter set (time-to-trigger and A3 offset fall from set 1 to set 5)', yLabel: 'Share of handovers (%)', unit: '%',
      xRange: [0.7, 5.3], yRange: [0, ymax], series: [{ name: 'Handover failures', x: sets, y: mbNaN(N.hof), markers: true },
        { name: 'Ping-pongs', x: sets, y: mbNaN(N.pingpong), markers: true, color: '#00a888' }] });
    const B = r.trace.beam, ev = r.trace.events.filter(e => e.kind === 'bf');
    $('mb-t3').textContent = `Traced user: serving SSB beam (set ${k + 1})`;
    const c3 = [{ name: 'Serving beam', x: B.t, y: B.b.map(b => b < 0 ? NaN : b + 1), color: blue }];
    if (ev.length) c3.push({ name: 'Beam failure', ...mbBars(ev.map(e => e.t), ev.map(() => 0.5), ev.map(() => r.beams.n + 0.5)), color: orange });
    lineChart($('mb-c3'), { xLabel: 'Time (s)', yLabel: `Beam (1 to ${r.beams.n}, across the sector)`, unit: '', xRange: [0, r.duration], yRange: [0.5, r.beams.n + 0.5], series: c3 });
  } else {
    const T = r.types, xs = T.names.map((_, i) => i + 1), row = m => r.rows.find(q => q.metric === m) || {};
    const h = row('HOF rate %'), ho = row('HO/UE/s'), st = row('short ToS rate %'), rl = row('RLF/UE/s');
    kpi('mb-kpi', [[who, 'at 30 km/h, set 3'], [pct(h.propagon), `handover failures (3GPP average ${pct(h.average)})`],
      [f3(ho.propagon), `handovers per user per second (3GPP average ${f3(ho.average)})`],
      [pct(st.propagon), `short times of stay, below 1 s (3GPP average ${pct(st.average)})`],
      [rl.propagon == null ? 'n/a' : rl.propagon.toFixed(4), `radio link failures per user per second (3GPP average ${rl.average == null ? 'n/a' : rl.average.toFixed(4)})`],
      [Math.round(100 * r.within) + ' %', 'of the values inside the company range'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
    $('mb-t2').textContent = T.by === 'state' ? 'Handover failure rate: all failures and by handover state' : 'Handover failure rate per handover type';
    const ymax = Math.max(5, ...mbNaN(T.hi).filter(isFinite), ...mbNaN(T.propagon).filter(isFinite)) * 1.08;
    lineChart($('mb-c2'), { xLabel: T.names.map((n, i) => `${i + 1}: ${n}`).join(', '), yLabel: 'Handover failures (%)', unit: '%',
      xRange: [0.4, T.names.length + 0.6], yRange: [0, ymax], series: [
        { name: 'Company range', ...mbBars(xs, mbNaN(T.lo), mbNaN(T.hi)), color: grey },
        { name: '3GPP average', ...mbDots(xs, mbNaN(T.average)), markers: true, color: orange },
        { name: 'Propagon', ...mbDots(xs, mbNaN(T.propagon)), markers: true }] });
    $('mb-t3').textContent = 'Time of stay in a cell (CDF)';
    const c3 = Object.entries(r.tos).map(([lay, v], i) => ({ name: `${lay} cells`, x: v.x, y: v.y, color: i ? '#00a888' : blue }));
    c3.push({ name: 'Short: below 1 s', x: [1, 1], y: [0, 1], dash: true, color: orange });
    lineChart($('mb-c3'), { xLabel: 'Time of stay (s, from handover to handover; capped at 30 s)', yLabel: 'CDF', xRange: [0, 30], yRange: [0, 1], series: c3 });
  }
  // map of the traced user's path
  const M = r.map, T = r.trace;
  if (M && T) {
    const x0 = M.x[0], x1 = M.x[M.x.length - 1], y0 = M.y[0], y1 = M.y[M.y.length - 1];
    const cx = [], cy = [];
    M.cells.x.forEach((x, i) => { const y = M.cells.y[i]; if (x >= x0 && x <= x1 && y >= y0 && y <= y1) { cx.push(x); cy.push(y); } });
    const polys = []; let px = [], py = [];
    T.xy[0].forEach((x, i) => { const y = T.xy[1][i];   // break the path where it wraps around
      if (px.length && Math.hypot(x - px[px.length - 1], y - py[py.length - 1]) > 40) { polys.push([px, py]); px = []; py = []; }
      px.push(x); py.push(y); });
    if (px.length) polys.push([px, py]);
    $('mb-t1').textContent = `Geometry around the traced user's path (${(r.speed_kmh * r.duration / 3.6 / 1000).toFixed(2)} km in ${r.duration} s)`;
    heatmap($('mb-c1'), { x: M.x, y: M.y, z: M.z, polys, polyColor: '#ffffff', polyWidth: 2, points: { x: cx, y: cy, name: 'Cell sites; white line: path' },
      lo: -10, hi: 30, unit: 'dB', xLabel: 'x (m)', yLabel: 'y (m)' });
    // layer-3 trace with the events
    const s = mbNaN(T.serving), nb = mbNaN(T.neighbour), all = s.concat(nb).filter(isFinite);
    const lo = Math.floor(Math.min(...all) - 3), hi = Math.ceil(Math.max(...all) + 3);
    const c4 = [{ name: 'Serving cell', x: T.t, y: s, color: blue }, { name: 'Best neighbour', x: T.t, y: nb, color: grey }];
    const kinds = [['ho', 'Handover', '#0aac23'], ['hof', 'Handover failure', '#e5484d'], ['rlf', 'Radio link failure', '#b42318'],
      ['bf', 'Beam failure', orange], ['bfr', 'Beam recovered', '#a78bfa']];
    for (const [kd, name, color] of kinds) {
      const e = T.events.filter(q => q.kind === kd);
      if (e.length) c4.push({ name, ...mbBars(e.map(q => q.t), e.map(() => lo), e.map(() => hi)), color, dash: true });
    }
    $('mb-t4').textContent = `Traced user (set ${k + 1}): layer-3 ${c === 'nr' ? 'cell quality (best beam)' : 'RSRP'} of the serving cell and the best neighbour`;
    lineChart($('mb-c4'), { xLabel: 'Time (s)', yLabel: c === 'nr' ? 'SS-RSRP, layer 3 (dBm)' : 'RSRP, layer 3 (dBm)', unit: 'dBm',
      xRange: [0, r.duration], yRange: [lo, hi], series: c4 });
  }
  const sv = `Propagon ${r.version}, Propagon System ${r.system_version}.`;
  if (c === 'nr') {
    $('mb-src').textContent = `${r.label}: ${r.n_ues} users for ${r.duration} s at ${r.speed_kmh} km/h, seed ${num('mb-seed')}. TR 38.901 UMa, ISD 500 m, 20 MHz, outdoor users with spatially consistent LOS state and shadowing, ` +
      `EVA fading at 15 kHz on the 5 strongest cells, 2 receive antennas; ${r.beams.n} SSB beams per cell over 120°, beam switch hysteresis ${r.beams.hysteresis_db} dB, SSB samples every 20 ms; the five TR 36.839 parameter sets. ` +
      `No 3GPP reference: these NR numbers are not calibrated. ${sv}`;
  } else if (c === 'hotspot') {
    $('mb-src').textContent = `${r.label}: one pico on the boresight of a macro cell at 250 m, users moving inside a 100 m circle around it at ${r.speed_kmh} km/h, ${r.n_ues} users for ${r.duration} s, seed ${num('mb-seed')}. ` +
      `TR 36.814 path loss and shadowing, ETU fading on the 5 strongest cells, 2 receive antennas; a user that fails starts again, as in TR 36.839. Handovers between macro and pico counted. ` +
      `3GPP: ${r.hof.n} companies (TR 36.839, RAN2 workbook R2-116122). ${sv}`;
  } else {
    $('mb-src').textContent = `${r.label}: 19 sites × 3 macro cells with wrap-around, ISD 500 m${c === 'large-area' ? ', a pico at the middle of every site border' : ''}; ` +
      `${r.n_ues} users on straight lines at 30 km/h for ${r.duration} s, seed ${num('mb-seed')}, parameter set 3. TR 36.814 path loss and shadowing, ETU fading on the 5 strongest cells. ` +
      `3GPP: ${r.types.n} companies (TR 36.839, RAN2 workbook R2-121706). ${sv}`;
  }
});

// ---- System 2.0, module 2: multi-user MIMO and cell-free massive MIMO ----
// IMT-2020 average spectral efficiency from examples/system/07_mimo.py (docs/system-mimo.json of the simulator):
// the companies of TR 37.910 Annex B.4.1 (mean, lowest, highest) and Propagon for three SRS assumptions.
const MU_IMT = {"cases":["InH 32T","DU 32T","DU 64T","Rural A 8T","Rural B 32T","Rural C 8T"],"mean":[11.665,13.066,16.228,6.474,14.303,7.662],"min":[10.72,12.648,15.835,5.072,13.186,6.215],"max":[13.021,13.445,16.62,7.747,15.228,8.487],"none":[12.359,12.86,16.693,7.32,14.434,6.992],"other":[11.124,10.633,14.707,7.064,13.744,6.377],"all":[11.124,10.226,14.447,6.674,13.639,6.25]};
runner('mu-run', async () => {
  const r = await sysCall('mu_mimo', { ports: num('mu-ports'), ues_per_cell: num('mu-n'), csi: $('mu-est').value,
    slots: num('mu-slots'), seed: num('mu-seed') });
  const M = r.mu, S = r.su, blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae', purple = '#a78bfa';
  const gain = S.cell_se > 0 ? Math.round(100 * (M.cell_se / S.cell_se - 1)) : 0;
  kpi('mu-kpi', [[M.cell_se.toFixed(2) + ' bit/s/Hz', `per cell with multi-user MIMO (${gain >= 0 ? '+' : ''}${gain} % over single-user)`],
    [S.cell_se.toFixed(2) + ' bit/s/Hz', 'per cell with single-user MIMO'],
    [M.mean_layers.toFixed(1) + ' / ' + M.mean_users.toFixed(1), 'layers / users per resource block group'],
    [(100 * M.bler).toFixed(0) + ' %', 'first-transmission block errors'],
    [r.csi === 'srs' ? M.srs_nmse_db[1] + ' dB' : 'ideal', 'median SRS channel estimation error'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const xs = M.layers.map((_, i) => i);
  lineChart($('mu-c1'), { xLabel: 'Layers sent on a resource block group', yLabel: 'Share of scheduled RBGs', unit: '', xRange: [-0.5, xs.length - 0.5], yRange: [0, 1],
    series: [{ name: 'Multi-user', x: xs.map(x => x - 0.12), y: M.layers, stems: true, color: blue },
             { name: 'Single-user', x: xs.map(x => x + 0.12), y: S.layers, stems: true, color: orange }] });
  lineChart($('mu-c2'), { xLabel: 'User throughput (Mbps)', yLabel: 'CDF', unit: '', yRange: [0, 1],
    series: [{ name: 'Multi-user', x: M.cdf.x, y: M.cdf.y, color: blue }, { name: 'Single-user', x: S.cdf.x, y: S.cdf.y, color: orange }] });
  const G = r.grid, rb = G.users[0].map((_, i) => i + 1);
  $('mu-t3').textContent = `Cell ${G.cell + 1}: users sharing each resource block group (${G.ues.length} user${G.ues.length === 1 ? '' : 's'} scheduled in ${G.slots.length} downlink slots)`;
  heatmap($('mu-c3'), { x: rb, y: G.slots.map(t => t + 1), z: G.users, lo: 0, hi: Math.max(2, ...G.users.flat()), unit: 'users',
    xLabel: 'Resource block group', yLabel: 'Slot (DDDSU: every 5th slot is uplink)' });
  if (MU_IMT) {
    const R = MU_IMT, k = R.cases.map((_, i) => i + 1);
    lineChart($('mu-c4'), { xLabel: R.cases.map((c, i) => `${i + 1}: ${c}`).join(', '), yLabel: 'Average spectral efficiency (bit/s/Hz per TRxP)', unit: '',
      xRange: [0.4, k.length + 0.6], yRange: [0, Math.max(...R.max) * 1.12], series: [
        { name: 'Company range', ...mbBars(k, R.min, R.max), color: grey },
        { name: '3GPP average', ...mbDots(k, R.mean), markers: true, color: orange },
        { name: 'Propagon, noise-limited SRS', ...mbDots(k.map(x => x - 0.2), R.none), markers: true, color: blue },
        { name: 'Propagon, SRS of other sites', ...mbDots(k.map(x => x + 0.15), R.other), markers: true, color: purple },
        { name: 'Propagon, SRS of every other cell', ...mbDots(k.map(x => x + 0.3), R.all), markers: true, color: green }] });
  }
  $('mu-src').textContent = `${r.n_cells} cells (7 sites with wrap-around, ISD 200 m, 3.5 GHz, 20 MHz TDD DDDSU at 30 kHz, 44 dBm), ${r.ues_per_cell} users per cell, ` +
    `${r.slots} slots, seed ${num('mu-seed')}. BS: ${r.ports} ports (${r.array}); UE: 4 ports (2 dual-polarized elements). ` +
    `${r.csi === 'srs' ? 'SRS every 5 slots with power control, LMMSE estimation and the SRS of all other cells as interference' : 'Ideal channel knowledge'}; ` +
    `regularized zero-forcing, up to ${r.max_layers} layers per RBG, 2 layers per user with multi-user MIMO and 4 alone; the same fading channels for both runs. ` +
    `Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

runner('cf-run', async () => {
  const r = await sysCall('cellfree', { aps: $('cf-aps').value, ues: num('cf-k'), pilots: num('cf-tp'), layout: $('cf-lay').value,
    seed: num('cf-seed') });
  const E = r.se, blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae', purple = '#a78bfa';
  const g = r.p10_gain_percent;
  kpi('cf-kpi', [[r.mean_serving_aps, 'serving APs per user (Algorithm 4.1)'],
    [E['UL centralized P-MMSE'].mean.toFixed(2) + ' bit/s/Hz', 'average uplink SE, centralized P-MMSE'],
    [E['UL distributed LP-MMSE'].p10.toFixed(2) + ' bit/s/Hz', `90 % likely uplink SE, distributed (${g >= 0 ? '+' : ''}${g.toFixed(0)} % over small cells)`],
    [E['UL small cells'].p10.toFixed(2) + ' bit/s/Hz', '90 % likely uplink SE, small cells'],
    [E['DL centralized P-MMSE'].mean.toFixed(2) + ' bit/s/Hz', 'average downlink SE, centralized P-MMSE'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const P = r.map, cols = [blue, orange, green], names = ['weakest user', 'strongest user', 'median user'];
  const ser = [{ name: 'Access points', ...mbDots(P.ap[0], P.ap[1]), markers: true, color: grey },
               { name: 'Users', ...mbDots(P.ue[0], P.ue[1]), markers: true, color: '#ffffff' }];
  P.picked.forEach((k, i) => {
    const x = [], y = [], ux = P.ue[0][k], uy = P.ue[1][k];
    P.links[i].forEach(([ax, ay]) => { x.push(ux, ax, NaN); y.push(uy, ay, NaN); });
    ser.push({ name: `Serving APs of the ${names[i]} (${P.clusters[i].length})`, x, y, color: cols[i] });
  });
  $('cf-t1').textContent = `${r.L} access points with ${r.N} antenna${r.N > 1 ? 's' : ''} and ${r.K} users, ${r.tau_p} pilots`;
  lineChart($('cf-c1'), { xLabel: 'x (m, wrap-around)', yLabel: 'y (m)', unit: 'm', xRange: [-0.05 * P.side, 1.05 * P.side], yRange: [-0.05 * P.side, 1.05 * P.side], series: ser });
  const cdf = (keys, colors) => keys.map((k, i) => ({ name: k.replace(/^(UL|DL) /, ''), x: E[k].cdf.x, y: E[k].cdf.y, color: colors[i] }));
  lineChart($('cf-c2'), { xLabel: 'Uplink spectral efficiency per user (bit/s/Hz)', yLabel: 'CDF', unit: '', yRange: [0, 1], directLabels: false,
    series: cdf(['UL centralized P-MMSE', 'UL distributed LP-MMSE', 'UL distributed MR', 'UL small cells'], [blue, green, purple, orange]) });
  lineChart($('cf-c3'), { xLabel: 'Downlink spectral efficiency per user (bit/s/Hz)', yLabel: 'CDF', unit: '', yRange: [0, 1], directLabels: false,
    series: cdf(['DL centralized P-MMSE', 'DL distributed LP-MMSE', 'DL distributed MR'], [blue, green, purple]) });
  lineChart($('cf-c4'), { xLabel: 'Channel estimation error at the serving APs, NMSE (dB)', yLabel: 'CDF', unit: 'dB', yRange: [0, 1],
    series: [{ name: 'MMSE estimates', x: r.nmse_db.x, y: r.nmse_db.y, color: blue }] });
  $('cf-src').textContent = `${r.L} APs ${r.layout === 'grid' ? 'on a square grid' : 'at random'} in 1 km × 1 km with wrap-around, 10 m above the users; ${r.K} users, ` +
    `${r.tau_p} orthogonal pilots, 200-sample coherence blocks, 20 MHz; path loss −30.5 − 36.7 log10(d) dB, 4 dB shadowing, Gaussian local scattering with 15° spreads ` +
    `(the running example of Demir, Björnson and Sanguinetti, 2021); uplink 100 mW per user, downlink 200 mW per AP with fractional power allocation; ` +
    `${r.n_real} channel realizations, one drop, seed ${num('cf-seed')}. Distributed uplink with the nearly optimal large-scale fading decoding (n-opt LSFD). ` +
    `Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// TR 38.858 SBFD evaluation: mean Average-UPT gain of SBFD Alt 2 and Alt 4 over legacy TDD at the three loads,
// Propagon (examples/system/08_duplex.py, docs/system-duplex.json of the simulator, System 1.3.0) next to the
// minimum, median and maximum of the companies' results in the TR 38.858 Annex B.2 workbook (packet option 2)
const DX_EVAL = {"cases":["Alt 2 low","Alt 2 medium","Alt 2 high","Alt 4 low","Alt 4 medium","Alt 4 high"],"dl":{"min":[-43.7,-60.1,-81.7,-38.5,-66.1,-72.2],"median":[-27.9,-36.7,-49.2,-16.9,-30.0,-33.1],"max":[-1.7,-5.2,-5.5,3.9,1.8,0.8],"propagon":[-11.3,-21.6,-43.5,9.9,2.2,-20.2]},"ul":{"min":[-27.2,-46.7,-48.3,-68.2,-97.0,-99.9],"median":[62.4,47.7,33.4,19.6,-10.0,-37.1],"max":[147.7,138.9,133.9,102.4,93.5,88.6],"propagon":[113.6,108.7,133.8,56.9,41.5,37.2]},"yRange":[-125,175]};
const dxSync = () => { $('dx-coord').disabled = $('dx-frame').value !== 'dynamic'; };
$('dx-frame').addEventListener('change', dxSync); dxSync();
runner('dx-run', async () => {
  const r = await sysCall('duplex', { frame: $('dx-frame').value, load: $('dx-load').value, cli: $('dx-int').value,
    coord: $('dx-coord').value, ues_per_cell: num('dx-n'), slots: num('dx-slots'), seed: num('dx-seed') });
  const T = r.runs.tdd, N = r.runs.new, sT = T.summary, sN = N.summary;
  const blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae', purple = '#a78bfa';
  const f1 = (v, d = 1) => v == null || !isFinite(v) ? '–' : v.toFixed(d);
  const gain = (a, b) => (a == null || b == null || !isFinite(a) || !(b > 0)) ? '' : ` (${a >= b ? '+' : ''}${Math.round(100 * (a / b - 1))} % against TDD)`;
  kpi('dx-kpi', [
    [f1(sN.DL.upt.mean, 0) + ' Mbit/s', 'downlink user perceived throughput' + gain(sN.DL.upt.mean, sT.DL.upt.mean)],
    [f1(sN.UL.upt.mean) + ' Mbit/s', 'uplink user perceived throughput' + gain(sN.UL.upt.mean, sT.UL.upt.mean)],
    [f1(sN.UL.latency.mean) + ' ms', `uplink packet latency (TDD ${f1(sT.UL.latency.mean)} ms)`],
    [f1(100 * sN.DL.ru, 0) + ' / ' + f1(100 * sN.UL.ru, 0) + ' %', `downlink / uplink resource use (TDD ${f1(100 * sT.DL.ru, 0)} / ${f1(100 * sT.UL.ru, 0)} %)`],
    [N.cli.si != null ? f1(N.cli.si) + ' dBm' : 'none', `self-interference per uplink PRB (noise ${r.noise_bs_dbm} dBm)`],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const G = N.grid, g0 = N.grid_start || 0, xs = G[0].map((_, i) => g0 + i + 1), ys = G.map((_, i) => i);
  $('dx-t1').textContent = `Cell ${r.cell + 1} (${r.users_in_cell} users), ${N.name}: resource grid, slots ${g0 + 1} to ${g0 + xs.length}`;
  heatmap($('dx-c1'), { z: G, x: xs, y: ys, lo: 0, hi: 4, palette: [[58, 63, 71], [36, 58, 92], [51, 140, 237], [28, 74, 60], [0, 168, 136]],
    categories: ['Guard band', 'DL idle', 'DL data', 'UL idle', 'UL data'], xLabel: 'Slot', yLabel: 'PRB' });
  const lat = [];
  if (T.ul_latency) lat.push({ name: T.name, x: T.ul_latency.x, y: T.ul_latency.y, color: orange });
  if (N.ul_latency) lat.push({ name: N.name, x: N.ul_latency.x, y: N.ul_latency.y, color: blue });
  if (lat.length) lineChart($('dx-c2'), { xLabel: 'Uplink packet latency, delivered packets (ms)', yLabel: 'CDF', unit: 'ms', yRange: [0, 1], directLabels: false, series: lat });
  else $('dx-c2').innerHTML = '<p class="tick">No uplink packet was delivered in this run: try more slots or a higher load.</p>';
  const keys = [['si', 'self-interference'], ['co_site', 'co-site CLI'], ['inter_site', 'inter-site CLI'], ['ul_interference', 'other cells\u2019 uplink'], ['ue_ue', 'UE-UE CLI']];
  const vals = keys.map(([k]) => N.cli[k]), kk = [], vv = [];
  vals.forEach((v, i) => { if (v != null && isFinite(v)) { kk.push(i + 1); vv.push(v); } });
  const lo = Math.floor((Math.min(r.noise_bs_dbm, ...vv) - 20) / 10) * 10, hi = Math.ceil((Math.max(r.noise_ue_dbm, ...vv) + 8) / 10) * 10;
  lineChart($('dx-c3'), { xLabel: keys.map(([, l], i) => `${i + 1}: ${l}`).join(', '), yLabel: 'Mean power per PRB (dBm)', unit: 'dBm',
    xRange: [0.4, 5.6], yRange: [lo, hi], directLabels: false, series: [
      { name: N.name, x: kk, y: vv, stems: true, color: blue },
      { name: 'gNB noise (5 dB noise figure)', x: [0.5, 4.5], y: [r.noise_bs_dbm, r.noise_bs_dbm], color: grey },
      { name: 'UE noise (9 dB)', x: [4.5, 5.5], y: [r.noise_ue_dbm, r.noise_ue_dbm], color: purple }] });
  if (DX_EVAL) {
    const E = DX_EVAL, k = E.cases.map((_, i) => i + 1), kd = k.map(x => x - 0.15), ku = k.map(x => x + 0.15);
    lineChart($('dx-c4'), { xLabel: E.cases.map((c, i) => `${i + 1}: ${c}`).join(', '), yLabel: 'Average-UPT gain over legacy TDD (%)', unit: '%',
      xRange: [0.4, k.length + 0.6], yRange: E.yRange, directLabels: false, series: [
        { name: 'Company range', ...mbBars([...kd, ...ku], [...E.dl.min, ...E.ul.min], [...E.dl.max, ...E.ul.max]), color: grey },
        { name: 'Company median', ...mbDots([...kd, ...ku], [...E.dl.median, ...E.ul.median]), markers: true, color: orange },
        { name: 'Propagon, downlink', ...mbDots(kd, E.dl.propagon), markers: true, color: blue },
        { name: 'Propagon, uplink', ...mbDots(ku, E.ul.propagon), markers: true, color: green }] });
  }
  const cliText = { all: 'every cross-link interference type of TR 38.858 Annex A.2', 'no-ue': 'all cross-link interference but UE-UE', none: 'no cross-link interference' }[r.cli];
  $('dx-src').textContent = `TR 38.858 urban macro: ${r.n_cells} cells (7 sites with wrap-around, ISD 500 m, clover-leaf cells), 4 GHz, 100 MHz at 30 kHz (273 PRBs), ` +
    `${r.n_ues} users (${r.ues_per_cell} per cell, clustered as in Annex A.1) with 4 receive and 2 transmit ports; FTP model 3 in both directions ` +
    `(0.5 / 0.125 Mbyte packets) at ${r.rates.dl} / ${r.rates.ul} packets per user and second, the traffic per cell of the full evaluation's ${r.load} load; ` +
    `${r.slots} slots of 0.5 ms (${sN.DL.packets} downlink and ${sN.UL.packets} uplink packets); SU-MIMO with rank adaptation, proportional fair; ${cliText}` +
    `${r.frame === 'dynamic' ? `; flexible slots decided ${{ cell: 'by every cell alone', site: 'per site', network: 'for the whole network' }[r.coord]}` : ''}. ` +
    `Propagon ${r.version}, Propagon System ${r.system_version}.`;
});
