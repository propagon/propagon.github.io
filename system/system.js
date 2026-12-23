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

// ---- System 2.0, module 4: ISAC and satellite networks ----
// TR 38.765 evaluation (examples/system/09_sensing.py, docs/system-sensing.json of the simulator, System 2.0.0):
// Propagon in the four baseline configurations (100 or 50 drops) next to the lowest and highest company result
// of the same TR case (missed detection and false alarms in %, errors at 90 % in m and m/s).
const SN_EVAL = {"cases":["Baseline 1 (52 dBm), one TRP","Baseline 1, 9 TRPs","Baseline 2 (37 dBm), one TRP","Baseline 2, 9 TRPs"],"tr":["1-4","1-1","2-4","2-1"],"h":{"propagon":[2.04,0.838,4.642,2.854],"min":[0.87,0.365,0.996,0.58],"max":[11.1,2.01,2.71,4.84]},"v":{"propagon":[0.661,0.377,1.61,1.524],"min":[0.542,0.404,0.65,0.661],"max":[7.1,1.64,2.48,3.75]},"vel":{"propagon":[0.12,0.616,0.121,0.905],"min":[0.12,0.35,0.25,0.44],"max":[4.63,56.28,0.518,49.44]},"md":{"propagon":[13.467,0.4,25.2,9.2],"min":[3.7,1.01,12.6,3.06],"max":[23.05,4.32,23.0,10.0]},"fa2":{"propagon":[20.263,0.133,15.232,0.962],"min":[0.17,0.0,0.0,1.12],"max":[79.0,4.73,32.13,3.94]},"n":[20,8,5,6],"drops":[100,50,100,50]};
const nanJoin = parts => { const x = [], y = []; parts.forEach(([px, py], i) => { if (i) { x.push(NaN); y.push(NaN); } x.push(...px); y.push(...py); }); return { x, y }; };
const usSync = () => { if ($('us-trp').value === 'multiple' && num('us-drops') > 1) $('us-drops').value = '1'; };
$('us-trp').addEventListener('change', usSync);
runner('us-run', async () => {
  const r = await sysCall('uav_sensing', { power: num('us-power'), trps: $('us-trp').value, tx_beam: $('us-tx').value,
    drops: num('us-drops'), seed: num('us-seed') });
  const S = r.summary, E = SN_EVAL, k = E.tr.indexOf(r.case);
  const blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae', purple = '#a78bfa';
  const f = (v, d) => v == null || !isFinite(v) ? '–' : v.toFixed(d);
  const span = (m, d) => k < 0 ? '' : ` (companies ${f(E[m].min[k], d)} to ${f(E[m].max[k], d)})`;
  kpi('us-kpi', [[f(100 * S.missed_detection, 1) + ' %', 'missed detection' + span('md', 1)],
    [f(100 * S.false_alarm_2, 1) + ' %', 'false alarms, type 2' + span('fa2', 1)],
    [f(S.horizontal_90, 2) + ' m', 'horizontal error at 90 %' + span('h', 2)],
    [f(S.vertical_90, 2) + ' m', 'vertical error at 90 %' + span('v', 2)],
    [f(S.velocity_90, 2) + ' m/s', (S.velocity_kind === 'radial' ? 'radial ' : '') + 'velocity error at 90 %' + span('vel', 2)],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  // top view of the first drop
  const T = r.top, W = 486 / 278;
  const ext = r.trps === 'single' ? Math.max(...T.sectors.flatMap(([x, y]) => [...x.map(Math.abs), ...y.map(v => Math.abs(v) * W)])) + 60
                                  : Math.max(...T.sites.x.map(Math.abs), ...T.sites.y.map(v => Math.abs(v) * W)) + 90;
  const inX = x => Math.abs(x) <= ext, inY = y => Math.abs(y) <= ext / W;
  const sx = [], sy = []; T.sites.x.forEach((x, i) => { if (inX(x) && inY(T.sites.y[i])) { sx.push(x); sy.push(T.sites.y[i]); } });
  const ser = [{ name: 'Centre-site sectors', ...nanJoin(T.sectors), color: grey },
    { name: `TRPs used (${r.n_trps}) and their boresight`, ...nanJoin(T.trps), color: '#ffffff' },
    { name: 'Sites', ...mbDots(sx, sy), markers: true, color: '#ffffff' },
    { name: `UAVs detected (${T.found.x.length})`, ...mbDots(T.found.x, T.found.y), markers: true, color: green }];
  if (T.missed.x.length) ser.push({ name: `UAVs missed (${T.missed.x.length})`, ...mbDots(T.missed.x, T.missed.y), markers: true, color: orange });
  if (T.false.x.length) ser.push({ name: `False objects (${T.false.x.length})`, ...mbDots(T.false.x, T.false.y), markers: true, color: purple });
  $('us-t1').textContent = `Drop 1, top view: ${r.per_drop[0].targets} UAVs at 25 to 300 m, ${r.per_drop[0].objects} objects reported`;
  lineChart($('us-c1'), { xLabel: 'x (m)', yLabel: 'y (m)', unit: 'm', xRange: [-ext, ext], yRange: [-ext / W, ext / W], directLabels: false, series: ser });
  const D = r.rd;
  $('us-t2').textContent = `Drop 1, TRP ${D.trp + 1}: range-Doppler map of the strongest receive beam, dB over the detection threshold (zero Doppler removed)`;
  heatmap($('us-c2'), { z: D.z, x: D.x, y: D.y, lo: -20, hi: 25, unit: 'dB', xLabel: 'Radial velocity (m/s)', yLabel: 'Range (m)',
    points: { x: D.targets.x, y: D.targets.y, name: `True UAVs (${D.n_targets})` } });
  const c3 = [];
  if (r.errors.h) c3.push({ name: 'Horizontal', x: r.errors.h.x, y: r.errors.h.y, color: blue });
  if (r.errors.v) c3.push({ name: 'Vertical', x: r.errors.v.x, y: r.errors.v.y, color: green });
  if (k >= 0) { c3.push({ name: 'Companies, horizontal at 90 %', x: [E.h.min[k], E.h.max[k]], y: [0.9, 0.9], color: grey });
    c3.push({ name: 'Companies, vertical at 90 %', x: [E.v.min[k], E.v.max[k]], y: [0.88, 0.88], color: grey, dash: true }); }
  if (c3.length) lineChart($('us-c3'), { xLabel: 'Position error of the detected UAVs (m)', yLabel: 'CDF', unit: 'm', yRange: [0, 1], directLabels: false, series: c3 });
  else $('us-c3').innerHTML = '<p class="tick">No UAV was detected in this run.</p>';
  const kk = E.cases.map((_, i) => i + 1), km = kk.map(x => x - 0.15), kf = kk.map(x => x + 0.15), clip = v => Math.max(v, 0.1);
  lineChart($('us-c4'), { xLabel: E.cases.map((c, i) => `${i + 1}: ${c}`).join(', '), yLabel: 'Probability (%)', unit: '%', yLog: true,
    xRange: [0.4, kk.length + 0.6], yRange: [0.1, 100], directLabels: false, series: [
      { name: 'Company range', ...mbBars([...km, ...kf], [...E.md.min, ...E.fa2.min].map(clip), [...E.md.max, ...E.fa2.max]), color: grey },
      { name: 'Propagon, missed detection', ...mbDots(km, E.md.propagon.map(clip)), markers: true, color: orange },
      { name: 'Propagon, false alarms (type 2)', ...mbDots(kf, E.fa2.propagon.map(clip)), markers: true, color: purple }] });
  const tx = { 'quasi-omni': 'one wide 120° × 90° beam', element: 'one antenna element', txru: 'one TXRU sub-array' }[r.tx_beam];
  $('us-src').textContent = `TR 38.765 UAV detection by gNB monostatic sensing, ${r.power > 45 ? 'baseline 1' : 'baseline 2'} (TR case ${r.case}): ` +
    `7 sites × 3 sectors, UMa-AV, ISD 500 m, 4 GHz, 100 MHz at 30 kHz, ${r.power} dBm, antenna configuration A (8 × 8 × 2 elements, 4 × 8 TXRUs per polarization); ` +
    `five small UAVs (RCS model 1) per sector of the centre site, 0 to 180 km/h; TR 38.901 target channels with the TR 36.777 aerial links. ` +
    `Sensing: one symbol per slot on every second subcarrier (${r.resource_ratio} % of the resources) over 40 ms, Tx beam: ${tx}; ` +
    `range bins ${r.range_bin_m} m, velocity bins ${r.velocity_bin} m/s, unambiguous to ±${r.max_radial_speed} m/s. ` +
    `${r.trps === 'single' ? 'Each UAV is seen by its own sector only (TRP option 1)' : 'The 9 TRPs around the centre site see every UAV; an object needs two of them within 10 m (option 2)'}; ` +
    `${r.drops} drop${r.drops > 1 ? 's' : ''} of 15 UAVs, seed ${num('us-seed')}: a small sample (the full evaluation uses 100 drops). Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// TR 38.821 system-level evaluation (examples/system/10_satellite.py, docs/system-satellite.json of the simulator):
// median UE throughput of Propagon over Huawei's (Table 6.1.1.3-1) for the eight study cases, 80,000 slots per run.
const SAT_EVAL = {"cases":["1: GEO Ka FRF 1","2: GEO Ka FRF 3","6: LEO-600 Ka FRF 1","7: LEO-600 Ka FRF 3","9: LEO-600 S FRF 1","10: LEO-600 S FRF 3","14: LEO-1200 S FRF 1","15: LEO-1200 S FRF 3"],"load20":[1.893,1.129,1.546,1.151,1.452,2.0,1.5,1.579],"ru_load20":[15.9,16.0,21.2,19.8,23.4,22.8,25.8,20.5],"load50":[0.927,0.724,0.917,0.979,0.984,1.293,0.932,1.25],"ru_load50":[40.6,35.7,57.6,49.8,56.6,52.7,57.6,52.7],"full20":[0.889,0.976,0.686,0.863,0.645,1.333,0.5,1.053],"ru_full20":[16.0,15.9,21.9,21.7,21.0,20.6,19.2,18.9],"full50":[0.657,0.784,0.678,0.826,0.608,0.948,0.614,0.917],"ru_full50":[39.0,39.2,51.2,51.2,53.9,50.0,52.9,49.6],"huawei20":[2.7,2.05,4.08,2.78,0.31,0.15,0.3,0.19],"huawei50":[8.53,6.61,10.03,7.75,0.74,0.58,0.78,0.6],"within":{"load":[34,48],"full":[33,48]}};
runner('st-run', async () => {
  const r = await sysCall('satellite', { case: num('st-sc'), ru: num('st-load'), interference: $('st-int').value,
    slots: num('st-slots'), seed: num('st-seed') });
  const S = r.summary, H = r.reference;
  const blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae', purple = '#a78bfa';
  const f = (v, d) => v == null || !isFinite(v) ? '–' : v.toFixed(d), dm = H[1] < 1 ? 2 : 1;
  kpi('st-kpi', [[f(100 * S.ru, 0) + ' %', `resource utilization (target ${r.ru_target} %)`],
    [f(S.served_mbps[1], dm) + ' Mbit/s', `median UE throughput (Huawei ${H[1]} Mbit/s)`],
    [f(S.ue_upt_mbps[1], 1) + ' Mbit/s', 'median throughput per file'],
    [f(100 * S.first_bler, 0) + ' %', `first transmissions failed (${f(100 * S.residual_bler, 1)} % after HARQ)`],
    [f(S.se_used, 2) + ' bit/s/Hz', 'spectral efficiency of the used resources'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const M = r.map;
  $('st-t1').textContent = `Study case ${r.case}: geometry SINR over the ${r.n_beams} beams (every beam on, line of sight)`;
  heatmap($('st-c1'), { z: M.z, x: M.x, y: M.y, unit: 'dB', xLabel: 'Ground offset east (km)', yLabel: 'Ground offset north (km)',
    polys: M.polys, points: { x: M.beams.x, y: M.beams.y, name: 'Beam centres' }, nullLabel: 'outer tiers (interference only)' });
  lineChart($('st-c2'), { xLabel: 'UE throughput: bits delivered per user over the run (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1], directLabels: false,
    series: [{ name: `Propagon, ${r.slots.toLocaleString('en-US')} slots (${r.duration_s} s)`, x: r.served.x, y: r.served.y, color: blue },
             { name: 'Huawei, TR 38.821 Table 6.1.1.3-1 (5, 50, 95 %)', ...mbDots(H, [0.05, 0.5, 0.95]), markers: true, color: orange }] });
  if (r.upt) lineChart($('st-c3'), { xLabel: 'File size over delivery time, per file (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1],
    series: [{ name: 'Per-file throughput', x: r.upt.x, y: r.upt.y, color: green }] });
  else $('st-c3').innerHTML = '<p class="tick">No file was completed in this run: try more slots.</p>';
  const E = SAT_EVAL, kk = E.cases.map((_, i) => i + 1), off = [-0.24, -0.08, 0.08, 0.24];
  lineChart($('st-c4'), { xLabel: '1-2 GEO Ka, 3-4 LEO-600 Ka, 5-6 LEO-600 S, 7-8 LEO-1200 S; odd: reuse 1, even: reuse 3', yLabel: 'Median UE throughput, Propagon / Huawei', unit: '', xRange: [0.4, kk.length + 0.6], yRange: [0, 2.2],
    directLabels: false, areas: [{ x: [0.4, kk.length + 0.6, kk.length + 0.6, 0.4], y: [1 / 1.5, 1 / 1.5, 1.5, 1.5], color: grey, name: 'Within a factor of 1.5' }],
    series: [{ name: 'Load-following interference, 20 % RU', ...mbDots(kk.map(x => x + off[0]), E.load20), markers: true, color: blue },
             { name: 'Load-following, 50 % RU', ...mbDots(kk.map(x => x + off[1]), E.load50), markers: true, color: green },
             { name: 'Every beam always on, 20 % RU', ...mbDots(kk.map(x => x + off[2]), E.full20), markers: true, color: orange },
             { name: 'Always on, 50 % RU', ...mbDots(kk.map(x => x + off[3]), E.full50), markers: true, color: purple }] });
  const intf = r.interference === 'load' ? 'other beams interfere in the slots and on the PRBs they use' : 'every beam always transmits';
  $('st-src').textContent = `TR 38.821 study case ${r.case}: ${r.orbit} (satellite at ${r.elevation_deg}° elevation), ${r.band} band, ${r.terminal.toLowerCase()} terminals, ` +
    `frequency reuse ${r.frf}; ${r.n_beams} beams with ${r.bandwidth_mhz} MHz each at ${r.scs_khz} kHz (${r.n_prb} PRBs), surrounded by tiers of beams that only interfere; ` +
    `${r.n_users} users (10 per beam), TR 38.811 rural channel with shadowing, clutter loss and fast fading; FTP model 3 (0.5 Mbyte files) at ${r.rate.toPrecision(3)} files/s per user` +
    `${r.calibrated ? ' (calibrated for the target RU over 80,000 slots, seed 1)' : ''}; proportional fair, one user per beam and slot; ${intf}. ` +
    `CSI and HARQ feedback arrive one round trip (${r.rtt_ms} ms) plus 4 slots late; ${r.harq} HARQ processes, chase combining. ` +
    `Huawei's values come from runs of 80,000 slots: a shorter run gives fewer files per user and a wider spread of the UE throughput, so compare medians, or run 80,000 slots. ` +
    `Seed ${r.seed}. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// ---- System 3.0, module 1: energy and AI-RAN ----
// TR 38.864 evaluation (examples/system/11_energy.py, docs/system-energy.json of the simulator, System 2.1.0):
// [company gain, Propagon gain] in % for every compared company result, per technique.
const NE_EVAL = {"points":{"ssb_period":[[78.8,76.8],[16.6,9.2],[48.4,9.2],[44.3,6.5],[43.7,3.2],[39.9,1.7],[53.6,10.2],[49.0,7.2],[48.8,3.5],[46.1,1.8],[83.6,47.8],[51.3,7.4],[51.7,3.6],[50.6,1.9],[23.8,29.0],[9.3,8.9],[40.1,30.6],[45.0,36.4],[14.6,7.9],[16.8,9.3],[6.2,3.3],[7.1,3.8],[8.2,2.2],[10.9,2.7],[5.1,1.0],[5.8,1.3],[3.0,0.6],[3.4,0.7],[10.2,16.7],[72.7,57.2],[84.8,76.5],[3.4,5.8],[18.8,8.7],[19.7,10.1],[1.9,2.5],[5.2,3.7],[5.6,4.2],[1.3,1.2],[2.2,1.8],[2.6,2.0],[17.9,5.1],[13.7,3.6],[11.1,1.8],[8.6,0.9],[26.8,7.7],[20.6,5.5],[16.7,2.6],[12.8,1.3],[31.4,8.9],[24.1,6.3],[19.4,3.0],[15.0,1.6],[18.3,5.1],[12.6,3.6],[9.4,1.8],[6.9,0.9],[27.4,7.7],[18.8,5.5],[14.1,2.6],[10.4,1.3],[32.0,8.9],[22.0,6.3],[16.5,3.0],[12.1,1.6],[0.9,5.5],[48.5,52.4],[72.6,73.7],[-6.2,10.0],[43.8,54.2],[70.5,74.8],[13.9,16.7]],"ssb_number":[[1.9,1.2],[2.8,1.9],[3.3,2.2],[3.1,2.5],[6.1,3.9],[7.6,4.5],[5.5,6.2],[11.0,9.6],[13.8,11.2],[7.2,8.9],[14.3,13.9],[17.9,16.3],[2.0,0.9],[3.0,1.3],[3.5,1.6],[2.8,1.7],[4.2,2.6],[4.9,3.1],[4.4,3.4],[6.6,5.3],[7.7,6.3],[5.3,4.4],[7.9,6.9],[9.2,8.1],[1.1,0.6],[2.2,1.0],[2.7,1.1],[1.6,1.3],[3.2,2.0],[4.0,2.3],[3.1,3.4],[6.1,5.3],[7.7,6.2],[4.2,5.2],[8.3,8.1],[10.3,9.5],[1.0,0.4],[1.6,0.7],[1.8,0.8],[1.5,0.8],[2.2,1.3],[2.5,1.5],[2.3,1.8],[3.5,2.8],[4.0,3.3],[2.8,2.3],[4.2,3.6],[4.9,4.3],[0.6,0.3],[1.1,0.5],[1.4,0.6],[1.0,0.7],[2.3,1.1],[3.0,1.2],[2.5,2.3],[5.9,3.6],[7.6,4.2],[4.5,5.0],[10.7,7.7],[13.8,9.0],[0.5,0.2],[0.8,0.4],[0.9,0.4],[0.7,0.4],[1.1,0.7],[1.3,0.8],[1.2,0.9],[1.8,1.4],[2.1,1.6],[1.4,1.2],[2.1,1.9],[2.5,2.2],[0.3,0.2],[0.6,0.3],[0.7,0.3],[0.5,0.4],[1.3,0.6],[1.6,0.7],[1.5,1.3],[3.5,2.1],[4.5,2.5],[3.3,3.5],[7.8,5.5],[10.1,6.4],[0.3,0.1],[0.4,0.2],[0.5,0.2],[0.4,0.2],[0.6,0.4],[0.7,0.4],[0.6,0.5],[0.9,0.7],[1.0,0.9],[0.7,0.6],[1.1,1.0],[1.3,1.2]],"txru":[[15.8,18.2],[15.8,19.2],[19.2,26.8],[22.1,30.2],[22.1,30.7],[24.9,37.9],[25.3,23.1],[26.6,24.7],[31.4,37.1],[36.7,40.7],[36.0,47.2],[45.2,52.0],[7.8,5.9],[15.5,11.6],[23.5,17.9],[10.8,9.4],[21.7,19.2],[33.7,30.2],[12.5,9.4],[24.6,19.2],[27.6,11.6],[28.5,19.2],[29.5,24.7],[19.1,12.8],[27.3,18.5],[25.7,18.2],[35.7,26.8],[29.6,23.1],[41.8,37.1],[29.4,12.8],[28.6,18.2],[28.8,18.2],[25.3,12.8]],"power":[[8.7,11.8],[11.1,15.8],[9.0,13.9],[13.9,14.7],[18.7,20.6],[17.7,21.2],[8.7,11.9],[11.8,16.5],[11.2,16.0],[14.7,15.4],[20.6,22.1],[21.0,23.6],[2.3,2.6],[4.4,6.1],[6.0,6.1],[6.4,5.3],[10.1,11.9],[12.9,11.9],[7.0,5.3],[12.2,11.9],[16.6,15.4],[6.6,15.8],[8.3,8.5],[8.7,-8.6],[15.5,20.6],[19.5,19.1],[20.4,14.8],[19.2,4.4],[28.2,8.5],[34.3,19.1],[17.6,7.9],[25.4,15.8],[30.0,20.6],[13.1,5.9],[6.6,11.8]]},"names":{"ssb_period":"SSB / SIB1 period","ssb_number":"Number of SSBs","txru":"TxRU reduction","power":"Power reduction"},"summary":{"ssb_period":{"n":71,"within":6,"either":20},"ssb_number":{"n":96,"within":20,"either":91},"txru":{"n":33,"within":16,"either":25},"power":{"n":35,"within":15,"either":24}}};
runner('ne-run', async () => {
  const r = await sysCall('energy_savings', { load: $('ne-load').value, ssb_ms: num('ne-ssb'), txru: num('ne-txru'),
    offset_db: num('ne-pwr'), category: num('ne-bs'), slots: num('ne-slots'), seed: num('ne-seed') });
  const blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae', purple = '#a78bfa';
  const f = (v, d) => v == null || !isFinite(v) ? '–' : v.toFixed(d);
  const what = [r.ssb_ms !== 20 ? `SSB every ${r.ssb_ms} ms` : '', r.txru !== 64 ? `${r.txru} TxRUs` : '',
    r.offset_db ? `${r.offset_db} dB power` : ''].filter(Boolean).join(', ') || 'nothing changed';
  kpi('ne-kpi', [[f(r.gain, 1) + ' %', `BS energy saved (${what})`],
    [f(r.mean_power[0], 1) + ' → ' + f(r.mean_power[1], 1), 'mean power per cell (deep sleep = 1)'],
    [f(r.ru, 1) + ' %', 'downlink resource utilization' + (r.ru_scheme !== r.ru ? ` (${f(r.ru_scheme, 1)} % with the scheme)` : '')],
    [r.upt_loss == null ? '–' : f(r.upt_loss, 1) + ' %', r.upt_loss == null ? 'no data at zero load' : `user throughput lost (${f(r.upt[0], 0)} → ${f(r.upt[1], 0)} Mbit/s)`],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const T = r.trace;
  lineChart($('ne-c1'), { xLabel: 'Time (ms)', yLabel: 'Relative power (deep sleep = 1)', unit: '', yRange: [0, Math.max(...T.base, ...T.scheme) * 1.05], directLabels: false,
    series: [{ name: 'Baseline', x: T.t, y: T.base, color: grey }, { name: 'With the scheme', x: T.t, y: T.scheme, color: blue }] });
  $('ne-t1').textContent = `Cell 1 over the first 60 ms: transmitting (${f(r.p.active_dl, 0)} at full band), receiving (${f(r.p.active_ul, 0)}), micro (${f(r.p.micro_sleep, 0)}), light (${f(r.p.light_sleep, 0)}) or deep sleep (1)`;
  const names = ['Transmit', 'Receive', 'Micro sleep', 'Light sleep', 'Deep sleep'], sx = [1, 2, 3, 4, 5];
  lineChart($('ne-c2'), { xLabel: names.map((n, i) => `${i + 1}: ${n}`).join(', '), yLabel: 'Share of the energy (%)', unit: '%', xRange: [0.5, 5.5], yRange: [0, 100], directLabels: false,
    series: [{ name: 'Baseline', x: sx.map(x => x - 0.12), y: r.states.map(k => 100 * r.shares[0].energy[k]), stems: true, color: grey },
             { name: 'With the scheme', x: sx.map(x => x + 0.12), y: r.states.map(k => 100 * r.shares[1].energy[k]), stems: true, color: blue }] });
  $('ne-t2').textContent = `Where the energy goes: ${f(100 * r.shares[0].time.light_sleep, 0)} % of the time in light sleep (baseline), ${f(100 * r.shares[1].time.light_sleep, 0)} % with the scheme`;
  lineChart($('ne-c3'), { xLabel: 'SSB period (ms)', yLabel: 'Energy saved against 20 ms (%)', unit: '%', xLog: true, directLabels: false,
    series: [{ name: 'Category 1 (macro)', x: r.ssb.period, y: r.ssb.cat['1'], color: blue, markers: true },
             { name: 'Category 2 (small)', x: r.ssb.period, y: r.ssb.cat['2'], color: orange, markers: true }] });
  $('ne-t3').textContent = `Saving of a longer SSB period alone, at this load (${f(r.ru, 1)} % RU)`;
  const E = NE_EVAL, tc = { ssb_period: blue, ssb_number: green, txru: orange, power: purple };
  const hi = Math.max(...Object.values(E.points).flat(2)) + 5;
  lineChart($('ne-c4'), { xLabel: 'Company result (%)', yLabel: 'Propagon (%)', unit: '%', xRange: [-10, hi], yRange: [-10, hi], directLabels: false,
    series: [{ name: 'Same value', x: [-10, hi], y: [-10, hi], color: grey, dash: true },
      ...Object.entries(E.points).map(([k, P]) => ({ name: `${E.names[k]} (${E.summary[k].either} of ${E.summary[k].n} close or in range)`,
        x: P.map(p => p[0]), y: P.map(p => p[1]), scatter: true, color: tc[k] }))] });
  const sl = r.load === 'zero' ? 'no users' : `${r.users_per_cell} users per cell, FTP model 3 (0.5 Mbyte) at the ${r.load} load`;
  $('ne-src').textContent = `TR 38.864 V18.1.0 reference configuration Set 1: urban macro, 7 sites x 3 cells with wrap-around, ISD 500 m, 4 GHz, 100 MHz at 30 kHz, DDDSU (S = 10:2:2), ` +
    `64 TxRUs at 55 dBm, 80 % indoor users; ${sl}; ${r.slots} slots; 8 SSBs of 4 symbols on 20 RBs, PUCCH after downlink data. BS category ${r.category}, power model of Tables 5.1-1 to 5.1-5 ` +
    `(TxRU reduction keeps the power per TxRU). Sleep is chosen knowing the whole timeline. Seed ${r.seed}. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// TR 38.843 evaluation (examples/system/12_ai_ran.py, docs/system-ai-ran.json of the simulator, System 2.1.0)
const BP_EVAL = {"cases":["spatial, Set B 8","spatial, Set B 4","temporal, Set B 32","temporal, Set B 8"],"top1":[75.5,54.5,79.4,61.7],"min":[46.4,33.1,47.2,55.6],"median":[79.5,60.5,72.3,73.5],"max":[96.9,76.4,96.6,93.4],"nonai":[41.8,24.2,80.2,37.7],"n_train":20000};
const bpSync = () => {
  const t = $('bp-uc').value === 'temporal', o = $('bp-setb').options;
  o[1].disabled = t; o[2].disabled = !t;
  if (t && $('bp-setb').value === '4') $('bp-setb').value = '8';
  if (!t && $('bp-setb').value === '32') $('bp-setb').value = '8';
};
$('bp-uc').addEventListener('change', bpSync); bpSync();
runner('bp-run', async () => {
  const r = await sysCall('beam_prediction', { case: $('bp-uc').value, set_b: num('bp-setb'), n_train: num('bp-n'),
    epochs: num('bp-ep'), seed: num('bp-seed') });
  const blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae';
  const f = (v, d) => v == null || !isFinite(v) ? '–' : v.toFixed(d);
  const C = Object.fromEntries(r.compare.map(c => [c.kpi, c]));
  const rng = k => C[k] && C[k].n ? ` (companies ${f(C[k].min, 1)} to ${f(C[k].max, 1)})` : '';
  kpi('bp-kpi', [[f(r.ai.top1, 1) + ' %', 'Top-1: AI picks the best beam' + rng('Top-1 (%)')],
    [f(r.nonai.top1, 1) + ' %', 'Top-1 without AI (best measured beam)' + rng('non-AI Top-1 (%)')],
    [f(r.ai['top2/1'], 1) + ' %', 'best beam among the AI\'s top 2' + rng('Top-2/1 (%)')],
    [f(r.ai.rsrp_diff_db, 2) + ' dB', 'average L1-RSRP lost against the best beam'],
    [f(r.overhead, 0) + ' %', 'fewer beams measured'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const H = r.history, ep = H.map(h => h.epoch);
  lineChart($('bp-c1'), { xLabel: 'Epoch', yLabel: 'Top-1 on test data (%)', unit: '%', yRange: [0, 100], directLabels: false,
    series: [{ name: 'AI', x: ep, y: H.map(h => h.val_top1), color: blue },
             { name: 'Non-AI', x: [1, ep.length], y: [r.nonai.top1, r.nonai.top1], color: orange, dash: true }] });
  $('bp-t1').textContent = `Training: ${r.n_train.toLocaleString('en-US')} samples, ${r.n_test.toLocaleString('en-US')} for testing, ${r.n_params.toLocaleString('en-US')} weights`;
  const K = r.compare.filter(c => c.n && c.kpi.endsWith('(%)')), kx = K.map((_, i) => i + 1);
  lineChart($('bp-c2'), { xLabel: K.map((c, i) => `${i + 1}: ${c.kpi.replace(' (%)', '')}`).join(', '), yLabel: '%', unit: '%', xRange: [0.5, K.length + 0.5], yRange: [0, 100], directLabels: false,
    series: [{ name: 'Companies: lowest to highest', ...mbBars(kx, K.map(c => c.min), K.map(c => c.max)), color: grey },
             { name: 'Companies: median', ...mbDots(kx, K.map(c => c.median)), markers: true, color: orange },
             { name: 'Propagon (this run)', ...mbDots(kx, K.map(c => c.value)), markers: true, color: blue }] });
  $('bp-t2').textContent = `${r.case} with Set A ${r.set_a} and Set B ${r.set_b}: this run against the companies (TR 38.843 workbooks)`;
  const z = [0, 1, 2, 3].map(i => Array.from({ length: 8 }, (_, a) => r.set_b_beams.includes(i * 8 + a) ? 1 : 0));
  heatmap($('bp-c3'), { z, x: [1, 2, 3, 4, 5, 6, 7, 8], y: [1, 2, 3, 4], lo: 0, hi: 1, unit: '', xLabel: 'Azimuth beam', yLabel: 'Zenith beam' });
  $('bp-t3').textContent = `The ${r.set_b} of the 32 beams that are measured (bright)`;
  const E = BP_EVAL, ex = E.cases.map((_, i) => i + 1);
  lineChart($('bp-c4'), { xLabel: E.cases.map((c, i) => `${i + 1}: ${c}`).join(', '), yLabel: 'Top-1 (%)', unit: '%', xRange: [0.5, ex.length + 0.5], yRange: [0, 100], directLabels: false,
    series: [{ name: 'Companies: lowest to highest', ...mbBars(ex, E.min, E.max), color: grey },
             { name: 'Companies: median', ...mbDots(ex, E.median), markers: true, color: orange },
             { name: `Propagon, ${E.n_train} samples`, ...mbDots(ex, E.top1), markers: true, color: blue },
             { name: 'Propagon without AI', ...mbDots(ex, E.nonai), markers: true, color: green }] });
  $('bp-src').textContent = `TR 38.843 V19.0.0 Table 6.3.1-1 setup: UMa, ISD 200 m, 30 GHz, 80 MHz at 120 kHz, 32 gNB beams (8 azimuth x 4 zenith) and 8 UE beams, L1-RSRP with each Tx beam's best ` +
    `Rx beam, reported in 1 dB steps; ${r.case === 'BM-Case1' ? '80 % indoor static users' : 'outdoor users at 30 km/h, 4 past measurements 80 ms apart, prediction 80 ms ahead'}. ` +
    `Neural network: two hidden layers of 128, Adam, ${r.epochs} epochs. Seed ${r.seed}. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// ---- System 3.0, module 2: scale ----
// Campaign scaling (examples/system/13_scale.py, docs/system-scale.json of the simulator, System 2.2.0)
const SL_EVAL = {"workers":[1,2,4],"speedup":[1.0,1.85,2.49],"wall":[69.8,37.8,28.0],"jobs":8,"identical":true};
runner('sl-run', async () => {
  const r = await sysCall('scale_campaign', { preset: $('sl-pre').value, per_cell: num('sl-n'), drops: num('sl-drops'),
    root_seed: num('sl-root'), order: $('sl-order').value });
  const cols = ['#338ced', '#e76624', '#00a888', '#a78bfa', '#f2c94c', '#ff6b9a', '#56ccf2', '#9aa3ae'];
  const f = (v, d) => v == null || !isFinite(v) ? '–' : v.toFixed(d);
  const A = r.abstraction;
  kpi('sl-kpi', [[r.jobs.length + ' jobs', `run in ${r.order === 'grid' ? 'grid' : 'reverse'} order: ${r.run_order.map(i => i + 1).join(', ')}`],
    [r.pooled.n.toLocaleString('en-US'), 'users'],
    [f(A.batched_us, 1) + ' µs', `per user, batched abstraction (scalar ${f(A.scalar_us, 1)} µs, ${f(A.speedup, 1)}x)`],
    [f(100 * A.agree, 0) + ' %', `same MCS as the scalar abstraction (${A.checked} users checked)`],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  lineChart($('sl-c1'), { xLabel: 'Geometry (dB)', yLabel: 'CDF', unit: 'dB', yRange: [0, 1], directLabels: false,
    series: r.jobs.map((j, i) => ({ name: `Drop ${i + 1}`, x: j.geometry.x, y: j.geometry.y, color: cols[i % cols.length] })) });
  lineChart($('sl-c2'), { xLabel: 'User rate, round robin in 20 MHz (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1], xLog: true, directLabels: false,
    series: [...r.jobs.map((j, i) => ({ name: `Drop ${i + 1}`, x: j.rate.x.map(v => Math.max(v, 0.01)), y: j.rate.y, color: cols[i % cols.length] })),
      { name: 'All drops', x: r.pooled.rate.x.map(v => Math.max(v, 0.01)), y: r.pooled.rate.y, color: '#ffffff', dash: true }] });
  const jx = r.jobs.map((_, i) => i + 1);
  lineChart($('sl-c3'), { xLabel: 'Drop', yLabel: 'Mean user rate (Mbit/s)', unit: 'Mbit/s', xRange: [0.5, r.jobs.length + 0.5], yRange: [0, 1.15 * Math.max(...r.jobs.map(j => j.mean_rate_mbps))], directLabels: false,
    series: [{ name: 'Mean user rate', x: jx, y: r.jobs.map(j => j.mean_rate_mbps), stems: true, color: '#338ced' }] });
  $('sl-t3').textContent = 'The jobs and their seeds: ' + r.jobs.map((j, i) => `${i + 1}: ${j.seed}`).join(', ');
  const E = SL_EVAL;
  lineChart($('sl-c4'), { xLabel: 'Worker processes', yLabel: 'Speed-up over one process', unit: '', xRange: [0.5, 4.5], yRange: [0, 4.5], directLabels: false,
    series: [{ name: 'Ideal', x: [1, 4], y: [1, 4], color: '#9aa3ae', dash: true },
             { name: `Measured, ${E.jobs} jobs (results identical: ${E.identical ? 'yes' : 'no'})`, x: E.workers, y: E.speedup, color: '#00a888', markers: true }] });
  $('sl-src').textContent = `${r.preset} network (Network.preset), ${r.per_cell} users per cell, large-scale link budget with shadowing; geometry SINR on every PRB of 20 MHz at 15 kHz, ` +
    `link adaptation at 10 % BLER with the MIESM abstraction, round robin over the users of a cell. Campaign of ${r.drops} replicas with root seed ${r.root_seed}. ` +
    `Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// System 3.0 module 3: radio digital twin of the POWDER network
const TW_SITES = ["bookstore-nuc2-b210", "cbrssdr1-bes-comp", "cbrssdr1-fm-comp", "cbrssdr1-honors-comp", "cbrssdr1-hospital-comp", "cbrssdr1-smt-comp", "cbrssdr1-ustar-comp", "cnode-guesthouse-dd-b210", "cnode-mario-dd-b210", "cnode-moran-dd-b210", "cnode-ustar-dd-b210", "cnode-wasatch-dd-b210", "ebc-nuc1-b210", "garage-nuc1-b210", "garage-nuc2-b210", "guesthouse-nuc2-b210", "humanities-nuc2-b210", "law73-nuc1-b210", "law73-nuc2-b210", "madsen-nuc1-b210", "madsen-nuc2-b210", "moran-nuc2-b210", "sagepoint-nuc1-b210", "sagepoint-nuc2-b210", "web-nuc1-b210"];
$('tw-site').innerHTML = TW_SITES.map(n => `<option value="${n}"${n === 'cnode-ustar-dd-b210' ? ' selected' : ''}>${n}</option>`).join('');
let twData = null;
async function twLoad() {                    // the campus data (0.5 MB) is fetched on the first run only
  const py = await window.propagonRuntime();
  if (!twData) {
    twData = (async () => {
      const txt = await window.propagonFile('data/powder_twin.json');
      py.FS.mkdirTree('/home/pyodide/data');
      py.FS.writeFile('/home/pyodide/data/powder_twin.json', txt);
    })();
    twData.catch(() => { twData = null; });
  }
  return twData;
}
runner('tw-run', async () => {
  await twLoad();
  const r = await sysCall('radio_twin', { split: $('tw-split').value, site: $('tw-site').value, feed: num('tw-feed'),
    n_loc: num('tw-loc'), seed: num('tw-seed') });
  const blue = '#338ced', green = '#00a888', grey = '#9aa3ae';
  const M = ['log-distance', 'twin', 'live twin'], L = { 'log-distance': 'Log-distance per receiver', 'twin': 'Twin (map)', 'live twin': 'Live twin (map + measurements)' };
  const col = { 'log-distance': grey, 'twin': green, 'live twin': blue };
  const E = r.errors;
  kpi('tw-kpi', [[E['log-distance'].rmse + ' dB', 'log-distance error'], [E.twin.rmse + ' dB', 'twin error'], [E['live twin'].rmse + ' dB', 'live twin error'],
    [r.loc['log-distance'].median + ' / ' + r.loc['live twin'].median + ' m', 'median location error, log-distance / live twin'],
    [r.n_train + ' / ' + r.n_test, 'training / test samples'], [r.s + ' s', 'run time']]);
  const Z = r.map;
  const zs = Z.z.flat().filter(v => v != null).sort((a, b) => a - b), hi = zs[Math.floor(0.98 * (zs.length - 1))];
  const ex0 = Z.x[0], ny0 = Z.y[0];                          // metres from the south-west corner of the map
  heatmap($('tw-c1'), { z: Z.z, x: Z.x.map(v => v - ex0), y: Z.y.map(v => v - ny0), lo: Z.lo, hi, unit: 'dBm',
    xLabel: `East (m) from UTM 12N ${ex0} E`, yLabel: `North (m) from ${ny0} N`,
    points: { x: [Z.site_xy[0] - ex0], y: [Z.site_xy[1] - ny0], name: 'The receiver' } });
  $('tw-t1').textContent = `Live twin radio map of ${r.site}: RSS of a transmitter anywhere on campus, noise floor ${Z.lo} dBm`;
  const xs = [1, 2, 3];
  lineChart($('tw-c2'), { xLabel: M.map((m, i) => `${i + 1}: ${L[m]}`).join(', '), yLabel: 'RMSE (dB)', unit: 'dB', xRange: [0.5, 3.5],
    yRange: [0, 1.15 * Math.max(...M.map(m => E[m].rmse_all), ...M.map(m => E[m].rmse))], directLabels: false,
    series: [{ name: 'Links above the noise floor', x: xs.map(x => x - 0.12), y: M.map(m => E[m].rmse), stems: true, color: blue },
             { name: 'All links', x: xs.map(x => x + 0.12), y: M.map(m => E[m].rmse_all), stems: true, color: grey }] });
  $('tw-t2').textContent = `Prediction error on ${r.n_links} test links above the noise floor (${r.split} split)`;
  lineChart($('tw-c3'), { xLabel: 'Location error (m)', yLabel: 'CDF', unit: 'm', yRange: [0, 1], directLabels: false,
    series: M.map(m => ({ name: `${L[m]}, median ${r.loc[m].median} m`, x: r.loc[m].cdf.x, y: r.loc[m].cdf.y, color: col[m] })) });
  $('tw-t3').textContent = `Locating ${r.n_loc} test transmitters from the RSS at the 25 receivers (40 m grid, power unknown)`;
  lineChart($('tw-c4'), { xLabel: 'Training measurements fed to the live twin (%)', yLabel: 'RMSE (dB)', unit: 'dB', xRange: [0, 100], directLabels: false,
    series: [{ name: 'Live twin', x: r.curve.map(c => c[0]), y: r.curve.map(c => c[1]), markers: true, color: blue },
             { name: 'Log-distance per receiver', x: [0, 100], y: [E['log-distance'].rmse, E['log-distance'].rmse], color: grey }] });
  $('tw-t4').textContent = `Error as the live twin gets more measurements: ${r.curve[0][1]} dB with none, ${r.curve[r.curve.length - 1][1]} dB with all`;
  $('tw-src').textContent = `Data: ${r.source}; campus samples ${r.span[0].slice(0, 10)} to ${r.span[1].slice(0, 10)}, surface model read at 8 m in this demo (2 m in the documented evaluation). ` +
    `Twin fit: median slope ${r.fit.slope} dB per decade, ${r.fit.w_diff} of the Bullington loss, ${r.fit.w_clutter} dB per metre of clutter. Fit ${r.s_fit} s, radio maps ${r.s_maps} s.`;
});

// 6G evaluation toolkit (propagon.imt2030)
let ivReport = null;
let ivReference = null;
runner('iv-run', async () => {
  const r = await sysCall('imt2030_toolkit', { carriers: num('iv-n'), bw_mhz: num('iv-bw'), dl_layers: num('iv-dl'), dl_qm: num('iv-dq'),
    ul_layers: num('iv-ul'), ul_qm: num('iv-uq'), slot: $('iv-slot').value, duplex: $('iv-dup').value, users: num('iv-users') });
  const val = id => r.rows.find(x => x.id === id).value;
  kpi('iv-kpi', [[`${r.met} of ${r.met + r.not_met}`, 'requirements met, of those evaluated here'], [val('peak_data_rate/DL') + ' Gbit/s', `peak rate over ${r.bandwidth} MHz (required 36)`],
    [val('user_latency/HRLLC') + ' ms', 'delay of the radio link (required 1)'], [val('positioning/InF-ISAC') + ' m', 'positioning error at 90 % (required 0.75)'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const R = r.rows.filter(x => x.ratio != null);
  lineChart($('iv-c1'), { xLabel: 'Requirement (numbered below)', yLabel: 'Times better than required', unit: '', xRange: [0.5, R.length + 0.5],
    yRange: [0, Math.max(2, ...R.map(x => 1.08 * Math.min(x.ratio, 8)))], directLabels: false,
    series: [{ name: 'Result', x: R.map((x, i) => i + 1), y: R.map(x => Math.min(x.ratio, 8)), stems: true, color: '#338ced' },
             { name: 'Required', x: [0.5, R.length + 0.5], y: [1, 1], color: '#e76624', dash: true }] });
  const e = r.errors.filter(isFinite), n = r.errors.length;
  lineChart($('iv-c2'), { xLabel: 'Horizontal error (m)', yLabel: 'Share of phones', unit: 'm', yRange: [0, 1], directLabels: false,
    series: [{ name: `${n} phones`, x: e, y: e.map((_, i) => (i + 1) / n), color: '#338ced' },
             { name: 'Required for 90 %: 0.75 m', x: [0.75, 0.75], y: [0, 1], color: '#e76624', dash: true }] });
  ivReference = ivReference || await window.propagonFile('../data/imt2030-reference.json').then(JSON.parse).catch(() => null);
  const nr = ivReference;
  const word = m => m == null ? '' : m ? '<span class="pill done">met</span>' : '<span class="pill wip">not met</span>';
  const full = x => { const y = nr && nr.rows[x.id]; return y ? `${y.value} ${word(y.met)}` : ''; };
  const body = r.rows.map(x => `<tr><td>${x.name}</td><td>${x.where}</td><td>${x.required} ${x.unit}</td>` +
    (x.met == null ? '<td><span class="pill">run it yourself</span></td>' : `<td><b>${x.value}</b> ${word(x.met)}</td>`) +
    (nr ? `<td>${full(x)}</td>` : '') + '</tr>').join('');
  $('iv-table').innerHTML = `<table><thead><tr><th>Requirement (ITU-R M.2576)</th><th>Where</th><th>Required</th><th>Your technology</th>${nr ? '<th>5G NR, full evaluation</th>' : ''}</tr></thead><tbody>${body}</tbody></table>`;
  $('iv-t3').textContent = `Compliance table: ${r.met} met, ${r.not_met} not met, ${r.open} not evaluated here`;
  $('iv-src').textContent = 'Requirements in the chart: ' + R.map((x, i) => `${i + 1} ${x.name}${x.direction ? ' ' + x.direction : ''}`).join(', ') +
    `. Peak rate after 3GPP TS 38.306, delays after TR 37.910. Propagon ${r.version}.`;
  ivReport = r.report; $('iv-dl1').disabled = false;
});
$('iv-dl1').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([ivReport], { type: 'text/html' })); a.download = 'imt2030_evaluation.html'; a.click();
  URL.revokeObjectURL(a.href);
});

// System 3.0 module 4: IMT-2030 (6G) evaluation and ns-3 export
// IM_EVAL / N3_EVAL: from docs/system-imt2030.json and docs/system-ns3.json of the simulator repository
const IM_EVAL = /*IM_EVAL*/{"rows":[{"kpi":"Average spectral efficiency, DL (bit/s/Hz/TRxP)","scenario":"Indoor Hotspot","case":"InH-7GHz-64T","requirement":27.0,"value":16.975,"met":false},{"kpi":"5th percentile user spectral efficiency, DL (bit/s/Hz)","scenario":"Indoor Hotspot","case":"InH-7GHz-64T","requirement":0.9,"value":0.678,"met":false},{"kpi":"Area traffic capacity, DL (Mbit/s/m2, 400 MHz)","scenario":"Indoor Hotspot","case":"InH-7GHz-64T","requirement":40.0,"value":13.58,"met":false},{"kpi":"Average spectral efficiency, DL (bit/s/Hz/TRxP)","scenario":"Dense Urban","case":"DenseUrban-7GHz-128T","requirement":23.4,"value":19.307,"met":false},{"kpi":"5th percentile user spectral efficiency, DL (bit/s/Hz)","scenario":"Dense Urban","case":"DenseUrban-7GHz-128T","requirement":0.675,"value":0.631,"met":false},{"kpi":"5th percentile user data rate, DL (Mbit/s, 400 MHz)","scenario":"Dense Urban","case":"DenseUrban-7GHz-128T","requirement":300.0,"value":252.4,"met":false},{"kpi":"Average spectral efficiency, DL (bit/s/Hz/TRxP)","scenario":"Dense Urban","case":"DenseUrban-4GHz-128T","requirement":23.4,"value":19.765,"met":false},{"kpi":"5th percentile user spectral efficiency, DL (bit/s/Hz)","scenario":"Dense Urban","case":"DenseUrban-4GHz-128T","requirement":0.675,"value":0.712,"met":true},{"kpi":"5th percentile user data rate, DL (Mbit/s, 300 MHz)","scenario":"Dense Urban","case":"DenseUrban-4GHz-128T","requirement":300.0,"value":213.6,"met":false},{"kpi":"Average spectral efficiency, DL (bit/s/Hz/TRxP)","scenario":"Rural","case":"Rural-4GHz-128T","requirement":9.9,"value":19.121,"met":true},{"kpi":"5th percentile user spectral efficiency, DL (bit/s/Hz)","scenario":"Rural","case":"Rural-4GHz-128T","requirement":0.36,"value":0.547,"met":true},{"kpi":"Peak spectral efficiency, DL (bit/s/Hz)","scenario":"any","case":"NR maximum: 8 layers, 1024QAM","requirement":60.0,"value":58.43,"met":false},{"kpi":"Peak data rate, DL (Gbit/s over 600 MHz)","scenario":"any","case":"NR maximum: 8 layers, 1024QAM","requirement":36.0,"value":35.1,"met":false},{"kpi":"Peak spectral efficiency, UL (bit/s/Hz)","scenario":"any","case":"NR maximum: 4 layers, 256QAM","requirement":30.0,"value":25.0,"met":false},{"kpi":"Peak data rate, UL (Gbit/s over 600 MHz)","scenario":"any","case":"NR maximum: 4 layers, 256QAM","requirement":18.0,"value":15.0,"met":false},{"kpi":"Sensing: Detection probability","scenario":"Urban Macro","case":"Baseline 1, 9 TRPs","requirement":0.95,"value":0.996,"met":true},{"kpi":"Sensing: False alarm probability","scenario":"Urban Macro","case":"Baseline 1, 9 TRPs","requirement":0.05,"value":0.0,"met":true},{"kpi":"Sensing: Horizontal localization accuracy (m)","scenario":"Urban Macro","case":"Baseline 1, 9 TRPs","requirement":5.0,"value":0.838,"met":true},{"kpi":"Sensing: Vertical localization accuracy (m)","scenario":"Urban Macro","case":"Baseline 1, 9 TRPs","requirement":8.0,"value":0.377,"met":true},{"kpi":"Sensing: Velocity accuracy (m/s)","scenario":"Urban Macro","case":"Baseline 1, 9 TRPs","requirement":4.0,"value":0.616,"met":true},{"kpi":"Relative energy consumption, zero load (RU 0.0 %)","scenario":"Dense Urban","case":"TR 38.864 Set 1","requirement":null,"value":0.16,"met":null},{"kpi":"Relative energy consumption, very_low load (RU 1.8 %)","scenario":"Dense Urban","case":"TR 38.864 Set 1","requirement":null,"value":0.181,"met":null},{"kpi":"Relative energy consumption, low load (RU 7.0 %)","scenario":"Dense Urban","case":"TR 38.864 Set 1","requirement":null,"value":0.24,"met":null},{"kpi":"Relative energy consumption, light load (RU 24.3 %)","scenario":"Dense Urban","case":"TR 38.864 Set 1","requirement":null,"value":0.424,"met":null},{"kpi":"Peak spectral efficiency, DL (bit/s/Hz)","scenario":"any","case":"12 layers, 1024QAM (6G candidate)","requirement":60.0,"value":87.64,"met":true},{"kpi":"Peak data rate, DL (Gbit/s over 600 MHz)","scenario":"any","case":"12 layers, 1024QAM (6G candidate)","requirement":36.0,"value":52.6,"met":true},{"kpi":"Peak spectral efficiency, UL (bit/s/Hz)","scenario":"any","case":"4 layers, 1024QAM (6G candidate)","requirement":30.0,"value":31.25,"met":true},{"kpi":"Peak data rate, UL (Gbit/s over 600 MHz)","scenario":"any","case":"4 layers, 1024QAM (6G candidate)","requirement":18.0,"value":18.8,"met":true}]}/*END*/;
const N3_EVAL = /*N3_EVAL*/{"no-shadowing":{"percentiles":[5.0,10.0,25.0,50.0,75.0,90.0,95.0],"propagon_db":[-1.15,0.24,2.8,8.21,15.06,20.03,24.18],"ns3_db":[-1.79,-0.57,2.5,7.23,15.53,24.58,28.55],"n_ns3":420,"cdf":{"propagon":[-6.45,-3.29,-1.66,-0.78,-0.32,0.24,0.72,1.02,1.52,1.79,2.11,2.34,2.72,2.94,3.34,3.74,4.0,4.5,4.99,5.6,5.91,6.26,6.67,7.26,7.91,8.21,8.78,9.37,9.85,10.89,11.61,12.57,12.83,13.1,13.37,13.88,14.46,14.69,15.62,16.34,16.8,17.62,18.16,18.82,19.32,20.03,21.26,22.95,25.49,26.35,26.84],"ns3":[-4.91,-2.5,-2.18,-1.55,-1.11,-0.57,0.15,0.47,1.08,1.56,1.92,2.14,2.38,2.76,3.32,3.93,4.24,4.67,5.03,5.3,5.6,5.8,6.07,6.21,6.74,7.23,7.43,7.61,8.19,8.76,9.25,10.11,10.75,11.3,12.54,13.15,14.37,15.2,15.91,16.92,18.07,18.81,19.63,20.79,22.84,24.58,25.78,27.54,29.46,36.18,42.22]}},"shadowing":{"percentiles":[5.0,10.0,25.0,50.0,75.0,90.0,95.0],"propagon_db":[-1.66,-0.27,2.43,7.46,15.38,20.85,24.33],"ns3_db":[-1.37,0.06,3.18,8.03,15.19,23.89,30.17],"n_ns3":420,"cdf":{"propagon":[-5.61,-2.99,-2.07,-1.21,-0.77,-0.27,0.12,0.44,0.85,1.24,1.59,1.83,2.18,2.62,2.93,3.37,3.8,4.22,4.65,5.02,5.39,5.85,6.2,6.62,7.02,7.46,8.02,8.55,9.17,9.58,10.11,10.74,11.37,12.1,12.84,13.4,14.25,14.89,15.63,16.48,17.18,17.9,18.52,19.06,19.87,20.85,22.0,23.52,25.33,26.31,26.94],"ns3":[-6.61,-2.71,-1.71,-1.21,-0.69,0.06,0.57,1.07,1.33,1.88,2.24,2.77,3.08,3.31,3.56,3.92,4.37,4.68,4.96,5.41,5.77,6.3,6.79,7.18,7.55,8.03,8.36,9.09,9.54,10.08,10.59,11.06,11.54,12.25,12.76,13.45,14.03,14.79,15.63,16.46,17.5,18.44,19.66,21.17,22.47,23.89,26.68,28.95,31.3,35.06,46.42]}}}/*END*/;
function sxScore() {
  if (!IM_EVAL) return;
  const fmtv = v => v == null ? '' : (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : +v.toPrecision(3));
  const rows = IM_EVAL.rows.map(r => `<tr><td>${r.kpi}</td><td>${r.scenario}</td><td>${r.case}</td><td>${r.requirement == null ? '' : r.requirement}</td>` +
    `<td><b>${fmtv(r.value)}</b></td><td>${r.met == null ? '-' : r.met ? '<span class="pill done">met</span>' : '<span class="pill">not met</span>'}</td></tr>`).join('');
  $('sx-score').innerHTML = `<table><thead><tr><th>Requirement (TR 38.914)</th><th>Scenario</th><th>Propagon case</th><th>Required</th><th>Propagon</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
}
sxScore();
runner('sx-run', async () => {
  const r = await sysCall('imt2030_check', { fc_ghz: num('sx-fc'), ports: num('sx-ports'), layers: num('sx-layers'), ues: num('sx-ues'),
    slots: num('sx-slots'), peak_layers: num('sx-pl'), peak_qm: num('sx-pq'), peak_bw: 100, seed: num('sx-seed') });
  const blue = '#338ced', orange = '#e76624', green = '#00a888', grey = '#9aa3ae';
  kpi('sx-kpi', [[r.avg + ' bit/s/Hz', `average SE per TRxP (required ${r.req.avg})`], [r.p5 + ' bit/s/Hz', `5th percentile user SE (required ${r.req.p5})`],
    [r.derived.area_traffic_capacity_mbps_m2 + ' Mbit/s/m²', `area traffic capacity over 400 MHz (required ${r.req.atc})`],
    [r.peak.DL.peak_se + ' / ' + r.peak.UL.peak_se, 'peak SE DL / UL, bit/s/Hz (required 60 / 30)'], [r.mean_layers, 'layers per slot'],
    [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  lineChart($('sx-c1'), { xLabel: 'User spectral efficiency (bit/s/Hz)', yLabel: 'CDF', unit: 'bit/s/Hz', yRange: [0, 1], directLabels: false,
    series: [{ name: `${r.case}, ${r.n_ues} users`, x: r.cdf.x, y: r.cdf.y, color: blue },
             { name: `5th percentile required: ${r.req.p5}`, x: [r.req.p5, r.req.p5], y: [0, 1], color: orange, dash: true }] });
  $('sx-t1').textContent = `User spectral efficiency, ${r.case} (${r.fc_ghz} GHz, ${r.ports} ports, up to ${r.layers} layers)`;
  const R = r.rows.filter(x => x.requirement);
  lineChart($('sx-c2'), { xLabel: 'Requirement (numbered below the charts)', yLabel: 'Propagon / required', unit: '', xRange: [0.5, R.length + 0.5],
    yRange: [0, Math.max(1.3, ...R.map(x => 1.1 * x.value / x.requirement))], directLabels: false,
    series: [{ name: 'Propagon / required', x: R.map((x, i) => i + 1), y: R.map(x => x.value / x.requirement), stems: true, color: green },
             { name: 'Requirement met at 1', x: [0.5, R.length + 0.5], y: [1, 1], color: grey, dash: true }] });
  $('sx-t2').textContent = `Against the requirements: ${R.filter(x => x.met).length} of ${R.length} met`;
  $('sx-src').textContent = 'Requirements: ' + R.map((x, i) => `${i + 1} ${x.kpi.split(' (')[0]}`).join(', ') + '. ' + `Indoor hotspot of TR 38.914 (IMT-2020 layout kept), ${r.ports}-port BS (TXRUs of one element), 4-port UEs, ${r.slots} slots of 20 MHz simulated; ` +
    `data rates and capacity over the 400 MHz aggregated bandwidth. Peak rate by TS 38.306 clause 4.1.2 (R max 948/1024, overhead 0.14 DL / 0.08 UL, ${r.peak.DL.n_prb} PRBs of 100 MHz at 30 kHz; 600 MHz for the rate). ` +
    `Initial BLER ${r.bler}. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

let n3Files = null;
function n3Download(name, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
  a.download = name; document.body.appendChild(a); a.click(); a.remove();
}
$('n3-dl1').addEventListener('click', () => n3Files && n3Download('scenario.txt', n3Files.scenario));
$('n3-dl2').addEventListener('click', () => n3Files && n3Download('propagon-network.cc', n3Files.program));
runner('n3-run', async () => {
  const sh = $('n3-sf').value === 'on';
  const r = await sysCall('ns3_export', { per_cell: num('n3-n'), shadowing: sh, realizations: num('n3-real'), seed: num('n3-seed') });
  n3Files = { scenario: r.scenario, program: r.program };
  $('n3-dl1').disabled = false; $('n3-dl2').disabled = false;
  const blue = '#338ced', orange = '#e76624', grey = '#9aa3ae';
  const ref = N3_EVAL && N3_EVAL[sh ? 'shadowing' : 'no-shadowing'];
  const q = r.percentiles, i50 = q.indexOf(50), i5 = q.indexOf(5);
  kpi('n3-kpi', [[r.n_cells, 'cells'], [r.n_ues, 'users exported'], [r.propagon_db[i5] + ' / ' + r.propagon_db[i50] + ' dB', 'Propagon 5 % / median SINR'],
    ref ? [ref.ns3_db[i5] + ' / ' + ref.ns3_db[i50] + ' dB', 'ns-3 5 % / median SINR (documented run)'] : ['-', 'ns-3'],
    [(r.scenario.length / 1024).toFixed(1) + ' kB', 'scenario file'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const xs = [], ys = [];
  const S = [0, 1, 2].map(() => ({ x: [], y: [] }));
  r.ues.x.forEach((x, k) => { const s = r.ues.serving[k] % 3; S[s].x.push(x); S[s].y.push(r.ues.y[k]); });
  r.cells.forEach(c => { xs.push(c.x); ys.push(c.y); });
  lineChart($('n3-c1'), { xLabel: 'x (m)', yLabel: 'y (m)', unit: 'm', directLabels: false,
    series: [...S.map((s, k) => ({ name: `Users of sector ${k + 1} of their site`, x: s.x, y: s.y, scatter: true, color: [blue, orange, '#00a888'][k] })),
             { name: 'Sites', x: xs, y: ys, scatter: true, color: '#ffffff' }] });
  $('n3-t1').textContent = `${r.n_cells} sectors on 7 sites and ${r.n_ues} outdoor users (colour: sector of the serving site)`;
  const pc = Array.from({ length: 51 }, (_, k) => k / 50);
  const ser = [{ name: `Propagon, ${r.realizations} draws (this run)`, x: r.cdf, y: pc, color: blue }];
  if (ref) ser.push({ name: `ns-3 5G-LENA, ${ref.n_ns3} users (documented run)`, x: ref.cdf.ns3, y: pc, color: orange });
  if (ref) ser.push({ name: 'Propagon, documented run', x: ref.cdf.propagon, y: pc, color: grey, dash: true });
  lineChart($('n3-c2'), { xLabel: 'Downlink SINR, all cells transmitting (dB)', yLabel: 'CDF', unit: 'dB', yRange: [0, 1], directLabels: false, series: ser });
  $('n3-t2').textContent = `Downlink SINR at full load, shadow fading ${sh ? 'on' : 'off'}: Propagon and ns-3`;
  $('n3-file').textContent = r.scenario.split('\n').slice(0, 40).join('\n') + '\n…';
  $('n3-src').textContent = `ns-3 reports the SINR of its downlink control channel (sent by every cell in every slot, so all cells interfere, as in Propagon's full-load SINR). ` +
    `ns-3 draws its own LOS states and fading, so the comparison is between distributions, not user by user. Run: ./ns3 run "propagon-network --scenario=scenario.txt --output=results.txt" ` +
    `in ns-3.49 with 5G-LENA v5.3. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// System 3.1: ray-traced networks and the batched loop
runner('rn-run', async () => {
  const r = await sysCall('rt_network', { blocks: num('rn-blocks'), sites: num('rn-sites'), users: num('rn-n'),
    power: $('rn-pw').value, slots: num('rn-slots'), seed: num('rn-seed') });
  const M = r.map.summary;
  kpi('rn-kpi', [[r.n_cells, 'cells'], [r.users, 'users on the streets'], [(100 * r.los).toFixed(0) + ' %', 'users in LOS of their cell'],
    [r.rt.cell + ' / ' + r.umi.cell + ' Mbps', 'cell throughput: ray-traced / UMi'], [r.rt.p5 + ' / ' + r.umi.p5 + ' Mbps', '5 % user: ray-traced / UMi'],
    [M.sinr_db_median.toFixed(1) + ' dB', 'median map SINR'], [r.trace_s + ' s', 'ray tracing'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const polys = r.buildings;
  heatmap($('rn-c1'), { z: r.map.z, x: r.map.x, y: r.map.y, xLabel: 'x (m)', yLabel: 'y (m)', unit: 'dB', polys,
    points: { x: r.sites.x, y: r.sites.y, name: 'Sites' } });
  $('rn-t1').textContent = `Ray-traced downlink SINR at 1.5 m, all ${r.n_cells} cells transmitting (outline: buildings)`;
  lineChart($('rn-c2'), { xLabel: 'User throughput (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1], directLabels: false, series: [
    { name: 'Ray-traced channels', x: r.cdf_rt.x, y: r.cdf_rt.y },
    { name: 'TR 38.901 UMi, same sites and users', x: r.cdf_umi.x, y: r.cdf_umi.y, dash: true, color: '#e76624' }] });
  lineChart($('rn-c3'), { xLabel: 'Effective SINR (dB)', yLabel: 'MCS', directLabels: false, series: [
    { name: 'MCS chosen by outer-loop link adaptation', x: r.la.x, y: r.la.y, scatter: true }] });
  heatmap($('rn-c4'), { z: r.grid.z, x: r.grid.z[0].map((_, i) => i), y: r.grid.z.map((_, i) => i), xLabel: 'Slot', yLabel: 'Resource block group', unit: '' });
  $('rn-t4').textContent = `Scheduling grid of the busiest cell (${r.grid.n_users} users, colour: user)`;
  $('rn-src').textContent = `Ray tracing: two reflections and edge diffraction at 3.5 GHz, 2x2 cross-polarized sector arrays with 10° downtilt, ` +
    `${r.slots} slots, ${r.power === 'fair' ? 'proportional-fair power control' : 'equal power per resource block'}. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

runner('bt-run', async () => {
  const r = await sysCall('batched_check', { drops: num('bt-drops'), ues_per_cell: num('bt-n'), slots: num('bt-slots'), seed: num('bt-seed') });
  const mc = r.rows.reduce((a, q) => Math.min(a, q.corr), 1);
  kpi('bt-kpi', [[r.drops + ' x ' + r.cells, 'drops x cells'], [r.users, 'users per drop'], [mc.toFixed(4), 'lowest per-user correlation'],
    [r.t_batched + ' s', 'batched loop, all drops'], [r.t_reference + ' s', 'reference loop, one drop at a time']]);
  $('bt-tab').innerHTML = '<thead><tr><th>Drop</th><th>Cell throughput, batched / reference (Mbit/s)</th><th>5 % user (Mbit/s)</th><th>Initial BLER</th><th>Per-user correlation</th></tr></thead><tbody>' +
    r.rows.map(q => `<tr><td>${q.drop}</td><td>${q.cell_b} / ${q.cell_r}</td><td>${q.p5_b} / ${q.p5_r}</td><td>${q.bler_b} / ${q.bler_r}</td><td>${q.corr}</td></tr>`).join('') + '</tbody>';
  const hi = Math.max(...r.scatter.x, ...r.scatter.y);
  lineChart($('bt-c1'), { xLabel: 'Reference loop (Mbit/s)', yLabel: 'Batched loop (Mbit/s)', unit: 'Mbit/s', directLabels: false, series: [
    { name: 'Users', x: r.scatter.x, y: r.scatter.y, scatter: true },
    { name: 'Equal', x: [0, hi], y: [0, hi], dash: true, color: '#9aa3ae' }] });
  lineChart($('bt-c2'), { xLabel: 'User throughput (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1], directLabels: false, series: [
    { name: 'Batched', x: r.cdf_b.x, y: r.cdf_b.y }, { name: 'Reference', x: r.cdf_r.x, y: r.cdf_r.y, dash: true, color: '#e76624' }] });
  $('bt-src').textContent = `21-cell urban micro (200 m, 3.5 GHz, 20 MHz), ${r.slots} slots, proportional fair, NumPy in your browser. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

// System 3.2: Poisson networks, planning, carriers, sidelink, edge computing
const PAL6 = ['#338ced', '#e76624', '#00a888', '#c9a227', '#a05ad6', '#e0457b'];
runner('pp-run', async () => {
  const r = await sysCall('ppp_check', { alpha: num('pp-alpha'), density: num('pp-lam'), noise: $('pp-noise').value,
    shadow: num('pp-sh'), drops: num('pp-n'), seed: num('pp-seed') });
  kpi('pp-kpi', [[r.p0.toFixed(3), 'P[SINR > 0 dB], Poisson'], [r.p0_hex.toFixed(3), 'P[SINR > 0 dB], hexagonal'],
    [r.max_error.toFixed(3), 'closed form vs Monte Carlo, largest gap'],
    [r.mean_rate !== null ? r.mean_rate + ' bit/s/Hz' : '-', 'mean rate (closed form)'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  lineChart($('pp-c1'), { xLabel: 'SINR threshold T (dB)', yLabel: 'P[SINR > T]', yRange: [0, 1], directLabels: false, series: [
    { name: 'Closed form, Poisson sites', x: r.T, y: r.closed },
    { name: `Monte Carlo, Poisson sites (${r.drops} drops)`, x: r.T, y: r.mc, scatter: true, color: '#e76624' },
    { name: 'Monte Carlo, hexagonal sites of the same density', x: r.T, y: r.hex, dash: true, color: '#00a888' }] });
  const D = r.drop, S = PAL6.map(() => ({ x: [], y: [] }));
  D.ue_x.forEach((x, k) => { S[D.cell[k]].x.push(x); S[D.cell[k]].y.push(D.ue_y[k]); });
  lineChart($('pp-c2'), { xLabel: 'x (m)', yLabel: 'y (m)', unit: 'm', directLabels: false, series: [
    ...S.map((s, k) => ({ name: 'Users (colour: serving site)', x: s.x, y: s.y, scatter: true, color: PAL6[k], hideLegend: k > 0 })),
    { name: 'Sites', x: D.bs_x, y: D.bs_y, scatter: true, color: '#ffffff' }] });
  $('pp-src').textContent = `Path-loss exponent ${r.alpha}, ${r.density} sites per km², Rayleigh fading, ${r.shadow} dB shadowing, ` +
    `nearest (strongest mean power) site serves. Closed form after Andrews, Baccelli and Ganti (2011). Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

runner('pl-run', async () => {
  const r = await sysCall('network_plan', { rings: num('pl-rings'), channels: num('pl-ch'), steps: num('pl-steps'), seed: num('pl-seed') });
  const P = r.pci.plan, Q = r.pci.random, s = r.sinr;
  kpi('pl-kpi', [[r.neighbours.relations, 'neighbour relations'], [r.neighbours.mean_neighbours.toFixed(1), 'neighbours per cell'],
    [P.collisions + ' / ' + P.confusions, 'PCI collisions / confusions'], [P.mod3_weight + ' / ' + Q.mod3_weight, 'mod-3 clash weight: plan / random'],
    [s.plan.p5 + ' / ' + s.reuse1.p5 + ' dB', '5 % SINR: plan / reuse 1'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const S = PAL6.slice(0, r.channels).map(() => ({ x: [], y: [] }));
  r.cells.forEach(c => { S[c.ch].x.push(c.x); S[c.ch].y.push(c.y); });
  lineChart($('pl-c1'), { xLabel: 'x (m)', yLabel: 'y (m)', unit: 'm', directLabels: false,
    series: S.map((q, k) => ({ name: `Channel ${k + 1}`, x: q.x, y: q.y, scatter: true, color: PAL6[k] })) });
  lineChart($('pl-c2'), { xLabel: 'Downlink SINR, all cells loaded (dB)', yLabel: 'CDF', unit: 'dB', yRange: [0, 1], directLabels: false, series: [
    { name: 'Reuse 1 (one channel)', x: s.reuse1.cdf.x, y: s.reuse1.cdf.y, color: '#9aa3ae' },
    { name: `Sector pattern (${r.channels} channels)`, x: s.sector.cdf.x, y: s.sector.cdf.y, dash: true, color: '#e76624' },
    { name: 'Planned (annealing)', x: s.plan.cdf.x, y: s.plan.cdf.y, color: '#338ced' }] });
  $('pl-tab').innerHTML = '<thead><tr><th>Cell</th><th>PCI</th><th>Channel</th></tr></thead><tbody>' +
    r.cells.slice(0, 21).map((c, k) => `<tr><td>${k + 1}</td><td>${c.pci}</td><td>${c.ch + 1}</td></tr>`).join('') + '</tbody>';
  $('pl-src').textContent = `Hexagonal TR 38.901 urban macro (500 m, 3 sectors per site), neighbours within 6 dB of the serving cell, ` +
    `PCI = 3 N_ID(1) + N_ID(2) (TS 38.211), objective: sum of log2 SINR over users (${r.steps} annealing steps). Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

runner('ka-run', async () => {
  const mode = $('ka-mode').value;
  const r = await sysCall('carrier_check', { mode, share: num('ka-share'), joint: $('ka-joint').value, per_cell: num('ka-n'), slots: num('ka-slots'), seed: num('ka-seed') });
  if (mode === 'ca') {
    const a = r.single, b = r.ca;
    kpi('ka-kpi', [[a.mean + ' → ' + b.mean + ' Mbps', 'mean user throughput, 1 → 2 carriers'], [a.p5 + ' → ' + b.p5 + ' Mbps', '5 % user'],
      [b.legacy_users ? b.legacy_users.mean + ' Mbps' : '-', 'users without CA, mean'], [b.per_carrier_cell.join(' + ') + ' Mbps', 'cell throughput per carrier'],
      [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
    const ser = [{ name: 'One carrier (3.5 GHz)', x: r.cdf_a.x, y: r.cdf_a.y, color: '#9aa3ae' }];
    if (r.cdf_capable) ser.push({ name: 'Two carriers, CA users', x: r.cdf_capable.x, y: r.cdf_capable.y, color: '#338ced' });
    if (r.cdf_legacy) ser.push({ name: 'Two carriers, users without CA', x: r.cdf_legacy.x, y: r.cdf_legacy.y, dash: true, color: '#e76624' });
    lineChart($('ka-c1'), { xLabel: 'User throughput (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1], directLabels: false, series: ser });
    const X = { a: [[], []], b: [[], []] };
    r.scatter.x.forEach((x, k) => { const q = r.scatter.ca[k] ? X.a : X.b; q[0].push(x); q[1].push(r.scatter.y[k]); });
    const hi = Math.max(...r.scatter.y);
    lineChart($('ka-c2'), { xLabel: 'One carrier (Mbit/s)', yLabel: 'Two carriers (Mbit/s)', unit: 'Mbit/s', directLabels: false, series: [
      { name: 'CA user', x: X.a[0], y: X.a[1], scatter: true, color: '#338ced' }, { name: 'User without CA', x: X.b[0], y: X.b[1], scatter: true, color: '#e76624' },
      { name: 'Equal', x: [0, hi], y: [0, hi], dash: true, color: '#9aa3ae' }] });
    $('ka-t2').textContent = 'Each user with one carrier and with two';
    $('ka-src').textContent = `21-cell urban micro (200 m), 20 MHz at 3.5 GHz (primary) + 20 MHz at 2.1 GHz, ${Math.round(100 * r.share)} % of users CA-capable, ` +
      `${r.joint === 'joint' ? 'joint proportional-fair scheduling across carriers' : 'an independent scheduler per carrier'}, ${r.slots} slots. Propagon ${r.version}, Propagon System ${r.system_version}.`;
  } else {
    const s = r.summary;
    kpi('ka-kpi', [[s.mcg.mean + ' / ' + s.dc.mean + ' Mbps', 'mean: macro only / dual connectivity'], [s.best_layer.p5 + ' / ' + s.dc.p5 + ' Mbps', '5 % user: best layer / DC'],
      [(100 * r.info.share_on_scg).toFixed(0) + ' %', 'users better on the small cells'], [r.gain_p50 + 'x', 'split bearer gain (median, 4 Mbit file)'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
    lineChart($('ka-c1'), { xLabel: 'User throughput (Mbit/s)', yLabel: 'CDF', unit: 'Mbit/s', yRange: [0, 1], directLabels: false, series: [
      { name: 'Macro layer only (2.1 GHz)', x: r.cdf_mcg.x, y: r.cdf_mcg.y, color: '#9aa3ae' },
      { name: 'Better single layer per user', x: r.cdf_best.x, y: r.cdf_best.y, dash: true, color: '#e76624' },
      { name: 'Dual connectivity', x: r.cdf_dc.x, y: r.cdf_dc.y, color: '#338ced' }] });
    lineChart($('ka-c2'), { xLabel: 'Small-cell SINR minus macro SINR (dB)', yLabel: 'Share sent on the small cell', yRange: [0, 1], directLabels: false, series: [
      { name: 'Split bearer, optimal share', x: r.split.x, y: r.split.y, scatter: true }] });
    $('ka-t2').textContent = 'Split bearer: share of a file sent on the small-cell leg';
    $('ka-src').textContent = `7-site TR 38.901 urban macro at 2.1 GHz (master) + 2 small cells per macro cell at 3.5 GHz, 30 dBm (secondary), ${r.slots} slots, ` +
      `5 ms between the nodes for the split bearer. Propagon ${r.version}, Propagon System ${r.system_version}.`;
  }
});

runner('vx-run', async () => {
  const r = await sysCall('sidelink_check', { density: num('vx-act'), period: num('vx-per'), duration: num('vx-dur'), seed: num('vx-seed') });
  const a = r.sensing.summary, b = r.random.summary;
  kpi('vx-kpi', [[a.vehicles, 'vehicles on 2 km'], [a.prr_300_320 + ' / ' + b.prr_300_320, 'PRR at 300-320 m: sensing / random'],
    [a.collision + ' / ' + b.collision, 'share lost to collisions'], [a.pir_mean_ms + ' ms', 'mean inter-reception time (sensing)'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const ser = [{ name: 'Sensing-based selection', x: r.edges, y: r.sensing.prr, color: '#338ced' },
    { name: 'Random selection', x: r.edges, y: r.random.prr, dash: true, color: '#e76624' }];
  if (r.period === 50 && Math.abs(r.active - 0.5) < 1e-6) ser.push({ name: 'TR 38.885 companies at 300-320 m (range)', x: [310, 310], y: [0.8472, 0.9974], color: '#9aa3ae' });
  lineChart($('vx-c1'), { xLabel: 'Distance between vehicles (m)', yLabel: 'Packet reception ratio', unit: 'm', yRange: [0.5, 1], directLabels: false, series: ser });
  $('vx-src').textContent = `TR 37.885 highway (3 + 3 lanes, 2 km wrapped, 140 km/h), 6 GHz, 20 MHz, 30 kHz, ${r.period} ms between packets of 800 or 1200 bytes, ` +
    `${Math.round(100 * r.active)} % of vehicles transmitting, TR 37.885 V2V channel with vehicle blockage, sensing per TS 38.214 8.1.4. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});

runner('me-run', async () => {
  const r = await sysCall('mec_check', { rate: num('me-rate'), kbits: num('me-kb'), server_ghz: num('me-ghz'), backhaul: num('me-bh'), seed: num('me-seed') });
  const P = r.policies, L = P['Local'], E = P['All to the edge'], B = P['Best response'];
  kpi('me-kpi', [[L.mean_ms + ' ms', 'mean latency, local'], [E.mean_ms + ' ms', 'all to the edge'], [B.mean_ms + ' ms', 'best response'],
    [(100 * B.edge_share).toFixed(0) + ' %', 'tasks offloaded (best response)'], [B.energy_mj + ' mJ', 'device energy per task (best response)']]);
  lineChart($('me-c1'), { xLabel: 'Task latency (ms)', yLabel: 'CDF', unit: 'ms', yRange: [0, 1], xLog: true, directLabels: false, series: Object.entries(P).map(([k, v], i) => (
    { name: k, x: v.cdf.x, y: v.cdf.y, color: ['#9aa3ae', '#e76624', '#338ced'][i], dash: i === 1 })) });
  $('me-tab').innerHTML = '<thead><tr><th>Policy</th><th>Mean (ms)</th><th>95 % (ms)</th><th>Offloaded</th><th>Device energy (mJ)</th></tr></thead><tbody>' +
    Object.entries(P).map(([k, v]) => `<tr><td>${k}</td><td>${v.mean_ms}</td><td>${v.p95_ms}</td><td>${(100 * v.edge_share).toFixed(0)} %</td><td>${v.energy_mj}</td></tr>`).join('') + '</tbody>';
  $('me-src').textContent = `${r.users} users on a 21-cell urban micro network (100 MHz at 3.5 GHz), Poisson tasks, uplink with TS 38.213-style power control, ` +
    `one server per site, queues simulated task by task. Propagon ${r.version}, Propagon System ${r.system_version}.`;
});
