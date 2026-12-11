// Wires the demo controls to Python functions in py/demos.py.
const { lineChart, heatmap } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);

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

runner('pl-run', async () => {
  const r = await pgCall('pathloss', { scenario: $('pl-scen').value, fc_ghz: num('pl-fc'), h_ut: num('pl-h') });
  lineChart($('pl-c1'), { xLog: true, xLabel: '2-D distance (m)', yLabel: 'Path loss (dB)', unit: 'dB', series: [
    { name: 'LOS', x: r.d, y: r.los }, { name: 'NLOS', x: r.d, y: r.nlos }, { name: 'Free space', x: r.d, y: r.fspl, dash: true, color: '#9aa3ae' }] });
  lineChart($('pl-c2'), { xLog: true, xLabel: '2-D distance (m)', yLabel: 'P(LOS)', yRange: [0, 1.02], series: [{ name: 'P(LOS)', x: r.d, y: r.p_los }] });
});

runner('dr-run', async () => {
  const r = await pgCall('drive', { scenario: $('dr-scen').value, fc_ghz: num('dr-fc'), speed: num('dr-v'), distance: num('dr-len'), start: num('dr-d'), seed: num('dr-seed') });
  kpi('dr-kpi', [[r.state, 'link state'], [r.loss_db + ' dB', 'path loss + shadowing'], [r.ds_ns + ' ns', 'rms delay spread'], [r.n_paths, 'paths'], [r.fd_max + ' Hz', 'max Doppler'], [r.n_snap, 'snapshots']]);
  lineChart($('dr-c1'), { xLabel: 'Position on track (m)', yLabel: 'Power (dB)', unit: 'dB', series: [
    { name: 'Narrowband', x: r.s, y: r.narrowband }, { name: 'Wideband', x: r.s, y: r.wideband }] });
  heatmap($('dr-c2'), { z: r.heatmap, x: r.f_mhz, y: r.hm_s, xLabel: 'Frequency offset (MHz)', yLabel: 'Position (m)', unit: 'dB', floor: 40 });
  lineChart($('dr-c3'), { xLabel: 'Excess delay (ns)', yLabel: 'Relative power (dB)', unit: 'dB', yRange: [Math.min(...r.pdp_db) - 3, 1], series: [{ name: 'Paths', x: r.pdp_tau, y: r.pdp_db, stems: true }] });
  lineChart($('dr-c4'), { xLabel: 'Doppler frequency (Hz)', yLabel: 'Relative power (dB)', unit: 'dB', yRange: [-50, 2], series: [{ name: 'Doppler', x: r.doppler_hz, y: r.doppler_db }] });
});

runner('an-run', async () => {
  const r = await pgCall('antenna', { rows: num('an-r'), cols: num('an-c'), element: $('an-e').value, tilt: num('an-t'), spacing: num('an-s') });
  kpi('an-kpi', [[r.peak + ' dBi', 'peak gain']]);
  lineChart($('an-c1'), { xLabel: 'Zenith angle (deg)', yLabel: 'Gain (dBi)', unit: 'dBi', yRange: [-40, Math.ceil(r.peak / 5) * 5 + 2], series: [{ name: 'Gain', x: r.theta, y: r.elevation }] });
  lineChart($('an-c2'), { xLabel: 'Azimuth (deg)', yLabel: 'Gain (dBi)', unit: 'dBi', yRange: [-40, Math.ceil(r.peak / 5) * 5 + 2], series: [{ name: 'Gain', x: r.phi, y: r.azimuth }] });
});

runner('ca-run', async () => {
  const r = await pgCall('calibration', { scenario: $('ca-scen').value, fc_ghz: num('ca-fc'), n_ue: num('ca-n') });
  const p = r.percentiles.map(v => v / 100);
  const med = m => r[m].propagon[9].toFixed(1) + (r[m].ref ? ' / ' + r[m].ref[9].toFixed(1) : '');
  kpi('ca-kpi', [[med('coupling_loss') + ' dB', 'median coupling loss, Propagon / 3GPP'], [med('geometry') + ' dB', 'median geometry'], [(100 * r.los_fraction).toFixed(0) + ' %', 'LOS users']]);
  const cdf = (id, m, xl, unit) => lineChart($(id), { xLabel: xl, yLabel: 'CDF', unit: '', yRange: [0, 1], series: [
    { name: 'Propagon', x: r[m].propagon, y: p }, ...(r[m].ref ? [{ name: '3GPP average', x: r[m].ref, y: p, dash: true, color: '#e76624' }] : [])] });
  cdf('ca-c1', 'coupling_loss', 'Coupling loss (dB)'); cdf('ca-c2', 'geometry', 'Geometry (dB)');
  cdf('ca-c3', 'ds', 'Delay spread (ns)'); cdf('ca-c4', 'asa', 'ASA (deg)');
});
