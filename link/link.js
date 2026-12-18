// Propagon Link demos: wires the controls to Python functions in py/link_demos.py.
const { lineChart, heatmap } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);

async function linkCall(fn, kwargs) {
  const py = await window.propagonRuntime();
  py.globals.set('_kw', py.toPy(kwargs));
  const out = py.runPython(`import json, link_demos; json.dumps(link_demos.${fn}(**_kw))`);
  return JSON.parse(out);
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

runner('lo-run', async () => {
  const [bw, scs] = $('lo-bw').value.split(',').map(Number);
  const ch = $('lo-model').value;
  const r = await linkCall('ofdm', { scheme: $('lo-mod').value, bandwidth_mhz: bw, scs_khz: scs, channel: ch, ds_ns: num('lo-ds'),
    speed_kmh: num('lo-v'), fc_ghz: num('lo-fc'), rx: parseInt($('lo-rx').value), window: num('lo-w'), snr_max: num('lo-snr'), seed: num('lo-seed') });
  const c = r.carrier;
  kpi('lo-kpi', [[c.n_rb, 'resource blocks'], [c.nfft, 'FFT points'], [c.fs_mhz + ' MHz', 'sample rate'], [c.cp.join(' / '), 'CP samples'],
    [r.fd_hz + ' Hz', 'max Doppler (' + (100 * r.fd_over_scs).toFixed(2) + ' % of SCS)'], [r.const.evm + ' %', 'EVM at ' + r.const.snr + ' dB'],
    [r.bits.toLocaleString(), 'bits per SNR'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon ' + r.pg_version]]);
  const C = window.PGCharts.PG_COLORS;
  const ser = [{ name: 'simulated', x: r.snr, y: r.ber, markers: true }, { name: 'exact AWGN', x: r.ref_snr, y: r.ref_awgn, dash: true, color: '#9aa3ae' }];
  if (r.ref_rayl) ser.push({ name: 'flat Rayleigh, 1 antenna', x: r.ref_snr, y: r.ref_rayl, dash: true, color: '#e76624' });
  const lo = Math.max(1e-6, Math.min(...r.ber.filter(v => v > 0), 1e-3) / 3);
  lineChart($('lo-c1'), { xLabel: 'SNR (dB)', yLabel: 'Bit error rate', yLog: true, yRange: [lo, 0.6], xRange: [0, Math.max(...r.snr_all)], series: ser });
  $('lo-t2').textContent = 'Equalised constellation at ' + r.const.snr + ' dB';
  lineChart($('lo-c2'), { xLabel: 'In-phase', yLabel: 'Quadrature', xRange: [-1.6, 1.6], yRange: [-1.6, 1.6], series: [
    { name: 'received', x: r.const.x, y: r.const.y, scatter: true, color: '#4a6ea8' }, { name: 'ideal', x: r.const.ix, y: r.const.iy, scatter: true, color: '#e76624' }] });
  $('lo-t3').textContent = `Spectrum: rectangular (out of band ${r.psd.oob0} dB) vs WOLA ${r.psd.w} samples (${r.psd.oob1} dB)`;
  lineChart($('lo-c3'), { xLabel: 'Frequency (MHz)', yLabel: 'PSD (dB)', unit: 'dB', yRange: [-100, 8], series: [
    { name: 'rectangular', x: r.psd.f, y: r.psd.p0 }, { name: 'WOLA', x: r.psd.f, y: r.psd.p1, color: '#5fd3a5' }] });
  heatmap($('lo-c4'), { z: r.hm.z, x: r.hm.x, y: r.hm.y, xLabel: 'OFDM symbol', yLabel: 'Frequency (MHz)', unit: 'dB', floor: 30 });
});
