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

// --- Module 2: channel coding ------------------------------------------------------------------
const MANY = ['#338ced', '#e76624', '#00a888', '#fbb315', '#9b8cff', '#ff6b6b', '#5fd3a5', '#c8a24a', '#cfd6df', '#8fb37a'];
const dB = v => (v == null ? 'n/a' : v.toFixed(2) + ' dB');
const CD_DEFAULTS = { ldpc: [500, 0.5], dci: [40, 0.5], uci: [40, 0.3], rm: [11, 0.25] };
$('cd-kind').addEventListener('change', () => { const [k, r] = CD_DEFAULTS[$('cd-kind').value]; $('cd-k').value = k; $('cd-rate').value = r; });

runner('cd-run', async () => {
  const kind = $('cd-kind').value;
  const r = await linkCall('coding', { kind, k: num('cd-k'), rate: num('cd-rate'), al: parseInt($('cd-al').value),
    list_size: parseInt($('cd-list').value), iters: num('cd-iter'), blocks: num('cd-n'), seed: num('cd-seed') });
  const k = r.kpi, best = r.curves.reduce((a, c) => (c.s10 != null && (a == null || c.s10 < a) ? c.s10 : a), null);
  const head = kind === 'ldpc' ? [['BG' + k.bg + ' · Z = ' + k.Z, 'base graph, lifting size'], [k.C, 'code block' + (k.C > 1 ? 's' : '') + ', CRC' + k.crc],
      [k.K + ' / ' + k.N, 'K / N per block (' + k.filler + ' filler)'], [k.E, 'bits sent per block']]
    : kind === 'rm' ? [['(32, ' + r.k + ')', 'Reed-Muller code'], [r.n, 'coded bits']]
    : [['N = ' + k.N, 'mother code'], ['K = ' + k.K, 'with CRC-' + k.crc + (k.pc ? ' + ' + k.pc + ' PC bits' : '')], [k.E, 'coded bits (' + k.mode + ')']];
  kpi('cd-kpi', [...head, [r.rate.toFixed(3), 'code rate k / n'],
    ...r.curves.map(c => [dB(c.s10), 'at 10 % BLER, ' + c.name]), [dB(r.na10), 'finite-length bound at 10 %'],
    [best != null && r.na10 != null ? (best - r.na10).toFixed(2) + ' dB' : 'n/a', 'gap to the bound'], [dB(r.cap), 'capacity limit'],
    [r.ms + ' ms', 'run time, ' + r.blocks + ' blocks per SNR'], ['Link ' + r.version, 'Propagon Link']]);
  const lo = Math.max(1e-4, 0.3 / r.blocks);
  const short = c => ({ bp: 'BP', nms: 'min-sum', ml: 'ML', 1: 'SC' }[c.id] || 'list ' + c.id);
  const ser = r.curves.map((c, i) => ({ name: short(c), x: c.snr, y: c.bler, markers: true, color: MANY[i] }));
  const keep = r.na.map(v => v >= lo / 2);
  ser.push({ name: 'bound', x: r.na_snr.filter((_, j) => keep[j]), y: r.na.filter((_, j) => keep[j]), dash: true, color: '#9aa3ae' });
  ser.push({ name: 'capacity', x: [r.cap, r.cap], y: [lo, 1], dash: true, color: '#fbb315' });
  const xs = [r.snr_range[0], r.snr_range[1]];
  lineChart($('cd-c1'), { xLabel: 'Es/N0 (dB)', yLabel: 'Block error rate', yLog: true, yRange: [lo, 1], xRange: [Math.min(xs[0], r.cap - 0.5), xs[1]], series: ser });
  const st = r.struct;
  if (st.type === 'bg') {
    $('cd-t2').textContent = `Base graph ${k.bg} at Z = ${k.Z}: the ${k.rows} of ${st.rows_all} check rows in use (grey: no edge, colour: circulant shift)`;
    const top = Math.max(...st.z.flat().filter(v => v != null));
    heatmap($('cd-c2'), { z: st.z, x: st.x, y: st.y, xLabel: 'Variable node block (column)', yLabel: 'Check row', unit: '', floor: top, nullLabel: 'no edge' });
  } else if (st.type === 'polar') {
    $('cd-t2').textContent = `Polar code N = ${k.N}: role of every bit index against its reliability (Table 5.3.1.2-1)`;
    const col = { frozen: '#3a3f47', payload: '#338ced', CRC: '#e76624', 'parity check (PC)': '#00a888', 'frozen by rate matching': '#ff6b6b' };
    lineChart($('cd-c2'), { xLabel: 'Bit index in u', yLabel: 'Reliability rank', xRange: [0, k.N - 1], yRange: [0, k.N - 1],
      series: st.groups.map(g => ({ name: g.name, x: g.x, y: g.y, scatter: true, color: col[g.name] })) });
  } else {
    $('cd-t2').textContent = `Basis sequences M(i, n) of the (32, ${r.k}) code (Table 5.3.3.3-1)`;
    heatmap($('cd-c2'), { z: st.z, x: st.x, y: st.y, xLabel: 'Basis sequence n', yLabel: 'Code bit i', unit: '', floor: 1.6 });
  }
});

const TP_DEFAULTS = { qam64: '0, 5, 10, 15, 20, 25', qam256: '1, 6, 11, 16, 21, 26', qam64LowSE: '0, 5, 10, 15, 20, 25' };
$('tp-table').addEventListener('change', () => { $('tp-mcs').value = TP_DEFAULTS[$('tp-table').value]; });

runner('tp-run', async () => {
  const r = await linkCall('coded', { bandwidth: $('tp-bw').value, table: $('tp-table').value, mcs_list: $('tp-mcs').value,
    channel: $('tp-model').value, ds_ns: num('tp-ds'), speed_kmh: num('tp-v'), rx: parseInt($('tp-rx').value),
    blocks: num('tp-n'), algorithm: $('tp-alg').value, seed: num('tp-seed') });
  const c = r.carrier, peak = Math.max(...r.rows.map(x => x.peak)), env = Math.max(...r.env);
  kpi('tp-kpi', [[c.n_rb, 'resource blocks'], [c.re_slot.toLocaleString(), 'resource elements per slot'], [c.slot_us + ' µs', 'slot'],
    [peak.toFixed(1) + ' Mbit/s', 'peak of the highest MCS'], [env.toFixed(1) + ' Mbit/s', 'best simulated throughput'],
    [r.blocks, 'slots per SNR (fewer once errors pile up)'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const lo = Math.max(1e-3, 0.5 / r.blocks);
  const name = x => 'MCS ' + x.mcs;
  const s1 = r.rows.map((x, i) => ({ name: name(x), x: x.snr.filter((_, j) => x.bler[j] > 0), y: x.bler.filter(v => v > 0), markers: true, color: MANY[i % MANY.length] }));
  const xr = [r.grid[0] - 1, r.grid[r.grid.length - 1] + 1];
  lineChart($('tp-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], xRange: xr, series: s1 });
  const top = peak * 1.15, sh = r.shannon.snr.map((x, j) => [x, r.shannon.mbps[j]]).filter(([x, y]) => y <= top && x >= xr[0] && x <= xr[1]);
  const s2 = r.rows.map((x, i) => ({ name: name(x), x: x.snr, y: x.tput, markers: true, color: MANY[i % MANY.length] }));
  s2.push({ name: 'envelope', x: r.grid, y: r.env, color: '#ffffff' });
  s2.push({ name: 'Shannon limit', x: sh.map(p => p[0]), y: sh.map(p => p[1]), dash: true, color: '#9aa3ae' });
  lineChart($('tp-c2'), { xLabel: 'SNR (dB)', yLabel: 'Throughput (Mbit/s)', unit: 'Mbit/s', yRange: [0, top], xRange: xr, series: s2 });
  $('tp-tab').innerHTML = '<table><thead><tr><th>MCS</th><th>Modulation</th><th>Code rate</th><th>Bits per RE</th><th>TBS (bits)</th><th>Code blocks</th><th>SNR at 10 % BLER</th><th>Peak (Mbit/s)</th></tr></thead><tbody>' +
    r.rows.map(x => `<tr><td>${x.mcs}</td><td>${x.mod}</td><td>${x.rate.toFixed(3)}</td><td>${x.se.toFixed(2)}</td><td>${x.tbs.toLocaleString()}</td><td>${x.C} · BG${x.bg}</td><td>${dB(x.s10)}</td><td>${x.peak.toFixed(2)}</td></tr>`).join('') + '</tbody></table>';
});
