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

// --- Module 3: reference signals ------------------------------------------------------------------
const RS_COLORS = { 0: '#0d1116', 1: '#2b3a4d', 2: '#338ced', 3: '#00a888', 4: '#9b8cff', 5: '#fbb315', 6: '#e76624', 7: '#68717d', 8: '#ff6b6b', 9: '#151b22' };
const SVGNS = 'http://www.w3.org/2000/svg';
const sv = (t, a, p) => { const e = document.createElementNS(SVGNS, t); for (const k in a) e.setAttribute(k, a[k]); p.appendChild(e); return e; };

function reMap(host, o) {                 // categorical RE grid: rows = subcarriers (lowest at the bottom), columns = symbols
  host.innerHTML = '';
  const rows = o.kinds.length, cols = o.kinds[0].length;
  const W = 640, m = { l: 70, r: 10, t: 8, b: 46 }, cw = (W - m.l - m.r) / cols;
  const ch = Math.max(5, Math.min(24, 380 / rows)), H = m.t + m.b + ch * rows;
  const wrap = document.createElement('div'); wrap.style.position = 'relative'; host.appendChild(wrap);
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': o.title || 'Resource elements' }, wrap);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++)
    sv('rect', { x: m.l + c * cw + 0.5, y: m.t + (rows - 1 - r) * ch + 0.5, width: cw - 1, height: ch - 1, fill: RS_COLORS[o.kinds[r][c]] }, svg);
  const nb = Math.round(rows / 12);
  for (let b = 0; b <= nb; b++) sv('line', { x1: m.l - 4, x2: W - m.r, y1: m.t + b * 12 * ch, y2: m.t + b * 12 * ch, stroke: '#cfd6df', 'stroke-width': 1.2, opacity: 0.55 }, svg);
  for (let c = 0; c < cols; c++) sv('text', { x: m.l + (c + 0.5) * cw, y: H - m.b + 16, 'text-anchor': 'middle', class: 'tick' }, svg).textContent = c;
  for (let b = 0; b < nb; b++) sv('text', { x: m.l - 8, y: m.t + (nb - b - 0.5) * 12 * ch + 4, 'text-anchor': 'end', class: 'tick' }, svg).textContent = 'PRB ' + (o.firstPrb + b);
  sv('text', { x: (m.l + W - m.r) / 2, y: H - 8, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = 'OFDM symbol in the slot (subcarriers upwards, 12 per PRB)';
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  svg.addEventListener('mousemove', ev => {
    const R = svg.getBoundingClientRect(), px = (ev.clientX - R.left) * W / R.width, py = (ev.clientY - R.top) * H / R.height;
    const c = Math.floor((px - m.l) / cw), r = rows - 1 - Math.floor((py - m.t) / ch);
    if (c < 0 || c >= cols || r < 0 || r >= rows) { tip.style.display = 'none'; return; }
    const k = 12 * o.firstPrb + r;
    tip.innerHTML = `Symbol ${c}, subcarrier ${k} (PRB ${Math.floor(k / 12)})<br><b>${o.names[o.kinds[r][c]] || ''}</b>`;
    tip.style.display = 'block'; tip.style.left = Math.min(ev.clientX - R.left + 14, R.width - 190) + 'px'; tip.style.top = (ev.clientY - R.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => tip.style.display = 'none');
}

$('rs-dir').addEventListener('change', () => {
  const dl = $('rs-dir').value === 'downlink';
  $('rs-s').value = dl ? 2 : 0; $('rs-l').value = dl ? 12 : 14;
  if (!dl && parseInt($('rs-lay').value) > 4) $('rs-lay').value = '4';   // a PUSCH carries up to 4 layers
  [...$('rs-lay').options].forEach(o => { o.disabled = !dl && parseInt(o.value) > 4; });
});

runner('rs-run', async () => {
  const r = await linkCall('refsig', { direction: $('rs-dir').value, bandwidth: $('rs-bw').value, mapping: $('rs-map').value,
    start: num('rs-s'), length: num('rs-l'), dmrs_type: parseInt($('rs-type').value), dmrs_len: parseInt($('rs-len').value),
    add_pos: parseInt($('rs-add').value), layers: parseInt($('rs-lay').value), enhanced: $('rs-enh').value === '1',
    ptrs: $('rs-pt').value, csi_row: parseInt($('rs-row').value), srs: $('rs-srs').value, cell_id: num('rs-id'),
    mcs: num('rs-mcs'), prbs: parseInt($('rs-prb').value), first_prb: num('rs-f') });
  if (r.error) {
    kpi('rs-kpi', [['Not allowed', r.error]]);
    ['rs-c1', 'rs-c2', 'rs-leg', 'rs-tab', 'rs-n2'].forEach(id => $(id).innerHTML = '');
    return;
  }
  const k = r.kpi, dl = r.link === 'downlink';
  const items = [[k.data_re.toLocaleString(), 'data REs of ' + k.alloc_re.toLocaleString() + ' (' + k.overhead + ' % reference signals)'],
    [k.n_dmrs_prb, 'N_DMRS^PRB (DM-RS REs per PRB for the TBS)'], [k.dmrs_symbols.join(', '), 'DM-RS symbols'],
    [k.tbs_cw.map(t => t.toLocaleString()).join(' + '), 'TBS at MCS ' + k.mcs + ', ' + k.layers + ' layer' + (k.layers > 1 ? 's' : '') +
      (k.cw_layers.length > 1 ? ' in two codewords of ' + k.cw_layers.join(' and ') + ' layers' : '') + ' (' + k.tbs0.toLocaleString() + ' without DM-RS)'],
    [(k.beta_db > 0 ? '+' : '') + k.beta_db + ' dB', 'DM-RS power boost (' + k.nodata + ' CDM group' + (k.nodata > 1 ? 's' : '') + ' without data)']];
  if (dl) items.push([k.ptrs_symbols.length ? k.ptrs_symbols.join(', ') : 'none', 'PT-RS symbols'], [k.csi_re ? k.csi_re.toLocaleString() : 'none', 'CSI-RS REs' + (k.csi_ports ? ' (' + k.csi_ports + (k.csi_ports > 1 ? ' ports)' : ' port)') : '')]);
  else items.push([k.srs_symbols.length ? k.srs_symbols.join(', ') : 'none', 'SRS symbols' + (k.srs_k0.length > 1 ? ' (start subcarriers ' + k.srs_k0.join(', ') + ')' : '')]);
  items.push(['0x' + k.cinit.toString(16), 'scrambling c_init'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']);
  kpi('rs-kpi', items);
  const names = Object.fromEntries(r.legend.map(([v, n]) => [v, n]));
  $('rs-t1').textContent = `Resource elements of the slot, PRB ${r.grid.first_prb}` + (r.grid.prbs > 1 ? ` to ${r.grid.first_prb + r.grid.prbs - 1}` : '') + (r.notes.length ? ' · ' + r.notes.join('; ') : '');
  reMap($('rs-c1'), { kinds: r.grid.kinds, firstPrb: r.grid.first_prb, names, title: 'Resource elements of the slot' });
  $('rs-leg').innerHTML = r.legend.map(([v, n, cnt]) => `<span style="display:inline-flex;align-items:center;gap:7px;margin:3px 16px 3px 0;font-size:13px;color:#c9ced6"><i style="display:inline-block;width:12px;height:12px;background:${RS_COLORS[v]};border:1px solid #ffffff30"></i>${n} · ${cnt.toLocaleString()}</span>`).join('');
  const p = r.papr, md = p.median, cut = a => a.map(v => (v > 0 ? v : NaN));
  $('rs-n2').textContent = `Median PAPR over 300 symbols at 4x oversampling: SRS ${md.srs} dB, DM-RS ${md.dmrs} dB, 64QAM data ${md.data} dB.`;
  lineChart($('rs-c2'), { xLabel: 'PAPR (dB)', yLabel: 'P(PAPR > x)', yLog: true, yRange: [3e-3, 1.2], xRange: [2, 13], series: [
    { name: 'SRS low-PAPR', x: p.levels, y: cut(p.srs), color: '#ff6b6b' },
    { name: 'DM-RS Gold', x: p.levels, y: cut(p.dmrs), color: '#338ced' },
    { name: '64QAM data', x: p.levels, y: cut(p.data), color: '#cfd6df', dash: true }] });
  $('rs-tab').innerHTML = '<table><thead><tr><th>Layer</th><th>DM-RS port</th><th>CDM group</th><th>&Delta; (subcarriers)</th><th>w<sub>f</sub>(k&prime;)</th><th>w<sub>t</sub>(l&prime;)</th><th>c_init, slot 0, symbol ' + k.dmrs_symbols[0] + '</th><th>REs in the slot</th></tr></thead><tbody>' +
    r.ports.map((x, i) => `<tr><td>${i}</td><td>${x.port}</td><td>${x.cdm}</td><td>${x.delta}</td><td>${x.wf}</td><td>${x.wt}</td><td>${x.cinit.toLocaleString()}</td><td>${x.re.toLocaleString()}</td></tr>`).join('') + '</tbody></table>';
});

// --- Module 4: receivers --------------------------------------------------------------------------
// first SNR where the BLER is at most 10 %, interpolated in log BLER from the point before it
const cross10 = (x, y) => { for (let i = 0; i < y.length; i++) if (y[i] <= 0.1) {
  if (i === 0) return -Infinity;
  const a = Math.log10(y[i - 1]), b = Math.log10(Math.max(y[i], 1e-3)); return x[i - 1] + (x[i] - x[i - 1]) * (a + 1) / (a - b); }
  return NaN; };
const dB1 = v => (v === -Infinity ? 'below range' : isFinite(v) ? v.toFixed(1) + ' dB' : 'not reached');

runner('rx-run', async () => {
  const [model, ds] = $('rx-model').value.split(',');
  const r = await linkCall('receivers', { what: $('rx-what').value, channel: model, ds_ns: parseFloat(ds), speed_kmh: num('rx-v'),
    mimo: $('rx-mimo').value, bandwidth: $('rx-bw').value, dmrs_type: parseInt($('rx-type').value), add_pos: parseInt($('rx-add').value),
    mcs: num('rx-mcs'), detector: $('rx-det').value, blocks: num('rx-n'), show_snr: num('rx-s') });
  if (r.error) { kpi('rx-kpi', [['Not allowed', r.error]]); ['rx-c1', 'rx-c2', 'rx-tab'].forEach(id => $(id).innerHTML = ''); return; }
  const e = r.est, sn = r.snap, i0 = e.snr.indexOf(sn.snr);
  const items = [[r.layers + ' × ' + r.rx, 'layers × receive antennas'], [r.dmrs.symbols.join(', '), 'DM-RS symbols (ports ' + r.dmrs.ports.join(', ') + ')'],
    [e.ls[i0].toFixed(1) + ' / ' + e.lmmse[i0].toFixed(1) + ' dB', 'NMSE of LS / LMMSE at ' + sn.snr + ' dB'],
    [(100 * (e.n0_ratio[i0] - 1)).toFixed(1) + ' %', 'noise variance estimate error at ' + sn.snr + ' dB']];
  const C1 = '#ff6b6b', C2 = '#338ced';
  if (r.link) {
    const k = r.link, c = k.curves;
    items.push([k.tbs.toLocaleString(), 'TBS at MCS ' + k.mcs + ' (Qm ' + k.qm + ', rate ' + k.rate + '/1024)'],
      [dB1(cross10(k.snr, c.perfect.bler)) + ' · ' + dB1(cross10(k.snr, c.ls.bler)) + ' · ' + dB1(cross10(k.snr, c.lmmse.bler)), 'SNR at 10 % BLER: perfect · LS · LMMSE']);
    $('rx-t1').textContent = 'Block error rate with ' + ({ mmse: 'MMSE', kbest: 'K-best', ml: 'ML', zf: 'ZF' })[k.detector] + ' detection';
    const lo = 0.5 / Math.max(...Object.values(c).map(x => Math.max(...x.blocks)));
    const cut = a => a.map(v => (v > 0 ? v : NaN));
    lineChart($('rx-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1.05], series: [
      { name: 'perfect channel', x: k.snr, y: cut(c.perfect.bler), markers: true, color: '#ffffff' },
      { name: 'LS estimate', x: k.snr, y: cut(c.ls.bler), markers: true, color: C1 },
      { name: 'LMMSE estimate', x: k.snr, y: cut(c.lmmse.bler), markers: true, color: C2 }] });
    $('rx-tab').innerHTML = '<table><thead><tr><th>SNR (dB)</th><th>BLER perfect</th><th>BLER LS</th><th>BLER LMMSE</th><th>NMSE LS (dB)</th><th>NMSE LMMSE (dB)</th><th>Slots</th></tr></thead><tbody>' +
      k.snr.map((s, i) => `<tr><td>${s}</td><td>${c.perfect.bler[i].toFixed(3)}</td><td>${c.ls.bler[i].toFixed(3)}</td><td>${c.lmmse.bler[i].toFixed(3)}</td><td>${c.ls.nmse[i].toFixed(1)}</td><td>${c.lmmse.nmse[i].toFixed(1)}</td><td>${c.perfect.blocks[i]} · ${c.ls.blocks[i]} · ${c.lmmse.blocks[i]}</td></tr>`).join('') + '</tbody></table>';
  } else {
    $('rx-t1').textContent = 'Channel estimation error';
    lineChart($('rx-c1'), { xLabel: 'SNR (dB)', yLabel: 'NMSE (dB)', unit: 'dB', series: [
      { name: 'LS', x: e.snr, y: e.ls, markers: true, color: C1 }, { name: 'LMMSE', x: e.snr, y: e.lmmse, markers: true, color: C2 },
      { name: 'LS pred.', x: e.snr, y: e.ls_pred, dash: true, color: C1 }, { name: 'LMMSE pred.', x: e.snr, y: e.lmmse_pred, dash: true, color: C2 }] });
    $('rx-tab').innerHTML = '<table><thead><tr><th>SNR (dB)</th><th>NMSE LS (dB)</th><th>predicted</th><th>NMSE LMMSE (dB)</th><th>predicted</th><th>estimated / true noise</th></tr></thead><tbody>' +
      e.snr.map((s, i) => `<tr><td>${s}</td><td>${e.ls[i].toFixed(1)}</td><td>${e.ls_pred[i].toFixed(1)}</td><td>${e.lmmse[i].toFixed(1)}</td><td>${e.lmmse_pred[i].toFixed(1)}</td><td>${e.n0_ratio[i].toFixed(3)}</td></tr>`).join('') + '</tbody></table>';
  }
  items.push([r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']);
  kpi('rx-kpi', items);
  $('rx-t2').textContent = 'Symbol ' + sn.symbol + ' at ' + sn.snr + ' dB: channel of antenna 0, layer 0';
  lineChart($('rx-c2'), { xLabel: 'Subcarrier', yLabel: 'Gain (dB)', unit: 'dB', series: [
    { name: 'true', x: sn.k, y: sn.true, color: '#ffffff' }, { name: 'LS', x: sn.k, y: sn.ls, color: C1 },
    { name: 'LMMSE', x: sn.k, y: sn.lmmse, color: C2 },
    { name: 'DM-RS blocks', x: sn.pilots.k, y: sn.pilots.db, scatter: true, color: '#fbb315' }] });
});

// --- Module 5: validation against the PUSCH requirements of TS 38.104 ------------------------------
const VA_COL = { 'TDLA30-10': '#338ced', 'TDLB100-400': '#e76624', 'TDLC300-100': '#00a888' };
const VA_NAME = { 'TDLA30-10': 'TDLA30, 10 Hz', 'TDLB100-400': 'TDLB100, 400 Hz', 'TDLC300-100': 'TDLC300, 100 Hz' };
let VA_REPORT = null;
const vaKey = d => d.table + ':' + d.index;
const sgn = v => (v > 0 ? '+' : '') + v.toFixed(2);
const vaSetup = d => `${d.n_tx}Tx ${d.n_rx}Rx · ${d.channel} · ${d.mod} ${d.rate}/1024`;

function vaScatter(host, rows, o = {}) {   // simulated against required SNR, one point per requirement
  host.innerHTML = '';
  const col = o.col || VA_COL, names = o.names || VA_NAME, key = o.key || (d => d.channel), faint = o.faint || (d => d.n_tx > 1),
    pick = o.pick || 'va-req', keyOf = o.keyOf || vaKey;
  const W = 640, H = 430, m = { l: 58, r: 14, t: 12, b: 50 };
  const all = rows.flatMap(d => [d.req, d.sim]).filter(v => v != null);
  const lo = Math.floor(Math.min(...all) / 5) * 5, hi = Math.ceil(Math.max(...all) / 5) * 5;
  const X = v => m.l + (v - lo) / (hi - lo) * (W - m.l - m.r), Y = v => H - m.b - (v - lo) / (hi - lo) * (H - m.t - m.b);
  const wrap = document.createElement('div'); wrap.style.position = 'relative'; host.appendChild(wrap);
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img', 'aria-label': 'Simulated against required SNR for each requirement' }, wrap);
  for (let t = lo; t <= hi + 1e-9; t += 5) {
    sv('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: 'grid' }, svg);
    sv('text', { x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end', class: 'tick' }, svg).textContent = t;
    sv('line', { x1: X(t), x2: X(t), y1: H - m.b, y2: H - m.b + 5, class: 'axis' }, svg);
    sv('text', { x: X(t), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick' }, svg).textContent = t;
  }
  sv('line', { x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi), stroke: '#cfd6df', 'stroke-opacity': 0.6, 'stroke-dasharray': '6 4', 'stroke-width': 1.5 }, svg);
  const ang = -Math.atan2(H - m.t - m.b, W - m.l - m.r) * 180 / Math.PI, ux = X(lo + 0.3 * (hi - lo)), uy = Y(lo + 0.3 * (hi - lo)) - 8;
  sv('text', { x: ux, y: uy, transform: `rotate(${ang} ${ux} ${uy})`, 'text-anchor': 'middle', class: 'dl' }, svg).textContent = 'requirement (same SNR)';
  sv('text', { x: W - m.r - 8, y: H - m.b - 10, 'text-anchor': 'end', class: 'lab' }, svg).textContent = 'below the line: less SNR than required';
  sv('text', { x: (m.l + W - m.r) / 2, y: H - 10, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = `Required SNR in ${o.spec || 'TS 38.104'} (dB)`;
  const yc = (m.t + H - m.b) / 2;
  sv('text', { x: 14, y: yc, transform: `rotate(-90 14 ${yc})`, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = 'SNR Propagon Link needs (dB)';
  const pts = rows.filter(d => d.sim != null).map(d => ({ d, x: X(d.req), y: Y(d.sim) }));
  pts.forEach(p => sv('circle', { cx: p.x, cy: p.y, r: faint(p.d) ? 5.5 : 4.5, fill: col[key(p.d)] || '#cfd6df', 'fill-opacity': faint(p.d) ? 0.55 : 0.95,
    stroke: p.d.passed ? '#0a0c0f' : '#ff6b6b', 'stroke-width': p.d.passed ? 1 : 2.5 }, svg));
  const lg = document.createElement('div'); lg.className = 'legend';
  lg.innerHTML = Object.keys(col).map(c => `<span><i style="background:${col[c]};height:10px;width:10px;border-radius:50%"></i>${names[c]}</span>`).join('') +
    `<span>${o.faintLabel || 'faint: 2 to 4 layers'}</span>`;
  host.appendChild(lg);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  const near = ev => { const R = svg.getBoundingClientRect(), px = (ev.clientX - R.left) * W / R.width, py = (ev.clientY - R.top) * H / R.height;
    let best = null, bd = 14 * 14; for (const p of pts) { const dd = (p.x - px) ** 2 + (p.y - py) ** 2; if (dd < bd) { bd = dd; best = p; } } return [best, R]; };
  svg.addEventListener('mousemove', ev => {
    const [p, R] = near(ev);
    if (!p) { tip.style.display = 'none'; return; }
    const d = p.d;
    tip.innerHTML = `<b>Table ${d.table}</b><br>${o.setup ? o.setup(d) : vaSetup(d)}<br>${d.frc}, ${d.bw} MHz, ${d.scs} kHz, type ${d.mapping}<br>` +
      `Required ${d.req} dB · Propagon ${d.sim.toFixed(2)} dB<br>Margin ${sgn(d.margin)} dB · ${d.passed ? 'met' : 'not met'}`;
    tip.style.display = 'block'; tip.style.left = Math.min(ev.clientX - R.left + 14, R.width - 240) + 'px'; tip.style.top = (ev.clientY - R.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => tip.style.display = 'none');
  svg.addEventListener('click', ev => { const [p] = near(ev); if (p && $(pick).querySelector(`option[value="${keyOf(p.d)}"]`)) { $(pick).value = keyOf(p.d); if (o.onPick) o.onPick(p.d); } });
}

fetch('validation.json').then(r => r.json()).then(rep => {
  VA_REPORT = rep;
  const res = rep.results, met = res.filter(d => d.passed).length;
  const mg = res.map(d => d.margin).filter(v => v != null).sort((a, b) => a - b);
  const med = mg.length % 2 ? mg[(mg.length - 1) / 2] : (mg[mg.length / 2 - 1] + mg[mg.length / 2]) / 2;
  $('va-ntb').textContent = rep.n_tb;
  kpi('va-rkpi', [[rep.frcs.reproduced + ' of ' + rep.frcs.total, 'FRCs of Annex A reproduced (TBS, CRCs, code blocks, bits per slot)'],
    [met + ' of ' + res.length, 'requirements met'], [mg[0].toFixed(1) + ' to ' + mg[mg.length - 1].toFixed(1) + ' dB', 'margin to the requirement (median ' + med.toFixed(1) + ' dB)'],
    [rep.n_tb, 'transport blocks per SNR'], ['Link ' + rep.link_version, 'report']]);
  $('va-t0').textContent = `Report: SNR at the required throughput, ${res.length} requirements`;
  vaScatter($('va-sc'), res);
  $('va-sum').textContent = `All ${res.length} results of the report`;
  $('va-rtab').innerHTML = '<table><thead><tr><th>Table</th><th>Antennas</th><th>Channel</th><th>FRC</th><th>Modulation</th><th>TBS (bits)</th><th>Throughput</th><th>Required (dB)</th><th>Propagon (dB)</th><th>Margin (dB)</th><th>Result</th></tr></thead><tbody>' +
    res.map(d => `<tr><td>${d.table}</td><td>${d.n_tx}Tx ${d.n_rx}Rx</td><td>${d.channel}</td><td>${d.frc}</td><td>${d.mod} ${d.rate}/1024</td><td>${d.tbs.toLocaleString()}</td><td>${d.fraction} %</td><td>${d.req}</td><td>${d.sim == null ? 'n/a' : d.sim.toFixed(2)}</td><td>${d.margin == null ? 'n/a' : sgn(d.margin)}</td><td>${d.passed ? 'met' : 'not met'}</td></tr>`).join('') + '</tbody></table>';
}).catch(e => { $('va-rkpi').textContent = 'The report did not load: ' + e.message; });

runner('va-run', async () => {
  const key = $('va-req').value;
  const r = await linkCall('validation', { req: key, n_tb: num('va-n'), receiver: $('va-rcv').value });
  if (r.error) { kpi('va-kpi', [['Not run', r.error]]); ['va-c1', 'va-tab'].forEach(id => $(id).innerHTML = ''); return; }
  const q = r.req, fr = r.fraction, rep = VA_REPORT && VA_REPORT.results.find(d => vaKey(d) === key);
  const rcv = { lmmse: 'LMMSE estimate', ls: 'LS estimate', perfect: 'perfect channel' }[r.receiver];
  const cr = r.crossing == null ? (r.below ? 'below ' + r.snr[0] + ' dB' : 'not reached') : r.crossing.toFixed(2) + ' dB';
  const ok = Object.values(r.frc.check).filter(([a, b]) => a === b).length, nchk = Object.keys(r.frc.check).length;
  kpi('va-kpi', [[q.snr_db + ' dB', 'required for ' + fr + ' % (Table ' + q.table + ')'], [cr, 'Propagon Link, ' + rcv + ', ' + r.n_tb + ' blocks'],
    [r.margin == null ? 'n/a' : sgn(r.margin) + ' dB', 'margin' + (rep && rep.margin != null ? ' (report: ' + sgn(rep.margin) + ' dB)' : '')],
    [(100 * r.at_req).toFixed(0) + ' %', 'throughput at the required SNR: ' + (r.passed ? 'met' : 'not met')],
    [r.tbs.toLocaleString(), 'TBS, ' + r.code_blocks + ' code block' + (r.code_blocks > 1 ? 's' : '') + ', ' + r.G.toLocaleString() + ' coded bits per slot'],
    [ok + ' of ' + nchk, 'FRC fields reproduced'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const x0 = r.snr[0] - 0.5, x1 = r.snr[r.snr.length - 1] + 0.5;
  const ser = [{ name: 'live, ' + r.n_tb + ' blocks', x: r.snr, y: r.tput.map(v => 100 * v), markers: true, color: '#338ced' }];
  if (rep) {
    const k = rep.snr.map((s, j) => j).filter(j => rep.snr[j] >= x0 && rep.snr[j] <= x1);
    ser.push({ name: 'report, ' + VA_REPORT.n_tb + ' blocks', x: k.map(j => rep.snr[j]), y: k.map(j => 100 * rep.tput[j]), dash: true, color: '#9aa3ae' });
  }
  ser.push({ name: fr + ' % of maximum', x: [x0, x1], y: [fr, fr], dash: true, color: '#fbb315' });
  ser.push({ name: 'required SNR', x: [q.snr_db, q.snr_db], y: [0, 100], color: '#ff6b6b' });
  ser.push({ name: 'requirement: ' + fr + ' % at ' + q.snr_db + ' dB', x: [q.snr_db], y: [fr], markers: true, color: '#ff6b6b' });   // 5 series: legend only
  $('va-t1').textContent = `Live run: ${q.n_tx}Tx ${q.n_rx}Rx, ${q.channel}, ${q.modulation} ${q.code_rate_1024}/1024, ${q.bandwidth_mhz} MHz, ${q.scs_khz} kHz`;
  lineChart($('va-c1'), { xLabel: 'SNR (dB)', yLabel: 'Throughput (% of maximum)', unit: '%', xRange: [x0, x1], yRange: [0, 100], series: ser });
  const F = { payload: 'Payload (TBS)', tbs_slot_grid: 'TBS from the slot grid', tb_crc: 'Transport block CRC', n_code_blocks: 'Code blocks', k_prime: "Code block size K'", cb_crc: 'Code block CRC', bits_per_slot: 'Coded bits per slot', re_per_slot: 'Data REs per slot (all layers)' };
  $('va-tab').innerHTML = `<table><thead><tr><th>${r.frc.name} (Table ${r.frc.table})</th><th>TS 38.104 Annex A</th><th>Propagon Link</th><th></th></tr></thead><tbody>` +
    Object.entries(r.frc.check).map(([k, [a, b]]) => `<tr><td>${F[k] || k}</td><td>${a.toLocaleString()}</td><td>${b.toLocaleString()}</td><td>${a === b ? 'same' : 'differs'}</td></tr>`).join('') +
    `<tr><td>Slot</td><td colspan="3">${r.frc.layers} layer${r.frc.layers > 1 ? 's' : ''}, ${r.frc.n_rb} RB at ${r.frc.scs} kHz, ${r.frc.symbols} symbols with ${r.frc.dmrs_symbols} DM-RS, Doppler ${r.doppler} Hz, HARQ RV 0, 2, 3, 1, retransmissions 8 slots apart</td></tr></tbody></table>`;
});

// --- Link 2.0 module 1 (Link 1.1): MIMO precoding with the TS 38.214 codebooks --------------------
const PC_COL = { identity: '#9aa3ae', type1: '#338ced', type1sb: '#9cc7f5', type2: '#e76624', etype2: '#00a888', svd: '#ffffff' };

runner('pc-run', async () => {
  const r = await linkCall('precoding', { what: $('pc-what').value, ports: $('pc-ports').value, ue: $('pc-ue').value,
    channel: $('pc-model').value, speed_kmh: num('pc-v'), snr_db: num('pc-s'), subband: parseInt($('pc-sb').value),
    param_combination: parseInt($('pc-pc').value), delay: num('pc-d'), layers: parseInt($('pc-l').value), mcs: num('pc-mcs'),
    blocks: num('pc-n') });
  if (r.error) { kpi('pc-kpi', [['Not allowed', r.error]]); ['pc-c1', 'pc-c2', 'pc-c3', 'pc-c4', 'pc-tab'].forEach(id => $(id).innerHTML = ''); return; }
  const T = r.table, N = r.names, pn = r.panel, row = r.pc_row, a = r.age, b = r.beam;
  const items = [[r.ports + ' ports', `gNB panel: (N1, N2) = (${pn.n1}, ${pn.n2}), (O1, O2) = (${pn.o1}, ${pn.o2})`], [r.rx, 'UE antennas'],
    [r.type1_size.toLocaleString(), 'Type I precoders for one layer'],
    ['#' + r.pc, `enhanced Type II: L = ${row[1]}, p = ${row[2]}${row[3] ? ' (' + row[3] + ' for 3, 4 layers)' : ''}, β = ${row[4]}`]];
  const line = (keys, x, y, extra = {}) => keys.map(k => ({ name: N[k], x, y: y(k), color: PC_COL[k], dash: k === 'type1sb', ...extra }));
  let extra = '';
  if (r.link) {
    const k = r.link, cv = k.curves;
    $('pc-t1').textContent = `Block error rate: ${k.layers} layer${k.layers > 1 ? 's' : ''}, MCS ${k.mcs}, report ${k.delay} slot${k.delay === 1 ? '' : 's'} old`;
    const lo = 0.5 / Math.max(...Object.values(cv).map(x => Math.max(...x.blocks)));
    const cut = v => v.map(y => (y > 0 ? y : NaN));
    lineChart($('pc-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1.05], series: line(k.keys, k.snr, key => cut(cv[key].bler), { markers: true }) });
    $('pc-t2').textContent = 'Throughput';
    lineChart($('pc-c2'), { xLabel: 'SNR (dB)', yLabel: 'Throughput (Mbit/s)', unit: 'Mbit/s', yRange: [0, 1.05 * k.peak], series: [
      ...line(k.keys, k.snr, key => cv[key].tput, { markers: true }), { name: 'one block per slot', x: [k.snr[0], k.snr[k.snr.length - 1]], y: [k.peak, k.peak], dash: true, color: '#fbb315' }] });
    items.push([k.tbs.toLocaleString(), `TBS (Qm ${k.qm}, rate ${k.rate}/1024)`],
      [k.keys.map(key => dB1(cross10(k.snr, cv[key].bler))).join(' · '), 'SNR at 10 % BLER: ' + k.keys.map(key => N[key]).join(' · ')]);
    extra = `<table style="margin-top:16px"><thead><tr><th>SNR (dB)</th>${k.keys.map(key => `<th>${N[key]}: BLER · Mbit/s</th>`).join('')}</tr></thead><tbody>` +
      k.snr.map((s, i) => `<tr><td>${s}</td>${k.keys.map(key => `<td>${cv[key].bler[i].toFixed(3)} · ${cv[key].tput[i].toFixed(1)}</td>`).join('')}</tr>`).join('') +
      `<tr><td>PMI bits</td>${k.keys.map(key => `<td>${cv[key].bits}</td>`).join('')}</tr>` +
      `<tr><td>Estimate NMSE (dB)</td>${k.keys.map(key => `<td>${cv[key].nmse ? cv[key].nmse[0] + ' to ' + cv[key].nmse[cv[key].nmse.length - 1] : 'n/a'}</td>`).join('')}</tr></tbody></table>`;
  } else {
    const c = r.curve;
    $('pc-t1').textContent = 'Spectral efficiency at the best rank';
    lineChart($('pc-c1'), { xLabel: 'SNR (dB)', yLabel: 'bit/s/Hz', unit: 'bit/s/Hz', series: line(r.keys, c.snr, k => c.se[k], { markers: true }) });
    $('pc-t2').textContent = 'Rank the UE reports (mean over drops)';
    lineChart($('pc-c2'), { xLabel: 'SNR (dB)', yLabel: 'Layers', yRange: [0.5, Math.max(...r.keys.map(k => Math.max(...c.rank[k]))) + 0.5],
      series: line(r.keys, c.snr, k => c.rank[k], { markers: true }) });
    items.push([T.type1.pct.toFixed(0) + ' % · ' + T.etype2.pct.toFixed(0) + ' %', `of the SVD rate with Type I · enhanced Type II at ${r.snr} dB`]);
  }
  items.push([r.fd + ' Hz', 'maximum Doppler at ' + num('pc-v') + ' km/h'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']);
  kpi('pc-kpi', items);
  $('pc-t3').textContent = `Beam of layer 1 on the first PRB at ${r.snr} dB (azimuth cut at zenith ${b.zod}°)`;
  lineChart($('pc-c3'), { xLabel: 'Azimuth of departure (°)', yLabel: 'dB below the peak', unit: 'dB', xRange: [-180, 180], yRange: [-30, 1], series: [
    ...line(['type1', 'type2', 'etype2', 'svd'], b.az, k => b.g[k]),
    { name: 'CDL clusters (power)', x: b.clusters.aod, y: b.clusters.db, stems: true, color: '#fbb315' }] });
  $('pc-t4').textContent = `Ageing of the report at ${num('pc-v')} km/h and ${r.snr} dB`;
  lineChart($('pc-c4'), { xLabel: 'Age of the report (ms)', yLabel: 'Share of the ideal precoder (%)', unit: '%', series: line(r.keys, a.ms, k => a.se[k]) });
  const end = a.ms[a.ms.length - 1];
  $('pc-tab').innerHTML = `<table><thead><tr><th>At ${r.snr} dB, ${r.n_prb} PRBs, subbands of ${r.subband}</th><th>Rank</th><th>bit/s/Hz</th><th>Share of SVD</th><th>PMI bits</th><th>Share of ideal, report ${end} ms old</th><th>Report of the first drop</th></tr></thead><tbody>` +
    r.keys.map(k => { const t = T[k]; return `<tr><td>${t.name}</td><td>${t.rank}</td><td>${t.se.toFixed(2)}</td><td>${t.pct.toFixed(1)} %</td><td>${t.bits}</td><td>${t.aged.toFixed(1)} %</td><td>${t.report || 'none'}</td></tr>`; }).join('') +
    '</tbody></table>' + extra;
});

// --- Link 2.0 module 2 (Link 1.2): beam management, cell search, hybrid and near-field beams ------
const BM_COL = { p1: '#fbb315', p2: '#338ced', p3: '#00a888', exhaustive: '#ffffff', optimum: '#9aa3ae',
  digital: '#ffffff', omp: '#338ced', beams: '#fbb315', subarray: '#00a888', omp_q: '#e76624' };
const bmShow = () => { const w = $('bm-what').value;
  document.querySelectorAll('#bm [data-bm]').forEach(l => { l.style.display = l.dataset.bm.split(' ').includes(w) ? '' : 'none'; }); };
$('bm-what').addEventListener('change', bmShow); bmShow();
const bmClusters = (cl, peak = 0) => { const k = cl.aod.map((a, i) => i).filter(i => Math.abs(cl.aod[i]) <= 90);
  return { x: k.map(i => cl.aod[i]), y: k.map(i => cl.db[i] + peak) }; };
const avg = a => a.reduce((s, v) => s + v, 0) / a.length;
const f1 = v => (Math.abs(v) < 0.05 ? 0 : v).toFixed(1);
const rsrpRange = c => (c <= 16 ? 'below −140 dBm' : c >= 113 ? '−44 dBm or more' : `${-157 + c} to ${-156 + c} dBm`);

function bmSweep(r) {
  const N = r.names, s0 = r.snr[r.i0], P = r.pattern, rep = r.report;
  const nb = r.rsrp_ssb[0].length, nq = r.rsrp_ssb.length;
  $('bm-t1').textContent = `P1: SS-RSRP of every SSB beam with every UE beam (first drop, ${s0} dB)`;
  heatmap($('bm-c1'), { x: [...Array(nb).keys()], y: [...Array(nq).keys()], z: r.rsrp_ssb, xLabel: 'SSB beam (SSB index)', yLabel: 'UE beam',
    unit: 'dBm', floor: 25, points: { x: [r.choice.ssb], y: [r.choice.ue_p1], name: 'strongest pair, kept by P1' } });
  const pk = Math.max(...P.csirs), cl = bmClusters(P.clusters);
  $('bm-t2').textContent = 'Beams picked in the first drop (dB below the CSI-RS beam peak) and the CDL clusters (dB below the strongest)';
  lineChart($('bm-c2'), { xLabel: 'Azimuth of departure (°)', yLabel: 'dB below the peak', unit: 'dB', xRange: [-90, 90], yRange: [-35, 1], series: [
    { name: `SSB beam ${r.choice.ssb}`, x: P.az, y: P.ssb.map(v => v - pk), color: BM_COL.p1 },
    { name: `CSI-RS beam ${r.choice.csirs}`, x: P.az, y: P.csirs.map(v => v - pk), color: BM_COL.p2 },
    { name: 'CDL clusters', x: cl.x, y: cl.y, stems: true, color: '#9b8cff' }] });
  $('bm-t3').textContent = `Loss against exhaustive search, ${r.drops} drops at ${s0} dB`;
  lineChart($('bm-c3'), { xLabel: 'Loss against exhaustive search (dB)', yLabel: 'Share of drops (%)', unit: '%', yRange: [0, 102],
    series: ['p1', 'p2', 'p3'].map(k => ({ name: { p1: 'P1', p2: 'P1 + P2', p3: 'P1 + P2 + P3' }[k], x: r.loss[k], y: r.loss[k].map((_, i) => 100 * (i + 1) / r.loss[k].length), color: BM_COL[k], markers: true })) });
  $('bm-t4').textContent = `Mean beamforming gain over ${r.drops} drops`;
  lineChart($('bm-c4'), { xLabel: 'SNR per antenna pair, before beamforming (dB)', yLabel: 'Gain over one antenna pair (dB)', unit: 'dB',
    series: r.keys.map(k => ({ name: N[k], x: r.snr, y: r.mean[k], color: BM_COL[k], markers: true, dash: k === 'exhaustive' || k === 'optimum' })) });
  kpi('bm-kpi', [[`${r.n_ssb} × ${r.n_ue}`, `SSB beams × UE beams in P1: ${r.resources.p1} SSBs in ${r.resources.p1_bursts} bursts, ${r.p1_ms} ms at the 20 ms period`],
    [`${r.resources.p2} + ${r.resources.p3}`, `CSI-RS beams in P2 + P3, against ${r.resources.exhaustive.toLocaleString()} pairs for an exhaustive search`],
    [['p1', 'p2', 'p3'].map(k => avg(r.loss[k]).toFixed(1)).join(' · ') + ' dB', `mean loss against exhaustive after P1 · P2 · P3 at ${s0} dB`],
    [Math.max(...P.ssb).toFixed(1) + ' · ' + pk.toFixed(1) + ' dBi', `peak gain of the SSB beam (${r.n_ssb} beams) · CSI-RS beam (${r.n_narrow} beams), ${r.elements} elements`],
    [rep.bits + ' bits', 'L1-RSRP report of 4 beams'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const cri = Math.ceil(Math.log2(r.resources.p2));
  $('bm-tab').innerHTML = `<table><thead><tr><th>L1-RSRP report, first drop</th><th>CSI-RS beam</th><th>Azimuth, zenith</th><th>Measured RSRP</th><th>Reported</th><th>Meaning (TS 38.133 10.1.6.1)</th></tr></thead><tbody>` +
    rep.indices.map((c, i) => `<tr><td>${['Strongest', 'Second', 'Third', 'Fourth'][i]}: CRI ${c}</td><td>${rep.beams[i]}</td><td>${rep.az[i]}°, ${rep.zen[i]}°</td><td>${rep.dbm[i].toFixed(1)} dBm</td>` +
      `<td>${i === 0 ? 'RSRP_' + rep.code + ' (7 bits)' : 'DIFFRSRP_' + rep.diff[i - 1] + ' (4 bits)'}</td>` +
      `<td>${i === 0 ? rsrpRange(rep.code) : `${2 * rep.diff[i - 1]} to ${2 * rep.diff[i - 1] + 2} dB below the strongest`}</td></tr>`).join('') +
    `<tr><td>Payload</td><td colspan="5">${rep.bits} bits: ${rep.indices.length} CRIs of ${cri} bits, one 7-bit RSRP and ${rep.indices.length - 1} differential RSRPs of 4 bits (TS 38.212 Table 6.3.1.1.2-6). Noise ${r.noise_dbm} dBm per resource element (120 kHz, 10 dB noise figure).</td></tr></tbody></table>`;
}

function bmSearch(r) {
  const R = r.rates, sh = r.shot, T = sh.true, F = sh.found, mib = F.mib;
  const SC = { cell_id: ['Cell ID (PSS and SSS)', '#338ced'], timing: ['Timing', '#9b8cff'], ssb_index: ['SSB index', '#fbb315'],
    pbch: ['PBCH (CRC passes)', '#e76624'], success: ['All steps', '#ffffff'] };
  $('bm-t1').textContent = `Cell search success over ${r.trials} trials per SNR`;
  lineChart($('bm-c1'), { xLabel: 'SNR per resource element and antenna (dB)', yLabel: 'Trials (%)', unit: '%', yRange: [0, 102],
    series: Object.keys(SC).map(k => ({ name: SC[k][0], x: r.snr, y: R[k].map(v => 100 * v), color: SC[k][1], markers: true, dash: k === 'success' })) });
  const pm = Math.max(...sh.pss.m.flat());
  $('bm-t2').textContent = `PSS correlation of one received block at ${sh.snr} dB, for each of the three PSS sequences (N_ID2 = 0, 1, 2)`;
  lineChart($('bm-c2'), { xLabel: 'Time (µs)', yLabel: 'Normalised PSS metric', series: [
    ...[0, 1, 2].map(n => ({ name: `PSS ${n}${n === T.n2 ? ' (sent)' : ''}`, x: sh.pss.t_us, y: sh.pss.m[n], color: ['#338ced', '#e76624', '#00a888'][n] })),
    { name: 'PSS start', x: [T.timing / r.fs_mhz], y: [pm], stems: true, color: '#fbb315' }] });
  $('bm-t3').textContent = `SSS correlation over the 336 cell-ID groups (with N_ID2 = ${F.n2})`;
  lineChart($('bm-c3'), { xLabel: 'N_ID1 (cell-ID group)', yLabel: 'Normalised SSS metric', xRange: [0, 335], yRange: [0, 1.05], series: [
    { name: 'SSS metric', x: sh.sss.map((_, i) => i), y: sh.sss, color: '#338ced' },
    { name: `sent: ${T.n1}`, x: [T.n1], y: [1.02], markers: true, color: '#fbb315' }] });
  const idx = r.positions.ms.map((_, i) => i);
  $('bm-t4').textContent = `The ${r.positions.n} candidate SSB positions in a half frame (TS 38.213 4.1, Case ${r.case}, ${r.scs} kHz)`;
  lineChart($('bm-c4'), { xLabel: 'Start in the half frame (ms)', yLabel: 'SSB index', xRange: [0, 5], yRange: [-0.5, r.l_max - 0.5], series: [
    { name: 'candidates', x: r.positions.ms, y: idx, scatter: true, color: '#9aa3ae' },
    { name: `sent block ${T.ssb}`, x: [r.positions.ms[T.ssb]], y: [T.ssb], markers: true, color: '#fbb315' }] });
  const ok = F.crc && F.cell === T.cell && F.ssb === T.ssb;
  const i90 = R.success.findIndex(v => v >= 0.9);
  kpi('bm-kpi', [[ok ? 'Found' : 'Missed', `cell ${T.cell}, block ${T.ssb} at ${sh.snr} dB`],
    [i90 >= 0 ? r.snr[i90] + ' dB' : 'not reached', 'lowest SNR with 90 % of searches complete'],
    [`Case ${r.case}`, `${r.scs} kHz, L_max = ${r.l_max}`], [r.fs_mhz + ' MHz', 'sample rate (256-point FFT over the 20 SSB resource blocks)'],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const mark = (a, b) => (a === b ? 'same' : 'differs');
  const rows = [['Timing (sample where the PSS symbol starts, after its CP)', T.timing, F.timing], ['Carrier offset (kHz)', T.cfo_khz, F.cfo_khz],
    ['N_ID2 from the PSS', T.n2, F.n2], ['N_ID1 from the SSS', T.n1, F.n1], ['Cell ID = 3 N_ID1 + N_ID2', T.cell, F.cell],
    [`SSB index (PBCH DM-RS${r.l_max > 8 ? ', MSBs from the PBCH' : ''})`, T.ssb, F.ssb], ['PBCH CRC', 'n/a', F.crc ? 'passes' : 'fails'],
    ['System frame number (MIB and PBCH payload)', T.sfn, mib ? mib.sfn : 'not decoded'], ['ssb-SubcarrierOffset (k_SSB)', T.mib.k_ssb, mib ? mib.k_ssb : 'not decoded'],
    ['controlResourceSetZero · searchSpaceZero', T.mib.coreset_zero + ' · ' + T.mib.search_space_zero, mib ? mib.coreset_zero + ' · ' + mib.search_space_zero : 'not decoded']];
  $('bm-tab').innerHTML = `<table><thead><tr><th>One received block at ${sh.snr} dB</th><th>Sent</th><th>Found</th><th></th></tr></thead><tbody>` +
    rows.map(([a, b, c]) => `<tr><td>${a}</td><td>${b}</td><td>${c}</td><td>${typeof b === 'number' && /offset \(kHz/.test(a) ? (Math.abs(b - c) * 1e3).toFixed(0) + ' Hz error' : b === 'n/a' ? '' : mark(b, c)}</td></tr>`).join('') +
    `<tr><td>PBCH DM-RS metric per hypothesis of i_SSB</td><td colspan="3">${sh.dmrs.map(v => v.toFixed(2)).join(' · ')}</td></tr></tbody></table>`;
}

function bmHybrid(r) {
  const N = r.names, P = r.pattern;
  $('bm-t1').textContent = `Spectral efficiency, ${r.ns} stream${r.ns > 1 ? 's' : ''}, mean over ${r.drops} drops`;
  lineChart($('bm-c1'), { xLabel: 'SNR per antenna pair, before beamforming (dB)', yLabel: 'bit/s/Hz', unit: 'bit/s/Hz',
    series: r.keys.map(k => ({ name: N[k], x: r.snr, y: r.se[k], color: BM_COL[k], markers: true, dash: k === 'omp_q' })) });
  const span = [r.rf.omp[0], r.rf.omp[r.rf.omp.length - 1]];
  $('bm-t2').textContent = `RF chains at the gNB, ${r.s0} dB (${r.nsw} drops): OMP drives every element from every RF chain, the sub-connected array one block per RF chain`;
  lineChart($('bm-c2'), { xLabel: 'RF chains', yLabel: 'bit/s/Hz', unit: 'bit/s/Hz', series: [
    { name: 'OMP', x: r.rf.omp, y: r.rf.se_omp, color: BM_COL.omp, markers: true },
    ...(r.rf.sub.length ? [{ name: 'Sub-connected', x: r.rf.sub, y: r.rf.se_sub, color: BM_COL.subarray, markers: true }] : []),
    { name: 'Fully digital', x: span, y: [r.rf.digital, r.rf.digital], color: BM_COL.digital, dash: true }] });
  $('bm-t3').textContent = `Phase-shifter resolution, OMP with ${r.nrf} RF chains at ${r.s0} dB`;
  lineChart($('bm-c3'), { xLabel: 'Phase-shifter bits', yLabel: 'bit/s/Hz', unit: 'bit/s/Hz', series: [
    { name: 'Quantised', x: r.bits.b, y: r.bits.se, color: BM_COL.omp_q, markers: true },
    ...(r.bits.unq != null ? [{ name: 'Exact phases', x: [1, 6], y: [r.bits.unq, r.bits.unq], color: BM_COL.omp, dash: true }] : []),
    { name: 'Fully digital', x: [1, 6], y: [r.rf.digital, r.rf.digital], color: BM_COL.digital, dash: true }] });
  const pk = Math.max(...P.beams.flat()), cl = bmClusters(P.clusters);
  $('bm-t4').textContent = `Analog beams OMP picked in the first drop (dB below the strongest, azimuth cut at zenith ${P.zen}°) and the CDL clusters (dB below the strongest)`;
  lineChart($('bm-c4'), { xLabel: 'Azimuth of departure (°)', yLabel: 'dB below the strongest beam', unit: 'dB', xRange: [-90, 90], yRange: [-35, 1], series: [
    ...P.beams.map((b, i) => ({ name: 'RF chain ' + (i + 1), x: P.az, y: b.map(v => v - pk), color: MANY[i % MANY.length] })),
    { name: 'CDL clusters', x: cl.x, y: cl.y, stems: true, color: '#9aa3ae' }] });
  const i0 = r.snr.indexOf(r.s0), io = r.rf.omp.indexOf(r.nrf);
  const share = i0 >= 0 ? 100 * r.se.omp[i0] / r.se.digital[i0] : io >= 0 ? 100 * r.rf.se_omp[io] / r.rf.digital : NaN;
  kpi('bm-kpi', [[`${r.elements} × ${r.ue_elements}`, 'gNB × UE antennas'], [r.nrf + ' RF chains', `for ${r.ns} stream${r.ns > 1 ? 's' : ''}; fully digital needs ${r.elements}`],
    [isFinite(share) ? share.toFixed(0) + ' %' : 'n/a', `of the fully digital rate with OMP at ${r.s0} dB`],
    [`${r.dict[0]} · ${r.dict[1]}`, 'beams in the gNB · UE dictionaries'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const cols = r.snr.map((s, i) => i).filter(i => i % 2 === 0);
  $('bm-tab').innerHTML = `<table><thead><tr><th>bit/s/Hz at SNR (dB)</th>${cols.map(i => `<th>${r.snr[i]}</th>`).join('')}<th>Share of digital at ${r.snr[cols[cols.length - 1]]} dB</th></tr></thead><tbody>` +
    r.keys.map(k => `<tr><td>${N[k]}</td>${cols.map(i => `<td>${r.se[k][i].toFixed(2)}</td>`).join('')}<td>${(100 * r.se[k][cols[cols.length - 1]] / r.se.digital[cols[cols.length - 1]]).toFixed(1)} %</td></tr>`).join('') +
    '</tbody></table>';
}

function bmNear(r) {
  const u = r.user, lo = -25;
  $('bm-t1').textContent = `Gain toward ${u.angle}° against distance: ${r.N} elements at ${r.fc} GHz`;
  lineChart($('bm-c1'), { xLabel: 'Distance (m)', yLabel: 'Gain against perfect focusing (dB)', unit: 'dB', xLog: true, yRange: [lo, 1], series: [
    { name: 'Far-field beam toward the user', x: r.dists, y: r.far, color: '#9aa3ae' },
    { name: `Best DFT beam (${r.codebook.far} far-field beams)`, x: r.dists, y: r.dft, color: '#fbb315', markers: true },
    { name: `Best polar-codebook beam (${r.codebook.size.toLocaleString()} beams)`, x: r.dists, y: r.polar, color: '#00a888', markers: true },
    { name: `Rayleigh distance ${r.d_r} m`, x: [r.d_r], y: [0], stems: true, color: '#e76624' },
    { name: `user at ${u.d} m`, x: [u.d], y: [0], stems: true, color: '#ffffff' }] });
  const hm = z => ({ x: r.hm.x, y: r.hm.y, z, xLabel: 'Distance from the array, broadside (m)', yLabel: 'Along the array (m)', unit: 'dB', floor: 30,
    points: { x: [u.x], y: [u.y], name: 'user' } });
  $('bm-t2').textContent = `Beam focused on the user (${u.d} m, ${u.angle}°)`;
  heatmap($('bm-c2'), hm(r.hm.focus));
  $('bm-t3').textContent = 'Far-field beam toward the same angle';
  heatmap($('bm-c3'), hm(r.hm.far));
  $('bm-t4').textContent = `Depth of focus along ${u.angle}°`;
  lineChart($('bm-c4'), { xLabel: 'Distance (m)', yLabel: 'Gain against perfect focusing (dB)', unit: 'dB', xLog: true, yRange: [lo, 1], series: [
    { name: `Focused at ${u.d} m`, x: r.dists, y: r.depth.focus, color: '#00a888' },
    { name: 'Far-field beam', x: r.dists, y: r.depth.far, color: '#9aa3ae', dash: true },
    { name: 'user', x: [u.d], y: [0], stems: true, color: '#ffffff' }] });
  kpi('bm-kpi', [[r.N + ' elements', `half-wavelength line array, ${r.aperture} m long (λ = ${r.lam_mm} mm)`], [r.d_r + ' m', 'Rayleigh distance 2D²/λ'],
    [`${f1(u.far_db)} · ${f1(u.dft_db)} · ${f1(u.polar_db)} dB`, 'at the user: far-field beam · best DFT beam · best polar beam'],
    [r.codebook.size.toLocaleString(), `beams in the polar codebook (${r.codebook.far} at infinity, distance rings from ${r.codebook.rho_min} m)`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const picks = [0.01, 0.03, 0.1, 0.3, 1].map(f => r.dists.reduce((b, d, i) => (Math.abs(Math.log(d / (f * r.d_r))) < Math.abs(Math.log(r.dists[b] / (f * r.d_r))) ? i : b), 0));
  $('bm-tab').innerHTML = `<table><thead><tr><th>Distance (share of the Rayleigh distance)</th><th>Far-field beam</th><th>Best DFT beam</th><th>Best polar beam</th></tr></thead><tbody>` +
    [...new Set(picks)].map(i => `<tr><td>${r.dists[i].toFixed(1)} m (${(r.dists[i] / r.d_r).toFixed(2)})</td><td>${f1(r.far[i])} dB</td><td>${f1(r.dft[i])} dB</td><td>${f1(r.polar[i])} dB</td></tr>`).join('') +
    '</tbody></table>';
}

runner('bm-run', async () => {
  const what = $('bm-what').value;
  const r = await linkCall('beams', { what, panel: $('bm-panel').value, ue: $('bm-ue').value, ssb: $('bm-ssb').value, ssb_sub: $('bm-sub').value,
    channel: $('bm-model').value, snr_db: num('bm-s'), refine: parseInt($('bm-ref').value), ue_beams: parseInt($('bm-ub').value), drops: num('bm-n'),
    scs: $('bm-scs').value, search_channel: $('bm-sch').value, n_rx: parseInt($('bm-rx').value), cfo: num('bm-off'), trials: num('bm-tr'),
    shot_snr: num('bm-shot'), streams: parseInt($('bm-ns').value), rf: parseInt($('bm-rf').value), bits: $('bm-bits').value,
    elements: parseInt($('bm-el').value), nf_fc_ghz: num('bm-nf'), distance: num('bm-d'), angle: num('bm-ang'), oversample: parseInt($('bm-os').value) });
  if (r.error) { kpi('bm-kpi', [['Not possible', r.error]]); ['bm-c1', 'bm-c2', 'bm-c3', 'bm-c4', 'bm-tab'].forEach(id => $(id).innerHTML = ''); return; }
  ({ sweep: bmSweep, search: bmSearch, hybrid: bmHybrid, nearfield: bmNear })[r.what](r);
});

// --- Link 2.0 module 3 (Link 1.3): link adaptation and HARQ -------------------------------------
const LA_COL = { on: '#338ced', off: '#9aa3ae', genie: '#ffffff', nack: '#ff6b6b', retx: '#fbb315', sinr: '#00a888', cqi: '#e76624' };
const laShow = () => { const w = $('la-what').value;
  document.querySelectorAll('#la [data-la]').forEach(l => { l.style.display = l.dataset.la.split(' ').includes(w) ? '' : 'none'; }); };
$('la-what').addEventListener('change', laShow); laShow();
const pct = v => (100 * v).toFixed(1) + ' %';
const laClear = () => ['la-c1', 'la-c2', 'la-c3', 'la-c4', 'la-tab'].forEach(id => $(id).innerHTML = '');

function laLoop(r) {
  const on = r.runs[r.modes[0]], t = r.t, S = r.settings, both = r.modes.length > 1, main = r.modes[0];
  const nm = m => (m === 'on' ? 'Outer loop on' : 'Outer loop off');
  $('la-t1').textContent = `True effective SINR of each slot and the SNR the CQI in use stands for (${nm(main).toLowerCase()})`;
  const minus = on.cqi_db.map((v, i) => (v == null ? null : v - on.offset[i]));
  const nn = a => a.map(v => (v == null ? NaN : v));
  lineChart($('la-c1'), { xLabel: 'Time (ms)', yLabel: 'dB', unit: 'dB', series: [
    { name: 'True SINR', x: t, y: nn(on.sinr), color: LA_COL.sinr },
    { name: 'CQI as SNR', x: t, y: nn(on.cqi_db), color: LA_COL.cqi },
    ...(main === 'on' ? [{ name: 'CQI − offset', x: t, y: nn(minus), color: LA_COL.on, dash: true }] : [])] });
  $('la-t2').textContent = 'MCS for new blocks, failed first transmissions and retransmissions';
  const hold = a => { let last = NaN; return a.map(v => (v == null ? last : (last = v))); };
  const ser = [{ name: `MCS, ${nm(main).toLowerCase()}`, x: t, y: hold(on.mcs), color: LA_COL[main] }];
  if (both) ser.push({ name: 'MCS, outer loop off', x: t, y: hold(r.runs.off.mcs), color: LA_COL.off });
  ser.push({ name: 'MCS perfect CSI would pick', x: t, y: nn(r.genie.mcs), color: LA_COL.genie, dash: true },
    { name: 'First transmission failed', x: t, y: nn(on.nack), color: LA_COL.nack, scatter: true },
    { name: 'Retransmission', x: t, y: nn(on.retx), color: LA_COL.retx, scatter: true });
  lineChart($('la-c2'), { xLabel: 'Time (ms)', yLabel: 'MCS index (' + r.mcs_table + ')', series: ser });
  $('la-t3').textContent = main === 'on' ? 'Outer-loop offset the gNB subtracts' : 'Rank of each slot';
  if (main === 'on') lineChart($('la-c3'), { xLabel: 'Time (ms)', yLabel: 'Offset (dB)', unit: 'dB', series: [{ name: 'Offset', x: t, y: nn(on.offset), color: LA_COL.on }] });
  else lineChart($('la-c3'), { xLabel: 'Time (ms)', yLabel: 'Layers', yRange: [0, 4.5], series: [{ name: 'Layers', x: t, y: on.layers, color: LA_COL.off }] });
  $('la-t4').textContent = `Throughput, moving average over ${r.win_ms} ms (perfect CSI: an estimate at 10 % errors)`;
  lineChart($('la-c4'), { xLabel: 'Time (ms)', yLabel: 'Mbit/s', unit: 'Mbit/s', series: [
    ...r.modes.map(m => ({ name: nm(m), x: t, y: nn(r.runs[m].avg), color: LA_COL[m] })),
    { name: 'Perfect CSI', x: t, y: nn(r.genie.avg), color: LA_COL.genie, dash: true }] });
  const sm = r.modes.map(m => r.runs[m].summary);
  const items = r.modes.map(m => [r.runs[m].summary.tput.toFixed(1) + ' Mbit/s', nm(m) + `: first transmissions failed ${pct(r.runs[m].summary.bler1)}`]);
  items.push([r.genie.tput.toFixed(1) + ' Mbit/s', 'with perfect CSI of every slot (estimate at 10 % errors)'],
    [(S.csi_delay * 0.5).toFixed(1) + ' ms', `report age when first used; a report every ${S.csi_period * 0.5} ms`],
    [S.rtt + ' slots', `HARQ round trip: K1 = ${S.k1} (TS 38.214 5.3) plus ${S.gnb_delay} for the gNB`],
    [r.fd + ' Hz', `maximum Doppler at ${num('la-v')} km/h, 3.5 GHz`], [`${r.ports} × ${r.rx}`, `gNB ports × UE antennas, ${r.n_prb} PRBs`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']);
  kpi('la-kpi', items);
  const rows = [['Throughput (Mbit/s)', x => x.tput.toFixed(2)], ['Spectral efficiency (bit/s/Hz)', x => x.se.toFixed(2)],
    ['First transmissions failed', x => pct(x.bler1)], ['Blocks lost after 4 transmissions', x => pct(x.resid)],
    ['Slots spent on retransmissions', x => pct(x.retx)], ['Mean MCS of new blocks', x => (x.mcs == null ? 'n/a' : x.mcs.toFixed(1))],
    ['Mean rank', x => (x.rank == null ? 'n/a' : x.rank.toFixed(2))], ['New blocks', x => x.n_tb]];
  $('la-tab').innerHTML = `<table><thead><tr><th>${r.slots} slots at ${r.snr} dB</th>${sm.map(x => `<th>${x.name}</th>`).join('')}</tr></thead><tbody>` +
    rows.map(([k, f]) => `<tr><td>${k}</td>${sm.map(x => `<td>${f(x)}</td>`).join('')}</tr>`).join('') +
    `<tr><td>CSI reports (ms: CQI, rank)</td><td colspan="${sm.length}">${r.reports.map(x => `${x.t}: ${x.cqi}, ${x.ri}`).join(' · ')}</td></tr></tbody></table>`;
}

function laReport(r) {
  const prb = r.sinr[0].map((_, i) => i);
  $('la-t1').textContent = `SINR of each layer with the reported precoder (rank ${r.rank})`;
  lineChart($('la-c1'), { xLabel: 'PRB', yLabel: 'SINR (dB)', unit: 'dB', series: [
    ...r.sinr.map((y, j) => ({ name: 'Layer ' + (j + 1), x: prb, y, color: MANY[j] })),
    ...(r.thr != null ? [{ name: `CQI ${r.cqi}: ${r.thr} dB`, x: [0, prb.length - 1], y: [r.thr, r.thr], color: '#fbb315', dash: true }] : [])] });
  $('la-t2').textContent = r.subband ? `Sub-band CQI (subbands of ${r.subband} PRBs)` : 'Sub-band CQI';
  const mid = r.sb_first.map((a, i) => (a + r.sb_last[i]) / 2);
  lineChart($('la-c2'), { xLabel: 'PRB', yLabel: 'CQI index', yRange: [0, 15.5], series: [
    { name: 'Sub-band CQI', x: mid, y: r.sb_cqi, stems: true, color: '#00a888' },
    { name: 'Wideband CQI ' + r.cqi, x: [0, prb.length - 1], y: [r.cqi, r.cqi], color: '#e76624', dash: true }] });
  $('la-t3').textContent = 'Bits per resource element the UE expects at each rank';
  const rk = Object.keys(r.rates).map(Number);
  lineChart($('la-c3'), { xLabel: 'Rank', yLabel: 'bit per RE (CQI efficiency × rank)', xRange: [0.5, rk.length + 0.5],
    yRange: [0, 1.15 * Math.max(...rk.map(k => r.rates[k]), 0.1)], series: [
    { name: 'Rank tried', x: rk, y: rk.map(k => r.rates[k]), stems: true, color: '#9aa3ae' },
    { name: 'Reported rank ' + r.rank, x: [r.rank], y: [r.rates[r.rank]], stems: true, color: '#338ced' }] });
  $('la-t4').textContent = 'The report against SNR (same channel)';
  const w = r.sweep;
  lineChart($('la-c4'), { xLabel: 'SNR (dB)', yLabel: 'CQI index, rank, bit per RE', series: [
    { name: 'Wideband CQI', x: w.snr, y: w.cqi, color: '#e76624', markers: true },
    { name: 'Rank', x: w.snr, y: w.rank, color: '#338ced', markers: true },
    { name: 'Bits per RE', x: w.snr, y: w.eff, color: '#00a888', markers: true }] });
  kpi('la-kpi', [['RI ' + r.rank, 'rank the UE reports'], ['CQI ' + r.cqi, r.qm ? `Qm ${r.qm}, rate ${r.rate}/1024` : 'out of range'],
    [r.eff_sinr + ' dB', 'effective SINR (MIESM) of all REs and layers'], [r.pmi_bits + ' bits', 'PMI (Type I single panel)'],
    [`${r.ports} × ${r.rx}`, `gNB ports × UE antennas, ${r.n_prb} PRBs at ${r.snr} dB`], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const i1 = Object.entries(r.i1).map(([k, v]) => `${k} = ${Array.isArray(v) ? '(' + v.join(', ') + ')' : v}`).join(', ');
  $('la-tab').innerHTML = `<table><thead><tr><th>Field</th><th>Value</th></tr></thead><tbody>` +
    `<tr><td>Rank indicator</td><td>${r.rank} (bits per RE tried: ${rk.map(k => `rank ${k}: ${r.rates[k].toFixed(2)}`).join(', ')})</td></tr>` +
    `<tr><td>PMI, wideband part</td><td>${i1}</td></tr><tr><td>PMI, per subband (i2)</td><td>${r.i2.join(', ')}</td></tr>` +
    `<tr><td>Wideband CQI</td><td>${r.cqi}${r.thr != null ? ` (needs ${r.thr} dB on AWGN${r.thr_next != null ? `; CQI ${r.cqi + 1} needs ${r.thr_next} dB` : ''})` : ''}</td></tr>` +
    `<tr><td>Sub-band CQI</td><td>${r.sb_cqi.join(', ') || 'none (fewer than 24 PRBs)'}</td></tr>` +
    `<tr><td>2-bit sub-band offsets (Table 5.2.2.1-1: 0, 1, ≥2, ≤−1)</td><td>${r.sb_codes.join(', ')}</td></tr></tbody></table>`;
}

function laCurves(r) {
  const P = r.points, Q = { 2: 'QPSK', 4: '16QAM', 6: '64QAM', 8: '256QAM', 10: '1024QAM' };
  const cqk = { qam64: 'table1', qam256: 'table2', qam1024: 'table4', qam64LowSE: 'table3' }[r.mcs_table];
  $('la-t1').textContent = 'Bits per resource element against the SNR for 10 % block errors';
  lineChart($('la-c1'), { xLabel: 'SNR (dB)', yLabel: 'bit per RE', xRange: [-14, 34], series: [
    { name: 'Shannon log2(1 + SNR)', x: r.grid, y: r.shannon, color: '#ffffff', dash: true },
    ...Object.keys(r.bicm).map((q, i) => ({ name: Q[q] + ' limit (BICM)', x: r.grid, y: r.bicm[q], color: MANY[i] })),
    { name: 'MCS (' + r.mcs_table + ')', x: P.map(p => p.thr), y: P.map(p => p.eff), scatter: true, color: '#fbb315' },
    { name: 'CQI (' + cqk + (cqk === 'table3' ? ', 1e-5 target' : '') + ')', x: r.cqi[cqk], y: r.cqi_eff[cqk], markers: true, color: '#ff6b6b' }] });
  $('la-t2').textContent = `Live: MCS ${r.sel} (${Q[r.qm]}, rate ${r.rate}/1024) on 52 PRBs, TBS ${r.live.tbs.toLocaleString()}, ${r.live.C} code block${r.live.C > 1 ? 's' : ''}`;
  const lo = 0.5 / Math.max(...r.live.blocks);
  const cut = v => v.map(y => (y > 0 ? y : NaN));
  lineChart($('la-c2'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [Math.min(lo, 1e-3), 1.05], series: [
    { name: 'Shipped curve', x: r.ship.snr, y: cut(r.ship.bler), color: '#9aa3ae' },
    { name: 'Simulated now', x: r.live.snr, y: cut(r.live.bler), color: '#338ced', markers: true },
    { name: 'Normal approx.', x: r.live.snr, y: cut(r.normal_curve), color: '#fbb315', dash: true }] });
  $('la-t3').textContent = 'Gap between the 10 % point and the BICM limit';
  lineChart($('la-c3'), { xLabel: 'Code rate × 1024', yLabel: 'Gap (dB)', unit: 'dB', yRange: [0, 2.5], series:
    Object.keys(r.gaps).map((q, i) => ({ name: Q[q], x: r.gaps[q].rate, y: r.gaps[q].gap, color: MANY[i], markers: true })) });
  $('la-t4').textContent = 'SNR each CQI index needs';
  const TN = { table1: 'Table 1, 64QAM', table2: 'Table 2, 256QAM', table3: 'Table 3, 1e-5', table4: 'Table 4, 1024QAM' };
  lineChart($('la-c4'), { xLabel: 'CQI index', yLabel: 'SNR (dB)', unit: 'dB', series: Object.keys(r.cqi).map((k, i) => ({
    name: TN[k], x: r.cqi[k].map((_, j) => j + 1), y: r.cqi[k], color: MANY[i], markers: true })) });
  kpi('la-kpi', [[r.thr + ' dB', `MCS ${r.sel}: 10 % block errors (shipped curve)`],
    [r.normal + ' dB', `normal approximation at 10 % (${(r.thr - r.normal).toFixed(2)} dB to the left; moved onto the curve in the chart)`],
    [(r.normal5 - r.normal).toFixed(2) + ' dB', 'from 10 % to 1e-5 by the normal approximation'], [P.length + ' MCS', 'in the table, each simulated to its 10 % point'],
    [r.ref.n_re.toLocaleString() + ' REs', `CSI reference resource: ${r.ref.n_prb} PRBs, ${r.ref.symbols} symbols, ${r.ref.dmrs_symbols} with DM-RS`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('la-tab').innerHTML = `<table><thead><tr><th>MCS (${r.mcs_table})</th><th>Modulation</th><th>Rate × 1024</th><th>bit per RE</th><th>SNR for 10 % BLER (dB)</th></tr></thead><tbody>` +
    P.map(p => `<tr><td>${p.i}</td><td>${Q[p.qm]}</td><td>${p.rate}</td><td>${p.eff.toFixed(4)}</td><td>${p.thr.toFixed(2)}</td></tr>`).join('') + '</tbody></table>';
}

function laHarq(r) {
  const k = [1, 2, 3, 4], s = r.snr, m = r.mid, C = { chase: '#e76624', ir: '#338ced' }, N = { chase: 'Chase', ir: 'IR' };
  const NL = { chase: 'Chase combining', ir: 'Incremental redundancy' };
  $('la-t1').textContent = `Share of blocks still wrong after each transmission at ${s[m]} dB (chase: rv 0 each time; IR: rv ${r.rvs.ir.join(', ')})`;
  lineChart($('la-c1'), { xLabel: 'Transmissions', yLabel: 'Blocks still wrong', yRange: [0, 1.05], xRange: [0.8, 4.2], series:
    ['chase', 'ir'].map(x => ({ name: N[x], x: k, y: r.res[x].after[m], color: C[x], markers: true })) });
  $('la-t2').textContent = 'Throughput, share of one block per slot';
  lineChart($('la-c2'), { xLabel: 'SNR (dB)', yLabel: 'Share', yRange: [0, 1.05], series: ['chase', 'ir'].map(x => ({ name: N[x], x: s, y: r.res[x].tput, color: C[x], markers: true })) });
  $('la-t3').textContent = 'Transmissions per block';
  lineChart($('la-c3'), { xLabel: 'SNR (dB)', yLabel: 'Transmissions', yRange: [0.9, 4.1], series: ['chase', 'ir'].map(x => ({ name: N[x], x: s, y: r.res[x].tx, color: C[x], markers: true })) });
  $('la-t4').textContent = 'Blocks lost after four transmissions';
  lineChart($('la-c4'), { xLabel: 'SNR (dB)', yLabel: 'Share of blocks', yRange: [0, 1.05], series: ['chase', 'ir'].map(x => ({ name: N[x], x: s, y: r.res[x].resid, color: C[x], markers: true })) });
  kpi('la-kpi', [[`MCS ${r.mcs}`, `64QAM, rate ${r.rate}/1024, TBS ${r.tbs.toLocaleString()} on 12 PRBs`],
    [pct(r.res.ir.after[m][1]) + ' · ' + pct(r.res.chase.after[m][1]), `still wrong after two transmissions at ${s[m]} dB: incremental redundancy · chase`],
    [r.channel, '1 × 2, perfect channel knowledge'], [r.n_tb + ' blocks', 'per SNR'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('la-tab').innerHTML = `<table><thead><tr><th>SNR (dB)</th>${['chase', 'ir'].map(x => `<th>${NL[x]}: blocks still wrong after 1, 2, 3, 4 transmissions</th>`).join('')}</tr></thead><tbody>` +
    s.map((v, i) => `<tr><td>${v}</td>${['chase', 'ir'].map(x => `<td>${r.res[x].after[i].map(b => b.toFixed(3)).join(' · ')}</td>`).join('')}</tr>`).join('') + '</tbody></table>';
}

runner('la-run', async () => {
  const what = $('la-what').value;
  const r = await linkCall('adaptation', { what, ports: $('la-ports').value, ue: $('la-ue').value, channel: $('la-model').value,
    speed_kmh: num('la-v'), snr_db: num('la-s'), period: parseInt($('la-per').value), slots: num('la-n'),
    n_prb: what === 'report' ? 24 : 12, olla: $('la-ol').value, target: num('la-tg'), step_db: num('la-st'),
    combining: $('la-hc').value, cqi_table: $('la-qt').value, mcs_table: $('la-mt').value, mcs: num('la-mcs'), blocks: num('la-nb'),
    harq_mcs: num('la-hm'), harq_channel: $('la-hch').value, harq_snr: num('la-hs'), harq_blocks: num('la-hn') });
  if (r.error) { kpi('la-kpi', [['Not possible', r.error]]); laClear(); return; }
  ({ loop: laLoop, report: laReport, curves: laCurves, harq: laHarq })[r.what](r);
});

// --- Link 2.0 module 4 (Link 1.4): hardware impairments ---------------------------------------
const HW = { tx: '#338ced', rx: '#e76624', both: '#ffffff', no: '#ff6b6b', cpe: '#00a888', sim: '#fbb315', ideal: '#9aa3ae',
  pa: '#e76624', dpd: '#338ced', lim: '#ff6b6b', comp: '#00a888', none: '#ff6b6b', ptrs: '#fbb315' };
const hwShow = () => { const w = $('hw-what').value, rapp = $('hw-pa').value === 'rapp';
  document.querySelectorAll('#hw [data-hw]').forEach(l => {
    l.style.display = l.dataset.hw.split(' ').includes(w) && (!('rapp' in l.dataset) || rapp) ? '' : 'none'; }); };
$('hw-what').addEventListener('change', hwShow);
$('hw-pa').addEventListener('change', () => { const v = $('hw-pa').value;
  if (v.startsWith('2.1')) $('hw-band').value = 'fr1'; else if (v.startsWith('28')) $('hw-band').value = 'fr2'; hwShow(); });
hwShow();
const hwClear = () => ['hw-c1', 'hw-c2', 'hw-c3', 'hw-c4', 'hw-tab'].forEach(id => $(id).innerHTML = '');
const hwNum = a => a.map(v => (v == null ? NaN : v));
const hwLine = (name, x0, x1, y, color) => ({ name, x: [x0, x1], y: [y, y], color, dash: true });
const hwInterp = (xs, ys, x) => { for (let i = 1; i < xs.length; i++) if (xs[i] >= x) { const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + t * (ys[i] - ys[i - 1]); } return ys[ys.length - 1]; };
const hwConst = (host, sets) => lineChart(host, { xLabel: 'In-phase', yLabel: 'Quadrature', xRange: [-1.6, 1.6], yRange: [-1.6, 1.6],
  series: sets.map(([name, z, color]) => ({ name, x: z.re, y: z.im, color, scatter: true })) });

function hwPn(r) {
  const s = [];
  if (r.psd.tx) s.push({ name: 'gNB', x: r.f, y: hwNum(r.psd.tx), color: HW.tx });
  if (r.psd.rx) s.push({ name: 'UE', x: r.f, y: hwNum(r.psd.rx), color: HW.rx });
  if (r.psd.tx && r.psd.rx) s.push({ name: 'Both', x: r.f, y: hwNum(r.psd_total), color: HW.both, dash: true });
  $('hw-t1').textContent = `Phase noise L(f) at ${r.fc_ghz} GHz`;
  lineChart($('hw-c1'), { xLabel: 'Offset from the carrier (Hz)', yLabel: 'dBc/Hz', unit: 'dBc/Hz', xLog: true, series: s });
  $('hw-t2').textContent = `EVM from phase noise against the subcarrier spacing (lines: theory; dots: ${r.slots} slots simulated at ${r.scs} kHz)`;
  lineChart($('hw-c2'), { xLabel: 'Subcarrier spacing (kHz)', yLabel: 'EVM (%)', unit: '%', xLog: true, series: [
    { name: 'No tracking', x: r.sweep.scs, y: r.sweep.no, color: HW.no, markers: true },
    { name: 'CPE removed', x: r.sweep.scs, y: r.sweep.cpe, color: HW.cpe, markers: true },
    { name: 'Simulated', x: [r.scs, r.scs, r.scs], y: [r.sim.no, NaN, r.sim.cpe], color: HW.sim, markers: true }] });
  $('hw-t3').textContent = `Phase over one slot at ${r.scs} kHz, against its DM-RS symbol, and the CPE of each symbol`;
  lineChart($('hw-c3'), { xLabel: 'Time (µs)', yLabel: 'Phase (degrees)', unit: '°', series: [
    { name: 'Phase', x: r.trace.t, y: r.trace.phase, color: HW.tx },
    { name: 'CPE per symbol', x: r.trace.sym_t, y: r.trace.sym_cpe, color: HW.sim, markers: true }] });
  $('hw-t4').textContent = `${r.scheme} of ${r.slots} slots, equalised on the DM-RS symbol, without tracking and with each symbol's CPE removed`;
  hwConst($('hw-c4'), [['No tracking', r.const.no, HW.no], ['CPE removed', r.const.cpe, HW.cpe]]);
  kpi('hw-kpi', [[r.theory.cpe_deg.toFixed(2) + '°', `rms common phase error at ${r.scs} kHz, against the DM-RS symbol`],
    [r.theory.ici_db.toFixed(1) + ' dB', 'inter-carrier interference: no tracking removes it'],
    [r.theory.no.toFixed(2) + ' %', `EVM without tracking (theory; simulated ${r.sim.no.toFixed(2)} %)`],
    [r.theory.cpe.toFixed(2) + ' %', `EVM with the CPE removed (theory; simulated ${r.sim.cpe.toFixed(2)} %)`],
    [r.rms_deg.toFixed(2) + '°', 'rms phase from 1 kHz to half the sample rate'],
    [r.n_rb + ' PRBs', `FFT ${r.nfft} at ${r.fs_mhz} MHz`], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('hw-tab').innerHTML = `<table><thead><tr><th>Subcarrier spacing</th><th>rms CPE</th><th>ICI</th><th>EVM, no tracking</th><th>EVM, CPE removed</th></tr></thead><tbody>` +
    r.sweep.scs.map((v, i) => `<tr><td>${v} kHz</td><td>${r.sweep.cpe_deg[i].toFixed(2)}°</td><td>${r.sweep.ici[i].toFixed(1)} dB</td><td>${r.sweep.no[i].toFixed(2)} %</td><td>${r.sweep.cpe[i].toFixed(2)} %</td></tr>`).join('') +
    `<tr><td>Models</td><td colspan="4">gNB: ${r.names.tx}; UE: ${r.names.rx}</td></tr></tbody></table>`;
}

function hwPa(r) {
  const k = Object.keys(r.res), N = { pa: 'Without DPD', dpd: 'With DPD' };
  const g = r.am.out[1] / r.am.r[1], top = Math.max(...r.am.out) * 1.05;
  $('hw-t1').textContent = `AM/AM of the ${r.label}` + (r.memory ? ' (its static curve)' : '');
  lineChart($('hw-c1'), { xLabel: 'Input amplitude (1 = top of the model range)', yLabel: 'Output amplitude', yRange: [0, top], series: [
    { name: 'PA', x: r.am.r, y: r.am.out, color: HW.pa },
    { name: 'Linear', x: [0, top / g], y: [0, top], color: HW.ideal, dash: true },
    { name: 'Mean input', x: [r.rms_in, r.rms_in], y: [0, top], color: HW.cpe, dash: true },
    { name: 'Peak (99.99 %)', x: [r.peak_in, r.peak_in], y: [0, top], color: HW.sim, dash: true }] });
  $('hw-t2').textContent = `Spectrum at ${r.ibo} dB back-off (${r.bw_mhz} MHz carrier, ${r.fs_mhz} MHz sampling)`;
  lineChart($('hw-c2'), { xLabel: 'Frequency (MHz)', yLabel: 'PSD (dB)', unit: 'dB', yRange: [-90, 5], series: [
    { name: 'Ideal', x: r.f_mhz, y: r.spec.ideal, color: HW.ideal }, ...k.map(m => ({ name: N[m], x: r.f_mhz, y: r.spec[m], color: HW[m] }))] });
  const b = r.sweep.ibo, b0 = b[0], b1 = b[b.length - 1];
  $('hw-t3').textContent = 'Worst ACLR against the back-off';
  lineChart($('hw-c3'), { xLabel: 'Back-off (dB)', yLabel: 'ACLR (dB)', unit: 'dB', series: [
    ...k.map(m => ({ name: N[m], x: b, y: r.sweep[m].aclr, color: HW[m], markers: true })),
    ...(r.limits.aclr != null ? [hwLine(`Limit ${r.limits.aclr} dB`, b0, b1, r.limits.aclr, HW.lim)] : [])] });
  $('hw-t4').textContent = `${r.scheme} EVM against the back-off (TS 38.104 Annex ${r.band === 'fr2' ? 'C' : 'B'})`;
  lineChart($('hw-c4'), { xLabel: 'Back-off (dB)', yLabel: 'EVM (%)', unit: '%', series: [
    ...k.map(m => ({ name: N[m], x: b, y: r.sweep[m].evm, color: HW[m], markers: true })),
    ...(r.limits.evm != null ? [hwLine(`Limit ${r.limits.evm} %`, b0, b1, r.limits.evm, HW.lim)] : [])] });
  const ph = v => hwInterp(r.am.r, r.am.phase, v).toFixed(1) + '°';
  const items = k.map(m => [`${r.res[m].evm.toFixed(2)} % · ${r.res[m].aclr.toFixed(1)} dB`, `${N[m]}: EVM and worst ACLR at ${r.ibo} dB back-off`]);
  items.push([`${r.limits.evm == null ? 'n/a' : r.limits.evm + ' %'} · ${r.limits.aclr == null ? 'n/a' : r.limits.aclr + ' dB'}`, `BS limits for ${r.scheme}: EVM and ACLR (TS 38.104 ${r.band === 'fr2' ? '9.6.2, 9.7.3' : '6.5.2, 6.6.3'})`],
    [r.papr_db.toFixed(1) + ' dB', 'peak-to-average power ratio (99.99 %)'],
    [ph(r.rms_in) + ' · ' + ph(Math.min(r.peak_in, r.am.r[r.am.r.length - 1])), 'AM/PM at the mean input and at the peak'],
    [r.saturation.toFixed(3), 'input amplitude where the output saturates'],
    [`W = ${r.w.w}`, `EVM window in samples (Table ${r.w.table}: ${r.w.w_table} of ${r.w.nfft_table})`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']);
  kpi('hw-kpi', items);
  const adj = Object.keys(r.res[k[0]].aclr_all);
  $('hw-tab').innerHTML = `<table><thead><tr><th>${r.ibo} dB back-off</th><th>EVM</th>${adj.map(a => `<th>ACLR at ${a} MHz</th>`).join('')}</tr></thead><tbody>` +
    k.map(m => `<tr><td>${N[m]}</td><td>${r.res[m].evm.toFixed(2)} %</td>${adj.map(a => `<td>${r.res[m].aclr_all[a].toFixed(1)} dB</td>`).join('')}</tr>`).join('') +
    `<tr><td>Back-off sweep</td><td colspan="${adj.length + 1}">` + k.map(m => `${N[m]}: ` + b.map((v, i) => `${v} dB → ${r.sweep[m].evm[i].toFixed(1)} %, ${r.sweep[m].aclr[i].toFixed(1)} dB`).join(' · ')).join('<br>') + '</td></tr></tbody></table>';
}

function hwRf(r) {
  const irr = r.irr == null ? 'no image' : r.irr + ' dB';
  $('hw-t1').textContent = `Spectrum with data in the upper half only: image rejection ${irr}`;
  lineChart($('hw-c1'), { xLabel: 'Frequency (MHz)', yLabel: 'PSD (dB)', unit: 'dB', yRange: [-80, 5], series: [
    { name: 'Ideal', x: r.f_mhz, y: r.spec.ideal, color: HW.ideal }, { name: 'IQ + LO', x: r.f_mhz, y: r.spec.imp, color: HW.pa },
    { name: 'Compensated', x: r.f_mhz, y: r.spec.comp, color: HW.comp }] });
  $('hw-t2').textContent = '64QAM with IQ imbalance, before and after blind compensation';
  hwConst($('hw-c2'), [['IQ imbalance', r.const.iq, HW.pa], ['Compensated', r.const.iq_comp, HW.comp]]);
  $('hw-t3').textContent = `Converter: signal to noise and distortion against the bits (theory at Nyquist rate, and with the ${r.adc.inband_db} dB an oversampled carrier gains)`;
  lineChart($('hw-c3'), { xLabel: 'Bits per I and Q', yLabel: 'SNDR (dB)', unit: 'dB', series: [
    { name: 'Theory', x: r.adc.bits, y: r.adc.theory, color: HW.ideal, dash: true },
    { name: 'Oversampled', x: r.adc.bits, y: r.adc.theory.map(v => v + r.adc.inband_db), color: HW.cpe, dash: true },
    { name: 'Simulated OFDM', x: r.adc.bits, y: r.adc.sim, color: HW.tx, markers: true }] });
  $('hw-t4').textContent = `EVM against the frequency error at ${r.fc_ghz} GHz, ${r.scs} kHz: not corrected, and corrected from the cyclic prefix`;
  lineChart($('hw-c4'), { xLabel: 'Frequency error (ppm)', yLabel: 'EVM (%)', unit: '%', series: [
    { name: 'Not corrected', x: r.ppm.ppm, y: r.ppm.raw, color: HW.no, markers: true },
    { name: 'Corrected', x: r.ppm.ppm, y: r.ppm.cfo, color: HW.comp, markers: true }] });
  const e = r.evm;
  kpi('hw-kpi', [[irr, `image rejection (limit ${-r.image_limit[0]} dB above 10 dBm, TS 38.101-1)`],
    [e.iq.toFixed(2) + ' % → ' + e.iq_comp.toFixed(2) + ' %', 'EVM from IQ imbalance, before and after compensation'],
    [e.lo.toFixed(2) + ' %', `EVM from LO leakage at ${r.lo_dbc} dBc (limit ${r.leak_limit[0]} dBc above 10 dBm)`],
    [e.adc.toFixed(2) + ' %', `EVM from a ${r.bits}-bit ADC`],
    [r.hz + ' Hz', `${r.ppm_sel} ppm at ${r.fc_ghz} GHz (limits: BS ${r.freq_limits.bs_wa} ppm, UE ${r.freq_limits.ue} ppm)`],
    [e.cfo.toFixed(1) + ' % → ' + e.cfo_corr.toFixed(2) + ' %', 'EVM from that frequency error, before and after correction'],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const rows = [['IQ imbalance', e.iq], ['IQ imbalance, compensated', e.iq_comp], [`LO leakage, ${r.lo_dbc} dBc`, e.lo],
    [`ADC, ${r.bits} bits`, e.adc], [`Frequency error, ${r.hz} Hz`, e.cfo], ['Frequency error, corrected', e.cfo_corr]];
  $('hw-tab').innerHTML = '<table><thead><tr><th>Impairment alone (2 slots of 64QAM, 51 PRBs at 30 kHz)</th><th>EVM</th><th>SNR it allows</th></tr></thead><tbody>' +
    rows.map(([n, v]) => `<tr><td>${n}</td><td>${v.toFixed(2)} %</td><td>${v > 0 ? (-20 * Math.log10(v / 100)).toFixed(1) + ' dB' : '∞'}</td></tr>`).join('') + '</tbody></table>';
}

function hwBars(host, rows) {        // horizontal bars: EVM of each impairment alone
  const mx = Math.max(...rows.map(x => x.evm), 1e-9) * 1.1;
  host.innerHTML = rows.length ? rows.map(x => `<div style="display:flex;align-items:center;gap:10px;margin:8px 0;font-size:14px">
    <span style="width:190px;flex:none;color:#cfd6df">${x.name}</span>
    <span style="flex:1;background:#14181d;height:16px;position:relative"><span style="position:absolute;left:0;top:0;bottom:0;width:${(100 * x.evm / mx).toFixed(1)}%;background:${x.name === 'All together' ? '#ffffff' : '#338ced'}"></span></span>
    <span style="width:150px;flex:none;text-align:right;color:#f2f4f7">${x.evm.toFixed(2)} % · ${(-20 * Math.log10(x.evm / 100)).toFixed(1)} dB</span></div>`).join('')
    : '<p style="color:#9aa3ae">No impairment chosen.</p>';
}

function hwLink(r) {
  const K = ['ideal', 'none', 'ptrs', 'both'];
  const N = { ideal: 'No impairments', none: 'No tracking', ptrs: 'PT-RS', both: 'CFO + PT-RS' };
  const C = { ideal: HW.ideal, none: HW.none, ptrs: HW.ptrs, both: HW.comp };
  const lo = 1 / (2 * r.blocks), osc = ([...$('hw-lpn').options].find(o => o.value === r.pn) || { text: r.pn }).text;
  $('hw-t1').textContent = `Block error rate: MCS ${r.mcs}, ${r.n_rb} PRBs at ${r.scs} kHz, ${r.fc_ghz} GHz`;
  lineChart($('hw-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1.05],
    series: K.map(c => ({ name: N[c], x: r.snr, y: r.bler[c].map(v => Math.max(v, lo)), color: C[c], markers: true })) });
  $('hw-t2').textContent = 'Throughput';
  lineChart($('hw-c2'), { xLabel: 'SNR (dB)', yLabel: 'Mbit/s', unit: 'Mbit/s', yRange: [0, r.peak_mbps * 1.05],
    series: K.map(c => ({ name: N[c], x: r.snr, y: r.tput[c], color: C[c], markers: true })) });
  const raw = K.flatMap(c => r.raw[c]).filter(v => v > 0), rlo = raw.length ? Math.max(1e-6, Math.min(...raw) / 2) : 1e-4;
  $('hw-t3').textContent = 'Bit errors before decoding';
  lineChart($('hw-c3'), { xLabel: 'SNR (dB)', yLabel: 'Raw BER', yLog: true, yRange: [rlo, 0.6],
    series: K.map(c => ({ name: N[c], x: r.snr, y: r.raw[c].map(v => Math.max(v, rlo)), color: C[c], markers: true })) });
  $('hw-t4').textContent = 'EVM of each impairment alone (no noise, TS 38.104 Annex B) and the SNR it allows';
  hwBars($('hw-c4'), r.budget);
  const all = r.budget.length ? r.budget[r.budget.length - 1] : null;
  const at = c => { const i = r.bler[c].findIndex(v => v <= 0.1); return i < 0 ? `above ${r.snr[r.snr.length - 1]} dB` : `${r.snr[i]} dB`; };
  kpi('hw-kpi', [[at('ideal'), 'first SNR with at most 10 % block errors, no impairments'], [at('both'), 'the same with impairments, CFO correction and PT-RS'],
    [at('ptrs'), 'the same with the PT-RS only'], ...(all ? [[(-20 * Math.log10(all.evm / 100)).toFixed(1) + ' dB', `SNR the impairments allow (EVM ${all.evm.toFixed(2)} %)`]] : []),
    [r.tbs.toLocaleString() + ' bits', `transport block: Qm ${r.qm}, rate ${r.rate}/1024`],
    [r.ptrs_re + ' REs', `PT-RS per slot in ${r.ptrs_symbols} symbols`], [r.hz + ' Hz', `frequency error: ${r.ppm} ppm of ${r.fc_ghz} GHz`],
    [r.ms + ' ms', `run time, ${r.blocks} blocks per SNR`], ['Link ' + r.version, 'Propagon Link']]);
  $('hw-tab').innerHTML = `<table><thead><tr><th>Block error rate</th>${r.snr.map(s => `<th>${s} dB</th>`).join('')}</tr></thead><tbody>` +
    K.map(c => `<tr><td>${N[c]}</td>${r.bler[c].map(v => `<td>${v.toFixed(2)}</td>`).join('')}</tr>`).join('') +
    `<tr><td>Chain</td><td colspan="${r.snr.length}">oscillators: ${osc}; gNB PA: ${r.pa === 'none' ? 'ideal' : `${r.pa}, ${r.ibo} dB back-off`}; UE IQ imbalance: ${r.iq ? '0.5 dB, 3°, compensated' : 'none'}; UE ADC: ${r.adc ? r.adc + ' bits' : 'ideal'}; frequency error ${r.ppm} ppm; PT-RS ${r.ptrs_re} REs per slot</td></tr></tbody></table>`;
}

runner('hw-run', async () => {
  const r = await linkCall('impairments', { what: $('hw-what').value, pn_tx: $('hw-ptx').value, pn_rx: $('hw-prx').value,
    fc_ghz: num('hw-fc'), scs_khz: num('hw-scs'), scheme: $('hw-mod').value, pa_model: $('hw-pa').value, memory: $('hw-mem').value === '1',
    dpd: $('hw-dpd').value, backoff_db: num('hw-ibo'), band: $('hw-band').value, rapp_p: num('hw-rp'),
    iq_amp_db: num('hw-iqa'), iq_phase_deg: num('hw-iqp'), lo_dbc: num('hw-lo'), adc_bits: num('hw-adc'), ppm: num('hw-ppm'), rf_fc_ghz: num('hw-rfc'),
    link_fc_ghz: num('hw-lfc'), link_pn: $('hw-lpn').value, link_pa: $('hw-lpa').value, link_ibo: num('hw-libo'), link_dpd: $('hw-ldpd').value === '1',
    link_iq: $('hw-liq').value === '1', link_adc: num('hw-ladc'), link_ppm: num('hw-lppm'), ptrs_l: num('hw-pl'), ptrs_k: num('hw-pk'),
    mcs: num('hw-mcs'), n_rb: num('hw-nrb'), blocks: num('hw-nb'), snr_lo: num('hw-slo'), snr_hi: num('hw-shi') });
  if (r.error) { kpi('hw-kpi', [['Not possible', r.error]]); hwClear(); return; }
  ({ pn: hwPn, pa: hwPa, rf: hwRf, link: hwLink })[r.what](r);
});

// --- Link 2.0 module 5 (Link 2.0.0): link-to-system abstraction -----------------------------------
const AB = { miesm: '#338ced', miesm1: '#9cc7f5', eesm: '#e76624', capacity: '#00a888', linear: '#9aa3ae', live: '#ffffff',
  chase: '#e76624', ir: '#338ced', awgn: '#fbb315' };
const AB_KEY = { 'MIESM': 'miesm', 'MIESM, beta 1': 'miesm1', 'EESM': 'eesm', 'Capacity': 'capacity', 'Linear average': 'linear' };
const AB_Q = { 1: 'π/2-BPSK', 2: 'QPSK', 4: '16QAM', 6: '64QAM', 8: '256QAM', 10: '1024QAM' };
const abShow = () => { const w = $('ab-what').value;
  document.querySelectorAll('#ab [data-ab]').forEach(l => { l.style.display = l.dataset.ab.split(' ').includes(w) ? '' : 'none'; }); };
$('ab-what').addEventListener('change', abShow); abShow();
const abClear = () => ['ab-c1', 'ab-c2', 'ab-c3', 'ab-c4', 'ab-tab'].forEach(id => $(id).innerHTML = '');
const abPos = a => a.map(v => (v > 0 ? v : NaN));
const abPct = v => (v == null ? 'n/a' : v < 0.001 && v > 0 ? v.toExponential(1) : (100 * v).toFixed(1) + ' %');
const abMcs = r => `MCS ${r.mcs} (${r.table}): ${AB_Q[r.qm]}, rate ${r.rate}/1024`;

function abEsm(r) {
  const n = r.sinr.length, f = r.f;
  $('ab-t1').textContent = `SINR of each subcarrier, ${r.channel.replace(',', ' ')} ns, ${r.speed} km/h, ${r.rx} antenna${r.rx > 1 ? 's' : ''}`;
  const line = (row, key) => ({ name: `${row.name}: ${row.esm.toFixed(2)} dB`, x: [f[0], f[f.length - 1]], y: [row.esm, row.esm], color: AB[key], dash: true });
  lineChart($('ab-c1'), { xLabel: 'Frequency (MHz)', yLabel: 'SINR (dB)', unit: 'dB', series: [
    { name: 'First data symbol', x: f, y: r.sinr[0], color: '#cfd6df' },
    ...(r.speed > 0 ? [{ name: 'Last data symbol', x: f, y: r.sinr[n - 1], color: '#68717d' }] : []),
    ...r.rows.filter(x => x.name !== 'MIESM, beta 1').map(x => line(x, AB_KEY[x.name]))] });
  $('ab-t2').textContent = `Where each mapping lands on the AWGN curve of ${AB_Q[r.qm]} ${r.rate}/1024 (52 PRBs)`;
  const lo = 1e-4;
  const ser = [{ name: 'AWGN (model)', x: r.grid, y: abPos(r.awgn), color: AB.awgn }];
  r.rows.forEach(x => ser.push({ name: x.name, x: [x.esm], y: [Math.max(x.bler, lo)], scatter: true, color: AB[AB_KEY[x.name]] }));
  if (r.live) ser.push({ name: `Decoded on this drop: ${abPct(r.live.bler)}`, x: [r.grid[0], r.grid[r.grid.length - 1]],
    y: [Math.max(r.live.bler, lo), Math.max(r.live.bler, lo)], color: AB.live, dash: true });
  lineChart($('ab-c2'), { xLabel: 'Effective SINR (dB)', yLabel: 'Block error rate', yLog: true, yRange: [lo, 1.05], series: ser });
  $('ab-t3').textContent = 'Block error rate on this drop against its mean SINR';
  const s3 = r.rows.map(x => ({ name: x.name, x: r.shifts, y: abPos(r.sweep[x.name]), color: AB[AB_KEY[x.name]], dash: x.name === 'MIESM, beta 1' }));
  if (r.live) s3.push({ name: `Decoded (${r.live.n} blocks)`, x: [r.snr], y: [Math.max(r.live.bler, lo)], scatter: true, color: AB.live });
  lineChart($('ab-c3'), { xLabel: 'Mean SINR of the drop (dB)', yLabel: 'Block error rate', yLog: true, yRange: [lo, 1.05], series: s3 });
  $('ab-t4').textContent = `Each of the ${r.C} code block${r.C > 1 ? 's' : ''}: error probability (MIESM) and decoded`;
  const k = r.cb_sinr.map((_, i) => i + 1);
  lineChart($('ab-c4'), { xLabel: 'Code block', yLabel: 'Error probability', yRange: [0, 1.05], xRange: [0.5, r.C + 0.5], series: [
    { name: 'Model', x: k, y: r.cb_bler, stems: true, color: AB.miesm },
    ...(r.live ? [{ name: 'Decoded', x: k, y: r.live.cb, scatter: true, color: AB.live }] : [])] });
  const m = r.rows[0];
  kpi('ab-kpi', [[m.esm.toFixed(2) + ' dB', `MIESM effective SINR (beta ${m.beta.toFixed(2)}) at a mean SINR of ${r.snr} dB`],
    [abPct(m.bler), 'block error rate the model predicts'],
    ...(r.live ? [[abPct(r.live.bler), `decoded: ${r.live.errors} of ${r.live.n} blocks failed`]] : []),
    [r.thr.toFixed(2) + ' dB', `${abMcs(r)} reaches 10 % on AWGN`], [r.tbs.toLocaleString() + ' bits', `TBS, ${r.C} code block${r.C > 1 ? 's' : ''}, 52 PRBs`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('ab-tab').innerHTML = `<table><thead><tr><th>Mapping</th><th>beta</th><th>Effective SINR (dB)</th><th>Predicted block error rate</th></tr></thead><tbody>` +
    r.rows.map(x => `<tr><td>${x.name}</td><td>${['Capacity', 'Linear average'].includes(x.name) ? '–' : x.beta.toFixed(3)}</td><td>${x.esm.toFixed(2)}</td><td>${abPct(x.bler)}</td></tr>`).join('') +
    (r.live ? `<tr><td>Decoded on this drop</td><td></td><td></td><td>${abPct(r.live.bler)} (${r.live.errors} of ${r.live.n})</td></tr>` : '') +
    `<tr><td>Code blocks (MIESM)</td><td colspan="3">${r.cb_sinr.map((s, i) => `${i + 1}: ${s.toFixed(2)} dB, ${abPct(r.cb_bler[i])}`).join(' · ')}</td></tr></tbody></table>`;
}

function abAwgn(r) {
  const col = { 2: '#ff6b6b', 6: '#fbb315', 24: '#00a888', 52: '#338ced', 106: '#9b8cff', 273: '#cfd6df' };
  $('ab-t1').textContent = `${abMcs(r)} on AWGN: the model on six allocations`;
  const ser = r.sizes.map(n => ({ name: n + ' PRBs', x: r.grid, y: abPos(r.curves[n]), color: col[n] }));
  if (r.ship) ser.push({ name: '52 PRBs, decoder', x: r.ship.snr, y: abPos(r.ship.bler), scatter: true, color: col[52] });
  r.checks.forEach(c => ser.push({ name: c.n + ' PRBs, decoder', x: c.snr, y: abPos(c.bler), scatter: true, color: col[c.n] || '#ffffff' }));
  lineChart($('ab-c1'), { xLabel: 'SNR (dB)', yLabel: 'Block error rate', yLog: true, yRange: [1e-3, 1.05], series: ser });
  $('ab-t2').textContent = 'SNR for 10 % block errors against the allocation';
  lineChart($('ab-c2'), { xLabel: 'PRBs', yLabel: 'SNR (dB)', unit: 'dB', xLog: true, series: [
    { name: 'Model', x: r.prbs, y: r.line, color: AB.miesm, markers: true },
    { name: 'One curve for every size', x: [r.prbs[0], r.prbs[r.prbs.length - 1]], y: [r.thr52, r.thr52], color: AB.linear, dash: true },
    ...(r.checks.length || r.ship ? [{ name: 'Decoder', x: [...(r.ship ? [52] : []), ...r.checks.map(c => c.n)],
      y: [...(r.ship ? [r.ship.thr] : []), ...r.checks.map(c => c.sim)], scatter: true, color: AB.live }] : [])] });
  const qs = Object.keys(r.params), mc = ['#338ced', '#e76624', '#00a888', '#fbb315', '#9b8cff'];
  $('ab-t3').textContent = 'Decoder loss fitted to each AWGN curve';
  lineChart($('ab-c3'), { xLabel: 'Code rate × 1024', yLabel: 'Loss (dB)', unit: 'dB', series: qs.map((q, i) => ({
    name: AB_Q[q], x: r.params[q].rate, y: r.params[q].delta, color: mc[i], markers: true })) });
  $('ab-t4').textContent = 'Slope factor fitted to each AWGN curve (1 = the normal approximation)';
  lineChart($('ab-c4'), { xLabel: 'Code rate × 1024', yLabel: 'Slope factor', series: qs.map((q, i) => ({
    name: AB_Q[q], x: r.params[q].rate, y: r.params[q].kappa, color: mc[i], markers: true })) });
  const S = r.summary;
  kpi('ab-kpi', [[r.delta.toFixed(2) + ' dB', `decoder loss of ${abMcs(r)}`], [r.kappa.toFixed(2), 'slope factor'],
    [r.thr52.toFixed(2) + ' dB', '10 % on 52 PRBs (model)' + (r.ship ? `; decoder ${r.ship.thr.toFixed(2)} dB` : '')],
    [S.model.rms.toFixed(2) + ' dB', `model against the decoder on ${S.n} other allocations (rms; max ${S.model.max_abs.toFixed(2)})`],
    [S.curve.rms.toFixed(2) + ' dB', `the 52-PRB curve used for every size (rms; max ${S.curve.max_abs.toFixed(2)})`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const rows = r.checks.map(c => `<tr><td>${c.n}</td><td>${c.tbs.toLocaleString()}</td><td>${c.C}</td><td>${c.sim.toFixed(2)}</td><td>${c.model.toFixed(2)}</td><td>${(c.model - c.sim >= 0 ? '+' : '') + (c.model - c.sim).toFixed(2)}</td><td>${(r.thr52 - c.sim >= 0 ? '+' : '') + (r.thr52 - c.sim).toFixed(2)}</td></tr>`);
  $('ab-tab').innerHTML = rows.length ? `<table><thead><tr><th>PRBs</th><th>TBS</th><th>Code blocks</th><th>Decoder, 10 % (dB)</th><th>Model (dB)</th><th>Model error</th><th>52-PRB curve error</th></tr></thead><tbody>${rows.join('')}</tbody></table>`
    : `<p>The decoder was checked on other allocations for 12 MCS (QPSK 30, 120, 308, 602; 16QAM 378, 553; 64QAM 466, 666, 873; 256QAM 711, 885; 1024QAM 853 per 1024). Pick one of them to see the checks.</p>`;
}

function abFading(r) {
  const e = r.entry, A = e.acc, lo = 1e-3;
  const M = [['miesm', 'MIESM'], ['eesm', 'EESM'], ['capacity', 'Capacity'], ['linear', 'Linear average']];
  $('ab-t1').textContent = `${AB_Q[e.qm]} ${e.rate}/1024 on ${e.drops} fading drops: block errors against the effective SINR`;
  const ser = [{ name: 'AWGN (model)', x: r.x, y: abPos(r.awgn), color: AB.awgn }];
  M.forEach(([k, name]) => { const b = A[k].bins.filter(v => v[1] >= 20);
    ser.push({ name, x: b.map(v => v[0]), y: b.map(v => Math.max(v[2] / v[1], lo)), markers: true, color: AB[k] }); });
  lineChart($('ab-c1'), { xLabel: 'Effective SINR minus the AWGN 10 % point (dB)', yLabel: 'Block error rate', yLog: true, yRange: [lo, 1.05], series: ser });
  const qs = Object.keys(r.betas), mc = ['#338ced', '#e76624', '#00a888', '#fbb315', '#9b8cff'];
  const lineOf = (m, q) => { const [a, b] = r.lines[m][q], x = r.betas[q].rate; const x0 = Math.min(...x), x1 = Math.max(...x);
    return { x: [x0, x1], y: [Math.exp(a + b * x0 / 1024), Math.exp(a + b * x1 / 1024)] }; };
  $('ab-t2').textContent = 'EESM beta: each MCS (dots) and the line the model uses';
  lineChart($('ab-c2'), { xLabel: 'Code rate × 1024', yLabel: 'beta', yLog: true, series: qs.flatMap((q, i) => [
    { name: AB_Q[q], x: r.betas[q].rate, y: r.betas[q].eesm, scatter: true, color: mc[i] }, { name: AB_Q[q] + ' line', ...lineOf('eesm', q), color: mc[i] }]) });
  $('ab-t3').textContent = 'MIESM beta: each MCS (dots) and the line the model uses';
  lineChart($('ab-c3'), { xLabel: 'Code rate × 1024', yLabel: 'beta', yRange: [0, 2.5], series: qs.flatMap((q, i) => [
    { name: AB_Q[q], x: r.betas[q].rate, y: r.betas[q].miesm, scatter: true, color: mc[i] }, { name: AB_Q[q] + ' line', ...lineOf('miesm', q), color: mc[i] }]) });
  $('ab-t4').textContent = `Spread of each mapping for ${AB_Q[e.qm]}: the random dB error that explains the decoder's outcomes`;
  lineChart($('ab-c4'), { xLabel: 'Code rate × 1024', yLabel: 'Spread (dB)', unit: 'dB', series: M.map(([k, name]) => ({
    name, x: r.spread[k].rate, y: r.spread[k].sigma, color: AB[k], markers: true })) });
  const md = r.median;
  kpi('ab-kpi', [[md.miesm.sigma.toFixed(2) + ' dB', 'spread of calibrated MIESM (median of 47 MCS)'], [md.eesm.sigma.toFixed(2) + ' dB', 'calibrated EESM'],
    [md.capacity.sigma.toFixed(2) + ' dB', 'capacity mapping'], [md.linear.sigma.toFixed(2) + ' dB', `linear average (and ${md.linear.bias.toFixed(2)} dB bias)`],
    [e.beta.miesm.toFixed(3) + ' · ' + e.beta.eesm.toFixed(2), `beta of MIESM · EESM for ${AB_Q[e.qm]} ${e.rate}/1024`],
    [r.total_drops.toLocaleString() + ' drops', `decoded: TDL-A/B/C/D, ${r.settings.delay_spreads_ns.join(', ')} ns, 1 or 2 antennas`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const nm = { miesm: 'MIESM, beta per MCS', miesm_qm: 'MIESM, beta per modulation', miesm_beta1: 'MIESM, beta 1', eesm: 'EESM, beta per MCS',
    eesm_qm: 'EESM, beta per modulation', capacity: 'Capacity', linear: 'Linear average' };
  const bq = k => (k.startsWith('miesm') ? (k === 'miesm_beta1' ? 1 : k === 'miesm_qm' ? r.per_qm[e.qm].miesm : e.beta.miesm)
    : k.startsWith('eesm') ? (k === 'eesm_qm' ? r.per_qm[e.qm].eesm : e.beta.eesm) : null);
  $('ab-tab').innerHTML = `<table><thead><tr><th>${AB_Q[e.qm]} ${e.rate}/1024, ${e.drops} drops, ${e.errors} failed</th><th>beta</th><th>Bias (dB)</th><th>Spread (dB)</th><th>Log-likelihood</th></tr></thead><tbody>` +
    Object.keys(nm).map(k => `<tr><td>${nm[k]}</td><td>${bq(k) == null ? '–' : bq(k).toFixed(3)}</td><td>${(A[k].bias_db >= 0 ? '+' : '') + A[k].bias_db.toFixed(2)}</td><td>${A[k].sigma_db.toFixed(2)}</td><td>${A[k].loglik_tb.toFixed(1)}</td></tr>`).join('') + '</tbody></table>';
}

function abHarq(r) {
  const g = r.grid, lo = 1e-4, nm = m => (m === 'ir' ? 'IR' : 'Chase');
  $('ab-t1').textContent = `${abMcs(r)}: block errors after each transmission, every one at the same SNR`;
  const ser = [{ name: '1 transmission', x: g, y: abPos(r.res.ir.after[0]), color: '#cfd6df' }];
  [1, 2, 3].forEach(k => { ser.push({ name: `Chase, ${k + 1}`, x: g, y: abPos(r.res.chase.after[k]), color: AB.chase, dash: true });
    ser.push({ name: `IR, ${k + 1}`, x: g, y: abPos(r.res.ir.after[k]), color: AB.ir }); });
  r.equal.forEach(e => ser.push({ name: `${nm(e.mode)}, 2, decoder`, x: e.snr, y: e.sim.map(v => Math.max(v, lo)), scatter: true, color: AB[e.mode] }));
  lineChart($('ab-c1'), { xLabel: 'SNR of each transmission (dB)', yLabel: 'Block error rate', yLog: true, yRange: [lo, 1.05], series: ser });
  const ck = r.checks.filter(c => c.first_offset_db === r.first);
  $('ab-t2').textContent = ck.length ? `A retransmission after a failed first one at ${ck[0].first_snr_db.toFixed(2)} dB: model and decoder`
    : 'Checks against the decoder exist for QPSK 308 and 602, 16QAM 553, 64QAM 666 and 873, 256QAM 797, 1024QAM 853 (per 1024)';
  if (ck.length) lineChart($('ab-c2'), { xLabel: 'SNR of the retransmission (dB)', yLabel: 'Block error rate after combining', yLog: true, yRange: [3e-3, 1.05],
    series: ck.flatMap(c => [{ name: nm(c.mode) + ', model', x: c.snr2_db, y: abPos(c.bler_combined_model), color: AB[c.mode] },
      { name: nm(c.mode) + ', decoder', x: c.snr2_db, y: abPos(c.bler_combined_sim), scatter: true, color: AB[c.mode] }]) });
  else $('ab-c2').innerHTML = '';
  $('ab-t3').textContent = 'Coded bits received after each transmission (all code blocks)';
  const k4 = [1, 2, 3, 4];
  lineChart($('ab-c3'), { xLabel: 'Transmissions', yLabel: 'Distinct coded bits', xRange: [0.6, 4.4], series: [
    { name: 'Chase', x: k4, y: r.res.chase.bits, color: AB.chase, markers: true }, { name: 'IR (rv 0, 2, 3, 1)', x: k4, y: r.res.ir.bits, color: AB.ir, markers: true }] });
  $('ab-t4').textContent = 'All checks: SNR for 10 % after two transmissions, model against decoder';
  const ok = c => c.sim != null && isFinite(c.sim), all = r.all.filter(ok), eq = r.all_equal.filter(ok);
  const xs = [...all, ...eq].map(c => c.sim), lim = [Math.min(...xs) - 1, Math.max(...xs) + 1];
  const pick = (L, m) => ({ x: L.filter(c => c.mode === m).map(c => c.sim), y: L.filter(c => c.mode === m).map(c => c.model) });
  lineChart($('ab-c4'), { xLabel: 'Decoder (dB)', yLabel: 'Model (dB)', unit: 'dB', xRange: lim, yRange: lim, series: [
    { name: 'Equal', x: lim, y: lim, color: '#68717d', dash: true },
    { name: 'Chase, retransmission at another SNR', ...pick(all, 'chase'), scatter: true, color: AB.chase },
    { name: 'IR, retransmission at another SNR', ...pick(all, 'ir'), scatter: true, color: AB.ir },
    { name: 'Chase, both at one SNR', ...pick(eq, 'chase'), scatter: true, color: '#fbb315' },
    { name: 'IR, both at one SNR', ...pick(eq, 'ir'), scatter: true, color: '#9b8cff' }] });
  const S = r.summary, mx = (m, k) => (S[m][k] ? S[m][k].max_abs.toFixed(2) + ' dB' : 'n/a');
  kpi('ab-kpi', [[r.thr.toFixed(2) + ' dB', `${abMcs(r)}: 10 % with one transmission`],
    [mx('chase', 'equal') + ' · ' + mx('ir', 'equal'), 'largest model error, both transmissions at one SNR: chase · IR'],
    [S.chase.retx.model_error_db.max_abs.toFixed(2) + ' dB', 'chase: largest error for a retransmission at another SNR'],
    [S.ir.retx.effective_sinr_error_db.max_abs.toFixed(2) + ' dB', `IR: largest error in effective SINR for a retransmission at another SNR (${S.ir.retx.model_error_db.max_abs.toFixed(1)} dB in its SNR)`],
    [mx('chase', 'fading') + ' · ' + mx('ir', 'fading'), 'on fading drops: largest SINR shift that would match the decoder, chase · IR'],
    [r.tbs.toLocaleString() + ' bits', `TBS on ${r.G.toLocaleString()} coded bits (52 PRBs)`], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const rows = r.checks.map(c => `<tr><td>${c.mode === 'ir' ? 'IR, rv 2' : 'Chase, rv 0'}</td><td>first at ${c.first_snr_db.toFixed(2)} dB (${c.first_offset_db} dB), AWGN</td><td>${abPct(c.bler_first_sim)} · ${abPct(c.bler_first_model)}</td><td>10 % at ${c.threshold2_sim_db.toFixed(2)} · ${c.threshold2_model_db.toFixed(2)} dB</td></tr>`)
    .concat(r.equal.map(e => `<tr><td>${e.mode === 'ir' ? 'IR, rv 0 then 2' : 'Chase, rv 0 twice'}</td><td>both at one SNR, AWGN</td><td></td><td>10 % at ${e.thr_sim.toFixed(2)} · ${e.thr_model.toFixed(2)} dB</td></tr>`))
    .concat((r.fading || []).map(e => `<tr><td>${e.mode === 'ir' ? 'IR, rv 0 then 2' : 'Chase, rv 0 twice'}</td><td>each on its own TDL drop, same mean SNR (${e.tb} blocks)</td><td>${e.first} of ${e.tb} failed</td><td>${e.sim} · ${e.model.toFixed(0)} blocks fail both${e.bias == null ? '' : ` (matched by a ${e.bias >= 0 ? '+' : ''}${e.bias.toFixed(2)} dB shift)`}</td></tr>`));
  $('ab-tab').innerHTML = `<table><thead><tr><th>Check</th><th>Transmissions</th><th>First: decoder · model</th><th>After two: decoder · model</th></tr></thead><tbody>` +
    (rows.length ? rows.join('') : `<tr><td colspan="4">No decoder check for this MCS: see the scatter of all checks.</td></tr>`) + '</tbody></table>';
}

runner('ab-run', async () => {
  const r = await linkCall('abstraction', { what: $('ab-what').value, channel: $('ab-model').value, speed_kmh: num('ab-v'),
    n_rx: parseInt($('ab-rx').value), offset_db: num('ab-s'), table: $('ab-mt').value, mcs: num('ab-mcs'), blocks: num('ab-nb'),
    first_db: num('ab-first'), seed: num('ab-seed') });
  if (r.error) { kpi('ab-kpi', [['Not possible', r.error]]); abClear(); return; }
  ({ esm: abEsm, awgn: abAwgn, fading: abFading, harq: abHarq })[r.what](r);
});

// --- Link 3.0 module 1: 6G waveforms ----------------------------------------------------------------
const WF_COL = { 'OFDM': '#338ced', 'DFT-s-OFDM': '#e76624', 'ZT-DFT-s-OFDM': '#fbb315', 'OTFS': '#00a888', 'CP-OTFS': '#5fd3a5',
  'AFDM': '#9b8cff', 'OCDM': '#cfd6df' };
const WF_RX = { 'one-tap': 'one-tap', 'fde': 'MMSE-FDE', 'lmmse': 'LMMSE' };
const WF_AX = { 'ofdm': ['Subcarrier', 'OFDM symbol'], 'dfts-ofdm': ['Sample in the symbol (before the DFT)', 'DFT-s-OFDM symbol'],
  'zt-dfts-ofdm': ['Sample in the symbol (before the DFT)', 'DFT-s-OFDM symbol'], 'otfs': ['Delay bin', 'Doppler bin'], 'cp-otfs': ['Delay bin', 'Doppler bin'] };
const wfShow = () => { const w = $('wf-what').value, paper = $('wf-sc').value === 'paper';
  document.querySelectorAll('#wf [data-wf]').forEach(l => {
    l.style.display = l.dataset.wf.split(' ').includes(w) && (!('tdl' in l.dataset) || !paper) ? '' : 'none'; }); };
$('wf-what').addEventListener('change', wfShow);
$('wf-sc').addEventListener('change', () => { $('wf-v').value = $('wf-sc').value === 'thz' ? '3' : '500'; wfShow(); });
$('wf-est').addEventListener('change', () => { const m = $('wf-mcs').value, p = $('wf-est').value === 'pilots';
  if (p && (m === '4,3/4' || m === '6,2/3')) $('wf-mcs').value = '2,1/2'; else if (!p && m === '2,1/2') $('wf-mcs').value = '4,3/4'; });
wfShow();
const wfClear = () => ['wf-c1', 'wf-c2', 'wf-c3', 'wf-c4', 'wf-tab', 'wf-note'].forEach(id => $(id).innerHTML = '');
const wfPos = a => a.map(v => (v > 0 ? v : NaN));
const wfGap = (xs, ys) => ({ x: xs.flatMap((v, i) => (i ? [NaN, v] : [v])), y: ys.flatMap((v, i) => (i ? [NaN, v] : [v])) });
const wfSetup = r => r.scenario === 'paper' ? `the AFDM paper's 3 paths (Doppler up to ${r.fd} Hz)`
  : `${{ train: 'TDL-C 300 ns at 4 GHz', rich: 'TDL-A 1000 ns at 4 GHz', thz: 'TDL-D 10 ns at 140 GHz' }[r.scenario]}, ${r.fd} Hz Doppler`;
const wfFrame = r => `${r.grid[0]} × ${r.grid[1]} of ${r.scs >= 1e6 ? r.scs / 1e6 + ' MHz' : r.scs / 1e3 + ' kHz'} (${r.fs_mhz} MHz), prefix ${r.cp}`;

function wfBars(host, rows) {        // stacked bars: what each waveform's time samples carry
  const seg = [['data', '#338ced', 'data'], ['pil', '#fbb315', 'pilots and guards'], ['pre', '#68717d', 'prefix or zero tail']];
  host.innerHTML = rows.map(x => `<div style="display:flex;align-items:center;gap:10px;margin:8px 0;font-size:14px">
    <span style="width:120px;flex:none;color:#cfd6df">${x.name}</span>
    <span style="flex:1;display:flex;height:16px;background:#14181d">${seg.map(([k, c]) => `<span title="${x.name}: ${x[k].toFixed(1)} % ${seg.find(s => s[0] === k)[2]}" style="width:${x[k].toFixed(2)}%;background:${c}"></span>`).join('')}</span>
    <span style="width:110px;flex:none;text-align:right;color:#f2f4f7">${x.data.toFixed(1)} % data</span></div>`).join('') +
    `<div style="display:flex;gap:16px;margin-top:10px;font-size:13px;color:#c9ced6">${seg.map(([, c, n]) => `<span style="display:inline-flex;align-items:center;gap:6px"><i style="display:inline-block;width:12px;height:12px;background:${c}"></i>${n}</span>`).join('')}</div>`;
}

function wfFrames(r) {
  const sel = r.rows.find(x => x.kind === r.kind), name = sel.name, k = r.hm.length, step = r.hm_step;
  const idx = [...Array(k).keys()].map(i => Math.round(i * step));
  $('wf-t1').textContent = `Effective channel of ${name}: |H| from each transmitted to each received symbol` + (step > 1 ? ` (largest of each ${step} × ${step})` : '');
  heatmap($('wf-c1'), { z: r.hm, x: idx, y: idx, xLabel: 'Transmitted symbol', yLabel: 'Received symbol', unit: 'dB', floor: 50 });
  $('wf-t2').textContent = `Post-detection SINR of every symbol at ${r.snr} dB, channel known (LMMSE solid, usual receiver dashed)`;
  const ser = r.rows.map(x => ({ name: x.name, x: r.cdf[x.name].x, y: r.pct, color: WF_COL[x.name] }));
  r.rows.filter(x => r.cdf[x.name].usual).forEach(x => ser.push({ name: `${x.name}, ${WF_RX[x.receiver]}`, x: r.cdf[x.name].usual, y: r.pct, color: WF_COL[x.name], dash: true }));
  lineChart($('wf-c2'), { xLabel: 'SINR (dB)', yLabel: 'Share of symbols below', yRange: [0, 1], series: ser });
  if (r.rx.line) {
    $('wf-t3').textContent = `Received ${name} frame at ${r.snr} dB: every chirp, the pilot at chirp 0 (dashed: the pilot alone, no noise)`;
    lineChart($('wf-c3'), { xLabel: 'Chirp', yLabel: 'Power (dB)', unit: 'dB', series: [
      { name: 'Received', x: r.rx.x, y: r.rx.y, color: WF_COL[name] }, { name: 'Pilot alone', x: r.rx.x, y: r.rx.pilot, color: '#ffffff', dash: true }] });
  } else {
    const [xl, yl] = WF_AX[r.kind];
    $('wf-t3').textContent = `Received ${name} frame at ${r.snr} dB in its own domain, with the pilots`;
    heatmap($('wf-c3'), { z: r.rx.z, x: [...Array(r.rx.cols).keys()], y: [...Array(r.rx.rows).keys()], xLabel: xl, yLabel: yl, unit: 'dB', floor: 50, height: 300 });
  }
  $('wf-t4').textContent = `Paths the ${name} receiver found from its pilots: ${r.est.delay.length}` + (r.truth.kind === 'paths' ? ' (white: the true paths)' : ` (grey: the TDL taps, each with Doppler up to ±${r.fd} Hz)`);
  const s4 = [];
  if (r.truth.kind === 'paths') s4.push({ name: 'True paths', ...wfGap(r.truth.delay, r.truth.doppler), markers: true, color: '#ffffff' });
  else s4.push({ name: 'TDL taps', x: r.truth.delay.flatMap(d => [d, d, NaN]), y: r.truth.delay.flatMap(() => [-r.fd, r.fd, NaN]), color: '#68717d' });
  s4.push({ name: 'Found', ...wfGap(r.est.delay, r.est.doppler), markers: true, color: WF_COL[name] });
  const dmax = Math.max(...r.truth.delay, ...r.est.delay, 0.01), fmax = Math.max(r.fd, ...r.est.doppler.map(Math.abs), 1) * 1.25;
  lineChart($('wf-c4'), { xLabel: 'Delay (µs)', yLabel: 'Doppler (Hz)', unit: '', xRange: [Math.min(0, ...r.est.delay) - 0.05 * dmax, dmax * 1.1], yRange: [-fmax, fmax], series: s4 });
  const L = r.layout;
  kpi('wf-kpi', [[`${sel.n} · ${sel.samples}`, `${name} symbols · time samples (${sel.us} µs; ${wfFrame(r)})`],
    [sel.prefix.toFixed(1) + ' %', 'prefix overhead'],
    [sel.pilots.toFixed(1) + ' %', `pilots and guards (${L.pilots} pilot${L.pilots > 1 ? 's' : ''}, ${L.guards} guard${L.guards === 1 ? '' : 's'}${L.boost ? `, pilot ${L.boost > 0 ? '+' : ''}${L.boost} dB` : ''})`],
    [sel.sinr.toFixed(1) + ' dB', `mean SINR after LMMSE; 10 % of symbols below ${sel.p10.toFixed(1)} dB`],
    [sel.nmse.toFixed(1) + ' dB', `channel estimation error from the pilots (${sel.paths} paths)`],
    [r.fd + ' Hz', `maximum Doppler, ${(100 * r.fd_scs).toFixed(1)} % of the subcarrier spacing`], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('wf-note').textContent = `One drop of ${wfSetup(r)}; frames of ${wfFrame(r)}. A steep SINR curve means every symbol sees the whole channel (its diversity), which the code needs; a spread curve means some symbols sit in a fade. ` +
    (r.kind === 'ocdm' ? 'OCDM\'s chirps put every path with the same delay minus Doppler on the same pilot chirp, so its pilot cannot tell delay from Doppler: compare OCDM with the channel known.' : 'The estimator matches the pilot\'s response to a fine grid of delays (1/8 sample) and Dopplers, one path at a time.');
  $('wf-tab').innerHTML = `<table><thead><tr><th>Waveform</th><th>Frame</th><th>Symbols · samples</th><th>Prefix</th><th>Pilots and guards</th><th>LMMSE SINR: mean · 10 %</th><th>Usual receiver: mean SINR</th><th>Estimation error · paths</th></tr></thead><tbody>` +
    r.rows.map(x => `<tr><td>${x.name}</td><td>${x.describe}</td><td>${x.n} · ${x.samples}</td><td>${x.prefix.toFixed(1)} %</td><td>${x.pilots.toFixed(1)} %</td><td>${x.sinr.toFixed(1)} · ${x.p10.toFixed(1)} dB</td><td>${WF_RX[x.receiver]}: ${x.usual.toFixed(1)} dB</td><td>${x.nmse.toFixed(1)} dB · ${x.paths}</td></tr>`).join('') + '</tbody></table>';
}

function wfLink(r) {
  const nf = r.res[0].frames[0], lo = Math.min(0.5 / nf, 0.02), main = r.res.length <= 4;
  const what = `${{ 2: 'QPSK', 4: '16QAM', 6: '64QAM' }[r.qm]} rate ${r.rate}, ${r.estimation === 'pilots' ? 'channel from pilots' : 'channel known'}${r.pn !== 'none' ? ', phase noise' : ''}`;
  $('wf-t1').textContent = `Block error rate, ${what}; ${r.receiver === 'lmmse' ? 'LMMSE for all' : r.res.map(x => `${x.name} ${WF_RX[x.detector]}`).join(', ')}`;
  lineChart($('wf-c1'), { xLabel: 'SNR (dB)', yLabel: 'Block error rate', yLog: true, yRange: [lo, 1.05], series: r.res.map(x => ({
    name: x.name, x: r.snr, y: wfPos(x.bler), color: WF_COL[x.name], markers: true })) });
  $('wf-t2').textContent = 'Throughput: decoded bits per second per hertz, every overhead counted' + (main ? ' (dashed: no errors)' : '');
  lineChart($('wf-c2'), { xLabel: 'SNR (dB)', yLabel: 'bit/s/Hz', series: [...r.res.map(x => ({ name: x.name, x: r.snr, y: x.tput, color: WF_COL[x.name], markers: true })),
    ...(main ? r.res.map(x => ({ name: x.name + ', no errors', x: [r.snr[0], r.snr[r.snr.length - 1]], y: [x.peak, x.peak], color: WF_COL[x.name], dash: true })) : [])] });
  if (r.estimation === 'pilots') {
    $('wf-t3').textContent = 'Channel estimation error from the pilots';
    lineChart($('wf-c3'), { xLabel: 'SNR (dB)', yLabel: 'NMSE of H (dB)', unit: 'dB', series: r.res.map(x => ({ name: x.name, x: r.snr, y: x.nmse, color: WF_COL[x.name], markers: true })) });
  } else {
    $('wf-t3').textContent = 'Mean post-detection SINR of the data symbols';
    lineChart($('wf-c3'), { xLabel: 'SNR (dB)', yLabel: 'SINR (dB)', unit: 'dB', series: [{ name: 'SNR', x: r.snr, y: r.snr, color: '#68717d', dash: true },
      ...r.res.map(x => ({ name: x.name, x: r.snr, y: x.sinr, color: WF_COL[x.name], markers: true }))] });
  }
  $('wf-t4').textContent = 'What each frame\'s time samples carry';
  wfBars($('wf-c4'), r.res.map(x => ({ name: x.name, data: 100 * x.data / x.samples, pil: 100 * (x.n - x.data) / x.samples, pre: 100 * (x.samples - x.n) / x.samples })));
  const top = r.snr.length - 1;
  kpi('wf-kpi', [...r.res.map(x => [dB1(cross10(r.snr, x.bler)), `${x.name}: 10 % block errors (${WF_RX[x.detector]})`]),
    [nf + ' frames', `per SNR, the same channel drops for every waveform (${wfSetup(r)})`], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('wf-note').textContent = `Frames of ${wfFrame(r)}. Each frame is a new channel drop; every SNR reuses its noise, scaled. The transport block fills the data symbols (TS 38.214 TBS, LDPC coded and rate matched), and the LLRs come from each symbol's post-detection SINR.` +
    (r.estimation === 'pilots' ? ' With pilots the receiver finds the channel\'s delay-Doppler paths from them and rebuilds the whole frame\'s channel; OFDM and DFT-s-OFDM pilots must repeat in time as often as the Doppler needs.' : '');
  $('wf-tab').innerHTML = `<table><thead><tr><th>Waveform</th><th>Receiver</th><th>Frame</th><th>Data symbols · samples</th><th>Pilots and guards</th><th>All overhead</th><th>TBS (bits)</th><th>No-error throughput</th><th>Throughput at ${r.snr[top]} dB</th>${r.estimation === 'pilots' ? `<th>Estimation error at ${r.snr[top]} dB</th>` : ''}</tr></thead><tbody>` +
    r.res.map(x => `<tr><td>${x.name}</td><td>${WF_RX[x.detector]}</td><td>${x.describe}</td><td>${x.data} · ${x.samples}</td><td>${x.pilots.toFixed(1)} %</td><td>${x.overhead.toFixed(1)} %</td><td>${x.tbs}</td><td>${x.peak.toFixed(3)} bit/s/Hz</td><td>${x.tput[top].toFixed(3)} bit/s/Hz</td>${x.nmse ? `<td>${x.nmse[top].toFixed(1)} dB</td>` : ''}</tr>`).join('') + '</tbody></table>';
}

function wfPaper(r) {
  const nf = r.res[0].frames[0], bits = nf * 512, lo = Math.max(1e-6, 0.3 / bits);
  $('wf-t1').textContent = `Uncoded bit error rate, QPSK, LMMSE (${bits.toLocaleString()} bits per SNR)`;
  lineChart($('wf-c1'), { xLabel: 'SNR (dB)', yLabel: 'Bit error rate', yLog: true, yRange: [lo, 0.5], series: r.res.map(x => ({
    name: x.name, x: r.snr, y: wfPos(x.ber), color: WF_COL[x.name], markers: true })) });
  $('wf-t2').textContent = 'Mean post-LMMSE SINR: nearly the same for all four';
  lineChart($('wf-c2'), { xLabel: 'SNR (dB)', yLabel: 'SINR (dB)', unit: 'dB', series: r.res.map(x => ({ name: x.name, x: r.snr, y: x.sinr, color: WF_COL[x.name], markers: true })) });
  const i20 = r.snr.indexOf(20), f = v => (v > 0 ? v.toExponential(1) : '0');
  kpi('wf-kpi', [...r.res.map(x => [f(x.ber[i20]), `${x.name}: bit error rate at 20 dB`]), [nf + ' frames', 'per SNR, 256 symbols each'],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('wf-note').textContent = 'Bemani, Ouyang and Hong (IEEE Trans. Wireless Commun. 22(11), 2023), Fig. 9a: AFDM and OTFS on top of each other, below OCDM and OFDM. With 300 frames Propagon Link gets at 20 dB OTFS 3.6e-4, AFDM 4.6e-4, OCDM 9.1e-4 and OFDM 5.1e-3. The mean SINR after detection hardly differs; what differs is how evenly it is spread over the symbols: AFDM and OTFS give every symbol all three paths (the channel\'s full diversity), OFDM gives each subcarrier one fade.';
  $('wf-tab').innerHTML = '';
}

function wfPapr(r) {
  const lo = 1 / r.frames;
  $('wf-t1').textContent = `PAPR of the frame, ${r.scheme.toUpperCase()}, ${r.pilots === 'on' ? 'with each waveform\'s pilots' : 'data only'} (${r.frames.toLocaleString()} frames)`;
  lineChart($('wf-c1'), { xLabel: 'PAPR (dB)', yLabel: 'P(PAPR > x)', yLog: true, yRange: [lo, 1.05], xRange: [2, 14], series: Object.keys(r.ccdf).map(n => ({
    name: n, x: r.levels, y: wfPos(r.ccdf[n]), color: WF_COL[n] })) });
  const e = r.env;
  $('wf-t2').textContent = `One ${e.name} frame: instantaneous power over its mean (PAPR ${e.papr} dB)`;
  lineChart($('wf-c2'), { xLabel: 'Time (µs)', yLabel: 'Power (dB)', unit: 'dB', yRange: [-30, Math.max(14, e.papr + 1)], series: [{ name: e.name, x: e.t, y: e.p, color: WF_COL[e.name] }] });
  const f = v => (v == null ? '> 16 dB' : v.toFixed(1) + ' dB');
  kpi('wf-kpi', [...r.rows.filter(x => ['ofdm', 'dfts-ofdm', 'otfs', 'afdm'].includes(x.kind)).map(x => [f(x.p1), `${x.name}: PAPR exceeded by 1 % of frames`]),
    [wfFrame(r), 'frame'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('wf-note').textContent = 'PAPR of the whole frame, 4 times oversampled by band-limited interpolation. DFT-s-OFDM is a single-carrier signal and peaks least; OTFS peaks a little less than OFDM because each of its time blocks sums only the frame\'s Doppler bins. ' +
    (r.pilots === 'on' ? 'The embedded pilots of OTFS and AFDM carry their guards\' energy, so they add a strong deterministic component to every frame.' : '');
  $('wf-tab').innerHTML = `<table><thead><tr><th>Waveform</th><th>Median</th><th>1 % of frames</th><th>0.1 % of frames</th>${r.pilots === 'on' ? '<th>Pilots and guards</th><th>Pilot power</th>' : ''}</tr></thead><tbody>` +
    r.rows.map(x => `<tr><td>${x.name}</td><td>${f(x.median)}</td><td>${f(x.p1)}</td><td>${f(x.p01)}</td>${r.pilots === 'on' ? `<td>${x.pilots.toFixed(1)} %</td><td>${x.boost == null ? '–' : (x.boost > 0 ? '+' : '') + x.boost + ' dB'}</td>` : ''}</tr>`).join('') + '</tbody></table>';
}

runner('wf-run', async () => {
  const r = await linkCall('waveforms', { what: $('wf-what').value, scenario: $('wf-sc').value, speed_kmh: num('wf-v'), grid: $('wf-g').value,
    kind: $('wf-kind').value, snr_db: num('wf-snr'), mcs: $('wf-mcs').value, receiver: $('wf-rx').value, estimation: $('wf-est').value,
    phase_noise: $('wf-pn').value, frames: num('wf-n'), wset: $('wf-set').value, scheme: $('wf-mod').value, pilots: $('wf-pil').value, seed: num('wf-seed') });
  wfClear();
  if (r.error) { kpi('wf-kpi', [['Not possible', r.error]]); return; }
  ({ frames: wfFrames, link: wfLink, paper: wfPaper, papr: wfPapr })[r.what](r);
});

// --- Link 3.0 module 2: sensing waveforms -----------------------------------------------------------
const SN_SCENE_SNR = { three: '-8', street: '0', pair: '10' };
const SN_PROC = { matched: 'matched filter', cyclic: 'periodic matched filter', reciprocal: 'reciprocal filter', skipped: 'not possible: one prefix per frame' };
const SN_MOD = { qpsk: 'QPSK', '16qam': '16QAM', '64qam': '64QAM', '256qam': '256QAM', gaussian: 'Gaussian symbols' };
const SN_TGT = { vehicle: 'car', 'vehicle-5': 'car', human: 'person' };
const snShow = () => { const w = $('sn-what').value;
  document.querySelectorAll('#sn [data-sn]').forEach(l => { l.style.display = l.dataset.sn.split(' ').includes(w) ? '' : 'none'; }); };
$('sn-what').addEventListener('change', snShow);
$('sn-scene').addEventListener('change', () => { $('sn-snr').value = SN_SCENE_SNR[$('sn-scene').value]; });
$('sn-tg').addEventListener('change', () => { $('sn-v').value = $('sn-tg').value === 'human' ? '5' : '72'; });
snShow();
const snClear = () => ['sn-c1', 'sn-c2', 'sn-c3', 'sn-c4', 'sn-tab', 'sn-note'].forEach(id => $(id).innerHTML = '');
const snF = (v, d = 2) => { if (v == null || !isFinite(v)) return '–'; const s = (+v).toFixed(d); return /^-0\.?0*$/.test(s) ? s.slice(1) : s; };
const snCross = (rs, vs, dx, dy) => rs.flatMap((r, i) => [[[r - dx, r + dx], [vs[i], vs[i]]], [[r, r], [vs[i] - dy, vs[i] + dy]]]);

function snMap(host, m, truth, est, height) {      // range-Doppler map: + truth, o estimates
  const x0 = m.r[0], x1 = m.r[m.r.length - 1], y0 = m.v[0], y1 = m.v[m.v.length - 1];
  const inside = (r, v) => r >= x0 && r <= x1 && v >= y0 && v <= y1;
  const tr = truth ? truth.r.map((r, i) => [r, truth.v[i]]).filter(([r, v]) => inside(r, v)) : [];
  const es = est ? est.r.map((r, i) => [r, est.v[i]]).filter(([r, v]) => inside(r, v)) : [];
  heatmap(host, { z: m.z, x: m.r, y: m.v, xLabel: 'Range (m)', yLabel: 'Velocity (m/s, + away)', unit: 'dB', height,
    polys: tr.length ? snCross(tr.map(p => p[0]), tr.map(p => p[1]), 0.035 * (x1 - x0), 0.065 * (y1 - y0)) : undefined,
    points: es.length ? { x: es.map(p => p[0]), y: es.map(p => p[1]) } : undefined });
}

function snErrBars(host, rows, nrx) {      // each found target's errors in units of its bound
  const qs = [['range', 0, '#338ced'], ['velocity', 1, '#e76624'], ...(nrx > 1 ? [['angle', 2, '#00a888']] : [])];
  const top = 3;
  host.innerHTML = rows.map(x => {
    if (!x.found) return `<div style="display:flex;align-items:center;gap:10px;margin:10px 0;font-size:14px"><span style="width:150px;flex:none;color:#cfd6df">${x.name}, ${x.range} m</span><span style="color:#9aa3ae">not detected</span></div>`;
    const bars = qs.map(([n, i, c]) => { const e = Math.abs(x.est[i] - [x.range, x.velocity, x.angle][i]) / x.crb[i];
      return `<span style="display:flex;align-items:center;gap:6px;margin:2px 0"><span style="width:62px;flex:none;color:#9aa3ae;font-size:12px">${n}</span><span style="flex:1;height:10px;background:#14181d;position:relative"><span style="position:absolute;left:0;top:0;bottom:0;width:${(100 * Math.min(e, top) / top).toFixed(1)}%;background:${c}"></span><span style="position:absolute;left:${(100 / top).toFixed(1)}%;top:-2px;bottom:-2px;border-left:1px dashed #9aa3ae"></span></span><span style="width:44px;flex:none;text-align:right;color:#f2f4f7;font-size:12px">${e.toFixed(2)}</span></span>`; }).join('');
    return `<div style="display:flex;align-items:center;gap:10px;margin:10px 0;font-size:14px"><span style="width:150px;flex:none;color:#cfd6df">${x.name}, ${x.range} m</span><span style="flex:1">${bars}</span></div>`;
  }).join('') + '<p class="tick" style="margin-top:8px">Bars: |error| / bound, 0 to 3; the dashed line is one bound. Over many frames the errors scatter with a standard deviation of one bound.</p>';
}

function snFrame(r) {
  const res = r.res, w = r.wave, col = WF_COL[w] || '#338ced', tw = r.rows[r.weak];
  $('sn-t1').textContent = `Range-Doppler map of one ${w} frame, ${SN_MOD[r.scheme]}, ${SN_PROC[r.processing]}, ${r.n_rx} antenna${r.n_rx > 1 ? 's' : ''} (+ truth, ○ estimates)`;
  snMap($('sn-c1'), r.map, { r: r.rows.map(x => x.range), v: r.rows.map(x => x.velocity) }, r.est);
  const lo = Math.min(-5, ...r.cut_r.y), hi = Math.max(...r.cut_r.y, ...r.cut_r.thr) + 3;
  $('sn-t2').textContent = `Range cut at ${r.cut_r.v} m/s, through the weakest target (${tw.name}, ${tw.range} m)`;
  lineChart($('sn-c2'), { xLabel: 'Range (m)', yLabel: 'Over the noise (dB)', unit: 'dB', yRange: [lo, hi], series: [
    { name: 'map', x: r.cut_r.x, y: r.cut_r.y, color: col }, { name: 'CFAR threshold', x: r.cut_r.x, y: r.cut_r.thr, color: '#ffffff', dash: true },
    { name: tw.name, x: [tw.range, tw.range], y: [lo, hi], color: '#68717d' }] });
  const lv = Math.min(-5, ...r.cut_v.y), hv = Math.max(...r.cut_v.y, ...r.cut_v.thr) + 3;
  $('sn-t3').textContent = `Velocity cut at ${r.cut_v.r} m, through the same target (${tw.velocity} m/s)`;
  lineChart($('sn-c3'), { xLabel: 'Velocity (m/s, + away)', yLabel: 'Over the noise (dB)', unit: 'dB', yRange: [lv, hv], series: [
    { name: 'map', x: r.cut_v.x, y: r.cut_v.y, color: col }, { name: 'CFAR threshold', x: r.cut_v.x, y: r.cut_v.thr, color: '#ffffff', dash: true },
    { name: tw.name, x: [tw.velocity, tw.velocity], y: [lv, hv], color: '#68717d' }] });
  $('sn-t4').textContent = 'Each estimate\'s error in units of its Cramér-Rao bound';
  snErrBars($('sn-c4'), r.rows, r.n_rx);
  const other = r.detections - r.found;
  kpi('sn-kpi', [[`${r.found} of ${r.n_targets}`, `targets found${other ? `; ${other} other detection${other > 1 ? 's' : ''}` : ''}`],
    [`${snF(res.range_resolution)} m · ${snF(res.velocity_resolution, 1)} m/s`, 'range · velocity resolution'],
    [`${Math.round(res.prefix_range)} m · ±${Math.round(res.max_velocity)} m/s`, `inside the prefix · unambiguous velocity (one block: ${Math.round(res.block_range)} m)`],
    [`${r.peak} dB`, `map peak over the noise; ${r.n} symbols integrate ${r.gain} dB`],
    [`${r.median} dB`, `median cell over the noise (noise alone: ${r.noise_median} dB; higher: data sidelobes)`],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const sl = r.median > r.noise_median + 1.5;
  $('sn-note').textContent = `${r.describe}: ${r.n} symbols in ${r.samples} samples (${r.us} µs, ${r.fs_mhz} MHz) at ${r.fc_ghz} GHz. The map is the frame's echo correlated with the frame that was sent; each detection is then refined by maximum likelihood on the received samples, so the estimates hardly depend on the processing, which only finds the cells. ` +
    (sl ? `The median cell is ${r.median} dB above the noise: the random data of the strongest echoes leaves a floor of sidelobes over the whole map, and a weak target must rise above it. ` : 'The map floor is the noise: the data leaves no sidelobes here. ') +
    (r.scene === 'pair' ? 'Compare OFDM with QPSK (no periodic sidelobes at all), OFDM with 16QAM (sidelobes 5 dB below single carrier) and DFT-s-OFDM or AFDM (single-carrier sidelobes), or switch to the reciprocal filter, which has no data sidelobes.' : '');
  const e = (x, i, d) => (x.found ? snF(x.est[i] - [x.range, x.velocity, x.angle][i], d) : '–');
  $('sn-tab').innerHTML = `<table><thead><tr><th>Target</th><th>Range</th><th>Velocity</th><th>Angle</th><th>SNR per sample · integrated</th><th>Estimate</th><th>Error</th><th>Bound (one standard deviation)</th></tr></thead><tbody>` +
    r.rows.map(x => `<tr><td>${x.name}</td><td>${x.range} m</td><td>${x.velocity} m/s</td><td>${x.angle}°</td><td>${x.snr} · ${x.int} dB</td><td>${x.found ? `${snF(x.est[0])} m, ${snF(x.est[1])} m/s${r.n_rx > 1 ? `, ${snF(x.est[2], 1)}°` : ''}` : 'not detected'}</td><td>${x.found ? `${e(x, 0, 3)} m, ${e(x, 1)} m/s${r.n_rx > 1 ? `, ${e(x, 2)}°` : ''}` : '–'}</td><td>±${snF(x.crb[0], 3)} m, ±${snF(x.crb[1], 3)} m/s${r.n_rx > 1 ? `, ±${snF(x.crb[2])}°` : ''}</td></tr>`).join('') +
    r.extra.map(x => `<tr><td style="color:#9aa3ae">other detection</td><td>${x.range} m</td><td>${x.velocity} m/s</td><td></td><td>${x.snr} dB fitted</td><td></td><td></td><td></td></tr>`).join('') + '</tbody></table>';
}

function snAccuracy(r) {
  const ok = r.res.filter(x => x.processing !== 'skipped'), skip = r.res.filter(x => x.processing === 'skipped');
  const mean = k => r.snr.map((_, j) => { const v = ok.map(x => x[k][j]).filter(v => v != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; });
  $('sn-t1').textContent = `Detection probability, one target at ${r.target[0]} m and ${r.target[1]} m/s, ${SN_MOD[r.scheme]}, ${SN_PROC[r.processing]}`;
  lineChart($('sn-c1'), { xLabel: 'SNR per sample (dB)', yLabel: 'Detection probability', yRange: [0, 1.02], series: ok.map(x => ({ name: x.name, x: r.snr, y: x.pd, color: WF_COL[x.name], markers: true })) });
  const pos = (a, x) => a.map((v, j) => (v == null || !(v > 0) || (x && x.pd[j] < 0.5) ? NaN : v));
  $('sn-t2').textContent = 'Range RMSE of the detections and the Cramér-Rao bound (dashed), where half or more are detected';
  lineChart($('sn-c2'), { xLabel: 'SNR per sample (dB)', yLabel: 'Range RMSE (m)', yLog: true, unit: 'm', series: [...ok.map(x => ({ name: x.name, x: r.snr, y: pos(x.rmse_r, x), color: WF_COL[x.name], markers: true })),
    { name: 'bound', x: r.snr, y: pos(mean('crb_r')), color: '#ffffff', dash: true }] });
  $('sn-t3').textContent = 'Velocity RMSE and the bound (dashed)';
  lineChart($('sn-c3'), { xLabel: 'SNR per sample (dB)', yLabel: 'Velocity RMSE (m/s)', yLog: true, unit: 'm/s', series: [...ok.map(x => ({ name: x.name, x: r.snr, y: pos(x.rmse_v, x), color: WF_COL[x.name], markers: true })),
    { name: 'bound', x: r.snr, y: pos(mean('crb_v')), color: '#ffffff', dash: true }] });
  $('sn-t4').textContent = `RMSE over the bound: range (solid) and velocity (dashed), ${r.frames} frames per SNR`;
  const ratio = (x, a, b) => x[a].map((v, j) => (v == null || x[b][j] == null || x.pd[j] < 0.9 ? NaN : v / x[b][j]));
  lineChart($('sn-c4'), { xLabel: 'SNR per sample (dB)', yLabel: 'RMSE / bound', yRange: [0, 2], series: [
    ...ok.map(x => ({ name: x.name, x: r.snr, y: ratio(x, 'rmse_r', 'crb_r'), color: WF_COL[x.name], markers: true })),
    ...ok.map(x => ({ name: x.name + ', velocity', x: r.snr, y: ratio(x, 'rmse_v', 'crb_v'), color: WF_COL[x.name], dash: true }))] });
  const at90 = x => { for (let j = 1; j < r.snr.length; j++) if (x.pd[j] >= 0.9 && x.pd[j - 1] < 0.9) return r.snr[j - 1] + (0.9 - x.pd[j - 1]) / (x.pd[j] - x.pd[j - 1]) * (r.snr[j] - r.snr[j - 1]);
    return x.pd[0] >= 0.9 ? -Infinity : NaN; };
  const f90 = x => { const v = at90(x); return v === -Infinity ? `< ${r.snr[0]} dB` : isFinite(v) ? v.toFixed(1) + ' dB' : `> ${r.snr[r.snr.length - 1]} dB`; };
  kpi('sn-kpi', [...ok.slice(0, 4).map(x => [f90(x), `${x.name}: SNR per sample for 90 % detection`]),
    [`${r.gain} dB`, `integration gain of ${r.n} symbols (${r.describe}, ${r.fs_mhz} MHz)`], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const avg = a => { const v = a.filter(isFinite); return v.length ? (v.reduce((p, q) => p + q, 0) / v.length).toFixed(2) : '–'; };
  $('sn-note').textContent = `Every frame carries new random data and a new target phase; every SNR reuses the frame's noise, scaled, and all waveforms see the same noise. The bound is conditional on the frame that was sent (the radar knows its data). Once a target is detected every waveform reaches its bound, and the bounds of all of them are within a few percent: same bandwidth, same duration. Ratios scatter by about ${Math.round(100 / Math.sqrt(2 * r.frames))} % with ${r.frames} frames.` +
    (skip.length ? ` ${skip.map(x => x.name).join(', ')}: ${SN_PROC.skipped}.` : '');
  $('sn-tab').innerHTML = `<table><thead><tr><th>Waveform</th><th>Processing</th><th>90 % detection</th><th>Other detections per frame</th><th>Range RMSE / bound</th><th>Velocity RMSE / bound</th>${r.n_rx > 1 ? '<th>Angle RMSE / bound</th>' : ''}</tr></thead><tbody>` +
    r.res.map(x => x.processing === 'skipped' ? `<tr><td>${x.name}</td><td colspan="${r.n_rx > 1 ? 6 : 5}">${SN_PROC.skipped}</td></tr>` :
      `<tr><td>${x.name}</td><td>${SN_PROC[x.processing]}</td><td>${f90(x)}</td><td>${avg(x.fa)}</td><td>${avg(ratio(x, 'rmse_r', 'crb_r'))}</td><td>${avg(ratio(x, 'rmse_v', 'crb_v'))}</td>${r.n_rx > 1 ? `<td>${avg(ratio(x, 'rmse_a', 'crb_a'))}</td>` : ''}</tr>`).join('') + '</tbody></table>';
}

function snSidelobes(r) {
  const L = r.lag, col = WF_COL[L.name];
  $('sn-t1').textContent = `Mean ranging sidelobe of ${L.name} per lag, ${SN_MOD[r.scheme]}${r.activity < 1 ? `, ${r.activity * 100} % of the symbols used` : ''} (in units of 1/n, n = ${r.n})`;
  lineChart($('sn-c1'), { xLabel: 'Lag (samples)', yLabel: 'E|r_k|² / n', series: [{ name: 'Monte Carlo', x: L.x, y: L.mc, color: col, scatter: true },
    { name: 'exact', x: L.x, y: L.theory, color: '#ffffff' }] });
  const fam = [['OFDM', 'OFDM'], ['OTFS', 'OTFS'], ['DFT-s-OFDM', 'single carrier']];
  const mus = [1, 1.5, 2, 2.5, 3, 3.5, 4.2];
  const ser = fam.map(([n, label]) => { const x = r.rows.find(q => q.name === n); return { name: label, x: mus, y: mus.map(m => x.at2 + x.slope * (m - 2)), color: WF_COL[n] }; });
  ser.push({ name: 'your data', x: fam.map(() => r.mu4), y: fam.map(([n]) => { const x = r.rows.find(q => q.name === n); return x.at2 + x.slope * (r.mu4 - 2); }), color: '#fbb315', scatter: true });
  $('sn-t2').textContent = `Mean sidelobe against the kurtosis of the data (yours: ${r.mu4}); single carrier is DFT-s-OFDM, CP-OTFS, AFDM and OCDM`;
  lineChart($('sn-c2'), { xLabel: 'Kurtosis μ₄ of the symbols', yLabel: 'Mean sidelobe · n', xRange: [1, 4.2], series: ser });
  const row = n => r.rows.find(q => q.name === n);
  kpi('sn-kpi', [...['OFDM', 'DFT-s-OFDM', 'OTFS', 'AFDM'].map(n => [row(n).theory.toFixed(3), `${n}: mean sidelobe · n`]), [r.mu4.toFixed(3), `kurtosis of ${SN_MOD[r.scheme]}${r.activity < 1 ? ' (sparse)' : ''}`],
    [r.frames + ' frames', 'Monte Carlo, 64 × 8'], [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('sn-note').textContent = `The periodic autocorrelation of one frame of random data, summed over its blocks (64 lags for a prefix per block, 512 for one per frame): the zero-Doppler cut of the radar's ambiguity function. The exact mean is |tr A|² + ‖A‖² + (μ₄ − 2) Σ|A_ii|² with A = Vᴴ(I ⊗ J_k)V, which gives OFDM (μ₄ − 1) at every lag and single carrier, CP-OTFS, AFDM and OCDM 1; OTFS has OFDM's level at multiples of 64 lags. QAM and PSK have μ₄ < 2, so OFDM has the lowest sidelobes (none for PSK); sparse symbols have μ₄ > 2 and favour single carrier; Gaussian symbols tie. Liu et al., "CP-OFDM achieves the lowest average ranging sidelobe under QAM/PSK constellations", arXiv:2407.06691.`;
  $('sn-tab').innerHTML = `<table><thead><tr><th>Waveform</th><th>Lags per block</th><th>Mean sidelobe · n, exact</th><th>Monte Carlo</th><th>Mean sidelobe below the peak</th><th>Change per unit of kurtosis</th></tr></thead><tbody>` +
    r.rows.map(x => `<tr><td>${x.name}</td><td>${x.lags}</td><td>${x.theory.toFixed(4)}</td><td>${x.mc.toFixed(4)}</td><td>${x.psl == null ? 'no sidelobes' : x.psl.toFixed(1) + ' dB'}</td><td>${x.slope.toFixed(3)}</td></tr>`).join('') + '</tbody></table>';
}

function snIsac(r) {
  const tg = SN_TGT[r.target], rm = { ls: 'removed with the known frame', mti: 'notched at zero Doppler', none: 'kept' }[r.removal];
  $('sn-t1').textContent = `Received map with the static background (+ the ${tg}'s strongest paths)`;
  snMap($('sn-c1'), r.before, r.truth, null, 300);
  $('sn-t2').textContent = `After the background is ${rm} (○ detections)`;
  snMap($('sn-c2'), r.after, r.truth, r.est, 300);
  $('sn-t3').textContent = `Range cut at ${r.cut.v} m/s, the ${tg}'s velocity: before and after the background is ${{ ls: 'removed', mti: 'notched', none: 'kept' }[r.removal]}`;
  const lo = Math.min(-5, ...r.cut.after), hi = Math.max(...r.cut.before, ...r.cut.thr) + 3;
  lineChart($('sn-c3'), { xLabel: 'Range (m)', yLabel: 'Over the noise (dB)', unit: 'dB', yRange: [lo, hi], series: [
    { name: 'before', x: r.cut.x, y: r.cut.before, color: '#68717d' }, { name: 'after', x: r.cut.x, y: r.cut.after, color: '#338ced' },
    { name: 'CFAR threshold', x: r.cut.x, y: r.cut.thr, color: '#ffffff', dash: true }, { name: tg, x: [r.range, r.range], y: [lo, hi], color: '#e76624', dash: true }] });
  kpi('sn-kpi', [[r.found ? 'Found' : 'Not found', `the ${tg} at ${r.range} m, ${r.radial} m/s (${r.los ? 'line of sight' : 'no line of sight'})`],
    [r.target_db == null ? '–' : r.target_db + ' dB', `${tg}, ${r.target_paths} paths, SNR per sample`], [r.background_db + ' dB', `background, ${r.paths - r.target_paths} paths`],
    [`${r.median_before} → ${r.median_after} dB`, 'median map cell over the noise'], [`${r.detections}`, 'detections after the likelihood test'],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('sn-note').textContent = `TR 38.901 Clause 7.9 ISAC channel at ${r.fc_ghz} GHz, ${r.scenario}: the base station (${r.h} m high, one omni antenna, ${r.power} dBm, noise figure 7 dB, noise ${r.noise_dbm} dBm in ${r.fs_mhz} MHz) senses its own echoes (monostatic). One ${r.describe} OFDM frame of QPSK data. The background channel (the scene's static scatterers) is ${r.target_db == null ? '' : Math.round(r.background_db - r.target_db) + ' dB '}stronger than the ${tg}, and the random data spreads its echo over the whole map as sidelobes. ` +
    { ls: 'Removing it with a least-squares filter on the known frame takes its sidelobes away too, so the map falls to the noise.', mti: 'A notch at zero Doppler removes the static echo only where it repeats exactly from block to block; with the matched filter the data changes every block, so most of its sidelobes stay.', none: 'Kept, its sidelobes cover the map and the detections are the background itself.' }[r.removal] +
    (Math.abs(r.radial) < 0.5 * r.v_res && r.removal !== 'none' ? ` The ${tg} moves at ${Math.abs(r.radial)} m/s, less than the frame's velocity resolution (${r.v_res} m/s): within one frame it looks static, so removing the static background removes most of it too. Slow targets need a longer look (many frames).` : '') +
    (r.los ? '' : ` In this drop the ${tg}'s links are not in line of sight, which leaves it weak and adds echoes over other paths: try another drop.`);
  $('sn-tab').innerHTML = `<table><thead><tr><th>Detection</th><th>Range</th><th>Velocity</th><th>Fitted SNR per sample</th></tr></thead><tbody>` +
    (r.est.r.length ? r.est.r.map((x, i) => `<tr><td>${i + 1}</td><td>${snF(x)} m</td><td>${snF(r.est.v[i])} m/s</td><td>${snF(r.est.snr[i], 1)} dB</td></tr>`).join('') : '<tr><td colspan="4">nothing above the threshold</td></tr>') + '</tbody></table>';
}

runner('sn-run', async () => {
  const r = await linkCall('sensing', { what: $('sn-what').value, scene: $('sn-scene').value, kind: $('sn-kind').value, processing: $('sn-proc').value,
    scheme: $('sn-mod').value, grid: $('sn-g').value, n_rx: num('sn-rx'), snr_db: num('sn-snr'), p_fa: num('sn-pfa'), wset: $('sn-set').value,
    frames: $('sn-what').value === 'sidelobes' ? num('sn-mc') : num('sn-n'), activity: num('sn-act'), scenario: $('sn-sc').value, target: $('sn-tg').value,
    distance: num('sn-d'), speed_kmh: num('sn-v'), power_dbm: num('sn-pw'), removal: $('sn-rm').value, seed: num('sn-seed') });
  snClear();
  if (r.error) { kpi('sn-kpi', [['Not possible', r.error]]); return; }
  ({ map: snFrame, accuracy: snAccuracy, sidelobes: snSidelobes, isac: snIsac })[r.what](r);
});

// ---- Link 3.0 module 3: neural receivers
const NX_COL = { perfect: '#ffffff', lmmse: '#338ced', ls: '#9aa3ae', neural: '#e76624' };
const NX_NAME = { perfect: 'perfect CSI', lmmse: 'LMMSE + MMSE', ls: 'LS + MMSE', neural: 'neural' };
const NX_MOD = { qpsk: 'QPSK', '16qam': '16QAM', '64qam': '64QAM' };
const NX_DMRS = ['one DM-RS symbol', 'two DM-RS symbols', 'three DM-RS symbols'];
const NX_KEYS = ['perfect', 'lmmse', 'ls', 'neural'], NX_DRAW = ['perfect', 'ls', 'lmmse', 'neural'];
const nxShow = () => { const w = $('nx-what').value;
  document.querySelectorAll('[data-nx]').forEach(e => e.style.display = e.dataset.nx.split(' ').includes(w) ? '' : 'none'); };
const NX_SLOTS = { speed: '4', snr: '4', slot: '8', link: '8' };
// the MCS of each code rate (TS 38.214 Table 5.1.3.1-1, as py/link_demos.py _NX_MCS)
const NX_RATES = { qpsk: [[2, 0.19], [5, 0.37], [9, 0.66]], '16qam': [[10, 0.33], [13, 0.48], [16, 0.64]], '64qam': [[17, 0.43], [20, 0.55], [24, 0.75]] };
const nxRates = () => { const t = NX_RATES[$('nx-mod').value];
  [...$('nx-rate').options].forEach((o, i) => { o.textContent = `${['Low', 'Middle', 'High'][i]}: MCS ${t[i][0]}, rate ${t[i][1].toFixed(2)}`; }); };
// a new modulation gets an SNR and a code rate where the receivers differ at 120 km/h with one DM-RS symbol
$('nx-mod').addEventListener('change', () => { const m = $('nx-mod').value; nxRates();
  $('nx-snr').value = { qpsk: '5', '16qam': '15', '64qam': '20' }[m]; $('nx-rate').value = { qpsk: 'high', '16qam': 'high', '64qam': 'low' }[m]; }); nxRates();
$('nx-what').addEventListener('change', () => { nxShow(); const n = NX_SLOTS[$('nx-what').value]; if (n) $('nx-n').value = n; }); nxShow();
const nxClear = () => ['nx-c1', 'nx-c2', 'nx-c3', 'nx-c4', 'nx-tab', 'nx-note'].forEach(id => $(id).innerHTML = '');
const nxF = (v, d = 3) => (v == null || !isFinite(v) ? 'n/a' : (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d));
const nxCond = r => `TDL-${r.model} ${r.ds_ns} ns, ${NX_DMRS[r.dmrs]}`;
const nxTable = (cols, rows) => `<table class="tbl"><thead><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map(rw => `<tr>${rw.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;

function nxSweep(r) {
  const sp = r.what === 'speed', xl = sp ? 'Speed (km/h)' : 'SNR (dB)';
  $('nx-t1').textContent = `BMD rate against ${sp ? 'speed at ' + r.snr + ' dB' : 'SNR at ' + r.speed + ' km/h'}, ${NX_MOD[r.scheme]}, ${nxCond(r)}`;
  // LS first, so the LMMSE line is drawn over it where the two coincide; the axis starts below 0 to leave the line-end labels room
  lineChart($('nx-c1'), { xLabel: xl, yLabel: 'BMD rate (bit per coded bit)', yRange: [-0.1, 1],
    series: NX_DRAW.map(k => ({ name: NX_NAME[k], x: r.x, y: r.series[k].map(v => Math.max(v, 0)), color: NX_COL[k], dash: k === 'perfect' })) });
  $('nx-t2').textContent = 'Share of the perfect-CSI rate each receiver keeps';
  lineChart($('nx-c2'), { xLabel: xl, yLabel: 'Of the perfect-CSI rate (%)', yRange: [-10, 105],
    series: ['ls', 'lmmse', 'neural'].map(k => ({ name: NX_NAME[k], x: r.x, y: r.series[k].map((v, i) => 100 * Math.max(v, 0) / Math.max(r.series.perfect[i], 1e-9)), color: NX_COL[k] })) });
  const gain = r.x.map((x, i) => r.series.neural[i] - r.series.lmmse[i]), best = gain.indexOf(Math.max(...gain)),
    worst = gain.indexOf(Math.min(...gain)), un = sp ? 'km/h' : 'dB', sgn = v => (nxF(v) === '0.000' || v < 0 ? '' : '+') + nxF(v);
  kpi('nx-kpi', [[sgn(gain[best]), `neural gain over LMMSE at ${r.x[best]} ${un}, bit per coded bit`],
    [sgn(gain[worst]), `worst case, neural minus LMMSE (${r.x[worst]} ${un})`],
    [`${r.params.toLocaleString()}`, `weights, ${r.stages} stage${r.stages > 1 ? 's' : ''}`], [`${(r.ms / 1000).toFixed(1)} s`, 'in your browser']]);
  $('nx-tab').innerHTML = nxTable([xl, ...NX_KEYS.map(k => NX_NAME[k])], r.x.map((x, i) => [x, ...NX_KEYS.map(k => nxF(r.series[k][i]))]));
  $('nx-note').textContent = 'BMD rate: one minus the cross-entropy of the LLRs against the sent bits, in bits; every receiver is scored at its best LLR scaling, and a rate below 0 means LLRs that mislead the decoder. A code of rate R decodes once the rate clearly exceeds R. TDL-A, D and E and the three-symbol DM-RS were never seen in training.';
}

function nxSlot(r) {
  const sy = r.symbols, dm = r.dmrs_symbols;
  $('nx-t1').textContent = `BMD rate of every OFDM symbol, ${r.speed} km/h, ${r.snr} dB, ${NX_MOD[r.scheme]}, ${nxCond(r)}`;
  const ser = NX_DRAW.map(k => ({ name: NX_NAME[k], x: sy, y: r.per_symbol[k].map(v => (v == null ? NaN : Math.max(v, 0))), color: NX_COL[k], dash: k === 'perfect' }));
  dm.forEach((d, i) => ser.push({ name: i ? '' : 'DM-RS', x: [d, d], y: [0, 1], color: '#68717d' }));
  lineChart($('nx-c1'), { xLabel: 'OFDM symbol', yLabel: 'BMD rate (bit per coded bit)', yRange: [0, 1], series: ser });
  $('nx-t2').textContent = 'What the DM-RS cannot see: the channel against its interpolation from the DM-RS symbols (first antenna, noise-free)';
  const ks = [...Array(r.miss_db[0].length).keys()];
  heatmap($('nx-c2'), { z: r.miss_db[0].map((_, c) => r.miss_db.map(row => row[c])), x: sy, y: ks, xLabel: 'OFDM symbol', yLabel: 'Subcarrier', unit: 'dB', hi: 0, lo: -40, height: 300 });
  const hm = m => ({ z: m[0].map((_, k) => m.map(row => row[k])), x: sy, y: [...Array(m[0].length).keys()], xLabel: 'OFDM symbol', yLabel: 'Subcarrier', unit: 'bit', hi: 1, lo: -1, height: 300, nullLabel: 'DM-RS' });
  $('nx-t3').textContent = 'LMMSE + MMSE: BMD rate of every resource element of that slot';
  heatmap($('nx-c3'), hm(r.maps.lmmse));
  $('nx-t4').textContent = 'Neural receiver: BMD rate of every resource element of the same slot';
  heatmap($('nx-c4'), hm(r.maps.neural));
  const ph = r.phase.map(v => Math.abs(v)), far = Math.max(...ph);
  kpi('nx-kpi', NX_KEYS.map(k => [nxF(r.summary[k]), `${NX_NAME[k]} (BER ${nxF(r.ber[k], 4)})`]).concat([[`${(far * 180 / Math.PI).toFixed(0)}°`, 'largest phase change of one subcarrier from the DM-RS symbol']]));
  $('nx-note').textContent = `Per-symbol rates over ${r.slots} slots; the maps are one of them (grey: DM-RS). The top-right map is the error, relative to the average channel power, that even a perfect estimate at the DM-RS symbols makes once it is interpolated in time: with a single DM-RS symbol the classical receivers hold that estimate for the whole slot, so a fast channel drifts away from it symbol by symbol. The neural receiver follows the channel with the data symbols it has already decided.`;
}

function nxLink(r) {
  const keys = ['perfect', 'lmmse', 'neural'];
  $('nx-t1').textContent = `Block error rate, MCS ${r.mcs} (${NX_MOD[r.scheme]}, rate ${r.rate.toFixed(2)}, TBS ${r.tbs} bits), 6 PRBs, ${r.speed} km/h, ${nxCond(r)}`;
  const lo = 0.5 / r.slots;
  lineChart($('nx-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1],
    series: keys.map(k => ({ name: NX_NAME[k], x: r.snr, y: r.bler[k].map(v => Math.max(v, lo)), color: NX_COL[k], dash: k === 'perfect' })) });
  $('nx-t2').textContent = 'Throughput (TBS of the blocks that decode)';
  const slot = 0.5e-3;
  lineChart($('nx-c2'), { xLabel: 'SNR (dB)', yLabel: 'Throughput (Mbit/s)',
    series: keys.map(k => ({ name: NX_NAME[k], x: r.snr, y: r.bler[k].map(v => r.tbs * (1 - v) / slot / 1e6), color: NX_COL[k], dash: k === 'perfect' })) });
  const at10 = k => { const y = r.bler[k]; for (let i = 0; i < y.length; i++) if (y[i] <= 0.1) { if (!i) return '≤ ' + r.snr[0] + ' dB';
    const t = (Math.log(y[i - 1]) - Math.log(0.1)) / (Math.log(y[i - 1]) - Math.log(Math.max(y[i], 1e-3))); return (r.snr[i - 1] + t * (r.snr[i] - r.snr[i - 1])).toFixed(1) + ' dB'; } return 'not reached'; };
  kpi('nx-kpi', keys.map(k => [at10(k), `${NX_NAME[k]}, SNR at 10 % BLER`]).concat([[`${(r.ms / 1000).toFixed(1)} s`, 'in your browser']]));
  $('nx-tab').innerHTML = nxTable(['SNR (dB)', ...keys.map(k => NX_NAME[k] + ' (slots)')], r.snr.map((x, i) => [x, ...keys.map(k => `${nxF(r.bler[k][i], 3)} (${r.blocks[k][i]})`)]));
  $('nx-note').textContent = `Up to ${r.slots} slots per SNR (a point stops after ${Math.max(2, Math.floor(r.slots / 2))} block errors), the same slots and noise for every receiver (common random numbers). LDPC with 20 iterations of layered BP, rv 0, no HARQ. A rough curve with few slots: run more for a smoother one.`;
}

function nxTraining(r) {
  const h = r.history, t = r.training, r1 = v => +(+v).toFixed(1);
  $('nx-t1').textContent = `How the ${NX_MOD[r.scheme]} receiver learned: training BMD rate (all speeds and SNRs of the training mix)`;
  lineChart($('nx-c1'), { xLabel: 'Training step (batch of ' + t.batch + ' slots)', yLabel: 'BMD rate (bit per coded bit)',
    series: [{ name: 'training batches', x: h.step, y: h.bmd_rate, color: NX_COL.neural }] });
  const v = r.validation, hi = Math.max(...v.map(x => x.snr_db));
  const sel = add => v.filter(x => x.dmrs_additional === add && x.snr_db === hi);
  $('nx-t2').textContent = `Validation on TDL-A (never seen), ${hi} dB: BMD rate against speed`;
  const ser = [];
  [0, 1].forEach(add => { const rows = sel(add); ['perfect', 'lmmse', 'neural'].forEach(k => ser.push({ name: `${NX_NAME[k]}, ${add + 1} DM-RS`, x: rows.map(x => x.speed_kmh), y: rows.map(x => x[k]), color: NX_COL[k], dash: add === 1 })); });
  lineChart($('nx-c2'), { xLabel: 'Speed (km/h)', yLabel: 'BMD rate (bit per coded bit)', yRange: [0, 1], series: ser });
  kpi('nx-kpi', [[`${t.steps.toLocaleString()}`, `steps of ${t.batch} slots (${(t.steps * t.batch).toLocaleString()} slots)`],
    [`${Math.round(t.seconds / 60)} min`, 'on four CPU cores, NumPy only'], [`${r.params.toLocaleString()}`, `weights, ${r.stages} stage${r.stages > 1 ? 's' : ''}`],
    [`TDL-${t.models.join(', TDL-')}`, `${r1(t.delay_spread_ns[0])}-${r1(t.delay_spread_ns[1])} ns, ${r1(t.speed_kmh[0])}-${r1(t.speed_kmh[1])} km/h, ${t.snr_db[0]} to ${t.snr_db[1]} dB`]]);
  $('nx-tab').innerHTML = nxTable(['DM-RS', 'Speed (km/h)', 'SNR (dB)', ...NX_KEYS.map(k => NX_NAME[k])],
    v.map(x => [x.dmrs_additional + 1, x.speed_kmh, x.snr_db, ...NX_KEYS.map(k => nxF(x[k]))]));
  $('nx-note').textContent = 'Training: Adam on the binary cross-entropy of the coded bits, every slot a new TDL drop with a random delay spread, speed, SNR and DM-RS (one or two symbols), 6 PRBs. The table is the same comparison on TDL-A, 100 ns.';
}

async function nxWeights(scheme) {        // the trained weights are fetched on first use, not at start-up
  const py = await window.propagonRuntime(), f = `propagon/link/data/neural_rx_${scheme}.json`, path = '/home/pyodide/' + f;
  if (py.FS.analyzePath(path).exists) return;
  const res = await fetch(new URL('../py/' + f, location.href));
  if (!res.ok) throw new Error(`could not load the ${NX_MOD[scheme]} receiver`);
  py.FS.writeFile(path, await res.text());
}

runner('nx-run', async () => {
  nxClear();
  const w = $('nx-what').value;
  await nxWeights($('nx-mod').value);
  const r = await linkCall('neural', { what: w, scheme: $('nx-mod').value, model: $('nx-tdl').value, ds_ns: num('nx-ds'), dmrs: parseInt($('nx-dm').value),
    snr_db: num('nx-snr'), speed_kmh: num('nx-v'), slots: parseInt($('nx-n').value), rate: $('nx-rate').value, seed: parseInt($('nx-seed').value) || 1 });
  if (r.error) { $('nx-note').textContent = r.error; return; }
  ({ speed: nxSweep, snr: nxSweep, slot: nxSlot, link: nxLink, training: nxTraining })[w](r);
});

// ---- Link 3.0 module 4: satellite links (TS 38.108, pre-compensation, bundling, HARQ)
const noEnds = id => $(id).querySelectorAll('text.dl').forEach(t => t.remove());   // legend only: long names would be cut at the right edge

const NT_KIND = { throughput: 'PUSCH with HARQ', repetition: 'Repetition type A', bundling: 'DM-RS bundling' };
const NT_COL = { throughput: '#338ced', repetition: '#e76624', bundling: '#00a888' };
let NT_REPORT = null;
const ntShow = () => { const w = $('nt-what').value;
  document.querySelectorAll('[data-nt]').forEach(e => e.style.display = e.dataset.nt.split(' ').includes(w) ? '' : 'none'); };
$('nt-what').addEventListener('change', ntShow); ntShow();
const ntClear = () => ['nt-kpi', 'nt-c1', 'nt-c2', 'nt-c3', 'nt-c4', 'nt-tab', 'nt-note'].forEach(id => $(id).innerHTML = '');
const ntKey = d => d.table + ':' + d.index;
const ntTable = (cols, rows) => `<table class="tbl"><thead><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map(rw => `<tr>${rw.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
const ntDb = v => (v == null || !isFinite(v) ? 'n/a' : v.toFixed(2) + ' dB');
const ntWhat = d => NT_KIND[d.kind] + (d.aggregation > 1 ? ` over ${d.aggregation} slots` : '');
const NT_BUNDLE = { 'per slot, no offset': ['#9aa3ae', false], 'per slot, 200 Hz': ['#9aa3ae', true], 'bundle, no offset': ['#338ced', false],
  'bundle, 50 Hz': ['#fbb315', false], 'bundle, 200 Hz': ['#ff6b6b', false], 'bundle, 200 Hz, offset estimated': ['#00a888', false] };

function ntReport() {
  const rep = NT_REPORT;
  if (!rep) { $('nt-note').textContent = 'The report did not load.'; return; }
  const res = rep.results, met = res.filter(d => d.passed).length;
  const by = k => res.filter(d => d.kind === k).map(d => d.margin).filter(v => v != null);
  const span = a => (a.length ? `${Math.min(...a).toFixed(1)} to ${Math.max(...a).toFixed(1)} dB` : 'n/a');
  kpi('nt-kpi', [[met + ' of ' + res.length, 'TS 38.108 requirements met'], [rep.frcs.reproduced + ' of ' + rep.frcs.total, 'FRCs of Annex A reproduced'],
    [span(by('throughput')), 'margin, PUSCH with HARQ (16 rows)'], [span(by('repetition')), 'margin, repetition (8 rows)'],
    [span(by('bundling')), 'margin, DM-RS bundling (8 rows)'], ['Link ' + rep.link_version, 'report']]);
  $('nt-t1').textContent = `Report: SNR at each requirement's target, ${res.length} requirements of TS 38.108`;
  vaScatter($('nt-c1'), res, { spec: 'TS 38.108', col: NT_COL, names: NT_KIND, key: d => d.kind, faint: d => d.n_rx > 1, faintLabel: 'faint: two receive antennas',
    pick: 'nt-req', keyOf: ntKey, setup: d => `${ntWhat(d)} · 1Tx ${d.n_rx}Rx · ${d.channel} · ${d.mod} ${d.rate}/1024`,
    onPick: () => { $('nt-what').value = 'live'; ntShow(); } });
  const b = rep.physics.bundling;
  $('nt-t2').textContent = `A residual frequency offset against DM-RS bundling: ${b.frc}, 4 slots, 1 Rx, ${b.channel}, ${b.n_tb} blocks`;
  lineChart($('nt-c2'), { xLabel: 'SNR (dB)', yLabel: 'Throughput (% of maximum)', unit: '%', yRange: [0, 100],
    series: b.rows.filter(x => NT_BUNDLE[x.case]).map(x => ({ name: x.case, x: b.snr, y: x.tput.map(v => 100 * v), color: NT_BUNDLE[x.case][0], dash: NT_BUNDLE[x.case][1] }))
      .concat([{ name: '70 %', x: [b.snr[0], b.snr[b.snr.length - 1]], y: [70, 70], dash: true, color: '#68717d' }]) });
  const t = rep.terrestrial;
  $('nt-tab').innerHTML = ntTable(['Cross-check', 'What', 'Channel', 'FRC', 'Target', 'Required', 'Propagon Link', 'Margin'],
    t.map(x => [x.table, x.bundling ? `DM-RS bundling over ${x.aggregation} slots` : `Repetition type A over ${x.aggregation} slots`, x.channel, x.frc, x.target,
      x.req + ' dB', ntDb(x.sim) + ` (${x.n_tb} blocks)`, x.margin == null ? 'n/a' : sgn(x.margin) + ' dB'])) +
    ntTable(['Residual offset and DM-RS bundling (' + b.n_tb + ' blocks)', 'SNR for 70 % throughput'], b.rows.map(x => [x.case, x.snr70 == null ? 'never reached' : ntDb(x.snr70)]));
  $('nt-note').textContent = `Each point is one requirement: ${rep.receiver}; up to ${rep.harq.max_transmissions} HARQ transmissions ${rep.harq.rtt_slots} slots apart (more for the aggregated rows). Below the diagonal Propagon Link needs less SNR than the requirement allows; 3GPP adds an implementation margin on top of its companies' simulations, so a correct receiver chain lands below it. The right chart is the 8.2.5.2-1 row with one antenna on a slowly fading channel: slot by slot an offset does not matter, a bundle that assumes none averages slots whose phases have turned, and estimating the offset from the DM-RS brings the bundling gain back.`;
  $('nt-sum').textContent = `All ${res.length} results of the report`;
  $('nt-rtab').innerHTML = ntTable(['Table', 'What', 'Antennas', 'Channel', 'FRC', 'Modulation', 'TBS (bits)', 'Target', 'Required (dB)', 'Propagon (dB)', 'Margin (dB)', 'Result'],
    res.map(d => [d.table, ntWhat(d), `1Tx ${d.n_rx}Rx`, d.channel, d.frc, `${d.mod} ${d.rate}/1024, ${d.n_rb} RB`, d.tbs.toLocaleString(),
      d.target_bler ? '1 % residual BLER' : d.fraction + ' % throughput', d.req, d.sim == null ? 'n/a' : d.sim.toFixed(2), d.margin == null ? 'n/a' : sgn(d.margin), d.passed ? 'met' : 'not met']));
}

fetch('ntn_validation.json').then(r => r.json()).then(rep => { NT_REPORT = rep; if ($('nt-what').value === 'report') ntReport(); })
  .catch(e => { $('nt-note').textContent = 'The report did not load: ' + e.message; });

function ntLive(r) {
  const q = r.req, rep = NT_REPORT && NT_REPORT.results.find(d => ntKey(d) === $('nt-req').value), bl = r.kind === 'repetition';
  const rcv = { lmmse: 'LMMSE estimate', ls: 'LS estimate', perfect: 'perfect channel' }[r.receiver];
  const cr = r.crossing == null ? (r.below ? 'below ' + r.snr[0] + ' dB' : 'not reached') : r.crossing.toFixed(2) + ' dB';
  const ok = Object.values(r.frc.check).filter(([a, b]) => a === b).length, nchk = Object.keys(r.frc.check).length;
  kpi('nt-kpi', [[q.snr_db + ' dB', 'required for ' + r.target + ' (Table ' + q.table + ')'], [cr, 'Propagon Link, ' + rcv + ', ' + r.n_tb + ' blocks'],
    [r.margin == null ? 'n/a' : sgn(r.margin) + ' dB', 'margin' + (rep && rep.margin != null ? ` (report, ${rep.n_tb} blocks: ${sgn(rep.margin)} dB)` : '')],
    [bl ? (100 * r.at_req).toFixed(1) + ' %' : (100 * r.at_req).toFixed(0) + ' %', (bl ? 'residual BLER' : 'throughput') + ' at the required SNR: ' + (r.passed ? 'met' : 'not met')],
    [r.tbs.toLocaleString(), `TBS, ${r.G.toLocaleString()} coded bits per slot`], [r.aggregation > 1 ? r.aggregation + ' slots' : '1 slot', r.bundling ? 'per transmission, DM-RS bundled' : 'per transmission'],
    [ok + ' of ' + nchk, 'FRC fields reproduced'], [(r.ms / 1000).toFixed(1) + ' s', 'in your browser']]);
  const x0 = r.snr[0] - 0.5, x1 = r.snr[r.snr.length - 1] + 0.5, inR = rep ? rep.snr.map((s, j) => j).filter(j => rep.snr[j] >= x0 && rep.snr[j] <= x1) : [];
  const ser = [{ name: 'live, ' + r.n_tb + ' blocks', x: r.snr, y: r.tput.map(v => 100 * v), markers: true, color: '#338ced' }];
  if (rep) ser.push({ name: `report, ${rep.n_tb} blocks`, x: inR.map(j => rep.snr[j]), y: inR.map(j => 100 * rep.tput[j]), dash: true, color: '#9aa3ae' });
  if (!bl) ser.push({ name: q.fraction + ' % of maximum', x: [x0, x1], y: [q.fraction, q.fraction], dash: true, color: '#fbb315' });
  ser.push({ name: 'required SNR', x: [q.snr_db, q.snr_db], y: [0, 100], color: '#ff6b6b' });
  $('nt-t1').textContent = `Throughput: ${ntWhat(r)}, 1Tx ${q.n_rx}Rx, ${q.channel}, ${q.modulation} ${q.code_rate_1024}/1024, ${q.n_rb} RB, ${q.scs_khz} kHz`;
  lineChart($('nt-c1'), { xLabel: 'SNR (dB)', yLabel: 'Throughput (% of maximum)', unit: '%', xRange: [x0, x1], yRange: [0, 100], series: ser });
  const lo = 0.5 / Math.max(r.n_tb, rep ? rep.n_tb : 1), fl = v => Math.max(v, lo);
  const s2 = [{ name: 'residual BLER, live', x: r.snr, y: r.resid.map(fl), markers: true, color: '#e76624' },
    { name: 'first transmission, live', x: r.snr, y: r.bler1.map(fl), color: '#338ced' }];
  if (rep) s2.push({ name: `residual BLER, report`, x: inR.map(j => rep.snr[j]), y: inR.map(j => fl(rep.resid[j])), dash: true, color: '#9aa3ae' });
  if (bl) s2.push({ name: '1 % (the requirement)', x: [x0, x1], y: [0.01, 0.01], dash: true, color: '#fbb315' });
  $('nt-t2').textContent = bl ? 'Residual BLER after up to four transmissions: the repetition requirement' : 'Block error rate after the first and after the last transmission';
  lineChart($('nt-c2'), { xLabel: 'SNR (dB)', yLabel: 'Block error rate', yLog: true, xRange: [x0, x1], yRange: [lo, 1], series: s2 });
  noEnds('nt-c1'); noEnds('nt-c2');
  const F = { payload: 'Payload (TBS)', tbs_slot_grid: 'TBS from the slot grid', tb_crc: 'Transport block CRC', n_code_blocks: 'Code blocks', k_prime: "Code block size K'", cb_crc: 'Code block CRC', bits_per_slot: 'Coded bits per slot', re_per_slot: 'Data REs per slot' };
  $('nt-tab').innerHTML = ntTable([`${r.frc.name} (Table ${r.frc.table})`, 'TS 38.108 Annex A', 'Propagon Link', ''],
    Object.entries(r.frc.check).map(([k, [a, b]]) => [F[k] || k, a.toLocaleString(), b.toLocaleString(), a === b ? 'same' : 'differs']));
  $('nt-note').textContent = `Every transmission ${r.aggregation > 1 ? 'is ' + r.aggregation + ' consecutive slots whose redundancy versions run ' + r.rv.slice(0, Math.min(8, r.rv.length)).join(', ') + (r.rv.length > 8 ? ' …' : '') + ' (' + (r.bundling ? 'the channel estimated jointly over them, DM-RS bundling' : 'combined before decoding') + ')' : 'has redundancy version 0, 2, 3 or 1 in turn'}; up to four transmissions, the fading Doppler ${r.doppler} Hz. Every SNR sees the same blocks, channels and noise. ${bl ? 'With few blocks the residual BLER cannot resolve 1 %: the report used 1000 blocks per SNR.' : ''}`;
}

function ntPass(r) {
  const s = r.summary, km = r.altitude_km, t = r.t;
  kpi('nt-kpi', [[(r.visible_s / 60).toFixed(1) + ' min', `above 10°, ${km >= 2000 ? 'MEO' : 'LEO'} ${km} km, highest ${r.max_el}°`],
    [(s.max_abs_doppler_hz / 1e3).toFixed(1) + ' kHz', `largest Doppler shift (${r.ppm_of_fc} ppm of ${r.fc / 1e9} GHz)`], [s.max_abs_doppler_rate_hz_s.toFixed(0) + ' Hz/s', 'largest Doppler rate'],
    [`${Math.min(...r.rtt_ms).toFixed(1)}–${Math.max(...r.rtt_ms).toFixed(1)} ms`, 'round trip of the service link'],
    [s.max_abs_cfo_hz.toFixed(1) + ' Hz', 'largest residual offset after pre-compensation'], [s.max_abs_timing_us.toFixed(2) + ' µs', 'largest residual timing error']]);
  $('nt-t1').textContent = `Doppler shift of the uplink carrier at the satellite (${r.fc / 1e9} GHz)`;
  lineChart($('nt-c1'), { xLabel: 'Time from the closest approach (s)', yLabel: 'Doppler shift (kHz)', unit: 'kHz', series: [{ name: 'Doppler shift', x: t, y: r.doppler_khz, color: '#338ced' }] });
  $('nt-t2').textContent = `Doppler rate of the uplink carrier at the satellite (${r.fc / 1e9} GHz)`;
  lineChart($('nt-c2'), { xLabel: 'Time from the closest approach (s)', yLabel: 'Doppler rate (Hz/s)', unit: 'Hz/s', series: [{ name: 'Doppler rate', x: t, y: r.rate, color: '#e76624' }] });
  $('nt-t3').textContent = 'Residual frequency offset at the satellite after the UE\'s pre-compensation';
  lineChart($('nt-c3'), { xLabel: 'Time from the closest approach (s)', yLabel: 'Residual offset (Hz)', unit: 'Hz', series: [{ name: 'residual offset', x: t, y: r.cfo, color: '#00a888' }] });
  $('nt-t4').textContent = 'Residual timing error (the cyclic prefix lasts 4.7 microseconds at 15 kHz)';
  lineChart($('nt-c4'), { xLabel: 'Time from the closest approach (s)', yLabel: 'Timing error (µs)', unit: 'µs', series: [{ name: 'timing error', x: t, y: r.timing_us, color: '#fbb315' }] });
  $('nt-tab').innerHTML = ntTable(['Pre-compensation updated (same pass, UE and errors)', 'Largest residual offset', 'RMS offset', 'Largest timing error'],
    r.rows.map(x => [x.case, x.cfo + ' Hz', x.rms + ' Hz', x.timing + ' µs']));
  $('nt-note').textContent = 'The UE computes the Doppler shift and the round trip of its service link from its GNSS position and the satellite\'s ephemeris, shifts its uplink carrier and advances its timing to cancel them (TS 38.300 16.14.2.2). Each value is the worst case of an update interval: just before the next update. What remains is what the satellite access node must handle; the common shift of the cell and the feeder link are the network\'s. Circular orbit over a spherical Earth, Earth rotation left out.';
}

function ntBundle(r) {
  const o = r.offsets, N = { slot: 'per slot', ignored: 'bundle, no offset assumed', estimated: 'bundle, offset estimated', known: 'bundle, offset known' };
  const C = { slot: '#9aa3ae', ignored: '#ff6b6b', estimated: '#00a888', known: '#ffffff' };
  const i200 = o.indexOf(200);
  kpi('nt-kpi', ['slot', 'ignored', 'estimated', 'known'].map(k => [r.nmse_db[k][i200].toFixed(1) + ' dB', N[k] + ', estimation error at 200 Hz'])
    .concat([[r.fo_mean[i200].toFixed(0) + ' ± ' + r.fo_std[i200].toFixed(0) + ' Hz', 'offset estimated from the DM-RS (200 Hz true)'], [(r.ms / 1000).toFixed(1) + ' s', 'in your browser']]));
  $('nt-t1').textContent = `Channel estimation error over a bundle of four slots, ${r.frc} (6 PRBs), ${r.snr} dB, ${r.fd} Hz fading`;
  lineChart($('nt-c1'), { xLabel: 'Residual frequency offset (Hz)', yLabel: 'Estimation error (dB)', unit: 'dB',
    series: ['slot', 'ignored', 'estimated', 'known'].map(k => ({ name: N[k], x: o, y: r.nmse_db[k], color: C[k], dash: k === 'known', markers: true })) });
  $('nt-t2').textContent = 'The offset estimated from the DM-RS of the bundle';
  lineChart($('nt-c2'), { xLabel: 'True offset (Hz)', yLabel: 'Estimated offset (Hz)', unit: 'Hz', series: [
    { name: 'mean', x: o, y: r.fo_mean, color: '#00a888', markers: true },
    { name: '± one standard deviation', x: o.concat([o[0]], o), y: r.fo_mean.map((m, i) => m + r.fo_std[i]).concat([NaN], r.fo_mean.map((m, i) => m - r.fo_std[i])), color: '#00a888', dash: true },
    { name: 'true', x: o, y: o, color: '#68717d' }] });
  noEnds('nt-c1'); noEnds('nt-c2');
  const b = NT_REPORT && NT_REPORT.physics.bundling;
  $('nt-tab').innerHTML = b ? ntTable([`What it costs in the coded link: ${b.frc}, 1 Rx, ${b.channel}, ${b.n_tb} blocks (report)`, 'SNR for 70 % throughput'],
    b.rows.map(x => [x.case, x.snr70 == null ? 'never reached' : ntDb(x.snr70)])) : '';
  $('nt-note').textContent = `Error of the channel estimate on the data symbols, relative to the channel power, over ${r.bundles} bundles per offset (the same channels and noise for every offset); DM-RS on symbols ${r.dmrs_symbols.join(' and ')} of every slot. Slot by slot the estimate interpolates between two DM-RS symbols 0.64 ms apart, so only large offsets hurt it. The bundled estimator filters the DM-RS of all four slots together with the Doppler correlation of the fading; if it assumes no offset, slots whose phases have turned are averaged and the estimate falls apart within tens of Hz. With the offset estimated from the phase advance between DM-RS symbols, it keeps its gain at any offset here.`;
}

function ntHarq(r) {
  const a = r.alt_km, R = r.regenerative, T = r.transparent;
  const i6 = a.indexOf(600);
  kpi('nt-kpi', [[T.rtt_ms[i6].toFixed(1) + ' ms', `round trip at ${a[i6]} km, transparent payload`], [T.need[i6], 'HARQ processes needed there'],
    [(100 * T.s16[i6]).toFixed(0) + ' %', 'of the slots 16 processes fill'], [R.need[i6], 'processes needed with the gNB on board']]);
  $('nt-t1').textContent = `Round trip of a HARQ process, user at ${r.el}°, gateway at 10°`;
  lineChart($('nt-c1'), { xLabel: 'Altitude (km)', yLabel: 'Round trip (ms)', xLog: true, yLog: true, unit: 'ms', series: [
    { name: 'transparent (gNB on the ground)', x: a, y: T.rtt_ms, color: '#e76624' }, { name: 'regenerative (gNB on board)', x: a, y: R.rtt_ms, color: '#338ced' }] });
  $('nt-t2').textContent = `Share of the slots one user can fill, ${r.scs} kHz`;
  lineChart($('nt-c2'), { xLabel: 'Altitude (km)', yLabel: 'Slots filled (%)', xLog: true, unit: '%', yRange: [0, 105], series: [
    { name: '16 processes, transparent', x: a, y: T.s16.map(v => 100 * v), color: '#e76624' }, { name: '32 processes, transparent', x: a, y: T.s32.map(v => 100 * v), color: '#e76624', dash: true },
    { name: '16 processes, regenerative', x: a, y: R.s16.map(v => 100 * v), color: '#338ced' }, { name: '32 processes, regenerative', x: a, y: R.s32.map(v => 100 * v), color: '#338ced', dash: true }] });
  noEnds('nt-c1'); noEnds('nt-c2');
  $('nt-tab').innerHTML = ntTable(['Orbit', 'Payload', 'Round trip', 'Processes needed', '16 processes fill', '32 processes fill'],
    r.rows.map(x => [x.orbit, x.payload, x.rtt_ms + ' ms', x.need, (100 * x.s16).toFixed(0) + ' %', (100 * x.s32).toFixed(0) + ' %']));
  $('nt-note').textContent = 'A HARQ process can only send a new block once the feedback of the last one is back, so continuous transmission needs as many processes as slots fit in the round trip, plus the processing time (8 slots here, as in Propagon\'s TS 38.104 runs). NR has 16 uplink HARQ processes, or 32 with the UE capability (TS 38.214 6.1). Beyond that, NTN lets the network disable HARQ feedback or use HARQ mode B, so a process is reused before its feedback arrives (TS 38.300 16.14.2.1), at the cost of the retransmission gain.';
}

runner('nt-run', async () => {
  const w = $('nt-what').value;
  ntClear();
  if (w === 'report') { ntReport(); return; }
  const r = await linkCall('satellite', { what: w, req: $('nt-req').value, n_tb: num('nt-n'), receiver: $('nt-rcv').value,
    altitude_km: $('nt-alt').value, max_el: num('nt-el'), fc_ghz: num('nt-fc'), update_ms: num('nt-upd'), hold: $('nt-hold').value,
    ppm: num('nt-ppm'), ue: $('nt-ue').value, gnss_m: num('nt-gnss'), snr_db: num('nt-snr'), fd_hz: num('nt-fd'), bundles: num('nt-b'),
    elevation_deg: num('nt-uel'), scs_khz: num('nt-scs'), seed: parseInt($('nt-seed').value) || 1 });
  if (r.error) { $('nt-note').textContent = r.error; return; }
  ({ live: ntLive, pass: ntPass, bundling: ntBundle, harq: ntHarq })[w](r);
});

// ---- Link 3.0 module 4: RIS-assisted links (configuration, training, coded link, the loop)
const riShow = () => { const w = $('ri-what').value;
  document.querySelectorAll('[data-ri]').forEach(e => e.style.display = e.dataset.ri.split(' ').includes(w) ? '' : 'none'); };
$('ri-what').addEventListener('change', riShow); riShow();
const riClear = () => ['ri-kpi', 'ri-c1', 'ri-c2', 'ri-tab', 'ri-note'].forEach(id => $(id).innerHTML = '');
const RI_BLOCK = { 30: 'behind a wall (−30 dB)', 20: 'behind foliage (−20 dB)', 0: 'clear', none: 'none' };
const riDb = v => (v == null ? 'n/a' : v.toFixed(1) + ' dB');
const riBits = b => (b === 'none' ? 'continuous phases' : b + '-bit phases');

function riMap(r) {
  const g = r.gains;
  kpi('ri-kpi', [[riDb(g.configured), 'path gain with the surface configured for the user (24 PRBs)'], [riDb(g.steered), 'with a far-field beam steered at it'],
    [riDb(g.random), 'with a random configuration'], [g.off == null ? 'none' : riDb(g.off), 'direct path alone, ' + RI_BLOCK[r.block]],
    [g.unblocked == null ? 'n/a' : riDb(g.unblocked), 'the direct path without the blockage'], [r.ue_dist + ' m', `user to surface (Fraunhofer distance ${r.fraunhofer} m)`]]);
  $('ri-t1').textContent = `Power on the floor (1.5 m) with the surface focused on the user, ${r.n} × ${r.n} cells, ${riBits(r.bits)}, at 28 GHz`;
  heatmap($('ri-c1'), { z: r.focus, x: r.x, y: r.y, xLabel: 'x (m, away from the surface)', yLabel: 'y (m)', unit: 'dB', hi: 3, lo: -30, height: 360,
    points: { x: [r.ue[0]], y: [r.ue[1]], name: 'the user' } });
  $('ri-t2').textContent = 'Along the line from the surface through the user';
  const ly = r.line_focus.concat(r.line_steer), y0 = Math.min(-15, Math.floor(Math.min(...ly)) - 2), y1 = Math.ceil(Math.max(...ly)) + 2;
  lineChart($('ri-c2'), { xLabel: 'Distance from the surface (m)', yLabel: 'Power against the configured link (dB)', unit: 'dB', yRange: [y0, y1], series: [
    { name: 'focused on the user', x: r.r, y: r.line_focus, color: '#338ced' }, { name: 'far-field beam towards it', x: r.r, y: r.line_steer, color: '#e76624', dash: true },
    { name: 'the user', x: [r.ue_dist, r.ue_dist], y: [y0, y1], color: '#68717d' }] });
  noEnds('ri-c2');
  $('ri-note').textContent = `0 dB is the power the configured surface delivers at the user. The surface hangs 3 m up at x = 0, y = 0, facing along x; the line runs from its centre through the user, so it starts above the floor. The base station is at (30, −20, 10) m, so its wave reaches the surface from the side; the surface sends it on towards the user. The configuration is the one with the most received power over the band and both receive antennas; the far-field beam is the classical steering towards the user's direction. Within the surface's Fraunhofer distance the focus ends in range as well as in angle; at 6.6 m the two configurations are almost alike, and the map shows the beam's width (about ${(0.886 * 0.0107 / (r.n * 0.00535) * r.ue_dist).toFixed(2)} m at the user).`;
}

function riSize(r) {
  const n2 = r.n.map(n => n * n), i8 = r.n.indexOf(8), i32 = r.n.indexOf(32), blocked = r.off != null;
  kpi('ri-kpi', [[riDb(r.cont[i32]), 'path gain, 32 × 32 cells, continuous phases' + (blocked ? ', with the direct path' : '')],
    [riDb(r.alone[i32]), 'the surface\'s path alone'], [blocked ? riDb(r.off) : 'none', blocked ? 'direct path alone, ' + RI_BLOCK[r.block] : 'direct path'],
    [r.wz['1'].toFixed(2) + ' / ' + r.wz['2'].toFixed(2) + ' / ' + r.wz['3'].toFixed(2) + ' dB', '1-, 2-, 3-bit loss on a large surface (Wu & Zhang)'],
    [r.b1[i8].toFixed(2) + ' dB', '1-bit loss of an 8 × 8 surface']]);
  $('ri-t1').textContent = 'Path gain of the link against the number of cells';
  const ser = [];
  if (blocked) ser.push({ name: 'configured, with the direct path', x: n2, y: r.cont, color: '#338ced', markers: true });
  ser.push({ name: 'the surface\'s path alone', x: n2, y: r.alone, color: blocked ? '#9cc7f5' : '#338ced', markers: true },
    { name: 'N² growth: 12 dB per doubling of the side', x: n2, y: n2.map(v => r.alone[0] + 20 * Math.log10(v / n2[0])), color: '#68717d', dash: true });
  if (blocked) ser.push({ name: 'direct path alone', x: [n2[0], n2[n2.length - 1]], y: [r.off, r.off], color: '#ff6b6b', dash: true },
    { name: 'without the blockage', x: [n2[0], n2[n2.length - 1]], y: [r.unblocked, r.unblocked], color: '#00a888', dash: true });
  lineChart($('ri-c1'), { xLabel: 'Cells', yLabel: 'Path gain (dB)', xLog: true, unit: 'dB', series: ser });
  noEnds('ri-c1');
  $('ri-t2').textContent = 'Loss of b-bit phases against continuous ones, the surface\'s path alone';
  const C = { 1: '#e76624', 2: '#fbb315', 3: '#00a888' };
  lineChart($('ri-c2'), { xLabel: 'Cells', yLabel: 'Loss (dB)', xLog: true, unit: 'dB', yRange: [0, 4.5], series: [1, 2, 3].flatMap(b => [
    { name: b + ' bit', x: n2, y: r['b' + b], color: C[b], markers: true }, { name: b + ' bit, large surface', x: [n2[0], n2[n2.length - 1]], y: [r.wz[b], r.wz[b]], color: C[b], dash: true }]) });
  $('ri-tab').innerHTML = ntTable(['Cells', blocked ? 'Path gain on the link' : 'Path gain', 'Surface alone', 'Loss, 1 / 2 / 3 bits (alone)', blocked ? 'Loss, 1 / 2 / 3 bits (link)' : '', 'Far field (80 m, 40 m): configured', 'Tang et al. formula'].filter(h => h !== ''),
    r.n.map((n, i) => [`${n} × ${n}`, riDb(r.cont[i]), riDb(r.alone[i]), [1, 2, 3].map(b => r['b' + b][i].toFixed(2)).join(' / ') + ' dB']
      .concat(blocked ? [[1, 2, 3].map(b => r['lb' + b][i].toFixed(2)).join(' / ') + ' dB'] : [])
      .concat([r.ff[i][0].toFixed(2) + ' dB', r.ff[i][1].toFixed(2) + ' dB'])));
  $('ri-note').textContent = 'Every cell adds a path, and configured, their amplitudes add up: the surface\'s power grows with the square of the number of cells, 12 dB per doubling of the side (the grey line).'
    + (blocked ? ' On the link the direct path adds to it, so small surfaces gain less over the direct path alone than the surface\'s own growth suggests, and their phase shifters cost less (right-hand column of the table).' : '')
    + ' Phase shifters with b bits round each cell\'s phase. On a large surface the phases the configuration asks for spread evenly around the circle, and the loss tends to (2^b/π · sin(π/2^b))² (Wu & Zhang, IEEE TCOM 2020); a small surface asks for phases spread over less of the circle, which one common rotation lines up with the levels, so it loses less. In the far field the configured gain equals Tang et al.\'s closed form (IEEE TWC 2021).';
}

const RI_SCH = { 'dft:1': '#338ced', 'dft:2': '#9cc7f5', 'dft:4': '#00a888', 'dft:8': '#5fd3a5', 'hadamard:4': '#fbb315', 'onoff:4': '#ff6b6b' };
const riSchName = s => `${{ dft: 'DFT', hadamard: 'Hadamard', onoff: 'one tile at a time' }[s.kind]}, ${s.group[0] === 1 ? 'every cell' : s.group[0] + ' × ' + s.group[1] + ' tiles'} (${s.symbols} symbols)`;

function riTrain(r) {
  const i10 = r.snr.indexOf(10), best = r.schemes.reduce((a, s) => (s.loss[i10] < a.loss[i10] ? s : a));
  kpi('ri-kpi', [[best.loss[i10].toFixed(2) + ' dB', `best at 10 dB pilot SNR: ${riSchName(best)}`], [r.sweep.loss[i10].toFixed(2) + ' dB', `beam sweep, ${r.sweep.symbols} beams`],
    [(r.ms / 1000).toFixed(1) + ' s', 'in your browser']]);
  $('ri-t1').textContent = `Loss of the trained configuration against the ideal one, ${r.n} × ${r.n} cells, ${riBits(r.bits)}`;
  lineChart($('ri-c1'), { xLabel: 'Pilot SNR (dB)', yLabel: 'Loss (dB)', unit: 'dB', yRange: [0, 22], series: r.schemes.map(s => ({ name: riSchName(s), x: r.snr, y: s.loss, color: RI_SCH[s.kind + ':' + s.group[0]], markers: true }))
    .concat([{ name: `beam sweep (${r.sweep.symbols} symbols)`, x: r.snr, y: r.sweep.loss, color: '#ffffff', dash: true }]) });
  $('ri-t2').textContent = 'Error of the estimate (direct path and every tile)';
  lineChart($('ri-c2'), { xLabel: 'Pilot SNR (dB)', yLabel: 'Estimation error (dB)', unit: 'dB', series: r.schemes.map(s => ({ name: riSchName(s), x: r.snr, y: s.nmse, color: RI_SCH[s.kind + ':' + s.group[0]] })) });
  $('ri-tab').innerHTML = ntTable(['Training', ...r.snr.map(v => v + ' dB')], r.schemes.map(s => [riSchName(s), ...s.loss.map(v => v.toFixed(2))])
    .concat([[`beam sweep (${r.sweep.symbols} symbols)`, ...r.sweep.loss.map(v => v.toFixed(2))]]));
  $('ri-note').textContent = 'The base station sends one pilot OFDM symbol per surface setting and the receiver solves for the direct path and every tile\'s cascaded channel by least squares on each subcarrier and antenna. DFT patterns (and Hadamard ones, which a 1-bit surface can set) give every unknown the noise variance n0/T with T symbols; switching one tile on at a time leaves n0 for the direct path and 2·n0 for every tile (Jensen & De Carvalho, ICASSP 2020), which buries each tile in the noise. Larger tiles need fewer symbols and less pilot SNR, but cannot match the phase of every cell (Zheng & Zhang, IEEE WCL 2020). The pilot SNR is that of the configured link per subcarrier.';
}

function riLink(r) {
  const at10 = k => { const y = r.bler[k]; for (let i = 0; i < y.length; i++) if (y[i] <= 0.1) { if (!i) return '≤ ' + r.snr[0] + ' dB';
    const t = (Math.log(Math.max(y[i - 1], 1e-3)) - Math.log(0.1)) / (Math.log(Math.max(y[i - 1], 1e-3)) - Math.log(Math.max(y[i], 1e-3))); return (r.snr[i - 1] + t * (r.snr[i] - r.snr[i - 1])).toFixed(1) + ' dB'; } return 'above ' + r.snr[r.snr.length - 1] + ' dB'; };
  const N = { ideal: 'configured from the true channel', trained: `trained (${r.symbols.trained} pilot symbols)`, sweep: `beam sweep (${r.symbols.sweep} beams)` };
  const C = { ideal: '#ffffff', trained: '#00a888', sweep: '#e76624' };
  kpi('ri-kpi', Object.keys(N).map(k => [at10(k), `${N[k]}: SNR at 10 % BLER (gain ${riDb(r.gain[k])})`])
    .concat([[r.gain.off == null ? 'none' : riDb(r.gain.off), 'gain of the direct path alone'], [(r.ms / 1000).toFixed(1) + ' s', 'in your browser']]));
  $('ri-t1').textContent = `Block error rate, MCS 10 (16QAM, rate 0.33), 12 PRBs at 120 kHz, ${r.n} × ${r.n} cells, ${riBits(r.bits)}`;
  const lo = 0.5 / 8;
  lineChart($('ri-c1'), { xLabel: 'SNR of the ideally configured link (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1],
    series: Object.keys(N).map(k => ({ name: N[k], x: r.snr, y: r.bler[k].map(v => Math.max(v, lo)), color: C[k], dash: k === 'ideal', markers: true })) });
  $('ri-t2').textContent = 'Throughput';
  lineChart($('ri-c2'), { xLabel: 'SNR of the ideally configured link (dB)', yLabel: 'Throughput (Mbit/s)', unit: 'Mbit/s',
    series: Object.keys(N).map(k => ({ name: N[k], x: r.snr, y: r.bler[k].map(v => r.tbs * (1 - v) / 0.125e-3 / 1e6), color: C[k], dash: k === 'ideal' })) });
  noEnds('ri-c1'); noEnds('ri-c2');
  $('ri-tab').innerHTML = ntTable(['SNR (dB)', ...Object.values(N)], r.snr.map((x, i) => [x, ...Object.keys(N).map(k => r.bler[k][i].toFixed(3))]));
  $('ri-note').textContent = 'Each configuration\'s channel (the direct path and one tap per cell) carries an LDPC-coded PDSCH with DM-RS on symbols 2 and 11, LMMSE channel estimation and MMSE detection, 8 slots per SNR (a point stops after 4 block errors; a point without errors sits on the bottom edge of the left chart). The SNR axis is the SNR the ideally configured surface gives; a worse configuration delivers less power at the same transmit power, so its curve moves right by its gain.';
}

function riLoop(r) {
  const R = r.rows, N = { fixed: 'configured once', ideal: `ideal, every ${r.period_ms} ms`, trained: `trained, every ${r.period_ms} ms`, sweep: `beam sweep, every ${r.period_ms} ms` };
  const C = { fixed: '#ff6b6b', ideal: '#ffffff', trained: '#00a888', sweep: '#e76624' };
  kpi('ri-kpi', Object.keys(N).map(k => [R[k].net.toFixed(2) + ' bit/s/Hz', `${N[k]}: ${R[k].loss.toFixed(1)} dB lost, ${R[k].overhead.toFixed(2)} % overhead`]).concat([[(r.ms / 1000).toFixed(1) + ' s', 'in your browser']]));
  $('ri-t1').textContent = `SNR while the user moves at ${r.speed} m/s, ${r.n} × ${r.n} cells, ${riBits(r.bits)}`;
  lineChart($('ri-c1'), { xLabel: 'Time (s)', yLabel: 'SNR (dB)', unit: 'dB', series: [{ name: 'best configuration at every instant', x: r.t, y: r.ideal_db, color: '#68717d', dash: true }]
    .concat(Object.keys(N).map(k => ({ name: N[k], x: r.t, y: R[k].snr, color: C[k], dash: k === 'ideal' }))) });
  $('ri-t2').textContent = 'Spectral efficiency of the data (before the training overhead)';
  lineChart($('ri-c2'), { xLabel: 'Time (s)', yLabel: 'Rate (bit/s/Hz)', unit: 'bit/s/Hz', series: Object.keys(N).map(k => ({ name: N[k], x: r.t, y: R[k].rate, color: C[k], dash: k === 'ideal' })) });
  noEnds('ri-c2');
  $('ri-tab').innerHTML = ntTable(['Surface', 'Mean loss', 'Rate', 'Training overhead', 'Net rate', 'Updates', 'Pilot symbols per update'],
    Object.keys(N).map(k => [N[k], R[k].loss.toFixed(2) + ' dB', R[k].mean_rate.toFixed(3), R[k].overhead.toFixed(2) + ' %', R[k].net.toFixed(3), R[k].updates, R[k].symbols]));
  $('ri-note').textContent = `The user walks along y for 2 s (one step per 20 ms, 160 slots of 120 kHz) and the surface keeps its configuration between updates, so the focus slides off the user. 10 dB is the SNR of the best configuration at the start. The training takes its pilot symbols from the slots of the update, so the overhead is the pilot symbols over the symbols between updates; the rate is the Shannon rate over the band. A beam sweep needs no estimate but many symbols and lands on the nearest beam of its grid.`;
}

runner('ri-run', async () => {
  const w = $('ri-what').value;
  riClear();
  const r = await linkCall('surface', { what: w, n: num('ri-n'), block: $('ri-block').value, bits: $('ri-bits').value, kind: $('ri-kind').value,
    group: $('ri-grp').value, pilot_snr: num('ri-snr'), period_ms: num('ri-per'), speed: num('ri-v'), seed: parseInt($('ri-seed').value) || 1 });
  if (r.error) { $('ri-note').textContent = r.error; return; }
  ({ map: riMap, size: riSize, train: riTrain, link: riLink, loop: riLoop })[w](r);
});

// --- Link 3.1: the PyTorch engine (precomputed results: PyTorch does not run in the browser) --------
let PT = null;
const ptData = async () => PT || (PT = await (await fetch('engine.json', { cache: 'no-cache' })).json());
const ptShow = () => { const w = $('pt-what').value;
  document.querySelectorAll('[data-pt]').forEach(e => e.style.display = e.dataset.pt.split(' ').includes(w) ? '' : 'none'); };
$('pt-what').addEventListener('change', () => { ptShow(); $('pt-run').click(); });
$('pt-sel').addEventListener('change', () => $('pt-run').click());
ptShow();
const ptS = v => (v < 1 ? (1000 * v).toFixed(0) + ' ms' : v.toFixed(2) + ' s');
const ptE = v => (v === 0 ? '0' : v.toExponential(1));

function ptSionna(d) {
  const S = d.sionna, i = parseInt($('pt-sel').value), r = S['ldpc-bler'][i], sp = S.speed;
  const lo = 0.5 / 2000;
  const big = sp.batches.length - 1, nb = sp.batches[big];
  const exact = S['ldpc-encode'].every(e => e.bit_exact);
  const llr = Math.max(...Object.values(S.mapping).map(m => Math.max(m.llr_app_max_rel_diff, m.llr_maxlog_max_rel_diff)));
  kpi('pt-kpi', [[exact ? 'bit-exact' : 'differ', `LDPC codewords, ${S['ldpc-encode'].length} codes`], [ptE(llr), 'largest LLR difference, QPSK to 1024QAM'],
    [ptS(sp.sionna_decode_s[big]), `Sionna, ${nb} blocks of k = ${sp.k}`], [ptS(sp.propagon_flooding_decode_s[big]), 'Propagon flooding (same schedule)'],
    [ptS(sp.propagon_layered_decode_s[big]), 'Propagon layered'], [(sp.sionna_decode_s[big] / sp.propagon_flooding_decode_s[big]).toFixed(1) + '×', 'faster on this CPU'],
    ['Sionna ' + S.sionna_version, 'PyTorch ' + S.torch]]);
  $('pt-t1').textContent = `Block error rate, k = ${r.k}, n = ${r.n}, BPSK on AWGN, 20 iterations, 2000 blocks per point`;
  const cl = v => Math.max(v, lo);
  lineChart($('pt-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], series: [
    { name: 'Sionna, flooding', x: r.ebno_db, y: r.sionna_flooding.map(cl), color: '#76b900', markers: true },
    { name: 'Propagon, flooding', x: r.ebno_db, y: r.propagon_flooding.map(cl), color: '#338ced', dash: true, markers: true },
    { name: 'Propagon, layered', x: r.ebno_db, y: r.propagon_layered.map(cl), color: '#e76624', markers: true }] });
  noEnds('pt-c1');
  $('pt-t2').textContent = `Decoding time against the batch, k = ${sp.k}, n = ${sp.n}, 20 iterations (${sp.device})`;
  lineChart($('pt-c2'), { xLabel: 'Code blocks decoded together', yLabel: 'Time per block (ms)', xLog: true, yLog: true, unit: 'ms', series: [
    { name: 'Sionna, flooding', x: sp.batches, y: sp.sionna_decode_s.map((t, j) => 1000 * t / sp.batches[j]), color: '#76b900', markers: true },
    { name: 'Propagon engine, flooding', x: sp.batches, y: sp.propagon_flooding_decode_s.map((t, j) => 1000 * t / sp.batches[j]), color: '#338ced', markers: true },
    { name: 'Propagon engine, layered', x: sp.batches, y: sp.propagon_layered_decode_s.map((t, j) => 1000 * t / sp.batches[j]), color: '#e76624', markers: true },
    { name: 'Propagon NumPy, layered', x: sp.batches, y: sp.propagon_numpy_layered_decode_s.map((t, j) => 1000 * t / sp.batches[j]), color: '#9aa3ae', dash: true, markers: true }] });
  noEnds('pt-c2');
  $('pt-tab').innerHTML = ntTable(['Code (k, n, bits per symbol)', 'Base graph', 'Lifting size (Sionna / Propagon)', 'Codeword after rate matching and interleaving'],
    S['ldpc-encode'].map(e => [`${e.k}, ${e.n}, ${e.qm}`, e.bg, `${e.Z_sionna} / ${e.Z_propagon}`, e.bit_exact ? 'bit-exact' : e.differing_bits + ' bits differ']))
    + ntTable(['Constellation', 'Points', 'Exact LLRs (relative)', 'Max-log LLRs (relative)'],
      Object.entries(S.mapping).map(([k, m]) => [k.toUpperCase(), m.symbols_max_diff === 0 ? 'identical' : ptE(m.symbols_max_diff), ptE(m.llr_app_max_rel_diff), ptE(m.llr_maxlog_max_rel_diff)]));
  $('pt-note').textContent = 'Both decoders get the same channel LLRs (Sionna\'s sign is the opposite of Propagon\'s). With the flooding schedule, which updates every check at once as Sionna does, the block error rates agree to the block; the layered schedule of Propagon\'s NumPy decoder, also in the engine, updates the checks row by row and reaches the same error rate 0.25 dB or more earlier with the same 20 iterations. The timing is on a CPU, where Sionna\'s gather-based decoder, written for GPUs, is slowest; the test machine has no GPU, so no GPU timing is claimed. Codewords were compared with Sionna\'s LDPC5GEncoder at rv 0, symbols and LLRs with its QAM Mapper and Demapper. Source: tools/compare_sionna_link.py in the simulator repository.';
}

function ptEqual(d) {
  const E = d.equal, worst = Math.max(...E.filter(e => !e.what.startsWith('bits')).map(e => e.diff));
  kpi('pt-kpi', [[E.length, 'blocks checked here (23 tests in the suite)'], [ptE(worst), 'largest relative difference'],
    [E.filter(e => e.what.startsWith('bits')).every(e => e.diff === 0) ? 'none' : 'some', 'bits that differ'], ['Link ' + d.version, 'PyTorch ' + d.torch]]);
  $('pt-t1').textContent = 'Largest relative difference to the NumPy block (double precision)';
  const sub = E.filter(e => !e.what.startsWith('bits'));
  lineChart($('pt-c1'), { xLabel: 'Block', yLabel: 'Relative difference', yLog: true, yRange: [1e-18, 1e-6], series: [
    { name: 'engine vs NumPy', x: sub.map((_, i) => i + 1), y: sub.map(e => Math.max(e.diff, 1e-18)), color: '#338ced', markers: true, scatter: true },
    { name: 'double precision (2.2e-16)', x: [1, sub.length], y: [2.2e-16, 2.2e-16], color: '#9aa3ae', dash: true }] });
  $('pt-t2').textContent = 'What the numbers on the left are';
  $('pt-c2').innerHTML = '<ol style="margin:8px 0 0 18px;color:var(--mute);line-height:1.7">' + sub.map(e => `<li>${e.block}: ${e.what}</li>`).join('') + '</ol>';
  $('pt-tab').innerHTML = ntTable(['Block', 'Difference to NumPy', 'Compared'], E.map(e => [e.block, e.what.startsWith('bits') ? e.diff + ' ' + e.what : ptE(e.diff), e.what]));
  $('pt-note').textContent = 'Each engine function takes the same arguments as the NumPy function of the same name and is fed the same random inputs. Differences are rounding (a few units of the last digit; the NumPy LDPC decoder hands back its LLRs in single precision, hence about 1e-8 there), and the decoders take the same decisions in the same iteration; min-sum LDPC decoding runs in single precision in both, as the NumPy decoder always has. Under automatic differentiation the LDPC decoder forms the extrinsic product without dividing, which can change the last digits but keeps gradients finite where an LLR is exactly zero.';
}

function ptSim(d) {
  const r = d.simulator, lo = 0.5 / r.device_blocks;
  const best = r.scale.reduce((a, s) => (s.slots_per_s > a.slots_per_s ? s : a));
  kpi('pt-kpi', [[r.equal ? 'equal' : 'differ', `BLER of NumPy and engine on the same ${r.blocks} slots`], [r.numpy_s.toFixed(1) + ' s', 'NumPy simulator'],
    [r.engine_s.toFixed(1) + ' s', 'engine, same slots'], [best.slots_per_s.toFixed(0) + ' slots/s', `engine, fading on the device, batch ${best.batch}`],
    [r.numpy_slots_per_s.toFixed(0) + ' slots/s', 'NumPy, one SNR'], [r.tbs.toLocaleString() + ' bits', 'transport block']]);
  $('pt-t1').textContent = 'BLER, MCS 16 (16QAM, rate 0.6), 24 PRB at 30 kHz, TDL-C 300 ns, 2 receive antennas';
  lineChart($('pt-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], series: [
    { name: `NumPy, ${r.blocks} slots`, x: r.snr, y: r.numpy.map(v => Math.max(v, lo)), color: '#9aa3ae', markers: true },
    { name: 'engine, the same slots', x: r.snr, y: r.engine.map(v => Math.max(v, lo)), color: '#338ced', dash: true, markers: true },
    { name: `engine, ${r.device_blocks} slots drawn on the device`, x: r.snr, y: r.device.map(v => Math.max(v, lo)), color: '#e76624', markers: true }] });
  noEnds('pt-c1');
  $('pt-t2').textContent = 'Slots per second against the batch (one SNR, fading on the device, CPU)';
  lineChart($('pt-c2'), { xLabel: 'Slots per batch', yLabel: 'Slots per second', xLog: true, series: [
    { name: 'engine', x: r.scale.map(s => s.batch), y: r.scale.map(s => s.slots_per_s), color: '#338ced', markers: true },
    { name: 'NumPy simulator', x: [1, r.scale[r.scale.length - 1].batch], y: [r.numpy_slots_per_s, r.numpy_slots_per_s], color: '#9aa3ae', dash: true }] });
  $('pt-tab').innerHTML = ntTable(['SNR (dB)', 'NumPy', 'Engine, same slots', 'Engine, device draws'], r.snr.map((s, i) => [s, r.numpy[i].toFixed(3), r.engine[i].toFixed(3), r.device[i].toFixed(3)]));
  $('pt-note').textContent = 'Given a channel factory, the engine draws the transport blocks, channel drops and noise from the NumPy simulator\'s random streams and returns exactly its result, while it encodes, equalises, demaps and decodes every slot and SNR of a batch at once. Given a TDLChannel it draws everything on the device instead (a different but equally valid sample, hence the slightly different curve). On this CPU batching helps a little; on a GPU the batch is where the speed comes from.';
}

function ptTrain(d) {
  const r = d.training, h = r.history, lo = 0.5 / r.blocks;
  const last = h[h.length - 1];
  const i6 = r.snr.indexOf(6);
  kpi('pt-kpi', [['1.00 → ' + last[2].toFixed(3), 'min-sum factor α'], [last[3].toFixed(3), 'LLR scale learned'],
    [r.before[i6].toFixed(3) + ' → ' + r.after[i6].toFixed(3), 'BLER at 6 dB'], [h.length + ' steps', `${r.seconds.toFixed(0)} s on the CPU`]]);
  $('pt-t1').textContent = 'BLER, MCS 14, 6 PRB, TDL-C 300 ns, 2 rx, flooding decoder with 6 iterations';
  const cl = v => Math.max(v, lo);
  lineChart($('pt-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], series: [
    { name: 'min-sum, α = 1 (start)', x: r.snr, y: r.before.map(cl), color: '#ff6b6b', markers: true },
    { name: `min-sum, α trained (${last[2].toFixed(2)})`, x: r.snr, y: r.after.map(cl), color: '#338ced', markers: true },
    { name: 'min-sum, α = 0.75', x: r.snr, y: r.nms075.map(cl), color: '#fbb315', dash: true },
    { name: 'sum-product', x: r.snr, y: r.bp.map(cl), color: '#9aa3ae', dash: true }] });
  noEnds('pt-c1');
  $('pt-t2').textContent = 'Training: the factor and the loss per step';
  const sm = h.map((_, i) => { const w = h.slice(Math.max(0, i - 9), i + 1); return w.reduce((a, x) => a + x[1], 0) / w.length; });
  lineChart($('pt-c2'), { xLabel: 'Step', yLabel: 'α  ·  loss × 100 (10-step mean)', series: [
    { name: 'α', x: h.map(x => x[0]), y: h.map(x => x[2]), color: '#338ced' },
    { name: 'loss × 100', x: h.map(x => x[0]), y: sm.map(v => 100 * v), color: '#e76624' }] });
  $('pt-tab').innerHTML = ntTable(['SNR (dB)', 'Min-sum, factor 1', 'Factor trained', 'Factor 0.75', 'Sum-product'], r.snr.map((s, i) => [s, r.before[i].toFixed(3), r.after[i].toFixed(3), r.nms075[i].toFixed(3), r.bp[i].toFixed(3)]));
  $('pt-note').textContent = `Every step draws 32 transport blocks at 6 and 8 dB on new TDL-C channels, runs the whole link (DL-SCH encoding, 16QAM, the channel, MMSE, the max-log demapper, rate recovery and the flooding decoder) and back-propagates the binary cross-entropy of the decoder's output LLRs into α and the LLR scale with Adam. α settles near the value the literature recommends for normalised min-sum; plain min-sum (α = 1) over-estimates the check messages. Each BLER point has ${r.blocks} blocks on the same channels for every decoder.`;
}

runner('pt-run', async () => {
  const d = await ptData();
  ({ sionna: ptSionna, equal: ptEqual, sim: ptSim, train: ptTrain })[$('pt-what').value](d);
});
$('pt-run').click();                                  // precomputed: show the first view at once

// --- Link 3.2: more codes (live in the browser; Sionna comparison and trained weights precomputed) ---------
let FC = null;
const fcData = async () => FC || (FC = await (await fetch('codes.json', { cache: 'no-cache' })).json());
const fcShow = () => { const w = $('fc-what').value;
  document.querySelectorAll('[data-fc]').forEach(e => e.style.display = e.dataset.fc.split(' ').includes(w) ? '' : 'none');
  $('fc-run').textContent = w === 'sionna' ? 'Show' : 'Run'; };
$('fc-what').addEventListener('change', () => {
  const w = $('fc-what').value;
  $('fc-n').value = { compare: 50, short: 120, wbp: 400 }[w] || $('fc-n').value;
  fcShow(); if (w === 'sionna') $('fc-run').click(); });
$('fc-ex').addEventListener('change', () => { $('fc-eb').value = $('fc-ex').value === 'turbo' ? 0.5 : $('fc-ex').value === 'ldpc48' ? 2.0 : 1.5; });
fcShow();
const FC_COL = { conv: '#9b8cff', turbo: '#e76624', ldpc: '#338ced', polar: '#00a888', bp: '#ff6b6b', osd0: '#9aa3ae', osd1: '#fbb315', osd2: '#338ced', ml: '#ffffff' };

function fcCompare(r) {
  const lo = Math.max(1e-4, 0.5 / r.blocks), cl = v => Math.max(v, lo);
  const best = r.rows.filter(x => x.e10 != null).reduce((a, x) => (a == null || x.e10 < a.e10 ? x : a), null);
  kpi('fc-kpi', [...r.rows.map(x => [dB(x.e10), 'at 10 % BLER, ' + x.name.split(',')[0]]), [best ? best.name.split(',')[0] : 'n/a', 'best here'],
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  const rt = r.rate < 0.4 ? '1/3' : '1/2';
  $('fc-t1').textContent = `Block error rate, k = ${r.k}, rate ${rt}, BPSK on AWGN, ${r.blocks} blocks per point`;
  lineChart($('fc-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], xRange: [0, 6], series:
    r.rows.map(x => ({ name: x.name, x: x.ebno.filter((_, j) => x.bler[j] > 0), y: x.bler.filter(v => v > 0).map(cl), color: FC_COL[x.id], markers: true })) });
  noEnds('fc-c1');
  const blo = Math.max(1e-6, 0.5 / (r.blocks * r.k));
  $('fc-t2').textContent = 'Bit error rate';
  lineChart($('fc-c2'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BER', yLog: true, yRange: [blo, 0.5], xRange: [0, 6], series:
    r.rows.map(x => ({ name: x.name, x: x.ebno.filter((_, j) => x.ber[j] > 0), y: x.ber.filter(v => v > 0), color: FC_COL[x.id], markers: true })) });
  noEnds('fc-c2');
  $('fc-tab').innerHTML = ntTable(['Code', 'True rate', 'Eb/N0 at 10 % BLER', 'Eb/N0 at 1 % BLER', 'Decoding time here'],
    r.rows.map(x => [x.name, x.rate.toFixed(3), dB(x.e10), dB(x.e1), x.ms + ' ms']));
  $('fc-note').textContent = 'Every code carries the same k information bits at about the same rate: the K = 7 convolutional code (171, 133 octal, or 171, 145, 133 at rate 1/3) with zero termination and soft Viterbi decoding; the LTE turbo code (QPP interleaver of TS 36.212, punctured to rate 1/2 or at its native 1/3) with 6 log-MAP iterations; the NR LDPC code of the DL-SCH chain with its CRC, 20 BP iterations; the NR polar code with an 11-bit CRC and CA-SCL with 8 paths. The convolutional code has no waterfall; at short lengths the polar code with list decoding leads, and the turbo code gains as k grows. Points stop once a code makes no error.';
}

function fcExit(r) {
  const flip = r.c2;
  kpi('fc-kpi', [[r.name, 'code'], [r.ebno.toFixed(2) + ' dB', 'Eb/N0'], [r.threshold != null ? r.threshold.toFixed(2) + ' dB' : 'n/a', 'threshold from the curves'],
    [r.ty.length ? r.ty[r.ty.length - 1].toFixed(3) : 'n/a', 'information reached'], [r.ms + ' ms', 'run time']]);
  $('fc-t1').textContent = 'EXIT chart: extrinsic against a-priori information';
  const tx = [0], ty = [0];
  if (r.code === 'turbo') {
    let a = 0;
    r.tx.forEach((e1, i) => { tx.push(a); ty.push(e1); a = r.ty[i]; tx.push(a); ty.push(e1); });
  } else {
    r.tx.forEach((v, i) => { tx.push(r.ty[i - 1] || 0); ty.push(v); tx.push(r.ty[i]); ty.push(v); });
  }
  lineChart($('fc-c1'), { xLabel: r.code === 'turbo' ? 'I_A of decoder 1  ·  I_E of decoder 2' : 'I_A,V  ·  I_E,C', yLabel: r.code === 'turbo' ? 'I_E of decoder 1  ·  I_A of decoder 2' : 'I_E,V  ·  I_A,C',
    xRange: [0, 1], yRange: [0, 1], series: [
      { name: r.l1, x: r.ia, y: r.c1, color: '#338ced' },
      { name: r.l2, x: flip, y: r.ia, color: '#e76624' },
      { name: 'decoder trajectory', x: tx, y: ty, color: '#ffffff', markers: true }] });
  noEnds('fc-c1');
  $('fc-t2').textContent = 'Mutual information per iteration';
  lineChart($('fc-c2'), { xLabel: 'Iteration', yLabel: 'Mutual information', yRange: [0, 1], series: [
    { name: r.code === 'turbo' ? 'decoder 1 output' : 'variable-to-check', x: r.tx.map((_, i) => i + 1), y: r.tx, color: '#338ced', markers: true },
    { name: r.code === 'turbo' ? 'decoder 2 output' : 'check-to-variable', x: r.ty.map((_, i) => i + 1), y: r.ty, color: '#e76624', markers: true }] });
  noEnds('fc-c2');
  $('fc-tab').innerHTML = '';
  $('fc-note').textContent = r.code === 'turbo'
    ? 'The curve is the constituent BCJR decoder of the LTE turbo code measured with Gaussian a-priori LLRs; the second decoder is the same curve mirrored. Decoding succeeds when a tunnel stays open between them; the white staircase is the real turbo decoder (k = 2048) on one noisy block, each step one half-iteration. The tunnel closes just below 0 dB, the code\'s asymptotic threshold; real blocks of 2048 bits need about half a dB more, so below that the staircase stalls.'
    : 'The curves are the analytic EXIT functions of the variable and check nodes (J-function, Gaussian approximation) for the code\'s degrees; the white staircase is the real BP decoder on 4 blocks of length 4000, measured from its messages. The threshold is the lowest Eb/N0 at which the tunnel stays open; a finite code needs a little more.';
}

function fcShort(r) {
  const lo = Math.max(1e-3, 0.5 / parseInt($('fc-n').value)), cl = v => Math.max(v, lo);
  kpi('fc-kpi', [[`${r.name}`, `minimum distance ${r.d}`], ...r.rows.map(x => [dB(x.e1), 'at 1 % BLER, ' + x.name]), [r.ms + ' ms', 'run time']]);
  $('fc-t1').textContent = `Block error rate, ${r.name}, BPSK on AWGN`;
  lineChart($('fc-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], series:
    r.rows.map(x => ({ name: x.name, x: r.ebno.filter((_, j) => x.bler[j] > 0), y: x.bler.filter(v => v > 0).map(cl), color: FC_COL[x.id], markers: true, dash: x.id === 'ml' })) });
  noEnds('fc-c1');
  $('fc-t2').textContent = 'Cost against gain: Eb/N0 at 10 % BLER and decoding time per block here';
  const pts = r.rows.filter(x => x.e10 != null);
  lineChart($('fc-c2'), { xLabel: 'Time per block in this browser (µs)', yLabel: 'Eb/N0 at 10 % BLER (dB)', xLog: true, unit: 'dB', series:
    pts.map(x => ({ name: x.name, x: [Math.max(x.us, 1)], y: [x.e10], color: FC_COL[x.id], markers: true, scatter: true })) });
  $('fc-tab').innerHTML = ntTable(['Decoder', 'Eb/N0 at 10 % BLER', 'Eb/N0 at 1 % BLER', 'Time per block'], r.rows.map(x => [x.name, dB(x.e10), dB(x.e1), x.us + ' µs']));
  $('fc-note').textContent = 'BP struggles on dense, short codes with many short cycles. OSD sorts the bits by reliability, decides the k most reliable independent ones and re-encodes every pattern of up to t flips among them; order 1 already gains several dB, and on the Golay code order 1 to 2 reach the maximum-likelihood result. The cost grows with k^t.';
}

async function fcWbp(r) {
  const d = await fcData(), W = d.wbp, lo = Math.max(1e-4, 0.5 / parseInt($('fc-n').value)), cl = v => Math.max(v, lo);
  const i6 = W.ebno.indexOf(6);
  kpi('fc-kpi', [[W.bler_bp[i6].toFixed(4) + ' → ' + W.bler_wbp[i6].toFixed(4), `BLER at 6 dB (${W.blocks.toLocaleString()} blocks)`],
    [W.iters + ' × ' + W.edges, 'weights (iterations × edges)'], [W.steps + ' steps', `trained in ${W.train_s.toFixed(0)} s (PyTorch, CPU)`], [r.ms + ' ms', 'live run here']]);
  $('fc-t1').textContent = 'BCH (63, 45), 10 iterations: BP and weighted BP';
  lineChart($('fc-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [Math.min(lo, 1e-4), 1], series: [
    { name: 'BP, live here', x: r.ebno, y: r.bp.map(cl), color: '#ff6b6b', markers: true },
    { name: 'weighted BP, live here', x: r.ebno, y: r.wbp.map(cl), color: '#338ced', markers: true },
    { name: 'BP, 20,000 blocks', x: W.ebno, y: W.bler_bp, color: '#ff6b6b', dash: true },
    { name: 'weighted BP, 20,000 blocks', x: W.ebno, y: W.bler_wbp, color: '#338ced', dash: true }] });
  noEnds('fc-c1');
  $('fc-t2').textContent = 'Training loss (multi-loss BCE, 25-step mean)';
  lineChart($('fc-c2'), { xLabel: 'Step', yLabel: 'Loss', series: [{ name: 'loss', x: W.loss_step, y: W.loss, color: '#e76624' }] });
  $('fc-tab').innerHTML = ntTable(['Eb/N0 (dB)', 'BP', 'Weighted BP'], W.ebno.map((e, i) => [e, W.bler_bp[i].toFixed(4), W.bler_wbp[i].toFixed(4)]));
  $('fc-note').textContent = 'Weighted BP (Nachmani et al. 2016) multiplies every variable-to-check message by a weight of its own, one per edge and iteration. The weights were trained with propagon.link.engine.BPDecoder on all-zero codewords at 1 to 6 dB, with the cross-entropy after every iteration as the loss; the page loads them and runs propagon.link.bp.bp_decode with and without them. The gain appears at high SNR (about 0.5 dB); OSD (see Short codes) is still far better on this code, at a higher cost.';
}

async function fcSionna() {
  const S = (await fcData()).sionna;
  const cv = S.conv, tb = S.turbo['k1024_rate1/3_6it'], sp = S.speed;
  const cwOk = cv.every(x => x.codeword_bits_differ === 0) && S.turbo.codewords.every(x => x.bits_differ === 0);
  const tdiff = tb.reduce((a, x) => a + x.map_decisions_differ, 0);
  const bpd = S.bp.reduce((a, x) => a + x.decisions_differ, 0), osd = S.osd.reduce((a, x) => a + x.codewords_differ, 0);
  kpi('fc-kpi', [[cwOk ? 'bit-exact' : 'differ', 'convolutional and turbo codewords'], [tdiff, 'turbo decisions that differ (log-MAP)'],
    [osd, 'OSD codewords that differ'], [bpd, 'BP bits that differ of ' + (S.bp.length * 300 * 63).toLocaleString() + '+'],
    [sp['turbo_k6144_b32_6it_s'].sionna.toFixed(1) + ' s → ' + sp['turbo_k6144_b32_6it_s'].propagon_numpy.toFixed(1) + ' s', 'turbo, 32 × 6144 bits, Sionna → Propagon'],
    ['Sionna ' + S.sionna_version, 'PyTorch ' + S.torch]]);
  $('fc-t1').textContent = 'LTE turbo code, k = 1024, rate 1/3, 6 iterations, 600 blocks per point';
  const lo = 0.5 / 600, cl = v => Math.max(v, lo), e = tb.map(x => x.ebno_db);
  lineChart($('fc-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], series: [
    { name: 'Sionna, log-MAP', x: e, y: tb.map(x => cl(x.map_bler[0])), color: '#76b900', markers: true },
    { name: 'Propagon, log-MAP', x: e, y: tb.map(x => cl(x.map_bler[1])), color: '#338ced', dash: true, markers: true },
    { name: 'Sionna, max-log-MAP', x: e, y: tb.map(x => cl(x.maxlog_bler[0])), color: '#c8e66a', markers: true },
    { name: 'Propagon, max-log-MAP', x: e, y: tb.map(x => cl(x.maxlog_bler[1])), color: '#e76624', dash: true, markers: true }] });
  noEnds('fc-c1');
  $('fc-t2').textContent = 'Decoding time on a 4-thread CPU (s)';
  const t = sp['turbo_k6144_b32_6it_s'], b = sp['bp_n1008_b256_20it_s'];
  lineChart($('fc-c2'), { xLabel: '1: turbo, 32 blocks of 6144 bits, 6 it.   2: BP, 256 blocks of an n = 1008 LDPC code, 20 it.', yLabel: 'Seconds', yLog: true, series: [
    { name: 'Sionna', x: [1, 2], y: [t.sionna, b.sionna], color: '#76b900', markers: true, scatter: true },
    { name: 'Propagon NumPy', x: [1, 2], y: [t.propagon_numpy, b.propagon_numpy], color: '#9aa3ae', markers: true, scatter: true },
    { name: 'Propagon engine', x: [1, 2], y: [t.propagon_engine, b.propagon_engine], color: '#338ced', markers: true, scatter: true }] });
  const ex = S.exit.reduce((a, x) => Math.max(a, x.vn_max_diff, x.cn_max_diff), 0);
  const pb = S['polar-bp'];
  $('fc-tab').innerHTML = ntTable(['Block', 'What was compared', 'Result'], [
    ['Convolutional codes', cv.length + ' codes (feed-forward and RSC, K = 3 to 8), 200 blocks each', `codewords bit-exact; Viterbi decisions identical; BCJR LLRs within ${ptE(Math.max(...cv.map(x => x.bcjr_maxlog_llr_max_diff)))}`],
    ['LTE turbo code', 'codewords for k = 40, 512, 1024, 6144; decoding 3,000 blocks', `bit-exact; ${tdiff} log-MAP and ${tb.reduce((a, x) => a + x.maxlog_decisions_differ, 0)} max-log decisions differ`],
    ['OSD', 'BCH (63, 45) and extended Golay (24, 12), orders 1 to 3', `${osd} codewords differ`],
    ['BP, any H', '(3,6)-regular LDPC and BCH (63, 45), 4 check rules', `${bpd} bits differ; same BLER`],
    ['Polar BP', 'k/n = 32/64, 64/128, 256/512', 'same BLER within the statistical error: ' + pb.map(x => `${x.bler[0].toFixed(3)} / ${x.bler[1].toFixed(3)}`).slice(0, 3).join(', ') + ' …'],
    ['EXIT curves', 'analytic, (3,6) and (4,8) regular LDPC', 'largest difference ' + ptE(ex)]]);
  $('fc-note').textContent = 'Both libraries decode the same channel LLRs (Sionna\'s sign is the opposite of Propagon\'s). Sionna clips extrinsic and output LLRs to ±20, so LLR values differ where they are large while the decisions do not. The polar BP decoders schedule the factor graph differently, so single decisions near the boundary can differ. Timings are on the CPU of the test machine (no GPU). Source: tools/compare_sionna_codes.py in the simulator repository.';
}

runner('fc-run', async () => {
  const w = $('fc-what').value;
  if (w === 'sionna') return fcSionna();
  const kw = { what: w, k: parseInt($('fc-k').value), rate: parseFloat($('fc-rate').value), blocks: num('fc-n'), code: $('fc-ex').value,
    ebno: num('fc-eb'), short: $('fc-short').value, seed: num('fc-seed') };
  if (w === 'wbp') kw.weights = (await fcData()).wbp.weights;
  const r = await linkCall('codes', kw);
  ({ compare: fcCompare, exit: fcExit, short: fcShort, wbp: fcWbp })[w](r);
});

// --- Link 3.3: iterative receivers (live; trained superimposed pilots and Sionna comparison precomputed) ----
let IR = null;
const irData = async () => IR || (IR = await (await fetch('iterative.json', { cache: 'no-cache' })).json());
const irShow = () => { const w = $('ir-what').value;
  document.querySelectorAll('[data-ir]').forEach(e => e.style.display = e.dataset.ir.split(' ').includes(w) ? '' : 'none');
  $('ir-run').textContent = (w === 'sionna' || w === 'neural') ? 'Show' : 'Run'; };
$('ir-what').addEventListener('change', () => {
  const w = $('ir-what').value;
  if (w === 'sip' && num('ir-v') < 60) $('ir-v').value = 120;
  irShow(); if (w === 'sionna' || w === 'neural') $('ir-run').click(); });
irShow();
const IR_COL = { lmmse: '#9aa3ae', pic: '#fbb315', ep: '#338ced', kbest: '#e76624', kbest64: '#ff6b6b', idd2: '#00a888', idd3: '#ffffff',
  idd3r: '#9b8cff', nearest: '#9aa3ae', linear: '#fbb315', avg: '#e76624', lmmse_s: '#00a888', perfect: '#ffffff', pilots: '#338ced',
  sip1: '#fbb315', sip3: '#e76624', neural: '#00a888' };
const irPos = (x, y) => ({ x: x.filter((_, j) => y[j] > 0), y: y.filter(v => v > 0) });

function irDetect(r) {
  const lo = Math.max(1e-6, 0.5 / (r.n * r.U * 4));
  kpi('ir-kpi', [...r.rows.slice(0, 4).map(x => [x.e3 != null ? x.e3.toFixed(1) + ' dB' : 'not reached', 'SNR at BER ' + (r.R === 4 ? '1e-2' : '1e-3') + ', ' + x.name.split(',')[0]]),
    [r.ms + ' ms', 'run time'], ['Link ' + r.version, 'Propagon Link']]);
  $('ir-t1').textContent = `Uncoded bit error rate, ${r.U} streams of 16-QAM into ${r.R} antennas, Rayleigh, ${r.n} vectors per point`;
  lineChart($('ir-c1'), { xLabel: 'SNR per antenna (dB)', yLabel: 'BER', yLog: true, yRange: [lo, 0.5], series:
    r.rows.map(x => ({ name: x.name, ...irPos(r.snr, x.ber), color: IR_COL[x.id], markers: true })) });
  noEnds('ir-c1');
  $('ir-t2').textContent = 'Time per received vector here (µs)';
  lineChart($('ir-c2'), { xLabel: 'Detector', yLabel: 'µs per vector', series: [{ name: 'time', x: r.rows.map((_, i) => i + 1), y: r.rows.map(x => x.us), color: '#338ced', markers: true }] });
  noEnds('ir-c2');
  $('ir-tab').innerHTML = ntTable(['Detector', 'SNR at BER ' + (r.R === 4 ? '1e-2' : '1e-3'), 'Time per vector here'], r.rows.map((x, i) => [`${i + 1}. ${x.name}`, x.e3 != null ? x.e3.toFixed(2) + ' dB' : 'not reached', x.us + ' µs']));
  $('ir-note').textContent = `Each vector carries one 16-QAM symbol per stream; the channel is i.i.d. Rayleigh and known. LMMSE treats the other streams as Gaussian noise. MMSE-PIC with self-iterations feeds its own a-posteriori LLRs back as a prior and cancels the interference it believes in. EP refines a Gaussian approximation of every symbol, matched to its posterior on the real constellation, over 10 iterations (with Sionna's damping). K-best keeps the best partial paths in a tree search. With as many antennas as streams the gap between linear and non-linear detection is large; with twice as many it shrinks, and EP comes within a fraction of a dB of K-best at a fraction of its cost.`;
}

function irIdd(r) {
  const lo = Math.max(1e-3, 0.5 / (r.blocks * r.U));
  kpi('ir-kpi', [...r.rows.slice(0, 4).map(x => [dB(x.e10), 'at 10 % BLER, ' + x.name]), [r.ms + ' ms', 'run time']]);
  $('ir-t1').textContent = `Block error rate, ${r.U} users x ${r.R} antennas, 16-QAM, 5G LDPC k = ${r.k}, n = ${r.n}, ${r.blocks} slots per point`;
  lineChart($('ir-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [lo, 1], series:
    r.rows.map(x => ({ name: x.name, ...irPos(r.ebno, x.bler), color: IR_COL[x.id], markers: true })) });
  noEnds('ir-c1');
  $('ir-t2').textContent = 'Receiver time per point here (ms)';
  lineChart($('ir-c2'), { xLabel: 'Receiver', yLabel: 'ms per point', series: [{ name: 'time', x: r.rows.map((_, i) => i + 1), y: r.rows.map(x => x.ms), color: '#338ced', markers: true }] });
  noEnds('ir-c2');
  $('ir-tab').innerHTML = ntTable(['Receiver', 'Eb/N0 at 10 % BLER', 'Time per point here'], r.rows.map((x, i) => [`${i + 1}. ${x.name}`, dB(x.e10), x.ms + ' ms']));
  $('ir-note').textContent = 'Each user sends one rate-1/2 LDPC code block on its own stream; the base station knows the i.i.d. Rayleigh channel (one draw per slot). One-shot receivers detect once and decode with 12 layered BP iterations. IDD first detects with LMMSE, decodes, then runs MMSE-PIC with the decoder\'s a-posteriori LLRs as prior and decodes again; the decoder keeps its check messages between passes (non-resetting) unless reset. Each pass costs one detection and 12 more decoder iterations.';
}

function irInterp(r) {
  const at = (x, s) => x.nmse[r.snr.indexOf(s)];
  kpi('ir-kpi', [...r.rows.map(x => [at(x, 10).toFixed(1) + ' dB', 'NMSE at 10 dB, ' + x.name]), [r.ms + ' ms', 'run time']]);
  $('ir-t1').textContent = `Channel estimation error, TDL-C 300 ns, ${r.speed} km/h (Doppler ${r.fd} Hz at 3.5 GHz), ${r.R} antennas`;
  lineChart($('ir-c1'), { xLabel: 'SNR (dB)', yLabel: 'NMSE (dB)', series: r.rows.map(x => ({ name: x.name, x: r.snr, y: x.nmse, color: IR_COL[x.id], markers: true })) });
  noEnds('ir-c1');
  const sel = $('ir-t2');
  sel.textContent = 'Error of the space-frequency LMMSE estimate at 10 dB, antenna 1 (dB); pilots on symbols ' + r.pilots.sym.map(v => v + 1).join(' and ');
  heatmap($('ir-c2'), { z: r.maps.lmmse, x: Array.from({ length: r.S }, (_, i) => i + 1), y: Array.from({ length: r.K }, (_, i) => i), xLabel: 'OFDM symbol', yLabel: 'Subcarrier', unit: 'dB', hi: -5, lo: -45 });
  $('ir-tab').innerHTML = ntTable(['Interpolator', ...r.snr.map(s => s + ' dB')], r.rows.map(x => [x.name, ...x.nmse.map(v => v.toFixed(1))]));
  $('ir-note').textContent = 'Pilots on every second subcarrier of symbols 3 and 12 (4 PRB, 30 kHz). Least squares at the pilots, then: nearest neighbour; linear over frequency and time (extrapolated at the edges, as Sionna does); linear over frequency with the two pilot symbols averaged; LMMSE with the TDL-C frequency covariance and the Jakes time covariance; and LMMSE with a joint space-frequency filter that also uses the correlation between the antennas (10° angular spread). Averaging over time wins at low speed and fails at high speed; LMMSE adapts to both, and the antennas add about one more dB.';
}

function irSip(r, neural) {
  kpi('ir-kpi', [...r.rows.map(x => [Math.max(...x.rate).toFixed(2), 'best rate, ' + x.name]), [r.ms != null ? r.ms + ' ms' : 'PyTorch', r.ms != null ? 'run time' : 'trained offline']]);
  $('ir-t1').textContent = `Achievable rate (bits per resource element), QPSK, TDL-C 300 ns, ${r.speed} km/h, 2 antennas`;
  lineChart($('ir-c1'), { xLabel: 'SNR (dB)', yLabel: 'bits / RE', yRange: [0, 2], series: r.rows.map(x => ({ name: x.name, x: r.snr, y: x.rate, color: IR_COL[x.id], markers: true })) });
  noEnds('ir-c1');
  if (neural) {
    $('ir-t2').textContent = `Learned pilot share of the energy per resource element (mean ${neural.alpha_mean.toFixed(3)})`;
    heatmap($('ir-c2'), { z: neural.alpha_map, x: Array.from({ length: 14 }, (_, i) => i + 1), y: Array.from({ length: neural.alpha_map.length }, (_, i) => i), xLabel: 'OFDM symbol', yLabel: 'Subcarrier', unit: '' });
  } else {
    $('ir-t2').textContent = 'Uncoded bit error rate';
    lineChart($('ir-c2'), { xLabel: 'SNR (dB)', yLabel: 'BER', yLog: true, yRange: [1e-4, 0.5], series: r.rows.map(x => ({ name: x.name, ...irPos(r.snr, x.ber), color: IR_COL[x.id], markers: true })) });
    noEnds('ir-c2');
  }
  $('ir-tab').innerHTML = ntTable(['Receiver', ...r.snr.map(s => s + ' dB')], r.rows.map(x => [x.name, ...x.rate.map(v => v.toFixed(2))]));
}

async function irNeural() {
  const d = (await irData()).superimposed;
  if (!d) { $('ir-note').textContent = 'The trained results are not available.'; return; }
  const key = Object.keys(d.speeds).includes('120 km/h') ? '120 km/h' : Object.keys(d.speeds)[0];
  const names = { 'neural SIP': ['neural', 'learned superimposed pilots + neural receiver'], 'classical SIP': ['sip3', 'superimposed, classical, 3 rounds'],
    'pilot symbols LMMSE': ['pilots', 'pilot symbols, LMMSE estimate'], 'pilot symbols perfect CSI': ['perfect', 'pilot symbols, perfect channel'] };
  const rows = [];
  Object.keys(d.speeds).forEach(sp => Object.entries(d.speeds[sp]).forEach(([k, v]) => { if (sp === key) rows.push({ id: names[k][0], name: names[k][1], rate: v.rate, ber: v.ber }); }));
  irSip({ snr: d.snr_db, speed: parseInt(key), rows }, d);
  const sp2 = Object.keys(d.speeds);
  $('ir-tab').innerHTML = sp2.map(sp => `<h4 style="margin:12px 0 6px">${sp}</h4>` + ntTable(['Receiver', ...d.snr_db.map(s => s + ' dB')],
    Object.entries(d.speeds[sp]).map(([k, v]) => [names[k][1], ...v.rate.map(x => x.toFixed(2))]))).join('');
  $('ir-note').textContent = `${d.setup}. The neural receiver (${d.parameters.toLocaleString()} weights, a residual CNN over the slot) and the pilot power map were trained together for ${d.steps || 'several thousand'} steps on the bit-metric decoding rate with the PyTorch engine${d.train_seconds ? ' (' + Math.round(d.train_seconds / 60) + ' min on a laptop CPU)' : ''}. Every resource element carries data, so the rate is not cut by pilot symbols; the classical receivers use the same channels and noise. Rates count the resource elements pilot symbols take.`;
}

async function irSionna() {
  const d = (await irData()).sionna;
  const ep = d.ep, pic = d.pic.max_abs_llr_diff, ml = d.ml.max_abs_llr_diff_aposteriori, it = d.interp.max_abs_diff;
  kpi('ir-kpi', [[Math.max(...Object.values(ep).map(v => v.max_rel_llr_diff)).toExponential(0), 'EP LLRs, largest relative difference'], [Math.max(...Object.values(pic)).toExponential(0), 'MMSE-PIC LLRs, largest difference'],
    [Math.max(it.nn, it.lin, it.lin_time_avg).toExponential(0), 'interpolated channels, largest difference'], ['Sionna ' + d.sionna_version, 'compared with']]);
  const idd = d.idd;
  const col = { 'LMMSE': '#9aa3ae', 'EP': '#338ced', 'IDD 2': '#00a888', 'IDD 3': '#ffffff' };
  [['sum-product', 'ir-t1', 'ir-c1'], ['min-sum', 'ir-t2', 'ir-c2']].forEach(([alg, t, c]) => {
    if (!idd) { $(t).textContent = ''; $(c).innerHTML = ''; return; }
    $(t).textContent = `IDD block error rate, ${alg} decoding, 4 x 16, 16-QAM, rate 1/2, same channels and noise (${idd.blocks * 4} code blocks per point)`;
    const S = [];
    Object.keys(col).forEach(k => {
      const a = idd.sionna[k + ' ' + alg], b = idd.propagon[k + ' ' + alg];
      if (a) S.push({ name: 'Sionna ' + k, ...irPos(idd.ebno_db, a), color: col[k], dash: '5 4', markers: true });
      if (b) S.push({ name: 'Propagon ' + k, ...irPos(idd.ebno_db, b), color: col[k], markers: true });
    });
    lineChart($(c), { xLabel: 'Eb/N0 (dB)', yLabel: 'BLER', yLog: true, yRange: [Math.max(1e-4, 0.5 / (idd.blocks * 4)), 1], series: S });
    noEnds(c);
  });
  const sp = d.speed ? d.speed.seconds : {}, nm = Object.keys(sp);
  const rows = [
    ['EP detector LLRs (QPSK, 16-QAM, 64-QAM)', 'same algorithm and damping', `relative ${Math.max(...Object.values(ep).map(v => v.max_rel_llr_diff)).toExponential(1)}`],
    ['MMSE-PIC LLRs, 1 and 3 self-iterations, max-log and exact', 'same', Math.max(...Object.values(pic)).toExponential(1)],
    ['ML with bit priors, max-log and exact', 'same', Math.max(ml.maxlog, ml.app).toExponential(1)],
    ['LS + nearest-neighbour interpolation', 'same', it.nn.toExponential(1)],
    ['LS + linear interpolation', 'same', it.lin.toExponential(1)],
    ['LS + linear, time-averaged', 'same', it.lin_time_avg.toExponential(1)],
    ['TDL-C frequency covariance, Jakes time covariance', 'same', Math.max(it.tdl_freq_cov_C, it.tdl_time_cov_A).toExponential(1)],
    ['LMMSE estimation (TDL-C, 0 / 10 / 20 dB)', 'NMSE ' + it.lmmse_nmse_db.sionna.join(' / ') + ' dB', 'NMSE ' + it.lmmse_nmse_db.propagon.join(' / ') + ' dB']];
  nm.forEach(k => rows.push(['Run time, 20,000 vectors, 16 x 4: ' + k, '', sp[k].toFixed(2) + ' s']));
  $('ir-tab').innerHTML = ntTable(['Check', 'Sionna', 'Propagon (difference)'], rows);
  $('ir-note').textContent = 'The detectors and interpolators get identical inputs in both libraries (Sionna LLRs flipped to ln P0/P1). EP starts, as Sionna does, from the sample variance of the PAM levels; Propagon\'s default starts from their true energy, which changes the LLRs slightly but not the decisions. The IDD curves use each library\'s own LDPC code and decoder on the same channel and noise draws: flooding in Sionna, layered in Propagon, 12 iterations per pass, both with min-sum and with sum-product. A layered decoder converges in about half the iterations, which is why Propagon\'s curves sit lower; the gain from each IDD pass is the same in both. The run times are on this site\'s build machine, a CPU; there was no GPU.';
}

runner('ir-run', async () => {
  const w = $('ir-what').value;
  if (w === 'sionna') return irSionna();
  if (w === 'neural') return irNeural();
  const r = await linkCall('iterative', { what: w, antennas: parseInt($('ir-ant').value), n: num('ir-n'), blocks: num('ir-b'), speed: num('ir-v'),
    alpha: num('ir-a'), seed: num('ir-seed') });
  if (w === 'detect') irDetect(r);
  else if (w === 'idd') irIdd(r);
  else if (w === 'interp') irInterp(r);
  else { irSip(r); $('ir-note').textContent = `Two pilot symbols take 2 of 14 resource elements, so at most 12/14 of the 2 bits of QPSK (1.71 bits per resource element) get through; superimposed pilots take ${Math.round(r.alpha * 100)} % of the energy of every resource element instead, so all 14 carry data and the ceiling is 2 bits. Both receivers use LMMSE smoothing with the TDL-C and Jakes covariances; the superimposed receiver cancels the pilots, equalises and, in later rounds, adds its soft data decisions to the known part of the signal and estimates again. From about 5 dB the superimposed pilots deliver more, at any speed; at low SNR the data interferes too much with the estimate and the data-aided rounds can hurt. ${r.blocks} slots per point: the curves are noisy because each slot draws a new fading channel.`; }
});

// --- Link 3.4: end-to-end learning and other channels (#ee) -------------------------------------
let EE = null;
const eeData = async () => EE || (EE = await (await fetch('e2e.json', { cache: 'no-cache' })).json());
const EE_COL = { cd: '#9aa3ae', dbp1: '#fbb315', dbp2: '#e76624', dbpk: '#00a888', dbp40: '#00a888', ldbp1: '#338ced', ldbp2: '#ffffff',
  bsc: '#338ced', z: '#e76624', bec: '#00a888', '8psk': '#fbb315', '16qam': '#338ced', '16apsk': '#e76624', '64qam': '#00a888' };
const EE_LIVE = ['pulse', 'discrete', 'fibre', 'const'];
const eeShow = () => { const w = $('ee-what').value;
  document.querySelectorAll('[data-ee]').forEach(e => e.style.display = e.dataset.ee.split(' ').includes(w) ? '' : 'none');
  $('ee-run').textContent = EE_LIVE.includes(w) ? 'Run' : 'Show'; };
$('ee-what').addEventListener('change', () => { eeShow(); if (!EE_LIVE.includes($('ee-what').value)) $('ee-run').click(); });
eeShow();

function eePulse(r) {
  const nm = { rrc: 'root raised cosine', rc: 'raised cosine', sinc: 'sinc' }[$('ee-kind').value];
  kpi('ee-kpi', [[r.aclr_db + ' dB', 'ACLR, power outside the symbol rate'], [r.stop_db + ' dB', 'power beyond twice the Nyquist band (|f| > 1/T)'],
    [r.isi_db != null ? r.isi_db + ' dB' : '-', 'residual ISI with the matched filter'], [r.length, 'taps'], ['Link ' + r.version, 'Propagon Link']]);
  const X = [], Y = [];
  r.eye.forEach(seg => { seg.forEach((v, j) => { X.push(r.eye_t[j]); Y.push(v); }); X.push(NaN); Y.push(NaN); });
  $('ee-t1').textContent = `Eye diagram of one axis of 16-QAM after the ${nm}` + ($('ee-kind').value === 'rrc' ? ' and its matched filter' : '');
  lineChart($('ee-c1'), { xLabel: 'Time (symbols)', yLabel: 'Amplitude', series: [{ name: 'eye', x: X.map(v => isFinite(v) ? v : 0), y: Y, color: '#338ced' }] });
  $('ee-t2').textContent = 'Magnitude response (dB), with and without the window';
  const S = [{ name: 'without window', x: r.f, y: r.H0, color: '#9aa3ae', dash: true }];
  if ($('ee-win').value !== 'none') S.push({ name: $('ee-win').value + ' window', x: r.f, y: r.H, color: '#00a888' });
  lineChart($('ee-c2'), { xLabel: 'Frequency (symbol rates)', yLabel: 'dB', yRange: [-120, 3], series: S });
  $('ee-note').textContent = 'A window shortens the tails a finite span cuts off, so the far sidelobes drop sharply, but it bends the pulse away from Nyquist, so the residual inter-symbol interference rises. A root raised cosine reaches zero ISI only with its matched filter and an infinite span; the ACLR counts everything outside [-1/2T, 1/2T], so most of it is the roll-off itself.';
  $('ee-tab').innerHTML = ntTable(['', 'ACLR', 'Beyond 1/T', 'Residual ISI'], [['without window', r.aclr0_db + ' dB', r.stop0_db + ' dB', r.isi0_db != null ? r.isi0_db + ' dB' : '-'],
    ['with ' + $('ee-win').value, r.aclr_db + ' dB', r.stop_db + ' dB', r.isi_db != null ? r.isi_db + ' dB' : '-']]);
}

function eeDiscrete(r) {
  const nm = { bsc: 'binary symmetric', z: 'Z-channel', bec: 'erasure' };
  kpi('ee-kpi', [...['bsc', 'z', 'bec'].map(k => [r[k].p10 != null ? r[k].p10.toFixed(3) : '-', `${nm[k]}: p at 10 % BLER (limit ${r[k].limit})`]), [r.ms + ' ms', 'run time']]);
  $('ee-t1').textContent = `Block error rate, 5G LDPC k = ${r.k}, n = ${r.n}, ${r.blocks} blocks per point`;
  lineChart($('ee-c1'), { xLabel: 'Flip or erasure probability p', yLabel: 'BLER', yLog: true, yRange: [Math.max(1e-3, 0.5 / r.blocks), 1],
    series: ['bsc', 'z', 'bec'].map(k => ({ name: nm[k], ...irPos(r[k].p, r[k].bler), color: EE_COL[k], markers: true })) });
  $('ee-t2').textContent = 'Capacity (bits per channel use) and the code rate 1/2';
  lineChart($('ee-c2'), { xLabel: 'p', yLabel: 'bits', yRange: [0, 1.02], series: [...['bsc', 'z', 'bec'].map(k => ({ name: nm[k], x: r.cap.p, y: r.cap[k], color: EE_COL[k] })),
    { name: 'rate 1/2', x: [0, 0.5], y: [0.5, 0.5], color: '#9aa3ae', dash: true }] });
  $('ee-note').textContent = 'The LLRs come straight from each channel (ln P(x=0|y)/P(x=1|y), equal inputs): +-ln((1-p)/p) on the BSC; on the Z-channel a received 1 is certain and a 0 is weak; on the erasure channel a bit is certain or unknown. The limit is the p at which the capacity falls to the code rate 1/2; a 576-bit code reaches 10 % BLER at about 80 % of it.';
  $('ee-tab').innerHTML = ntTable(['Channel', 'p at 10 % BLER', 'Capacity limit for rate 1/2'], ['bsc', 'z', 'bec'].map(k => [nm[k], r[k].p10 != null ? r[k].p10.toFixed(3) : '-', r[k].limit]));
}

async function eeFibre(r) {
  const best = Math.max(...r.snr.cd), bk = Math.max(...r.snr.dbpk);
  kpi('ee-kpi', [[best.toFixed(1) + ' dB', 'best SNR, dispersion compensation'], [Math.max(...r.snr.dbp1).toFixed(1) + ' dB', 'best SNR, DBP 1 step per span'],
    [bk.toFixed(1) + ' dB', `best SNR, DBP ${r.steps} steps per span`], [r.ms + ' ms', 'run time']]);
  $('ee-t1').textContent = `Effective SNR after ${r.spans} x 80 km, 16-QAM at 32 GBd, EDFA noise figure 5 dB`;
  lineChart($('ee-c1'), { xLabel: 'Launch power (dBm)', yLabel: 'SNR (dB)', series: [
    { name: 'dispersion compensation', x: r.dbm, y: r.snr.cd, color: EE_COL.cd, markers: true },
    { name: 'DBP, 1 step per span', x: r.dbm, y: r.snr.dbp1, color: EE_COL.dbp1, markers: true },
    { name: `DBP, ${r.steps} steps per span`, x: r.dbm, y: r.snr.dbpk, color: EE_COL.dbpk, markers: true }] });
  const top = r.dbm[r.dbm.length - 1], sc = r.scatter[String(top)] || r.scatter[Object.keys(r.scatter).pop()];
  $('ee-t2').textContent = `Received symbols at ${top} dBm`;
  lineChart($('ee-c2'), { xLabel: 'In-phase', yLabel: 'Quadrature', directLabels: false, series: [{ name: 'dispersion compensation', x: sc.cd.x, y: sc.cd.y, scatter: true, color: EE_COL.cd },
    { name: `DBP, ${r.steps} steps`, x: sc.dbpk.x, y: sc.dbpk.y, scatter: true, color: EE_COL.dbpk }] });
  $('ee-note').textContent = 'The fibre is simulated by the split-step Fourier method with 20 steps per span. Dispersion compensation undoes only the linear part, so above about 0 dBm the Kerr nonlinearity takes over and the SNR falls; digital back-propagation runs the fibre backwards and undoes the nonlinearity too, up to the noise the amplifiers added. With one step per span it gains little; the learned version (choose "Learned fibre receiver") gets as much as ordinary DBP with twice the steps.';
  $('ee-tab').innerHTML = ntTable(['Launch power (dBm)', 'Dispersion compensation', 'DBP, 1 step per span', `DBP, ${r.steps} steps per span`],
    r.dbm.map((d, i) => [d, r.snr.cd[i] + ' dB', r.snr.dbp1[i] + ' dB', r.snr.dbpk[i] + ' dB']));
}

function eeConst(r) {
  const at = (row, s) => row.mi[r.snr.indexOf(s)];
  kpi('ee-kpi', r.rows.map(x => [at(x, 10).toFixed(2), `${x.name}, bits at 10 dB (MI)`]));
  $('ee-t1').textContent = 'Mutual information (solid) and BMD rate (dashed) on AWGN';
  const S = [{ name: 'capacity', x: r.snr, y: r.cap, color: '#9aa3ae', dash: true }];
  r.rows.forEach(x => { S.push({ name: x.name, x: r.snr, y: x.mi, color: EE_COL[x.id] }); S.push({ name: x.name + ', BMD', x: r.snr, y: x.bmd, color: EE_COL[x.id], dash: true, hideLegend: true }); });
  lineChart($('ee-c1'), { xLabel: 'SNR (dB)', yLabel: 'bits per symbol', series: S, directLabels: false });
  $('ee-t2').textContent = 'The points (16-APSK and 16-QAM)';
  const a = r.rows.find(x => x.id === '16apsk'), q = r.rows.find(x => x.id === '16qam');
  lineChart($('ee-c2'), { xLabel: 'In-phase', yLabel: 'Quadrature', directLabels: false, series: [{ name: '16-QAM', x: q.x, y: q.y, scatter: true, color: EE_COL['16qam'] }, { name: '16-APSK', x: a.x, y: a.y, scatter: true, color: EE_COL['16apsk'] }] });
  $('ee-note').textContent = 'Mutual information is what any receiver could get from the points; the BMD rate is what a receiver gets that decodes the bits one by one (as an LDPC decoder does), so it also depends on the labelling. QAM with Gray labels loses almost nothing; the APSK labels here count the rings in order, not as DVB-S2 does, so its BMD rate falls below its mutual information at low SNR. Both computed by Gauss-Hermite quadrature, not by simulation.';
  $('ee-tab').innerHTML = ntTable(['SNR (dB)', ...r.rows.map(x => x.name + ' MI / BMD')], r.snr.map((s, i) => [s, ...r.rows.map(x => x.mi[i].toFixed(3) + ' / ' + x.bmd[i].toFixed(3))]));
}

async function eeLearned() {
  const d = await eeData();
  const g = d.train.geometric, ps = d.train.probabilistic, rl = d.train.rl;
  const g16 = g.find(x => x.q === 4 && x.snr_db === 10 && !x.random_start);
  const gain = x => (x.bmd - x.bmd_ref).toFixed(3);
  kpi('ee-kpi', [['+' + gain(g16), 'bits, 16 learned points against 16-QAM at 10 dB'], ['+' + (ps[2].bmd - ps[2].bmd_uniform).toFixed(3), 'bits, shaped 64-QAM against uniform at 12 dB'],
    [(ps[2].capacity - ps[2].bmd).toFixed(3), 'bits left to capacity with shaping at 12 dB'], [rl.bmd_rl_exact_demapper.toFixed(3), 'bits at 10 dB, trained without a channel model'], ['PyTorch', 'trained offline']]);
  $('ee-t1').textContent = '16 points learned at 10 dB, from 16-QAM (geometric shaping)';
  const P = a => ({ x: a.map(p => p[0]), y: a.map(p => p[1]) });
  lineChart($('ee-c1'), { xLabel: 'In-phase', yLabel: 'Quadrature', directLabels: false, series: [{ name: '16-QAM', ...P(g16.init), scatter: true, color: '#9aa3ae' },
    { name: 'learned', ...P(g16.points), scatter: true, color: '#00a888' }, { name: 'learned without a channel model', ...P(rl.points_rl), scatter: true, color: '#e76624' }] });
  $('ee-t2').textContent = 'BMD rate of 64-QAM with learned symbol probabilities (probabilistic shaping)';
  lineChart($('ee-c2'), { xLabel: 'SNR (dB)', yLabel: 'bits per symbol', series: [{ name: 'capacity', x: ps.map(x => x.snr_db), y: ps.map(x => x.capacity), color: '#9aa3ae', dash: true },
    { name: 'shaped 64-QAM', x: ps.map(x => x.snr_db), y: ps.map(x => x.bmd), color: '#00a888', markers: true },
    { name: 'uniform 64-QAM', x: ps.map(x => x.snr_db), y: ps.map(x => x.bmd_uniform), color: '#338ced', markers: true }] });
  $('ee-note').textContent = `Geometric shaping moves the points (and keeps unit energy) to maximise the BMD rate, the rate a bit-wise decoder can reach; the gains over QAM are small at 16 points and larger at 8 and 64 points. Probabilistic shaping keeps the 64-QAM grid and learns how often to send each point, through Gumbel-softmax sampling; it closes about half the gap to capacity. The third set of points was learned with the transmitter never seeing the channel's gradient: a policy gradient from the receiver's losses, so the channel could be hardware. All rates are computed exactly (quadrature) for the final points. A start from random points ends in a worse local optimum (${g.find(x => x.random_start).bmd.toFixed(3)} bits against ${g16.bmd_ref.toFixed(3)} for 16-QAM): start from a good constellation.`;
  $('ee-tab').innerHTML = ntTable(['Points', 'SNR (dB)', 'Start', 'BMD rate, start', 'BMD rate, learned', 'Mutual information, learned', 'Capacity'],
    g.map(x => [1 << x.q, x.snr_db, x.random_start ? 'random' : x.ref, x.bmd_ref.toFixed(4) + (x.random_start ? ' (16-QAM)' : ''), x.bmd.toFixed(4), x.mi.toFixed(4), x.capacity.toFixed(4)])
      .concat(ps.map(x => ['64, shaped', x.snr_db, '64-QAM uniform', x.bmd_uniform.toFixed(4), x.bmd.toFixed(4), x.mi.toFixed(4), x.capacity.toFixed(4)])));
}

async function eeDbp() {
  const f = (await eeData()).train.fibre, r = f.snr_db, mx = k => Math.max(...r[k]);
  kpi('ee-kpi', [[mx('cd').toFixed(1) + ' dB', 'best SNR, dispersion compensation'], [mx('dbp1').toFixed(1) + ' dB', 'DBP, 1 step per span'],
    [mx('ldbp1').toFixed(1) + ' dB', 'learned DBP, 1 step per span'], [mx('ldbp2').toFixed(1) + ' dB', 'learned DBP, 2 steps per span'], [mx('dbp40').toFixed(1) + ' dB', 'DBP, 40 steps per span']]);
  $('ee-t1').textContent = 'Effective SNR over launch power, ' + f.setup.split(',')[0];
  const N = { cd: 'dispersion compensation', dbp1: 'DBP, 1 step per span', dbp2: 'DBP, 2 steps per span', ldbp1: 'learned DBP, 1 step', ldbp2: 'learned DBP, 2 steps', dbp40: 'DBP, 40 steps per span' };
  lineChart($('ee-c1'), { xLabel: 'Launch power (dBm)', yLabel: 'SNR (dB)', directLabels: false, series: Object.keys(N).map(k => ({ name: N[k], x: f.launch_dbm, y: r[k], color: EE_COL[k], markers: true, dash: k === 'dbp2' })) });
  $('ee-t2').textContent = 'Gain over dispersion compensation (dB)';
  lineChart($('ee-c2'), { xLabel: 'Launch power (dBm)', yLabel: 'dB', directLabels: false, series: ['dbp1', 'ldbp1', 'ldbp2', 'dbp40'].map(k => ({ name: N[k], x: f.launch_dbm, y: r[k].map((v, i) => v - r.cd[i]), color: EE_COL[k], markers: true })) });
  $('ee-note').textContent = `${f.setup}. Learned DBP keeps the structure of back-propagation (a dispersion step, then a nonlinear phase step) but trains per step the step length, the nonlinear coefficient and a smooth phase correction across frequency, on the mean squared error to the sent signal, with the PyTorch engine (200 steps of 4 blocks per launch power). Learning one step per span is worth as much as doubling the steps of ordinary DBP, and at high power the learned versions gain several dB over ordinary DBP with the same steps. Many-step DBP stays ahead: with a single channel and little amplifier noise there is no nonlinear noise floor in this range, so undoing the fibre exactly keeps paying.`;
  $('ee-tab').innerHTML = ntTable(['Launch power (dBm)', ...Object.values(N)], f.launch_dbm.map((d, i) => [d, ...Object.keys(N).map(k => r[k][i].toFixed(2) + ' dB')]));
}

async function eeSionna() {
  const d = (await eeData()).sionna, p = d.pulse, q = d.discrete, o = d.optical, c = d.constellation;
  const e = v => Number(v).toExponential(1);
  kpi('ee-kpi', [[e(p.taps), 'filter taps, largest difference'], [e(o.fixed_50), 'fibre output, relative difference'], [e(c.custom_demap_exact), 'LLRs of custom points'], ['Sionna ' + d.sionna_version, 'compared with']]);
  $('ee-t1').textContent = 'Noise variance of the amplifiers: Sionna, Propagon and the formula';
  const nv = (k, lab) => ({ name: lab, x: [1, 2, 3], y: [o[k].sionna, o[k].propagon, o[k].theory].map(v => v / o[k].theory) });
  lineChart($('ee-c1'), { xLabel: '1 = Sionna, 2 = Propagon, 3 = formula', yLabel: 'relative to the formula', yRange: [0.98, 1.02],
    series: [{ ...nv('edfa_noise_var', 'EDFA'), color: '#338ced', markers: true }, { ...nv('raman_noise_var', 'Raman amplification'), color: '#e76624', markers: true }] });
  $('ee-t2').textContent = 'Fibre run time, ' + o.speed_s.what + ' (s)';
  lineChart($('ee-c2'), { xLabel: '1 = Sionna, 2 = Propagon NumPy, 3 = Propagon engine', yLabel: 'seconds', series: [{ name: 'time', x: [1, 2, 3], y: [o.speed_s.sionna, o.speed_s.numpy, o.speed_s.engine], color: '#338ced', markers: true }] });
  const rows = [
    ['Raised cosine and root raised cosine taps (5 roll-offs, 3 spans, 4 windows)', 'same', e(p.taps) + ' (Sionna samples the times in single precision)'],
    ['Filter ACLR', 'same', 'relative ' + e(p.aclr_rel)], ['Convolution (full, same, valid)', 'same', e(p.convolve)],
    ['Upsampling, downsampling', 'same', e(Math.max(p.upsample, p.downsample))], ['Empirical PSD, ACLR of a signal', 'same', 'relative ' + e(Math.max(p.psd_rel, p.aclr_signal_rel))],
    ['BSC, Z, memoryless channel LLR values', q.bsc.llr_values_sionna.join(', ') + ' / ...', 'identical (' + q.bsc.llr_values_propagon.join(', ') + ' / ...)'],
    ['Flip and erasure rates (BSC 0.07, Z 0.2, BEC 0.3)', [q.bsc.flip_rate_sionna, q.z.flip_rate_sionna, q.bec.erasure_rate_sionna].map(v => v.toFixed(3)).join(', '), [q.bsc.flip_rate_propagon, q.z.flip_rate_propagon, q.bec.erasure_rate_propagon].map(v => v.toFixed(3)).join(', ')],
    ['Fibre, 50 steps (with and without a window)', 'same', 'relative ' + e(Math.max(o.fixed_50, o.window))], ['Fibre, Manakov (two polarisations)', 'same', 'relative ' + e(o.manakov)],
    ['Fibre, adaptive steps', 'same step rule', 'relative ' + o.adaptive.toFixed(3) + ' (the step widths follow the peak sample, which rounding moves)'],
    ['QAM and PAM points with labels', 'same', e(Math.max(c.qam2_points, c.qam4_points, c.qam6_points, c.qam8_points, c.pam1_points, c.pam2_points, c.pam3_points))],
    ['Mapping and demapping of custom points (exact, max-log, with priors)', 'same', e(Math.max(c.custom_demap_exact, c.custom_demap_maxlog, c.custom_demap_prior_exact, c.custom_demap_prior_maxlog))]];
  $('ee-tab').innerHTML = ntTable(['Check', 'Sionna', 'Propagon (difference)'], rows);
  $('ee-note').textContent = 'Both libraries get identical inputs; Sionna LLRs are flipped to ln P0/P1. Sionna has no training routines for constellations or fibre receivers, only trainable points; Propagon adds geometric and probabilistic shaping, channel-free training and learned back-propagation. Run times are on a CPU; there was no GPU.';
}

runner('ee-run', async () => {
  const w = $('ee-what').value;
  if (w === 'learned') return eeLearned();
  if (w === 'dbp') return eeDbp();
  if (w === 'sionna') return eeSionna();
  const r = await linkCall('e2e', { what: w, kind: $('ee-kind').value, span: num('ee-span'), sps: num('ee-sps'), beta: num('ee-beta'),
    window: $('ee-win').value, blocks: num('ee-blocks'), spans: num('ee-spans'), steps: num('ee-steps'), seed: num('ee-seed') });
  if (w === 'pulse') eePulse(r);
  else if (w === 'discrete') eeDiscrete(r);
  else if (w === 'fibre') eeFibre(r);
  else eeConst(r);
});

// --- Link 3.5: waveforms (#mc) and multiple access (#ma) ----------------------------------------
const MC_COL = { 'cp-ofdm': '#9aa3ae', wola: '#ffffff', ufmc: '#fbb315', 'f-ofdm': '#e76624', gfdm: '#b38cff', 'fbmc-hermite': '#338ced', 'fbmc-phydyas': '#00a888' };
const viewSwitch = (pre, live) => {
  const show = () => { const w = $(pre + '-what').value;
    document.querySelectorAll(`[data-${pre}]`).forEach(e => e.style.display = e.dataset[pre].split(' ').includes(w) ? '' : 'none');
    $(pre + '-run').textContent = live(w) ? 'Run' : 'Show'; };
  $(pre + '-what').addEventListener('change', () => { show(); if (!live($(pre + '-what').value)) $(pre + '-run').click(); });
  show();
};
viewSwitch('mc', () => true);
viewSwitch('ma', w => w !== 'companies');

function mcSpectrum(r) {
  const by = Object.fromEntries(r.rows.map(x => [x.id, x]));
  kpi('mc-kpi', [[by['cp-ofdm'].leak + ' dB', 'CP-OFDM, leakage one subcarrier away'], [by['f-ofdm'].leak + ' dB', 'filtered OFDM'], [by['fbmc-phydyas'].leak + ' dB', 'FBMC (PHYDYAS)'],
    [by['fbmc-phydyas'].guard + ' kHz', 'guard band FBMC needs for −45 dB'], ['Link ' + r.version, 'Propagon Link']]);
  $('mc-t1').textContent = 'Power spectral density (0 dB inside the band)';
  lineChart($('mc-c1'), { xLabel: 'Frequency from the centre (subcarriers; the band ends at 12)', yLabel: 'dB', yRange: [-120, 5], directLabels: false,
    series: r.rows.map(x => ({ name: x.name, x: x.f, y: x.psd, color: MC_COL[x.id] })) });
  $('mc-t2').textContent = 'The same, close to the band edge';
  const near = r.rows.map(x => { const k = x.f.map((f, i) => i).filter(i => x.f[i] >= 10 && x.f[i] <= 20); return { name: x.name, x: k.map(i => x.f[i]), y: k.map(i => x.psd[i]), color: MC_COL[x.id] }; });
  lineChart($('mc-c2'), { xLabel: 'Frequency from the centre (subcarriers)', yLabel: 'dB', yRange: [-80, 5], directLabels: false, series: near });
  $('mc-note').textContent = 'CP-OFDM cuts its symbols off abruptly, so its spectrum falls slowly. WOLA rounds the symbol edges, UFMC filters blocks of 12 subcarriers, filtered OFDM the whole band, and FBMC every subcarrier with a pulse four symbols long. FBMC needs no prefix, but an isolated frame loses the tails of that pulse: over 14 symbols that costs 20 %, more than the prefix it saves, so it pays only in long transmissions. GFDM has sharp subcarriers but abrupt block edges, so its spectrum has a floor.';
  $('mc-tab').innerHTML = ntTable(['Waveform', 'Efficiency, long transmission', 'Efficiency, one 14-symbol frame', 'Leakage one subcarrier away', 'Guard band for −45 dB'],
    r.rows.map(x => [x.name, x.eff.toFixed(3), x.burst.toFixed(3), x.leak + ' dB', x.guard == null ? 'not reached' : x.guard + ' kHz']));
}

function mcNeighbour(r) {
  const at = (id, i) => r.rows.find(x => x.id === id).i[i];
  kpi('mc-kpi', [[at('cp-ofdm', 1) + ' dB', 'CP-OFDM, interference over signal, 15 kHz guard'], [at('f-ofdm', 1) + ' dB', 'filtered OFDM'], [at('fbmc-phydyas', 1) + ' dB', 'FBMC (PHYDYAS)'], [r.ms + ' ms', 'run time']]);
  $('mc-t1').textContent = `Interference from a ${r.scs2} kHz neighbour into a 15 kHz user`;
  lineChart($('mc-c1'), { xLabel: 'Guard band (kHz)', yLabel: 'Interference over signal (dB)', yRange: [Math.min(-60, r.power - 70), Math.max(5, r.power)], directLabels: false,
    series: r.rows.map(x => ({ name: x.name, x: r.guard, y: x.i, color: MC_COL[x.id], markers: true })) });
  $('mc-t2').textContent = 'Best SINR a user can get, guard of 15 kHz (no noise)';
  const cap = r.rows.map(x => Math.min(60, -x.i[1]));
  lineChart($('mc-c2'), { xLabel: 'Waveform, in the order of the table', yLabel: 'dB', yRange: [0, 62], directLabels: false, series: r.rows.map((x, i) => ({ name: x.name, x: [i + 1], y: [cap[i]], color: MC_COL[x.id], stems: true })), xRange: [0, 8] });
  $('mc-note').textContent = `Both users send the same waveform; the neighbour's symbols start a third of a symbol later and arrive ${r.power} dB stronger. The value is the exact mean over the user's 24 subcarriers, so the one next to the neighbour suffers more. Two CP-OFDM numerologies are never orthogonal to each other, whatever the guard band; filtering is what lets them share a carrier.`;
  $('mc-tab').innerHTML = ntTable(['Waveform', ...r.guard.map(g => g + ' kHz guard')], r.rows.map(x => [x.name, ...x.i.map(v => v.toFixed(1) + ' dB')]));
}

function mcCoded(r) {
  const ok = x => { const i = x.bler.findIndex(b => b <= 0.1); return i < 0 ? 'never' : r.snr[i] + ' dB'; };
  kpi('mc-kpi', [...r.rows.map(x => [ok(x), `${x.name}: SNR for at most 10 % BLER`]), [r.ms + ' ms', 'run time']]);
  $('mc-t1').textContent = `Block error rate, 64QAM rate 1/2, ${r.frames} frames per point`;
  lineChart($('mc-c1'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yRange: [-0.03, 1.05], directLabels: false, series: r.rows.map(x => ({ name: x.name, x: r.snr, y: x.bler, color: MC_COL[x.id], markers: true })) });
  $('mc-t2').textContent = 'Mean SINR after the receiver';
  lineChart($('mc-c2'), { xLabel: 'SNR (dB)', yLabel: 'SINR (dB)', directLabels: false, series: r.rows.map(x => ({ name: x.name, x: r.snr, y: x.sinr, color: MC_COL[x.id], markers: true })) });
  $('mc-note').textContent = `The neighbour is ${r.power} dB stronger, one 15 kHz subcarrier away, and starts at a random time in every frame, as an uplink user without timing advance would. Its leakage hits the subcarriers at the edge of the band, and once they are lost more SNR does not help. Synchronised and alone, all of them perform alike. A few frames per point show the trend, not a precise error rate.`;
  $('mc-tab').innerHTML = ntTable(['SNR (dB)', ...r.rows.map(x => x.name + ', bit/s/Hz')], r.snr.map((s, i) => [s, ...r.rows.map(x => x.tp[i].toFixed(2))]));
}

function mcSpacing(r) {
  const x = r.rows.map(q => q.scs), b = r.best;
  kpi('mc-kpi', [[b.scs + ' kHz', 'best subcarrier spacing here'], [b.se + ' bit/s/Hz', 'at that spacing, 25 dB SNR'], [r.n_rb, 'resource blocks (NR stops at 275)'], [b.nfft, 'FFT points']]);
  $('mc-t1').textContent = 'What each spacing loses (signal over interference)';
  lineChart($('mc-c1'), { xLabel: 'Subcarrier spacing (kHz)', yLabel: 'dB', xLog: true, yRange: [0, 62], directLabels: false, series: [
    { name: 'phase noise', x, y: r.rows.map(q => q.pn), color: '#e76624', markers: true }, { name: 'delay spread', x, y: r.rows.map(q => q.delay), color: '#338ced', markers: true },
    { name: 'Doppler', x, y: r.rows.map(q => q.doppler), color: '#00a888', markers: true }] });
  $('mc-t2').textContent = 'Spectral efficiency, prefix included';
  lineChart($('mc-c2'), { xLabel: 'Subcarrier spacing (kHz)', yLabel: 'bit/s/Hz', xLog: true, directLabels: false, series: [{ name: 'at 25 dB SNR', x, y: r.rows.map(q => q.se), color: '#338ced', markers: true }] });
  $('mc-note').textContent = 'Narrow subcarriers suffer from Doppler and oscillator phase noise (TR 38.803 example 2 at both ends, common phase error corrected); wide ones have short prefixes, so late paths spill into the next symbol. NR stops at 960 kHz; Propagon runs any spacing, bandwidth and FFT size. Values above 60 dB are drawn at 60. The efficiency is log2(1 + SINR) less the prefix, a guide rather than a throughput.';
  $('mc-tab').innerHTML = ntTable(['Spacing', 'FFT points', 'Phase noise', 'Delay spread', 'Doppler', 'Efficiency'], r.rows.map(q => [q.scs + ' kHz', q.nfft, q.pn + ' dB', q.delay + ' dB', q.doppler + ' dB', q.se + ' bit/s/Hz']));
}

runner('mc-run', async () => {
  const w = $('mc-what').value;
  const r = await linkCall('filtered', { what: w, scs2: num('mc-scs'), power: num('mc-power'), frames: num('mc-frames'), seed: num('mc-seed'),
    fc_ghz: num('mc-fc'), bw_ghz: num('mc-bw'), speed: num('mc-v'), ds: num('mc-ds') });
  ({ spectrum: mcSpectrum, neighbour: mcNeighbour, coded: mcCoded, spacing: mcSpacing })[w](r);
});

let MA = null;
const maData = async () => MA || (MA = await (await fetch('noma.json', { cache: 'no-cache' })).json());

function maUplink(r) {
  const o = r.ours, req = v => v == null ? 'not reached' : v.toFixed(1) + ' dB', floor = 0.5 / (r.slots * r.users);
  kpi('ma-kpi', [[req(o['mmse-ic'].req), 'SNR for 10 % BLER, with cancellation'], [req(o.mmse.req), 'without cancellation'], [`${r.ref.low} to ${r.ref.high} dB`, `the ${r.curves.length} company curves`], [r.ms + ' ms', 'run time']]);
  $('ma-t1').textContent = `${r.users} users of ${r.tbs / 8} bytes on 6 resource blocks`;
  const x0 = r.snr[0], x1 = r.snr[r.snr.length - 1];
  const S = r.curves.map(([s, b], i) => { const k = s.map((_, j) => j).filter(j => s[j] >= x0 && s[j] <= x1 && b[j] > 0); return { name: i ? '' : '3GPP companies', x: k.map(j => s[j]), y: k.map(j => b[j]), color: '#5b6470', hideLegend: i > 0 }; }).filter(s => s.x.length > 1);
  if (S.length) { S[0].name = '3GPP companies'; S[0].hideLegend = false; }
  lineChart($('ma-c1'), { xLabel: 'SNR per receive antenna and user (dB)', yLabel: 'BLER', yLog: true, xRange: [x0, x1], yRange: [Math.max(1e-3, floor), 1], directLabels: false,
    series: [...S, { name: 'Propagon, MMSE with cancellation', ...irPos(r.snr, o['mmse-ic'].bler), color: '#00a888', markers: true }] });
  $('ma-t2').textContent = 'With and without interference cancellation';
  lineChart($('ma-c2'), { xLabel: 'SNR (dB)', yLabel: 'BLER', yLog: true, yRange: [Math.max(1e-3, floor), 1], directLabels: false, series: [
    { name: 'MMSE only', ...irPos(r.snr, o.mmse.bler), color: '#e76624', markers: true }, { name: 'MMSE with cancellation', ...irPos(r.snr, o['mmse-ic'].bler), color: '#00a888', markers: true }] });
  $('ma-note').textContent = `Every user sends its block on all six resource blocks at 700 MHz, two receive antennas, ideal channel estimation. With spreading factor ${r.sf} each symbol is repeated over ${r.sf} subcarrier(s) with the user's own sequence and the code rate is ${r.rate}. The receiver decodes everyone, removes the blocks whose CRC passes and tries the rest again. ${r.slots} slots per point give ${r.slots * r.users} blocks, so expect a few tenths of a dB of scatter; "All 3GPP cases" uses more slots.`;
  $('ma-tab').innerHTML = ntTable(['SNR (dB)', ...r.snr], [['With cancellation', ...o['mmse-ic'].bler.map(v => v.toFixed(3))], ['Without', ...o.mmse.bler.map(v => v.toFixed(3))]]);
}

async function maCompanies() {
  const d = await maData(), best = {};
  d.results.forEach(q => { const k = q.case + '/' + q.users; if (q.required_snr_db != null && (!best[k] || q.required_snr_db < best[k].required_snr_db)) best[k] = q; });
  const B = Object.values(best), y = B.map((_, i) => i + 1), dif = B.map(q => q.required_snr_db - q.companies.median);
  kpi('ma-kpi', [[`${B.filter(q => q.required_snr_db <= q.companies.high).length} of ${B.length}`, 'cases at or below the highest company value'], [`${dif.filter(v => v <= 0).length} of ${B.length}`, 'cases at or below the company median'],
    [dif.reduce((a, b) => a + b, 0) / B.length < 0 ? (dif.reduce((a, b) => a + b, 0) / B.length).toFixed(2) + ' dB' : '+' + (dif.reduce((a, b) => a + b, 0) / B.length).toFixed(2) + ' dB', 'mean difference to the median'], [d.slots, 'slots per point']]);
  const bars = B.map((q, i) => ({ name: i ? '' : 'range of the companies', x: [i + 1, i + 1], y: [q.companies.low, q.companies.high], color: '#5b6470', hideLegend: i > 0 }));
  $('ma-t1').textContent = 'SNR for 10 % block errors, by case';
  lineChart($('ma-c1'), { xLabel: 'Row of the table', yLabel: 'SNR (dB)', xRange: [0.5, B.length + 0.5], directLabels: false, series: [...bars,
    { name: 'company median', x: y, y: B.map(q => q.companies.median), color: '#fbb315', scatter: true }, { name: 'Propagon', x: y, y: B.map(q => q.required_snr_db), color: '#00a888', scatter: true }] });
  $('ma-t2').textContent = 'Propagon minus the company median';
  lineChart($('ma-c2'), { xLabel: 'Row of the table', yLabel: 'dB', xRange: [0.5, B.length + 0.5], directLabels: false, series: [{ name: 'Propagon', x: y, y: dif, color: '#00a888', markers: true }, { name: 'median', x: [0.5, B.length + 0.5], y: [0, 0], color: '#9aa3ae', dash: true }] });
  $('ma-note').textContent = `3GPP TR 38.812 collects block error curves from many companies, each with its own sequences and receiver. Propagon runs one receiver (MMSE with hard cancellation) at spreading factors 1, 2 and 4, and the best is shown. ${d.source}.`;
  $('ma-tab').innerHTML = ntTable(['Row', 'Case', 'Users', 'Best spreading factor', 'Propagon', 'Companies, lowest', 'Median', 'Highest', 'Curves'],
    B.map((q, i) => [i + 1, q.case, q.users, q.sf, q.required_snr_db.toFixed(2) + ' dB', q.companies.low.toFixed(2) + ' dB', q.companies.median.toFixed(2) + ' dB', q.companies.high.toFixed(2) + ' dB', q.n_companies]));
}

function maDownlink(r) {
  kpi('ma-kpi', [[r.point[1] + ' bit/s/Hz', 'near user with NOMA'], [r.oma_near + ' bit/s/Hz', 'near user when the band is split'], [r.point[0] + ' bit/s/Hz', 'far user in both cases'], [Math.round(100 * r.share) + ' %', 'of the power for the far user']]);
  $('ma-t1').textContent = 'Rates two users can have at once';
  lineChart($('ma-c1'), { xLabel: 'Far user (bit/s/Hz)', yLabel: 'Near user (bit/s/Hz)', directLabels: false, series: [{ name: 'NOMA', x: r.noma.far, y: r.noma.near, color: '#00a888' },
    { name: 'band split', x: r.oma.far, y: r.oma.near, color: '#9aa3ae', dash: true }, { name: 'your power split', x: [r.point[0]], y: [r.point[1]], color: '#fbb315', scatter: true }] });
  $('ma-t2').textContent = 'Uncoded bit error rate, QPSK on QPSK (exact)';
  lineChart($('ma-c2'), { xLabel: "Near user's SNR (dB)", yLabel: 'BER', yLog: true, yRange: [1e-5, 1], directLabels: false, series: [{ name: 'near user', ...irPos(r.ber.snr, r.ber.near), color: '#00a888' }, { name: 'far user', ...irPos(r.ber.snr, r.ber.far), color: '#e76624' }] });
  $('ma-note').textContent = 'The far user decodes its signal and treats the other as noise; the near user, who receives everything more strongly, decodes and removes the far signal first. The gain grows with the SNR gap between the users and vanishes when they are equal.';
  $('ma-tab').innerHTML = '';
}

async function maScma(r) {
  const pre = (await maData()).scma;   // union bounds and distances: 16.8 million codeword pairs, computed beforehand
  r.rows.forEach(x => { x.dmin = pre[x.id].dmin; x.bound = $('ma-fad').value === 'awgn' ? pre[x.id].bound : null; });
  const nm = { 'huang-b': 'codebook B', 'huang-c': 'codebook C' }, col = { 'huang-b': '#e76624', 'huang-c': '#338ced' };
  kpi('ma-kpi', [[Math.round(100 * r.load) + ' %', 'load: 6 users on 4 resources'], ...r.rows.map(x => [x.dmin, 'minimum distance, ' + nm[x.id]]), [r.ms + ' ms', 'run time']]);
  $('ma-t1').textContent = 'Bit error rate after message passing';
  const S = []; r.rows.forEach(x => { S.push({ name: nm[x.id], ...irPos(r.eb, x.ber), color: col[x.id], markers: true }); if (x.bound) S.push({ name: nm[x.id] + ', union bound', x: r.eb, y: x.bound, color: col[x.id], dash: true }); });
  lineChart($('ma-c1'), { xLabel: 'Eb/N0 (dB)', yLabel: 'BER', yLog: true, yRange: [Math.max(1e-6, 1 / (r.words * 12)), 1], directLabels: false, series: S });
  $('ma-t2').textContent = 'What one resource receives (codebook C, three users overlapping)';
  lineChart($('ma-c2'), { xLabel: 'In-phase', yLabel: 'Quadrature', directLabels: false, series: [{ name: 'superposed points', x: r.points.x, y: r.points.y, scatter: true, color: '#338ced' }] });
  $('ma-note').textContent = 'Each user sends on two of the four resources only, so three users meet on each resource and the receiver can pass messages between users and resources instead of trying all 4,096 combinations. The codebooks are the two of Huang, Su and Su (2022); their minimum distances and error rates agree with the paper. The union bound limits the errors of a maximum-likelihood receiver and is tight at high SNR; message passing on codebook B ends slightly above it, because the factor graph has loops.';
  $('ma-tab').innerHTML = ntTable(['Eb/N0 (dB)', ...r.eb], r.rows.flatMap(x => [[nm[x.id], ...x.ber.map(v => v.toExponential(1))], ...(x.bound ? [[nm[x.id] + ', bound', ...x.bound.map(v => v.toExponential(1))]] : [])]));
}

function maSplit(r) {
  const col = { rsma: '#00a888', sdma: '#338ced', noma: '#e76624' }, nm = { rsma: 'rate splitting', sdma: 'SDMA', noma: 'NOMA' };
  const mx = s => { const g = r.region[s]; return Math.max(...g.r1.map((v, i) => v + g.r2[i])).toFixed(2); };
  kpi('ma-kpi', [...['rsma', 'sdma', 'noma'].map(s => [mx(s) + ' bit/s/Hz', 'best sum rate, ' + nm[s]]), [r.single, 'one user alone'], [r.ms + ' ms', 'run time']]);
  $('ma-t1').textContent = 'Rate region of the two users at your angle';
  lineChart($('ma-c1'), { xLabel: 'User 1 (bit/s/Hz)', yLabel: 'User 2 (bit/s/Hz)', directLabels: false, series: ['noma', 'sdma', 'rsma'].map(s => ({ name: nm[s], x: r.region[s].r1, y: r.region[s].r2, color: col[s], markers: true })) });
  $('ma-t2').textContent = 'Sum rate against the angle between the users';
  lineChart($('ma-c2'), { xLabel: 'Phase step between the users (degrees)', yLabel: 'bit/s/Hz', directLabels: false, series: [{ name: 'capacity', x: r.ang, y: r.sum.cap, color: '#9aa3ae', dash: true }, ...['noma', 'sdma', 'rsma'].map(s => ({ name: nm[s], x: r.ang, y: r.sum[s], color: col[s], markers: true }))] });
  $('ma-note').textContent = 'Users at similar angles are hard to separate with beams, so SDMA wastes power on nulls. Rate splitting puts part of the data in a common stream that both decode and remove first; when the users are far apart that stream shrinks to nothing and it becomes SDMA. Points are optimised precoders (a good local optimum, since the problem is not convex), and the line between them is time sharing. The angle is the phase step between neighbouring antennas.';
  $('ma-tab').innerHTML = ntTable(['Phase step', 'Rate splitting', 'SDMA', 'NOMA', 'Capacity', 'Power on the common stream'], r.ang.map((a, i) => [a + '°', r.sum.rsma[i], r.sum.sdma[i], r.sum.noma[i], r.sum.cap[i], Math.round(100 * r.common[i]) + ' %']));
}

runner('ma-run', async () => {
  const w = $('ma-what').value;
  if (w === 'companies') return maCompanies();
  const [cs, us] = $('ma-set').value.split(',').map(Number);
  const r = await linkCall('access', { what: w, case: cs, users: us, sf: num('ma-sf'), slots: num('ma-slots'), near: num('ma-near'), far: num('ma-far'), share: num('ma-share'),
    channel: $('ma-fad').value, words: num('ma-words'), deg: num('ma-deg'), snr: num('ma-snr'), ant: num('ma-ant'), seed: num('ma-seed') });
  await ({ uplink: maUplink, downlink: maDownlink, scma: maScma, split: maSplit })[w](r);
});
