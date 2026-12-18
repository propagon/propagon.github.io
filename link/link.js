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

function vaScatter(host, rows) {           // simulated against required SNR, one point per requirement
  host.innerHTML = '';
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
  sv('text', { x: (m.l + W - m.r) / 2, y: H - 10, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = 'Required SNR in TS 38.104 (dB)';
  const yc = (m.t + H - m.b) / 2;
  sv('text', { x: 14, y: yc, transform: `rotate(-90 14 ${yc})`, 'text-anchor': 'middle', class: 'lab' }, svg).textContent = 'SNR Propagon Link needs (dB)';
  const pts = rows.filter(d => d.sim != null).map(d => ({ d, x: X(d.req), y: Y(d.sim) }));
  pts.forEach(p => sv('circle', { cx: p.x, cy: p.y, r: p.d.n_tx > 1 ? 5.5 : 4.5, fill: VA_COL[p.d.channel] || '#cfd6df', 'fill-opacity': p.d.n_tx > 1 ? 0.55 : 0.95,
    stroke: p.d.passed ? '#0a0c0f' : '#ff6b6b', 'stroke-width': p.d.passed ? 1 : 2.5 }, svg));
  const lg = document.createElement('div'); lg.className = 'legend';
  lg.innerHTML = Object.keys(VA_COL).map(c => `<span><i style="background:${VA_COL[c]};height:10px;width:10px;border-radius:50%"></i>${VA_NAME[c]}</span>`).join('') +
    '<span>faint: 2 to 4 layers</span>';
  host.appendChild(lg);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  const near = ev => { const R = svg.getBoundingClientRect(), px = (ev.clientX - R.left) * W / R.width, py = (ev.clientY - R.top) * H / R.height;
    let best = null, bd = 14 * 14; for (const p of pts) { const dd = (p.x - px) ** 2 + (p.y - py) ** 2; if (dd < bd) { bd = dd; best = p; } } return [best, R]; };
  svg.addEventListener('mousemove', ev => {
    const [p, R] = near(ev);
    if (!p) { tip.style.display = 'none'; return; }
    const d = p.d;
    tip.innerHTML = `<b>Table ${d.table}</b><br>${vaSetup(d)}<br>${d.frc}, ${d.bw} MHz, ${d.scs} kHz, type ${d.mapping}<br>` +
      `Required ${d.req} dB · Propagon ${d.sim.toFixed(2)} dB<br>Margin ${sgn(d.margin)} dB · ${d.passed ? 'met' : 'not met'}`;
    tip.style.display = 'block'; tip.style.left = Math.min(ev.clientX - R.left + 14, R.width - 240) + 'px'; tip.style.top = (ev.clientY - R.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => tip.style.display = 'none');
  svg.addEventListener('click', ev => { const [p] = near(ev); if (p && $('va-req').querySelector(`option[value="${vaKey(p.d)}"]`)) $('va-req').value = vaKey(p.d); });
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
