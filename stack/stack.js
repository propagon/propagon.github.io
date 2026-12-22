// Network stack page: wires the demo controls to py/stack_demos.py.
const { lineChart } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);
let stackReady = null;
async function stackCall(fn, kwargs) {
  const py = await window.propagonRuntime();
  if (!stackReady) stackReady = py.runPython('import stack_demos; 1');
  py.globals.set('_kw', py.toPy(kwargs));
  return JSON.parse(py.runPython(`import json; json.dumps(stack_demos.${fn}(**_kw))`));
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
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

// ---- follow a packet ----
// header layers take the site's categorical colours in their fixed order; data and padding stay neutral
const LAYER = {
  MAC: ['MAC', '#338ced'], RLC: ['RLC', '#e76624'], PDCP: ['PDCP', '#00a888'], SDAP: ['SDAP', '#d28e05'], IP: ['IP and UDP', '#e24d8b'],
  data: ['Application data', '#c9ced6'], CE: ['Buffer report (MAC)', '#338ced'], pad: ['Padding', '#4a525c'],
};
const LINE = { block: '#c9ced6', lost: '#eb6263', sr: '#9aa3ae', grant: '#9aa3ae' };
function ladder(e) {
  // user on the left, network on the right; an arrow shows who sends
  const W = matchMedia('(max-width:760px)').matches ? 74 : 190, a = 6, b = W - 6, y = 11, rails = `<path d="M${a} 0V22M${b} 0V22" stroke="#3a4048" stroke-width="1"/>`;
  let mark = '';
  if (LINE[e.kind]) {
    const up = e.dir === 'UL', x0 = up ? a : b, x1 = up ? b : a, s = up ? 1 : -1, c = LINE[e.kind], end = e.kind === 'lost' ? W / 2 : x1;
    mark = `<path d="M${x0 + 3 * s} ${y}H${end - (e.kind === 'lost' ? 10 * s : 2 * s)}" stroke="${c}" stroke-width="2" ${e.kind === 'block' || e.kind === 'lost' ? '' : 'stroke-dasharray="3 3"'}/>` +
      (e.kind === 'lost' ? `<path d="M${end - 5} ${y - 5}l10 10m0 -10l-10 10" stroke="${c}" stroke-width="2"/>`
        : `<path d="M${end - 8 * s} ${y - 4}L${end - 1 * s} ${y}L${end - 8 * s} ${y + 4}" fill="none" stroke="${c}" stroke-width="2"/>`);
  } else {
    // something that happens at one end: timers of the receiver and arriving packets at the far end, new packets at the near end
    const far = e.dir === 'UL' ? b : a, near = e.dir === 'UL' ? a : b;
    const at = e.kind === 'packet' || /transmitter|user has data|too old/.test(e.text) ? near : far;
    mark = e.kind === 'timer' ? `<circle cx="${at}" cy="${y}" r="5" fill="#0a0c0f" stroke="#d5dae1" stroke-width="1.5"/><path d="M${at} ${y - 3}V${y}H${at + 2.5}" fill="none" stroke="#d5dae1" stroke-width="1.2"/>`
      : `<circle cx="${at}" cy="${y}" r="4.5" fill="${e.kind === 'packet' ? '#c9ced6' : '#0aac23'}"/>`;
  }
  return `<svg class="lad" viewBox="0 0 ${W} 22" preserveAspectRatio="none" role="img" aria-label="${e.kind}, ${e.dir === 'UL' ? 'user to network' : 'network to user'}">${rails}${mark}</svg>`;
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function block(e, open) {
  const chip = p => `<span class="chip" style="--c:${LAYER[p.layer][1]}" title="${esc(p.text)}"><small>${LAYER[p.layer][0]}</small>${p.n <= 6 ? esc(p.hex) : plural(p.n, 'byte')}</span>`;
  const row = p => `<tr><td style="--c:${LAYER[p.layer][1]};white-space:nowrap"><i></i>${LAYER[p.layer][0]}</td><td style="text-align:right;white-space:nowrap">${plural(p.n, 'byte')}</td><td class="hex">${esc(p.hex)}</td><td>${esc(p.text)}</td></tr>`;
  const name = e.kind === 'lost' ? `<span class="bad">Transport block of ${e.size} bytes, lost</span>` : `Transport block of ${e.size} bytes`;
  return `<details${open ? ' open' : ''}><summary>${name}<div class="chips">${e.parts.map(chip).join('')}</div></summary>
    <table><tbody>${e.parts.map(row).join('')}</tbody></table></details>`;
}
runner('pk-run', async () => {
  const r = await stackCall('journey', { direction: $('pk-dir').value, qi: num('pk-qi'), packets: num('pk-n'), size: num('pk-size'),
    block: num('pk-tb'), lose: num('pk-lose') });
  kpi('pk-kpi', [[`${r.delivered} of ${r.sent}`, 'packets arrive'], [r.last_ms == null ? 'n/a' : r.last_ms + ' ms', 'until the last one'],
    [r.blocks, 'transport blocks, both directions'], [`${(r.bytes / r.user_bytes).toFixed(2)}`, 'bytes sent per byte of the packets'],
    [r.mode === 'AM' ? 'Acknowledged' : 'Unacknowledged', 'mode of the bearer']]);
  const used = [...new Set(r.events.flatMap(e => (e.parts || []).map(p => p.layer)))];
  const legend = '<div class="legend">' + Object.entries(LAYER).filter(([k]) => used.includes(k) && k !== 'CE').map(([, [n, c]]) => `<span><i style="background:${c}"></i>${n}</span>`).join('') + '</div>';
  let last = 0, shown = false;
  const rows = r.events.map(e => {
    const gap = e.t - last > 2.5 ? `<div class="row gap"><span class="t">…</span><span></span><span class="what">${+(e.t - last).toFixed(1)} ms pass</span></div>` : '';
    last = e.t;
    const isBlock = e.kind === 'block' || e.kind === 'lost';
    const open = isBlock && !shown; if (isBlock) shown = true;
    const text = isBlock ? block(e, open) : esc(e.text.startsWith('t-') ? e.text : e.text[0].toUpperCase() + e.text.slice(1));
    return gap + `<div class="row"><span class="t">${e.t} ms</span>${ladder(e)}<div class="what">${text}</div></div>`;
  }).join('');
  $('pk-c1').innerHTML = legend + `<div class="row hd"><span class="t" style="font:inherit">Time</span><span style="display:flex;justify-content:space-between"><span>User</span><span><span class="long">Network</span><span class="short">Net</span></span></span><span>What happens<span class="long"> (open a block to see its bytes)</span></span></div>` + rows;
  $('pk-src').textContent = `Bearer for 5QI ${$('pk-qi').value} by Propagon's rules: RLC ${r.mode === 'AM' ? 'acknowledged' : 'unacknowledged'} mode. A block can leave every millisecond and is decoded one millisecond later; grants cross the radio without loss. Hexadecimal values are the real bytes of the simulated blocks. Propagon ${r.version}, ${r.ms} ms of computing.`;
});

// ---- latency ----
const laSync = () => {
  const ul = $('la-dir').value === 'UL';
  $('la-acc').disabled = !ul;
  if (!ul) $('la-acc').value = 'configured';
};
$('la-dir').addEventListener('change', laSync);
laSync();
runner('la-run', async () => {
  const cap = num('la-cap'), dir = $('la-dir').value, pat = $('la-pat').value;
  const r = await stackCall('latency', { direction: dir, pattern: pat, scs: num('la-scs'), capability: cap, symbols: num('la-sym'),
    p: num('la-p'), access: $('la-acc').value });
  const S = r.simulated;
  const items = [[r.mean_ms.toFixed(2) + ' ms', 'mean, analysis']];
  if (r.tr != null) items.push([r.tr.toFixed(2) + ' ms', '3GPP, TR 37.910']);
  if (S) items.push([S.mean_ms.toFixed(2) + ' ms', 'mean, simulated stack'], [S.p99_ms.toFixed(2) + ' ms', '99 % of the packets']);
  if (r.sr) items.push([(r.sr / S.packets).toFixed(2), 'scheduling requests per packet']);
  kpi('la-kpi', items);
  const top = Math.max(...r.cdf.x, ...(S ? S.cdf.x : [0]), 1.2);
  const c1 = [{ name: 'Analysis', x: r.cdf.x, y: r.cdf.y, color: '#f2f4f7' }];
  if (S) c1.push({ name: 'Simulated', x: S.cdf.x, y: S.cdf.y, color: '#338ced' });
  for (const [ms, n] of [[1, 'URLLC, 1 ms'], [4, 'eMBB, 4 ms']]) if (ms < top) c1.push({ name: n, x: [ms, ms], y: [0, 1], dash: true, color: ms === 1 ? '#e76624' : '#9aa3ae' });
  lineChart($('la-c1'), { xLabel: 'Latency (ms)', yLabel: 'Share of packets', xRange: [0, top], yRange: [0, 1], directLabels: false, series: c1 });
  // the slots of the pattern behind the curve
  const letters = pat === 'FDD' ? 'F' : pat === 'DUDU' ? 'DU' : pat, ymax = Math.max(...r.arrival.y) * 1.08;
  const areas = [];
  [...letters].forEach((ch, i) => { const a = i * r.slot_ms, b = a + r.slot_ms, on = dir === 'UL' ? 'U' : 'D';
    if (ch === on) areas.push({ x: [a, b, b, a], y: [0, 0, ymax, ymax], color: '#338ced', opacity: 0.14, name: areas.length ? '' : dir === 'UL' ? 'Uplink slot' : 'Downlink slot' }); });
  lineChart($('la-c2'), { xLabel: 'Arrival of the packet in the slot pattern (ms)', yLabel: 'Latency (ms)', unit: 'ms', yRange: [0, ymax], areas,
    series: [{ name: 'First transmission succeeds', x: r.arrival.x, y: r.arrival.y, color: '#f2f4f7' }] });
  $('la-src').textContent = (r.tr != null ? 'TR 37.910 V19.0.0 lists this case. ' : 'TR 37.910 does not list this case; the analysis follows its method. ') +
    (S ? `Simulated: ${S.packets} packets` + ($('la-acc').value === 'dynamic' ? ', one scheduling request occasion every 10 slots, while the analysis lets the user ask in any uplink symbol. ' : '. ')
      : 'The simulated stack uses whole slots, so transmissions of 2, 4 or 7 symbols show the analysis alone. ') +
    `The dashed lines are the user plane requirements of ITU-R M.2410. Propagon ${r.version}.`;
});

// ---- deadlines ----
runner('qs-run', async () => {
  const r = await stackCall('deadlines', { users: num('qs-n'), video_mbps: num('qs-vid'), files: num('qs-files'), bler: num('qs-bler'), seed: num('qs-seed') });
  const [a, b] = r.runs, pc = v => v == null ? 'n/a' : v.toFixed(1) + ' %';
  kpi('qs-kpi', [[pc(a.video_in_time), 'video in time, fair scheduler'], [pc(b.video_in_time), 'video in time, QoS-aware scheduler'],
    [a.load.toFixed(0) + ' %', 'of the downlink used'], [(r.ms / 1000).toFixed(1) + ' s', 'run time']]);
  const top = Math.max(12, Math.min(Math.max(...a.cdf.x, ...b.cdf.x), 60));
  lineChart($('qs-c1'), { xLabel: 'Latency (ms)', yLabel: 'Share of video frames', xRange: [0, top], yRange: [0, 1], directLabels: false, series: [
    { name: a.name, x: a.cdf.x, y: a.cdf.y, color: '#e76624' }, { name: b.name, x: b.cdf.x, y: b.cdf.y, color: '#338ced' },
    { name: `Budget, ${r.budget_ms} ms`, x: [r.budget_ms, r.budget_ms], y: [0, 1], dash: true, color: '#9aa3ae' }] });
  const line = (n, f) => `<tr><td style="text-align:left">${n}</td><td>${f(a)}</td><td>${f(b)}</td></tr>`;
  $('qs-tab').innerHTML = `<thead><tr><th></th><th>${a.name}</th><th>${b.name}</th></tr></thead><tbody>` + [
    line('Video frames in time', x => pc(x.video_in_time)), line('99 % of the delivered frames within', x => x.video_p99_ms.toFixed(1) + ' ms'),
    line('Head positions in time', x => pc(x.pose_in_time)),
    line('File downloads', x => x.files_mbps == null ? 'none' : x.files_mbps.toFixed(0) + ' Mbit/s'),
    line('Video packets thrown away as too old', x => x.discarded), line('Scheduling requests', x => x.sr), line('Buffer reports', x => x.bsr),
    line('RLC status reports for files', x => x.status), line('Headers, downlink / uplink', x => `${x.overhead.DL.headers.toFixed(1)} / ${x.overhead.UL.headers.toFixed(1)} %`),
    line('Padding, downlink / uplink', x => `${x.overhead.DL.padding.toFixed(1)} / ${x.overhead.UL.padding.toFixed(1)} %`)].join('') + '</tbody>';
  $('qs-src').textContent = `${r.users} users in one cell for 1 s on the slot pattern DDDSU at 30 kHz; the best user has 3.3 times the rate of the worst. Video uses 5QI 80 (10 ms budget), head positions 5QI 3, files 5QI 9 in acknowledged mode. Headers and padding are shares of the delivered packet bytes. Propagon ${r.version}.`;
});
