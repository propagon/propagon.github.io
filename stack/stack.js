// Network stack page: wires the demo controls to py/stack_demos.py.
const { lineChart } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);
let stackReady = null, tableReady = null;
// the RRC messages of TS 38.331 (160 KB compressed) load with the first demo that needs them
const WITH_RRC = new Set(['connect', 'sleeping', 'moving', 'streaming', 'carriers', 'two_stations', 'phones', 'follow', 'partner_start']);
async function loadMessages(py) {
  const file = 'propagon/stack/data/rrc_asn1.json', r = await fetch(new URL('../py/' + file, location.href));
  if (!r.ok) throw new Error('could not load the message table');
  py.FS.writeFile('/home/pyodide/' + file, await r.text());
}
async function stackCall(fn, kwargs) {
  const py = await window.propagonRuntime();
  if (WITH_RRC.has(fn) || kwargs.idle) { tableReady = tableReady || loadMessages(py); try { await tableReady; } catch (e) { tableReady = null; throw e; } }
  if (!stackReady) stackReady = py.runPython('import stack_demos; 1');
  py.globals.set('_kw', py.toPy(kwargs));
  return JSON.parse(py.runPython(`import json; json.dumps(stack_demos.${fn}(**_kw))`));
}
let live = null;   // the demo that runs in real time; any other one ends it, both need the processor
function runner(btnId, fn) {
  const b = $(btnId);
  b.addEventListener('click', async () => {
    if (live) live.stop();
    const label = b.textContent; b.textContent = 'Running…'; b.disabled = true;
    try { await new Promise(r => setTimeout(r, 30)); await fn(); }
    catch (e) { console.error(e); document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Error: ' + e.message); }
    finally { b.textContent = label; b.disabled = false; }
  });
}
const kpi = (id, items) => $(id).innerHTML = items.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');
const plural = (n, w) => `${n.toLocaleString('en-US')} ${w}${n === 1 ? '' : 's'}`;

// ---- follow a packet ----
// header layers take the site's categorical colours in their fixed order; data and padding stay neutral
const LAYER = {
  MAC: ['MAC', '#338ced'], RLC: ['RLC', '#e76624'], PDCP: ['PDCP', '#00a888'], SDAP: ['SDAP', '#d28e05'], IP: ['IP and UDP', '#e24d8b'],
  data: ['Application data', '#c9ced6'], CE: ['Buffer report (MAC)', '#338ced'], pad: ['Padding', '#4a525c'],
};
const LINE = { block: '#c9ced6', message: '#c9ced6', lost: '#eb6263', sr: '#9aa3ae', grant: '#9aa3ae', preamble: '#9aa3ae', response: '#9aa3ae' };
const SOLID = new Set(['block', 'message', 'lost']);
function ladder(e) {
  // user on the left, network on the right; an arrow shows who sends
  const W = matchMedia('(max-width:760px)').matches ? 74 : 190, a = 6, b = W - 6, y = 11, rails = `<path d="M${a} 0V22M${b} 0V22" stroke="#3a4048" stroke-width="1"/>`;
  const ends = e.ends || ['user', 'network'];
  let mark = '';
  if (LINE[e.kind]) {
    const up = e.dir === 'UL', x0 = up ? a : b, x1 = up ? b : a, s = up ? 1 : -1, c = LINE[e.kind], end = e.kind === 'lost' ? W / 2 : x1;
    mark = `<path d="M${x0 + 3 * s} ${y}H${end - (e.kind === 'lost' ? 10 * s : 2 * s)}" stroke="${c}" stroke-width="2" ${SOLID.has(e.kind) ? '' : 'stroke-dasharray="3 3"'}/>` +
      (e.kind === 'lost' ? `<path d="M${end - 5} ${y - 5}l10 10m0 -10l-10 10" stroke="${c}" stroke-width="2"/>`
        : `<path d="M${end - 8 * s} ${y - 4}L${end - 1 * s} ${y}L${end - 8 * s} ${y + 4}" fill="none" stroke="${c}" stroke-width="2"/>`);
  } else {
    // something that happens at one end: timers of the receiver and arriving packets at the far end, new packets at the near end
    const far = e.dir === 'UL' ? b : a, near = e.dir === 'UL' ? a : b;
    const at = e.kind === 'phone' ? a : e.kind === 'far' ? b : e.kind === 'packet' || /transmitter|user has data|too old/.test(e.text) ? near : far;
    mark = e.kind === 'phone' || e.kind === 'far' ? `<circle cx="${at}" cy="${y}" r="4.5" fill="#0a0c0f" stroke="${e.bad ? '#eb6263' : '#d5dae1'}" stroke-width="2"/>`
      : e.kind === 'timer' ? `<circle cx="${at}" cy="${y}" r="5" fill="#0a0c0f" stroke="#d5dae1" stroke-width="1.5"/><path d="M${at} ${y - 3}V${y}H${at + 2.5}" fill="none" stroke="#d5dae1" stroke-width="1.2"/>`
      : `<circle cx="${at}" cy="${y}" r="4.5" fill="${e.kind === 'packet' ? '#c9ced6' : '#0aac23'}"/>`;
  }
  return `<svg class="lad" viewBox="0 0 ${W} 22" preserveAspectRatio="none" role="img" aria-label="${e.kind}, ${e.dir === 'UL' ? `${ends[0]} to ${ends[1]}` : `${ends[1]} to ${ends[0]}`}">${rails}${mark}</svg>`;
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

// ---- connection control ----
const HEAD = (time, what, ends = ['Phone', 'Phone', 'Network', 'Net']) => `<div class="row hd"><span class="t" style="font:inherit">${time}</span><span style="display:flex;justify-content:space-between"><span><span class="long">${ends[0]}</span><span class="short">${ends[1]}</span></span><span><span class="long">${ends[2]}</span><span class="short">${ends[3]}</span></span></span><span>What happens<span class="long"> (${what})</span></span></div>`;
function message(e, open) {
  const size = e.size ? ` <span class="sz">${plural(e.size, 'byte')}</span>` : '', note = e.note ? `<span class="nt">${esc(e.note)}</span>` : '';
  if (!e.hex) return `<b>${esc(e.text)}</b>${size}${note}`;
  return `<details${open ? ' open' : ''}><summary><b>${esc(e.text)}</b>${size}${note}</summary><div class="hexs">${esc(e.hex)}</div>${e.tree.length ? `<pre>${esc(e.tree.join('\n'))}</pre>` : ''}</details>`;
}
const row = (t, e, open) => `<div class="row"><span class="t">${t}</span>${ladder(e)}<div class="what">${message(e, open)}</div></div>`;
const pause = text => `<div class="row gap"><span class="t">…</span><span></span><span class="what">${text}</span></div>`;

// ---- connect a phone ----
const PHASE = { 'Random access': '#338ced', 'Connection': '#e76624', 'Core network and security': '#00a888', 'Data bearer and packet': '#d28e05' };
const cnSync = () => { $('cn-pag').disabled = $('cn-dir').value === 'UL'; };
$('cn-dir').addEventListener('change', cnSync);
cnSync();
function phases(host, runs, chosen) {
  const top = Math.max(...runs.map(r => r.busy_ms));
  const used = Object.keys(PHASE).filter(k => runs.some(r => r.phases.some(p => p.name === k)));
  host.innerHTML = '<div class="legend">' + used.map(k => `<span><i style="background:${PHASE[k]};height:10px"></i>${k}</span>`).join('') + '</div>' +
    runs.map(r => `<div class="phz${r.name === chosen ? ' on' : ''}"><span class="n">${r.label}</span><span class="pb" style="width:calc((100% - var(--side))*${(r.busy_ms / top).toFixed(4)})">` +
      r.phases.filter(p => PHASE[p.name] && p.ms > 0).map(p => `<span style="flex:${p.ms} 1 0;background:${PHASE[p.name]}" title="${p.name}: ${p.ms} ms">${p.ms / top > 0.07 ? Math.round(p.ms) : ''}</span>`).join('') +
      `</span><span class="v">${r.busy_ms.toFixed(1)} ms</span></div>`).join('');
}
runner('cn-run', async () => {
  const state = $('cn-state').value, dir = $('cn-dir').value;
  const r = await stackCall('connect', { start: dir, state, pattern: $('cn-pat').value, cycle: num('cn-pag'), lose: num('cn-lose'), seed: num('cn-seed') });
  const wait = r.called_ms, other = r.runs[state === 'idle' ? 'suspended' : 'idle'];
  const items = [[r.busy_ms.toFixed(1) + ' ms', dir === 'DL' ? 'from the call to the packet' : 'until the packet arrives'], [r.messages, 'connection messages'], [r.bytes + ' bytes', 'in these messages'],
    [other.busy_ms.toFixed(1) + ' ms', state === 'idle' ? 'if the phone were only suspended' : 'if the phone were idle']];
  if (dir === 'DL') items.unshift([Math.round(wait).toLocaleString('en-US') + ' ms', 'wait until the phone listens']);
  kpi('cn-kpi', items);
  phases($('cn-c2'), [Object.assign({ name: 'idle', label: 'Idle phone' }, r.runs.idle), Object.assign({ name: 'suspended', label: 'Suspended phone' }, r.runs.suspended)], state);
  const why = { Paging: `the phone sleeps and listens for a call once every ${r.cycle} s`, RRCSetupComplete: 'the phone opens the new channel', RRCResumeComplete: 'the phone brings its bearers back',
    SecurityModeCommand: 'the core network finds out who this is', RRCReconfigurationComplete: 'the phone sets up the bearer' };
  let last = 0, shown = false;
  const rows = r.events.map(e => {
    const d = e.t - last, gap = d > 5 ? pause(`${Math.round(d).toLocaleString('en-US')} ms pass${why[e.text] ? ': ' + why[e.text] : ''}`) : '';
    last = e.t;
    const open = !shown && /Request$/.test(e.text); if (open) shown = true;
    return gap + row(e.t.toFixed(1), Object.assign({}, e, { text: e.kind === 'message' ? e.text : e.text[0].toUpperCase() + e.text.slice(1) }), open);
  }).join('');
  $('cn-c1').innerHTML = HEAD('ms', 'open a message to see its bytes and fields') + rows;
  $('cn-src').textContent = `Every message is encoded as in TS 38.331 and crosses the simulated radio; the times count from the packet's arrival. The network needs 3 ms and the core network 10 ms for an answer, the phone the times that TS 38.331 allows. No block of the data channel is lost here. Propagon ${r.version}, ${r.ms} ms of computing.`;
});

// ---- crowded access ----
runner('ra-run', async () => {
  const bar = $('ra-bar').value;
  const r = await stackCall('crowded', { devices: num('ra-n'), cell: $('ra-net').value, barring: bar, seed: num('ra-seed') });
  const [a, b] = r.runs, pc = v => v.toFixed(1) + ' %';
  const items = [[pc(a.success), 'of the devices get in' + (b ? ' without barring' : '')]];
  if (r.tr != null) items.push([pc(r.tr), '3GPP, TR 37.868']);
  if (b) items.push([pc(b.success), 'get in with barring'], [b.wait_s.toFixed(1) + ' s', 'mean wait at the barrier']);
  items.push([Math.round((b || a).delay_ms) + ' ms', 'mean delay after the first try'], [(b || a).preambles.toFixed(1), 'preambles per device']);
  kpi('ra-kpi', items);
  const s1 = [{ name: 'Awake', x: r.x, y: r.awake, color: '#9aa3ae', dash: true }, { name: b ? 'Connected, no barring' : 'Connected', x: r.x, y: a.through, color: '#e76624' }];
  const s2 = [{ name: b ? 'No barring' : 'Collisions', x: r.mid, y: a.collided, color: '#e76624' }];
  if (b) { s1.push({ name: 'Connected, barring', x: r.x, y: b.through, color: '#338ced' }); s2.push({ name: 'Barring', x: r.mid, y: b.collided, color: '#338ced' }); }
  lineChart($('ra-c1'), { xLabel: 'Time (s)', yLabel: 'Share of the devices (%)', unit: '%', yRange: [0, 100], directLabels: false, series: s1 });
  lineChart($('ra-c2'), { xLabel: 'Time (s)', yLabel: 'Preambles with a collision (%)', unit: '%', yRange: [0, 100], directLabels: false, series: s2 });
  $('ra-src').textContent = `${r.devices.toLocaleString('en-US')} devices wake up within 10 s (Beta(3, 4) as in TR 37.868). The cell offers ${r.preambles} shared preambles ${r.per_second} times per second; a device gives up after 10 tries. ` +
    (b ? `Barring: a device starts with probability ${bar}, else it waits about 4 s and draws again (unified access control, TS 38.331). ` : '') + `Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- sleep against delay ----
const DOES = { sleep: ['Asleep', '#5b6470'], listen: ['Listens to the control channel', '#338ced'], receive: ['Receives data', '#e76624'], send: ['Sends', '#00a888'] };
const dzSync = () => { const off = $('dz-len').value === 'none'; for (const k of ['dz-on', 'dz-start', 'dz-stay']) $(k).disabled = off; };
$('dz-len').addEventListener('change', dzSync);
dzSync();
function timeline(host, r) {
  // packets above, power of the phone below; drawn in real pixels so that the labels stay readable on a phone
  const W = Math.max(320, Math.min(1180, host.clientWidth || 1180)), m = { l: 46, r: 20 }, H = 250, top = 34, base = 206, all = r.timeline.reduce((n, x) => n + x[1], 0);
  const X = v => m.l + v / r.span_ms * (W - m.l - m.r), high = Math.max(300, ...r.timeline.map(x => x[2])), Y = p => base - p / high * (base - 84);
  // at most one column per pixel: the busiest activity and the mean power of its slots
  const cols = Math.min(all, Math.floor(W - m.l - m.r)), flat = r.timeline.flatMap(([k, n, p]) => Array(n).fill([k, p])), rank = ['sleep', 'listen', 'send', 'receive'], out = [];
  for (let c = 0; c < cols; c++) {
    const part = flat.slice(Math.floor(c * all / cols), Math.max(Math.floor((c + 1) * all / cols), Math.floor(c * all / cols) + 1));
    const k = rank[Math.max(...part.map(x => rank.indexOf(x[0])))], p = part.reduce((q, x) => q + x[1], 0) / part.length, q = out[out.length - 1];
    if (q && q[0] === k && Math.abs(q[2] - p) < 0.05) q[1]++; else out.push([k, 1, p]);
  }
  let at = 0, bars = '';
  for (const [k, n, p] of out) { const x = X(at / cols * r.span_ms), w = X((at + n) / cols * r.span_ms) - x; const h = Math.max(base - Y(p), 2); bars += `<rect x="${x.toFixed(1)}" y="${(base - h).toFixed(1)}" width="${Math.max(w, 0.6).toFixed(1)}" height="${h.toFixed(1)}" fill="${DOES[k][1]}"><title>${DOES[k][0]}, power ${p.toFixed(0)}</title></rect>`; at += n; }
  const rows = Math.min(4, Math.max(1, r.packets.length)), step = 9;
  const pk = r.packets.map(([a, b, bad], i) => { const x0 = X(Math.max(a, 0)), x1 = X(Math.min(b == null ? a + r.budget_ms : b, r.span_ms)), y = top + (i % rows) * step, c = bad ? '#eb6263' : '#f2f4f7';
    return `<g><title>${b == null ? 'Thrown away, too old' : (b - a).toFixed(1) + ' ms'}${bad && b != null ? ', too late' : ''}</title><path d="M${x0.toFixed(1)} ${y}H${Math.max(x1, x0 + 1).toFixed(1)}" stroke="${c}" stroke-width="2" ${b == null ? 'stroke-dasharray="3 3"' : ''}/>` +
      (a >= 0 ? `<circle cx="${x0.toFixed(1)}" cy="${y}" r="3.5" fill="#0a0c0f" stroke="${c}" stroke-width="1.6"/>` : '') + (b == null ? `<path d="M${(x1 - 3.5).toFixed(1)} ${y - 3.5}l7 7m0 -7l-7 7" stroke="${c}" stroke-width="1.6"/>` : b <= r.span_ms ? `<circle cx="${x1.toFixed(1)}" cy="${y}" r="3.5" fill="${c}"/>` : '') + '</g>'; }).join('');
  let ticks = ''; const n = W < 600 ? 4 : 8, raw = r.span_ms / n, mag = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 2.5, 5, 10].map(q => q * mag).find(q => q >= raw);
  for (let v = 0; v <= r.span_ms + 1e-6; v += st) ticks += `<path d="M${X(v)} ${base}v5" class="axis"/><text x="${X(v)}" y="${base + 18}" text-anchor="middle" class="tick">${+v.toFixed(1)}</text>`;
  for (const p of [100, 200, 300].filter(q => q <= high)) ticks += `<path d="M${m.l} ${Y(p)}H${W - m.r}" class="grid"/><text x="${m.l - 6}" y="${Y(p) + 4}" text-anchor="end" class="tick">${p}</text>`;
  host.innerHTML = '<div class="legend">' + Object.values(DOES).map(([t, c]) => `<span><i style="background:${c};height:10px"></i>${t}</span>`).join('') +
    '<span><i style="background:#f2f4f7"></i>Packet, from its arrival (ring) to the phone (dot)</span>' + (r.packets.some(x => x[2]) ? '<span><i style="background:#eb6263"></i>Too late</span>' : '') + '</div>' +
    `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="What the phone does over ${r.span_ms} ms, with its power and the packets">${ticks}${bars}${pk}<path d="M${m.l} ${base}H${W - m.r}" class="axis"/><text x="${m.l - 6}" y="${top + 4}" text-anchor="end" class="tick">Data</text><text x="${m.l}" y="${Y(high) - 8}" class="tick">Power of the phone (deep sleep = 1)</text><text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" class="lab">Time (ms)</text></svg>`;
}
runner('dz-run', async () => {
  const r = await stackCall('sleeping', { app: $('dz-app').value, cycle: $('dz-len').value, on: num('dz-on'), start: num('dz-start'), stay: num('dz-stay'), seed: num('dz-seed') });
  const [a, b] = r.runs, pc = v => (v >= 99.95 ? '100' : v.toFixed(1)) + ' %', rest = q => q.share['deep sleep'] + q.share['light sleep'] + q.share['micro sleep'];
  kpi('dz-kpi', r.cycle_ms == null ? [[a.power.toFixed(0), 'mean power (deep sleep = 1)'], [pc(a.in_time), 'of the packets in time'], [a.median_ms.toFixed(1) + ' ms', 'median delay']]
    : [[Math.round(100 * b.power / a.power) + ' %', 'of the power of a phone that is always awake'], [pc(b.in_time), 'of the packets in time'], [`${b.median_ms.toFixed(1)} ms`, `median delay, always awake ${a.median_ms.toFixed(1)} ms`],
      [pc(rest(b)), 'of the time asleep']]);
  timeline($('dz-c1'), r);
  const top = Math.min(Math.max(a.cdf.x[a.cdf.x.length - 1], b.cdf.x[b.cdf.x.length - 1]) * 1.05, r.budget_ms * 3);
  const s = r.cycle_ms == null ? [] : [{ name: 'With sleep', x: b.cdf.x, y: b.cdf.y, color: '#338ced' }], budget = r.budget_ms <= top * 2;
  s.push({ name: 'Always awake', x: a.cdf.x, y: a.cdf.y, color: '#f2f4f7', dash: r.cycle_ms != null });
  if (budget) s.push({ name: `Budget, ${r.budget_ms} ms`, x: [r.budget_ms, r.budget_ms], y: [0, 1], dash: true, color: '#e76624' });
  lineChart($('dz-c2'), { xLabel: 'Delay (ms)', yLabel: 'Share of the packets', xRange: [0, budget ? Math.max(top, r.budget_ms * 1.05) : top], yRange: [0, 1], directLabels: false, series: s });
  const names = { 'deep sleep': 'Deep sleep', 'light sleep': 'Light sleep', 'micro sleep': 'Micro sleep, also in uplink slots', 'PDCCH only': 'Listens to the control channel', 'PDCCH + PDSCH': 'Receives data', uplink: 'Sends' };
  $('dz-tab').innerHTML = '<thead><tr><th style="text-align:left">Share of the time</th><th>Always awake</th><th>With sleep</th></tr></thead><tbody>' +
    Object.entries(names).map(([k, n]) => `<tr><td style="text-align:left">${n}</td><td>${a.share[k].toFixed(1)} %</td><td>${r.cycle_ms == null ? '' : b.share[k].toFixed(1) + ' %'}</td></tr>`).join('') +
    `<tr><td style="text-align:left">Mean power</td><td>${a.power.toFixed(1)}</td><td>${r.cycle_ms == null ? '' : b.power.toFixed(1)}</td></tr></tbody>`;
  const what = { video: '60 frames per second with 30 Mbit/s, 15 ms for every frame', voice: 'voice with pauses, a packet every 20 ms while somebody talks, 100 ms for every packet', chat: 'a message of 1,000 bytes every 2 s on average, 300 ms for each' }[r.app];
  $('dz-src').textContent = `${plural(r.count, 'packet')} to one phone that is connected: ${what}. 10 % of the blocks fail at first. Power in the relative units of TR 38.840 for a 100 MHz carrier below 6 GHz; the sleep that a gap allows is chosen as there. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- handover during a call ----
runner('hv-run', async () => {
  const r = await stackCall('moving', { speed: num('hv-v'), offset: num('hv-off'), ttt: num('hv-ttt'), shadow: num('hv-sf'), dedicated: $('hv-pre').value === 'own', seed: num('hv-seed') });
  const ho = r.moves.filter(m => m.kind === 'handover'), bad = r.moves.filter(m => m.kind !== 'handover'), gaps = r.moves.filter(m => m.ms != null).map(m => m.ms);
  kpi('hv-kpi', [[gaps.length ? Math.max(...gaps).toFixed(0) + ' ms' : 'n/a', gaps.length > 1 ? 'longest time without a link' : 'without a link'], [ho.length, ho.length === 1 ? 'handover' : 'handovers'],
    [bad.length, bad.length === 1 ? 'lost link' : 'lost links'], [`${r.lost} of ${r.total}`, 'voice packets lost'], [r.worst_ms.toFixed(0) + ' ms', 'longest delay of a packet']]);
  const lo = Math.floor(Math.min(...r.a, ...r.b) / 5) * 5, hi = Math.ceil(Math.max(...r.a, ...r.b) / 5) * 5;
  const s = [{ name: 'Cell A', x: r.t, y: r.a, color: '#338ced' }, { name: 'Cell B', x: r.t, y: r.b, color: '#e76624' }];
  ho.forEach((m, i) => s.push({ name: 'Handover', x: [m.left, m.left], y: [lo, hi], dash: true, color: '#c9ced6', hideLegend: i > 0 }));
  bad.forEach((m, i) => s.push({ name: 'Link lost', x: [m.left, m.left], y: [lo, hi], dash: true, color: '#eb6263', hideLegend: i > 0 }));
  lineChart($('hv-c1'), { xLabel: 'Time (s)', yLabel: 'Received power (dBm)', unit: 'dBm', xRange: [0, r.seconds], yRange: [lo, hi], directLabels: false, series: s });
  const P = r.packets, top = Math.max(20, ...P.DL.ms.filter(v => v != null), ...P.UL.ms.filter(v => v != null)) * 1.12;
  const d = [{ name: 'Network to phone', x: P.DL.t, y: P.DL.ms.map(v => v == null ? NaN : v), scatter: true, color: '#00a888' }, { name: 'Phone to network', x: P.UL.t, y: P.UL.ms.map(v => v == null ? NaN : v), scatter: true, color: '#d28e05' }];
  const gone = [...P.DL.lost, ...P.UL.lost].sort((p, q) => p - q);
  if (gone.length) d.push({ name: 'Lost (at the top)', x: gone, y: gone.map(() => top * 0.985), scatter: true, color: '#eb6263' });
  lineChart($('hv-c2'), { xLabel: 'Time at which the packet is sent (s)', yLabel: 'Delay (ms)', unit: 'ms', xRange: r.zoom, yRange: [0, top], directLabels: false, series: d });
  $('hv-list').innerHTML = HEAD('s', 'open a message to see its bytes and fields') + (r.events.length ? r.events.map(e => row(e.t.toFixed(2), Object.assign({}, e, { kind: e.dir == null ? 'phone' : e.lost ? 'lost' : 'message',
    bad: /lost$/.test(e.text), text: e.text + (e.lost ? ', not received' : '') }), false)).join('') : pause('The phone stays in its cell'));
  $('hv-src').textContent = `Two sites 500 m apart, road at 30 m from them, path loss of TR 38.901 UMa without line of sight at 3.5 GHz; every other cell transmits half of the time. A voice packet of 160 bytes goes each way every 20 ms. Event A3 with the settings above; the phone filters what it measures as in TS 38.331. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- open a web page ----
// a figure is drawn in real pixels, so that its labels stay readable on a phone
const width = host => Math.max(300, Math.min(1180, host.clientWidth || 1180));
function ticks(span, n) {
  const raw = span / n, mag = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 2.5, 5, 10].map(q => q * mag).find(q => q >= raw), out = [];
  for (let v = 0; v <= span + 1e-6; v += st) out.push(+v.toFixed(6));
  return out;
}
const many = v => Math.round(v).toLocaleString('en-US');
const STEP = [['Looks up the name', '#338ced', 'wanted', 'found'], ['Opens the connection', '#e76624', 'found', 'open'], ['Agrees on keys', '#00a888', 'open', 'secure'],
  ['Waits for the server', '#d28e05', 'request', 'first'], ['Receives', '#e24d8b', 'first', 'done']];
const QUEUED = ['Waits for a free connection', '#4a525c'], READS = ['The browser reads the page', '#9aa3ae'];
function waterfall(host, r) {
  const n = r.rows.length, W = width(host), h = n > 30 ? 9 : 17, l = W < 600 ? 58 : 74, right = 14, top = 6, H = top + n * h + 44, X = v => l + v / r.load_ms * (W - l - right);
  const queued = r.rows.some(x => x.request - x.wanted > 1 && x.found == null && x.open == null);
  let s = '';
  for (const v of ticks(r.load_ms, W < 600 ? 4 : 9)) s += `<path d="M${X(v)} ${top}V${top + n * h}" class="grid"/><text x="${X(v)}" y="${top + n * h + 17}" text-anchor="middle" class="tick">${many(v)}</text>`;
  r.rows.forEach((x, i) => {
    const y = top + i * h, hh = h > 12 ? 11 : 6, parts = STEP.filter(p => x[p[2]] != null && x[p[3]] != null && x[p[3]] > x[p[2]]);
    const from = x.secure == null && x.found == null ? x.wanted : x.secure;
    if (from != null && x.request - from > 0.5) parts.push([...QUEUED, null, null, from, x.request]);
    if (x.name === 'page' && n > 1) parts.push([...READS, null, null, x.done, Math.min(x.done + r.parsing_ms, r.load_ms)]);
    const tip = `${x.name}, ${many(x.size)} bytes: asked at ${x.request} ms, first byte at ${x.first} ms, complete at ${x.done} ms`;
    s += `<g><title>${tip}</title><rect x="0" y="${y}" width="${W}" height="${h}" fill="transparent"/>` + parts.map(p => { const a = p[4] == null ? x[p[2]] : p[4], b = p[5] == null ? x[p[3]] : p[5];
      return `<rect x="${X(a).toFixed(1)}" y="${y + (h - hh) / 2}" width="${Math.max(X(b) - X(a) - 0.6, 0.8).toFixed(1)}" height="${hh}" fill="${p[1]}"/>`; }).join('') + '</g>';
    if (h > 12 || i % 5 === 0) s += `<text x="${l - 8}" y="${y + h / 2 + 4}" text-anchor="end" class="tick">${x.name === 'page' ? 'Page' : x.name.replace('object', 'File')}</text>`;
  });
  host.innerHTML = '<div class="legend">' + STEP.map(([t, c]) => `<span><i style="background:${c};height:10px"></i>${t}</span>`).join('') + `<span><i style="background:${READS[1]};height:10px"></i>${READS[0]}</span>` + (queued ? `<span><i style="background:${QUEUED[1]};height:10px"></i>${QUEUED[0]}</span>` : '') + '</div>' +
    `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="When every file of the page is asked for and received">${s}<path d="M${l} ${top + n * h}H${W - right}" class="axis"/><text x="${(l + W - right) / 2}" y="${H - 6}" text-anchor="middle" class="lab">Time since the click (ms)</text></svg>`;
}
const compare = (host, rows, unit) => { const top = Math.max(...rows.map(x => x.ms));
  host.innerHTML = rows.map((x, i) => `<div class="cmp${i ? '' : ' on'}"><div class="n"><span>${x.name}</span><span class="v">${many(x.ms)} ${unit}</span></div><div class="b" style="width:${(100 * x.ms / top).toFixed(1)}%"></div></div>`).join(''); };
runner('wb-run', async () => {
  const idle = $('wb-from').value === 'idle', http = num('wb-http');
  const r = await stackCall('webpage', { page: $('wb-page').value, http, km: num('wb-km'), mbps: num('wb-mbps'), idle });
  kpi('wb-kpi', [[many(r.load_ms) + ' ms', 'from the click to the last byte'], [r.mos.toFixed(1), 'score from 1 to 5 (ITU-T G.1030)'], [r.rows.length + ' files', `over ${plural(r.connections, 'connection')}`],
    [many(r.kbytes) + ' kB', `in ${many(r.packets[0])} packets, ${many(r.packets[1])} go back`]]);
  waterfall($('wb-c1'), r);
  lineChart($('wb-c2'), { xLabel: 'Time since the click (ms)', yLabel: 'Received (kB)', unit: 'kB', xRange: [0, r.load_ms], yRange: [0, r.kbytes * 1.04], series: [{ name: 'Received', x: r.kb.t, y: r.kb.y, color: '#338ced' }] });
  compare($('wb-c3'), r.others, 'ms');
  $('wb-src').textContent = `Every bar is made of real packets: DNS, TCP with CUBIC, TLS 1.3 records and ${http === 2 ? 'HTTP/2 over one connection' : 'HTTP/1.1 over up to six connections'}, through the 5G protocols of a TDD cell (30 kHz, DDDSU) where one block in ten is sent again. The browser needs ${r.parsing_ms} ms to read the page before it asks for the files in it. The certificate (3,000 bytes) and the requests (400 bytes) are assumptions. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- share a cell with a download ----
const bbSync = () => { if ($('bb-cc').value === 'l4s') $('bb-queue').value = 'l4s'; };
$('bb-cc').addEventListener('change', bbSync);
runner('bb-run', async () => {
  const who = $('bb-app').value, r = await stackCall('sharing', { beside: who, control: $('bb-cc').value, queue: $('bb-queue').value, bearer: $('bb-own').value, mbps: num('bb-mbps'), km: num('bb-km'), seed: num('bb-seed') });
  const [a, b] = r.quality, call = who === 'call', name = call ? 'call' : 'game';
  kpi('bb-kpi', [[`${a.mos.toFixed(1)} → ${b.mos.toFixed(1)}`, `score of the ${name}, alone and with the download`], [`${many(a.ms)} → ${many(b.ms)} ms`, call ? 'from mouth to ear' : 'round trip, from the key to the picture'],
    [b.bad.toFixed(1) + ' %', call ? 'of the speech lost or too late' : 'of the pictures not shown'], [r.mbps.toFixed(1) + ' Mbit/s', 'speed of the download']]);
  const seen = r.delay.filter(v => v != null), top = Math.max(60, ...seen, ...(r.play || []).filter(v => v != null)) * 1.08, pick = f => r.delay.map((v, i) => f(i) ? v : NaN);
  const s = [{ name: call ? 'Packets of the call' : 'Pictures of the game', x: r.sent, y: pick(i => !r.late[i]), scatter: true, color: '#338ced' }];
  if (r.late.some(Boolean)) s.push({ name: (call ? 'Too late to be heard' : 'Too late to be shown') + (r.late.some((v, i) => v && r.delay[i] == null) ? ', or lost (at the top)' : ''), x: r.sent,
    y: r.delay.map((v, i) => r.late[i] ? (v == null ? top * 0.985 : v) : NaN), scatter: true, color: '#eb6263' });
  if (r.play) s.push({ name: 'The phone plays it', x: r.sent, y: r.play.map(v => v == null ? NaN : v), color: '#f2f4f7' });
  s.push({ name: 'The download starts', x: [r.begin, r.begin], y: [0, top], dash: true, color: '#9aa3ae' });
  lineChart($('bb-c1'), { xLabel: 'Time at which the server sends (s)', yLabel: 'Delay to the phone (ms)', unit: 'ms', xRange: [0, r.seconds], yRange: [0, top], directLabels: false, series: s });
  const fl = r.flight.y.map(v => v == null ? NaN : v), most = Math.max(r.pipe * 1.5, ...fl.filter(isFinite)) * 1.08;
  lineChart($('bb-c2'), { xLabel: 'Time (s)', yLabel: 'Data of the download on the way (kB)', unit: 'kB', xRange: [r.begin, r.seconds], yRange: [0, most], directLabels: false,
    series: [{ name: 'Sent and not yet acknowledged', x: r.flight.t, y: fl, color: '#e76624' }, { name: `Fits on the way without a queue, ${many(r.pipe)} kB`, x: [r.begin, r.seconds], y: [r.pipe, r.pipe], dash: true, color: '#9aa3ae' }] });
  $('bb-src').textContent = (call ? 'A call with the EVS codec at super-wideband quality; the phone keeps a playout buffer that adapts to the delays. ' : `A game with ${(0.3 * num('bb-mbps')).toFixed(0)} Mbit/s and 60 pictures per second; the score follows ITU-T G.1072. `) +
    `The way to the server takes ${num('bb-km') ? 'as long as over a distance of ' + many(num('bb-km')) + ' km' : 'no longer than the core network'}. ${plural(r.again, 'packet')} of the download sent again. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- a video through a dead spot ----
const SHADE = ['#2b5c94', '#3a7cc7', '#5b9fe8', '#93c2f3', '#cfe4fb'];   // one hue, brighter with the bit rate
function film(host, r) {
  const W = width(host), l = W < 600 ? 44 : 58, right = 14, X = v => l + v / r.seconds * (W - l - right), lab = (y, t) => `<text x="0" y="${y}" class="tick" style="fill:#c9ced6">${t}</text>`;
  const curve = (ys, xs, lo, hi, y0, y1) => ys.map((v, i) => `${X(xs[i]).toFixed(1)},${(y1 - (v - lo) / (hi - lo) * (y1 - y0)).toFixed(1)}`).join(' ');
  const lo = Math.min(...r.level.y) - 5, hi = Math.max(...r.level.y) + 5, most = Math.max(...r.store.y, 8) * 1.05, rate = q => `${r.ladder[q]} Mbit/s`;
  let s = lab(12, 'Received power (dBm)'), y;
  for (const v of [-90, -110, -130]) if (v > lo && v < hi) { y = 86 - (v - lo) / (hi - lo) * 62; s += `<path d="M${l} ${y}H${W - right}" class="grid"/><text x="${l - 6}" y="${y + 4}" text-anchor="end" class="tick">${v}</text>`; }
  s += `<polyline points="${curve(r.level.y, r.level.t, lo, hi, 24, 86)}" fill="none" stroke="#f2f4f7" stroke-width="2"/>`;
  s += lab(116, 'Arrives');
  s += r.loads.map(([a, b, q, v]) => `<rect x="${X(a).toFixed(1)}" y="124" width="${Math.max(X(Math.min(b, r.seconds)) - X(a), 1.5).toFixed(1)}" height="12" fill="${SHADE[q]}"><title>${rate(q)}, asked at ${a} s, there at ${b} s, ${v} Mbit/s on the way</title></rect>`).join('');
  s += lab(162, 'On the screen');
  const bars = []; for (const [a, b, q] of r.shown) { const p = bars[bars.length - 1]; if (p && p[2] === q && a - p[1] < 0.02) p[1] = b; else bars.push([a, b, q]); }
  s += bars.map(([a, b, q]) => { const w = X(b) - X(a) - 1, text = w > 74 ? rate(q) : w > 24 ? r.ladder[q] : ''; return `<g><rect x="${X(a).toFixed(1)}" y="170" width="${Math.max(w, 1).toFixed(1)}" height="30" fill="${SHADE[q]}"><title>${rate(q)}, ${a} to ${b} s</title></rect>` +
    `<text x="${(X(a) + w / 2).toFixed(1)}" y="189" text-anchor="middle" style="font:13px Barlow,sans-serif;fill:${q < 2 ? '#fff' : '#0a0c0f'}">${text}</text></g>`; }).join('');
  s += r.stalls.map(([a, b]) => { const w = X(Math.min(b, r.seconds)) - X(a); return `<g><rect x="${X(a).toFixed(1)}" y="170" width="${w.toFixed(1)}" height="30" fill="none" stroke="#eb6263" stroke-width="2"><title>The picture stands still from ${a} to ${b} s</title></rect>` + (w > 84 ? `<text x="${X(a) + w / 2}" y="189" text-anchor="middle" style="font:13px Barlow,sans-serif;fill:#fff">Stands still</text>` : '') + '</g>'; }).join('');
  s += lab(226, 'Video in store (s)');
  for (const v of ticks(most, 3)) if (v < most) { y = 300 - v / most * 64; s += `<path d="M${l} ${y}H${W - right}" class="grid"/><text x="${l - 6}" y="${y + 4}" text-anchor="end" class="tick">${v}</text>`; }
  s += `<polygon points="${X(0)},300 ${curve(r.store.y, r.store.t, 0, most, 236, 300)} ${X(r.seconds)},300" fill="#00a888" fill-opacity="0.25"/><polyline points="${curve(r.store.y, r.store.t, 0, most, 236, 300)}" fill="none" stroke="#00a888" stroke-width="2"/>`;
  for (const v of ticks(r.seconds, W < 600 ? 4 : 9)) s += `<path d="M${X(v)} 300v5" class="axis"/><text x="${X(v)}" y="318" text-anchor="middle" class="tick">${v}</text>`;
  const used = [...new Set(r.loads.map(x => x[2]))].sort();
  host.innerHTML = '<div class="legend">' + used.map(q => `<span><i style="background:${SHADE[q]};height:10px"></i>${rate(q)}</span>`).join('') + '</div>' +
    `<svg class="chart" viewBox="0 0 ${W} 340" role="img" aria-label="Received power, loaded and shown video and the store of the phone over ${r.seconds} s">${s}<path d="M${l} 300H${W - right}" class="axis"/><text x="${(l + W - right) / 2}" y="336" text-anchor="middle" class="lab">Time (s)</text></svg>`;
}
runner('vd-run', async () => {
  const r = await stackCall('streaming', { dip: num('vd-dip'), lasts: num('vd-len'), ahead: num('vd-ahead'), segment: num('vd-seg'), seed: num('vd-seed') });
  kpi('vd-kpi', [[r.stalled ? r.stalled.toFixed(1) + ' s' : 'Never', r.stalled ? `the picture stands still, ${r.stalls.length === 1 ? 'once' : r.stalls.length + ' times'}` : 'stands the picture still'], [r.rate.toFixed(1) + ' Mbit/s', 'mean bit rate of the video'],
    [r.switches, r.switches === 1 ? 'change of the quality' : 'changes of the quality'], [r.startup == null ? 'n/a' : r.startup.toFixed(2) + ' s', 'until the video starts']]);
  film($('vd-c1'), r);
  $('vd-src').textContent = `One cell with 10 MHz at 800 MHz, ${r.level.y[0].toFixed(0)} dBm in the open. The video comes in pieces of ${num('vd-seg')} s with ${r.ladder.join(', ')} Mbit/s; the phone picks the next piece from the speed of the last ones and stops loading when its store is full. ` +
    (r.moves ? 'The phone lost its link in the dead spot and found back to the cell by itself. ' : '') + `Everything runs over TCP with CUBIC, TLS and HTTP/2. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- write an xApp ----
const PRESET = {
  delay: `from propagon.oran import Label, XApp
from propagon.stack import RrmPolicyRatio, Slice

GLASSES = Slice(2, 1)
DELAY = "DRB.RlcSduDelayDl"            # in units of 0.1 ms

class KeepDelay(XApp):
    def on_node(self, node):           # the base station has connected
        self.share = 0
        self.measure({DELAY: [Label(slice=GLASSES)]}, every=0.1,
                     cell=node.cells[0].pci)

    def on_report(self, report):       # its measurements, every 100 ms
        delay = report.get(DELAY, slice=GLASSES)
        if delay is None:
            return
        if delay > 100:                # more than 10 ms: 10 points more
            self.share = min(self.share + 10, 100)
        else:                          # short enough: 1 point less
            self.share = max(self.share - 1, 0)
        self.set_shares(report.cell, {
            GLASSES: RrmPolicyRatio(minimum=self.share)})
        print(f"{self.now:.2f} s: {delay / 10:.0f} ms, share {self.share} %")
`,
  fixed: `from propagon.oran import XApp
from propagon.stack import RrmPolicyRatio, Slice

GLASSES = Slice(2, 1)

class FixedShare(XApp):
    def on_node(self, node):           # one order: is half enough?
        self.set_shares(node.cells[0].pci, {
            GLASSES: RrmPolicyRatio(minimum=50)})

    def on_outcome(self, order):       # the answer of the base station
        print(f"{self.now:.3f} s: {order.kind}, {order.outcome}")
`,
  ready: `from propagon.oran import SliceAssurance
from propagon.stack import Slice

GLASSES = Slice(2, 1)

# promise the glasses 17 Mbit/s and look after it every 100 ms
xapps = [SliceAssurance({GLASSES: 17e6}, every=0.1)]
`,
  look: `from propagon.oran import Label, XApp
from propagon.stack import Slice

WHO = {"glasses": Slice(2, 1), "downloads": Slice(1, 1)}
WHAT = {"DRB.UEThpDl": "kbit/s per phone",
        "DRB.RlcSduDelayDl": "x 0.1 ms in the queue",
        "RRU.PrbUsedDl": "of 64 resource blocks"}

class Look(XApp):
    def on_node(self, node):
        self.measure({name: [Label(slice=s) for s in WHO.values()]
                      for name in WHAT}, every=1.0,
                     cell=node.cells[0].pci)

    def on_report(self, report):
        print(f"--- {self.now:.2f} s")
        for name, unit in WHAT.items():
            for who, s in WHO.items():
                value = report.get(name, slice=s) or 0
                print(f"{name} {who}: {value:.0f} {unit}")
`,
};
const drafts = {};
let preset = 'delay';
$('xa-code').value = PRESET.delay;
$('xa-pre').value = 'delay';
$('xa-pre').addEventListener('change', () => { drafts[preset] = $('xa-code').value; preset = $('xa-pre').value; $('xa-code').value = drafts[preset] || PRESET[preset]; });
$('xa-code').addEventListener('keydown', ev => {
  // a new line begins where the last one did, four spaces further in after a colon
  if (ev.key !== 'Enter' || ev.isComposing) return;
  const c = ev.target, at = c.selectionStart, line = c.value.slice(c.value.lastIndexOf('\n', at - 1) + 1, at);
  const text = '\n' + line.match(/^ */)[0] + (/:\s*(#.*)?$/.test(line) ? '    ' : '');
  ev.preventDefault();
  if (!document.execCommand('insertText', false, text)) c.setRangeText(text, at, c.selectionEnd, 'end');
});
const E2_ENDS = ['Station', 'Stn', 'Controller', 'Ctrl'];
runner('xa-run', async () => {
  const code = $('xa-code').value;
  const r = await stackCall('xapp', { code, downloads: num('xa-files'), mbps: num('xa-mbps'), delay_ms: num('xa-delay') });
  $('xa-err').hidden = !r.error;
  $('xa-says').hidden = !r.said;
  $('xa-out').textContent = r.said;
  if (r.error) {
    // what an earlier run has shown does not belong to this code
    for (const k of ['kpi', 'c1', 'c2', 'list', 'src']) $('xa-' + k).innerHTML = '';
    const line = r.line ? code.split('\n')[r.line - 1] : '';
    $('xa-err').innerHTML = (r.line ? `Line ${r.line}: ` : '') + esc(r.error) + (line ? `<code>${esc(line.trim())}</code>` : '');
    return;
  }
  const [a, b] = r.runs, ms = v => v == null ? 'n/a' : v < 10 ? v.toFixed(1) : v.toFixed(0), items = [[`${a.complete} → ${b.complete} %`, 'of the pictures arrive, without and with your xApp'], [`${ms(a.p50_ms)} → ${ms(b.p50_ms)} ms`, 'typical delay']];
  if (num('xa-files')) items.push([`${a.downloads.toFixed(1)} → ${b.downloads.toFixed(1)} Mbit/s`, 'all downloads together']);
  kpi('xa-kpi', [...items, [plural(r.traffic[0], 'message'), `of E2, ${many(r.traffic[1] / 1000)} kB`]]);
  const top = 172, dots = (x, high) => x.delay.map(v => v == null ? high : v);
  lineChart($('xa-c1'), { xLabel: 'Time at which the server sends the picture (s)', yLabel: 'Delay (ms)', unit: 'ms', xRange: [0, r.seconds], yRange: [0, top], directLabels: false, refs: [{ y: 150, name: 'Too old' }],
    series: [{ name: 'Without an xApp', x: a.t, y: dots(a, 168), raw: a.delay.map(v => v == null ? NaN : v), scatter: true, color: '#e76624' }, { name: 'With your xApp', x: b.t, y: dots(b, 160), raw: b.delay.map(v => v == null ? NaN : v), scatter: true, color: '#338ced' }] });
  // an order holds until the next one
  const steps = k => { const x = [0], y = [k === 1 ? 0 : 100]; for (const s of r.shares) { x.push(s[0], s[0]); y.push(y[y.length - 1], s[k]); } x.push(r.seconds); y.push(y[y.length - 1]); return { x, y }; };
  const s = [{ name: 'Used without an xApp', x: a.used.t, y: a.used.y, color: '#e76624' }, { name: 'Used with your xApp', x: b.used.t, y: b.used.y, color: '#338ced' }];
  if (r.shares.length) s.push(Object.assign({ name: 'Reserved by your xApp', dash: true, color: '#f2f4f7' }, steps(1)));
  if (r.shares.some(x => x[2] < 100)) s.push(Object.assign({ name: 'Limit set by your xApp', dash: true, color: '#9aa3ae' }, steps(2)));
  lineChart($('xa-c2'), { xLabel: 'Time (s)', yLabel: 'Share of the cell (%)', unit: '%', xRange: [0, r.seconds], yRange: [0, 100], directLabels: false, series: s });
  let last = 0;
  $('xa-list').innerHTML = HEAD('ms', 'open a message to see its bytes and fields', E2_ENDS) + r.messages.map((e, i) => {
    const gap = e.t - last > 20 ? pause(`${Math.round(e.t - last)} ms pass`) : ''; last = e.t;
    return gap + row(e.t.toFixed(1), Object.assign({ ends: ['base station', 'controller'] }, e), i === 2);
  }).join('') + (r.traffic[0] > r.messages.length ? pause(`${plural(r.traffic[0] - r.messages.length, 'more message')} until the end`) : '');
  const [n, done] = r.orders, left = n - done;
  $('xa-src').textContent = `A cell for about 26 Mbit/s. The pictures come 60 times per second and are thrown away after 150 ms in the queue (5QI 2). The messages are those of O-RAN's E2 interface: E2AP and the measurement model KPM as in the standard, orders in Propagon's own control model. ` +
    (n ? `${plural(n, 'order')}, ${left ? `${done} of them done${r.refused ? ` (${r.refused})` : ''}` : 'all done'}. ` : 'No orders. ') + `Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- promises to three customers ----
runner('pr-run', async () => {
  const event = $('pr-event').value, rule = $('pr-rule').value, C = ['#338ced', '#e76624', '#00a888'];
  const r = await stackCall('promises', { first: num('pr-a'), second: num('pr-b'), third: num('pr-c'), rule, every: num('pr-every'), event });
  const [a, b] = r.rows, count = x => `${x.kept.filter(Boolean).length} of ${x.kept.filter(v => v != null).length}`, items = [[count(a), 'promises kept at first'], [a.missing.toFixed(1) + ' Mbit/s', 'missing']];
  if (event !== 'none') items.push([count(b), 'kept ' + (event === 'wall' ? 'with the wall' : 'after customer 1 has gone')], [b.missing.toFixed(1) + ' Mbit/s', 'missing then']);
  if (rule !== 'none') items.push([plural(r.orders, 'order'), 'by the xApp']);
  kpi('pr-kpi', items);
  const top = Math.max(...r.promise, ...r.rate.flat(), 10) * 1.08, mark = high => event === 'none' ? [] : [{ name: event === 'wall' ? 'Customer 1 behind the wall' : 'Customer 1 stops', x: [r.half, r.half], y: [0, high], dash: true, color: '#c9ced6' }];
  const line = y => y.map((v, u) => ({ name: `Customer ${u + 1}`, x: r.t, y: v, color: C[u] }));
  lineChart($('pr-c1'), { xLabel: 'Time (s)', yLabel: 'Speed (Mbit/s)', unit: 'Mbit/s', xRange: [0, r.seconds], yRange: [0, top], directLabels: false,
    series: [...line(r.rate), ...r.promise.map((p, u) => ({ name: `Promised to customer ${u + 1}`, x: [0, r.seconds], y: [p, p], dash: true, color: C[u], hideLegend: true })).filter(s => s.y[0] > 0), ...mark(top)] });
  lineChart($('pr-c2'), { xLabel: 'Time (s)', yLabel: 'Share of the cell (%)', unit: '%', xRange: [0, r.seconds], yRange: [0, 100], directLabels: false, series: [...line(r.used), ...mark(100)] });
  const cell = (x, u) => `<td>${x.got[u].toFixed(1)} <span style="display:inline-block;min-width:6ch;text-align:left;color:${x.kept[u] === false ? '#f2f4f7' : 'var(--mute)'}">${x.kept[u] == null ? 'free' : x.kept[u] ? 'kept' : 'missed'}</span></td>`;
  const sum = x => `<td>${x.sum.toFixed(1)} <span style="display:inline-block;min-width:6ch"></span></td>`, when = t => `<th>${t} <span style="display:inline-block;min-width:6ch"></span></th>`;
  $('pr-tab').innerHTML = `<thead><tr><th style="text-align:left">Promised (Mbit/s)</th>${when('At first')}${event === 'none' ? '' : when(event === 'wall' ? 'With the wall' : 'After 3 s')}</tr></thead><tbody>` +
    r.promise.map((p, u) => `<tr><td style="text-align:left;white-space:nowrap">Customer ${u + 1}: ${p}</td>${cell(a, u)}${event === 'none' ? '' : cell(b, u)}</tr>`).join('') +
    `<tr><td style="text-align:left;white-space:nowrap">Together: ${r.promise.reduce((x, y) => x + y, 0)}</td>${sum(a)}${event === 'none' ? '' : sum(b)}</tr></tbody>`;
  $('pr-src').textContent = `Every customer downloads as fast as the network allows. A resource block carries a little more for customer 1 than for customer 3${event === 'wall' ? ', and half as much for customer 1 behind the wall' : ''}. ` +
    ({ soft: 'The rule gives resources first to the customer for whom a block carries most. ', strict: 'The rule gives up the promise that costs most and shares out what is left. ', none: 'Without an xApp everybody gets the same share. ' })[rule] +
    `Kept means at least 95 % of the promise. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- cells that sleep ----
function night(host, r) {
  const W = width(host), l = W < 600 ? 44 : 58, right = 14, X = v => l + v / r.seconds * (W - l - right), run = r.runs[1], step = r.t[1] - r.t[0], bottom = 24 + 3 * 82 + 118;
  const lab = (y, t) => `<text x="0" y="${y}" class="tick" style="fill:#c9ced6">${t}</text>`, gap = w => w - Math.min(2, 0.15 * w);
  let s = '';
  for (let c = 0; c < 3; c++) {
    const y0 = 24 + c * 82, base = y0 + 60, Y = v => base - v / 100 * 48;
    s += lab(y0, `Cell ${c + 1}, load (%)`);
    for (const v of [0, 50, 100]) s += `<path d="M${l} ${Y(v)}H${W - right}" class="${v ? 'grid' : 'axis'}"/><text x="${l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${v}</text>`;
    run.blocks[c].forEach((v, k) => { if (v > 0) s += `<rect x="${X(k * step).toFixed(1)}" y="${Y(v).toFixed(1)}" width="${(gap(X(step) - X(0))).toFixed(1)}" height="${(base - Y(v)).toFixed(1)}" fill="#338ced"><title>Cell ${c + 1} at ${r.t[k].toFixed(1)} s: ${v.toFixed(0)} %</title></rect>`; });
    for (let k = 0, from = null; k <= r.t.length; k++) {
      const off = k < r.t.length && !run.on[c][k];
      if (off && from == null) from = k;
      if (!off && from != null) { const x = X(from * step), w = X(k * step) - x; from = null;
        s += `<rect x="${x.toFixed(1)}" y="${y0 + 12}" width="${w.toFixed(1)}" height="48" fill="#1b2027"/>` + (w > 46 ? `<text x="${(x + 6).toFixed(1)}" y="${y0 + 40}" class="tick" style="fill:#c9ced6">Asleep</text>` : ''); }
    }
  }
  const y0 = 24 + 3 * 82, base = bottom, most = Math.max(...r.runs.flatMap(x => x.power)) * 1.08, Y = v => base - v / most * 100;
  s += lab(y0, 'Power (relative units)');
  for (const v of ticks(most, 4)) if (v < most) s += `<path d="M${l} ${Y(v)}H${W - right}" class="${v ? 'grid' : 'axis'}"/><text x="${l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${v}</text>`;
  const line = (p, more) => `<polyline points="${p.map((v, k) => `${X(r.t[k]).toFixed(1)},${Y(v).toFixed(1)}`).join(' ')}" fill="none" stroke-width="2" ${more}/>`;
  s += line(r.runs[0].power, 'stroke="#9aa3ae" stroke-dasharray="6 4"') + line(run.power, 'stroke="#00a888"');
  s += `<path d="M${X(r.rush)} 10V${bottom}" stroke="#c9ced6" stroke-width="1.5" stroke-dasharray="3 4"/><text x="${X(r.rush) + 6}" y="12" class="tick" style="fill:#c9ced6">The others join</text>`;
  for (const v of ticks(r.seconds, W < 600 ? 5 : 10)) s += `<path d="M${X(v)} ${bottom}v5" class="axis"/><text x="${X(v)}" y="${bottom + 18}" text-anchor="middle" class="tick">${v}</text>`;
  host.innerHTML = '<div class="legend"><span><i style="background:#338ced;height:10px"></i>Used resource blocks</span><span><i style="background:#00a888"></i>Power with the xApps</span><span><i style="background:repeating-linear-gradient(90deg,#9aa3ae 0 5px,transparent 5px 8px)"></i>Power with all cells on</span></div>' +
    `<svg class="chart" viewBox="0 0 ${W} ${bottom + 40}" role="img" aria-label="Load of three cells and power of the base station over ${r.seconds} s">${s}<text x="${(l + W - right) / 2}" y="${bottom + 36}" text-anchor="middle" class="lab">Time (s)</text></svg>`;
}
runner('es-run', async () => {
  const r = await stackCall('carriers', { few: num('es-few'), more: num('es-more'), xapps: $('es-apps').value, sleep_below: num('es-low'), wake_above: num('es-high') });
  const [a, b] = r.runs, asleep = b.on.flat().filter(v => !v).length * (r.t[1] - r.t[0]), items = [[r.saved.toFixed(1) + ' %', 'less energy'], [asleep.toFixed(1) + ' s', 'of sleep, all cells together']];
  if (b.late != null) items.push([`${a.late.toFixed(1)} → ${b.late.toFixed(1)} %`, 'of the pictures too late, all cells on and with the xApps']);
  kpi('es-kpi', [...items, [plural(r.events.length, 'order'), 'by the xApps']]);
  night($('es-c1'), r);
  $('es-tab').innerHTML = '<thead><tr><th style="text-align:right;width:52px">s</th><th style="text-align:left">Order</th></tr></thead><tbody>' + (r.events.length ? r.events.map(e => `<tr><td>${e.t.toFixed(1)}</td><td style="text-align:left">${esc(e.text)}</td></tr>`).join('') : '<tr><td></td><td style="text-align:left">Nothing: no cell was quiet enough</td></tr>') + '</tbody>';
  $('es-src').textContent = `Three cells of 24 resource blocks at 3.50, 3.55 and 3.60 GHz; every call is a video of 1.5 Mbit/s with 30 pictures per second, and a picture is too late after 100 ms. Power in the relative units of TR 38.864. The xApps decide twice per second and wait for one second before a cell sleeps; in a real network it would be minutes. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- two base stations at once ----
const span = (from, to, top, name) => ({ x: [from, to, to, from], y: [top[0], top[0], top[1], top[1]], color: '#9aa3ae', opacity: 0.22, name });
const upright = (at, top, name, color = '#c9ced6') => ({ name, x: [at, at], y: top, dash: true, color });
function story(id, events, time, ends, quiet = 100) {
  // what was said, with the pauses; times in ms
  let last = 0;
  $(id).innerHTML = HEAD('ms', 'open a message to see its bytes and fields', ends) + events.map(e => {
    const gap = e.t - last > quiet ? pause(`${many(e.t - last)} ms pass`) : ''; last = e.t;
    return gap + row(e.t.toFixed(1), Object.assign({ ends: [ends[0].toLowerCase(), ends[2].toLowerCase()] }, e), false);
  }).join('');
}
runner('dc-run', async () => {
  const mode = $('dc-mode').value, r = await stackCall('two_stations', { mode, delay: num('dc-delay'), wide: num('dc-wide'), event: $('dc-event').value });
  const speed = v => v == null ? 'n/a' : v.toFixed(1) + ' Mbit/s', items = [[speed(r.alone), 'with the wide cell alone'], [speed(r.both), 'when the small cell has joined']];
  if (r.hand) items.push([speed(r.covered), 'while the hand is there']);
  kpi('dc-kpi', [...items, [many(r.pause) + ' ms', 'longest pause of the download']]);
  const top = [0, Math.max(...r.app, ...r.one, ...r.two) * 1.1], marks = [];
  if (r.joins) marks.push(upright(r.joins, top, 'Second base station joins'));
  if (r.leaves) marks.push(upright(r.leaves, top, 'It is released again', '#6b7480'));
  const areas = high => r.hand ? [span(...r.hand, high, 'Hand in front of the antenna')] : [];
  lineChart($('dc-c1'), { xLabel: 'Time (s)', yLabel: 'Speed (Mbit/s)', unit: 'Mbit/s', xRange: [0, r.seconds], yRange: top, directLabels: false, areas: areas(top),
    series: [{ name: 'Over the wide cell', x: r.t, y: r.one, color: '#338ced' }, { name: 'Over the small cell', x: r.t, y: r.two, color: '#e76624' }, { name: 'The download', x: r.t, y: r.app, color: '#f2f4f7' }, ...marks] });
  const low = [Math.min(...r.level.y) - 5, Math.max(...r.level.y) + 5];
  lineChart($('dc-c2'), { xLabel: 'Time (s)', yLabel: 'Small cell, received power (dBm)', unit: 'dBm', xRange: [0, r.seconds], yRange: low, directLabels: false, areas: areas(low),
    refs: [{ y: -108, name: 'Good enough' }], series: [{ name: 'Small cell', x: r.level.t, y: r.level.y, color: '#e76624' }] });
  story('dc-list', r.events, 'ms', ['Phone', 'Phone', 'Network', 'Net']);
  $('dc-src').textContent = `A cell with 30 kHz subcarriers for ${num('dc-wide')} Mbit/s and one at 28 GHz with 60 kHz that brings 26 Mbit/s at its best. The phone reports the small cell at -108 dBm or more, and the network releases it below -114 dBm. ` +
    (r.across[0] ? `${plural(r.across[0], 'packet')} with ${many(r.across[1] / 1000)} kB crossed the link between the base stations, one way in ${num('dc-delay')} ms. ` : '') + `TCP sent ${plural(r.again, 'packet')} again. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- cars that warn each other ----
const HEARS = [['Has the message', '#338ced'], ['Was sending itself', '#d28e05'], ['Lost among other signals', '#e76624'], ['Signal too weak', '#5b6470'], ['Not sent', '#9aa3ae']];
let road = null, roadBefore = null;
function highway() {
  // the road from above, seen from the car that sends; drawn in real pixels
  const r = road, host = $('cw-road'), m = r.shown[Math.min(num('cw-k'), r.shown.length) - 1], W = width(host), far = W < 600 ? 400 : r.half, X = v => W / 2 + v / far * (W / 2 - 14);
  const lanes = [...new Set(r.lane)].sort((p, q) => q - p), h = 17, top = 22, Y = lanes.map((v, i) => top + i * h + (i >= lanes.length / 2 ? 10 : 0) + h / 2), bottom = Y[Y.length - 1] + h / 2, w = W < 600 ? 7 : 9;
  let s = `<rect x="0" y="${top}" width="${W}" height="${bottom - top}" fill="#0e1216"/>`;
  lanes.forEach((v, i) => { if (i && i !== lanes.length / 2) s += `<path d="M0 ${Y[i] - h / 2}H${W}" stroke="#2a3038" stroke-dasharray="14 12"/>`; });
  s += `<path d="M0 ${(Y[lanes.length / 2 - 1] + Y[lanes.length / 2]) / 2}H${W}" stroke="#3a4048" stroke-width="3"/>`;
  for (const v of W < 600 ? [-300, 300] : [-900, -600, -300, 300, 600, 900]) s += `<path d="M${X(v)} ${top}V${bottom}" stroke="#4a525c" stroke-dasharray="2 4"/><text x="${X(v)}" y="${bottom + 18}" text-anchor="middle" class="tick">${Math.abs(v)} m</text>`;
  const count = [0, 0, 0, 0, 0];
  m.x.forEach((x, i) => {
    const c = m.what[i], me = i === r.who; if (!me && c < 5) count[c]++;
    if (Math.abs(x) > far) return;
    const y = Y[lanes.indexOf(r.lane[i])], d = r.way[i];
    s += `<path d="M${(X(x) - d * w / 2).toFixed(1)} ${y - 4}h${d * (w - 3)}l${d * 3} 4l${-d * 3} 4h${-d * (w - 3)}z" fill="${me ? '#fff' : HEARS[c] ? HEARS[c][1] : '#9aa3ae'}"${me ? ' stroke="#fff" stroke-width="3" stroke-linejoin="round"' : ''}><title>${me ? 'The car that sends' : `${Math.round(Math.abs(x))} m away: ${HEARS[c][0].toLowerCase()}`}</title></path>`;
  });
  host.innerHTML = '<div class="legend"><span><i style="background:#fff;height:10px"></i>Sends</span>' + HEARS.map(([n, c], i) => count[i] ? `<span><i style="background:${c};height:10px"></i>${n}: ${count[i]}</span>` : '').join('') + '</div>' +
    `<svg class="chart" viewBox="0 0 ${W} ${bottom + 26}" role="img" aria-label="Cars on six lanes and who of them has the message">${s}</svg>`;
  $('cw-which').textContent = `Message ${num('cw-k')} of ${r.shown.length}, sent after ${m.t.toFixed(2)} s`;
}
$('cw-k').addEventListener('input', () => { if (road) highway(); });
window.addEventListener('resize', () => { if (road) highway(); });
runner('cw-run', async () => {
  const pick = id => $(id).selectedOptions[0].textContent, set = [pick('cw-how'), pick('cw-size'), pick('cw-every'), pick('cw-times'), pick('cw-rx'), pick('cw-n')];
  const r = await stackCall('highway', { choice: $('cw-how').value, size: num('cw-size'), every: num('cw-every'), repeat: num('cw-times'), receiver: $('cw-rx').value, speed: num('cw-n'), seed: num('cw-seed') });
  kpi('cw-kpi', [[r.near.toFixed(1) + ' %', 'of the messages arrive within 300 m'], [r.reach == null ? 'over 690 m' : r.reach + ' m', 'as far as 9 of 10 arrive'], [r.busy.toFixed(0) + ' %', 'of the channel in use'],
    [r.delay_ms.toFixed(0) + ' ms', 'typical delay'], [many(r.gap_ms) + ' ms', 'at most between two messages from a car nearby, 99 % of the time']]);
  road = r; $('cw-k').max = r.shown.length; $('cw-k').value = 1; $('cw-pick').hidden = false;
  highway();
  const s = [{ name: 'This run', x: r.x, y: r.got, color: '#338ced' }];
  if (roadBefore) { const changed = set.filter((v, i) => v !== roadBefore.set[i]).length, was = roadBefore.set.filter((v, i) => v !== set[i]); s.push({ name: 'Run before' + (changed ? ': ' + was.join(', ') : ''), x: roadBefore.x, y: roadBefore.got, color: '#9aa3ae', dash: true }); }
  lineChart($('cw-c1'), { xLabel: 'Distance between the cars (m)', yLabel: 'Messages that arrive (%)', unit: '%', xRange: [0, 700], yRange: [0, 100], directLabels: false, series: s });
  const most = Math.max(5, ...r.collided, ...r.weak, ...r.sending) * 1.1;
  lineChart($('cw-c2'), { xLabel: 'Distance between the cars (m)', yLabel: 'Messages that do not arrive (%)', unit: '%', xRange: [0, 700], yRange: [0, most], directLabels: false,
    series: [{ name: HEARS[2][0], x: r.x, y: r.collided, color: HEARS[2][1] }, { name: HEARS[1][0], x: r.x, y: r.sending, color: HEARS[1][1] }, { name: HEARS[3][0], x: r.x, y: r.weak, color: '#9aa3ae' }] });
  roadBefore = { x: r.x, got: r.got, set };
  $('cw-src').textContent = `The highway of TR 37.885: 2 km with three lanes in each direction whose ends are joined, ${r.cars} cars at ${num('cw-n')} km/h, 20 MHz at 5.9 GHz with 30 kHz subcarriers, 23 dBm. ${r.messages.toLocaleString('en-US')} messages count, from the time when the traffic is steady. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- from phone to phone ----
runner('pp-run', async () => {
  const app = $('pp-app').value, r = await stackCall('phones', { metres: num('pp-d'), app, mhz: num('pp-mhz'), wall: num('pp-wall') });
  const items = [[r.setup_ms == null ? 'none' : r.setup_ms.toFixed(1) + ' ms', 'until they are connected'], app === 'download' ? [r.mbps.toFixed(1) + ' Mbit/s', 'speed of the download'] : [r.mos.toFixed(1), 'score of the game from 1 to 5 (ITU-T G.1072)'],
    [r.ping_ms == null ? 'n/a' : r.ping_ms.toFixed(1) + ' ms', 'from one phone to the other and back']];
  if (r.wall) items.push([many(r.hole_ms) + ' ms', `without an answer, for ${many(1000 * (r.wall[1] - r.wall[0]))} ms of the wall`]);
  kpi('pp-kpi', items);
  const areas = top => r.wall ? [span(...r.wall, top, 'Wall between the phones')] : [];
  if (app === 'download') {
    const top = [0, Math.max(...r.speed, 1) * 1.1];
    $('pp-h').textContent = 'Speed of the download';
    lineChart($('pp-c1'), { xLabel: 'Time (s)', yLabel: 'Speed (Mbit/s)', unit: 'Mbit/s', xRange: [0, r.seconds], yRange: top, directLabels: false, areas: areas(top), series: [{ name: 'Download', x: r.t, y: r.speed, color: '#338ced' }] });
  } else {
    const y = r.frames.ms.map(v => v == null ? NaN : v), top = [0, Math.max(20, ...y.filter(isFinite)) * 1.1];
    $('pp-h').textContent = 'Delay of the pictures of the game';
    lineChart($('pp-c1'), { xLabel: 'Time at which the picture is sent (s)', yLabel: 'Delay (ms)', unit: 'ms', xRange: [0, r.seconds], yRange: top, directLabels: false, areas: areas(top), series: [{ name: 'Pictures', x: r.frames.t, y, scatter: true, color: '#338ced' }] });
  }
  const y = r.ping.ms.map(v => v == null ? NaN : v), top = [0, Math.max(20, ...y.filter(isFinite)) * 1.1];
  lineChart($('pp-c2'), { xLabel: 'Time at which phone A asks (s)', yLabel: 'Round trip (ms)', unit: 'ms', xRange: [0, r.seconds], yRange: top, directLabels: false, areas: areas(top), series: [{ name: 'Answers', x: r.ping.t, y, scatter: true, color: '#00a888' }] });
  story('pp-list', r.events, 'ms', ['Phone A', 'A', 'Phone B', 'B']);
  $('pp-src').textContent = `Two phones ${many(num('pp-d'))} m apart in the open, ${num('pp-mhz')} MHz at 5.9 GHz, 23 dBm. ` + (r.wall ? 'The wall takes 80 dB. A phone that waits for 32 answers in vain counts the connection as lost and tries again 0.3 s later. ' : '') +
    (app === 'download' ? 'The other phone is the server of the download. ' : 'The other phone computes the game and sends 60 pictures per second with 5 Mbit/s. ') + `Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- a server that follows the phone ----
const fsSync = () => { $('fs-mb').disabled = $('fs-how').value !== 'replace'; };
$('fs-how').addEventListener('change', fsSync);
fsSync();
runner('fs-run', async () => {
  const how = $('fs-how').value, r = await stackCall('follow', { how, between: num('fs-km'), megabytes: num('fs-mb') });
  const items = [[r.before.toFixed(1) + ' ms', 'to the server and back, before'], [r.after.toFixed(1) + ' ms', 'at the end']];
  if (r.used) items.push([many(1000 * (r.used - r.arrived)) + ' ms', 'from the new cell to the new server']);
  if (how === 'replace') items.push([r.still_ms.toFixed(0) + ' ms', 'without a server']);
  kpi('fs-kpi', [...items, [r.lost, r.lost === 1 ? 'question without an answer' : 'questions without an answer']]);
  const y = r.ping.map(v => v == null ? NaN : v), top = [0, Math.max(...y.filter(isFinite)) * 1.1], marks = [upright(r.left, top, 'The phone changes the cell')];
  if (r.used) marks.push(upright(r.used, top, 'The new server works', '#0aac23'));
  lineChart($('fs-c1'), { xLabel: 'Time at which the phone asks (s)', yLabel: 'Round trip (ms)', unit: 'ms', xRange: [0.2, r.seconds], yRange: top, directLabels: false, series: [{ name: 'Answers', x: r.t, y, scatter: true, color: '#338ced' }, ...marks] });
  const all = [...r.cells.a, ...r.cells.b], low = [Math.min(...all) - 3, Math.max(...all) + 3], from = r.cells.t.findIndex(v => v >= 0.2);
  lineChart($('fs-c2'), { xLabel: 'Time (s)', yLabel: 'Received power (dBm)', unit: 'dBm', xRange: [0.2, r.seconds], yRange: low, directLabels: false,
    series: [{ name: 'Cell of server A', x: r.cells.t.slice(from), y: r.cells.a.slice(from), color: '#e76624' }, { name: 'Cell of server B', x: r.cells.t.slice(from), y: r.cells.b.slice(from), color: '#00a888' }, upright(r.left, low, 'The phone changes the cell')] });
  story('fs-list', r.events, 'ms', ['Phone', 'Phone', 'Network', 'Net']);
  $('fs-src').textContent = `Each server is 1 ms from its cell, and ${num('fs-km')} ms from the other one. The network needs 30 ms to open the new way; 3GPP gives no value. ` + (how === 'replace' ? 'What the server knows travels with 10 Gbit/s. ' : '') +
    `The long round trips at the start belong to a phone that has just switched on, those in the middle to the change of the cell. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- who computes? ----
const WORK = [['Phone', '#338ced'], ['Way up', '#e76624'], ['Waits at the server', '#00a888'], ['Server', '#d28e05'], ['Way back', '#e24d8b']];
const wayName = n => n === 'server' ? 'Server alone' : n === 'phone' ? 'Phone alone' : `Phone up to layer ${n}`;
runner('nn-run', async () => {
  const r = await stackCall('shared', { network: $('nn-net').value, up: num('nn-up'), phone: num('nn-chip'), load: num('nn-load'), transport: $('nn-way').value });
  const best = r.rows.reduce((p, q) => q.ms < p.ms ? q : p), of = n => r.rows.find(x => x.name === n), last = r.tries[r.tries.length - 1], ms = v => v < 100 ? v.toFixed(1) + ' ms' : many(v) + ' ms';
  kpi('nn-kpi', [[ms(best.ms), `per picture is the best: ${wayName(best.name).toLowerCase()}`], ...['server', 'phone'].filter(n => n !== best.name).map(n => [ms(of(n).ms), wayName(n).toLowerCase()]), ...(last ? [[wayName(last.name), 'is what the phone settles for']] : [])]);
  const top = Math.max(...r.rows.map(x => x.ms)), used = WORK.filter((_, i) => r.rows.some(x => x.parts[i] / top > 0.002));
  $('nn-c1').innerHTML = '<div class="legend">' + used.map(([n, c]) => `<span><i style="background:${c};height:10px"></i>${n}</span>`).join('') + '</div>' + r.rows.map(x => `<div class="phz wide${x === best ? ' on' : ''}"><span class="n">${wayName(x.name)}<small>${!x.kb ? 'nothing goes up' : x.share ? `${many(x.kb)} kB go up after ${x.share} % of the work` : `the picture goes up, ${many(x.kb)} kB`}</small></span>` +
    `<span class="pb" style="width:calc((100% - var(--side))*${(x.ms / top).toFixed(4)})">` + x.parts.map((v, i) => v / top > 0.002 ? `<span style="flex:${v} 1 0;background:${WORK[i][1]}" title="${WORK[i][0]}: ${v} ms">${v / top > 0.09 ? Math.round(v) : ''}</span>` : '').join('') + `</span><span class="v">${ms(x.ms)}</span></div>`).join('');
  // equal choices in a row share a line
  const runs = []; r.tries.forEach((x, i) => { const p = runs[runs.length - 1]; if (p && p.name === x.name) { p.to = i + 1; p.ms.push(x.ms); } else runs.push({ name: x.name, from: i + 1, to: i + 1, ms: [x.ms] }); });
  $('nn-tab').innerHTML = '<thead><tr><th style="text-align:left">Picture</th><th style="text-align:left">Way</th><th>Mean time</th></tr></thead><tbody>' + runs.map(p => `<tr><td style="text-align:left;white-space:nowrap">${p.from}${p.to > p.from ? ' to ' + p.to : ''}</td><td style="text-align:left">${wayName(p.name)}</td><td>${ms(p.ms.reduce((a, b) => a + b, 0) / p.ms.length)}</td></tr>`).join('') + '</tbody>';
  $('nn-src').textContent = `${$('nn-net').value} needs ${r.work} billion multiplications with additions per picture. The bytes that go up after each layer are those of 3GPP TR 22.874. The server next to the cell does 1,000 billion per second and the phone ${num('nn-chip')} billion. ` +
    `A new picture comes as soon as the last one is done. Propagon ${r.version}, ${(r.ms / 1000).toFixed(1)} s of computing.`;
});

// ---- the visitor's pointer, in real time ----
class PointerRun {
  constructor() {
    this.host = $('lv-field'); this.canvas = this.host.querySelector('canvas') || this.host.appendChild(document.createElement('canvas'));
    this.on = false; this.x = 0.5; this.y = 0.5; this.inside = false;
    const move = e => { const r = this.host.getBoundingClientRect(); this.inside = true;
      this.x = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1); this.y = Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1); };
    const leave = () => { this.inside = false; };
    this.host.addEventListener('pointerdown', move); this.host.addEventListener('pointermove', move);
    this.host.addEventListener('pointerleave', leave); this.host.addEventListener('pointercancel', leave);
    this.host.addEventListener('pointerup', e => { if (e.pointerType !== 'mouse') leave(); });
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.stop(); });
    addEventListener('resize', () => { if (!this.on) this.draw(); });
    this.reset(); this.draw();
  }
  reset() { this.mine = []; this.ring = null; this.heard = 0; this.back = []; this.got = 0; this.rate = []; this.shown = -1e9; this.last = null; }
  async start() {
    const b = $('lv-run'); b.disabled = true; b.textContent = 'Starting…';
    try {
      if (live) live.stop();
      await new Promise(r => setTimeout(r, 30));
      const down = num('lv-down'), about = await stackCall('pointer_start', { down }), py = await window.propagonRuntime();
      if (this.step) this.step.destroy();
      this.step = py.runPython('stack_demos.pointer_step');
      this.reset(); this.on = true; live = this; this.host.classList.add('on'); this.began = performance.now();
      this.about = `The phone sends its position with every picture of your screen, as a UDP packet of 40 bytes, and a server sends it back. The cell has slots of ${about.slot_ms} ms and carries up to ${down} Mbit/s to the phone and ${Math.max(down / 4, 1)} Mbit/s from it; one transport block in ten needs another try, and up to ${about.queue_kb} kB may wait in a queue. The network runs at the speed of your clock, in this page. Propagon ${about.version}.`;
      $('lv-src').textContent = this.about;
      requestAnimationFrame(now => this.frame(now));
    } catch (e) { this.fail(e); }
    b.disabled = false; b.textContent = this.on ? 'Stop' : 'Start';
  }
  stop(why) {
    if (!this.on) return;
    this.on = false; live = null; if (this.last) this.numbers(this.last); this.host.classList.remove('on'); $('lv-run').textContent = 'Start';
    if (why) $('lv-src').textContent = why + ' ' + this.about;
    this.draw();
  }
  fail(e) { console.error(e); this.stop(); document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Error: ' + e.message); }
  frame(now) {
    if (!this.on) return;
    if (!this.inside) {   // nobody there: it moves by itself
      const s = (now - this.began) / 1000, x = 0.5 + 0.36 * Math.sin(1.7 * s), y = 0.5 + 0.32 * Math.sin(2.6 * s + 0.6);
      this.x += (x - this.x) * 0.15; this.y += (y - this.y) * 0.15;
    }
    let r;
    try {
      const p = this.step.callKwargs({ x: this.x, y: this.y, own: $('lv-queue').value === 'own', load: $('lv-load').value === 'on', wall: $('lv-wall').value === 'on', km: num('lv-km') });
      r = p.toJs({ dict_converter: Object.fromEntries }); p.destroy();
    } catch (e) { return this.fail(e); }
    this.mine.push([this.x, this.y, now]);
    while (this.mine.length && now - this.mine[0][2] > 5000) this.mine.shift();
    for (const [x, y, t, ms] of r.back) { this.ring = [x, y]; this.heard = now; this.got++; this.back.push([t, ms, r.t]); }
    while (this.back.length && this.back[0][0] < r.t - 12) this.back.shift();
    this.rate.push([r.t, r.bytes]); while (this.rate.length > 1 && this.rate[0][0] < r.t - 1) this.rate.shift();
    this.draw(now);
    if (now - this.shown > 250) { this.shown = now; this.numbers(this.last = r); }
    if (r.over) return this.stop('Two minutes are over. Press Start for a new network.');
    requestAnimationFrame(n => this.frame(n));
  }
  numbers(r) {
    const box = this.host.getBoundingClientRect();
    if (this.on && (box.bottom < 0 || box.top > innerHeight)) return this.stop('It stopped when it was out of sight.');
    const last = this.back.filter(b => b[2] > r.t - 1).map(b => b[1]).sort((a, b) => a - b), ms = v => v == null ? 'none' : v < 1000 ? v.toFixed(0) + ' ms' : (v / 1000).toFixed(1) + ' s';
    const a = this.rate[0], items = [[ms(last[last.length >> 1]), 'there and back (median)'], [ms(last[last.length - 1]), 'the slowest'], [plural(r.sent - this.got, 'position'), 'on the way or lost']];
    if (r.bytes) items.push([(r.t > a[0] ? 8e-6 * (r.bytes - a[1]) / (r.t - a[0]) : 0).toFixed(1) + ' Mbit/s', 'download']);
    items.push([Math.round(100 * r.busy / Math.max(r.t, 0.1)) + ' %', 'of the time for computing']);
    if (r.slipped > 0) items.push([r.slipped.toFixed(1) + ' s', 'lost, this device is too slow']);
    kpi('lv-kpi', items);
    const end = Math.max(r.t, 10), seen = this.back.filter(b => b[0] >= end - 10), top = Math.max(40, 1.15 * Math.max(0, ...seen.map(b => b[1])));
    lineChart($('lv-c1'), { title: 'Time there and back over the last ten seconds', xLabel: 'Sent at (s)', yLabel: 'There and back (ms)', unit: 'ms', xRange: [end - 10, end], yRange: [0, top], directLabels: false,
      series: [{ name: 'There and back', x: seen.length ? seen.map(b => b[0]) : [0], y: seen.length ? seen.map(b => b[1]) : [NaN], color: '#338ced', scatter: true }] });
    if (this.on) $('lv-c1').querySelectorAll('details').forEach(d => d.remove());   // its rows would change four times a second
  }
  draw(now = 0) {
    const W = this.host.clientWidth, H = this.host.clientHeight, k = Math.min(devicePixelRatio || 1, 2), c = this.canvas;
    if (c.width !== Math.round(W * k) || c.height !== Math.round(H * k)) { c.width = Math.round(W * k); c.height = Math.round(H * k); }
    const g = c.getContext('2d'); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
    g.strokeStyle = '#15191e'; g.lineWidth = 1; g.beginPath();
    for (let x = 40; x < W; x += 40) { g.moveTo(x + 0.5, 0); g.lineTo(x + 0.5, H); }
    for (let y = 40; y < H; y += 40) { g.moveTo(0, y + 0.5); g.lineTo(W, y + 0.5); }
    g.stroke(); g.font = '15px Barlow, sans-serif'; g.textAlign = 'center';
    if (!this.mine.length) { g.fillStyle = '#9aa3ae'; g.fillText('Press Start, then move your pointer in here', W / 2, H / 2); return; }
    const X = p => p[0] * W, Y = p => p[1] * H, me = this.mine[this.mine.length - 1], trail = this.mine.filter(p => me[2] - p[2] < 700);
    for (let i = 1; i < trail.length; i++) { g.strokeStyle = `rgba(201,206,214,${(0.5 * i / trail.length).toFixed(2)})`; g.lineWidth = 2; g.beginPath(); g.moveTo(X(trail[i - 1]), Y(trail[i - 1])); g.lineTo(X(trail[i]), Y(trail[i])); g.stroke(); }
    if (this.ring) {
      const quiet = now - this.heard > 250 && this.on, ms = this.back.length ? this.back[this.back.length - 1][1] : 0, x = X(this.ring), y = Y(this.ring), color = quiet ? '#eb6263' : '#338ced';
      g.strokeStyle = color; g.globalAlpha = 0.6; g.lineWidth = 1.5; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(X(me), Y(me)); g.lineTo(x, y); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
      g.lineWidth = 3; g.beginPath(); g.arc(x, y, 15, 0, 2 * Math.PI); g.stroke();
      const text = quiet ? `nothing for ${((now - this.heard) / 1000).toFixed(1)} s` : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(1)} s`;
      g.font = '14px "JetBrains Mono", monospace'; g.fillStyle = '#f2f4f7'; g.textAlign = x > W - 170 ? 'right' : 'left'; g.fillText(text, x + (x > W - 170 ? -24 : 24), Math.min(Math.max(y + 5, 16), H - 8));
    }
    g.fillStyle = '#f2f4f7'; g.beginPath(); g.arc(X(me), Y(me), 5, 0, 2 * Math.PI); g.fill();
    if (this.on && !this.inside) { g.font = '14px Barlow, sans-serif'; g.textAlign = 'left'; g.fillStyle = '#9aa3ae'; g.fillText('It moves by itself until your pointer comes in', 12, H - 12); }
  }
}
const pointer = new PointerRun();
$('lv-run').addEventListener('click', () => pointer.on ? pointer.stop() : pointer.start());
$('lv-down').addEventListener('change', () => { if (pointer.on) { pointer.stop(); pointer.start(); } });

// ---- co-simulation: a simulator in JavaScript leads the 5G network ----
// The two halves share nothing but the messages of propagon.cosim.wire, the same ones that ns-3 and OMNeT++ send.
class Message {   // little-endian numbers, one after the other
  constructor(bytes) { this.bytes = typeof bytes === 'number' ? new Uint8Array(bytes) : bytes; this.view = new DataView(this.bytes.buffer, this.bytes.byteOffset); this.at = 0; }
  put(...pairs) {
    for (let i = 0; i < pairs.length; i += 2) { const [set, size] = Message.TYPE[pairs[i]], x = pairs[i + 1]; this.view['set' + set](this.at, size === 8 && set !== 'Float64' ? BigInt(x) : x, true); this.at += size; }
    return this;
  }
  add(bytes) { this.bytes.set(bytes, this.at); this.at += bytes.length; return this; }
  get(...types) { return types.map(t => { const [get, size] = Message.TYPE[t], x = this.view['get' + get](this.at, true); this.at += size; return Number(x); }); }
  text() { const [n] = this.get('u16'), s = new TextDecoder().decode(this.bytes.subarray(this.at, this.at + n)); this.at += n; return s; }
}
Message.TYPE = { u8: ['Uint8', 1], u16: ['Uint16', 2], u32: ['Uint32', 4], i32: ['Int32', 4], u64: ['BigUint64', 8], f64: ['Float64', 8] };
class Propagon {   // the client: what ns-3 has in C++
  constructor(exchange, name) {
    this.exchange = exchange; this.queue = []; this.number = 0; this.asked = 0; this.last = []; this.about = new Map();
    const text = new TextEncoder().encode(name), hello = new Message(8 + text.length).put('u32', 0x4F434750, 'u16', 1, 'u16', text.length).add(text), b = this.ask(1, hello.bytes);
    b.get('u16'); this.version = b.text();
    [this.has, , , , this.slot, this.duration, this.phones, this.cells, this.flows] = b.get('u8', 'f64', 'f64', 'f64', 'f64', 'f64', 'u32', 'u32', 'u16');
    this.flows = Array.from({ length: this.flows }, () => b.text());
  }
  ask(kind, body) {
    const p = this.exchange(kind, body), raw = p.toJs(), b = new Message(raw); p.destroy(); this.asked++;
    const [k] = b.get('u8');
    if (k !== kind) throw new Error(k === 255 ? b.text() : 'an answer to another question');
    return b;
  }
  send(phone, up, packet, time, flow) { this.queue.push([++this.number, time, phone, up ? 1 : 0, this.flows.indexOf(flow), packet]); this.about.set(this.number, packet.about); return this.number; }
  advance(time, places) {   // everything up to this time; places: [phone, x, y, z] of those that have moved
    const m = new Message(16 + 28 * places.length + this.queue.reduce((n, q) => n + 27 + q[5].length, 0)).put('f64', time, 'u32', places.length);
    for (const [u, x, y, z] of places) m.put('u32', u, 'f64', x, 'f64', y, 'f64', z);
    m.put('u32', this.queue.length);
    for (const [k, t, u, up, f, packet] of this.queue) m.put('u64', k, 'f64', t, 'u32', u, 'u8', up, 'u16', f, 'u32', packet.length).add(packet);
    const b = this.ask(4, m.bytes), [due, n] = b.get('f64', 'u32'), events = [];
    for (let i = 0; i < n; i++) { const [number, at, delay, phone, up, what] = b.get('u64', 'f64', 'f64', 'u32', 'u8', 'u8'); events.push({ number, at, delay, phone, up, lost: what === 2, about: this.about.get(number) }); this.about.delete(number); }
    this.last.push({ time, places, sent: this.queue, due, events, out: m.bytes.length + 5, back: b.bytes.length + 4 }); if (this.last.length > 400) this.last.splice(0, 200);
    this.queue = [];
    return [due, events];
  }
  state() { const b = this.ask(5, new Uint8Array(0)), [n] = b.get('u32'); return Array.from({ length: n }, () => b.get('i32', 'f64', 'f64')); }
}
function udpPacket(from, to, port, size, id) {   // an IPv4 packet with zeros in it
  const m = new Message(28 + size), v = m.view, sum = (a, b, s) => { for (let i = a; i < b; i += 2) s += v.getUint16(i); while (s >> 16) s = (s & 0xffff) + (s >> 16); return ~s & 0xffff; };
  v.setUint16(0, 0x4500); v.setUint16(2, 28 + size); v.setUint16(4, id & 0xffff); v.setUint16(6, 0x4000); v.setUint16(8, 0x4011); v.setUint32(12, from); v.setUint32(16, to);
  v.setUint16(10, sum(0, 20, 0)); v.setUint16(20, port); v.setUint16(22, port); v.setUint16(24, 8 + size); v.setUint16(26, sum(12, 28, 17 + 8 + size) || 0xffff);
  return m.bytes;
}
// the course: 220 m by 100 m with round corners, a point every half metre
const COURSE = (() => {
  const c = [[30, 30], [250, 30], [250, 130], [30, 130]], p = [];
  c.forEach((q, i) => { const [a, b] = [-1, 1].map(k => c[(i + k + 4) % 4].map((v, j) => 15 * Math.sign(v - q[j]))); for (let k = 0; k <= 30; k++) { const t = k / 30; p.push([0, 1].map(j => q[j] + (1 - t) ** 2 * a[j] + t * t * b[j])); } });
  p.push(p[0]);
  const out = []; let left = 0;
  for (let i = 1; i < p.length; i++) { const d = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); let s = left; for (; s < d; s += 0.5) out.push([0, 1].map(j => p[i - 1][j] + (p[i][j] - p[i - 1][j]) * s / d)); left = s - d; }
  return out;
})();
class Vehicle {
  constructor() { [this.x, this.y] = COURSE[0]; this.heading = Math.atan2(COURSE[1][1] - this.y, COURSE[1][0] - this.x); this.v = 0; this.wheel = 0; this.heard = -1; this.driven = 0; this.stood = 0; this.goal = null; this.trail = []; }
  move(now, dt) {   // it obeys the last answer, slows down in bends, and brakes when the last answer is older than 0.3 s
    const bend = Math.abs(Math.tan(this.wheel)) / 2.8, top = now - this.heard < 0.3 ? Math.min(10, Math.sqrt(5 / Math.max(bend, 1e-6))) : 0;
    this.v = Math.max(0, this.v + Math.min(Math.max(top - this.v, -4 * dt), 1.5 * dt)); this.heading += this.v * Math.tan(this.wheel) / 2.8 * dt;
    this.x += this.v * dt * Math.cos(this.heading); this.y += this.v * dt * Math.sin(this.heading); this.driven += this.v * dt; if (this.v < 0.1 && now > 2) this.stood += dt;
    const e = this.trail[this.trail.length - 1]; if (!e || Math.hypot(e[0] - this.x, e[1] - this.y) > 1) { this.trail.push([this.x, this.y]); if (this.trail.length > 160) this.trail.shift(); }
  }
  steer(r) {   // the driver, far away: knows only what the report says
    if (this.goal && Math.hypot(this.goal[0] - r.x, this.goal[1] - r.y) < 5) this.goal = null;
    let to = this.goal;   // straight there, aiming at a point not far ahead
    if (to) { const d = Math.hypot(to[0] - r.x, to[1] - r.y), k = Math.min(1, (5 + 0.6 * r.v) / d); to = [r.x + k * (to[0] - r.x), r.y + k * (to[1] - r.y)]; }
    if (!to) { let best = 1e9, k = 0; COURSE.forEach(([x, y], i) => { const d = (x - r.x) ** 2 + (y - r.y) ** 2; if (d < best) { best = d; k = i; } }); to = COURSE[(k + Math.floor(6 + 1.2 * r.v)) % COURSE.length]; }
    const turn = Math.atan2(to[1] - r.y, to[0] - r.x) - r.heading, side = Math.sin(turn);
    return Math.cos(turn) < 0 ? 0.6 * Math.sign(side || 1) : Math.min(Math.max(Math.atan(5.6 * side / Math.max(Math.hypot(to[0] - r.x, to[1] - r.y), 1)), -0.6), 0.6);
  }
  get report() { return { x: this.x, y: this.y, v: this.v, heading: this.heading }; }
}
class Steering {   // the simulator that leads: a clock, events, the vehicle, its camera and its driver
  constructor(net, set) {
    this.net = net; this.set = set; this.now = 0; this.events = []; this.count = 0; this.then = new Map(); this.due = Infinity; this.answers = []; this.id = 0;
    this.car = new Vehicle(); this.free = new Vehicle();   // the second one has no network in between
    this.plan(0); this.at(0, () => this.move()); this.at(0, () => this.report()); this.at(0, () => this.picture());
  }
  at(t, f) { const e = { t, k: this.count++, f }; let i = this.events.length; while (i && (this.events[i - 1].t > t)) i--; this.events.splice(i, 0, e); }
  run(until) { while (this.events.length && this.events[0].t <= until) { const e = this.events.shift(); this.now = e.t; e.f(); } this.now = until; }
  // the network is one more source of events: it says when the next one is due
  plan(t) { if (t < this.due) { this.due = t; this.at(t, () => { if (t === this.due) this.exchange(); }); } }
  exchange() {
    this.due = Infinity;
    const [due, events] = this.net.advance(this.now, [[0, this.car.x, this.car.y, 1.5]]);
    for (const e of events) { const f = this.then.get(e.number); this.then.delete(e.number); if (f && !e.lost) f(); }
    this.plan(due);
  }
  send(up, size, flow, name, then) {
    const [phone, driver] = [0x0A2D0002, 0xC6120001], packet = udpPacket(up ? phone : driver, up ? driver : phone, 5000, size, ++this.id); packet.about = name;
    const k = this.net.send(0, up, packet, this.now, flow); if (then) this.then.set(k, then);
    this.plan(Math.max(Math.ceil(this.now / this.net.slot - 1e-6) * this.net.slot, this.now));
  }
  move(dt = 0.01) { this.car.move(this.now, dt); this.free.move(this.now, dt); this.at(this.now + dt, () => this.move()); }
  report() {   // 50 times a second: where am I? The answer: turn the wheel like this
    const then = this.now, r = this.car.report, flow = this.set.flow;
    this.send(true, 100, flow, 'report', () => { const wheel = this.car.steer(r); this.send(false, 60, flow, 'command', () => { if (then > this.car.heard) { this.car.heard = then; this.car.wheel = wheel; this.answers.push([this.now, 1e3 * (this.now - then)]); } }); });
    this.free.heard = then; this.free.wheel = this.free.steer(this.free.report);
    this.at(then + 0.02, () => this.report());
  }
  picture() { for (let i = 0; i < Math.round(this.set.camera / 30 / 8 / 1372); i++) this.send(true, 1372, 'camera', 'picture'); this.at(this.now + 1 / 30, () => this.picture()); }
}
class SteeringRun {
  constructor() {
    this.host = $('cs-map'); this.canvas = this.host.appendChild(document.createElement('canvas')); this.on = false; this.sim = null; this.shade = null;
    this.host.addEventListener('click', e => { if (!this.on) return; const r = this.host.getBoundingClientRect(), [k, x0, y0] = this.scale(), goal = [(e.clientX - r.left - x0) / k, (y0 - e.clientY + r.top) / k];
      this.sim.car.goal = goal; this.sim.free.goal = goal; });
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.stop(); });
    addEventListener('resize', () => { if (!this.on) this.draw(); });
    this.draw();
  }
  scale() { const W = this.host.clientWidth, H = this.host.clientHeight, k = Math.min(W / 300, H / 190); return [k, (W - 300 * k) / 2 + 20 * k, H - (H - 190 * k) / 2 - 15 * k]; }
  settings() { return { flow: $('cs-flow').value, camera: 1e6 * num('cs-cam') }; }
  async start() {
    const b = $('cs-run'); b.disabled = true; b.textContent = 'Starting…';
    try {
      if (live) live.stop();
      await new Promise(r => setTimeout(r, 30));
      this.map = await stackCall('partner_start', {});
      const py = await window.propagonRuntime(); if (this.answer) this.answer.destroy();
      this.answer = py.runPython('stack_demos.partner_answer'); this.paint();
      this.set = this.settings(); this.net = new Propagon(this.answer, 'JavaScript'); this.sim = new Steering(this.net, this.set);
      this.on = true; live = this; this.host.classList.add('on'); this.shown = 0; this.told = 0; this.wall = performance.now(); this.pace = [[this.wall, 0, 0]]; this.busy = 0;
      this.about = `The vehicle, its camera and its driver are a small event simulator in JavaScript. The 5G network is Propagon in Python: one site with ${this.net.cells} cells at 3.5 GHz, 20 MHz wide, TR 38.901 UMi, slots of ${1e3 * this.net.slot} ms. The vehicle reports its position 50 times a second and brakes when the last answer is older than 0.3 s. If this device is slow, both clocks run slower and the result stays the same. Propagon ${this.map.version}.`;
      $('cs-src').textContent = this.about;
      requestAnimationFrame(now => this.frame(now));
    } catch (e) { this.fail(e); }
    b.disabled = false; b.textContent = this.on ? 'Stop' : 'Start';
  }
  stop(why) {
    if (!this.on) return;
    this.on = false; live = null; this.host.classList.remove('on'); $('cs-run').textContent = 'Start'; this.numbers(); this.talk(); this.draw();
    if (why) $('cs-src').textContent = why + ' ' + this.about;
  }
  fail(e) { console.error(e); this.stop(); document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Error: ' + e.message); }
  frame(now) {
    if (!this.on) return;
    Object.assign(this.set, this.settings());
    const a = performance.now(), to = Math.min(this.sim.now + Math.min(now - this.wall, 60) / 1000, this.net.duration); this.wall = now;
    try { while (this.sim.now < to && performance.now() - a < 40) this.sim.run(Math.min(this.sim.now + 0.004, to)); } catch (e) { return this.fail(e); }
    this.pace.push([now, this.sim.now, this.net.asked]); while (this.pace.length > 2 && this.pace[0][0] < now - 2000) this.pace.shift();
    this.draw();
    if (now - this.shown > 250) { this.shown = now; this.numbers(); const box = this.host.getBoundingClientRect(); if (box.bottom < 0 || box.top > innerHeight) return this.stop('It stopped when it was out of sight.'); }
    if (now - this.told > 1000) { this.told = now; this.talk(); }
    if (this.sim.now >= this.net.duration) return this.stop('Three minutes are over. Press Start for a new run.');
    requestAnimationFrame(n => this.frame(n));
  }
  numbers() {
    const s = this.sim, [[cell, dbm]] = s.net.state(), t = s.now; while (s.answers.length && s.answers[0][0] < t - 20) s.answers.shift();
    const last = s.answers.filter(p => p[0] > t - 1).map(p => p[1]).sort((a, b) => a - b), ms = v => v == null ? 'none' : v < 1000 ? v.toFixed(0) + ' ms' : (v / 1000).toFixed(1) + ' s', a = this.pace[0], b = this.pace[this.pace.length - 1], wall = (b[0] - a[0]) / 1000;
    kpi('cs-kpi', [[s.car.v.toFixed(1) + ' m/s', 'speed'], [ms(last[last.length >> 1]), 'until the driver answers (median)'], [cell < 0 ? 'none' : `${dbm.toFixed(0)} dBm`, cell < 0 ? 'no connection' : `signal of cell ${cell + 1}`],
      [Math.max(0, s.free.driven - s.car.driven).toFixed(0) + ' m', 'behind the vehicle without a network'], [wall > 0 ? Math.round((b[2] - a[2]) / wall).toLocaleString('en-US') : '0', 'exchanges per second'], [wall > 0 ? ((b[1] - a[1]) / wall).toFixed(1) + ' x' : '0 x', 'the speed of your clock']]);
    const end = Math.max(t, 20), top = Math.max(40, 1.15 * Math.max(0, ...s.answers.map(p => p[1]))), series = [{ name: 'Answer', x: s.answers.length ? s.answers.map(p => p[0]) : [0], y: s.answers.length ? s.answers.map(p => p[1]) : [NaN], color: '#338ced', scatter: true }];
    if (top > 300) series.push({ name: 'The vehicle brakes', x: [end - 20, end], y: [300, 300], color: '#9aa3ae', dash: true });
    lineChart($('cs-c1'), { title: 'Age of the answers over the last twenty seconds', xLabel: 'Simulated time (s)', yLabel: 'From the report to the answer (ms)', unit: 'ms', xRange: [end - 20, end], yRange: [0, top], directLabels: false, series });
    if (this.on) $('cs-c1').querySelectorAll('details').forEach(d => d.remove());   // its rows would change four times a second
  }
  talk() {   // the last exchanges, in words
    const group = q => { const g = {}; q.forEach(x => { g[x] = (g[x] || 0) + 1; }); return Object.entries(g).map(([k, n]) => n === 1 ? (k === 'picture' ? 'a piece of a picture' : `a ${k}`) : k === 'picture' ? `${n} pieces of a picture` : `${n} ${k}s`).join(' and '); };
    const rows = this.net.last.slice(-60).map(x => {
      const [, px, py] = x.places[0];
      const ask = `Up to now, please. The vehicle is at ${px.toFixed(2)} m, ${py.toFixed(2)} m.` + (x.sent.length ? ` New: ${group(x.sent.map(q => q[5].about))}.` : ''), here = x.events.filter(e => !e.lost), lost = x.events.length - here.length;
      const say = (here.length ? `Arrived: ${group(here.map(e => e.about))}, after ${here.length > 1 ? 'up to ' : ''}${(1e3 * Math.max(...here.map(e => e.delay))).toFixed(1)} ms. ` : '') + (lost ? `Lost: ${group(x.events.filter(e => e.lost).map(e => e.about))}. ` : '') + (isFinite(x.due) ? `Come back at ${x.due.toFixed(4)} s.` : 'Come back when you have something new.');
      return { more: x.events.length + x.sent.length, html: `<tr><td class="n">${x.time.toFixed(4)} s</td><td>${ask}<small>${x.out.toLocaleString('en-US')} bytes</small></td><td>${say}<small>${x.back} bytes</small></td></tr>` };
    });
    $('cs-log').innerHTML = '<thead><tr><th>Time</th><th>The simulator in JavaScript</th><th>Propagon in Python</th></tr></thead><tbody>' + (rows.some(r => r.more) ? rows.filter(r => r.more) : rows).slice(-6).map(r => r.html).join('') + '</tbody>';
  }
  paint() {   // the signal, once
    const m = this.map, c = document.createElement('canvas'); c.width = m.wide; c.height = m.high;
    const g = c.getContext('2d'), im = g.createImageData(m.wide, m.high);
    m.dbm.forEach((v, i) => { const x = i % m.wide, y = m.high - 1 - Math.floor(i / m.wide), s = Math.min(Math.max((v + 115) / 60, 0), 1), k = 4 * (y * m.wide + x); im.data[k] = 6 + 14 * s; im.data[k + 1] = 9 + 62 * s; im.data[k + 2] = 13 + 113 * s; im.data[k + 3] = 255; });
    g.putImageData(im, 0, 0); this.shade = c;
  }
  draw() {
    const W = this.host.clientWidth, H = this.host.clientHeight, d = Math.min(devicePixelRatio || 1, 2), c = this.canvas;
    if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) { c.width = Math.round(W * d); c.height = Math.round(H * d); }
    const g = c.getContext('2d'), [k, x0, y0] = this.scale(), X = x => x0 + k * x, Y = y => y0 - k * y;
    g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, W, H);
    if (this.shade) { const m = this.map, s = m.step; g.imageSmoothingEnabled = true; g.drawImage(this.shade, X(m.west - s / 2), Y(m.south + (m.high - 0.5) * s), k * s * m.wide, k * s * m.high); }
    const line = (p, style, width, dash = []) => { g.strokeStyle = style; g.lineWidth = width; g.setLineDash(dash); g.beginPath(); p.forEach(([x, y], i) => i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))); g.stroke(); g.setLineDash([]); };
    line([...COURSE, COURSE[0]], 'rgba(201,206,214,.45)', 1.5, [5, 5]);
    g.fillStyle = '#f2f4f7'; g.beginPath(); g.moveTo(X(0), Y(0) - 9); g.lineTo(X(0) - 7, Y(0) + 5); g.lineTo(X(0) + 7, Y(0) + 5); g.fill();
    g.font = '13px Barlow, sans-serif'; g.textAlign = 'left'; g.fillText('Base station', X(0) + 11, Y(0) + 5);
    const s = this.sim;
    if (!s) { g.textAlign = 'center'; g.font = '15px Barlow, sans-serif'; g.fillStyle = '#9aa3ae'; g.fillText('Press Start', X(140), Y(80)); return; }
    line(s.car.trail, '#f2f4f7', 2);
    const box = (v, fill) => { g.save(); g.translate(X(v.x), Y(v.y)); g.rotate(-v.heading); const L = Math.max(16, 4.6 * k), B = Math.max(8, 2.2 * k); if (fill) { g.fillStyle = fill; g.fillRect(-L / 2, -B / 2, L, B); g.strokeStyle = '#0a0c0f'; g.strokeRect(-L / 2, -B / 2, L, B); } else { g.strokeStyle = '#c9ced6'; g.lineWidth = 1.5; g.setLineDash([3, 2]); g.strokeRect(-L / 2, -B / 2, L, B); g.setLineDash([]); } g.restore(); };
    if (s.car.goal || s.free.goal) { const [x, y] = s.car.goal || s.free.goal; g.strokeStyle = '#f2f4f7'; g.lineWidth = 2; g.beginPath(); g.arc(X(x), Y(y), 8, 0, 2 * Math.PI); g.moveTo(X(x) - 12, Y(y)); g.lineTo(X(x) + 12, Y(y)); g.moveTo(X(x), Y(y) - 12); g.lineTo(X(x), Y(y) + 12); g.stroke(); }
    box(s.free); box(s.car, s.now - s.car.heard > 0.3 ? '#eb6263' : '#338ced');
    const quiet = s.now - s.car.heard;
    if (quiet > 0.3 && s.now > 1) { const right = X(s.car.x) > W - 190; g.font = '14px "JetBrains Mono", monospace'; g.fillStyle = '#f2f4f7'; g.textAlign = right ? 'right' : 'left'; g.fillText(`no answer for ${quiet.toFixed(1)} s`, X(s.car.x) + (right ? -16 : 16), Y(s.car.y) - 12); }
    g.font = '13px Barlow, sans-serif'; g.textAlign = 'left'; g.fillStyle = '#c9ced6'; if (this.on && s.now < 8) g.fillText('Click where it should drive', 12, 20);
  }
}
const steering = new SteeringRun();
$('cs-run').addEventListener('click', () => steering.on ? steering.stop() : steering.start());
