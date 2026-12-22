// Network stack page: wires the demo controls to py/stack_demos.py.
const { lineChart } = window.PGCharts;
const $ = id => document.getElementById(id);
const num = id => parseFloat($(id).value);
let stackReady = null, tableReady = null;
// the RRC messages of TS 38.331 (160 KB compressed) load with the first demo that needs them
const WITH_RRC = new Set(['connect', 'sleeping', 'moving']);
async function loadMessages(py) {
  const file = 'propagon/stack/data/rrc_asn1.json', r = await fetch(new URL('../py/' + file, location.href));
  if (!r.ok) throw new Error('could not load the message table');
  py.FS.writeFile('/home/pyodide/' + file, await r.text());
}
async function stackCall(fn, kwargs) {
  const py = await window.propagonRuntime();
  if (WITH_RRC.has(fn)) { tableReady = tableReady || loadMessages(py); try { await tableReady; } catch (e) { tableReady = null; throw e; } }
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
const LINE = { block: '#c9ced6', message: '#c9ced6', lost: '#eb6263', sr: '#9aa3ae', grant: '#9aa3ae', preamble: '#9aa3ae', response: '#9aa3ae' };
const SOLID = new Set(['block', 'message', 'lost']);
function ladder(e) {
  // user on the left, network on the right; an arrow shows who sends
  const W = matchMedia('(max-width:760px)').matches ? 74 : 190, a = 6, b = W - 6, y = 11, rails = `<path d="M${a} 0V22M${b} 0V22" stroke="#3a4048" stroke-width="1"/>`;
  let mark = '';
  if (LINE[e.kind]) {
    const up = e.dir === 'UL', x0 = up ? a : b, x1 = up ? b : a, s = up ? 1 : -1, c = LINE[e.kind], end = e.kind === 'lost' ? W / 2 : x1;
    mark = `<path d="M${x0 + 3 * s} ${y}H${end - (e.kind === 'lost' ? 10 * s : 2 * s)}" stroke="${c}" stroke-width="2" ${SOLID.has(e.kind) ? '' : 'stroke-dasharray="3 3"'}/>` +
      (e.kind === 'lost' ? `<path d="M${end - 5} ${y - 5}l10 10m0 -10l-10 10" stroke="${c}" stroke-width="2"/>`
        : `<path d="M${end - 8 * s} ${y - 4}L${end - 1 * s} ${y}L${end - 8 * s} ${y + 4}" fill="none" stroke="${c}" stroke-width="2"/>`);
  } else {
    // something that happens at one end: timers of the receiver and arriving packets at the far end, new packets at the near end
    const far = e.dir === 'UL' ? b : a, near = e.dir === 'UL' ? a : b;
    const at = e.kind === 'phone' ? a : e.kind === 'packet' || /transmitter|user has data|too old/.test(e.text) ? near : far;
    mark = e.kind === 'phone' ? `<circle cx="${at}" cy="${y}" r="4.5" fill="#0a0c0f" stroke="${e.bad ? '#eb6263' : '#d5dae1'}" stroke-width="2"/>`
      : e.kind === 'timer' ? `<circle cx="${at}" cy="${y}" r="5" fill="#0a0c0f" stroke="#d5dae1" stroke-width="1.5"/><path d="M${at} ${y - 3}V${y}H${at + 2.5}" fill="none" stroke="#d5dae1" stroke-width="1.2"/>`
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

// ---- connection control ----
const HEAD = (time, what) => `<div class="row hd"><span class="t" style="font:inherit">${time}</span><span style="display:flex;justify-content:space-between"><span>Phone</span><span><span class="long">Network</span><span class="short">Net</span></span></span><span>What happens<span class="long"> (${what})</span></span></div>`;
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
