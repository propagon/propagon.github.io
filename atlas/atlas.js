// The scenario library browser: world map, filters, table and a detail panel,
// from data/atlas/library.json (written by propagon.atlas.make_library_index) and the
// community places of data/atlas/community.json (listed after tools/check_community.py).
// A link to /atlas/#<name> opens that place.
(() => {
  const $ = id => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const W = 1200, H = 600;
  const X = lon => (lon + 180) / 360 * W, Y = lat => (90 - lat) / 180 * H;   // equirectangular
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const mb = b => (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + ' MB';
  const pct = v => v == null ? '–' : Math.round(100 * v) + ' %';
  // where the heights of a place's buildings come from (library 3 on): the share of each source, largest first
  const SOURCES = { '': 'the map', unknown: 'the map', height: 'the map', levels: 'the map', 'eubucco-0.1': 'EUBUCCO',
    'open-buildings-2023': 'Google Open Buildings', 'place-median': 'the median of the place', assumed: 'assumed 10 m' };
  const heights = hs => {
    const by = {};
    Object.entries(hs || {}).forEach(([k, v]) => { const n = SOURCES[k] || (k.startsWith('plateau') ? 'PLATEAU' : k); by[n] = (by[n] || 0) + (+v || 0); });
    return Object.entries(by).filter(([, v]) => v >= 0.005).sort((a, b) => b[1] - a[1]).map(([n, v]) => `${Math.round(100 * v)} % ${esc(n)}`).join(', ');
  };
  const envName = e => ({ 'dense-urban': 'dense urban', 'indoor-office': 'indoor office', 'indoor-factory': 'indoor factory' }[e] || e || '');
  const person = n => { const m = /^([^,]+),\s*([^,]+)$/.exec(String(n || '')); return m ? m[2] + ' ' + m[1] : String(n || ''); };  // Zenodo writes "Last, First"
  const https = u => /^https:\/\//.test(String(u || '')) ? u : null;     // links from the indexes: web addresses only
  const file = (part, name) => `../data/atlas/${part}/${name.split('/').map(encodeURIComponent).join('/')}.json`;  // community/<name>: a folder
  let lib = null, libs = [], all = [], shown = [], sel = null, svg = null, tip = null;
  const STEP = 50;                       // table rows shown at first, and added per click
  let limit = STEP;

  function svgEl(tag, at, parent) { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); if (parent) parent.appendChild(e); return e; }

  async function drawMap() {
    const host = $('a-map');
    svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'World map with one dot per scenario' }, host);
    svgEl('rect', { x: 0, y: 0, width: W, height: H, fill: '#05070a' }, svg);
    try {
      const land = await (await fetch('../data/atlas/world-land.json')).json();
      const g = svgEl('g', { fill: '#1b2027', stroke: '#2c333c', 'stroke-width': 0.6 }, svg);
      land.forEach(r => svgEl('polygon', { points: r.map(([x, y]) => X(x).toFixed(1) + ',' + Y(y).toFixed(1)).join(' ') }, g));
    } catch (e) { console.warn('no world map', e); }
    svgEl('g', { id: 'a-dots' }, svg);
    tip = document.createElement('div'); tip.className = 'tip'; host.appendChild(tip);
  }

  function drawDots() {
    const g = svg.querySelector('#a-dots'); g.innerHTML = '';
    const col = { 'dense-urban': '#3d7bff', urban: '#6fa3ff', suburban: '#30a46c', rural: '#fbb315', 'indoor-office': '#e5484d', 'indoor-factory': '#e76624', campus: '#8e6cf0' };
    shown.forEach(s => {
      if (s.lat == null || s.lon == null) return;
      const own = s.library === 'community';                 // community places: a light ring
      const c = svgEl('circle', { cx: X(s.lon), cy: Y(s.lat), r: sel === s.name ? 6 : own ? 4.4 : 3.6, fill: col[s.environment] || '#c9ced6', 'fill-opacity': 0.9,
        stroke: sel === s.name || own ? '#fff' : '#000', 'stroke-width': sel === s.name ? 2 : own ? 1.4 : 0.8, class: 'dot', tabindex: 0, 'aria-label': s.name }, g);
      c.addEventListener('mouseenter', ev => { tip.style.display = 'block'; tip.innerHTML = `<b>${esc(s.city)}</b> · ${esc(s.country)}<br>${esc(s.name)}${own ? ' · community' : ''}`; move(ev); });
      c.addEventListener('mousemove', move);
      c.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
      c.addEventListener('click', () => select(s.name));
      c.addEventListener('keydown', ev => { if (ev.key === 'Enter') select(s.name); });
    });
  }
  function move(ev) { const r = $('a-map').getBoundingClientRect(); tip.style.left = Math.min(ev.clientX - r.left + 12, r.width - 220) + 'px'; tip.style.top = (ev.clientY - r.top + 12) + 'px'; }

  function libRow(s) {
    if (s.library === 'community') {
      const c = s.credit || {}, doi = s.doi ? ` · cite DOI <a href="https://doi.org/${esc(s.doi)}">${esc(s.doi)}</a>` : '';
      const orcid = c.orcid ? ` · <a href="https://orcid.org/${esc(c.orcid)}">ORCID ${esc(c.orcid)}</a>` : '';
      const ghl = c.github ? ` · <a href="https://github.com/${esc(c.github)}">GitHub ${esc(c.github)}</a>` : '';
      return `<dt>Library</dt><dd>Community place${s.added ? ', listed ' + esc(s.added) : ''}${doi}</dd>
        <dt>Traced by</dt><dd>${esc(person(c.name))}${c.affiliation ? ', ' + esc(c.affiliation) : ''}${orcid}${ghl}</dd>
        <dt>Licence</dt><dd>${esc(s.license)}${(s.attribution || []).length ? '<br>' + s.attribution.map(esc).join('<br>') : ''}</dd>
        ${s.about ? `<dt>About</dt><dd>${esc(s.about)}</dd>` : ''}${s.status === 'replaced' ? `<dt>Note</dt><dd>Replaced${s.replaced_by ? ' by <code>community/' + esc(s.replaced_by) + '</code>' : ''}${s.reason ? ': ' + esc(s.reason) : ''}</dd>` : ''}`;
    }
    const l = libs.find(x => x.library === s.library) || (s.library ? null : lib);
    if (!l || !l.library) return '';
    const doi = l.doi ? ` · DOI <a href="https://doi.org/${esc(l.doi)}">${esc(l.doi)}</a>` : '';
    return `<dt>Library</dt><dd>${esc(l.title || l.library)}${doi}</dd>`;
  }

  // "São Paulo", "Zürich" and "Malmø" find the names, which are written without accents
  const plain = t => t.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[øłđıßæœ]/g, c => ({ ø: 'o', ł: 'l', đ: 'd', ı: 'i', ß: 'ss', æ: 'ae', œ: 'oe' })[c]);
  function filter() {
    const q = plain($('a-q').value.trim()), ct = $('a-cont').value, env = $('a-env').value, fc = $('a-fc').value;
    const lb = $('a-lib') ? $('a-lib').value : '';
    shown = all.filter(s => (!q || q.split(/\s+/).every(w => plain(`${s.name} ${s.city} ${s.country}`).includes(w)))
      && (!lb || s.library === lb)
      && (!ct || s.continent === ct) && (!env || s.environment === env)
      && (!fc || (s.carriers_ghz || []).some(c => Math.abs(c - Number(fc)) < 1e-6)));
    limit = STEP; drawDots(); table();
    $('a-note').textContent = `${shown.length} of ${all.length} scenarios match.`;
  }

  function table() {
    const list = shown.slice(0, limit);
    if (sel && !list.some(s => s.name === sel)) { const s = shown.find(x => x.name === sel); if (s) list.push(s); }
    const rest = shown.length - Math.min(limit, shown.length);
    $('a-more').hidden = rest <= 0;
    $('a-more-btn').textContent = `Show ${Math.min(STEP, rest)} more`;
    $('a-all-btn').textContent = `Show all ${shown.length}`;
    const rows = list.map(s => `<tr data-n="${esc(s.name)}" class="${sel === s.name ? 'sel' : ''}"><td><code>${esc(s.name)}</code></td><td>${esc(s.city)}</td><td>${esc(s.country)}</td><td>${esc(envName(s.environment))}</td>
      <td>${s.n_buildings ?? ''}</td><td>${s.users || (s.rx_sets && s.rx_sets.grid) || ''}</td><td>${pct((s.los_share || {})['28GHz'])}</td><td>${s.bytes ? mb(s.bytes) : ''}</td>
      <td>${https(s.url) ? `<a href="${esc(s.url)}" download>Download</a>` : ''}</td></tr>`).join('');
    $('a-rows').innerHTML = rows || '<tr><td colspan="9">No scenario matches.</td></tr>';
    $('a-rows').querySelectorAll('tr[data-n]').forEach(tr => tr.addEventListener('click', ev => { if (ev.target.tagName !== 'A') select(tr.dataset.n); }));
  }

  async function select(name, fromLink) {
    const s = all.find(x => x.name === name), d = $('a-detail');
    if (!s) return;
    sel = name; drawDots(); table();
    d.hidden = false;
    try { history.replaceState(null, '', '#' + name.split('/').map(encodeURIComponent).join('/')); } catch (e) { /* file: pages */ }
    const ml = s.main_link || ['bs', 'grid'], fcs = s.carriers_ghz || [28];
    const fc = fcs.reduce((a, b) => Math.abs(b - 28) < Math.abs(a - 28) ? b : a, fcs[0]);
    const le = Object.entries(s.los_share || {}).filter(([, v]) => v != null);
    const los = le.length && le.every(([, v]) => Math.abs(v - le[0][1]) < 1e-9) ? `${pct(le[0][1])} of users (the same at every carrier)`
      : le.map(([k, v]) => `${k.replace('GHz', ' GHz')}: ${pct(v)}`).join(', ');
    d.innerHTML = `<div><span class="cap">${s.library === 'community' ? 'community place · ' : ''}${esc(envName(s.environment))} · ${esc(s.continent)}</span><h3>${esc(s.city)}, ${esc(s.country)}</h3>
      <dl><dt>Name</dt><dd><code>${esc(s.name)}</code></dd><dt>Centre</dt><dd>${s.lat.toFixed(4)}, ${s.lon.toFixed(4)}</dd>
      <dt>Area</dt><dd>${s.radius_m ? (2 * s.radius_m) + ' m square' : ''}</dd><dt>Buildings</dt><dd>${s.n_buildings ?? ''} (${s.n_triangles ?? ''} triangles)</dd>${s.height_sources ? `<dt>Heights</dt><dd>${heights(s.height_sources)} · <a href="../docs/scenario-library/#heights">sources</a></dd>` : ''}
      <dt>Devices</dt><dd>${Object.entries(s.tx_sets || {}).map(([k, v]) => v + ' ' + k).join(', ')} → ${Object.entries(s.rx_sets || {}).map(([k, v]) => v + ' ' + k).join(', ')}</dd>
      <dt>Carriers</dt><dd>${(s.carriers_ghz || []).join(', ')} GHz</dd><dt>Paths</dt><dd>${(s.n_paths || 0).toLocaleString()}</dd>
      <dt>Line of sight</dt><dd>${los}</dd><dt>File</dt><dd>${s.bytes ? mb(s.bytes) : ''}${https(s.url) ? ` · <a href="${esc(s.url)}" download>download</a>` : ''}</dd>
      <dt>SHA-256</dt><dd><code style="font-size:12px">${esc((s.sha256 || '').slice(0, 32))}…</code></dd>${libRow(s)}</dl>
      <pre><code>from propagon import atlas
sc = atlas.load("${esc(s.name)}")
p = sc.paths("${esc(ml[0])}", "${esc(ml[1])}", ${esc(fc)}e9)</code></pre></div><div><div class="aview" role="group" aria-label="View of the scenario">
      <button type="button" data-v="top">Top view</button><button type="button" data-v="3d">3D view</button></div><div class="prev" id="a-prev"></div></div>`;
    d.querySelectorAll('.aview button').forEach(b => b.addEventListener('click', () => {
      try { localStorage.setItem('atlas-view', b.dataset.v); } catch (e) { /* private browsing */ }
      figure(name);
    }));
    figure(name);
    if (fromLink) d.scrollIntoView({ block: 'start' });
  }

  // the top view, or the 3D view (atlas3d.js) where the browser can draw it: wide screens start in 3D
  function viewMode() {
    try { const v = localStorage.getItem('atlas-view'); if (v === 'top' || v === '3d') return v; } catch (e) { /* private browsing */ }
    return matchMedia('(min-width: 861px)').matches ? '3d' : 'top';
  }

  async function figure(name) {
    const host = $('a-prev'), mode = viewMode();
    if (!host) return;
    document.querySelectorAll('.aview button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === mode)));
    let note = '';
    if (mode === '3d' && window.Atlas3D) {
      host.innerHTML = '<p class="anote">Loading the 3D view…</p>';
      try { await window.Atlas3D.show(host, name); return; }
      catch (e) { if (!host.isConnected) return; note = e.message; }
    }
    try {
      const pv = await (await fetch(file('preview', name))).json();
      if (!host.isConnected) return;
      preview(host, pv);
      if (note) host.insertAdjacentHTML('afterbegin', `<p class="anote" style="margin:0 0 8px">${esc(note)} The top view instead:</p>`);
    } catch (e) { if (host.isConnected) host.innerHTML = '<p class="anote">No preview for this scenario yet.</p>'; }
  }

  // buildings, base stations and a path-gain map at 28 GHz (preview JSON from tools/build_atlas_site.py)
  function preview(host, pv) {
    const S = 420, pad = 10, R = pv.half;
    const P = v => pad + (v + R) / (2 * R) * (S - 2 * pad), Q = v => S - pad - (v + R) / (2 * R) * (S - 2 * pad);
    const s = svgEl('svg', { viewBox: `0 0 ${S} ${S}`, role: 'img', 'aria-label': 'Top view with the path gain map' });
    if (pv.map) {
      const ny = pv.map.length, nx = pv.map[0].length, cw = (S - 2 * pad) / nx, ch = (S - 2 * pad) / ny;
      const lo = pv.lo, hi = pv.hi;
      pv.map.forEach((row, i) => row.forEach((v, j) => { if (v == null) return;
        const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo))), c = [Math.round(16 + 191 * t), Math.round(46 + 180 * t), Math.round(102 + 153 * t)];
        svgEl('rect', { x: pad + j * cw, y: S - pad - (i + 1) * ch, width: cw + 0.3, height: ch + 0.3, fill: `rgb(${c})` }, s); }));
    }
    pv.polys.forEach(([px, py]) => svgEl('polygon', { points: px.map((v, i) => P(v).toFixed(1) + ',' + Q(py[i]).toFixed(1)).join(' '), fill: '#2a3038', stroke: '#596270', 'stroke-width': 0.5 }, s));
    pv.bs.forEach(b => svgEl('path', { d: `M${P(b[0])},${Q(b[1]) - 7} l6,11 h-12 z`, fill: '#fbb315', stroke: '#000', 'stroke-width': 1 }, s));
    host.innerHTML = ''; host.appendChild(s);
    const n = document.createElement('p'); n.className = 'anote'; n.style.marginTop = '8px';
    n.textContent = `Path gain at 28 GHz from the best base station (gold), ${pv.lo} to ${pv.hi} dB; grey: buildings.`; host.appendChild(n);
  }

  (async () => {
    await drawMap();
    try { lib = await (await fetch('../data/atlas/library.json')).json(); }
    catch (e) { $('a-rows').innerHTML = '<tr><td colspan="9">The library index could not be loaded.</td></tr>'; return; }
    all = Object.entries(lib.scenarios || {}).map(([name, e]) => {
      const base = e.base_url || lib.base_url || '';
      return Object.assign({}, e, { name, url: base ? base.replace(/\/$/, '') + '/' + (e.file || name + '.pgs') : null });
    });
    libs = lib.libraries || [];
    let own = [];
    try {
      const c = await fetch('../data/atlas/community.json');
      if (c.ok) own = Object.entries((await c.json()).scenarios || {}).filter(([, e]) => e && e.status !== 'withdrawn')
        .map(([n, e]) => Object.assign({}, e, { name: 'community/' + n, library: 'community', url: https(e.url) }));
    } catch (e) { console.warn('no community places', e); }
    all = all.concat(own);
    if (libs.length > 1 || own.length) {
      $('a-cont').parentElement.insertAdjacentHTML('beforebegin', '<label>Library<select id="a-lib"><option value="">all</option></select></label>');
      libs.forEach(l => $('a-lib').insertAdjacentHTML('beforeend', `<option value="${esc(l.library)}">${esc(String(l.library).replace(/^atlas-/, 'Library '))} (${all.filter(x => x.library === l.library).length})</option>`));
      if (own.length) $('a-lib').insertAdjacentHTML('beforeend', `<option value="community">Community (${own.length})</option>`);
      $('a-lib').addEventListener('input', filter);
    }
    const uniq = k => [...new Set(all.map(s => s[k]).filter(Boolean))].sort();
    uniq('continent').forEach(c => $('a-cont').insertAdjacentHTML('beforeend', `<option>${esc(c)}</option>`));
    uniq('environment').forEach(c => $('a-env').insertAdjacentHTML('beforeend', `<option value="${esc(c)}">${esc(envName(c))}</option>`));
    [...new Set(all.flatMap(s => s.carriers_ghz || []))].sort((a, b) => a - b).forEach(c => $('a-fc').insertAdjacentHTML('beforeend', `<option value="${c}">${c} GHz</option>`));
    const countries = new Set(all.map(s => s.country)).size, cont = new Set(all.map(s => s.continent)).size;
    const tot = all.reduce((a, s) => a + (s.bytes || 0), 0), paths = all.reduce((a, s) => a + (s.n_paths || 0), 0);
    $('a-stats').innerHTML = [[all.length, 'scenarios'], [countries, 'countries'], [cont, 'continents'], [paths.toLocaleString(), 'traced paths'], [(tot / 1e9).toFixed(1) + ' GB', 'in total']]
      .concat(own.length ? [[own.length, 'from the community']] : [])
      .map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');
    ['a-q', 'a-cont', 'a-env', 'a-fc'].forEach(id => $(id).addEventListener('input', filter));
    $('a-more-btn').addEventListener('click', () => { limit += STEP; table(); });
    $('a-all-btn').addEventListener('click', () => { limit = Infinity; table(); });
    filter();
    let want = '';
    try { want = decodeURIComponent(location.hash.slice(1)); } catch (e) { /* not a name */ }
    if (want) select(want, true);
  })();
})();
