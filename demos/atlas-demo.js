// Scenario library demo (v2.10 to v2.13): downloads a traced city file once and
// makes channels from it with py/atlas_demos.py.
(() => {
  const { lineChart, heatmap } = window.PGCharts;
  const $ = id => document.getElementById(id);
  const num = id => parseFloat($(id).value);
  const FILE = '../data/atlas/san-francisco-demo.pgs';
  let loaded = false;

  async function ensureFile(py) {
    if (loaded) return;
    document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Downloading the scenario file…');
    const buf = new Uint8Array(await (await fetch(FILE)).arrayBuffer());
    py.FS.writeFile('/home/pyodide/atlas-demo.pgs', buf);
    py.runPython('import atlas_demos');
    loaded = true;
  }

  // top view of buildings and the paths of one user
  function rayView(host, r) {
    host.innerHTML = '';
    const W = 640, H = 420, m = 24, NS = 'http://www.w3.org/2000/svg';
    const xs = r.x.filter(v => v != null), ys = r.y.filter(v => v != null);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const s = Math.min((W - 2 * m) / (x1 - x0), (H - 2 * m) / (y1 - y0));
    const ox = (W - s * (x1 - x0)) / 2, oy = (H - s * (y1 - y0)) / 2;
    const X = v => ox + (v - x0) * s, Y = v => H - oy - (v - y0) * s;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('class', 'chart'); svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Top view of the paths of the probe user');
    const add = (tag, at) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); svg.appendChild(e); return e; };
    add('rect', { x: 0, y: 0, width: W, height: H, fill: '#0f1216' });
    r.polys.forEach(([px, py]) => add('polygon', { points: px.map((v, i) => X(v) + ',' + Y(py[i])).join(' '), fill: '#2a3038', stroke: '#596270', 'stroke-width': 0.6 }));
    const col = { 0: '#ffffff', 1: '#fbb315', 2: '#e5484d', 3: '#8e6cf0', 4: '#30a46c' };
    r.probe.rays.slice().reverse().forEach(([px, py, k]) => add('polyline', { points: px.map((v, i) => X(v) + ',' + Y(py[i])).join(' '), fill: 'none', stroke: col[k] || '#9aa3ae', 'stroke-width': k === 0 ? 2 : 1.1, 'stroke-opacity': 0.85 }));
    r.sites.forEach((p, i) => { add('path', { d: `M${X(p[0])},${Y(p[1]) - 7} l6,11 h-12 z`, fill: i === r.probe.tx ? '#338ced' : '#9aa3ae' }); });
    const u = r.probe.pos; add('circle', { cx: X(u[0]), cy: Y(u[1]), r: 5, fill: '#30a46c', stroke: '#0a0c0f', 'stroke-width': 2 });
    host.appendChild(svg);
    const note = document.createElement('p'); note.className = 'tick'; note.style.margin = '6px 0 0';
    note.textContent = `Probe user ${r.probe.i} of ${r.probe.n} with paths (ranked by number of paths), served by base station ${r.probe.tx + 1} (blue triangle): ${r.probe.rays.length} paths.`;
    host.appendChild(note);
  }

  const b = $('at-run');
  if (!b) return;
  b.addEventListener('click', async () => {
    const label = b.textContent; b.textContent = 'Running…'; b.disabled = true;
    try {
      await new Promise(ok => setTimeout(ok, 30));
      const py = await window.propagonRuntime();
      await ensureFile(py);
      const kw = { carrier_ghz: num('at-f'), bs: $('at-bs').value, rows: num('at-r'), cols: num('at-c'), polarization: $('at-p').value,
        subcarriers: num('at-k'), spacing_khz: num('at-s'), kinds: $('at-kind').value, max_order: num('at-o'), users: num('at-u'),
        weight: $('at-w').value, probe: num('at-i') };
      py.globals.set('_kw', py.toPy(kw));
      const r = JSON.parse(py.runPython('import json; json.dumps(atlas_demos.atlas_demo(**_kw))'));
      document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = `Propagon ${r.version} running in your browser (Pyodide + NumPy).`);
      const kp = [[(r.bytes / 1e6).toFixed(1) + ' MB', 'scenario file'], [r.n_buildings, 'buildings'], [r.n_grid, 'grid users'], [r.n_bs, 'base stations'],
        [r.n_paths_file.toLocaleString(), 'stored paths'], [r.carriers.join(' and ') + ' GHz', 'stored carriers'],
        [r.shape.join(' × '), 'channel tensor H'], [r.ms_gen + ' ms', 'generate (open ' + r.ms_open + ' ms)'],
        [r.los + ' %', 'users in line of sight'], [r.active + ' %', 'users with paths'], [r.ppl, 'paths per link'],
        [r.ds_ns == null ? 'n/a' : r.ds_ns + ' ns', 'median delay spread']];
      $('at-kpi').innerHTML = kp.map(([v, l]) => `<span><b>${v}</b>${l}</span>`).join('');
      heatmap($('at-c1'), { z: r.z, x: r.x, y: r.y, xLabel: 'East (m)', yLabel: 'North (m)', unit: 'dB', floor: 70, polys: r.polys,
        points: { x: r.users.x, y: r.users.y, name: 'sampled users' }, nullLabel: 'inside a building or no path', height: 420 });
      rayView($('at-c2'), r);
      const t0 = Math.min(...r.probe.pdp_t), t1 = Math.max(...r.probe.pdp_t);
      lineChart($('at-c3'), { xLabel: 'Delay (ns)', yLabel: 'Path gain (dB)', unit: 'dB', xRange: [t0 - 0.05 * (t1 - t0) - 1, t1 + 0.05 * (t1 - t0) + 1], series: [{ name: 'paths', x: r.probe.pdp_t, y: r.probe.pdp_p, stems: true }] });
      if (r.probe.H.length && r.probe.f_mhz.length) {
        const ports = r.probe.H.map((_, i) => i + 1);
        heatmap($('at-c4'), { z: r.probe.H, x: r.probe.f_mhz, y: ports, xLabel: 'Subcarrier offset (MHz)', yLabel: 'Base-station antenna port', unit: 'dB', floor: 40, height: 420 });
      }
    } catch (e) {
      console.error(e);
      document.querySelectorAll('[data-runtime-status]').forEach(x => x.textContent = 'Error: ' + e.message);
    } finally { b.textContent = label; b.disabled = false; }
  });
})();
