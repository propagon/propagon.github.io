/* /atlas/: the 3D view of one scenario.

   Its data, data/atlas/scene/<name>.json, comes from tools/build_atlas_site.py:
   buildings with their heights and materials, the hills where a place has them,
   the base stations, the 28 GHz path-gain map from the best base station and the
   strongest paths to sample users about 20 m apart. It is drawn by the site's own
   WebGL 2 viewer, the one of the live twin (py/propagon/twin/data/view3d.js),
   which is loaded the first time a 3D view opens. Metres, x east, y north, z up. */
(function () {
  'use strict';
  const RAD = Math.PI / 180;
  const VIEWER = '../py/propagon/twin/data/view3d.js';
  // the colours of the film's key above (line of sight, reflection, diffraction) and two more
  const KINDS = [['Line of sight', [1, 1, 1]], ['Reflection', [0.357, 0.62, 1]], ['Diffraction', [1, 0.435, 0.671]],
    ['Through walls', [0.7, 0.53, 1]], ['Scattering', [0.24, 0.84, 0.71]]];
  const GOLD = [0.984, 0.702, 0.082];
  const ramp = t => [(16 + 191 * t) / 255, (46 + 180 * t) / 255, (102 + 153 * t) / 255];      // as the top view
  const css = c => `rgb(${c.map(v => Math.round(255 * v)).join(',')})`;
  const minus = n => String(n).replace('-', '\u2212');
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const LEVELS = 64;                                       // colours of the path-gain map

  function matColor(name) {
    const n = String(name || '').toLowerCase();
    // darker than the live twin's buildings, so that the map in the streets stands out
    for (const [re, c] of [[/glass/, [0.3, 0.4, 0.52]], [/brick/, [0.47, 0.34, 0.3]], [/wood/, [0.46, 0.38, 0.29]],
      [/metal|steel/, [0.46, 0.49, 0.54]], [/marble|stone/, [0.49, 0.47, 0.44]]]) if (re.test(n)) return c;
    return [0.37, 0.4, 0.44];
  }

  function unpack(s, T) {
    const b = atob(s || ''), u = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
    return new T(u.buffer);
  }

  // ------------------------------------------------------------------ the file
  function decode(d) {
    const S = { half: d.half, fc: d.fc_ghz, ground: d.ground || 0 };
    // hills: the triangles the ray tracer used (each cell split from its south-west to its north-east corner)
    if (d.t && d.t.nx > 1 && d.t.ny > 1) {
      const t = d.t, z = unpack(t.z, Int16Array), Z = (i, j) => z[i * t.nx + j] / 10;
      let lo = Infinity, hi = -Infinity;
      for (const v of z) { if (v < lo) lo = v; if (v > hi) hi = v; }
      const at = (x, y) => {
        const fx = Math.min(Math.max((x - t.x0) / t.dx, 0), t.nx - 1 - 1e-9), fy = Math.min(Math.max((y - t.y0) / t.dy, 0), t.ny - 1 - 1e-9);
        const j = Math.floor(fx), i = Math.floor(fy), u = fx - j, v = fy - i;
        const a = Z(i, j), b = Z(i, j + 1), c = Z(i + 1, j), e = Z(i + 1, j + 1);
        return u >= v ? a + u * (b - a) + v * (e - b) : a + v * (c - a) + u * (e - c);
      };
      S.terrain = { t, Z, at, lo: lo / 10, hi: hi / 10 };
    }
    const height = S.terrain ? S.terrain.at : () => S.ground;
    S.height = height;

    const B = d.b, cnt = unpack(B.cnt, Uint16Array), xy = unpack(B.xy, Int16Array), base = unpack(B.base, Int16Array),
      hh = unpack(B.h, Uint16Array), wall = unpack(B.wall, Uint8Array), roof = unpack(B.roof, Uint8Array);
    const mats = (d.mats || []).map(matColor), sink = S.terrain ? 1.5 : 0;   // on a slope the walls go on into the ground
    S.buildings = [];
    for (let i = 0, o = 0; i < B.n; i++) {
      const outline = [];
      for (let k = 0; k < cnt[i]; k++, o++) outline.push([xy[2 * o] / 10, xy[2 * o + 1] / 10]);
      if (outline.length < 3) continue;
      const w = mats[wall[i]] || matColor(''), r = (mats[roof[i]] || w).map(x => Math.min(1, x * 1.12));
      S.buildings.push({ id: 'b' + i, outline, base: base[i] / 10 - sink, height: hh[i] / 10 + sink, tall: hh[i] / 10, color: w, roof: r });
    }
    S.byId = Object.fromEntries(S.buildings.map(b => [b.id, b]));

    S.bs = (d.bs || []).map(p => p.slice(0, 3));
    S.foot = d.foot || S.bs.map(p => height(p[0], p[1]));

    const U = d.u, uxyz = unpack(U.xyz, Int16Array), ub = unpack(U.bs, Uint8Array), un = unpack(U.cnt, Uint8Array);
    const P = d.p, pk = unpack(P.kind, Uint8Array), pg = unpack(P.gain, Int16Array), pd = unpack(P.delay, Float32Array),
      pn = unpack(P.npt, Uint8Array), pxyz = unpack(P.xyz, Int16Array);
    S.users = [];
    for (let i = 0, j = 0, o = 0; i < U.n; i++) {
      const paths = [];
      for (let k = 0; k < un[i]; k++, j++) {
        const pts = [];
        for (let m = 0; m < pn[j]; m++, o++) pts.push([pxyz[3 * o] / 10, pxyz[3 * o + 1] / 10, pxyz[3 * o + 2] / 10]);
        paths.push({ k: pk[j], g: pg[j] / 10, t: pd[j], pts });
      }
      S.users.push({ id: 'u' + i, xyz: [uxyz[3 * i] / 10, uxyz[3 * i + 1] / 10, uxyz[3 * i + 2] / 10], b: ub[i], paths });
    }

    const m = d.map;
    S.map = { x0: m.x0, y0: m.y0, d: m.d, nx: m.nx, ny: m.ny, lo: m.lo, hi: m.hi, v: unpack(m.v, Uint8Array) };
    return S;
  }

  // path gain (dB) of the map cell under a point, or null
  function gainAt(S, x, y) {
    const m = S.map, ix = Math.round((x - m.x0) / m.d), iy = Math.round((y - m.y0) / m.d);
    if (ix < 0 || iy < 0 || ix >= m.nx || iy >= m.ny) return null;
    const q = m.v[iy * m.nx + ix];
    return q ? m.lo + (q - 1) / 254 * (m.hi - m.lo) : null;
  }

  // ------------------------------------------------------------------ what the viewer draws
  function terrainMesh(S, floor) {
    const { t, Z } = S.terrain, v = [], X = j => t.x0 + j * t.dx, Y = i => t.y0 + i * t.dy;
    for (let i = 0; i < t.ny - 1; i++) for (let j = 0; j < t.nx - 1; j++) {
      const a = [X(j), Y(i), Z(i, j)], b = [X(j + 1), Y(i), Z(i, j + 1)], c = [X(j), Y(i + 1), Z(i + 1, j)], e = [X(j + 1), Y(i + 1), Z(i + 1, j + 1)];
      v.push(...a, ...b, ...e, ...a, ...e, ...c);
    }
    // the sides down to the flat ground around the place
    const side = (p, q) => v.push(...p, ...q, q[0], q[1], floor, ...p, q[0], q[1], floor, p[0], p[1], floor);
    for (let j = 0; j < t.nx - 1; j++) {
      side([X(j), Y(0), Z(0, j)], [X(j + 1), Y(0), Z(0, j + 1)]);
      side([X(j), Y(t.ny - 1), Z(t.ny - 1, j)], [X(j + 1), Y(t.ny - 1), Z(t.ny - 1, j + 1)]);
    }
    for (let i = 0; i < t.ny - 1; i++) {
      side([X(0), Y(i), Z(i, 0)], [X(0), Y(i + 1), Z(i + 1, 0)]);
      side([X(t.nx - 1), Y(i), Z(i, t.nx - 1)], [X(t.nx - 1), Y(i + 1), Z(i + 1, t.nx - 1)]);
    }
    return { id: 'terrain', tri: new Float32Array(v), color: [0.15, 0.17, 0.19] };
  }

  // the path-gain map on the ground, one mesh for each of its colours
  function mapMeshes(S) {
    const m = S.map, h = m.d / 2, lift = S.terrain ? 0.45 : 0.2, out = Array.from({ length: LEVELS }, () => []);
    const z = (x, y) => S.height(x, y) + lift;
    for (let iy = 0; iy < m.ny; iy++) for (let ix = 0; ix < m.nx; ix++) {
      const q = m.v[iy * m.nx + ix];
      if (!q) continue;
      const x = m.x0 + ix * m.d, y = m.y0 + iy * m.d, k = Math.min(LEVELS - 1, Math.floor((q - 1) / 255 * LEVELS)), o = out[k];
      const c = [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]].map(p => [p[0], p[1], z(p[0], p[1])]);
      if (S.terrain) {                                     // four triangles about the middle follow the slope closely
        const mid = [x, y, z(x, y)];
        for (let s = 0; s < 4; s++) o.push(...mid, ...c[s], ...c[(s + 1) % 4]);
      } else o.push(...c[0], ...c[1], ...c[2], ...c[0], ...c[2], ...c[3]);
    }
    return out.map((v, k) => ({ id: 'map', tri: new Float32Array(v), color: ramp((k + 0.5) / LEVELS) })).filter(x => x.tri.length);
  }

  function pathLines(S, u) {
    const lines = [], g0 = u.paths.length ? u.paths[0].g : 0, from = S.bs[u.b];
    if (!from) return lines;
    for (const p of u.paths) {
      const r = Math.max(0, Math.min(1, 1 + (p.g - g0) / 30)), col = (KINDS[p.k] || KINDS[0])[1], pts = [from, ...p.pts, u.xyz];
      for (let i = 0; i + 1 < pts.length; i++) lines.push({ a: pts[i], b: pts[i + 1], color: [...col, 0.55 + 0.45 * r], width: 1.6 + 2.6 * r });
    }
    return lines;
  }

  // a user whose paths show a little of everything, not far from the middle nor too near its base station
  function firstUser(S) {
    let best = null, score = -Infinity;
    for (const u of S.users) {
      const b = S.bs[u.b];
      if (!u.paths.length || !b) continue;
      const kinds = new Set(u.paths.map(p => p.k)).size, r = Math.hypot(u.xyz[0], u.xyz[1]), far = Math.hypot(u.xyz[0] - b[0], u.xyz[1] - b[1]);
      const s = kinds + (u.paths[0].k !== 0 ? 1 : 0) + (u.paths.length >= 3 ? 1 : 0) - r / 200 - Math.abs(far - 0.55 * S.half) / (0.4 * S.half);
      if (s > score) { score = s; best = u; }
    }
    return best;
  }

  // ------------------------------------------------------------------ the page around the viewer
  let viewer = null;                                       // loading the viewer, once
  function loadViewer() {
    if (window.PropagonView3D) return Promise.resolve();
    return viewer || (viewer = new Promise((ok, fail) => {
      const s = document.createElement('script');
      s.src = VIEWER; s.async = true;
      s.onload = () => ok();
      s.onerror = () => { viewer = null; fail(new Error('The 3D viewer could not be loaded.')); };
      document.head.appendChild(s);
    }));
  }

  // one viewer for the page: browsers allow only a few drawing contexts, so it moves from place to place
  let stage = null;
  function makeStage() {
    const el = document.createElement('div');
    el.className = 'a3';
    el.innerHTML = `<div class="a3view"><div class="a3read" aria-live="off"></div>
      <div class="a3btn"><button type="button" data-act="map" aria-pressed="true">Map</button><button type="button" data-act="top">From above</button><button type="button" data-act="reset">Reset</button></div></div>
      <div class="a3key"></div><p class="anote a3help">${matchMedia('(pointer: coarse)').matches
    ? 'Drag sideways to turn, use two fingers to zoom and move. Tap the ground for the paths to the nearest user; the dots are users 20 m apart.'
    : 'Drag to turn, right-drag or Shift-drag to move, click and then scroll to zoom. Click the ground for the paths to the nearest user; the dots are users 20 m apart. Keys: arrows turn, + and − zoom.'}</p>
      <div class="a3info" aria-live="polite"></div>`;
    const host = el.querySelector('.a3view');
    const v = new window.PropagonView3D(host, { colors: { back: [0.02, 0.027, 0.039], ground: [0.043, 0.051, 0.063] } });
    if (!v.gl) throw new Error('This browser cannot draw in 3D (WebGL 2).');
    const st = { el, v, S: null, sel: null, showMap: true };
    pointer(st);
    el.querySelector('.a3btn').addEventListener('click', e => {
      const b = e.target.closest('button');
      if (!b || !st.S) return;
      if (b.dataset.act === 'map') { st.showMap = !st.showMap; b.setAttribute('aria-pressed', st.showMap); scene(st); }
      else if (b.dataset.act === 'top') home(st, 89.9, false, -90);            // north up, as the top view
      else home(st);
    });
    return st;
  }

  function home(st, tilt, now, az) {
    const S = st.S, zc = S.terrain ? (S.terrain.lo + S.terrain.hi) / 2 : S.ground;
    st.v.look([0, 0, zc], 1.12 * S.half, { az: (az == null ? -112 : az) * RAD, tilt: (tilt || 46) * RAD, now });
  }

  function scene(st) {
    const S = st.S, v = st.v, meshes = [];
    if (S.terrain) meshes.push(terrainMesh(S, S.terrain.lo - 0.6));
    if (st.showMap) meshes.push(...mapMeshes(S));
    v.setStatic(S.buildings, meshes);
    things(st);
  }

  function things(st) {
    const S = st.S, u = st.sel;
    st.v.setThings([], S.users.map(x => x === u ? { id: x.id, x: x.xyz[0], y: x.xyz[1], z: x.xyz[2], color: [1, 1, 1], size: 9 }
      : { id: x.id, x: x.xyz[0], y: x.xyz[1], z: x.xyz[2], color: [0.82, 0.87, 0.95], alpha: 0.28, size: 1.5 }),
    S.bs.map((p, i) => ({ id: 'bs' + i, position: p, azimuth: 0, tilt: 0, width: 360, color: GOLD, alpha: 1, foot: S.foot[i], strong: !!u && u.b === i })));
    st.v.setLines('paths', u ? pathLines(S, u) : []);
    info(st);
  }

  function info(st) {
    const S = st.S, u = st.sel, box = st.el.querySelector('.a3info');
    if (!u) { box.innerHTML = ''; return; }
    const f = n => minus((Math.round(n * 10) / 10).toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 }));
    const [x, y] = u.xyz.map(Math.round), where = `${Math.abs(x)} m ${x < 0 ? 'west' : 'east'}, ${Math.abs(y)} m ${y < 0 ? 'south' : 'north'} of the centre`;
    const rows = u.paths.map(p => `<tr><td><i style="background:${css((KINDS[p.k] || KINDS[0])[1])}"></i>${esc((KINDS[p.k] || KINDS[0])[0])}</td>
      <td>${p.pts.length}</td><td>${f(p.g)} dB</td><td>${f(p.t)} ns</td></tr>`).join('');
    box.innerHTML = `<p><b>User ${where}</b>: the ${u.paths.length === 1 ? 'strongest path' : u.paths.length + ' strongest paths'}
      at ${S.fc} GHz from base station ${u.b + 1}, the one it hears best.</p>
      <table><thead><tr><th>Path</th><th>Interactions</th><th>Gain</th><th>Delay</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  function key(st) {
    const S = st.S, m = S.map, stops = [0, 0.25, 0.5, 0.75, 1].map(t => css(ramp(t))).join(',');
    st.el.querySelector('.a3key').innerHTML = `<span class="a3ramp"><i style="background:linear-gradient(90deg,${stops})"></i>${minus(m.lo)} to ${minus(m.hi)} dB, path gain at ${S.fc} GHz from the best base station</span>
      <span class="a3kinds">${KINDS.filter((k, i) => i !== 3 || S.users.some(u => u.paths.some(p => p.k === 3))).map(([n, c]) => `<span><i style="background:${css(c)}"></i>${esc(n)}</span>`).join('')}<span><i class="a3bs"></i>Base station</span></span>`;
  }

  function choose(st, u) { st.sel = u; things(st); }

  function nearest(st, px, py) {
    const S = st.S, v = st.v;
    let best = null, r = 16;
    for (const u of S.users) {                              // a dot under the pointer first
      const p = v.project(u.xyz);
      if (!p) continue;
      const d = Math.hypot(p[0] - px, p[1] - py);
      if (d < r) { r = d; best = u; }
    }
    if (best) return best;
    const hit = v.pick(px, py, { surface: true });
    if (!hit || !hit.point) return null;
    let far = 30;
    for (const u of S.users) {
      const d = Math.hypot(u.xyz[0] - hit.point[0], u.xyz[1] - hit.point[1]);
      if (d < far) { far = d; best = u; }
    }
    return best;
  }

  // drag to turn, right or Shift drag to move, wheel (after a click) and pinch to zoom, click to choose a user
  function pointer(st) {
    const v = st.v, cv = v.canvas, pts = new Map(), read = st.el.querySelector('.a3read');
    let down = null, pinch = null, hover = 0;
    const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.setAttribute('aria-label', '3D view of the scenario: buildings, base stations, the path-gain map and the paths to one user');
    cv.setAttribute('role', 'img');
    cv.addEventListener('contextmenu', e => e.preventDefault());
    cv.addEventListener('pointerdown', e => {
      cv.focus({ preventScroll: true });
      try { cv.setPointerCapture(e.pointerId); } catch (x) { /* a made-up pointer */ }
      const p = at(e);
      pts.set(e.pointerId, p); v.halt();
      if (pts.size === 2) { down = null; const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 }; return; }
      down = { p, last: p, moved: false, pan: e.button === 2 || e.shiftKey, touch: e.pointerType === 'touch' };
    });
    cv.addEventListener('pointermove', e => {
      const p = at(e);
      if (!pts.has(e.pointerId)) {                            // the path gain under the pointer
        if (e.pointerType === 'touch' || !st.S || hover) return;
        hover = requestAnimationFrame(() => {
          hover = 0;
          const hit = v.pick(p[0], p[1], { surface: true });
          if (hit && hit.what === 'building') {
            const b = st.S.byId[hit.id];
            read.textContent = b ? `Building ${Math.round(b.tall)} m tall` : '';
          } else {
            const g = hit && hit.point && gainAt(st.S, hit.point[0], hit.point[1]);
            read.textContent = g == null ? '' : `Path gain here: ${minus(Math.round(g))} dB`;
          }
        });
        return;
      }
      pts.set(e.pointerId, p);
      if (pinch && pts.size === 2) {
        const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2;
        v.zoom(pinch.d / Math.max(d, 1), x, y); v.pan(pinch.x, pinch.y, x, y);
        pinch = { d, x, y };
        return;
      }
      if (!down) return;
      if (!down.moved && Math.hypot(p[0] - down.p[0], p[1] - down.p[1]) < (down.touch ? 9 : 4)) return;
      if (!down.moved) { down.moved = true; cv.classList.add('a3drag'); }
      if (down.pan) v.pan(...down.last, ...p);
      else v.orbit(p[0] - down.last[0], down.touch ? 0 : p[1] - down.last[1]);
      down.last = p;
    });
    const up = e => {
      const p = pts.get(e.pointerId);
      pts.delete(e.pointerId);
      cv.classList.remove('a3drag');
      if (pts.size < 2) pinch = null;
      const d = down;
      down = null;
      if (!d || !p || d.moved || e.type === 'pointercancel' || e.button === 2 || !st.S) return;
      const u = nearest(st, p[0], p[1]);
      if (u) choose(st, u);
    };
    cv.addEventListener('pointerup', up);
    cv.addEventListener('pointercancel', up);
    cv.addEventListener('pointerleave', () => { read.textContent = ''; });
    cv.addEventListener('wheel', e => {
      if (!e.ctrlKey && document.activeElement !== cv) return;    // the page scrolls on until one clicks here
      e.preventDefault(); v.halt();
      v.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY * (e.deltaMode ? 16 : 1))) * 0.0032), ...at(e));
    }, { passive: false });
    cv.addEventListener('keydown', e => {
      const k = e.key, s = e.shiftKey ? 4 : 1;
      if (k === 'ArrowLeft') v.orbit(-12 * s, 0); else if (k === 'ArrowRight') v.orbit(12 * s, 0);
      else if (k === 'ArrowUp') v.orbit(0, 10 * s); else if (k === 'ArrowDown') v.orbit(0, -10 * s);
      else if (k === '+' || k === '=') v.zoom(0.8); else if (k === '-' || k === '_') v.zoom(1.25);
      else return;
      e.preventDefault();
    });
  }

  // show the scenario `name` in `host`; resolves once it is drawn, rejects when it cannot be
  async function show(host, name) {
    await loadViewer();
    const res = await fetch(`../data/atlas/scene/${name.split('/').map(encodeURIComponent).join('/')}.json`);  // community/<name>: a folder
    if (!res.ok) throw new Error('No 3D view for this scenario yet.');
    const S = decode(await res.json());
    if (!host.isConnected) return null;                     // another scenario was chosen meanwhile
    if (!stage) stage = makeStage();
    const st = stage;
    host.innerHTML = '';
    host.appendChild(st.el);
    st.S = S; st.sel = firstUser(S);
    st.v.lift = S.terrain ? S.terrain.lo - 0.6 : S.ground;
    st.v.radius = 1.2 * S.half;
    scene(st); key(st); home(st, 0, true);
    st.el.querySelector('.a3read').textContent = '';
    return st;
  }

  window.Atlas3D = { show, decode };
})();
