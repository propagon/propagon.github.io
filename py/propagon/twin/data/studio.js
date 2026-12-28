/* The Propagon studio: a 3D editor for buildings, cells and vehicles, and a live
   view of a digital twin. Written for Propagon (Apache License 2.0); needs view3d.js and nothing else.

   PropagonStudio.open(element, backend) starts it. `backend.call(name, args)`
   returns a promise of what propagon.twin.Studio answers to that call: over
   HTTP on this computer, or from Python inside the browser. */
(function (root) {
  "use strict";
  const { insidePolygon, area2, RAD } = root.PropagonView3D.geometry;
  const SVG = "http://www.w3.org/2000/svg";

  // ---------------------------------------------------------------- small helpers
  // h("div.ps-row", {onclick}, child, "text"): text is always text, never HTML
  function h(tag, attrs, ...kids) {
    const [name, ...cls] = tag.split("."), e = document.createElement(name);
    if (cls.length) e.className = cls.join(" ");
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (k in e && !["list", "form", "type"].includes(k)) e[k] = v;
      else e.setAttribute(k, v === true ? "" : v);
    }
    e.append(...kids.flat().filter(x => x != null && x !== false));
    return e;
  }
  function svg(tag, attrs, parent, text) {
    const e = document.createElementNS(SVG, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  const ICONS = {
    select: "M5 3l13 8-6 1.4L9.4 18z", building: "M4 20V9l8-5 8 5v11zM4 9l8 5 8-5M12 14v6", cell: "M12 21V11M12 11l-7-6M12 11l7-6M5 5q7-4 14 0M8.3 8q3.7-2 7.4 0",
    vehicle: "M3 16v-4l2-5h11l3 5h2v4zM3 12h16M7.5 18.5a1.8 1.8 0 1 0 0-3.6 1.8 1.8 0 0 0 0 3.6zM16.5 18.5a1.8 1.8 0 1 0 0-3.6 1.8 1.8 0 0 0 0 3.6z",
    look: "M12 21s6.5-6.2 6.5-11a6.5 6.5 0 0 0-13 0c0 4.8 6.5 11 6.5 11zM12 12.3a2.3 2.3 0 1 0 0-4.6 2.3 2.3 0 0 0 0 4.6z",
    undo: "M8 5L4 9l4 4M4 9h10a5 5 0 0 1 0 10h-3", redo: "M16 5l4 4-4 4M20 9H10a5 5 0 0 0 0 10h3", play: "M7 4.5v15l12-7.5z", pause: "M8 5v14M16 5v14",
    plus: "M12 5v14M5 12h14", minus: "M5 12h14", fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", top: "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5", compass: "M12 3l4.5 17L12 16.5 7.500 20z",
    trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5", copy: "M9 9h11v11H9zM5 15H4V4h11v1", close: "M6 6l12 12M18 6L6 18",
    expand: "M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7", shrink: "M20 10h-6V4M14 10l6-6M4 14h6v6M10 14l-6 6",
    silent: "M5 5l14 14M9.200 9.500a4 4 0 0 0 0 5M6.500 7a8 8 0 0 0 0 10M14.800 14.500a4 4 0 0 0 0-5M17.500 17a8 8 0 0 0 0-10", back: "M5 12.500l4.500 4.500L19 7",
    power: "M12 20V5M6 11l6-6 6 6", weaker: "M12 4v15M6 13l6 6 6-6", azimuth: "M20 12a8 8 0 1 1-2.500-5.800M20 3v5h-5", tilt: "M4 6h16M4 6l14 9M18 9v6h-6", info: "M12 11v6M12 7.500v.01M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z" };
  function icon(name) {
    const s = svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
    svg("path", { d: ICONS[name] || ICONS.info }, s);
    return s;
  }
  const num = (x, d = 0) => x == null || !isFinite(x) ? "–" : (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d).replace("-", "−");
  const signed = (x, d = 1) => x == null || !isFinite(x) ? "–" : (Math.abs(x) >= 0.5 * 10 ** -d && x > 0 ? "+" : "") + num(x, d);
  const rate = x => x == null || !isFinite(x) ? "–" : x >= 1000 ? num(x / 1000, 2) + " Gbit/s" : num(x, x < 10 ? 1 : 0) + " Mbit/s";
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const wrap = a => ((a + 180) % 360 + 360) % 360 - 180;
  const clone = x => JSON.parse(JSON.stringify(x));
  const later = (f, ms) => { let t = 0; return (...a) => { clearTimeout(t); t = setTimeout(() => f(...a), ms); }; };
  function floats(b64, T = Float32Array) {
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return new T(u.buffer);
  }

  // ---------------------------------------------------------------- colours
  const BLUES = [[10, 12, 15], [16, 46, 102], [51, 140, 237], [207, 226, 255]], ORANGES = [[10, 12, 15], [96, 38, 10], [231, 102, 36], [255, 219, 198]],
    CHANGE = [[235, 98, 99], [130, 62, 64], [56, 56, 56], [36, 84, 140], [51, 140, 237]];
  function ramp(stops, t) {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
    return stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * f));
  }
  const LAYERS = {
    none: { name: "No map" },
    level: { name: "Signal level", unit: "dBm", lo: -120, hi: -60, stops: BLUES, digits: 0 },
    sinr: { name: "SINR", unit: "dB", lo: -10, hi: 30, stops: BLUES, digits: 0 },
    rate: { name: "Data rate", unit: "Mbit/s", lo: 0, hi: 500, stops: BLUES, digits: 0 },
    areas: { name: "Areas of the cells" },
    sd: { name: "Uncertainty", unit: "dB", lo: 0, hi: 9, stops: ORANGES, digits: 1 },
    gain: { name: "Change of the SINR", unit: "dB", lo: -10, hi: 10, stops: CHANGE, digits: 0, trial: true },
  };
  const WHITE = [0.95, 0.96, 0.98], CELL = [0.1, 0.78, 0.64], SILENT = [1, 0.42, 0.42], OFF = [0.5, 0.54, 0.6], ACCENT = [0.36, 0.58, 1];
  const PATHS = { LOS: ["line of sight", [0.95, 0.96, 0.98]], reflection: ["reflection", [0.2, 0.55, 0.93]], diffraction: ["around an edge", [0.906, 0.4, 0.141]] };
  const CAR = [0.98, 0.76, 0.24];                              // not to be taken for a small building

  const TOOLS = [["select", "Select", "V"], ["building", "Building", "B"], ["cell", "Cell", "C"], ["vehicle", "Vehicle", "O"], ["look", "Look", "L"]];
  const HINTS = {
    building: "Click the corners of the building, then the first corner again. Or drag to draw a rectangle.",
    cell: "Click a roof or the ground to put up an antenna.",
    vehicle: "Click where the vehicle stands.",
    look: "Click a place to see what a phone would receive there, and by which ways.",
  };
  const KIND_NAMES = { car: "Car", van: "Van", bus: "Bus", truck: "Truck", drone: "Drone", box: "Box" };
  const NOUN = { building: "building", cell: "cell", object: "vehicle", mesh: "shape", phone: "phone", place: "place" };

  // a crosswalk from kerb to kerb as rectangles on the ground: light bars, 3 m long and half a metre wide, on a dark strip
  function zebra([a, b], light, dark) {
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, u = (b[0] - a[0]) / l, v = (b[1] - a[1]) / l, n = Math.floor(l / 1.1);
    const piece = (s, t, w, color) => ({ color, at: [[s, -w], [t, -w], [t, w], [s, w]].map(([x, y]) => [a[0] + x * u - y * v, a[1] + x * v + y * u]) });
    return [piece(0, l, 1.7, dark), ...[...Array(n).keys()].map(i => l / 2 + 1.1 * (i - (n - 1) / 2)).map(s => piece(s - 0.25, s + 0.25, 1.5, light))];
  }

  // operations on the document, as SiteModel does them: returns the inverse
  function carryOut(doc, op) {
    if (op.op === "settings") {
      const old = {};
      for (const k in op.value) old[k] = doc.settings[k];
      Object.assign(doc.settings, op.value);
      return { op: "settings", value: old };
    }
    const all = doc[op.what];
    if (op.op === "add") { all[op.id] = clone(op.value); return { op: "remove", what: op.what, id: op.id }; }
    const v = all[op.id];
    if (op.op === "remove") { delete all[op.id]; return { op: "add", what: op.what, id: op.id, value: v }; }
    const old = {};
    for (const k in op.value) old[k] = v[k];
    all[op.id] = Object.assign({}, v, clone(op.value));
    return { op: "set", what: op.what, id: op.id, value: old };
  }

  // Where somebody was at the time t. `way` holds the known places in order, as
  // {t, x, y, vx, vy, h}; between two of them runs a curve that has the speed of both ends.
  // Nobody knows how somebody got there who was not heard of for more than `most` seconds.
  function along(way, t, most) {
    let i = way.length - 1;
    while (i > 0 && way[i].t > t) i--;
    const a = way[i], b = way[i + 1];
    if (!b || t <= a.t || b.t - a.t > most) return a;          // nothing newer is known: wait there
    const T = b.t - a.t, u = (t - a.t) / T, far = Math.hypot(b.x - a.x, b.y - a.y);
    const pull = p => T * Math.min(1, 3 * far / Math.max(1e-9, T * Math.hypot(p.vx, p.vy))), m = pull(a), n = pull(b);
    const u2 = u * u, u3 = u2 * u, f = 2 * u3 - 3 * u2 + 1, g = u3 - 2 * u2 + u, k = u3 - u2;
    return { x: f * a.x + g * m * a.vx + (1 - f) * b.x + k * n * b.vx, y: f * a.y + g * m * a.vy + (1 - f) * b.y + k * n * b.vy, h: a.h + u * wrap(b.h - a.h) };
  }

  class Studio {
    constructor(el, backend, opts) {
      this.el = el; this.backend = backend; this.opts = opts || {};
      this.doc = { settings: {}, building: {}, object: {}, cell: {}, mesh: {} };
      this.sel = null; this.tool = "select"; this.events = []; this.now = null; this.trial = null; this.maps = null; this.place = null;
      this.layer = "none"; this.learned = true; this.edits = 0; this.pending = 0; this.kind = "car"; this.sectors = 3; this.tall = 15;
      this.tracks = new Map();
    }

    // -------------------------------------------------------------- start
    async start() {
      this._frame();
      const hello = await this.backend.call("hello");
      this.kinds = hello.kinds; this.materials = hello.materials; this.version = hello.version; this.server = hello.server;
      await this.reload(true);
      if (this.opts.credited) { this.credited = this.doc.settings.credit; this._bar(); }     // the page around says it already
      await this.poll();
      if (Object.keys(this.doc.cell).length) this.setLayer(this.opts.layer || "level");
      this._loop();
      return this;
    }

    _button(label, name, onclick, cls = "", text = null) {
      return h("button" + cls, { type: "button", title: label, "aria-label": label, onclick }, icon(name), text);
    }

    _frame() {
      const el = this.el;
      el.textContent = "";
      el.classList.add("ps-root");
      const $ = this.ui = {};
      $.file = h("input", { type: "file", hidden: true, accept: ".json,.osm,.xml,.geojson,.glb,.gltf,.obj,.ply,.stl", onchange: () => this.openFile($.file) });
      $.speed = h("select", { title: "Speed", "aria-label": "Speed", onchange: () => this.call("run", { on: this.now.running, speed: +$.speed.value }) },
        [1, 2, 5, 10, 30].map(x => h("option", { value: x }, `${x} ×`)));
      $.clock = h("div.ps-clock", { hidden: true }, $.dot = h("i.ps-dot"), $.time = h("span.ps-time"), $.play = this._button("Pause", "pause", () => this.call("run", { on: !this.now.running }), ".ps-icon"), $.speed,
        $.pace = h("span.ps-pace", { hidden: true, title: "This computer cannot work out the network any faster. With fewer phones and vehicles it can." }));
      const bar = h("div.ps-bar", {},
        $.name = h("span.ps-name"),
        this.opts.app ? null : [                                // the program around this page opens and saves
          h("button", { type: "button", onclick: () => $.file.click(), title: "A site, OpenStreetMap, GeoJSON, glTF, OBJ, PLY, STL" }, "Open"),
          h("button", { type: "button", onclick: () => this.save() }, "Save"), $.file, h("i.ps-sep")],
        $.undo = this._button("Undo (Ctrl+Z)", "undo", () => this.back("undo"), ".ps-icon.ps-plain"), $.redo = this._button("Redo (Ctrl+Shift+Z)", "redo", () => this.back("redo"), ".ps-icon.ps-plain"),
        h("i.ps-gap"), $.busy = h("i.ps-busy", { hidden: true, role: "status", "aria-label": "Working" }), $.clock,
        this.opts.expand ? $.expand = this._button("Use the whole window", "expand", () => this.expand(), ".ps-icon.ps-plain") : null);
      const viewEl = h("div.ps-view");
      const v = this.view = new root.PropagonView3D(viewEl, { preserve: this.opts.preserve });
      const none = h("div.ps-empty", { hidden: v.ok }, v.gl ? "This computer cannot draw in 3D now." : "This browser cannot draw in 3D (WebGL 2 is missing or switched off).");
      viewEl.append(none);
      v.canvas.setAttribute("aria-label", "3D view of the site. Arrow keys move the selected thing, or the view.");
      this.over = svg("svg", { class: "ps-overlay" }, viewEl);
      this.gTags = svg("g", {}, this.over); this.gMarks = svg("g", {}, this.over); this.gHandles = svg("g", {}, this.over);
      v.onframe = cam => this._overlay(cam);
      v.onswitch = ok => { none.hidden = ok; this.over.style.display = ok ? "" : "none"; };
      $.tools = h("div.ps-card.ps-tools", { role: "toolbar", "aria-label": "Tools" }, TOOLS.map(([id, name, key]) =>
        h("button", { type: "button", "aria-pressed": "false", title: `${name} (${key})`, "data-tool": id, onclick: () => this.setTool(id) }, icon(id), name)));
      $.more = h("div.ps-card.ps-more", { hidden: true });
      $.hint = h("div.ps-hint", { hidden: true });
      const nav = h("div.ps-card.ps-nav", {}, this._button("Closer", "plus", () => v.zoom(0.7), ".ps-icon.ps-plain"), this._button("Further away", "minus", () => v.zoom(1.43), ".ps-icon.ps-plain"),
        $.north = this._button("Look north", "compass", () => { v.look(v.target, v.size(), { az: -90 * RAD }); }, ".ps-icon.ps-plain"),
        this._button("From above (T)", "top", () => this.fromAbove(), ".ps-icon.ps-plain"), this._button("Show everything (F)", "fit", () => this.fit(), ".ps-icon.ps-plain"));
      $.layer = h("select", { "aria-label": "Map", onchange: () => this.setLayer($.layer.value) });
      $.legend = h("div.ps-card.ps-legend", {}, $.layer, $.scale = h("div"));
      viewEl.append(this.ui.tools, $.more, $.hint, $.legend, nav, $.credit = h("div.ps-credit"));
      $.view = viewEl;
      $.panel = h("div.ps-panel");
      for (const k of ["card", "practice", "events", "live", "trial", "numbers", "cells", "users"]) $.panel.append($[k + "Box"] = h("section", { hidden: true }));
      el.append(h("div.ps-frame", {}, bar, viewEl, $.panel));
      this._layers();
      this._pointer(v.canvas);
      (this.opts.embedded || this.opts.app ? el : document).addEventListener("keydown", e => this._key(e));
      this.setTool("select");
    }

    // the whole window, or the place on the page again
    expand(on = !this.el.classList.contains("ps-wide")) {
      this.el.classList.toggle("ps-wide", on);
      document.documentElement.classList.toggle("ps-noscroll", on);
      const b = this.ui.expand;
      b.replaceChildren(icon(on ? "shrink" : "expand"));
      b.title = on ? "Back to the page (Esc)" : "Use the whole window";
      b.setAttribute("aria-label", b.title);
      this.view.canvas.focus({ preventScroll: true });
    }

    say(text, bad) {
      const old = this.ui.view.querySelector(".ps-toast");
      if (old) old.remove();
      const t = h("div.ps-toast" + (bad ? ".ps-bad" : ""), { role: bad ? "alert" : "status" }, text);
      this.ui.view.append(t);
      clearTimeout(this._toast);
      this._toast = setTimeout(() => t.remove(), bad ? 7000 : 3000);
    }

    // a call that shows its errors, and that somebody is working on it when it takes a while
    async call(name, args, quiet) {
      const slow = setTimeout(() => { this._work = (this._work || 0) + 1; this.ui.busy.hidden = false; }, 350);
      let shown = false;
      try {
        const r = await this.backend.call(name, args || {});
        if (name === "run" || name === "practice" || name === "connect") this._state(r);
        return r;
      } catch (e) {
        if (!quiet) this.say(e.message || String(e), true);
        shown = true;
        throw e;
      } finally {
        clearTimeout(slow);
        if (this._work) { this._work--; this.ui.busy.hidden = !this._work; }
        if (shown) this.lastError = name;
      }
    }

    // -------------------------------------------------------------- the document
    async reload(first) {
      const s = await this.backend.call("site");
      this.doc = Object.assign({ building: {}, object: {}, cell: {}, mesh: {}, street: {} }, s.doc);
      this.edits = s.edits; this.canUndo = s.undo; this.canRedo = s.redo; this.file = s.file; this.kerbs = s.kerbs || []; this.crosswalks = s.crosswalks || [];
      this.maps = null; this.trial = null;
      if (this.sel && !this._thing(this.sel)) this.sel = null;
      this._size();
      if (first) this.fit(true);
      this._changed(true);
    }

    _size() {
      let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity, top = 0;
      const see = (x, y) => { a = Math.min(a, x); b = Math.min(b, y); c = Math.max(c, x); d = Math.max(d, y); };
      for (const v of Object.values(this.doc.building)) { for (const p of v.footprint) see(p[0], p[1]); top = Math.max(top, v.height); }
      for (const v of Object.values(this.doc.mesh)) for (const p of v.vertices) see(p[0], p[1]);
      for (const v of Object.values(this.doc.cell)) see(v.position[0], v.position[1]);
      for (const v of Object.values(this.doc.object)) see(v.position[0], v.position[1]);
      this.bounds = isFinite(a) ? { x: (a + c) / 2, y: (b + d) / 2, r: Math.max(30, Math.hypot(c - a, d - b) / 2), top } : { x: 0, y: 0, r: 80, top: 0 };
      this.view.radius = this.bounds.r;
      this.view.lift = this.doc.settings.ground_z || 0;
    }

    fit(now) { this._size(); const b = this.bounds; this.view.look([b.x, b.y, this.view.lift], b.r * 0.92, { now, tilt: now ? undefined : Math.min(this.view.tilt, 55 * RAD) }); }
    fromAbove(on = this.view.tilt <= 85 * RAD) { const v = this.view; v.look(v.target, v.size(), on ? { tilt: 89.9 * RAD, az: -90 * RAD } : { tilt: 48 * RAD }); }

    _thing(s) {
      if (!s) return null;
      if (s.what === "place") return this.place;
      if (s.what === "phone") return this.tracks.get("p " + s.id) || null;
      return (s.what === "object" ? this._objects() : this.doc[s.what] || {})[s.id] || null;
    }

    _newId(what) {
      const all = ["building", "object", "cell", "mesh", "street"].map(k => this.doc[k]);
      let n = Object.keys(this.doc[what]).length + 1;
      while (all.some(t => `${NOUN[what]} ${n}` in t)) n++;
      return `${NOUN[what]} ${n}`;
    }

    // change the document: here at once, and in Python; or only as a trial
    async edit(...ops) {
      const undo = ops.map(o => carryOut(this.doc, o)).reverse();
      this.maps = this.trial ? this.maps : null;
      if (this.trial) {
        this.trial.ops.push(ops); this.trial.undo.push(undo);
        this._changed(ops.some(o => o.what === "building" || o.what === "mesh"));
        this._tryOut();
        return true;
      }
      this._changed(ops.some(o => o.what === "building" || o.what === "mesh" || o.op === "settings"));
      this.pending++;
      try {
        const r = await this.call("apply", { ops });
        this.edits = r.edits; this.canUndo = r.undo; this.canRedo = r.redo;
      } catch (e) {
        this.pending--;
        await this.reload();
        return false;
      }
      this.pending--;
      this._bar();
      this._mapLater();
      this._lookLater();
      return true;
    }

    async back(which) {
      if (this.draft) { this.draft.corners.pop(); if (!this.draft.corners.length) this.draft = null; this.view.draw(); return; }
      if (this.trial) {
        if (which === "undo" && this.trial.ops.length) { this.trial.ops.pop(); this.trial.undo.pop().forEach(o => carryOut(this.doc, o)); this._gone(); this._changed(true); this._tryOut(); }
        return;
      }
      this.pending++;
      try {
        const r = await this.call(which);
        r.ops.forEach(o => { if (o.op === "add" || o.op === "settings" || this.doc[o.what][o.id]) carryOut(this.doc, o); });
        this.edits = r.edits; this.canUndo = r.undo; this.canRedo = r.redo; this.maps = null;
      } catch (e) { this.pending--; return; }
      this.pending--;
      this._gone(); this._changed(true); this._mapLater(); this._lookLater();
    }

    _gone() { if (this.sel && !this._thing(this.sel)) this.select(null); }

    // the document is another: draw it
    _changed(shape) {
      if (shape) this._city();
      this._things(); this._marks(); this._bar(); this._panel();
      if (!this.maps) this._paint();
    }

    _city() {
      const base = this.view.colors.building, tint = m => { const c = this.materials && this.materials[m] || base; return base.map((b, i) => 0.62 * b + 0.38 * c[i]); };
      const drag = this.drag && this.drag.what === "building" ? this.drag.id : null;
      this.view.setStatic(Object.entries(this.doc.building).filter(([id]) => id !== drag).map(([id, v]) => this._solid(id, v, tint)),
        Object.entries(this.doc.mesh).map(([id, v]) => ({ id, color: tint(v.material), tri: new Float32Array(v.faces.flatMap(f => f.flatMap(i => v.vertices[i]))) })));
      const z = this.view.lift + 0.4, C = this.view.colors, color = [...C.edge, 0.55];
      this.view.setLines("streets", this.kerbs.flatMap(k => k.slice(1).map((p, i) => ({ a: [...k[i], z], b: [...p, z], color, width: 1 }))));
      this.view.setPaint(this.crosswalks.flatMap(q => zebra(q, [...C.edge, 0.8], [...C.back, 0.4])));
    }

    _solid(id, v, tint = () => undefined) {
      const wall = tint(v.material);
      return { id, outline: v.footprint, base: v.base, height: v.height, color: wall, roof: v.roof_material ? tint(v.roof_material).map(x => Math.min(1, x * 1.12)) : undefined };
    }

    async openFile(input) {
      const f = input.files[0];
      input.value = "";
      if (!f) return;
      if (f.size > 100e6) return this.say("This file is larger than 100 MB.", true);
      const u = new Uint8Array(await f.arrayBuffer());
      let s = "";
      for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768));
      try { await this.call("open", { name: f.name, data: btoa(s) }); } catch (e) { return; }
      await this.renew(f.name);
    }

    // the twin has another site now
    async renew(name) {
      this.tracks.clear(); this.events = []; this.place = null; this.sel = null; this._liveFor = null;
      await this.reload(true);
      await this.poll();
      if (this.layer === "none") this.setLayer("level"); else this._mapLater();
      this.say(`${name}: ${Object.keys(this.doc.building).length} buildings, ${Object.keys(this.doc.cell).length} cells`);
    }

    async save() {
      if (this.trial) return this.say("Take over or discard the changes that you are trying first.", true);
      try {
        const r = await this.call("save");
        if (r.saved) return this.say("Saved: " + r.saved);
        const d = await this.call("document"), url = URL.createObjectURL(new Blob([d.text], { type: "application/json" }));
        h("a", { href: url, download: d.name }).click();
        setTimeout(() => URL.revokeObjectURL(url), 5000);
      } catch (e) { /* said already */ }
    }

    // -------------------------------------------------------------- the live twin
    async _loop() {
      while (this.el.isConnected && !this.closed) {
        await wait(this.now && this.now.running ? this.now.hurry ? 50 : this.opts.pace || 400 : 1500);
        if (document.hidden || this.pending || !this.el.getClientRects().length) { this.away = true; continue; }      // nobody looks
        await this.poll();
      }
    }

    async poll() {
      try { this._state(await this.backend.call("state", { events: this.events.length, revised: this.now ? this.now.revised : 0, since: this.now ? this.now.now : null })); this.lost = false; } catch (e) {
        if (!this.lost) this.say("The program behind this page does not answer any more. " + (e.message || ""), true);
        this.lost = true;
      }
    }

    _state(s) {
      const before = this.now;
      if (s.edits < this.edits) return;                        // older than what was changed here meanwhile
      if (s.edits > this.edits && !this.pending && !this.trial) { this.reload(); }
      this.now = s;
      const fresh = this._clock(s, before, performance.now());
      const seen = new Set(), ways = s.ways || {};             // where everybody was since the last answer
      const go = (q, places) => {
        const way = q.way;
        for (const [t, x, y, vx, vy, h] of places) {
          const last = way[way.length - 1], p = { t, x, y, vx, vy, h: h == null ? last ? last.h : q.heading || 0 : h };
          if (last && t < last.t + 0.05) { way[way.length - 1] = p; continue; }
          if (last) q.every = Math.max(0.8 * q.every, t - last.t);
          if (last && q.live) q.late = Math.max(q.late, this.time - last.t);                         // it waited there
          way.push(p);
        }
        while (way.length > 2 && way[1].t <= this.time - q.late) way.shift();
      };
      const track = (key, t, x, y, vx, vy, h, more) => {
        seen.add(key);
        const q = Object.assign(this.tracks.get(key) || { way: [], every: key[0] === "p" ? this.every || 2 : 0, late: 0 }, { x, y, vx, vy, gone: false }, more), last = q.way[q.way.length - 1];
        if (last && t < last.t - 0.05) { q.way.length = 0; q.late = 0; }                         // another day
        go(q, [...(ways[key] || []), [t, x, y, vx, vy, h]]);
        this.tracks.set(key, q);
      };
      for (const [id, x, y, vx, vy, serving, level, age] of s.phones) track("p " + id, s.now - age, x, y, vx, vy, 0, { id, serving, level, age });
      for (const [id, kind, x, y, z, heading, vx, vy, size, live] of s.objects) track("o " + id, s.now || 0, x, y, vx, vy, heading, { id, kind, z, heading, size, live });
      for (const [k, q] of this.tracks) if (!seen.has(k)) { if (!q.gone && ways[k]) go(q, ways[k]); q.gone = true; }      // drawn until it gets there
      if (fresh) { this.time = this._known(); for (const q of this.tracks.values()) q.late = 0; }
      this._catchUp();
      if (!this.trial && !this.pending) {                      // what the twin corrected by itself
        let other = false;
        for (const [id, c] of Object.entries(s.cells)) {
          const v = this.doc.cell[id];
          if (v) for (const k of ["on", "power_dbm", "azimuth_deg", "downtilt_deg"]) if (v[k] !== c[k]) { v[k] = c[k]; other = true; }
        }
        if (other) this._panel();
      }
      const news = s.new_events || [];
      if (news.length && news[0].i <= this.events.length) { this.events.splice(news[0].i, Infinity, ...news); this._events(); }
      if (this.sel && !this._thing(this.sel)) this.select(null);
      this._animate();
      this._things(); this._bar(); this._live();
      if (!before || before.live !== s.live || !!before.practice !== !!s.practice) this._panel();
      if (s.running && this.layer !== "none" && !this._mapping && performance.now() - (this._mapAt || 0) > Math.max(2500, 5 * (this._mapTook || 0))) this._mapLater(0);
      if (s.running && this.sel && (this.sel.what === "place" || this.sel.what === "phone") && performance.now() - (this._lookAt || 0) > 900) this._look();
      if (s.error && (!before || before.error !== s.error)) this.say(s.error, true);
    }

    // What moves is drawn a few seconds late, `time` instead of `now.now`: so its way
    // is known, also around a corner, and nobody is drawn where they never were. The
    // time is the same for all, or a vehicle would run into somebody who left long ago.
    // It runs evenly, `pace` seconds in a second: the speed asked for, or what this
    // computer can do. `beats`: when the last answers came, and how far the network was;
    // `gap`: the longest time (s) until the next one came.
    _clock(s, before, wall) {
      if (before && s.now === before.now) return false;        // the same moment again
      const fresh = !before || before.now == null || !s.running && !before.running || s.now < before.now;
      if (fresh) this.gap = 0;
      if (fresh || this.away || !before.running || s.speed !== before.speed) this.beats = [];
      this.away = false;
      const B = this.beats, now = wall / 1000, speed = s.wall ? 1 : s.speed;
      B.push([now, s.now]);
      while (B.length > 3 && B[1][0] < now - (this.short ? 5 : 20)) B.shift();                 // it became slower: only the last ones count
      this.short = false;
      const past = now - B[0][0], far = t => {                                                 // how far the network was at a time
        const i = Math.max(1, B.findIndex(b => b[0] >= t)), [[a, m], [b, n]] = [B[i - 1], B[i]];
        return m + (n - m) * (t - a) / (b - a);
      };
      let gain = 0;                                          // from the first half of this time to the second, whatever part of its work it does now
      for (let i = 0; past && i < 20; i++) gain += (i < 10 ? -0.2 : 0.2) * far(B[0][0] + (i + 0.5) / 20 * past);
      const real = past ? (3 * this.pace + gain) / (3 + past) : 0.8 * (s.reach || 1e9);
      this.pace = real < 0.9 * speed ? real : speed;
      this.line = Math.max(...B.map(([t, n]) => n - this.pace * t));                           // the network's time is line + pace * t
      this.gap = Math.max(0.98 * this.gap, ...B.slice(1).map(([t], i) => (this.line - B[i][1]) / this.pace + t));
      return fresh;
    }

    // Until when it is known where everybody was, and `every`: how often phones report.
    // Nobody waits for the few that report less often, or not when they should have.
    _known() {
      const now = this.now.now, phones = [...this.tracks].filter(([k, q]) => k[0] === "p" && !q.gone).map(([, q]) => q), all = phones.map(q => q.every).sort((a, b) => a - b);
      this.every = Math.min(10, all[Math.floor(0.9 * (all.length - 1))] || 0);
      return Math.min(now, ...phones.map(q => q.way[q.way.length - 1].t).filter(t => now - t < this.every + 0.05));
    }

    // put everybody where they are at the time that is drawn
    _catchUp() {
      for (const [k, q] of this.tracks) {
        const t = this.time - q.late, last = q.way[q.way.length - 1], p = along(q.way, t, Math.max(5, 2.5 * this.every));
        q.sx = p.x; q.sy = p.y; q.sh = p.h; q.old = p.t == null ? 0 : t - p.t;
        q.coming = q.way[0].t > t + 1e-6;                      // has not driven into the map yet
        if (q.gone && !(t >= q.way[0].t && t < last.t)) this.tracks.delete(k);
      }
    }

    _animate() {
      const s = () => this.now, due = () => s() && (s().running || this.time < this._known() - 1e-3);
      if (this._moving || !due() || !this.tracks.size) return;
      this._moving = true;
      let last = performance.now();
      const still = root.matchMedia && root.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const step = t => {
        if (!due() || !this.el.isConnected) { this._moving = false; this._things(); return; }
        if (t - last >= 30 || still) {
          const dt = Math.min(0.1, (t - last) / 1000) * this.pace, until = this._known();
          last = t;
          const off = Math.min(s().now, this.line + this.pace * (performance.now() / 1000 - 1.05 * this.gap - 0.1) - this.every) - this.time;
          const go = still || off > this.pace * (3 * this.gap + 3) ? off : dt * Math.max(0.5, Math.min(1.5, 1 + off / (2 * this.pace)));
          this.short = this.short || this.time + go > until + dt;
          this.time = Math.max(this.time, Math.min(until, this.time + go));
          for (const q of this.tracks.values()) q.late = Math.max(0, q.late - 0.5 * dt);
          this._catchUp();
          this._things();
        }
        if (still) setTimeout(() => step(performance.now()), 500); else requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    _things() {
      const boxes = [], phones = [], z = this.view.lift, sel = this.sel, preview = this.drag && this.drag.value;
      const more = Math.min(0.9, Math.max(0, (this.view.dist - 150) / 400));    // metres around a vehicle, which would be a speck from far away
      for (const [id, v0] of Object.entries(this._objects())) {
        const t = this.tracks.get("o " + id), v = preview && this.drag.what === "object" && this.drag.id === id ? Object.assign({}, v0, preview) : v0;
        const live = t && (t.live || t.vx || t.vy);
        if (live && t.coming) continue;
        const [l, w, tall] = v.size || this.kinds && this.kinds[v.kind] || [4, 2, 2];
        boxes.push({ id, x: live ? t.sx : v.position[0], y: live ? t.sy : v.position[1], z: v.position[2], heading: live ? t.sh : v.heading, size: [l + 2 * more, w + 2 * more, tall + more],
          color: sel && sel.what === "object" && sel.id === id ? ACCENT : CAR });
      }
      for (const [k, t] of this.tracks) if (k[0] === "p" && !t.coming) {
        const on = sel && sel.what === "phone" && sel.id === t.id;
        phones.push({ id: t.id, x: t.sx, y: t.sy, z: z + 1.5, color: on ? ACCENT : WHITE, size: on ? 11 : 7.5, hidden: !on,
          alpha: t.old > Math.max(1, 0.5 * this.every) ? 0.35 : 1 });      // pale: it was here, and is not heard now
      }
      const cells = Object.entries(this.doc.cell).map(([id, v0]) => {
        const v = preview && this.drag.what === "cell" && this.drag.id === id ? Object.assign({}, v0, preview) : v0, on = sel && sel.what === "cell" && sel.id === id;
        const silent = this._silent(id);
        return { id, position: v.position, azimuth: v.azimuth_deg, tilt: v.downtilt_deg, width: v.element === "omni" ? 360 : Math.max(24, 65 / Math.max(1, v.cols * 0.7)), color: silent ? SILENT : v.on ? CELL : OFF,
          alpha: 1, hollow: !v.on, strong: on, foot: this._floor(v.position[0], v.position[1], v.position[2]) };
      });
      this.view.setThings(boxes, phones, cells);
      if (this.seen && sel && sel.what === "phone") this._showPaths();         // they end where the phone is drawn
    }

    // vehicles of the document, and those that the network reports
    _objects() {
      const out = Object.assign({}, this.doc.object);
      for (const [k, t] of this.tracks) if (k[0] === "o" && t.live) out[t.id] = { kind: t.kind, position: [t.x, t.y, t.z], heading: t.heading, size: t.size, velocity: [t.vx, t.vy, 0], live: true };
      return out;
    }

    _silent(id) {
      const c = this.now && this.now.cells[id], v = this.doc.cell[id];
      if (c && c.silent) return true;
      const last = this.events.filter(e => e.cell === id && (e.kind === "silent" || e.kind === "back")).pop();
      return !!(last && last.kind === "silent" && v && !v.on);
    }

    // the highest roof below a point
    _floor(x, y, z) {
      let best = this.view.lift;
      for (const s of this.view.solids) {
        const top = s.base + s.height;
        if (top <= z + 0.01 && top > best && x >= s.box[0] && x <= s.box[2] && y >= s.box[1] && y <= s.box[3] && insidePolygon(x, y, s.outline)) best = top;
      }
      return best;
    }

    // -------------------------------------------------------------- maps
    _layers() {
      const s = this.ui.layer, now = this.layer;
      s.textContent = "";
      for (const [k, l] of Object.entries(LAYERS)) if (!l.trial || this.trial) s.append(h("option", { value: k }, l.name));
      s.value = LAYERS[now].trial && !this.trial ? "level" : now;
    }

    setLayer(name) {
      this.layer = name;
      this.ui.layer.value = name;
      if (name !== "none" && !this.maps && !(this.trial && this.trial.result)) this._mapLater(0); else this._paint();
      this._numbers();
    }

    _mapLater(ms = 350) { clearTimeout(this._mapTimer); this._mapTimer = setTimeout(() => this._map(), ms); }

    async _map() {
      if (this.trial || this.layer === "none") return;
      if (this._mapping) { this._again = true; return; }
      if (!Object.keys(this.doc.cell).length) { this.maps = null; this._paint(); this._numbers(); return; }
      this._mapping = true;
      const t0 = performance.now(), fine = this.now && this.now.running ? this.opts.livePoints || 1200 : this.opts.points || 3000, first = !this.maps && fine > 900 && this.opts.rough !== false;
      try {
        for (const points of first ? [500, fine] : [fine]) {      // a rough one first
          const r = await this.call("map", { points, live: this.learned }, true);
          if (r.old || this.trial) { this._again = !this.trial; break; }
          if (r.empty) break;
          this.maps = this._decode(r);
          this._paint(); this._numbers();
          if (this._again) break;
        }
      } catch (e) { if (!this.lost) this.say("The map failed: " + e.message, true); }
      this._mapping = false; this._mapAt = performance.now(); this._mapTook = this._mapAt - t0;
      if (this._again) { this._again = false; this._mapLater(); }
    }

    _decode(r) {
      return Object.assign({}, r, { level: floats(r.level), sinr: floats(r.sinr), rate: floats(r.rate), sd: floats(r.sd), serving: floats(r.serving, Int16Array) });
    }

    // colour the map of the chosen layer
    _paint() {
      const L = LAYERS[this.layer], T = this.trial && this.trial.result, m = this.trial ? T && T.after : this.maps, v = this.view;
      if (!m || this.layer === "none") { v.setMap(null); v.setLines("borders", null); this._legend(); return; }
      const n = m.nx * m.ny, out = new Uint8Array(4 * n), data = this.layer === "gain" ? T.gain : m[this.layer];
      if (this.layer === "areas") {
        const cell = this.sel && this.sel.what === "cell" ? m.cells.indexOf(this.sel.id) : -1;
        for (let i = 0; i < n; i++) if (m.serving[i] >= 0) out.set(m.serving[i] === cell ? [51, 140, 237, 190] : [70, 78, 90, 150], 4 * i);
        const lines = [], s = m.spacing, z = v.lift + 0.5, X = m.x0 - s / 2, Y = m.y0 - s / 2, color = [0.9, 0.93, 0.97, 0.9];
        for (let j = 0; j < m.ny; j++) for (let i = 0; i < m.nx; i++) {
          const a = m.serving[j * m.nx + i], r = i + 1 < m.nx ? m.serving[j * m.nx + i + 1] : a, u = j + 1 < m.ny ? m.serving[(j + 1) * m.nx + i] : a, x = X + (i + 1) * s, y = Y + (j + 1) * s;
          if (a >= 0 && r >= 0 && r !== a) lines.push({ a: [x, y - s, z], b: [x, y, z], color, width: 2 });
          if (a >= 0 && u >= 0 && u !== a) lines.push({ a: [x - s, y, z], b: [x, y, z], color, width: 2 });
        }
        v.setLines("borders", lines);
      } else {
        for (let i = 0; i < n; i++) if (isFinite(data[i])) { const c = ramp(L.stops, (data[i] - L.lo) / (L.hi - L.lo)); out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255; }
          else if (m.serving[i] < 0 && this.layer === "level" && isFinite(m.sinr[i])) out.set([10, 12, 15, 255], 4 * i);
        v.setLines("borders", null);
      }
      v.setMap({ x0: m.x0, y0: m.y0, spacing: m.spacing, nx: m.nx, ny: m.ny, rgba: out });
      this._legend();
    }

    _legend() {
      const L = LAYERS[this.layer], box = this.ui.scale, some = this.trial ? this.trial.result : this.maps;
      box.textContent = "";
      this.here = this.needle = null;
      if (this.layer === "none") return;
      if (!Object.keys(this.doc.cell).length) return void box.append(h("p.ps-note", {}, "The map appears with the first cell."));
      if (this.layer === "areas") {
        this.here = h("b");
        box.append(h("p.ps-note", {}, "Lines part the places that different cells serve. Select a cell to see its area. ", this.here));
      } else {
        box.append(h("div.ps-ramp", { style: `background:linear-gradient(90deg,${L.stops.map(c => `rgb(${c})`).join(",")})` }, this.needle = h("i", { hidden: true })),
          h("div.ps-ends", {}, h("span", {}, num(L.lo)), this.here = h("b"), h("span", {}, `${num(L.hi)} ${L.unit}`)));
      }
      if (!some) box.append(h("p.ps-note", {}, "Working out the map…"));
      else if (this.now && this.now.live && !this.trial && this.layer !== "gain")
        box.append(h("label.ps-check", { style: "margin:8px 0 0" }, h("input", { type: "checkbox", checked: this.learned, onchange: e => { this.learned = e.target.checked; this._mapLater(0); } }), "with what the twin has learned"));
    }

    // the value under the pointer
    _read(px, py) {
      const m = this.trial ? this.trial.result && this.trial.result.after : this.maps;
      if (!this.here || !m) return;
      const p = px == null ? null : this.view.onPlane(px, py), i = p ? Math.round((p[0] - m.x0) / m.spacing) : -1, j = p ? Math.round((p[1] - m.y0) / m.spacing) : -1;
      const k = i >= 0 && j >= 0 && i < m.nx && j < m.ny ? j * m.nx + i : -1, L = LAYERS[this.layer];
      if (this.layer === "areas") { this.here.textContent = k >= 0 && m.serving[k] >= 0 ? `Here: ${m.cells[m.serving[k]]}` : ""; return; }
      const x = k >= 0 ? (this.layer === "gain" ? this.trial.result.gain : m[this.layer])[k] : NaN;
      this.here.textContent = isFinite(x) ? `${this.layer === "gain" ? signed(x) : num(x, L.digits)} ${L.unit}` : "";
      this.needle.hidden = !isFinite(x);
      this.needle.style.left = Math.max(0, Math.min(100, 100 * (x - L.lo) / (L.hi - L.lo))) + "%";
    }

    // -------------------------------------------------------------- trying changes
    startTrial() {
      if (this.trial) return;
      this.trial = { ops: [], undo: [], result: null };
      this.before = this.layer;
      this._banner(); this._layers(); this._panel(); this._bar(); this._toMap();
    }

    async endTrial(keep) {
      const t = this.trial;
      if (!t) return;
      const ops = t.ops.flat();
      t.undo.reverse().forEach(u => u.forEach(o => carryOut(this.doc, o)));
      this.trial = null;
      if (this.layer === "gain") this.layer = this.before && this.before !== "gain" ? this.before : "level";
      this._layers(); this._banner();
      if (keep && ops.length) await this.edit(...ops); else { this._gone(); this._changed(true); }
      this._paint(); this._panel();
      if (!this.maps) this._mapLater(0);
    }

    _banner() {
      if (this._trialBar) this._trialBar.remove();
      this._trialBar = null;
      if (!this.trial) return;
      this.ui.view.append(this._trialBar = h("div.ps-card.ps-trial", {}, h("span", {}, "You are trying changes. The twin stays as it is."),
        h("button.ps-main", { type: "button", onclick: () => this.endTrial(true) }, "Take over"), h("button", { type: "button", onclick: () => this.endTrial(false) }, "Discard")));
    }

    _tryOut() { clearTimeout(this._tryTimer); this._tryTimer = setTimeout(() => this._tryNow(), 300); }

    async _tryNow() {
      const t = this.trial;
      if (!t) return;
      if (t.busy) { t.again = true; return; }
      const ops = t.ops.flat();
      if (!ops.length) { t.result = null; this._paint(); this._panel(); return; }
      t.busy = true;
      try {
        const r = await this.call("what_if", { ops, points: this.opts.points ? Math.min(this.opts.points, 1000) : 1400 });
        if (this.trial === t) {
          t.result = { table: r.table, gain: floats(r.gain), after: this._decode(r.after), before: this._decode(r.before) };
          if (this.layer !== "gain" && !t.shown) { this.layer = "gain"; t.shown = true; }
          this._layers(); this._paint(); this._trialPanel();
        }
      } catch (e) { /* said already */ }
      t.busy = false;
      if (t.again) { t.again = false; this._tryNow(); }
    }

    // -------------------------------------------------------------- looking at a place
    _lookLater() { if (this.sel && (this.sel.what === "place" || this.sel.what === "phone")) this._look(); }

    async _look() {
      const s = this.sel, p = this._thing(s);
      if (!s || !p || (s.what !== "place" && s.what !== "phone") || this._looking) return;
      this._looking = true;
      const cell = s.cell && this.doc.cell[s.cell] ? s.cell : null;
      try {
        const r = await this.call("look", Object.assign({ live: this.learned, cell }, s.what === "place" ? { point: s.point } : { phone: s.id, point: [p.x, p.y] }), true);
        if (this.sel === s) { this.seen = r; this._showPaths(); this._lookPanel(); }
      } catch (e) { if (!this.lost) this.say(e.message, true); }
      this._looking = false; this._lookAt = performance.now();
      if (this.sel !== s) this._lookLater();
    }

    _showPaths() {
      const r = this.seen, lines = [], q = this.sel && this.sel.what === "phone" && this._thing(this.sel);
      if (r) {
        const best = Math.max(...r.paths.map(p => p.level));
        for (const p of r.paths.slice().reverse()) {
          const c = (PATHS[p.kind] || PATHS.reflection)[1], k = Math.max(0.25, 1 - (best - p.level) / 45), n = p.points.length - 1;
          for (let i = 1; i <= n; i++) lines.push({ a: p.points[i - 1], b: q && i === n ? [q.sx, q.sy, p.points[n][2]] : p.points[i], color: [...c, k], width: p.level > best - 10 ? 2.6 : 1.7 });
        }
      }
      this.view.setLines("paths", lines);
    }

    // -------------------------------------------------------------- selecting and tools
    select(s) {
      this.sel = s;
      if (!s || (s.what !== "place" && s.what !== "phone")) { this.seen = null; this.view.setLines("paths", null); }
      this._things(); this._marks(); this._panel();
      if (this.layer === "areas") this._paint();
      if (s && (s.what === "place" || s.what === "phone")) { this.seen = null; this._look(); }
    }

    // what a button in the panel has done shows on the map and at the top of the panel; on a phone both can be out of sight
    _toMap() {
      this.ui.panel.scrollTop = 0;
      const r = this.ui.view.getBoundingClientRect(), seen = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
      if (seen < 0.6 * Math.min(r.height, innerHeight)) this.ui.view.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth" });
    }

    setTool(name) {
      this.tool = name; this.draft = null; this.ghost = null;
      for (const b of this.ui.tools.children) b.setAttribute("aria-pressed", b.dataset.tool === name);
      const more = this.ui.more;
      more.textContent = "";
      const pick = (label, list, now, set) => { more.append(h("span", {}, label), ...list.map(([v, t]) => h("button.ps-plain", { type: "button", "aria-pressed": String(v === now), onclick: () => { set(v); this.setTool(name); this.view.canvas.focus(); } }, t))); };
      if (name === "vehicle") pick("Kind", Object.entries(KIND_NAMES), this.kind, v => { this.kind = v; });
      if (name === "cell") pick("Antennas", [[1, "One"], [3, "Three sectors"]], this.sectors, v => { this.sectors = v; });
      more.hidden = !more.childNodes.length;
      this.ui.hint.textContent = HINTS[name] || "";
      this.ui.hint.hidden = !HINTS[name];
      this.ui.hint.classList.toggle("ps-low", !more.hidden);
      this.view.canvas.classList.toggle("ps-draw", name !== "select");
      this._marks(); this.view.draw();
    }

    remove() {
      const s = this.sel;
      if (!s || !["building", "cell", "object", "mesh"].includes(s.what) || !this.doc[s.what][s.id]) return;
      this.sel = null;
      this.edit({ op: "remove", what: s.what, id: s.id });
      this._marks();
    }

    duplicate() {
      const s = this.sel, v = s && this.doc[s.what] && this.doc[s.what][s.id];
      if (!v) return;
      const w = clone(v), id = this._newId(s.what), d = 10;
      if (s.what === "building") { const x = v.footprint.map(p => p[0]), k = Math.max(...x) - Math.min(...x) + 5; w.footprint = v.footprint.map(p => [p[0] + k, p[1]]); w.name = ""; } else w.position = [v.position[0] + d, v.position[1], v.position[2]];
      this.edit({ op: "add", what: s.what, id, value: w });
      this.select({ what: s.what, id });
    }

    _place(hit, more) {
      const [x, y, z] = hit.point.map(q => Math.round(q * 10) / 10), roof = hit.what === "building" || hit.what === "mesh";
      if (this.tool === "look") { this.place = { x, y }; const hz = roof ? z + 1.5 : null; this.select({ what: "place", id: "here", point: hz == null ? [x, y] : [x, y, hz] }); return; }
      if (this.tool === "vehicle") {
        const id = this._newId("object"), s = this.kind === "box" ? { size: [6, 2.4, 2.6] } : {};
        this.edit({ op: "add", what: "object", id, value: Object.assign({ kind: this.kind, position: [x, y, this.kind === "drone" ? z + 30 : z], heading: Math.round((this._grain(x, y) / RAD) * 10) / 10, velocity: [0, 0, 0], size: null, material: "itu-metal" }, s) });
        if (!more) { this.setTool("select"); this.select({ what: "object", id }); }
        return;
      }
      const n = this.sectors, z1 = Math.round((roof ? z + 3 : z + 20) * 10) / 10, ops = [];
      let base = 1;
      while (["1", "2", "3", ""].some(k => (`site ${base}` + (k && "-" + k)) in this.doc.cell)) base++;
      for (let i = 0; i < n; i++) ops.push({ op: "add", what: "cell", id: `site ${base}` + (n > 1 ? `-${i + 1}` : ""),
        value: { position: [x, y, z1], power_dbm: 43, azimuth_deg: n > 1 ? [90, -30, -150][i] : 0, downtilt_deg: 6, element: "3gpp", rows: 8, cols: 1, on: true } });
      const first = !Object.keys(this.doc.cell).length;
      this.edit(...ops);
      if (first && this.layer === "none") this.setLayer("level");
      if (!more) { this.setTool("select"); this.select({ what: "cell", id: ops[0].id }); }
    }

    // direction of the walls around here, to draw along the street grid
    _grain(x, y) {
      let best = 0, near = 150;
      for (const s of this.view.solids) {
        const d = Math.hypot((s.box[0] + s.box[2]) / 2 - x, (s.box[1] + s.box[3]) / 2 - y);
        if (d > near) continue;
        near = d;
        let long = 0;
        s.outline.forEach((p, i) => { const q = s.outline[(i + 1) % s.outline.length], l = Math.hypot(q[0] - p[0], q[1] - p[1]); if (l > long) { long = l; best = Math.atan2(q[1] - p[1], q[0] - p[0]); } });
      }
      const quarter = Math.PI / 2;
      best = ((best % quarter) + quarter) % quarter;
      return best > quarter / 2 ? best - quarter : best;
    }

    // the next corner: at a right angle to the last side when it is nearly one
    _snap(p, free) {
      const c = this.draft.corners, n = c.length;
      if (free || !n) return p;
      const a = c[n - 1], z = n > 1 ? Math.atan2(a[1] - c[n - 2][1], a[0] - c[n - 2][0]) : this._grain(a[0], a[1]), l = Math.hypot(p[0] - a[0], p[1] - a[1]), t = Math.atan2(p[1] - a[1], p[0] - a[0]);
      const k = Math.round((t - z) / (Math.PI / 4)) * Math.PI / 4 + z, off = Math.abs(Math.atan2(Math.sin(t - k), Math.cos(t - k)));
      return off < 0.12 ? [a[0] + l * Math.cos(k), a[1] + l * Math.sin(k)] : p;
    }

    _rectangle(a, b) {
      const g = this._grain(a[0], a[1]), c = Math.cos(g), s = Math.sin(g), dx = b[0] - a[0], dy = b[1] - a[1], u = dx * c + dy * s, v = -dx * s + dy * c;
      return [a, [a[0] + u * c, a[1] + u * s], [a[0] + u * c - v * s, a[1] + u * s + v * c], [a[0] - v * s, a[1] + v * c]];
    }

    _finish(corners) {
      this.draft = null;
      let p = corners.map(q => [Math.round(q[0] * 100) / 100, Math.round(q[1] * 100) / 100]);
      p = p.filter((q, i) => { const r = p[(i + 1) % p.length]; return Math.hypot(q[0] - r[0], q[1] - r[1]) > 0.05; });
      if (p.length < 3 || Math.abs(area2(p)) < 2) { this.view.draw(); return; }
      if (area2(p) < 0) p.reverse();
      const id = this._newId("building");
      this.edit({ op: "add", what: "building", id, value: { name: "", footprint: p, height: this.tall, base: this.view.lift, material: "concrete", roof_material: null } }).then(ok => { if (!ok) this.select(null); });
      this.setTool("select");
      this.select({ what: "building", id });
    }

    // -------------------------------------------------------------- pointer
    _pointer(cv) {
      const pts = new Map(), v = this.view;
      let down = null, pinch = null;
      const at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
      cv.addEventListener("contextmenu", e => e.preventDefault());
      cv.addEventListener("pointerdown", e => {
        cv.focus({ preventScroll: true });
        try { cv.setPointerCapture(e.pointerId); } catch (x) { /* a made-up pointer */ }
        const p = at(e);
        pts.set(e.pointerId, p); v.halt();
        if (pts.size === 2) { down = null; const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 }; return; }
        const hit = v.pick(p[0], p[1]);
        down = { p, last: p, hit, moved: false, mode: e.button === 2 || e.shiftKey && this.tool === "select" ? "pan" : e.button === 1 || e.altKey ? "orbit" : null, touch: e.pointerType === "touch" };
        if (!down.mode && this.tool === "building") down.mode = "draw";
        if (!down.mode && this.tool === "select" && hit && this.sel && hit.what === this.sel.what && hit.id === this.sel.id && this._mine(this.sel)) down.mode = "move";
        if (!down.mode) down.mode = "orbit";
      });
      cv.addEventListener("pointermove", e => {
        const p = at(e);
        if (!pts.has(e.pointerId)) return this._hover(p, e);
        pts.set(e.pointerId, p);
        if (pinch && pts.size === 2) {
          const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2;
          v.zoom(pinch.d / Math.max(d, 1), x, y); v.pan(pinch.x, pinch.y, x, y);
          pinch = { d, x, y };
          return;
        }
        if (!down) return;
        if (!down.moved && Math.hypot(p[0] - down.p[0], p[1] - down.p[1]) < (down.touch ? 9 : 4)) return;
        if (!down.moved) { down.moved = true; cv.classList.add("ps-drag"); if (down.mode === "move") this._grab("move", down.hit.point); }
        if (down.mode === "pan") v.pan(...down.last, ...p);
        else if (down.mode === "orbit") v.orbit(p[0] - down.last[0], p[1] - down.last[1]);
        else if (down.mode === "move") this._pull(p, e);
        else if (down.mode === "draw" && !(this.draft && this.draft.corners.length)) {
          const a = v.onPlane(...down.p), b = v.onPlane(...p);
          if (a && b) { this.draft = { corners: [], box: this._rectangle(a, b) }; v.draw(); }
        }
        down.last = p;
      });
      const up = e => {
        const p = pts.get(e.pointerId);
        pts.delete(e.pointerId);
        cv.classList.remove("ps-drag");
        if (pts.size < 2) pinch = null;
        const d = down;
        down = null;
        if (!d || !p) return;
        if (e.type === "pointercancel") { this._drop(true); this.draft = null; return; }
        if (d.mode === "move" && d.moved) return this._drop();
        if (this.draft && this.draft.box) return this._finish(this.draft.box);
        if (d.moved || e.button === 2) return;
        this._click(p, e, d.hit);
      };
      cv.addEventListener("pointerup", up);
      cv.addEventListener("pointercancel", up);
      cv.addEventListener("pointerleave", () => { if (!pts.size) { this._read(null); this.ghost = null; v.draw(); } });
      cv.addEventListener("dblclick", e => {
        if (this.draft && this.draft.corners.length > 2) return this._finish(this.draft.corners);
        if (this.tool !== "select") return;
        const hit = v.pick(...at(e));
        if (hit && hit.id) this.frame({ what: hit.what, id: hit.id });
      });
      cv.addEventListener("wheel", e => {
        if (this.opts.embedded && !e.ctrlKey && document.activeElement !== cv && !this.el.classList.contains("ps-wide")) return;      // the page around it scrolls until one clicks here
        e.preventDefault(); v.halt();
        v.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY * (e.deltaMode ? 16 : 1))) * 0.0032), ...at(e));
      }, { passive: false });
    }

    _hover(p, e) {
      if (e.pointerType === "touch") return;
      const cv = this.view.canvas;
      this._read(...p);
      if (this.tool === "select") {
        const hit = this.view.pick(...p), some = hit && hit.id && hit.what !== "mesh";
        cv.classList.toggle("ps-over", !!some);
        cv.classList.toggle("ps-move", !!(some && this.sel && this.sel.id === hit.id && this.sel.what === hit.what && this._mine(this.sel)));
        cv.title = some ? hit.id : "";
        return;
      }
      cv.title = "";
      cv.classList.remove("ps-over", "ps-move");
      if (this.tool === "building") {
        const q = this.view.onPlane(...p);
        this.ghost = q ? { point: q, free: e.altKey } : null;
      } else { const hit = this.view.pick(...p, { surface: true }); this.ghost = hit ? { point: hit.point, hit } : null; }
      this.view.draw();
    }

    _click(p, e, hit) {
      if (this.tool === "select") {
        if (!hit || !hit.id) return this.select(null);
        return this.select({ what: hit.what, id: hit.id });
      }
      if (this.tool === "building") {
        const q = this.view.onPlane(...p);
        if (!q) return;
        const d = this.draft || (this.draft = { corners: [] }), first = d.corners[0] && this.view.project([...d.corners[0], this.view.lift]);
        if (d.corners.length > 2 && first && Math.hypot(first[0] - p[0], first[1] - p[1]) < 14) return this._finish(d.corners);
        d.corners.push(this._snap([q[0], q[1]], e.altKey));
        this.view.draw();
        return;
      }
      const on = this.view.pick(...p, { surface: true });
      if (on) this._place(on, e.shiftKey);
    }

    frame(s) {
      const v = this._thing(s);
      if (!v) return this.fit();
      if (s.what === "building") {
        const x = v.footprint.map(p => p[0]), y = v.footprint.map(p => p[1]), a = Math.min(...x), b = Math.max(...x), c = Math.min(...y), d = Math.max(...y);
        this.view.look([(a + b) / 2, (c + d) / 2, v.base + v.height / 3], Math.max(25, Math.hypot(b - a, d - c), v.height));
      } else if (s.what === "cell") this.view.look([v.position[0], v.position[1], this.view.lift + v.position[2] / 2], 110);
      else if (v.x != null) this.view.look([v.x, v.y, this.view.lift], 60);
      else if (v.position) this.view.look(v.position, 30);
    }

    // may this be moved by hand?
    _mine(s) { const v = this._thing(s); return !!v && ["building", "cell", "object"].includes(s.what) && !(s.what === "object" && this.tracks.get("o " + s.id) && this.tracks.get("o " + s.id).live); }

    // -------------------------------------------------------------- handles
    _grab(how, point, i) {
      const s = this.sel, v = this.doc[s.what][s.id];
      this.drag = { how, i, what: s.what, id: s.id, from: clone(v), start: point, value: null };
      if (s.what === "building") { this._city(); this.view.setMoving(this._solid(s.id, v, m => this.view.colors.building)); }
    }

    _pull(p, e) {
      const g = this.drag;
      if (!g) return;
      const v = g.from, view = this.view, r1 = x => Math.round(x * 10) / 10, z = g.start[2];
      const q = g.how === "height" ? null : view.onPlane(p[0], p[1], z);
      if (g.how !== "height" && !q) return;
      const dx = q ? q[0] - g.start[0] : 0, dy = q ? q[1] - g.start[1] : 0;
      if (g.how === "height") {
        const a = view.project(g.start), b = view.project([g.start[0], g.start[1], z + 1]);
        if (!a || !b) return;
        const up = [b[0] - a[0], b[1] - a[1]], l2 = Math.max(up[0] ** 2 + up[1] ** 2, 0.04), d = ((p[0] - g.p[0]) * up[0] + (p[1] - g.p[1]) * up[1]) / l2;
        g.value = g.what === "building" ? { height: Math.max(1, Math.round((v.height + d) * 2) / 2) } : { position: [v.position[0], v.position[1], r1(Math.max(this.view.lift + 0.5, v.position[2] + d))] };
      } else if (g.what === "building") {
        const f = v.footprint;
        if (g.how === "move") g.value = { footprint: f.map(c => [r1(c[0] + dx), r1(c[1] + dy)]) };
        if (g.how === "corner") g.value = { footprint: f.map((c, i) => i === g.i ? [r1(c[0] + dx), r1(c[1] + dy)] : c) };
        if (g.how === "side") { const n = f.slice(); n.splice(g.i + 1, 0, [r1(q[0]), r1(q[1])]); g.value = { footprint: n }; }
        if (g.how === "turn") {
          const [cx, cy] = g.center;
          let a = Math.atan2(q[1] - cy, q[0] - cx) - Math.atan2(g.start[1] - cy, g.start[0] - cx);
          a = Math.round(a / RAD / (e.shiftKey ? 15 : 1)) * (e.shiftKey ? 15 : 1) * RAD;
          const c = Math.cos(a), s = Math.sin(a);
          g.value = { footprint: f.map(k => [cx + (k[0] - cx) * c - (k[1] - cy) * s, cy + (k[0] - cx) * s + (k[1] - cy) * c].map(x => Math.round(x * 100) / 100)) };
          g.angle = a / RAD;
        }
      } else if (g.how === "move") g.value = { position: [r1(v.position[0] + dx), r1(v.position[1] + dy), v.position[2]] };
      else if (g.how === "turn") {
        const step = e.shiftKey ? 15 : 1, a = wrap(Math.round(Math.atan2(q[1] - v.position[1], q[0] - v.position[0]) / RAD / step) * step);
        g.value = g.what === "cell" ? { azimuth_deg: a } : { heading: a };
      }
      if (g.what === "building") view.setMoving(this._solid(g.id, Object.assign({}, v, g.value), () => view.colors.building));
      this._things(); this._marks(); this._fields(g.value);
    }

    _drop(cancel) {
      const g = this.drag;
      this.drag = null;
      if (!g) return;
      this.view.setMoving(null);
      if (cancel || !g.value) { this._changed(g.what === "building"); return; }
      if (g.value.height) this.tall = g.value.height;
      this.edit({ op: "set", what: g.what, id: g.id, value: g.value });
    }

    // a handle that follows the pointer: `how` as in _pull, `point` where it sits
    _handle(kind, point, how, i, cls = "", mark = null) {
      const g = svg("g", { class: "ps-handle " + cls }, this.gHandles), r = kind === "small" ? 4 : 6;
      svg("circle", { class: "ps-hit", r: 13 }, g);
      svg("circle", { class: "ps-knob", r: mark ? 9 : r }, g);
      if (mark) svg("path", { d: mark, transform: "scale(.5) translate(-12 -12)", "stroke-width": 3.4 }, g);
      this.knobs.push({ g, point });
      g.addEventListener("pointerdown", e => {
        if (e.button) return;
        e.preventDefault(); e.stopPropagation();
        const box = this.view.canvas.getBoundingClientRect(), at = x => [x.clientX - box.left, x.clientY - box.top];
        this.view.canvas.focus({ preventScroll: true }); this.view.halt();
        const start = this.view.onPlane(...at(e), point()[2]);
        this._grab(how, how === "height" || !start ? point() : start, i);
        this.drag.p = at(e);
        if (how === "turn" && this.drag.what === "building") this.drag.center = this._middle(this.drag.from.footprint);
        const move = x => this._pull(at(x), x), stop = x => { root.removeEventListener("pointermove", move); root.removeEventListener("pointerup", stop); root.removeEventListener("pointercancel", stop); this._drop(x.type === "pointercancel"); this._marks(); };
        root.addEventListener("pointermove", move); root.addEventListener("pointerup", stop); root.addEventListener("pointercancel", stop);
      });
      if (how === "corner") {
        g.addEventListener("dblclick", e => {
          e.stopPropagation();
          const f = this.doc.building[this.sel.id].footprint;
          if (f.length > 3) this.edit({ op: "set", what: "building", id: this.sel.id, value: { footprint: f.filter((c, k) => k !== i) } });
        });
        svg("title", {}, g, "Drag to move this corner, double-click to remove it");
      }
      if (how === "side") svg("title", {}, g, "Drag to add a corner");
      if (how === "height") svg("title", {}, g, "Drag up or down");
      if (how === "turn") svg("title", {}, g, "Drag to turn, with Shift in steps of 15 degrees");
      return g;
    }

    _middle(p) { let x = 0, y = 0; for (const c of p) { x += c[0]; y += c[1]; } return [x / p.length, y / p.length]; }

    // what the selected thing looks like right now, while it is being changed too
    _shape() {
      const s = this.sel, v = s && this.doc[s.what] && this.doc[s.what][s.id];
      return v && this.drag && this.drag.value ? Object.assign({}, v, this.drag.value) : v;
    }

    // outline and handles of the selection
    _marks() {
      const s = this.sel, v = this._shape(), key = s ? `${s.what} ${s.id} ${this.tool} ${s.what === "building" && v ? v.footprint.length : 0} ${this._mine(s)}` : "";
      if (s && s.what === "building" && v) {
        const lines = [], f = v.footprint, z0 = v.base, z1 = v.base + v.height, color = [...ACCENT, 1];
        f.forEach((a, i) => {
          const b = f[(i + 1) % f.length];
          lines.push({ a: [...a, z1], b: [...b, z1], color, width: 2.4 }, { a: [...a, z0], b: [...b, z0], color, width: 1.6 }, { a: [...a, z0], b: [...a, z1], color, width: 1.6 });
        });
        this.view.setLines("selection", lines);
      } else this.view.setLines("selection", null);
      if (key === this._marked && !(this.drag && !this.drag.value)) { this.view.draw(); return; }
      if (this.drag) { this.view.draw(); return; }              // the handle in the hand stays
      this._marked = key;
      this.gHandles.textContent = ""; this.knobs = []; this.stem = null;
      if (!s || !v || this.tool !== "select" || !this._mine(s)) { this.view.draw(); return; }
      const now = () => this._shape() || v;
      if (s.what === "building") {
        const f = v.footprint, top = () => now().base + now().height;
        if (f.length <= 40) {
          f.forEach((_, i) => this._handle("small", () => { const p = now().footprint, a = p[i % p.length], b = p[(i + 1) % p.length]; return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, top()]; }, "side", i, "ps-faint"));
          f.forEach((_, i) => this._handle("corner", () => { const p = now().footprint; return [...p[i % p.length], top()]; }, "corner", i));
        }
        this._handle("big", () => [...this._middle(now().footprint), top()], "height", 0, "", "M12 3v18M7 8l5-5 5 5M7 16l5 5 5-5");
        const reach = Math.max(...f.map(p => Math.hypot(p[0] - this._middle(f)[0], p[1] - this._middle(f)[1])));
        let turn = this._grain(...f[0]) + Math.PI / 2;
        const spot = () => { const m = this._middle(now().footprint), a = turn + (this.drag && this.drag.angle || 0) * RAD; return [m[0] + (reach + 6) * Math.cos(a), m[1] + (reach + 6) * Math.sin(a), top()]; };
        this._handle("big", spot, "turn", 0, "", ICONS.azimuth);
      } else if (s.what === "cell") {
        const tip = () => { const c = this.view.cells.find(x => x.id === s.id), f = c && this.view._fan(c, this.view._camera()); return f ? f.tip : now().position; };
        if (v.element !== "omni") this._handle("big", tip, "turn", 0, "", ICONS.azimuth);
        const above = () => { const p = now().position, q = this.view.project(p); return [p[0], p[1], p[2] + (q ? q[2] * 0.045 : 5)]; };
        this._handle("big", above, "height", 0, "", "M12 3v18M7 8l5-5 5 5M7 16l5 5 5-5");
      } else {
        const l = ((v.size || this.kinds[v.kind] || [4])[0]) / 2 + 4;
        this._handle("big", () => { const w = now(), a = w.heading * RAD; return [w.position[0] + l * Math.cos(a), w.position[1] + l * Math.sin(a), w.position[2] + 1]; }, "turn", 0, "", ICONS.azimuth);
        if (v.kind === "drone") this._handle("big", () => { const w = now(); return [w.position[0], w.position[1], w.position[2] + 4]; }, "height", 0, "", "M12 3v18M7 8l5-5 5 5M7 16l5 5 5-5");
      }
      this.view.draw();
    }

    // everything in the overlay follows the camera
    _overlay(cam) {
      const v = this.view, P = p => v.project(p, cam);
      this.ui.north.firstChild.style.transform = `rotate(${(v.az / RAD + 90).toFixed(1)}deg)`;
      for (const k of this.knobs || []) {
        const p = P(k.point());
        k.g.setAttribute("visibility", p ? "visible" : "hidden");
        if (p) k.g.setAttribute("transform", `translate(${p[0].toFixed(1)} ${p[1].toFixed(1)})`);
      }
      const m = this.gMarks;
      m.textContent = "";
      const d = this.draft, z = v.lift;
      if (this.tool === "building") {
        const g = this.ghost && !(d && d.box) ? (d && d.corners.length ? this._snap(this.ghost.point, this.ghost.free) : this.ghost.point) : null;
        const c = d ? d.box || d.corners.concat(g ? [[g[0], g[1]]] : []) : [], q = c.map(p => P([p[0], p[1], z])).filter(Boolean);
        if (q.length > 1) svg(q.length > 2 ? "polygon" : "polyline", { class: "ps-draft", points: q.map(p => `${p[0]},${p[1]}`).join(" ") }, m);
        const len = (a, b) => {
          const l = Math.hypot(a[0] - b[0], a[1] - b[1]), p = P([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z]);
          if (p && l > 0.5) svg("text", { class: "ps-measure", x: p[0], y: p[1] - 7 }, m, num(l, 1) + " m");
        };
        if (d && d.box) { len(c[0], c[1]); len(c[1], c[2]); } else if (c.length > 1) len(c[c.length - 2], c[c.length - 1]);
        if (d && !d.box) d.corners.forEach(p => { const s = P([p[0], p[1], z]); if (s) svg("circle", { class: "ps-corner", cx: s[0], cy: s[1], r: 5 }, m); });
        else if (g) { const s = P(g); if (s) svg("circle", { class: "ps-corner", cx: s[0], cy: s[1], r: 4 }, m); }
      } else if (this.ghost && this.tool !== "select") {
        const p = this.ghost.point, up = this.tool === "cell" ? (this.ghost.hit.what === "ground" ? 20 : 3) : 0, a = P(p), b = P([p[0], p[1], p[2] + up]);
        if (a && b) { svg("line", { class: "ps-stem", x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, m); svg("circle", { class: "ps-corner", cx: b[0], cy: b[1], r: 5 }, m); }
      }
      if (this.sel && this.sel.what === "place") {
        const p = P(this.seen ? this.seen.point : [...this.sel.point.slice(0, 2), this.sel.point[2] || z + 1.5]);
        if (p) { svg("circle", { class: "ps-here", cx: p[0], cy: p[1], r: 9 }, m); svg("circle", { cx: p[0], cy: p[1], r: 3.5, fill: "#fff" }, m); }
      }
      if (this.drag && this.drag.value) {                      // the size while pulling
        const g = this.drag, val = g.value, s = this._shape(), at = g.what === "building" ? [...this._middle(s.footprint), s.base + s.height] : s.position, p = P(at);
        const t = val.height ? num(val.height, 1) + " m" : val.azimuth_deg != null ? num(val.azimuth_deg) + "°" : val.heading != null ? num(val.heading) + "°" : g.how === "turn" ? num(g.angle) + "°" : g.how === "height" ? num(val.position[2], 1) + " m" : null;
        if (p && t) svg("text", { class: "ps-measure", x: p[0], y: p[1] - (g.what === "cell" ? 52 : 22) }, m, t);
      }
      this._tags(P);
    }

    // names of the cells: not over each other, the selected one first
    _tags(P) {
      const g = this.gTags, sel = this.sel, taken = [];
      g.textContent = "";
      const groups = new Map();
      for (const c of this.view.cells) { const k = c.position.map(x => x.toFixed(1)).join(); groups.set(k, (groups.get(k) || []).concat(c)); }
      const all = [];
      for (const list of groups.values()) {
        const chosen = list.find(c => sel && sel.what === "cell" && sel.id === c.id), bad = list.filter(c => this._silent(c.id));
        const stem = list.length > 1 && list.every(c => /-\d+$/.test(c.id)) ? list[0].id.replace(/-\d+$/, "") : null, name = chosen ? chosen.id : bad.length ? bad.map(c => c.id).join(", ") + " silent" : stem || list.map(c => c.id).slice(0, 2).join(", ");
        all.push({ name, rank: chosen ? 0 : bad.length ? 1 : 2, at: list[0].position, cls: chosen ? " ps-strong" : bad.length ? " ps-silent" : "" });
      }
      const t = sel && this.tracks.get(sel.what[0] + " " + sel.id);
      if (t && !t.coming && (sel.what === "phone" || sel.what === "object" && t.live)) all.push({ name: sel.id, rank: 0, at: [t.sx, t.sy, this.view.lift + 1.5], cls: " ps-strong" });
      all.sort((a, b) => a.rank - b.rank);
      for (const t of all) {
        const p = P(t.at);
        if (!p) continue;
        const x = p[0], y = p[1] + 25, w = 3.6 * t.name.length + 6;
        if (taken.some(q => Math.abs(q[0] - x) < q[2] + w && Math.abs(q[1] - y) < 15)) continue;
        taken.push([x, y, w]);
        svg("text", { class: "ps-tag" + t.cls, x: x.toFixed(1), y: y.toFixed(1) }, g, t.name);
      }
    }

    // -------------------------------------------------------------- keys
    _key(e) {
      const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName), cmd = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
      const did = () => { e.preventDefault(); e.stopPropagation(); };
      if (e.key === "Escape") {
        if (typing) return e.target.blur();
        if (this.draft) { this.draft = null; this.view.draw(); return did(); }
        if (this.drag) return;
        if (this.tool !== "select") { this.setTool("select"); return did(); }
        if (this.sel) { this.select(null); return did(); }
        if (this.el.classList.contains("ps-wide")) { this.expand(false); return did(); }
        return;
      }
      if (typing) return;
      if (cmd && k === "z") { did(); return this.back(e.shiftKey ? "redo" : "undo"); }
      if (cmd && k === "y") { did(); return this.back("redo"); }
      if (cmd && k === "d" && this.sel) { did(); return this.duplicate(); }
      if (cmd && k === "s" && !this.opts.app) { did(); return this.save(); }
      if (cmd || e.altKey) return;
      if (e.target.tagName === "BUTTON" && (e.key === "Enter" || e.key === " ")) return;
      if (e.key === "Enter" && this.draft && this.draft.corners.length > 2) { did(); return this._finish(this.draft.corners); }
      if (e.key === "Delete" || e.key === "Backspace") { did(); return this.draft ? this.back() : this.remove(); }
      if (e.key.startsWith("Arrow")) {
        did();
        const d = e.shiftKey ? 10 : 1, v = this.view, a = v.az + Math.PI, [f, r] = { arrowup: [1, 0], arrowdown: [-1, 0], arrowleft: [0, -1], arrowright: [0, 1] }[k];
        const dx = f * Math.cos(a) + r * Math.sin(a), dy = f * Math.sin(a) - r * Math.cos(a);
        if (this.sel && this._mine(this.sel)) {
          // along the axis that is nearest to the way it looks
          const [x, y] = Math.abs(dx) > Math.abs(dy) ? [Math.sign(dx) * d, 0] : [0, Math.sign(dy) * d], w = this.doc[this.sel.what][this.sel.id];
          this.edit({ op: "set", what: this.sel.what, id: this.sel.id, value: this.sel.what === "building" ? { footprint: w.footprint.map(p => [p[0] + x, p[1] + y]) } : { position: [w.position[0] + x, w.position[1] + y, w.position[2]] } });
          return this._marks();
        }
        v.target[0] += dx * v.dist * 0.05 * d; v.target[1] += dy * v.dist * 0.05 * d;
        return v.draw();
      }
      if (k === "f") { did(); return this.sel ? this.frame(this.sel) : this.fit(); }
      if (k === "t") { did(); return this.fromAbove(); }
      if (k === "q" || k === "e") { did(); return this.view.orbit(k === "q" ? 24 : -24, 0); }
      if (k === "+" || k === "=") { did(); return this.view.zoom(0.8); }
      if (k === "-") { did(); return this.view.zoom(1.25); }
      const t = TOOLS.find(x => x[2].toLowerCase() === k);
      if (t) { did(); this.setTool(t[0]); }
    }

    // -------------------------------------------------------------- the panels
    // whom the maker of the map wants to see named, unless the page around does that
    _credit() { const c = this.doc.settings.credit || ""; return c === this.credited ? "" : c.replace(/\(c\)/g, "©"); }

    _bar() {
      const $ = this.ui, s = this.now;
      $.name.textContent = this.doc.settings.name || "site"; $.name.title = this.file || ""; $.credit.textContent = this._credit();
      $.undo.disabled = this.trial ? !this.trial.ops.length : !this.canUndo; $.redo.disabled = !!this.trial || !this.canRedo;
      $.clock.hidden = !(s && s.live);
      if (!s || !s.live) return;
      const kind = s.running ? "pause" : "play";
      if ($.playing !== kind) { $.playing = kind; $.play.replaceChildren(icon(kind)); $.play.title = kind === "pause" ? "Pause" : "Go on"; $.play.setAttribute("aria-label", $.play.title); }
      $.dot.classList.toggle("on", s.running);
      const t = s.now, two = x => String(Math.floor(x)).padStart(2, "0");
      $.time.textContent = (s.running ? "Live " : "Paused ") + (t == null ? "" : t > 1e9 ? new Date(t * 1000).toLocaleTimeString() : `${two(t / 3600)}:${two(t / 60 % 60)}:${two(t % 60)}`);
      $.speed.hidden = s.wall;
      $.pace.hidden = !s.running || s.wall || !(this.pace < ($.pace.hidden ? 0.85 : 1) * s.speed);          // slower than asked
      $.clock.classList.toggle("slow", !$.pace.hidden);
      if (!$.pace.hidden) $.pace.textContent = `runs at ${this.pace < 2 ? Math.max(this.pace, 0.1).toFixed(1) : Math.round(this.pace)} ×`;
      if (document.activeElement !== $.speed) { if (![...$.speed.options].some(o => +o.value === s.speed)) $.speed.append(h("option", { value: s.speed }, `${s.speed} ×`)); $.speed.value = s.speed; }
    }

    _panel() {
      this.ui.panel.classList.toggle("ps-live", !!(this.now && this.now.live && !this.sel));
      if (this.el.contains(document.activeElement) && /^(INPUT|SELECT)$/.test(document.activeElement.tagName) && this.ui.cardBox.contains(document.activeElement) && this._cardFor === this._cardKey()) this._fields(this._shape() || this.doc.settings);
      else this._card();
      this._trialPanel(); this._practice(); this._numbers(); this._cellTable(); this._events(); this._live();
    }

    _cardKey() { const s = this.sel; return s ? `${s.what} ${s.id}` : "site"; }

    // one number, text, choice or switch of the form; `scale`: how it is shown
    _field(label, key, value, { unit = "", step = "any", min, max, scale = 1, digits = 2, choices, get, set } = {}, id = "") {
      const show = v => { const x = get ? get(v) : v[key]; return typeof x === "number" ? String(+(x * scale).toFixed(digits)) : x == null ? "" : x; };
      const send = x => {
        const now = this._shape() || this.doc.settings, val = set ? set(x, now) : { [key]: x };
        const s = this.sel;
        this.edit(s ? { op: "set", what: s.what, id: s.id, value: val } : { op: "settings", value: val });
        this._marks();
      };
      let input;
      if (typeof (get ? get(value) : value[key]) === "boolean") {
        input = h("input", { type: "checkbox", checked: show(value), onchange: () => send(input.checked) });
        this.form.push(v => { input.checked = show(v); });
        return h("label.ps-check", {}, input, label);
      }
      if (choices) {
        input = h("select", { onchange: () => send(input.value === "" ? null : input.value) }, choices.map(([v, t]) => h("option", { value: v }, t)));
        input.value = show(value);
        this.form.push(v => { input.value = show(v); });
        return h("label", {}, label, h("span.ps-in", {}, input));
      }
      const text = typeof (get ? get(value) : value[key]) === "string";
      input = h("input", { type: text ? "text" : "number", step, min, max, maxLength: text ? 200 : undefined, value: show(value) });
      input.addEventListener("keydown", e => { if (e.key === "Enter") input.blur(); });
      input.addEventListener("change", () => {
        if (text) return send(input.value);
        if (input.value === "" || !input.checkValidity()) { this.say(input.validationMessage || "A number, please.", true); input.value = show(this._shape() || this.doc.settings); return; }
        send(+input.value / scale);
      });
      this.form.push(v => { if (document.activeElement !== input || this.drag) input.value = show(v); });
      return h("label", {}, label, h("span.ps-in", { "data-u": unit, style: unit ? `--pad:${14 + 8 * unit.length}px` : "" }, input));
    }

    _fields(value) { if (value) { const v = Object.assign({}, this._shape() || this.doc.settings, value); (this.form || []).forEach(f => f(v)); } }

    _materials(none) {
      const nice = m => { const s = m.replace(/^itu-/, "").replace(/-/g, " "); return s[0].toUpperCase() + s.slice(1) + (m.startsWith("itu-") ? " (ITU)" : ""); };
      return (none ? [["", none]] : []).concat(Object.keys(this.materials || {}).map(m => [m, nice(m)]));
    }

    _card() {
      const box = this.ui.cardBox, s = this.sel, v = this._shape() || this._thing(s);
      box.hidden = false; box.textContent = ""; this.form = [];
      this._cardFor = this._cardKey();
      const head = (name, ...more) => box.append(h("h3", {}, h("span", {}, name), h("i.ps-gap"), ...more));
      const close = () => this._button("Close (Esc)", "close", () => this.select(null), ".ps-icon.ps-plain");
      if (!s) {
        head("Site");
        const d = this.doc.settings, n = k => Object.keys(this.doc[k]).length;
        box.append(this._field("Name", "name", d), h("div.ps-two", {}, this._field("Carrier", "fc", d, { unit: "GHz", scale: 1e-9, min: 0.1, max: 1000, digits: 4 }), this._field("Bandwidth", "bandwidth", d, { unit: "MHz", scale: 1e-6, min: 0.1, max: 100000 })),
          this._field("Ground", "ground_material", d, { choices: this._materials() }),
          h("p.ps-note", { style: "margin:0" }, `${n("building")} buildings, ${n("cell")} cells${n("object") ? `, ${n("object")} vehicles` : ""}${n("mesh") ? `, ${n("mesh")} other shapes` : ""}${n("street") ? `, ${n("street")} streets` : ""}. ${n("building") || n("mesh") ? "Click one to change it." : "Draw a building, or open a map."}`), h("p.ps-note.ps-credit-too", {}, this._credit()));
        if (!n("building") && !n("mesh")) box.append(h("div.ps-row", { style: "margin-top:10px" }, h("button", { type: "button", onclick: async () => { await this.call("new", { city: true }); await this.reload(true); this.setLayer("level"); } }, "Start with a sample city")));
        return;
      }
      if (s.what === "place" || s.what === "phone") { head(s.what === "phone" ? s.id : "What a phone gets here", close()); box.append(this.lookBox = h("div")); this._lookPanel(); return; }
      if (!v) return;
      const mine = this._mine(s), tools = h("div.ps-row", {}, h("button", { type: "button", onclick: () => this.duplicate(), title: "Ctrl+D" }, icon("copy"), "Duplicate"), h("button", { type: "button", onclick: () => this.remove(), title: "Delete" }, icon("trash"), "Remove"));
      head(s.what === "building" && v.name ? v.name : s.id, close());
      if (s.what === "building") {
        box.append(h("div.ps-two", {}, this._field("Height", "height", v, { unit: "m", min: 0.1, max: 2000 }), this._field("Starts at", "base", v, { unit: "m" })),
          this._field("Walls", "material", v, { choices: this._materials() }), this._field("Roof", "roof_material", v, { choices: this._materials("Like the walls") }),
          h("p.ps-note", {}, `${num(Math.abs(area2(v.footprint)) / 2)} m², ${v.footprint.length} corners. Drag the building or its handles.`), tools);
      } else if (s.what === "cell") {
        box.append(this._field("On the air", "on", v),
          h("div.ps-two", {}, this._field("Power", "power_dbm", v, { unit: "dBm", min: -50, max: 90, digits: 1 }), this._field("Height", "position", v, { unit: "m", get: c => c.position[2], set: (x, c) => ({ position: [c.position[0], c.position[1], x] }) }),
            this._field("Direction", "azimuth_deg", v, { unit: "°", digits: 1, min: -3600, max: 3600 }), this._field("Downtilt", "downtilt_deg", v, { unit: "°", digits: 1, min: -90, max: 90 })),
          this._field("Antenna", "element", v, { choices: [["3gpp", "Sector (3GPP element)"], ["omni", "All directions"]] }),
          h("div.ps-two", {}, this._field("Rows", "rows", v, { min: 1, max: 64, step: 1 }), this._field("Columns", "cols", v, { min: 1, max: 64, step: 1 })),
          h("p.ps-note", {}, "Directions count from east, counter-clockwise."), this.cellNote = h("p.ps-note", { hidden: true }), tools);
        this._cellNote();
      } else if (s.what === "object") {
        if (!mine) box.append(h("p.ps-note", { style: "margin:0" }, `${KIND_NAMES[v.kind] || v.kind}, reported by the network. It moves by itself.`));
        else box.append(this._field("Kind", "kind", v, { choices: Object.entries(KIND_NAMES), set: k => k === "box" ? { kind: k, size: v.size || [6, 2.4, 2.6] } : { kind: k, size: null } }),
          h("div.ps-two", {}, this._field("Direction", "heading", v, { unit: "°", digits: 1, min: -3600, max: 3600 }), this._field("Speed", "velocity", v, { unit: "km/h", digits: 1, min: 0, max: 2000, get: o => 3.6 * Math.hypot(o.velocity[0], o.velocity[1]), set: (x, o) => ({ velocity: [x / 3.6 * Math.cos(o.heading * RAD), x / 3.6 * Math.sin(o.heading * RAD), 0] }) }),
            this._field("Above zero", "position", v, { unit: "m", get: c => c.position[2], set: (x, c) => ({ position: [c.position[0], c.position[1], x] }) })),
          ...(v.kind !== "box" || !v.size ? [] : [h("div.ps-two", {}, ["Length", "Width", "Height"].map((t, i) => this._field(t, "size", v, { unit: "m", min: 0.05, max: 500, get: o => (o.size || [6, 2.4, 2.6])[i], set: (x, o) => ({ size: (o.size || [6, 2.4, 2.6]).map((y, j) => j === i ? x : y) }) })))]), tools);
      } else box.append(h("p.ps-note", {}, `A shape of ${v.faces.length} triangles from the file.`), this._field("Material", "material", v, { choices: this._materials() }), tools);
    }

    _cellNote() {
      const p = this.cellNote, c = this.sel && this.sel.what === "cell" && this.now && this.now.cells[this.sel.id];
      if (!p) return;
      p.hidden = !(c && c.measurements);
      if (!p.hidden) p.textContent = `Learned from ${c.measurements} measurements: the cell is ${num(Math.abs(c.offset), 1)} dB ${c.offset < 0 ? "weaker" : "stronger"} than its data say (give or take ${num(c.offset_sd, 1)} dB).`;
    }

    _lookPanel() {
      const box = this.lookBox, r = this.seen, s = this.sel;
      if (!box || !s || !(s.what === "place" || s.what === "phone")) return;
      box.textContent = "";
      if (!r) return void box.append(h("p.ps-note", { style: "margin:0" }, "Looking…"));
      if (r.indoor) return void box.append(h("p.ps-note", { style: "margin:0" }, "This place is inside a building. The twin works outdoors and on roofs."));
      if (!r.levels.length) return void box.append(h("p.ps-note", { style: "margin:0" }, "There is no cell yet."));
      box.append(h("div.ps-tiles", {}, h("div", {}, h("b", {}, num(r.sinr, 1), h("small", {}, "dB")), h("span", {}, "SINR")), h("div", {}, h("b", {}, rate(r.rate)), h("span", {}, "for one user alone"))));
      const n = {};
      r.paths.forEach(p => { n[p.kind] = (n[p.kind] || 0) + 1; });
      box.append(h("div.ps-keys", { style: "margin-top:10px" }, Object.keys(PATHS).filter(k => n[k]).map(k => h("span", {}, h("i", { style: `background:rgb(${PATHS[k][1].map(x => Math.round(255 * x))})` }), `${n[k]} ${PATHS[k][0]}${k === "reflection" && n[k] > 1 ? "s" : ""}`)), r.paths.length ? null : h("span", {}, "No direct path: only a weak background.")));
      const phone = s.what === "phone";
      box.append(h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Cell"), phone ? h("th", {}, "Measured") : null, h("th", {}, "Expected"), h("th", {}, "±"), h("th", {}, "Sees it"))),
        h("tbody", {}, r.levels.slice(0, 8).map(q => h("tr.ps-pick" + (q.cell === r.cell ? ".ps-on" : ""), { onclick: () => { s.cell = q.cell; this._look(); } }, h("td", {}, h("button", { type: "button", title: "Show the paths of this cell" }, q.cell)),
          phone ? h("td", {}, q.measured == null ? "" : num(q.measured)) : null, h("td", {}, q.level == null ? "off" : num(q.level)), h("td", {}, num(q.sd, 1)), h("td", {}, q.los ? "yes" : "no"))))),
        h("p.ps-note", { style: "margin:6px 0 0" }, "Levels in dBm (power per subcarrier). ± is how sure the twin is, in dB."));
    }

    _trialPanel() {
      const box = this.ui.trialBox, t = this.trial;
      box.textContent = "";
      box.hidden = !Object.keys(this.doc.cell).length;
      if (box.hidden) return;
      box.append(h("h3", {}, h("span", {}, "What if?")));
      if (!t) return void box.append(h("p.ps-note", {}, "Change anything and see what it does to the network, before anybody climbs the mast."), h("div.ps-row", {}, h("button", { type: "button", onclick: () => this.startTrial() }, "Try a change")));
      if (!t.result) return void box.append(h("p.ps-note", { style: "margin:0" }, t.ops.length ? "Working it out…" : "Move, turn, add or remove something."));
      const q = t.result.table, row = (name, k, f) => q[k] ? h("tr", {}, h("td", {}, name), h("td", {}, f(q[k][0])), h("td", {}, f(q[k][1])), h("td", {}, this._delta(q[k], k))) : null;
      box.append(h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "Before"), h("th", {}, "After"), h("th", {}, "Change"))),
        h("tbody", {}, row("Covered", "covered", x => num(100 * x)), row("SINR", "sinr_p50", x => num(x, 1)), row("SINR, weakest", "sinr_p5", x => num(x, 1)), row("Rate", "rate_p50", x => num(x / 1e6)), row("Rate, weakest", "rate_p5", x => num(x / 1e6)))),
        h("p.ps-note", { style: "margin:6px 0 0" }, "In percent, dB and Mbit/s. Median over all places in the street, and the weakest 5 % of them. The map shows where the SINR gets better (blue) or worse (red)."));
    }

    _delta([a, b], k) {
      const d = k === "covered" ? 100 * (b - a) : k.startsWith("rate") ? (b - a) / 1e6 : b - a, dg = k === "covered" || k.startsWith("rate") ? 0 : 1, t = signed(d, dg), none = !/[1-9]/.test(t);
      return h("span." + (none ? "ps-mutec" : d > 0 ? "ps-good" : "ps-badc"), {}, none ? "same" : t);
    }

    _numbers() {
      const box = this.ui.numbersBox, m = this.maps && this.maps.summary;
      box.hidden = !m || !!this.trial;
      box.textContent = "";
      if (box.hidden) return;
      const tile = (v, unit, text) => h("div", {}, h("b", {}, v, h("small", {}, unit)), h("span", {}, text));
      box.append(h("h3", {}, h("span", {}, "In the street")), h("div.ps-tiles", {}, tile(num(100 * m.covered), "%", "stronger than −100 dBm"), tile(num(m.sinr_p50, 1), "dB", "SINR, median"),
        tile(num(m.rate_p50 / 1e6), "Mbit/s", "one user, median"), tile(num(m.rate_p5 / 1e6), "Mbit/s", "one user, weakest 5 %")));
    }

    _cellTable() {
      const box = this.ui.cellsBox, ids = Object.keys(this.doc.cell), live = this.now && this.now.live;
      box.hidden = !ids.length;
      box.textContent = ""; this.rows = {};
      if (box.hidden) return;
      const body = h("tbody");
      for (const id of ids) {
        const st = h("span.ps-state"), off = h("td"), n = h("td"), tr = h("tr.ps-pick" + (this.sel && this.sel.what === "cell" && this.sel.id === id ? ".ps-on" : ""), { onclick: () => { this.select({ what: "cell", id }); this._toMap(); } },
          h("td", {}, h("button", { type: "button" }, id)), h("td", {}, st), live ? off : null, live ? n : null);
        this.rows[id] = { st, off, n };
        body.append(tr);
      }
      box.append(h("h3", {}, h("span", {}, "Cells")), h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Cell"), h("th", {}, "State"), live ? h("th", { title: "How much stronger or weaker the cell is than its data say" }, "Learned") : null, live ? h("th", {}, "Reports") : null)), body));
      this._cellRows();
    }

    _cellRows() {
      for (const [id, r] of Object.entries(this.rows || {})) {
        const v = this.doc.cell[id], c = this.now && this.now.cells[id], silent = this._silent(id), state = silent ? "silent" : v && v.on ? "on" : "off";
        if (r.state !== state) { r.state = state; r.st.className = "ps-state " + (silent ? "ps-badc" : state === "on" ? "" : "ps-mutec"); r.st.replaceChildren(...(silent ? [icon("silent")] : []), state); }
        r.off.textContent = c && c.measurements ? signed(c.offset) + " dB" : "–";
        r.n.textContent = c ? c.measurements : "";
      }
      this._cellNote();
    }

    // figures that change with every report
    _live() {
      this._cellRows();
      const box = this.ui.liveBox, users = this.ui.usersBox, s = this.now;
      if (!s) return;
      if (!s.live) {
        users.hidden = true;
        box.hidden = !Object.keys(this.doc.cell).length;
        if (this._liveFor !== "none") {
          this._liveFor = "none"; box.textContent = "";
          box.append(h("h3", {}, h("span", {}, "Live network")), h("p.ps-note", {}, "Connect the reports of a real network, and this becomes its twin. To see how that works, follow a practice network: phones and vehicles move about, measure, and report."),
            h("div.ps-row", {}, h("button.ps-main", { type: "button", onclick: () => this.startPractice() }, "Start a practice network")));
          if (this.server) {                                    // on your own computer
            const tape = h("input", { type: "file", hidden: true, accept: ".jsonl,.json,.txt,.log", onchange: () => this.play(tape) });
            const port = h("input", { type: "number", min: 1, max: 65535, step: 1, value: 9000, onkeydown: e => { if (e.key === "Enter") listen(); } });
            const listen = () => port.reportValidity() && this.follow("connect", { port: +port.value });
            box.append(h("div.ps-row", {}, h("button", { type: "button", onclick: () => tape.click(), title: "A file with one JSON object per line" }, "Play a recording"), tape),
              h("div.ps-port", {}, h("label", {}, "UDP port of this computer", h("span.ps-in", {}, port)), h("button", { type: "button", onclick: listen }, "Listen")));
          }
        }
        return;
      }
      if (this._liveFor !== "live") {
        this._liveFor = "live"; box.textContent = ""; users.textContent = "";
        const t = this.tiles = {}, tile = (k, unit, text) => h("div", {}, h("b", {}, t[k] = h("span", { style: "display:inline;color:inherit;font-size:inherit" }), h("small", {}, unit)), t[k + "Text"] = h("span", {}, text));
        box.append(h("h3", {}, h("span", {}, "How well the twin follows")), h("div.ps-tiles", {}, tile("rms", "dB", "off, before it learns"), tile("expected", "dB", "off by its own estimate"), tile("reports", "", "reports so far"), tile("ms", "ms", "for the last reports")),
          t.feed = h("p.ps-note", { style: "margin:8px 0 0" }), h("div.ps-row", { style: "margin-top:10px" }, h("button", { type: "button", onclick: () => this.follow("connect") }, "Stop following")));
        users.append(h("h3", {}, h("span", {}, "Serve everybody")), h("p.ps-note", {}, "Let Propagon System schedule all phones that are there now, each loading as much as it can."), t.users = h("div"), h("div.ps-row", {}, h("button", { type: "button", onclick: () => this.serve() }, "Run 0.1 seconds")));
      }
      box.hidden = false; users.hidden = !s.phones.length;
      const t = this.tiles, a = s.accuracy;
      t.rms.textContent = a.n ? num(a.rms_db, 1) : "–"; t.expected.textContent = a.n ? num(a.expected_db, 1) : "–"; t.reports.textContent = s.stats.used; t.ms.textContent = num(1000 * s.stats.seconds);
      t.feed.textContent = this._feedText(s.feed); t.feed.hidden = !t.feed.textContent;
      this._practiceRows();
    }

    async serve() {
      this.tiles.users.textContent = "";
      this.tiles.users.append(h("p.ps-note", {}, "Working…"));
      try {
        const r = await this.call("simulate"), box = this.tiles.users, u = r.users.slice().sort((x, y) => x.mbps - y.mbps);
        box.textContent = "";
        box.append(h("div.ps-tiles", {}, h("div", {}, h("b", {}, num(r.median, 0), h("small", {}, "Mbit/s")), h("span", {}, "median phone")), h("div", {}, h("b", {}, num(r.total / 1000, 2), h("small", {}, "Gbit/s")), h("span", {}, "all together"))),
          h("p.ps-note", { style: "margin-top:8px" }, `Slowest: ${u[0].name} with ${num(u[0].mbps, 1)} Mbit/s. Fastest: ${u[u.length - 1].name} with ${num(u[u.length - 1].mbps)} Mbit/s.`));
      } catch (e) { this.tiles.users.textContent = ""; }
    }

    // where the reports come from
    _feedText(f) {
      if (!f || f.kind === "practice") return "";
      if (f.kind === "recording") return f.over ? "The recording is over." : "This is a recording.";
      if (f.taken == null) return "";
      const from = f.kind === "port" ? `on UDP port ${f.port} of this computer` : "from another program";
      return (f.taken ? `${f.taken.toLocaleString("en")} records ${from}` : `Waiting for reports ${from}, one JSON object per line`) + (f.unread ? `, ${f.unread.toLocaleString("en")} that could not be read.` : ".");
    }

    startPractice() { return this.follow("practice", this.opts.practice || {}); }

    async play(input) {
      const f = input.files[0];
      input.value = "";
      if (!f) return;
      if (f.size > 100e6) return this.say("This file is larger than 100 MB.", true);
      await this.follow("connect", { recording: await f.text() });
    }

    // another network, or nobody any more ("connect" with nothing)
    async follow(name, args) {
      if (this.trial) await this.endTrial(false);
      this.events = []; this.tracks.clear();
      try { await this.call(name, args); } catch (e) { return; }
      this._liveFor = null;
      this._panel(); this._legend();
      if (this.layer === "none") this.setLayer("level"); else if (!this.now.live) this._mapLater(0);
      this._toMap();
    }

    // the network that only pretends: change it, and see whether the twin notices
    _practice() {
      const box = this.ui.practiceBox, s = this.now;
      box.hidden = !(s && s.practice) || !!this.trial;
      box.textContent = ""; this.real = null;
      if (box.hidden) return;
      const ids = Object.keys(s.practice), id = this.sel && this.sel.what === "cell" && s.practice[this.sel.id] ? this.sel.id : ids.includes(this.practiceCell) ? this.practiceCell : ids[0];
      this.practiceCell = id;
      const pick = h("select", { "aria-label": "Cell", onchange: () => { this.practiceCell = pick.value; if (this.sel && this.sel.what === "cell") this.select({ what: "cell", id: pick.value }); else this._practice(); } }, ids.map(i => h("option", { value: i }, i)));
      pick.value = id;
      const change = (text, f) => h("button", { type: "button", onclick: async () => { const v = this.now.practice[this.practiceCell]; try { const p = await this.call("practice_change", { cell: this.practiceCell, value: f(v) }); this.now.practice = p; this._practice(); this.say("The real network has changed. Now watch the twin."); } catch (e) { /* said */ } } }, text);
      const v = s.practice[id];
      this.real = { body: h("tbody") };
      box.append(h("h3", {}, h("span", {}, "Behind the twin's back")), h("p.ps-note", {}, "This changes the practice network, not the twin. The twin has to find out from the phones."), h("label", {}, h("span.ps-in", {}, pick)),
        h("div.ps-row", { style: "margin-bottom:10px" }, change(v.on ? "Switch it off" : "Switch it on", x => ({ on: !x.on })), change("Turn it by 60°", x => ({ azimuth_deg: wrap(x.azimuth_deg + 60) })), change("6 dB weaker", x => ({ power_dbm: x.power_dbm - 6 }))),
        h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "Real"), h("th", {}, "Twin"))), this.real.body));
      this._practiceRows();
    }

    _practiceRows() {
      const s = this.now, id = this.practiceCell, r = s && s.practice && s.practice[id], v = this.doc.cell[id];
      if (!this.real || !r || !v) return;
      const cell = (a, b, off) => { const t = h("td", {}, b); if (off) t.className = "ps-warnc"; return [h("td", {}, a), t]; };
      this.real.body.replaceChildren(h("tr", {}, h("td", {}, "On the air"), ...cell(r.on ? "yes" : "no", v.on && !this._silent(id) ? "yes" : "no", r.on !== (v.on && !this._silent(id)))),
        h("tr", {}, h("td", {}, "Power"), ...cell(num(r.power_dbm, 1) + " dBm", num(v.power_dbm, 1) + " dBm", Math.abs(r.power_dbm - v.power_dbm) > 2)),
        h("tr", {}, h("td", {}, "Direction"), ...cell(num(r.azimuth_deg) + "°", num(v.azimuth_deg) + "°", Math.abs(wrap(r.azimuth_deg - v.azimuth_deg)) > 12)));
    }

    _events() {
      const box = this.ui.eventsBox;
      box.hidden = !(this.now && this.now.live);
      box.textContent = "";
      if (box.hidden) return;
      box.append(h("h3", {}, h("span", {}, "What the twin noticed")));
      if (!this.events.length) return void box.append(h("p.ps-note", { style: "margin:0" }, "Nothing out of the ordinary."));
      const time = t => t > 1e9 ? new Date(t * 1000).toLocaleTimeString() : `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
      box.append(h("ul.ps-events", {}, this.events.slice(-12).reverse().map(e => {
        const i = icon(e.kind === "power" && e.change < 0 ? "weaker" : e.kind);
        i.setAttribute("class", e.kind === "silent" ? "ps-badc" : e.kind === "back" ? "ps-good" : "ps-warnc");
        return h("li", {}, i, h("button", { type: "button", title: "Show this cell", onclick: () => { if (this.doc.cell[e.cell]) { this.select({ what: "cell", id: e.cell }); this.frame(this.sel); this._toMap(); } } }, e.text + "."),
          h("time", {}, `at ${time(e.time)}${e.corrected ? ", the twin has corrected itself" : ""}`));
      })));
    }

    close() { this.closed = true; this.el.textContent = ""; }
  }

  function http(token) {
    return { async call(name, args) {
      const r = await fetch("/api/" + name, { method: "POST", headers: { "Content-Type": "application/json", "X-Propagon-Token": token }, body: JSON.stringify(args || {}) });
      const v = await r.json();
      if (v.error) throw new Error(v.error);
      return v.ok;
    } };
  }

  root.PropagonStudio = { open: (el, backend, opts) => new Studio(el, backend, opts).start(), http, Studio };

  // the page of the local server
  const me = document.currentScript, token = me && me.dataset.token;
  if (token) {
    const el = document.getElementById("studio");
    root.PropagonStudio.open(el, http(token)).then(s => { root.studio = s; }).catch(e => { el.textContent = "The studio could not start: " + e.message; el.style.cssText = "color:#fff;padding:30px;font:16px system-ui"; });
  }
})(typeof window !== "undefined" ? window : globalThis);
