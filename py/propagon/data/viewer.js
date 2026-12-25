/* Propagon 3D viewer: scene meshes, ray-traced paths, radio maps, transmitters
   and receivers in WebGL, with no other library. Written for Propagon (MIT).

   PropagonViewer(element, data) draws into `element`. `data` is what
   propagon.viewer.scene_data() returns. Drag to orbit, right-drag or
   shift-drag to pan, wheel or pinch to zoom, double-click to reset. */
(function (root) {
  "use strict";

  function b64(s, Type) {
    if (!s) return new Type(0);
    var bin = atob(s), n = bin.length, buf = new ArrayBuffer(n), u8 = new Uint8Array(buf);
    for (var i = 0; i < n; i++) u8[i] = bin.charCodeAt(i);
    return new Type(buf);
  }

  // --- small matrix helpers (column-major 4x4) ---
  function persp(fovy, asp, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function lookAt(eye, c, up) {
    var z = norm(sub(eye, c)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  }
  function mul(a, b) {
    var o = new Array(16);
    for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) {
      var s = 0;
      for (var k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
      o[i * 4 + j] = s;
    }
    return o;
  }

  var VS_TRI = "attribute vec3 p;attribute vec3 n;attribute vec3 c;uniform mat4 M;uniform vec3 L;varying vec3 vc;" +
    "void main(){gl_Position=M*vec4(p,1.);float d=abs(dot(normalize(n),L));vc=c*(0.45+0.55*d);}";
  var VS_FLAT = "attribute vec3 p;attribute vec3 c;uniform mat4 M;uniform float S;varying vec3 vc;" +
    "void main(){gl_Position=M*vec4(p,1.);gl_PointSize=S;vc=c;}";
  var FS = "precision mediump float;varying vec3 vc;uniform float A;void main(){gl_FragColor=vec4(vc,A);}";

  function PropagonViewer(el, data, opts) {
    if (!(this instanceof PropagonViewer)) return new PropagonViewer(el, data, opts);
    opts = opts || {};
    this.el = el;
    this.data = data;
    el.style.position = el.style.position || "relative";
    el.style.background = el.style.background || (data.background || "#0b0f14");
    var cv = document.createElement("canvas");
    cv.style.width = "100%"; cv.style.height = "100%"; cv.style.display = "block"; cv.style.touchAction = "none";
    el.appendChild(cv);
    this.cv = cv;
    var gl = cv.getContext("webgl", { antialias: true, preserveDrawingBuffer: !!opts.preserve });
    if (!gl) { el.textContent = "This browser has no WebGL."; return; }
    this.gl = gl;
    gl.getExtension("OES_element_index_uint");
    this.progTri = this._prog(VS_TRI, FS);
    this.progFlat = this._prog(VS_FLAT, FS);
    this.layers = [];
    this.visible = {};
    this._build();
    this._ui();
    this.reset();
    this._events();
    var self = this;
    if (root.ResizeObserver) new ResizeObserver(function () { self.draw(); }).observe(el);
    else root.addEventListener("resize", function () { self.draw(); });
  }

  PropagonViewer.prototype._prog = function (vs, fs) {
    var gl = this.gl, p = gl.createProgram();
    [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].forEach(function (s) {
      var sh = gl.createShader(s[0]);
      gl.shaderSource(sh, s[1]); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    });
    gl.linkProgram(p);
    return p;
  };

  PropagonViewer.prototype._buf = function (arr) {
    var gl = this.gl, b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    return b;
  };

  PropagonViewer.prototype._addTris = function (group, pos, col, alpha) {
    // pos: Float32Array of triangles (9 per triangle); col: Float32Array rgb per vertex
    var n = pos.length / 9, nor = new Float32Array(pos.length);
    for (var t = 0; t < n; t++) {
      var o = 9 * t, a = [pos[o], pos[o + 1], pos[o + 2]], b = [pos[o + 3], pos[o + 4], pos[o + 5]],
        c = [pos[o + 6], pos[o + 7], pos[o + 8]], nn = norm(cross(sub(b, a), sub(c, a)));
      for (var k = 0; k < 3; k++) { nor[o + 3 * k] = nn[0]; nor[o + 3 * k + 1] = nn[1]; nor[o + 3 * k + 2] = nn[2]; }
    }
    this.layers.push({ group: group, type: "tri", n: pos.length / 3, p: this._buf(pos), nb: this._buf(nor),
      c: this._buf(col), alpha: alpha == null ? 1 : alpha });
  };

  PropagonViewer.prototype._addFlat = function (group, mode, pos, col, alpha, size) {
    this.layers.push({ group: group, type: mode, n: pos.length / 3, p: this._buf(pos), c: this._buf(col),
      alpha: alpha == null ? 1 : alpha, size: size || 1 });
  };

  function solid(n, rgb) {
    var c = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) { c[3 * i] = rgb[0]; c[3 * i + 1] = rgb[1]; c[3 * i + 2] = rgb[2]; }
    return c;
  }

  PropagonViewer.prototype._build = function () {
    var d = this.data, self = this;
    this.groups = [];
    function group(name, on) { if (self.groups.indexOf(name) < 0) { self.groups.push(name); self.visible[name] = on !== false; } }
    (d.meshes || []).forEach(function (m) {
      var g = m.kind === "ground" ? "Ground" : m.kind === "object" ? "Objects" : "Buildings";
      group(g);
      var pos = b64(m.pos, Float32Array);
      self._addTris(g, pos, solid(pos.length / 3, m.color), m.kind === "ground" ? 1 : (d.mesh_alpha || 1));
    });
    if (d.map) {
      group("Radio map");
      var mp = b64(d.map.pos, Float32Array), mc8 = b64(d.map.col, Uint8Array), mc = new Float32Array(mc8.length);
      for (var i = 0; i < mc8.length; i++) mc[i] = mc8[i] / 255;
      this.layers.push({ group: "Radio map", type: "map", n: mp.length / 3, p: this._buf(mp), c: this._buf(mc), alpha: 0.92 });
    }
    if (d.paths) {
      group("Paths");
      var pp = b64(d.paths.pos, Float32Array), pc8 = b64(d.paths.col, Uint8Array), pc = new Float32Array(pc8.length);
      for (var j = 0; j < pc8.length; j++) pc[j] = pc8[j] / 255;
      this._addFlat("Paths", "lines", pp, pc, 0.9);
    }
    function pts(list, rgb, g) {
      if (!list || !list.length) return;
      group(g);
      var a = new Float32Array(list.length * 3);
      list.forEach(function (p, i) { a[3 * i] = p[0]; a[3 * i + 1] = p[1]; a[3 * i + 2] = p[2]; });
      self._addFlat(g, "points", a, solid(list.length, rgb), 1, g === "Transmitters" ? 11 : 6);
    }
    pts(d.tx, [1, 0.25, 0.2], "Transmitters");
    pts(d.rx, [0.3, 0.85, 1], "Receivers");
  };

  PropagonViewer.prototype._ui = function () {
    var self = this, d = this.data, box = document.createElement("div");
    box.style.cssText = "position:absolute;left:8px;top:8px;font:12px/1.5 system-ui,sans-serif;color:#dde;" +
      "background:rgba(10,14,20,.72);padding:6px 9px;border-radius:6px;user-select:none";
    this.groups.forEach(function (g) {
      var lab = document.createElement("label"), cb = document.createElement("input");
      cb.type = "checkbox"; cb.checked = self.visible[g]; cb.style.marginRight = "5px";
      cb.onchange = function () { self.visible[g] = cb.checked; self.draw(); };
      lab.style.display = "block"; lab.appendChild(cb); lab.appendChild(document.createTextNode(g));
      box.appendChild(lab);
    });
    this.el.appendChild(box);
    var leg = document.createElement("div");
    leg.style.cssText = "position:absolute;right:8px;bottom:8px;font:11px/1.4 system-ui,sans-serif;color:#dde;" +
      "background:rgba(10,14,20,.72);padding:6px 9px;border-radius:6px;max-width:60%";
    function text(s) {                                  // names come from files: never as HTML
      return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }
    var html = "";
    if (d.paths && d.paths.legend) {
      html += d.paths.legend.map(function (e) {
        return '<span style="display:inline-block;width:10px;height:3px;margin:0 4px 2px 0;background:rgb(' +
          e[1].map(function (v) { return Math.round(255 * v); }).join(",") + ')"></span>' + text(e[0]);
      }).join(" &nbsp; ");
    }
    if (d.map && d.map.legend) {
      var L = d.map.legend;
      html += (html ? "<br>" : "") + text(L.label) + ' <span style="display:inline-block;vertical-align:middle;width:110px;height:8px;' +
        'background:linear-gradient(90deg,' + L.stops.join(",") + ')"></span> ' + text(L.min) + " to " + text(L.max);
    }
    if (d.title) html = "<b>" + text(d.title) + "</b>" + (html ? "<br>" : "") + html;
    if (html) { leg.innerHTML = html; this.el.appendChild(leg); }
  };

  PropagonViewer.prototype.reset = function () {
    var d = this.data;
    this.target = (d.center || [0, 0, 0]).slice();
    this.dist = 2.2 * (d.radius || 100);
    this.az = d.azimuth != null ? d.azimuth : -2.2;
    this.el_ = d.elevation != null ? d.elevation : 0.75;
    this.draw();
  };

  PropagonViewer.prototype.eye = function () {
    var c = Math.cos(this.el_);
    return [this.target[0] + this.dist * c * Math.cos(this.az), this.target[1] + this.dist * c * Math.sin(this.az),
      this.target[2] + this.dist * Math.sin(this.el_)];
  };

  PropagonViewer.prototype.draw = function () {
    var self = this;
    if (this._pending) return;
    this._pending = true;
    (root.requestAnimationFrame || setTimeout)(function () { self._pending = false; self.render(); });
  };

  PropagonViewer.prototype.render = function () {
    var gl = this.gl, cv = this.cv, dpr = root.devicePixelRatio || 1;
    var w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    gl.viewport(0, 0, w, h);
    var bg = this.data.background_rgb || [0.043, 0.059, 0.078];
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    var eye = this.eye(), R = this.data.radius || 100;
    var M = mul(persp(0.8, w / h, Math.max(0.05, this.dist / 500), this.dist + 6 * R), lookAt(eye, this.target, [0, 0, 1]));
    var Ldir = norm([0.35, 0.5, 0.8]);
    var self = this;
    // opaque first, then the radio map slightly lifted, then lines and points
    ["tri", "map", "lines", "points"].forEach(function (type) {
      self.layers.forEach(function (ly) {
        if (ly.type !== type || !self.visible[ly.group]) return;
        var prog = type === "tri" ? self.progTri : self.progFlat;
        gl.useProgram(prog);
        gl.uniformMatrix4fv(gl.getUniformLocation(prog, "M"), false, new Float32Array(M));
        gl.uniform1f(gl.getUniformLocation(prog, "A"), ly.alpha);
        var ap = gl.getAttribLocation(prog, "p"), ac = gl.getAttribLocation(prog, "c");
        gl.bindBuffer(gl.ARRAY_BUFFER, ly.p); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, ly.c); gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac, 3, gl.FLOAT, false, 0, 0);
        var an = -1;
        if (type === "tri") {
          gl.uniform3fv(gl.getUniformLocation(prog, "L"), new Float32Array(Ldir));
          an = gl.getAttribLocation(prog, "n");
          gl.bindBuffer(gl.ARRAY_BUFFER, ly.nb); gl.enableVertexAttribArray(an); gl.vertexAttribPointer(an, 3, gl.FLOAT, false, 0, 0);
        } else {
          gl.uniform1f(gl.getUniformLocation(prog, "S"), (ly.size || 1) * dpr);
        }
        if (type === "map") { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-2, -2); }
        gl.drawArrays(type === "lines" ? gl.LINES : type === "points" ? gl.POINTS : gl.TRIANGLES, 0, ly.n);
        if (type === "map") gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.disableVertexAttribArray(ap); gl.disableVertexAttribArray(ac);
        if (an >= 0) gl.disableVertexAttribArray(an);
      });
    });
  };

  PropagonViewer.prototype._events = function () {
    var self = this, cv = this.cv, last = null, mode = null, pts = {}, pinch = null;
    function pan(dx, dy) {
      var e = self.eye(), f = norm(sub(self.target, e)), r = norm(cross(f, [0, 0, 1])), u = cross(r, f);
      var s = self.dist * 0.0016;
      for (var k = 0; k < 3; k++) self.target[k] += (-dx * r[k] + dy * u[k]) * s;
    }
    cv.addEventListener("contextmenu", function (e) { e.preventDefault(); });
    cv.addEventListener("pointerdown", function (e) {
      cv.setPointerCapture(e.pointerId);
      pts[e.pointerId] = [e.clientX, e.clientY];
      mode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
      last = [e.clientX, e.clientY];
    });
    cv.addEventListener("pointermove", function (e) {
      if (!(e.pointerId in pts)) return;
      pts[e.pointerId] = [e.clientX, e.clientY];
      var ids = Object.keys(pts);
      if (ids.length === 2) {
        var a = pts[ids[0]], b = pts[ids[1]], dd = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) self.dist = Math.max(0.5, self.dist * pinch / dd);
        pinch = dd; self.draw(); return;
      }
      var dx = e.clientX - last[0], dy = e.clientY - last[1];
      last = [e.clientX, e.clientY];
      if (mode === "pan") pan(dx, dy);
      else { self.az -= dx * 0.006; self.el_ = Math.min(1.55, Math.max(-0.2, self.el_ + dy * 0.006)); }
      self.draw();
    });
    function up(e) { delete pts[e.pointerId]; pinch = null; mode = null; }
    cv.addEventListener("pointerup", up);
    cv.addEventListener("pointercancel", up);
    cv.addEventListener("wheel", function (e) {
      e.preventDefault();
      self.dist = Math.max(0.5, self.dist * Math.exp(e.deltaY * 0.0012));
      self.draw();
    }, { passive: false });
    cv.addEventListener("dblclick", function () { self.reset(); });
  };

  root.PropagonViewer = PropagonViewer;
})(typeof window !== "undefined" ? window : this);
