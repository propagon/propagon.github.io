/* The 3D view of the Propagon studio: buildings, vehicles, cells, phones, paths
   and maps in WebGL 2, with no other library. Written for Propagon (Apache License 2.0).

   View3D(element) draws into `element`. The studio (studio.js) hands it plain
   values (setStatic, setThings, setMap, setLines, ...) and asks it what lies
   under the pointer (pick), or where a point is on the screen (project).
   Metres, x east, y north, z up. */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- vectors, matrices (column-major)
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b, s = 1) => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const RAD = Math.PI / 180;

  function persp(fovy, asp, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }
  function mul(a, b) {
    const o = new Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o[i * 4 + j] = a[j] * b[i * 4] + a[4 + j] * b[i * 4 + 1] + a[8 + j] * b[i * 4 + 2] + a[12 + j] * b[i * 4 + 3];
    return o;
  }

  // ---------------------------------------------------------------- shapes
  function area2(p) { let s = 0; for (let i = 0, j = p.length - 1; i < p.length; j = i++) s += p[j][0] * p[i][1] - p[i][0] * p[j][1]; return s; }

  function insidePolygon(x, y, p) {
    let c = false;
    for (let i = 0, j = p.length - 1; i < p.length; j = i++)
      if ((p[i][1] > y) !== (p[j][1] > y) && x < (p[j][0] - p[i][0]) * (y - p[i][1]) / (p[j][1] - p[i][1]) + p[i][0]) c = !c;
    return c;
  }

  // ear clipping: indices of the triangles of a simple polygon
  function triangulate(p) {
    const n = p.length, out = [], idx = [...Array(n).keys()];
    if (area2(p) < 0) idx.reverse();
    const turn = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let k = 0, tries = 0;
    while (idx.length > 3 && tries < idx.length) {
      const m = idx.length, i0 = idx[(k + m - 1) % m], i1 = idx[k % m], i2 = idx[(k + 1) % m], a = p[i0], b = p[i1], c = p[i2];
      let ear = turn(a, b, c) > 0;
      for (let j = 0; ear && j < m; j++) {
        const q = p[idx[j]];
        if (idx[j] !== i0 && idx[j] !== i1 && idx[j] !== i2 && turn(a, b, q) >= 0 && turn(b, c, q) >= 0 && turn(c, a, q) >= 0) ear = false;
      }
      if (ear) { out.push(i0, i1, i2); idx.splice(k % m, 1); k = k % m; tries = 0; } else { k = (k + 1) % m; tries++; }
    }
    if (idx.length >= 3) for (let i = 1; i < idx.length - 1; i++) out.push(idx[0], idx[i], idx[i + 1]);
    return out;
  }

  // where a ray enters a prism: [t, "roof" | "wall"] or null
  function hitPrism(o, d, p, z0, z1) {
    let best = null;
    const take = (t, f) => { if (t > 1e-6 && (!best || t < best[0])) best = [t, f]; };
    if (Math.abs(d[2]) > 1e-9) for (const [z, f] of [[z1, "roof"], [z0, "floor"]]) {
      const t = (z - o[2]) / d[2];
      if (t > 0 && insidePolygon(o[0] + t * d[0], o[1] + t * d[1], p)) take(t, f);
    }
    for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
      const ex = p[i][0] - p[j][0], ey = p[i][1] - p[j][1], den = d[0] * ey - d[1] * ex;
      if (Math.abs(den) < 1e-12) continue;
      const wx = p[j][0] - o[0], wy = p[j][1] - o[1], t = (wx * ey - wy * ex) / den, u = (wx * d[1] - wy * d[0]) / den;
      if (t > 0 && u >= 0 && u <= 1) { const z = o[2] + t * d[2]; if (z >= z0 && z <= z1) take(t, "wall"); }
    }
    return best;
  }

  function hitTriangles(o, d, v) {
    let best = Infinity;
    for (let i = 0; i < v.length; i += 9) {
      const a = [v[i], v[i + 1], v[i + 2]], e1 = [v[i + 3] - a[0], v[i + 4] - a[1], v[i + 5] - a[2]], e2 = [v[i + 6] - a[0], v[i + 7] - a[1], v[i + 8] - a[2]];
      const h = cross(d, e2), det = dot(e1, h);
      if (Math.abs(det) < 1e-12) continue;
      const s = sub(o, a), u = dot(s, h) / det;
      if (u < 0 || u > 1) continue;
      const q = cross(s, e1), w = dot(d, q) / det;
      if (w < 0 || u + w > 1) continue;
      const t = dot(e2, q) / det;
      if (t > 1e-6 && t < best) best = t;
    }
    return best;
  }

  // the outline of a vehicle on the ground
  function boxOutline(x, y, heading, size) {
    const c = Math.cos(heading * RAD), s = Math.sin(heading * RAD), l = size[0] / 2, w = size[1] / 2;
    return [[-l, -w], [l, -w], [l, w], [-l, w]].map(([a, b]) => [x + a * c - b * s, y + a * s + b * c]);
  }

  // ---------------------------------------------------------------- shaders
  const HEAD = "#version 300 es\nprecision highp float;";
  const FOG = "uniform vec3 uBack;uniform vec3 uFog;vec3 fog(vec3 c,vec3 p){float d=length(p.xy-uFog.xy)/uFog.z;return mix(c,uBack,smoothstep(1.,2.1,d));}";
  const SHADERS = {
    solid: [`${HEAD}in vec3 p;in vec3 n;in vec4 c;uniform mat4 M;out vec3 vp;out vec3 vn;out vec4 vc;void main(){vp=p;vn=n;vc=c;gl_Position=M*vec4(p,1.);}`,
      `${HEAD}${FOG}in vec3 vp;in vec3 vn;in vec4 vc;out vec4 o;void main(){vec3 n=normalize(vn);float k=max(dot(n,normalize(vec3(-.45,-.62,.64))),0.);
       float sky=.5+.5*n.z;float foot=mix(.72,1.,smoothstep(0.,14.,vc.a));o=vec4(fog(vc.rgb*(.34+.24*sky+.52*k)*mix(foot,1.,n.z),vp),1.);}`],
    line: [`${HEAD}in vec3 p;uniform mat4 M;out vec3 vp;void main(){vp=p;gl_Position=M*vec4(p,1.);gl_Position.z-=2e-4*gl_Position.w;}`,
      `${HEAD}${FOG}in vec3 vp;uniform vec4 uC;out vec4 o;void main(){float d=length(vp.xy-uFog.xy)/uFog.z;o=vec4(uC.rgb,uC.a*(1.-smoothstep(1.,2.,d)));}`],
    ground: [`${HEAD}in vec3 p;uniform mat4 M;out vec3 vp;void main(){vp=p;gl_Position=M*vec4(p,1.);}`,
      `${HEAD}${FOG}in vec3 vp;uniform vec3 uC;uniform float uStep;out vec4 o;float lines(float s){vec2 q=vp.xy/s;vec2 w=fwidth(q);vec2 g=abs(fract(q-.5)-.5)/w;return (1.-min(min(g.x,g.y),1.))*(1.-smoothstep(.12,.45,max(w.x,w.y)));}
       void main(){float g=max(.5*lines(uStep),lines(uStep*5.));o=vec4(fog(uC+g*vec3(.05,.055,.065),vp),1.);}`],
    map: [`${HEAD}in vec3 p;in vec2 t;uniform mat4 M;out vec2 vt;out vec3 vp;void main(){vt=t;vp=p;gl_Position=M*vec4(p,1.);}`,
      `${HEAD}in vec2 vt;in vec3 vp;uniform sampler2D uT;uniform float uA;out vec4 o;void main(){vec4 c=texture(uT,vt);if(c.a<.01)discard;o=vec4(c.rgb,c.a*uA);}`],
    flat: [`${HEAD}in vec3 p;in vec4 c;uniform mat4 M;out vec4 vc;void main(){vc=c;gl_Position=M*vec4(p,1.);}`,
      `${HEAD}in vec4 vc;out vec4 o;void main(){o=vc;}`],
    // a line of any width: every piece is a rectangle on the screen
    wide: [`${HEAD}in vec2 q;in vec3 a;in vec3 b;in vec4 c;in float w;uniform mat4 M;uniform vec2 uV;uniform float uGrow;out vec4 vc;out float ve;out float vw;
       void main(){vec4 A=M*vec4(a,1.),B=M*vec4(b,1.);float e=.01;if(A.w<e&&B.w<e){gl_Position=vec4(2.,2.,2.,1.);return;}if(A.w<e)A=mix(B,A,(B.w-e)/(B.w-A.w));if(B.w<e)B=mix(A,B,(A.w-e)/(A.w-B.w));
       vec2 s=A.xy/A.w*uV,t=B.xy/B.w*uV;vec2 d=t-s;float l=length(d);d=l>1e-4?d/l:vec2(1.,0.);vec2 m=vec2(-d.y,d.x);float h=.5*(w+uGrow)+.75;vec4 P=mix(A,B,q.x);
       P.xy+=(m*q.y*h+d*(q.x*2.-1.)*h*.6)/uV*P.w;P.z-=3e-4*P.w;gl_Position=P;vc=c;ve=q.y*h;vw=.5*(w+uGrow);}`,
      `${HEAD}in vec4 vc;in float ve;in float vw;uniform vec4 uT;out vec4 o;void main(){float k=1.-smoothstep(vw-.5,vw+.6,abs(ve));o=vec4(mix(vc.rgb,uT.rgb,uT.a),vc.a*k);}`],
    dots: [`${HEAD}in vec3 p;in vec4 c;in float s;uniform mat4 M;uniform float uD;out vec4 vc;out float vs;void main(){vc=c;vs=(s+4.)*uD;gl_Position=M*vec4(p,1.);gl_Position.z-=4e-4*gl_Position.w;gl_PointSize=vs;}`,
      `${HEAD}in vec4 vc;in float vs;uniform vec3 uR;uniform float uD;uniform float uA;out vec4 o;void main(){float r=length(gl_PointCoord-.5)*vs;float e=.5*vs-.8;float k=1.-smoothstep(e-.7,e+.7,r);
       float i=1.-smoothstep(e-2.*uD-.6,e-2.*uD+.6,r);o=vec4(mix(uR,vc.rgb,i),vc.a*k*uA);}`],
  };

  class View3D {
    constructor(el, opts = {}) {
      this.el = el;
      this.colors = Object.assign({ back: [0.016, 0.02, 0.027], ground: [0.043, 0.051, 0.063], building: [0.53, 0.565, 0.61], accent: [0.24, 0.48, 1],
        edge: [0.62, 0.69, 0.78], surface: [0.039, 0.047, 0.059] }, opts.colors);
      const cv = this.canvas = document.createElement("canvas");
      cv.className = "ps-canvas"; cv.tabIndex = 0;
      el.appendChild(cv);
      const gl = this.gl = cv.getContext("webgl2", { antialias: true, preserveDrawingBuffer: !!opts.preserve });
      this.ok = false;                                        // whether it can draw now
      this.onframe = this.onswitch = null;
      this.lift = 0;                                          // ground level
      this.target = [0, 0, 0]; this.dist = 500; this.az = -110 * RAD; this.tilt = 48 * RAD; this.radius = 300;
      this.solids = []; this.boxes = []; this.meshes = []; this.phones = []; this.cells = [];
      if (!gl) return;
      this._switch(this._init());
      // the graphics of a computer can fail at any time, also before the first picture, and come back
      cv.addEventListener("webglcontextlost", e => { e.preventDefault(); this._switch(false); });
      cv.addEventListener("webglcontextrestored", () => this._switch(this._init()));
      if (root.ResizeObserver) new ResizeObserver(() => this.draw()).observe(el);
    }

    // false when the graphics are gone; then nothing can be made
    _init() {
      const gl = this.gl;
      this.prog = {}; this.buf = {}; this.texture = null;
      for (const [name, src] of Object.entries(SHADERS)) {
        const p = gl.createProgram();
        for (const [i, kind] of [gl.VERTEX_SHADER, gl.FRAGMENT_SHADER].entries()) {
          const s = gl.createShader(kind);
          if (!p || !s) return false;
          gl.shaderSource(s, src[i]); gl.compileShader(s);
          if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(name + ": " + gl.getShaderInfoLog(s));
          gl.attachShader(p, s);
        }
        gl.linkProgram(p);
        const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
        for (let i = 0; i < n; i++) { const q = gl.getActiveUniform(p, i); if (q) u[q.name] = gl.getUniformLocation(p, q.name); }
        this.prog[name] = { p, u };
      }
      const quad = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quad);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), gl.STATIC_DRAW);
      this.quad = quad;
      return !gl.isContextLost();
    }

    // the graphics went away, or came back with nothing in them
    _switch(ok) {
      this.ok = ok;
      this.canvas.style.opacity = ok ? "" : 0;                // browsers paint a canvas without graphics white
      if (ok) {
        this.setStatic(this.solids, this.meshes);
        this.setMoving(this.moving);
        this.setMap(this.map);
        for (const [name, lines] of Object.entries(this.lines || {})) this.setLines(name, lines);
        this.setPaint(this.paint);
        this._things = true; this._dpr = 0;
      }
      if (this.onswitch) this.onswitch(ok);
    }

    // one buffer with its attributes: [name, size, offset] in floats
    _fill(key, program, data, stride, attrs, instanced) {
      const gl = this.gl, old = this.buf[key];
      const b = old || (this.buf[key] = { vao: gl.createVertexArray(), vbo: gl.createBuffer() });
      gl.bindBuffer(gl.ARRAY_BUFFER, b.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      b.n = data.length / stride;
      if (!old) {
        const p = this.prog[program].p;
        gl.bindVertexArray(b.vao);
        for (const [name, size, at] of attrs) {
          const l = gl.getAttribLocation(p, name);
          if (l < 0) continue;
          gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 4 * stride, 4 * at);
          if (instanced) gl.vertexAttribDivisor(l, 1);
        }
        if (instanced) {
          gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
          const l = gl.getAttribLocation(p, "q");
          gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0);
        }
        gl.bindVertexArray(null);
      }
      return b;
    }

    // -------------------------------------------------------------- what to draw
    // solids: [{id, outline, base, height, color?, roof?}], meshes: [{id, tri: Float32Array, color}]
    setStatic(solids, meshes = []) {
      this.solids = solids; this.meshes = meshes;
      for (const s of solids) {
        let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
        for (const [x, y] of s.outline) { if (x < a) a = x; if (x > c) c = x; if (y < b) b = y; if (y > d) d = y; }
        s.box = [a, b, c, d];
      }
      if (!this.ok) return;
      this._solid("city", solids, meshes);
      this.draw();
    }

    // the one that is being dragged, drawn apart from the rest
    setMoving(solid) { this.moving = solid; if (this.ok) { this._solid("moving", solid ? [solid] : [], []); this.draw(); } }

    _solid(key, solids, meshes) {
      const V = [], E = [], c0 = this.colors.building;
      const put = (p, n, c, h) => V.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], h);
      for (const s of solids) {
        let p = s.outline;
        if (area2(p) < 0) p = p.slice().reverse();
        const z0 = s.base, z1 = s.base + s.height, wall = s.color || c0, roof = s.roof || wall.map(x => Math.min(1, x * 1.12));
        for (let i = 0; i < p.length; i++) {
          const a = p[i], b = p[(i + 1) % p.length], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, n = [(b[1] - a[1]) / l, -(b[0] - a[0]) / l, 0];
          const A = [a[0], a[1], z0], B = [b[0], b[1], z0], C = [b[0], b[1], z1], D = [a[0], a[1], z1], h = z1 - z0;
          put(A, n, wall, 0); put(B, n, wall, 0); put(C, n, wall, h); put(A, n, wall, 0); put(C, n, wall, h); put(D, n, wall, h);
          E.push(...D, ...C, ...A, ...D);
        }
        for (const i of triangulate(p)) put([p[i][0], p[i][1], z1], [0, 0, 1], roof, 50);
      }
      for (const m of meshes) for (let i = 0; i < m.tri.length; i += 9) {
        const a = [m.tri[i], m.tri[i + 1], m.tri[i + 2]], b = [m.tri[i + 3], m.tri[i + 4], m.tri[i + 5]], c = [m.tri[i + 6], m.tri[i + 7], m.tri[i + 8]];
        let n = norm(cross(sub(b, a), sub(c, a)));
        if (n[2] < 0) n = n.map(x => -x);
        for (const q of [a, b, c]) put(q, n, m.color || c0, 50);
      }
      this._fill(key, "solid", new Float32Array(V), 10, [["p", 3, 0], ["n", 3, 3], ["c", 4, 6]]);
      this._fill(key + "-edges", "line", new Float32Array(E), 3, [["p", 3, 0]]);
    }

    // boxes: [{id, x, y, z, heading, size, color}]; phones: [{id, x, y, z, color, size, hidden}],
    // where hidden: true leaves out the pale dot of a phone behind a building; cells: [{id, position, azimuth, tilt, width, color, alpha, foot}]
    setThings(boxes, phones, cells) { this.boxes = boxes; this.phones = phones; this.cells = cells; this._things = true; this.draw(); }

    // map: {x0, y0, spacing, nx, ny, rgba: Uint8Array}
    setMap(map) {
      this.map = map;
      if (!this.ok) return;
      const gl = this.gl;
      if (map) {
        const tex = this.texture || (this.texture = gl.createTexture());
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, map.nx, map.ny, 0, gl.RGBA, gl.UNSIGNED_BYTE, map.rgba);
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
          gl.texParameteri(gl.TEXTURE_2D, k, v);
        const h = map.spacing / 2, a = map.x0 - h, b = map.y0 - h, c = a + map.nx * map.spacing, d = b + map.ny * map.spacing, z = this.lift + 0.25;
        this._fill("map", "map", new Float32Array([a, b, z, 0, 0, c, b, z, 1, 0, a, d, z, 0, 1, c, d, z, 1, 1]), 5, [["p", 3, 0], ["t", 2, 3]]);
      }
      this.draw();
    }

    // lines: [{a, b, color: [r, g, b, a], width}], by name ("paths", "borders", "streets", "selection", "draft")
    setLines(name, lines) {
      this.lines = this.lines || {};
      this.lines[name] = lines && lines.length ? lines : null;
      if (this.ok && this.lines[name]) {
        const v = new Float32Array(11 * lines.length);
        lines.forEach((l, i) => v.set([...l.a, ...l.b, ...l.color, l.width], 11 * i));
        this._fill("lines-" + name, "wide", v, 11, [["a", 3, 0], ["b", 3, 3], ["c", 4, 6], ["w", 1, 10]], true);
      }
      this.draw();
    }

    // what is painted on the ground, one over the other: [{at: four corners [x, y], color: [r, g, b, a]}]
    setPaint(quads) {
      this.paint = quads;
      if (!this.ok || !quads) return;
      this._fill("paint", "flat", new Float32Array(quads.flatMap(q => [0, 1, 2, 0, 2, 3].flatMap(i => [...q.at[i], this.lift + 0.4, ...q.color]))), 7, [["p", 3, 0], ["c", 4, 3]]);
      this.draw();
    }

    // -------------------------------------------------------------- camera
    eye() {
      const c = Math.cos(this.tilt);
      return [this.target[0] + this.dist * c * Math.cos(this.az), this.target[1] + this.dist * c * Math.sin(this.az), this.target[2] + this.dist * Math.sin(this.tilt)];
    }

    _camera() {
      const w = Math.max(1, this.canvas.clientWidth), h = Math.max(1, this.canvas.clientHeight), e = this.eye();
      const z = norm(sub(e, this.target)), x = norm([-Math.sin(this.az), Math.cos(this.az), 0]), y = cross(z, x);   // never undefined, even from above
      const V = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
      const fov = 0.72, far = this.dist + 8 * Math.max(this.radius, 100);
      return { w, h, e, x, y, z, fov, M: mul(persp(fov, w / h, Math.max(0.3, this.dist / 60), far), V) };
    }

    // screen position in CSS pixels, or null behind the camera
    project(p, c = this._camera()) {
      const M = c.M, w = M[3] * p[0] + M[7] * p[1] + M[11] * p[2] + M[15];
      if (w < 0.05) return null;
      return [(0.5 + 0.5 * (M[0] * p[0] + M[4] * p[1] + M[8] * p[2] + M[12]) / w) * c.w, (0.5 - 0.5 * (M[1] * p[0] + M[5] * p[1] + M[9] * p[2] + M[13]) / w) * c.h, w];
    }

    ray(px, py) {
      const c = this._camera(), t = Math.tan(c.fov / 2), a = (2 * px / c.w - 1) * t * c.w / c.h, b = (1 - 2 * py / c.h) * t;
      return { o: c.e, d: norm(add(add([-c.z[0], -c.z[1], -c.z[2]], c.x, a), c.y, b)) };
    }

    onPlane(px, py, z = this.lift) {
      const { o, d } = this.ray(px, py);
      if (Math.abs(d[2]) < 1e-6) return null;
      const t = (z - o[2]) / d[2];
      return t > 0 && t < 50 * this.dist ? add(o, d, t) : null;
    }

    orbit(dx, dy) { this.az -= dx * 0.0062; this.tilt = Math.min(89.9 * RAD, Math.max(4 * RAD, this.tilt + dy * 0.0062)); this.draw(); }

    // move the scene with the pointer: the ground point under it stays under it
    pan(x0, y0, x1, y1) {
      const a = this.onPlane(x0, y0, this.target[2]), b = this.onPlane(x1, y1, this.target[2]);
      if (!a || !b) return;
      const far = Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]) / (0.6 * this.dist));
      this.target[0] += (a[0] - b[0]) / far; this.target[1] += (a[1] - b[1]) / far;
      this.draw();
    }

    zoom(f, px, py) {
      const d = Math.min(60 * Math.max(this.radius, 50), Math.max(6, this.dist * f)), k = d / this.dist;
      const p = px == null ? null : this.onPlane(px, py, this.target[2]);
      this.dist = d;
      if (p && Math.hypot(p[0] - this.target[0], p[1] - this.target[1]) < 3 * d) for (const i of [0, 1]) this.target[i] = p[i] + (this.target[i] - p[i]) * k;
      this.draw();
    }

    // how far away a thing of this radius fills the view, and the other way round
    reach(radius) { return radius * 2.75 / Math.min(1, Math.max(0.4, (this.canvas.clientWidth || 1) / (this.canvas.clientHeight || 1))); }
    size() { return this.dist / this.reach(1); }

    // look at a place of a size, smoothly unless asked not to
    look(center, radius, { az, tilt, now } = {}) {
      const to = { t: center.slice(), d: Math.max(20, this.reach(radius)), az: az == null ? this.az : az, tilt: tilt == null ? this.tilt : tilt };
      const from = { t: this.target.slice(), d: this.dist, az: this.az, tilt: this.tilt };
      let turn = (to.az - from.az) % (2 * Math.PI);
      if (turn > Math.PI) turn -= 2 * Math.PI;
      if (turn < -Math.PI) turn += 2 * Math.PI;
      const still = now || (root.matchMedia && root.matchMedia("(prefers-reduced-motion: reduce)").matches), t0 = performance.now(), id = this._flight = {};
      const step = () => {
        if (this._flight !== id) return;
        const k = still ? 1 : Math.min(1, (performance.now() - t0) / 420), s = k * k * (3 - 2 * k);
        this.target = from.t.map((x, i) => x + s * (to.t[i] - x));
        this.dist = from.d * Math.pow(to.d / from.d, s); this.az = from.az + s * turn; this.tilt = from.tilt + s * (to.tilt - from.tilt);
        this.draw();
        if (k < 1) requestAnimationFrame(step); else this._flight = null;
      };
      step();
    }

    halt() { this._flight = null; }

    // -------------------------------------------------------------- what lies under the pointer
    pick(px, py, want = {}) {
      const cam = this._camera(), { o, d } = this.ray(px, py);
      let hit = null;
      const take = (t, what, id, face) => { if (t < (hit ? hit.t : Infinity)) hit = { t, what, id, face }; };
      if (d[2] < -1e-6) take((this.lift - o[2]) / d[2], "ground", null, "ground");
      const solids = this.moving && !want.skipMoving ? this.solids.concat([this.moving]) : this.solids;
      for (const s of solids) {
        if (s.id === want.skip) continue;
        let a = -Infinity, b = Infinity;                       // the box around it first
        const lo = [s.box ? s.box[0] : -1e9, s.box ? s.box[1] : -1e9, s.base], hi = [s.box ? s.box[2] : 1e9, s.box ? s.box[3] : 1e9, s.base + s.height];
        for (let i = 0; i < 3; i++) {
          const q = 1 / (d[i] || 1e-12), t1 = (lo[i] - o[i]) * q, t2 = (hi[i] - o[i]) * q;
          a = Math.max(a, Math.min(t1, t2)); b = Math.min(b, Math.max(t1, t2));
        }
        if (a > b || b < 0 || (hit && a > hit.t)) continue;
        const h = hitPrism(o, d, s.outline, s.base, s.base + s.height);
        if (h) take(h[0], "building", s.id, h[1]);
      }
      for (const m of this.meshes) take(hitTriangles(o, d, m.tri), "mesh", m.id, "roof");
      if (!want.surface) {
        for (const b of this.boxes) {
          const h = hitPrism(o, d, boxOutline(b.x, b.y, b.heading, b.size), b.z, b.z + b.size[2]);
          if (h) take(h[0], "object", b.id, h[1]);
          else {                                               // small ones are easy to miss
            const p = this.project([b.x, b.y, b.z + b.size[2] / 2], cam);
            if (p && Math.hypot(p[0] - px, p[1] - py) < 11 && (!hit || p[2] < hit.t + 8)) hit = { t: Math.min(p[2], hit ? hit.t : Infinity), what: "object", id: b.id, face: "roof" };
          }
        }
        let near = 17;
        for (const c of this.cells) {
          const s = this._fan(c, cam), p = s && this.project(s.middle, cam), q = this.project(c.position, cam);
          const r = Math.min(p ? Math.hypot(p[0] - px, p[1] - py) : 99, q ? Math.hypot(q[0] - px, q[1] - py) + 5 : 99);
          if (r < near) { near = r; hit = { t: Math.min(q ? q[2] : 1e9, hit ? hit.t : Infinity), what: "cell", id: c.id }; }
        }
        near = Math.min(near, 11);
        for (const f of this.phones) {
          const p = this.project([f.x, f.y, f.z], cam), r = p ? Math.hypot(p[0] - px, p[1] - py) : 99;
          if (r < near && (!hit || p[2] < hit.t + 6)) { near = r; hit = { t: p[2], what: "phone", id: f.id }; }
        }
      }
      if (hit) hit.point = add(o, d, hit.t);
      return hit;
    }

    // the symbol of a cell: a fan that keeps its size on the screen
    _fan(c, cam) {
      const p = this.project(c.position, cam);
      if (!p) return null;
      const r = Math.min(Math.max(p[2] * 0.052 * Math.min(1, 640 / cam.h), 2.2), 0.16 * p[2]), t = -c.tilt * RAD, at = (a, k) => [
        c.position[0] + k * r * Math.cos(t) * Math.cos(a), c.position[1] + k * r * Math.cos(t) * Math.sin(a), c.position[2] + k * r * Math.sin(t)];
      const w = (c.width || 65) / 2 * RAD, z = c.azimuth * RAD;
      return { r, middle: c.width >= 360 ? c.position : at(z, 0.62), arc: [...Array(13).keys()].map(i => at(z + w * (i / 6 - 1), 1)), tip: at(z, 1.5) };
    }

    // -------------------------------------------------------------- drawing
    draw() {
      if (this._due || !this.ok) return;
      this._due = true;
      requestAnimationFrame(() => { this._due = false; this.render(); });
    }

    _use(name, cam) {
      const gl = this.gl, { p, u } = this.prog[name], c = this.colors;
      gl.useProgram(p);
      gl.uniformMatrix4fv(u.M, false, cam.M);
      if (u.uBack) gl.uniform3fv(u.uBack, c.back);
      if (u.uFog) gl.uniform3f(u.uFog, this.target[0], this.target[1], Math.max(1.6 * this.radius, 1.15 * this.dist));
      return u;
    }

    _show(key, mode, instanced, from = 0) {
      const gl = this.gl, b = this.buf[key];
      if (!b || !b.n) return;
      gl.bindVertexArray(b.vao);
      if (instanced) gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.n); else gl.drawArrays(mode, from, b.n - from);
      gl.bindVertexArray(null);
    }

    render() {
      if (!this.ok) return;
      const gl = this.gl, cv = this.canvas, dpr = Math.min(root.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      const cam = this._camera(), C = this.colors;
      gl.viewport(0, 0, w, h);
      gl.clearColor(...C.back, 1);
      gl.depthMask(true);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      // the ground, as far as one can see
      const g = 14 * Math.max(this.radius, this.dist), [x, y] = this.target, z = this.lift;
      this._fill("ground", "ground", new Float32Array([x - g, y - g, z, x + g, y - g, z, x - g, y + g, z, x + g, y + g, z]), 3, [["p", 3, 0]]);
      gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
      let u = this._use("ground", cam);
      gl.uniform3fv(u.uC, C.ground);
      gl.uniform1f(u.uStep, this.dist < 180 ? 5 : this.dist < 1500 ? 20 : 100);
      this._show("ground", gl.TRIANGLE_STRIP);

      this._use("solid", cam);
      this._show("city", gl.TRIANGLES);
      this._show("moving", gl.TRIANGLES);
      if (this._things) this._fillThings();
      this._show("boxes", gl.TRIANGLES);
      gl.disable(gl.POLYGON_OFFSET_FILL);

      if (this.map) {
        u = this._use("map", cam);
        gl.depthMask(false);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texture);
        gl.uniform1i(u.uT, 0); gl.uniform1f(u.uA, 0.94);
        this._show("map", gl.TRIANGLE_STRIP);
        gl.depthMask(true);
      }
      gl.depthMask(false);
      this._use("flat", cam);
      this._show("paint", gl.TRIANGLES);
      u = this._use("line", cam);
      gl.uniform4f(u.uC, ...C.edge, Math.min(0.6, Math.max(0.12, 260 / this.dist)));
      this._show("city-edges", gl.LINES);
      this._show("boxes-edges", gl.LINES);
      gl.uniform4f(u.uC, ...C.edge, 0.7);
      this._show("moving-edges", gl.LINES);

      // wide lines: what is hidden behind a building stays faintly visible
      for (const [name, lines] of Object.entries(this.lines || {})) {
        if (!lines) continue;
        u = this._use("wide", cam);
        gl.uniform2f(u.uV, w / 2, h / 2);
        const pass = (grow, tint) => { gl.uniform1f(u.uGrow, grow * dpr); gl.uniform4f(u.uT, ...tint); this._show("lines-" + name, 0, true); };
        if (dpr !== this._dpr || !lines.scaled) this._scaleLines(name, dpr);
        if (name !== "borders" && name !== "streets") {
          gl.depthFunc(gl.GREATER);
          gl.uniform1f(u.uGrow, 0); gl.uniform4f(u.uT, ...C.back, 0.62);
          this._show("lines-" + name, 0, true);
          gl.depthFunc(gl.LEQUAL);
        }
        if (name === "paths") pass(3, [...C.back, 0.9]);
        if (name === "streets") pass(1.2, [...C.back, 0.4]);
        pass(0, [0, 0, 0, 0]);
      }
      this._dpr = dpr;

      this._cells(cam, dpr, w, h);
      if (this.buf.phones && this.buf.phones.n) {
        u = this._use("dots", cam);
        gl.uniform3fv(u.uR, C.surface); gl.uniform1f(u.uD, dpr);
        gl.depthFunc(gl.GREATER); gl.uniform1f(u.uA, 0.35); this._show("phones", gl.POINTS, false, this._pale);
        gl.depthFunc(gl.LEQUAL); gl.uniform1f(u.uA, 1); this._show("phones", gl.POINTS);
      }
      gl.depthMask(true);
      if (this.onframe) this.onframe(cam);
    }

    _scaleLines(name, dpr) {
      const l = this.lines[name], v = new Float32Array(11 * l.length);
      l.forEach((q, i) => v.set([...q.a, ...q.b, ...q.color, q.width * dpr], 11 * i));
      this._fill("lines-" + name, "wide", v, 11, [["a", 3, 0], ["b", 3, 3], ["c", 4, 6], ["w", 1, 10]], true);
      l.scaled = true;
    }

    _fillThings() {
      this._things = false;
      this._solid("boxes", this.boxes.map(b => ({ outline: boxOutline(b.x, b.y, b.heading, b.size), base: b.z, height: b.size[2], color: b.color })), []);
      const v = new Float32Array(8 * this.phones.length), hidden = this.phones.filter(p => p.hidden);
      this._pale = hidden.length;                              // the others come after them
      hidden.concat(this.phones.filter(p => !p.hidden)).forEach((p, i) => v.set([p.x, p.y, p.z, ...p.color, p.alpha == null ? 1 : p.alpha, p.size || 8], 8 * i));
      this._fill("phones", "dots", v, 8, [["p", 3, 0], ["c", 4, 3], ["s", 1, 7]]);
    }

    _cells(cam, dpr, w, h) {
      if (!this.cells.length) return;
      const gl = this.gl, T = [], L = [];
      for (const c of this.cells) {
        const f = this._fan(c, cam);
        if (!f) continue;
        const [r, g, b] = c.color, a = c.alpha == null ? 1 : c.alpha, p = c.position;
        const line = (s, t, k, width) => L.push(...s, ...t, r, g, b, k * a, width * dpr);
        if (c.width < 360) {
          for (let i = 0; i < 12; i++) for (const q of [p, f.arc[i], f.arc[i + 1]]) T.push(...q, r, g, b, (q === p ? 0.75 : 0.3) * a * (c.hollow ? 0.25 : 1));
          for (let i = 0; i < 12; i++) line(f.arc[i], f.arc[i + 1], 1, c.strong ? 2.6 : 1.7);
          line(p, f.arc[0], 0.8, c.strong ? 2.2 : 1.2); line(p, f.arc[12], 0.8, c.strong ? 2.2 : 1.2);
        } else {
          const ring = [...Array(25).keys()].map(i => [p[0] + 0.7 * f.r * Math.cos(i * Math.PI / 12), p[1] + 0.7 * f.r * Math.sin(i * Math.PI / 12), p[2]]);
          for (let i = 0; i < 24; i++) { for (const q of [p, ring[i], ring[i + 1]]) T.push(...q, r, g, b, (q === p ? 0.7 : 0.25) * a); line(ring[i], ring[i + 1], 1, c.strong ? 2.6 : 1.7); }
        }
        L.push(p[0], p[1], Math.min(c.foot, p[2]), ...p, 0.78, 0.82, 0.88, 0.9 * a, 2 * dpr);
      }
      this._fill("fans", "flat", new Float32Array(T), 7, [["p", 3, 0], ["c", 4, 3]]);
      this._fill("masts", "wide", new Float32Array(L), 11, [["a", 3, 0], ["b", 3, 3], ["c", 4, 6], ["w", 1, 10]], true);
      this._use("flat", cam);
      this._show("fans", gl.TRIANGLES);
      const u = this._use("wide", cam);
      gl.uniform2f(u.uV, w / 2, h / 2); gl.uniform1f(u.uGrow, 0); gl.uniform4f(u.uT, 0, 0, 0, 0);
      this._show("masts", 0, true);
    }
  }

  View3D.geometry = { insidePolygon, triangulate, area2, boxOutline, hitPrism, RAD };
  root.PropagonView3D = View3D;
})(typeof window !== "undefined" ? window : globalThis);
