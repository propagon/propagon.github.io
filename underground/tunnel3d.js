// A walk through a tunnel in 3D. The colour of the walls is the computed signal of one small antenna: a grey picture, metres along the
// tunnel to the right and the way around its wall downwards (data/underground/, made by tools/build_underground_site.py).
//   const view = TunnelView(canvas, { onmove(s, end) {} });   view.show(place, picture, scan);   view.go(20);   view.play(true);   view.mix(0..1)
(() => {
const VERT = `attribute vec3 p,n;attribute vec2 t;attribute float k;uniform mat4 m;varying vec3 P,N;varying vec2 T;varying float K;
void main(){P=p;N=n;T=t;K=k;gl_Position=m*vec4(p,1.);}`;
const FRAG = `precision highp float;varying vec3 P,N;varying vec2 T;varying float K;
uniform sampler2D map;uniform vec3 eye,rock,far;uniform float mixing,bump,size,rings,len,dark,joints;
float h(vec3 q){q=fract(q*.3183099+.1);q*=17.;return fract(q.x*q.y*q.z*(q.x+q.y+q.z));}
float v3(vec3 q){vec3 i=floor(q),f=fract(q);f=f*f*(3.-2.*f);
  return mix(mix(mix(h(i),h(i+vec3(1,0,0)),f.x),mix(h(i+vec3(0,1,0)),h(i+vec3(1,1,0)),f.x),f.y),mix(mix(h(i+vec3(0,0,1)),h(i+vec3(1,0,1)),f.x),mix(h(i+vec3(0,1,1)),h(i+vec3(1,1,1)),f.x),f.y),f.z);}
vec3 ramp(float a){a=clamp(a,0.,1.)*4.;vec3 c0=vec3(.267,.004,.329),c1=vec3(.231,.322,.545),c2=vec3(.129,.569,.549),c3=vec3(.369,.788,.384),c4=vec3(.992,.906,.145);
  return a<1.?mix(c0,c1,a):a<2.?mix(c1,c2,a-1.):a<3.?mix(c2,c3,a-2.):mix(c3,c4,a-3.);}
void main(){
  vec3 to=eye-P;float d=length(to);to/=d;vec3 n=normalize(N);if(dot(n,to)<0.)n=-n;
  if(K>2.5&&K<3.5){float c=texture2D(map,T).r;if(c<.5)discard;gl_FragColor=vec4(mix(far,vec3(.93,.95,.98)*(.72+.28*T.y),exp(-d*d/(dark*dark*2.))),1.);return;}
  if(K>.5){vec3 c=K<1.5?vec3(1.,.97,.88):K<2.5?vec3(.42,.45,.5):K<4.5?vec3(.3,.56,1.):vec3(.75);
    float l=K<1.5||(K>3.5&&K<4.5)?1.:.3+.7*max(dot(n,to),0.);gl_FragColor=vec4(mix(far,c*l,exp(-d*d/(dark*dark*(K<1.5||K>3.5?5.:1.)))),1.);return;}
  vec3 q=P*bump;float near=exp(-d/(size*2.+8.)),g=.5+(v3(q*.45)-.5)*.9+(v3(q*1.3)-.5)*.55+((v3(q*3.7)-.5)*.5+(v3(q*9.1)-.5)*.3)*near;
  vec3 b=vec3(v3(q*.8+7.),v3(q*.8+19.),v3(q*.8+31.))-.5+(.8*near+.1)*(vec3(v3(q*3.1+3.),v3(q*3.1+11.),v3(q*3.1+23.))-.5);
  n=normalize(n+b*rings*1.5);float lit=max(dot(n,to),0.);
  float s=T.x*len,ring=smoothstep(.035,.0,abs(fract(s/10.+.5)-.5)*10./max(1.,d*.06));
  float lamp=(.25+.75*lit)*(size*1.2/(size*1.2+d*.55));
  float joint=joints>0.?smoothstep(.03,.0,abs(fract(s/joints)-.5)*joints/max(1.,d*.08))*exp(-d*.05):0.;
  vec3 stone=rock*(1.+(g-.5)*(.25+rings*.85))*lamp*1.7*(1.-.3*ring)*(1.-.45*joint);
  float a=(texture2D(map,T).r*255.-1.)/254.;
  vec3 sig=ramp(a)*(1.-rings*.6+rings*.85*lit)*(1.+rings*.45*(g-.5))*(.8+.25*lit)*(1.-.45*ring)*(1.-.12*joint);
  gl_FragColor=vec4(mix(far,mix(stone,sig,mixing),exp(-d*d/(dark*dark))),1.);}`;
const ROCK = { moon: [.5, .5, .52], mars: [.68, .38, .24], concrete: [.6, .61, .63], stone: [.52, .46, .4] };

// ---- shapes ----
const hash = (i, j, k) => { let n = Math.imul(i, 374761393) + Math.imul(j, 668265263) + Math.imul(k, 1442695041) | 0; n = Math.imul(n ^ n >>> 13, 1274126177); return ((n ^ n >>> 16) >>> 0) / 4294967296; };
function noise(x, y, z) {
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), e = v => v * v * (3 - 2 * v), a = e(x - i), b = e(y - j), c = e(z - k), l = (u, v, w) => u + (v - u) * w;
  const f = (m, n) => l(hash(i, j + m, k + n), hash(i + 1, j + m, k + n), a);
  return l(l(f(0, 0), f(1, 0), b), l(f(0, 1), f(1, 1), b), c);
}
const along = (p, d) => { const h = p.h + d * p.c; return p.c ? [p.x + (Math.sin(h) - Math.sin(p.h)) / p.c, p.y - (Math.cos(h) - Math.cos(p.h)) / p.c, h] : [p.x + d * Math.cos(h), p.y + d * Math.sin(h), h]; };
function track(pieces, from) {
  const at = []; let s = 0, [x, y, h] = from || [0, 0, 0];
  for (const p of pieces) { const q = { s, x, y, h, c: p.radius ? 1 / p.radius : 0 }; at.push(q); [x, y, h] = along(q, p.length); s += p.length; }
  at.push({ s, x, y, h, c: 0 });
  return s => { let p = at[0]; for (const q of at) if (q.s <= s + 1e-9) p = q; return along(p, s - p.s); };
}
function Mesh() {
  const v = [], f = [];
  return {
    v, f, get n() { return v.length / 9; },
    point(p, t, k) { v.push(p[0], p[1], p[2], 0, 0, 0, t[0], t[1], k); return v.length / 9 - 1; },
    quad(a, b, c, d) { f.push(a, b, c, a, c, d); },
    normals(pairs) {
      for (let i = 0; i < f.length; i += 3) {
        const [a, b, c] = [f[i] * 9, f[i + 1] * 9, f[i + 2] * 9], e = [0, 1, 2].map(j => v[b + j] - v[a + j]), g = [0, 1, 2].map(j => v[c + j] - v[a + j]);
        const n = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
        for (const q of [a, b, c]) for (let j = 0; j < 3; j++) v[q + 3 + j] += n[j];
      }
      for (const [a, b] of pairs || []) for (let j = 3; j < 6; j++) v[a * 9 + j] = v[b * 9 + j] = v[a * 9 + j] + v[b * 9 + j];
      return this;
    },
    box(at, c, size, k) {                                              // a box in the frame of the track: c = (ahead, left, up) of its middle
      const [x, y, h] = at, C = Math.cos(h), S = Math.sin(h), P = (i, j, l) => { const a = c[0] + i * size[0] / 2, b = c[1] + j * size[1] / 2; return [x + a * C - b * S, y + a * S + b * C, c[2] + l * size[2] / 2]; };
      for (const [u, w] of [[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0]]]) for (const s of [-1, 1]) {
        const n = [0, 1, 2].map(i => (1 - Math.abs(u[i]) - Math.abs(w[i])) * s), q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => this.point(P(...[0, 1, 2].map(i => n[i] + a * u[i] + b * w[i])), [0, 0], k));
        this.quad(...q);
      }
    },
    ball([x, y, h], [a, z], r) {
      const q = [], X = x - Math.sin(h) * a, Y = y + Math.cos(h) * a;
      for (let i = 0; i <= 8; i++) for (let j = 0; j <= 12; j++) { const u = i / 8 * Math.PI, w = j / 6 * Math.PI; q.push(this.point([X + r * Math.sin(u) * Math.cos(w), Y + r * Math.sin(u) * Math.sin(w), z + r * Math.cos(u)], [0, 0], 4)); }
      for (let i = 0; i < 8; i++) for (let j = 0; j < 12; j++) this.quad(q[i * 13 + j], q[i * 13 + j + 1], q[i * 13 + j + 14], q[i * 13 + j + 13]);
    },
  };
}
// The wall from s0 to s1. open(s): whether the upright side walls are missing there. place(s): place in the picture.
function tube(ring, pose, s0, s1, step, place, rough, open) {
  const m = Mesh(), R = [], half = Math.max(...ring.map(r => Math.abs(r[0]))), H = Math.max(...ring.map(r => r[1]));
  ring.forEach((r, i) => {
    R.push([...r, i]);
    if (i && i < ring.length - 1) {
      const a = [r[0] - ring[i - 1][0], r[1] - ring[i - 1][1]], b = [ring[i + 1][0] - r[0], ring[i + 1][1] - r[1]];
      if (Math.abs(Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])) > .45) R.push([...r, i, 1]);        // a corner
    }
  });
  const w = R.length, steps = [s0]; let s = s0;
  while (s < s1 - 1e-6) { let next = Math.min(s1, s + step(s)); if (open) for (const e of open.edges) if (s < e - 1e-6 && next > e) next = e; steps.push(s = next); }
  const pairs = [];
  for (const s of steps) {
    const [x, y, h] = pose(s), C = Math.cos(h), S = Math.sin(h), row = m.n;
    for (const [a, z, v] of R) {
      let q = a, up = z;
      if (rough) {
        const [height, long, low] = rough, l = long || 1, floor = z < .02, size = floor && low ? low : height;
        const b = (noise(s / l + 50, a / l + 50, z / l + 50) + .5 * noise(s / l * 2.3 + 9, a / l * 2.3 + 90, z / l * 2.3 + 40) - .75) * 2.6 * size, r = Math.hypot(a / half, (z - H / 2) / (H / 2)) || 1;
        if (floor) up += b; else { q -= b * a / half / r; up -= b * (z - H / 2) / (H / 2) / r; }
      }
      m.point([x - q * S, y + q * C, up], [place(s), v], 0);
    }
    pairs.push([row, row + w - 1]);
  }
  for (let i = 0; i + 1 < steps.length; i++) {
    const gap = open && open((steps[i] + steps[i + 1]) / 2);
    for (let j = 0; j + 1 < w; j++) {
      if (R[j][3] === R[j + 1][3]) continue;
      if (gap && Math.abs(Math.abs(R[j][0]) - half) < 1e-3 && Math.abs(R[j][0] - R[j + 1][0]) < 1e-3 && gap[R[j][0] > 0 ? 'left' : 'right']) continue;
      const a = i * w + j; m.quad(a, a + 1, a + w + 1, a + w);
    }
  }
  return m.normals(pairs);
}
// Someone to compare sizes with: 1.75 m, or 1.95 m in a space suit
function person(m, at, side, tall) {
  const [x, y, h] = at, w = tall / 4, P = (a, z) => [x - Math.sin(h) * a, y + Math.cos(h) * a, z];
  m.quad(m.point(P(side + w, 0), [0, 1], 3), m.point(P(side - w, 0), [1, 1], 3), m.point(P(side - w, tall), [1, 0], 3), m.point(P(side + w, tall), [0, 0], 3));
}
function figure(suit) {
  const c = document.createElement('canvas'); c.width = 128; c.height = 256; const g = c.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, 128, 256); g.fillStyle = g.strokeStyle = '#fff'; g.lineCap = g.lineJoin = 'round';
  const line = (w, ...p) => { g.lineWidth = w; g.beginPath(); g.moveTo(p[0], p[1]); for (let i = 2; i < p.length; i += 2) g.lineTo(p[i], p[i + 1]); g.stroke(); }, disc = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };
  if (suit) { disc(64, 28, 24); g.fillRect(34, 58, 60, 70); line(26, 50, 70, 50, 128, 78, 128, 78, 70, 50, 70); line(20, 40, 72, 24, 108, 30, 142); line(20, 88, 72, 104, 108, 98, 142); line(26, 52, 138, 48, 190, 46, 238); line(26, 76, 138, 80, 190, 82, 238); line(16, 40, 247, 52, 247); line(16, 76, 247, 88, 247); }
  else { disc(64, 19, 17); line(26, 52, 58, 76, 58, 72, 118, 56, 118, 52, 58); line(13, 42, 56, 33, 94, 36, 132); line(13, 86, 56, 95, 94, 92, 132); line(19, 55, 124, 51, 184, 49, 240); line(19, 73, 124, 77, 184, 79, 240); line(11, 43, 249, 52, 249); line(11, 76, 249, 85, 249); }
  return c;
}

// ---- the view ----
window.TunnelView = function (cv, o = {}) {
  const gl = cv.getContext('webgl', { antialias: true, alpha: false });
  if (!gl) return null;
  const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(x)); return x; };
  const prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  ['p', 'n', 't', 'k'].forEach((a, i) => gl.bindAttribLocation(prog, i, a));
  gl.linkProgram(prog); gl.useProgram(prog); gl.enable(gl.DEPTH_TEST);
  const U = {}; for (const k of ['m', 'map', 'eye', 'rock', 'far', 'mixing', 'bump', 'size', 'rings', 'len', 'dark', 'joints']) U[k] = gl.getUniformLocation(prog, k);
  let parts = [], place = null, pose = null, s = 0, first = 0, end = 1, high = 1.7, yaw = 0, pitch = 0, k = 1, goal = 1, playing = false, seen = true, asked = false, last = 0, speed = 5, mid = null;
  const look = o.shift || (() => [0, 0]);

  function texture(img, x, y, w, h) {
    const c = document.createElement('canvas'); c.width = w; c.height = h; c.getContext('2d').drawImage(img, x, y, w, h, 0, 0, w, h);
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, gl.LUMINANCE, gl.UNSIGNED_BYTE, c); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    const x4 = gl.getExtension('EXT_texture_filter_anisotropic'); if (x4) gl.texParameterf(gl.TEXTURE_2D, x4.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(x4.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    return t;
  }
  function add(m, tex, len) {
    const v = gl.createBuffer(), f = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, v); gl.bufferData(gl.ARRAY_BUFFER, m.v instanceof Float32Array ? m.v : new Float32Array(m.v), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, f); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(m.f), gl.STATIC_DRAW);
    parts.push({ v, f, n: m.f.length, tex, len });
  }
  function fromScan(b) {                                               // see tools/underground_scan.py
    const text = new TextDecoder().decode(new Uint8Array(b, 0, Math.min(20000, b.byteLength))), cut = text.indexOf('\n'), head = JSON.parse(text.slice(0, cut));
    const d = new DataView(b, cut + 1), v = new Float32Array(head.points * 9), low = head.low, wide = head.high.map((q, i) => (q - low[i]) / 65535);
    for (let i = 0; i < head.points; i++) {
      const a = i * 14;
      for (let j = 0; j < 3; j++) { v[i * 9 + j] = low[j] + wide[j] * d.getUint16(a + 2 * j, true); v[i * 9 + 3 + j] = d.getInt8(a + 6 + j) / 127; }
      v[i * 9 + 6] = d.getUint16(a + 10, true) / 65535 * 1.1; v[i * 9 + 7] = d.getUint16(a + 12, true) / 65535 * 1.1;
    }
    return { head, v, f: new Uint16Array(b.slice(cut + 1 + head.points * 14)) };
  }

  function show(p, img, scan) {
    for (const q of parts) { gl.deleteBuffer(q.v); gl.deleteBuffer(q.f); }
    new Set(parts.map(q => q.tex)).forEach(t => gl.deleteTexture(t));
    parts = []; place = p; end = p.end; mid = null; yaw = pitch = 0;
    const main = texture(img, 0, 0, 1024, 64), decor = Mesh(), [W, H] = p.size, rough = p.rough && p.rough[0] > .05 ? p.rough : null, small = Math.min(W, H);
    if (scan) {
      const q = fromScan(scan); end = Math.min(q.head.length, end) - 1; mid = q.head.path; first = 1.5;
      add(q, main, p.end);
      const at = (s, i) => { const a = Math.max(0, Math.min(mid.length - 1.001, s * 2)), j = Math.floor(a); return mid[j][i] + (mid[j + 1][i] - mid[j][i]) * (a - j); };
      pose = s => [s, at(s, 1), 0, at(s, 2) + .12]; high = 0;
    } else {
      pose = track(p.pieces); first = W > 20 ? -30 : -12; high = W > 20 ? Math.max(2, H * .22) : Math.min(1.75, H * .5);
      const step = rough ? () => Math.min(2, (rough[1] || 1) / 2.2) : s => 2, gaps = []; let a = 0;
      for (const q of p.pieces) { if (q.crossing) gaps.push([a, a + q.length]); a += q.length; }
      const open = gaps.length ? Object.assign(s => gaps.some(g => s > g[0] && s < g[1]) && { left: 1, right: 1 }, { edges: gaps.flat() }) : null;
      add(tube(p.ring, pose, first - 10, p.end, step, s => Math.abs(s) / p.end, rough, open), main, p.end);
      p.sides.forEach((q, i) => {
        const [x, y, h] = pose(q.at), g = q.side === 'left' ? 1 : -1, from = [x - Math.sin(h) * g * W / 2, y + Math.cos(h) * g * W / 2, h + g * Math.PI / 2];
        add(tube(q.ring, track([{ length: q.length }], from), 0, q.length, step, s => s / q.length, rough), texture(img, 256 * (i % 4), 64 * (1 + Math.floor(i / 4)), 256, 64), q.length);
      });
    }
    // things for the eye, not in the computation
    const at = s => { const q = pose(s); return [q[0], q[1], q[2]]; }, ground = s => scan ? pose(s)[3] - 1.05 : 0;
    const tx = scan ? [0, .6] : p.tx, a0 = scan ? 1.5 : 0, foot = ground(a0), g = Math.max(.09, small * .008);
    decor.box(at(a0), [0, tx[0], foot + tx[1] / 2], [g * .3, g * .3, tx[1]], 2); decor.ball(at(a0), [tx[0], foot + tx[1]], g);
    const suit = W > 20 && p.world !== 'earth', crowd = Mesh();
    if (!scan) for (const [s, y] of W > 20 ? [[18, 3], [19.5, 4.2], [70, -7], [160, 5]] : [[26, .22 * W], [90, -.22 * W], [170, .2 * W]]) if (s < end - 5) person(crowd, at(s), y, suit ? 1.95 : 1.75);
    if (crowd.n) add(crowd, texture(figure(suit), 0, 0, 128, 256), 1);
    if (p.group === 'trains') for (let s = first - 8; s < end; s += 4) for (const y of [-.7175, .7175]) decor.box(at(s + 2), [0, y, .08], [4.02, .07, .16], 2);
    if (p.group === 'roads') for (let s = first - 8; s < end; s += 9) decor.box(at(s), [0, 0, .012], [3, .12, .01], 5);
    if (p.id && p.id.endsWith('settlement')) for (let s = first; s < end; s += 8) decor.box(at(s), [0, 0, H - .04], [1.6, .16, .05], 1);
    add(decor.normals(), main, 1);
    speed = (end - first) / 60; s = scan ? 2 : W > 20 ? -22 : 8; goal = k = 1;
    const c = ROCK[p.world === 'moon' || p.world === 'mars' ? p.world : p.group === 'trains' || p.group === 'science' ? 'concrete' : 'stone'];
    U.look = { rock: c, bump: scan ? 1.6 : rough ? 2.2 / (rough[1] || 1) : 1.5, rings: scan ? .6 : rough ? .7 : .06, size: small, dark: Math.max(Math.min(small * 5, 190), 62), joints: p.group === 'trains' ? 1.6 : 0 };
    draw();
    if (o.onmove) o.onmove(s, end, first);
  }

  function matrix(w, h) {
    const [x, y, a, up] = pose(s), q = pose(Math.min(s + Math.max(5, 2 * speed), s + 12)), e = [x, y, up === undefined ? high : up], dir = Math.atan2(q[1] - y, q[0] - x) + yaw, tilt = pitch + (up === undefined ? 0 : Math.atan2(q[3] - up, 9));
    const f = [Math.cos(dir) * Math.cos(tilt), Math.sin(dir) * Math.cos(tilt), Math.sin(tilt)], r = [Math.sin(dir), -Math.cos(dir), 0], u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    const t = 1 / Math.tan((w / h > 1 ? 34 : 40) * Math.PI / 180), n = .1, F = 4000, c = (F + n) / (n - F), b = 2 * F * n / (n - F), [sx, sy] = look(w, h), dot = v => -(v[0] * e[0] + v[1] * e[1] + v[2] * e[2]);
    const X = [...r, dot(r)].map(v => v * t * h / w), Y = [...u, dot(u)].map(v => v * t), D = [...f, dot(f)];
    const m = new Float32Array(16);
    for (let j = 0; j < 4; j++) { m[j * 4] = X[j] + sx * D[j]; m[j * 4 + 1] = Y[j] + sy * D[j]; m[j * 4 + 2] = -c * D[j] + (j === 3 ? b : 0); m[j * 4 + 3] = D[j]; }
    return { m, e };
  }
  function draw() {
    if (!place) return;
    const r = Math.min(devicePixelRatio || 1, cv.clientWidth > 1200 ? 1.5 : 2), w = Math.round(cv.clientWidth * r), h = Math.round(cv.clientHeight * r);
    if (!w || !h) return;
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(.012, .016, .024, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const { m, e } = matrix(w, h), L = U.look;
    gl.uniformMatrix4fv(U.m, false, m); gl.uniform3fv(U.eye, e); gl.uniform3fv(U.rock, L.rock); gl.uniform3f(U.far, .012, .016, .024);
    gl.uniform1f(U.mixing, k); gl.uniform1f(U.bump, L.bump); gl.uniform1f(U.rings, L.rings); gl.uniform1f(U.size, L.size); gl.uniform1f(U.dark, L.dark); gl.uniform1f(U.joints, L.joints);
    for (const q of parts) {
      gl.bindTexture(gl.TEXTURE_2D, q.tex); gl.uniform1f(U.len, q.len);
      gl.bindBuffer(gl.ARRAY_BUFFER, q.v); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, q.f);
      [[3, 0], [3, 12], [2, 24], [1, 32]].forEach(([n, a], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 36, a); });
      gl.drawElements(gl.TRIANGLES, q.n, gl.UNSIGNED_SHORT, 0);
    }
  }
  function frame(t) {
    asked = false; const dt = Math.min(.1, (t - last) / 1000); last = t;
    if (playing && seen) { s += speed * dt; if (s >= end - 3) s = first; if (o.onmove) o.onmove(s, end, first); }
    if (Math.abs(goal - k) > .004) k += (goal - k) * Math.min(1, dt * 5); else k = goal;
    draw();
    if (seen && (playing || k !== goal)) ask();
  }
  const ask = () => { if (!asked) { asked = true; requestAnimationFrame(t => { if (t - last > 400) last = t - 16; frame(t); }); } };
  let held = null;
  cv.addEventListener('pointerdown', e => { held = [e.clientX, e.clientY, yaw, pitch]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => { if (!held) return; const g = 2.2 / cv.clientHeight; yaw = held[2] + (e.clientX - held[0]) * g; pitch = Math.max(-1.3, Math.min(1.3, held[3] + (e.clientY - held[1]) * g)); ask(); });
  for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { held = null; });
  cv.addEventListener('keydown', e => {
    const m = { ArrowUp: 1, ArrowDown: -1 }[e.key], q = { ArrowLeft: .12, ArrowRight: -.12 }[e.key];
    if (m) go(s + m * speed); else if (q) yaw += q; else return;
    e.preventDefault(); ask();
  });
  new IntersectionObserver(e => { seen = e[0].isIntersecting && !document.hidden; if (seen) ask(); }).observe(cv);
  document.addEventListener('visibilitychange', () => { seen = !document.hidden; if (seen) ask(); });
  new ResizeObserver(ask).observe(cv);
  function go(v) { s = Math.max(first, Math.min(end - 3, v)); if (o.onmove) o.onmove(s, end, first); ask(); }
  return { show, go, play(on) { playing = on; ask(); }, get playing() { return playing; }, mix(v) { goal = v; ask(); }, turn(a, b) { yaw = a; pitch = b; ask(); }, get at() { return s; }, get range() { return [first, end - 3]; }, draw };
};
})();
