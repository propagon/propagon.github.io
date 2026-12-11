// Loads Pyodide + NumPy and the Propagon package served from /py/, once.
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/';
let _py = null;
const PG_BASE = new URL('../py/', document.currentScript.src);
function pgStatus(msg) { document.querySelectorAll('[data-runtime-status]').forEach(e => e.textContent = msg); }
async function propagon() {
  if (_py) return _py;
  _py = (async () => {
    pgStatus('Loading the Python runtime (first run takes 10-20 s)…');
    if (!window.loadPyodide) await new Promise((ok, err) => { const s = document.createElement('script'); s.src = PYODIDE_URL + 'pyodide.js'; s.onload = ok; s.onerror = () => err(new Error('could not load Pyodide')); document.head.appendChild(s); });
    const py = await loadPyodide({ indexURL: PYODIDE_URL });
    pgStatus('Loading NumPy…');
    await py.loadPackage('numpy');
    pgStatus('Loading Propagon…');
    const base = PG_BASE;
    const manifest = await (await fetch(new URL('manifest.json', base))).json();
    for (const f of manifest.files) {
      const txt = await (await fetch(new URL(f, base))).text();
      const dir = f.split('/').slice(0, -1).join('/');
      if (dir) py.FS.mkdirTree('/home/pyodide/' + dir);
      py.FS.writeFile('/home/pyodide/' + f, txt);
    }
    py.runPython('import sys; sys.path.insert(0, "/home/pyodide"); import demos, propagon');
    pgStatus(`Propagon ${py.runPython('propagon.__version__')} running in your browser (Pyodide + NumPy).`);
    return py;
  })();
  return _py;
}
async function pgCall(fn, kwargs) {
  const py = await propagon();
  py.globals.set('_kw', py.toPy(kwargs));
  const out = py.runPython(`import json; json.dumps(demos.${fn}(**_kw))`);
  return JSON.parse(out);
}
window.pgCall = pgCall;
window.propagonRuntime = propagon;
