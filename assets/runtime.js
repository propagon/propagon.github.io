// Loads Pyodide + NumPy and the Propagon package served from /py/, once.
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/';
let _py = null;
const PG_BASE = new URL('../py/', document.currentScript.src);
const PG_TRIES = 5, PG_AT_ONCE = 32;
function pgStatus(msg) { document.querySelectorAll('[data-runtime-status]').forEach(e => e.textContent = msg); }
// A file of /py/ as text. Now and then the web server refuses one of many requests, so ask it again.
async function pgFile(name) {
  for (let i = 1; ; i++) {
    let why;
    try {
      const r = await fetch(new URL(name, PG_BASE), { cache: 'no-cache' });      // never the copy of an older release
      if (r.ok) return await r.text();
      why = `status ${r.status}`;
    } catch (e) { why = e.message; }
    if (i === PG_TRIES) throw new Error(`could not load ${name} (${why}), please try again in a moment`);
    await new Promise(ok => setTimeout(ok, 150 * 2 ** i));
  }
}
// Many files at the same time: one after the other, 350 round trips take longer than everything else.
async function pgFiles(names) {
  const texts = [];
  let next = 0;
  const line = async () => { while (next < names.length) { const i = next++; texts[i] = await pgFile(names[i]); } };
  await Promise.all(Array.from({ length: PG_AT_ONCE }, line));
  return texts;
}
async function propagon() {
  if (_py) return _py;
  _py = (async () => {
    pgStatus('Loading the Python runtime (first run takes 10-20 s)…');
    if (!window.loadPyodide) await new Promise((ok, err) => { const s = document.createElement('script'); s.src = PYODIDE_URL + 'pyodide.js'; s.onload = ok; s.onerror = () => err(new Error('could not load Pyodide')); document.head.appendChild(s); });
    const py = await loadPyodide({ indexURL: PYODIDE_URL });
    pgStatus('Loading NumPy…');
    await py.loadPackage('numpy');
    pgStatus('Loading Propagon…');
    const { files } = JSON.parse(await pgFile('manifest.json'));
    const texts = await pgFiles(files);
    for (const [i, f] of files.entries()) {
      const dir = f.split('/').slice(0, -1).join('/');
      if (dir) py.FS.mkdirTree('/home/pyodide/' + dir);
      py.FS.writeFile('/home/pyodide/' + f, texts[i]);
    }
    py.runPython('import sys; sys.path.insert(0, "/home/pyodide"); import demos, propagon');
    pgStatus(`Propagon ${py.runPython('propagon.__version__')} running in your browser (Pyodide + NumPy).`);
    return py;
  })();
  _py.catch(() => { _py = null; });       // the next press of a button starts again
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
window.propagonFile = pgFile;
