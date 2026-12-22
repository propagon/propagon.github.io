// The simulator: Python (Pyodide) with NumPy and the propagon package, off the main thread.
// Messages in: {id, fn, args}. Messages out: {status}, {ready}, {id, ok, result | error}.
'use strict';
let api = null;
const base = new URL('./', self.location.href);

async function bytes(url) {
  const r = await fetch(url);
  if (!r.ok && r.status !== 0) throw new Error(`could not read ${String(url).split('/').pop()} (${r.status})`);
  return r.arrayBuffer();
}

async function start(runtime) {
  const root = new URL(runtime, base).href;
  self.postMessage({ status: 'Starting Python', step: 1 });
  importScripts(root + 'pyodide.js');
  const [py, code] = await Promise.all([loadPyodide({ indexURL: root }), bytes(new URL('propagon.zip', base))]);
  self.postMessage({ status: 'Loading NumPy', step: 2 });
  await py.loadPackage('numpy', { messageCallback() {}, errorCallback: m => console.error(m) });
  self.postMessage({ status: 'Loading the simulator', step: 3 });
  py.unpackArchive(new Uint8Array(code), 'zip', { extractDir: '/home/pyodide/app' });
  py.runPython(`
import json, sys
sys.path.insert(0, "/home/pyodide/app")
import mobile_api
def _call(fn, args):
    if fn.startswith("_") or not hasattr(mobile_api, fn):
        raise ValueError("unknown function " + fn)
    return json.dumps(getattr(mobile_api, fn)(**json.loads(args)), allow_nan=False)
`);
  api = py.globals.get('_call');
  self.postMessage({ ready: JSON.parse(api('info', '{}')) });
}

// Python tracebacks end with "SomeError: message"; people only need the message.
const plain = e => {
  const lines = String((e && e.message) || e).trim().split('\n');
  return lines[lines.length - 1].replace(/^[\w.]*(Error|Exception|Warning): /, '');
};

self.onmessage = async ev => {
  const { id, fn, args, runtime } = ev.data;
  if (runtime !== undefined) {
    try { await start(runtime); } catch (e) { console.error(e); self.postMessage({ failed: plain(e) }); }
    return;
  }
  try { self.postMessage({ id, ok: true, result: JSON.parse(api(fn, JSON.stringify(args || {}))) }); }
  catch (e) { console.error(e); self.postMessage({ id, ok: false, error: plain(e) }); }
};
