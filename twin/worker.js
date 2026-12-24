// The Python side of the live twin page: propagon.twin.Studio in a worker of its own,
// so that the 3D view stays smooth while Python works.
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/';
const say = (text, done, failed) => postMessage({ status: text, done: !!done, failed: !!failed });
importScripts('files.js?v=ac1f7a7e');
let studio = null, running = '';

const ready = (async () => {
  say('Loading the Python runtime (first run takes 10-20 s)…');
  importScripts(PYODIDE_URL + 'pyodide.js');
  const py = await loadPyodide({ indexURL: PYODIDE_URL });
  say('Loading NumPy and Propagon…');
  const numpy = py.loadPackage('numpy', { messageCallback: () => {} });
  // the package without the parts that the twin does not use
  const files = JSON.parse(await siteFile('py/manifest.json')).files.filter(f => /^propagon\//.test(f) && !/^propagon\/(stack|oran|cosim|hil|benchmarks|multimodal)\//.test(f));
  const [texts, site, paths] = await Promise.all([siteFiles(files.map(f => 'py/' + f)), siteFile('data/live-twin/site.json'), siteFile('data/live-twin/paths.npz', 'arrayBuffer'), numpy]);
  files.forEach((f, i) => { const at = '/home/pyodide/' + f; py.FS.mkdirTree(at.slice(0, at.lastIndexOf('/'))); py.FS.writeFile(at, texts[i]); });
  py.FS.writeFile('/home/pyodide/site.json', site);
  py.FS.writeFile('/home/pyodide/paths.npz', new Uint8Array(paths));
  studio = py.runPython(`
import sys
sys.path.insert(0, "/home/pyodide")
import propagon
from propagon.twin import SiteModel, Studio
studio = Studio(SiteModel.load("/home/pyodide/site.json"), threaded=False)
try:
    studio.twin.tracer.load("/home/pyodide/paths.npz")
except ValueError:
    pass                            # it traces the city itself, which takes longer
studio`);
  running = `Propagon ${py.runPython('propagon.__version__')} running in your browser (Pyodide + NumPy).`;
  say(running, true);
})();
ready.catch(e => say('Python could not start: ' + e.message.trim().split('\n').pop(), false, true));

// the first map while nobody asks for anything: what it takes is kept
async function prepare(points) {
  await ready;
  const timer = setInterval(() => { if (studio.progress != null) say(`${running} Tracing the city: ${Math.round(100 * studio.progress)} %`, true); }, 300);
  await studio.call_async('map', JSON.stringify({ points }));
  clearInterval(timer);
  say(running, true);
}

onmessage = async e => {
  const { id, name, args, points } = e.data;
  if (points) return prepare(points).catch(x => { if (studio) say(String(x.message || x)); });     // a start that failed has said so
  let answer;
  try {
    await ready;
    answer = await studio.call_async(name, JSON.stringify(args || {}));
  } catch (x) {
    answer = JSON.stringify({ error: String(x.message || x).trim().split('\n').pop() });
  }
  postMessage({ id, answer });
};
