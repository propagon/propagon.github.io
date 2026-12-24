// The live twin page: the studio of propagon.twin on Python in a worker (worker.js).
// Until somebody touches it, the answers that tools/build_live_twin_page.py wrote are enough.
(async () => {
  const el = document.getElementById('studio'), line = document.querySelector('[data-runtime-status]');
  const options = { embedded: true, expand: true, credited: true, points: 1800, livePoints: 1800, rough: false, pace: 500, practice: { phones: 12, vehicles: 5 } };
  const first = await siteFile('data/live-twin/start.json', 'json');
  const waiting = new Map();
  let worker = null, asked = 0, studio = null, changed = false;

  function python() {
    if (worker) return worker;
    const mine = worker = new Worker('worker.js?v=c2e8b2e4');
    const over = () => { if (worker === mine) worker = null; };       // the next thing that somebody does starts it again
    worker.onmessage = ({ data }) => {
      if (data.failed) over();
      if (data.status) { line.textContent = data.status; if (studio && !data.done) studio.say(data.status); return; }
      const { ok, bad } = waiting.get(data.id), r = JSON.parse(data.answer);
      waiting.delete(data.id);
      if ('error' in r) bad(new Error(r.error)); else ok(r.ok);
    };
    worker.onerror = () => { over(); line.textContent = 'Python could not start in this browser.'; };
    worker.postMessage({ points: options.points });
    return worker;
  }
  const ask = (name, args) => new Promise((ok, bad) => { waiting.set(++asked, { ok, bad }); python().postMessage({ id: asked, name, args }); });
  const backend = {
    async call(name, args) {
      changed = changed || !(name in first || name === 'look');
      if (!changed && name in first && !(args && args.cell)) return structuredClone(first[name]);
      return ask(name, args);
    },
  };
  studio = await PropagonStudio.open(el, backend, options);
  window.studio = studio;
  // somebody is there: start Python (over a metered connection only when they touch the city)
  const saving = navigator.connection && navigator.connection.saveData;
  for (const kind of saving ? ['pointerdown', 'keydown'] : ['pointerdown', 'pointermove', 'keydown', 'scroll'])
    (saving ? el : window).addEventListener(kind, python, { once: true, capture: true, passive: true });
})();
