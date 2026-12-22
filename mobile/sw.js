// Website version only: keeps the app and Python on the phone, so it opens offline.
const NAME = '1.0.0-7b95b3ee12', FILES = ["./","app.css","app.js","charts.js","config.js","engine.js","fonts/barlow-latin-400-normal.woff2","fonts/barlow-latin-500-normal.woff2","fonts/barlow-latin-600-normal.woff2","host.js","icons/apple-touch-icon.png","icons/icon-192.png","icons/icon-512.png","icons/icon-maskable-512.png","icons/juliaspace.png","index.html","lab.js","manifest.webmanifest","map.js","overpass.js","propagon.zip","store.js","worker.js"], PYTHON = ["https://cdn.jsdelivr.net/pyodide/v0.29.5/full/pyodide.js","https://cdn.jsdelivr.net/pyodide/v0.29.5/full/pyodide.asm.js","https://cdn.jsdelivr.net/pyodide/v0.29.5/full/pyodide.asm.wasm","https://cdn.jsdelivr.net/pyodide/v0.29.5/full/python_stdlib.zip","https://cdn.jsdelivr.net/pyodide/v0.29.5/full/pyodide-lock.json","https://cdn.jsdelivr.net/pyodide/v0.29.5/full/numpy-2.2.5-cp313-cp313-pyemscripten_2025_0_wasm32.whl"];
const APP = 'propagon-' + NAME, RUNTIME = 'propagon-python-' + (PYTHON[0] || '').split('/').at(-3);
self.addEventListener('install', e => e.waitUntil((async () => {
  await (await caches.open(APP)).addAll(FILES.map(f => new Request(f, { cache: 'reload' })));
  const c = await caches.open(RUNTIME);
  for (const u of PYTHON) if (!(await c.match(u))) await c.add(new Request(u, { mode: 'cors' }));
  self.skipWaiting();
})()));
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith('propagon-') && k !== APP && k !== RUNTIME) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  e.respondWith(caches.match(e.request.url, { ignoreVary: true }).then(r => r || fetch(e.request)));
});
