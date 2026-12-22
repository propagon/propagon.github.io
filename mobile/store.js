// Saved runs, on the phone only (IndexedDB). Keeps the newest KEEP.
const KEEP = 30;
let db;
const open = () => (db ||= new Promise((ok, no) => {
  const r = indexedDB.open('propagon', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('runs', { keyPath: 'id' });
  r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
}));
async function tx(mode, f) {
  const d = await open();
  return new Promise((ok, no) => {
    const t = d.transaction('runs', mode), q = f(t.objectStore('runs'));
    t.oncomplete = () => ok(q && q.result); t.onerror = t.onabort = () => no(t.error);
  });
}
export const list = async () => (await tx('readonly', s => s.getAll())).sort((a, b) => b.id - a.id);
export const remove = id => tx('readwrite', s => s.delete(id));
export async function save(run) {
  await tx('readwrite', s => s.put(run));
  for (const r of (await list()).slice(KEEP)) await remove(r.id);
}
