// A file of this website, for the page (twin.js) and for its worker (worker.js).
// Now and then the web server refuses one of many requests, so ask it again.
async function siteFile(name, as = 'text') {
  for (let i = 1; ; i++) {
    let why;
    try {
      const r = await fetch(new URL('../' + name, self.location.href), { cache: 'no-cache' });      // never the copy of an older release
      if (r.ok) return await r[as]();
      why = `status ${r.status}`;
    } catch (e) { why = e.message; }
    if (i === 5) throw new Error(`could not load ${name} (${why}), please try again in a moment`);
    await new Promise(ok => setTimeout(ok, 150 * 2 ** i));
  }
}
// Many files, 32 at the same time.
async function siteFiles(names) {
  const texts = [];
  let next = 0;
  const line = async () => { while (next < names.length) { const i = next++; texts[i] = await siteFile(names[i]); } };
  await Promise.all(Array.from({ length: 32 }, line));
  return texts;
}
