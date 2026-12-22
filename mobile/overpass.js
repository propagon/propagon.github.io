// Downloads the buildings around a point from OpenStreetMap, through public Overpass servers.
// The second and third server are asked only when the one before is busy or does not answer. Busy often lasts seconds, so a second round follows.
export const SERVERS = ['https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter', 'https://overpass.kumi.systems/api/interpreter'];

async function ask(url, query, seconds) {
  const stop = new AbortController(), t = setTimeout(() => stop.abort(), seconds * 1000);
  try {
    const r = await fetch(url, { method: 'POST', body: new URLSearchParams({ data: query }), signal: stop.signal });
    if (!r.ok) return { why: `error ${r.status}`, busy: r.status === 429 || r.status >= 500 };
    const text = await r.text();
    // a server that gives up half way answers 200 with a remark or a web page in place of the map
    if (!text.trimStart().startsWith('{') || /"remark":\s*"runtime error/.test(text)) return { why: 'no map in the answer', busy: true };
    return { text };
  } catch (e) { return { why: e.name === 'AbortError' ? 'no answer in time' : 'no connection' }; } finally { clearTimeout(t); }
}

/** The map text, or an Error whose message can be shown; `tried` lists what each server said. */
export async function download(query, seconds = 25) {
  const tried = [];
  for (const [i, url] of [...SERVERS, ...SERVERS].entries()) {
    if (i === SERVERS.length) { if (!tried.some(t => t.busy)) break; await new Promise(r => setTimeout(r, 3000)); }
    const a = await ask(url, query, seconds);
    if (a.text) return { text: a.text, server: new URL(url).host, tried };
    tried.push({ server: new URL(url).host, ...a });
    if (navigator.onLine === false) break;
  }
  const e = new Error(navigator.onLine === false ? 'You are offline. The two built-in maps work without internet.'
    : tried.some(t => t.busy) ? 'The public map servers are busy. Try again in a minute.'
      : 'The public map servers did not answer. Check the connection and try again.');
  throw Object.assign(e, { tried });
}
