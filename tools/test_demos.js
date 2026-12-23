// Runs every demo on /demos/ in headless Chromium with the real Pyodide runtime.
//
// The page loads Pyodide from cdn.jsdelivr.net; this script serves those files from a
// local copy instead, so it also works where the CDN is unreachable:
//   curl -L https://github.com/pyodide/pyodide/releases/download/0.29.5/pyodide-0.29.5.tar.bz2 \
//     | tar xjf - -C /tmp/pyodist --wildcards 'pyodide/numpy-*' 'pyodide/pyodide.*' \
//       'pyodide/python_stdlib.zip' 'pyodide/pyodide-lock.json' 'pyodide/package.json'
//   python -m http.server 8765        # from the repository root
//   PYODIDE_DIR=/tmp/pyodist/pyodide node tools/test_demos.js [button ids...]
//   PAGE=link node tools/test_demos.js        # the Propagon Link demos at /link/
// Without a local copy the page gets Pyodide from the CDN, as a visitor does; the workflow
// .github/workflows/demos.yml runs the new demos of a pull request that way.
// Prints OK/FAIL, the run time and the KPIs of each demo, then any console errors. Exit code 1 when one failed.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const DIST = process.env.PYODIDE_DIR || '/tmp/pyodist/pyodide';
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1300, height: 900 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('pageerror ' + e.message));
  if (fs.existsSync(DIST)) await page.route('https://cdn.jsdelivr.net/pyodide/v0.29.5/full/**', async route => {
    const f = path.join(DIST, new URL(route.request().url()).pathname.split('/full/')[1]);
    if (!fs.existsSync(f)) { console.log('missing', f); return route.abort(); }
    const ct = f.endsWith('.wasm') ? 'application/wasm' : f.endsWith('.js') || f.endsWith('.mjs') ? 'application/javascript' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream';
    route.fulfill({ body: fs.readFileSync(f), contentType: ct, headers: { 'access-control-allow-origin': '*' } });
  });
  // REFUSE=20: the web server turns down every 20th file of the package once, as GitHub Pages does now and then
  const refused = new Set();
  let asked = 0;
  if (process.env.REFUSE) await page.route('**/py/**', route => {
    const url = route.request().url();
    if (refused.has(url) || ++asked % process.env.REFUSE) return route.continue();
    refused.add(url);
    return route.fulfill({ status: 503, contentType: 'text/html', body: '<html>unavailable</html>' });
  });
  await page.goto('http://localhost:8765/' + (process.env.PAGE || 'demos') + '/');
  const ids = process.argv.slice(2).length ? process.argv.slice(2) : await page.$$eval('button[id$="-run"]', bs => bs.map(b => b.id));
  for (const arg of ids) {
    // "button@select=value" sets a control first, e.g. ai-run@ai-use=beam
    const [id, set] = arg.split('@');
    const pre = id.split('-')[0];
    if (set) {
      const [sel, val] = set.split('=');
      await page.selectOption('#' + sel, val);
      await page.$$eval('[id^="' + pre + '-c"]', els => els.forEach(e => { e.innerHTML = ''; }));
    }
    const t0 = Date.now();
    await page.click('#' + id);
    try {
      await page.waitForFunction(p => { const c = document.querySelector('#' + p + '-c1') || document.querySelector('[id^="' + p + '-c"]'); return c && c.querySelector('svg, canvas, .phz'); }, pre, { timeout: 240000 });
      const kpi = await page.$eval('#' + pre + '-kpi', e => e.innerText).catch(() => '');
      console.log('OK', arg, ((Date.now() - t0) / 1000).toFixed(1) + 's', kpi.replace(/\n/g, ' | ').slice(0, 300));
    } catch (e) { console.log('FAIL', arg, e.message.split('\n')[0]); process.exitCode = 1; }
    const st = await page.$eval('[data-runtime-status]', e => e.textContent);
    if (/error|Error/.test(st)) console.log('status:', st);
  }
  if (process.env.SHOT) { const el = await page.$('#' + process.env.SHOT); await el.screenshot({ path: process.env.SHOT + '.png' }); }
  console.log('errors:', errors.slice(0, 10));
  await browser.close();
})();
