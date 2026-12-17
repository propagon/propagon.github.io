// Runs the web app (/app/) headless: default ray-tracing run, coverage run, setup download.
// Same Pyodide setup as tools/test_demos.js. Usage: PYODIDE_DIR=... node tools/test_app.js
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const DIST = process.env.PYODIDE_DIR || '/tmp/pyodist/pyodide';
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1300, height: 900 }, deviceScaleFactor: 1, acceptDownloads: true });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('pageerror ' + e.message));
  await page.route('https://cdn.jsdelivr.net/pyodide/v0.29.5/full/**', async route => {
    const f = path.join(DIST, new URL(route.request().url()).pathname.split('/full/')[1]);
    if (!fs.existsSync(f)) return route.abort();
    const ct = f.endsWith('.wasm') ? 'application/wasm' : f.endsWith('.js') || f.endsWith('.mjs') ? 'application/javascript' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream';
    route.fulfill({ body: fs.readFileSync(f), contentType: ct, headers: { 'access-control-allow-origin': '*' } });
  });
  await page.goto('http://localhost:8765/app/');
  const run = async (label) => {
    const t0 = Date.now();
    await page.click('#ap-run');
    await page.waitForFunction(() => !document.querySelector('#ap-run').disabled && document.querySelector('#ap-kpi').innerText.length > 0, null, { timeout: 240000 });
    await page.waitForFunction(() => !document.querySelector('#ap-run').disabled, null, { timeout: 240000 });
    const kpi = await page.$eval('#ap-kpi', e => e.innerText);
    const st = await page.$eval('[data-runtime-status]', e => e.textContent);
    console.log(/Error/.test(st) ? 'FAIL' : 'OK', label, ((Date.now() - t0) / 1000).toFixed(1) + 's', kpi.replace(/\n/g, ' | ').slice(0, 200), /Error/.test(st) ? st : '');
  };
  await run('raytrace');
  const rows = await page.$$eval('#ap-table tr', r => r.length);
  console.log('link rows', rows - 1);
  // add a receiver by clicking the map, then download the results zip
  const svgEl = await page.$('#ap-map-view svg');
  await svgEl.scrollIntoViewIfNeeded();
  await page.evaluate(() => window.scrollBy(0, -200));
  const box = await svgEl.boundingBox();
  await page.mouse.click(box.x + box.width * 0.62, box.y + box.height * 0.55);
  console.log('receivers after click', await page.$$eval('#ap-map-view circle', c => c.length - 1));
  const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#ap-dl-res')]);
  console.log('download', dl.suggestedFilename(), fs.statSync(await dl.path()).size, 'bytes');
  const [ds] = await Promise.all([page.waitForEvent('download'), page.click('#ap-dl-setup')]);
  console.log('setup', ds.suggestedFilename(), fs.readFileSync(await ds.path(), 'utf8').split('\n').length, 'lines');
  if (process.env.SHOT) { const el = await page.$('#app'); await el.screenshot({ path: process.env.SHOT + '-raytrace.png' }); }
  await page.selectOption('#ap-model', 'coverage');
  await run('coverage');
  if (process.env.SHOT) { const el = await page.$('#app'); await el.screenshot({ path: process.env.SHOT + '-coverage.png' }); }
  await page.selectOption('#ap-model', 'tcsl');
  await run('tcsl');
  await page.selectOption('#ap-model', '3gpp');
  await run('3gpp');
  console.log('errors:', errors.slice(0, 10));
  await browser.close();
})();
