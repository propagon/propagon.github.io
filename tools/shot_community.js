// Pictures of a community place's top view and 3D view for the report of its pull request
// (.github/workflows/community.yml): node tools/shot_community.js WORK, with the site served on port 8765
// and the place staged by tools/check_community.py stage. Writes WORK/report/view-3d.png and view-top.png.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const work = process.argv[2];
  const entry = JSON.parse(fs.readFileSync(path.join(work, 'entry.json'), 'utf8'));
  const name = 'community/' + entry.name.split('/').pop();
  const out = path.join(work, 'report');
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
  const errs = [];
  page.on('pageerror', e => errs.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  await page.addInitScript(() => { try { localStorage.setItem('atlas-view', '3d'); } catch (e) { /* none */ } });
  await page.goto('http://127.0.0.1:8765/atlas/#' + name, { waitUntil: 'load' });     // the background film never lets the network rest
  await page.waitForSelector('#a-detail:not([hidden])', { timeout: 30000 });
  await page.waitForSelector('#a-prev canvas, #a-prev svg', { timeout: 30000 });
  await page.waitForTimeout(2500);
  await (await page.$('#a-detail')).screenshot({ path: path.join(out, 'view-3d.png') });
  await page.click('.aview button[data-v="top"]');
  await page.waitForTimeout(1200);
  await (await page.$('#a-detail')).screenshot({ path: path.join(out, 'view-top.png') });
  console.log(errs.length ? 'page errors: ' + errs.join(' / ') : 'no page errors');
  await browser.close();
  process.exit(errs.length ? 1 : 0);
})();
