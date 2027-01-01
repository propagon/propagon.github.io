// Checks /satellites/ in headless Chromium: loads it at desktop and phone width, uses its controls, and reports errors and sideways scrolling.
//   python -m http.server 8765        # from the repository root
//   node tools/test_sky_page.js [OUT.json]
// OUT.json gets passes calculated by the page, to compare with propagon.atlas.Sky.fly. SHOTS=dir saves screenshots.
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const browser = await chromium.launch(), errors = [];
  for (const [name, width, height] of [['desktop', 1300, 900], ['phone', 390, 844]]) {
    const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: process.env.SHOTS ? 2 : 1 });
    page.on('console', m => { if (m.type() === 'error' && !/ERR_FAILED/.test(m.text())) errors.push(name + ': ' + m.text()); });
    page.on('pageerror', e => errors.push(name + ': pageerror ' + e.message));
    await page.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
    await page.goto('http://localhost:8765/satellites/');
    await page.waitForSelector('#s-read b');
    await page.waitForSelector('#s-map polygon', { state: 'attached' });
    if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/${name}.png`, fullPage: true });
    const read = () => page.locator('#s-read').innerText();
    const a = await read();
    await page.fill('#s-t', '10'); const b = await read();
    await page.selectOption('#s-place', 'chicago-loop-sky'); await page.waitForFunction(() => document.querySelector('#s-name').textContent.startsWith('Chicago'));
    await page.selectOption('#s-fc', '20'); await page.selectOption('#s-alt', '1200'); await page.fill('#s-top', '90'); const c = await read();
    await page.locator('#s-top-view').click({ position: { x: 60, y: 60 } });
    await page.click('#s-play'); await page.waitForTimeout(500); await page.click('#s-play'); const d = await read();
    await page.locator('#s-map .dot').first().press('Enter'); await page.waitForTimeout(700);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    console.log(name, new Set([a, b, c, d]).size === 4 ? 'controls OK' : 'controls STUCK', wide > 0 ? `scrolls sideways by ${wide} px` : 'fits', '|', await page.textContent('#s-name'), '|', await page.getAttribute('#s-dl', 'href'));
    if (name === 'desktop' && process.argv[2]) {
      const out = await page.evaluate(async () => {
        const r = [];
        for (const [n, h, top, side, fc] of [['havana-sky', 550, 60, 0, '2'], ['chicago-loop-sky', 1200, 90, 45, '20'], ['kano-sky', 550, 25, -90, '20'], ['surabaya-sky', 550, 80, 180, '2']]) {
          const c = PropagonSky.unpack(await (await fetch(`../data/sky/${n}.json`)).json()), p = PropagonSky.pass(c, h, top, side, fc);
          r.push({ place: n, height: h, high: top, side, ...p, see: p.see.map(x => [...x]), extra: p.extra.map(x => [...x]) });
        }
        return r;
      });
      fs.writeFileSync(process.argv[2], JSON.stringify(out));
    }
    await page.close();
  }
  await browser.close();
  console.log(errors.length ? errors.join('\n') : 'no errors');
  process.exit(errors.length ? 1 : 0);
})();
