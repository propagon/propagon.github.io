// Checks the site search (assets/search.js) in headless Chromium.
//   python -m http.server 8765        # from the repository root
//   node tools/test_search.js [query ...]
// Prints the topics and other results for each query, then any console errors.
// SHOTS=dir also saves a screenshot per query.
const { chromium } = require('playwright');
const QUERIES = process.argv.slice(2).length ? process.argv.slice(2)
  : ['cdl', 'ttl', 'tdl', 'ris surface', 'ris surface assicated', 'how is the cdl channel generated syntax tutorial',
     'ray tracing', 'satelite', 'handover', 'ldpc', 'otfs', 'near field', 'install', 'tutorial', 'uma path loss', 'reconfigurable intelligent surface'];
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('pageerror ' + e.message));
  await page.route(/fonts\.(googleapis|gstatic)\.com|cdn\.jsdelivr\.net/, r => r.abort());
  for (const p of ['', 'demos/', 'link/', 'system/', 'docs/', 'docs/ris/', 'parity/', 'app/']) {
    await page.goto('http://localhost:8765/' + p);
    const ok = await page.waitForSelector('header.site .sbtn', { timeout: 5000 }).then(() => true).catch(() => false);
    console.log(ok ? 'button OK' : 'button MISSING', '/' + p);
  }
  await page.goto('http://localhost:8765/');
  await page.waitForSelector('header.site .sbtn');
  for (const q of QUERIES) {
    await page.keyboard.press('Escape');
    await page.click('header.site .sbtn');
    await page.fill('.sov input', q);
    await page.waitForFunction(() => !document.querySelector('.sbody').textContent.includes('Loading'));
    await page.waitForTimeout(150);
    const r = await page.evaluate(() => ({
      fix: document.querySelector('.sfix')?.textContent || '',
      topics: [...document.querySelectorAll('.scard')].map(c => c.querySelector('.st').textContent + (c.classList.contains('open') ? ' [open]' : '')),
      rest: [...document.querySelectorAll('.srow b')].slice(0, 5).map(b => b.textContent),
      links: [...(document.querySelector('.scard')?.querySelectorAll('.sl') || [])].map(a => a.textContent),
    }));
    console.log(`\n"${q}" ${r.fix}\n  topics: ${r.topics.join(' | ')}\n  links:  ${r.links.join(' | ')}\n  other:  ${r.rest.join(' | ')}`);
    if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/${q.replace(/\W+/g, '_')}.png` });
  }
  console.log('\nerrors:', errors.filter(e => !/net::ERR_FAILED|ERR_BLOCKED/.test(e)).slice(0, 10));
  await browser.close();
})();
