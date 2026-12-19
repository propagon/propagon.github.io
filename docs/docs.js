/* Docs pages: copy buttons, tabs, mobile menu, "on this page" highlight and search. */
(() => {
  const main = document.querySelector('main.dpage');
  if (!main) return;
  const base = main.dataset.docsBase || '';           // path from this page to docs/

  // Copy buttons on code blocks (not on example output)
  for (const pre of document.querySelectorAll('.doc pre:not(.out)')) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'copy'; b.textContent = 'Copy';
    b.setAttribute('aria-label', 'Copy code');
    b.addEventListener('click', async () => {
      const text = pre.querySelector('code')?.innerText ?? pre.innerText;
      try { await navigator.clipboard.writeText(text.replace(/\n$/, '')); b.textContent = 'Copied'; }
      catch { b.textContent = 'Press Ctrl+C'; const r = document.createRange(); r.selectNodeContents(pre); getSelection().removeAllRanges(); getSelection().addRange(r); }
      setTimeout(() => { b.textContent = 'Copy'; }, 1600);
    });
    pre.appendChild(b);
  }

  // Tabs. Tabs of the same group switch together and the choice is remembered.
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch { return null; } };
  const isWin = /Win/i.test(navigator.userAgentData?.platform || navigator.platform || '');
  const tabsets = [...document.querySelectorAll('.tabs')];
  const select = (set, key) => {
    const list = set.querySelector(':scope > .tablist');
    const panels = [...set.querySelectorAll(':scope > .tabpanel')];
    if (!panels.some(p => p.dataset.tab === key)) return;
    for (const btn of list.children) btn.setAttribute('aria-selected', String(btn.dataset.tab === key));
    for (const btn of list.children) btn.tabIndex = btn.dataset.tab === key ? 0 : -1;
    for (const p of panels) p.hidden = p.dataset.tab !== key;
  };
  const selectGroup = (group, key) => { for (const s of tabsets) if (s.dataset.group === group) select(s, key); };
  tabsets.forEach((set, n) => {
    const list = set.querySelector(':scope > .tablist');
    const panels = [...set.querySelectorAll(':scope > .tabpanel')];
    [...list.children].forEach(btn => {
      const p = panels.find(x => x.dataset.tab === btn.dataset.tab);
      const id = `tab-${n}-${btn.dataset.tab}`;
      btn.id = id; if (p) { p.id = id + '-p'; p.setAttribute('role', 'tabpanel'); p.setAttribute('aria-labelledby', id); btn.setAttribute('aria-controls', p.id); }
      btn.addEventListener('click', () => { const g = set.dataset.group; if (g) { selectGroup(g, btn.dataset.tab); store('pg-tab-' + g, btn.dataset.tab); } else select(set, btn.dataset.tab); });
      btn.addEventListener('keydown', e => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        const bs = [...list.children]; const i = bs.indexOf(btn) + (e.key === 'ArrowRight' ? 1 : -1);
        const nb = bs[(i + bs.length) % bs.length]; nb.focus(); nb.click();
      });
    });
    const g = set.dataset.group;
    const saved = g && store('pg-tab-' + g);
    const def = saved || (g === 'os' && isWin ? 'win' : list.children[0].dataset.tab);
    select(set, def);
    if (!panels.some(p => !p.hidden)) select(set, list.children[0].dataset.tab);
  });

  // Mobile docs menu
  const mbtn = main.querySelector('.dmenu-btn');
  const side = main.querySelector('.dside');
  const setMenu = open => { main.classList.toggle('menu-open', open); mbtn?.setAttribute('aria-expanded', String(open)); document.documentElement.style.overflow = open ? 'hidden' : ''; };
  mbtn?.addEventListener('click', () => setMenu(!main.classList.contains('menu-open')));
  side?.addEventListener('click', e => { if (e.target.closest('a')) setMenu(false); });
  addEventListener('keydown', e => { if (e.key === 'Escape' && main.classList.contains('menu-open')) { setMenu(false); mbtn?.focus(); } });
  // Keep the current page visible in a long sidebar
  const curLink = side?.querySelector('[aria-current]');
  if (curLink && side.scrollHeight > side.clientHeight) side.scrollTop = Math.max(0, curLink.offsetTop - side.clientHeight / 2);

  // "On this page" highlight
  const tocLinks = [...document.querySelectorAll('.dtoc a')];
  const heads = tocLinks.map(a => document.getElementById(a.getAttribute('href').slice(1))).filter(Boolean);
  if (heads.length) {
    let raf = 0;
    const spy = () => {
      raf = 0; let k = 0;
      heads.forEach((h, i) => { if (h.getBoundingClientRect().top < 140) k = i; });
      tocLinks.forEach((a, i) => a.classList.toggle('on', i === k));
    };
    addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(spy); }, { passive: true });
    spy();
  }

  // Search
  const input = main.querySelector('.dsearch input');
  const box = main.querySelector('.dresults');
  if (!input || !box) return;
  let idx = null, loading = null, hits = [], sel = -1;
  const load = () => loading || (loading = fetch(base + 'search.json').then(r => r.json()).then(j => { idx = j.map(p => ({ ...p, lt: p.t.toLowerCase(), lx: p.x.toLowerCase(), lc: p.c.toLowerCase(), lh: p.h.map(h => h[1].toLowerCase()) })); }).catch(() => { idx = []; }));
  const esc = s => s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const snippet = (p, words) => {
    const i = Math.max(0, [...words.map(w => p.lx.indexOf(w)).filter(i => i >= 0), 0][0]);
    let s = p.x.slice(Math.max(0, i - 50), i + 110);
    s = esc((i > 50 ? '… ' : '') + s + ' …');
    for (const w of words) s = s.replace(new RegExp('(' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'), '<mark>$1</mark>');
    return s;
  };
  const run = () => {
    const q = input.value.trim().toLowerCase();
    if (!q) { box.hidden = true; return; }
    if (!idx) { load().then(run); return; }
    const words = q.split(/\s+/).filter(Boolean);
    const roots = words.map(w => w.length > 4 ? w.replace(/(ing|ers|er|es|ed|s)$/, '') : w);
    hits = [];
    for (const p of idx) {
      let score = 0, matched = 0, anchor = '';
      if (p.lt.includes(q)) score += 40;
      else if (p.lh.some(h => h.includes(q))) score += 20;
      if (words.length > 1) { const n = p.lx.split(q).length - 1; if (n) score += 8 * Math.log2(1 + n); }
      let best = -1, bestN = 0;
      p.lh.forEach((h, i) => { const n = roots.filter(w => h.includes(w)).length; if (n > bestN) { bestN = n; best = i; } });
      if (best >= 0) anchor = p.h[best];
      roots.forEach(w => {
        let s = 0;
        if (p.lt.includes(w)) s += 20;
        const hi = p.lh.findIndex(h => h.includes(w));
        if (hi >= 0) s += 8;
        const n = p.lx.split(w).length - 1 + p.lc.split(w).length - 1;
        if (n) s += 3 * Math.log2(1 + n);
        if (s) matched++;
        score += s;
      });
      if (matched === roots.length || (roots.length > 2 && matched >= roots.length - 1)) hits.push({ p, score: score * matched / roots.length, anchor });
    }
    hits.sort((a, b) => b.score - a.score);
    hits = hits.slice(0, 8); sel = hits.length ? 0 : -1;
    box.innerHTML = hits.length ? hits.map((h, i) => `<a href="${base}${h.p.u}${h.anchor ? '#' + h.anchor[0] : ''}" class="${i === sel ? 'on' : ''}" role="option"><b>${esc(h.p.t)}${h.anchor ? ' · ' + esc(h.anchor[1]) : ''}</b><small>${snippet(h.p, roots)}</small></a>`).join('')
      : '<div class="none">No pages match. Try another word, or browse the menu.</div>';
    box.hidden = false;
  };
  const mark = () => [...box.querySelectorAll('a')].forEach((a, i) => a.classList.toggle('on', i === sel));
  input.addEventListener('focus', load, { once: true });
  input.addEventListener('input', run);
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { if (!hits.length) return; e.preventDefault(); sel = (sel + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % hits.length; mark(); }
    else if (e.key === 'Enter') { const a = box.querySelectorAll('a')[sel]; if (a) location.href = a.href; }
    else if (e.key === 'Escape') { box.hidden = true; input.blur(); }
  });
  document.addEventListener('click', e => { if (!e.target.closest('.dsearch')) box.hidden = true; });
  addEventListener('keydown', e => {
    if (e.key === '/' && !e.target.closest('input, textarea, [contenteditable]')) {
      e.preventDefault();
      if (getComputedStyle(side).display === 'none') setMenu(true);
      input.focus();
    }
  });
})();
