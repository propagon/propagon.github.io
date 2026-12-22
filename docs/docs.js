/* Docs pages: copy buttons, tabs, mobile menu, "on this page" highlight, the filter above the sidebar. */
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
      heads.forEach((h, i) => { if (h.getBoundingClientRect().top < 170) k = i; });
      tocLinks.forEach((a, i) => a.classList.toggle('on', i === k));
    };
    addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(spy); }, { passive: true });
    spy();
  }

  // Filter: the box above the sidebar narrows this section's menu; Enter opens the first match
  const input = main.querySelector('.dsearch input');
  if (!input) return;
  const none = side.querySelector('.dnone');
  const groups = [...side.querySelectorAll('.dgroup')];
  const wasOpen = new Map(groups.map(g => [g, g.open]));
  let first = null;
  const filter = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    first = null;
    for (const g of groups) {
      const title = (g.querySelector('summary, p')?.textContent || '').toLowerCase();
      let any = false, topic = null;
      for (const el of g.children) {
        if (el.matches('.dtopic')) { topic = el; el.hidden = words.length > 0; continue; }
        if (!el.matches('a')) continue;
        const text = `${el.textContent} ${topic ? topic.textContent : ''} ${title}`.toLowerCase();
        const hit = words.every(w => text.includes(w));
        el.hidden = !hit;
        if (hit) { any = true; if (topic) topic.hidden = false; if (words.length) first ||= el; }
      }
      g.hidden = !any;
      if (g.matches('details')) g.open = words.length ? any : wasOpen.get(g);
    }
    none.hidden = !words.length || !!first;
  };
  input.addEventListener('input', filter);
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && first) location.href = first.href;
    if (e.key === 'Escape' && input.value) { e.stopPropagation(); input.value = ''; filter(); }
  });
  none.querySelector('button').addEventListener('click', () => { if (window.propagonSearch) window.propagonSearch(input.value); });
})();
