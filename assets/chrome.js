/* Top bar: marks the current page or section in the desktop links and, on phones,
   shows it as a label in the middle of the bar. Swipe the bar left or right to move
   to the next or previous section; the label follows the page as you scroll. */
(() => {
  const header = document.querySelector('header.site');
  if (!header) return;
  const base = header.dataset.base || '';
  const page = header.dataset.page || 'home';
  const onHome = page === 'home';

  // Site sections in swipe order. Hash links live on the home page.
  const items = [
    { k: 'home', label: 'Home', href: '#top' },
    { k: 'tech', label: 'Technology', href: '#thz' },
    { k: 'progress', label: 'Progress', href: '#progress' },
    { k: 'next', label: 'Roadmap', href: '#next' },
    { k: 'demos', label: 'Demos', href: 'demos/' },
    { k: 'docs', label: 'Docs', href: 'docs/' },
    { k: 'pubs', label: 'Publications', href: '#cite' },
  ];
  const url = it => it.href.startsWith('#') ? (onHome ? it.href : base + (it.k === 'home' ? '' : it.href)) : base + it.href;
  // Extra labels for places that are not swipe stops.
  const extra = { join: { label: 'Get started', at: 'pubs' }, parity: { label: 'Parity', at: 'progress' }, app: { label: 'Web app', at: 'demos' }, link: { label: 'Propagon Link', at: 'demos' } };

  extra.system = { label: 'Propagon System', at: 'next' };
  extra.forum = { label: 'Forum', at: 'docs' };   // the forum page (/forum/)   // the Propagon System page (/system/)
  extra.atlas = { label: 'Scenario library', at: 'docs' };   // the scenario library page (/atlas/)
  const links = [...header.querySelectorAll('.links a[data-nav]')];
  const btn = header.querySelector('.here-btn');
  const title = header.querySelector('.here-t');
  const lbl = header.querySelector('.here-l');
  const sub = header.querySelector('.here-s');
  const dots = header.querySelector('.here-dots');
  const menu = header.querySelector('.here-menu');

  if (dots) dots.innerHTML = items.map(() => '<i></i>').join('');
  if (menu) menu.innerHTML = items.map(it => `<a href="${url(it)}" data-nav="${it.k}">${it.label}</a>`).join('');

  let cur = null, curSub = null;
  const set = (k, s = '') => {
    if (k === cur && s === curSub) return;
    cur = k; curSub = s;
    const ex = extra[k];
    const navKey = ex ? ex.at : k;
    for (const a of links) a.toggleAttribute('aria-current', a.dataset.nav === navKey);
    if (links.some(a => a.dataset.nav === navKey)) links.find(a => a.dataset.nav === navKey).setAttribute('aria-current', onHome ? 'location' : 'page');
    if (menu) for (const a of menu.children) a.toggleAttribute('aria-current', a.dataset.nav === navKey);
    if (lbl) lbl.textContent = ex ? ex.label : (items.find(i => i.k === k) || items[0]).label;
    if (sub) sub.textContent = s;
    if (dots) [...dots.children].forEach((d, i) => d.classList.toggle('on', items[i].k === navKey));
    if (btn) btn.setAttribute('aria-label', `Current section: ${lbl.textContent}${s ? ', ' + s : ''}. Open section menu`);
  };
  const index = () => {
    const k = extra[cur] ? extra[cur].at : cur;
    return Math.max(0, items.findIndex(i => i.k === k));
  };

  // Scroll spy
  const homeSecs = onHome ? [...document.querySelectorAll('main [data-nav]')] : [];
  const subSecs = onHome ? [] : [...document.querySelectorAll('main section.demo[id], main .doc h2[id]')];
  let hold = 0;
  const spy = () => {
    header.classList.toggle('solid', scrollY > 8);
    if (Date.now() < hold) return;
    const probe = innerHeight * 0.35;
    if (onHome) {
      let k = 'home';
      for (const s of homeSecs) if (s.getBoundingClientRect().top <= probe) k = s.dataset.nav;
      if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4 && homeSecs.length) k = homeSecs[homeSecs.length - 1].dataset.nav;
      set(k);
    } else {
      let s = '';
      for (const el of subSecs) if (el.getBoundingClientRect().top <= probe) {
        const h = el.matches('h2') ? el : el.querySelector('h2');
        s = h ? h.textContent.trim() : '';
      }
      set(page, s);
    }
  };
  let raf = 0;
  addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; spy(); }); }, { passive: true });
  addEventListener('resize', spy);
  spy();

  // Swipe to change section
  const animate = (dir, done) => {
    if (!title || matchMedia('(prefers-reduced-motion: reduce)').matches) return done();
    title.classList.add(dir > 0 ? 'out-l' : 'out-r');
    setTimeout(() => {
      done();
      title.classList.remove('out-l', 'out-r');
      title.classList.add(dir > 0 ? 'in-l' : 'in-r');
      void title.offsetWidth;
      title.classList.remove('in-l', 'in-r');
    }, 180);
  };
  const go = dir => {
    const i = index() + dir;
    if (i < 0 || i >= items.length) {
      if (title) { title.animate?.([{ transform: 'translateX(0)' }, { transform: `translateX(${-dir * 10}px)` }, { transform: 'translateX(0)' }], 220); }
      return;
    }
    const it = items[i];
    const target = url(it);
    animate(dir, () => {
      if (onHome && it.href.startsWith('#')) {
        set(it.k);
        // Keep the new label while the smooth scroll runs
        hold = Date.now() + 2500;
        addEventListener('scrollend', () => { hold = 0; spy(); }, { once: true });
        const el = it.k === 'home' ? document.body : document.querySelector(it.href);
        if (it.k === 'home') scrollTo({ top: 0, behavior: 'smooth' });
        else if (el) el.scrollIntoView({ behavior: 'smooth' });
        history.replaceState(null, '', it.href);
      } else {
        set(it.k);
        location.href = target;
      }
    });
  };
  const bar = header.querySelector('nav');
  let x0 = null, y0 = 0, t0 = 0, swiped = false;
  bar.addEventListener('touchstart', e => { const t = e.touches[0]; x0 = t.clientX; y0 = t.clientY; t0 = Date.now(); swiped = false; }, { passive: true });
  bar.addEventListener('touchend', e => {
    if (x0 === null) return;
    const t = e.changedTouches[0], dx = t.clientX - x0, dy = t.clientY - y0;
    x0 = null;
    if (Math.abs(dx) > 40 && Math.abs(dx) > 1.5 * Math.abs(dy) && Date.now() - t0 < 800) {
      swiped = true;
      go(dx < 0 ? 1 : -1);
    }
  }, { passive: true });
  // A swipe that ends on a link should not also follow it
  bar.addEventListener('click', e => { if (swiped) { e.preventDefault(); swiped = false; } }, true);

  // Tap the label to open the section list
  if (btn && menu) {
    const close = () => { menu.hidden = true; btn.setAttribute('aria-expanded', 'false'); };
    btn.addEventListener('click', () => {
      const open = menu.hidden;
      menu.hidden = !open;
      btn.setAttribute('aria-expanded', String(open));
    });
    menu.addEventListener('click', e => { if (e.target.closest('a')) close(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
    document.addEventListener('click', e => { if (!header.contains(e.target)) close(); });
  }

  // Keyboard: arrow keys on the label move between sections
  if (btn) btn.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight') { e.preventDefault(); go(1); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); go(-1); }
  });
})();

// Site search (assets/search.js): a Search button in this bar, / or Ctrl+K to open.
(() => {
  const header = document.querySelector('header.site');
  if (!header || document.querySelector('script[data-site-search]')) return;
  const s = document.createElement('script');
  s.src = (header.dataset.base || '') + 'assets/search.js?v=2';
  s.dataset.siteSearch = '';
  document.head.appendChild(s);
})();

// Code colors like a code editor (assets/highlight.js) for every code block.
(() => {
  if (document.querySelector('script[data-site-hl]') || !document.querySelector('pre')) return;
  const header = document.querySelector('header.site');
  const s = document.createElement('script');
  s.src = ((header && header.dataset.base) || '') + 'assets/highlight.js?v=1';
  s.dataset.siteHl = '';
  document.head.appendChild(s);
})();

/* Old anchors that moved: an element with data-redirects='{"anchor": "new/url/"}' sends #anchor to its new page. */
(() => {
  const h = decodeURIComponent(location.hash.slice(1));
  if (!h) return;
  for (const el of document.querySelectorAll('[data-redirects]')) {
    try { const m = JSON.parse(el.dataset.redirects); if (m[h]) { location.replace(m[h]); return; } } catch { /* ignore */ }
  }
})();
