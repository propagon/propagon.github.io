/* Top bar: drop-down menus (assets/menu.json, written by tools/build_menu.py from docs/menu.json),
   and the mark on the current page or section. On phones the bar shows where you are: tap it
   for the menus, swipe it left or right to move to the next or previous section. */
(() => {
  const header = document.querySelector('header.site');
  if (!header) return;
  const base = header.dataset.base || '';
  const page = header.dataset.page || 'home';
  const onHome = page === 'home';

  // Site sections in swipe order. Hash links live on the home page.
  const items = [
    { k: 'home', label: 'Home', href: '#top' },
    { k: 'overview', label: 'Overview', href: 'overview/' },
    { k: 'tech', label: 'Technology', href: '#thz' },
    { k: 'docs', label: 'Docs', href: 'docs/' },
    { k: 'api', label: 'API', href: 'docs/api/' },
    { k: 'atlas', label: 'Atlas', href: 'atlas/' },
    { k: 'demos', label: 'Demos', href: 'demos/' },
    { k: 'releases', label: 'Releases', href: 'releases/' },
  ];
  const url = it => it.href.startsWith('#') ? (onHome ? it.href : base + (it.k === 'home' ? '' : it.href)) : base + it.href;
  // Other places: their label and the swipe stop they sit at.
  const extra = {
    parity: { label: 'Parity', at: 'releases' }, models: { label: 'Model hub', at: 'demos' },
    app: { label: 'Web app', at: 'demos' }, link: { label: 'Propagon Link', at: 'demos' }, system: { label: 'Propagon System', at: 'demos' },
    stack: { label: 'Network stack', at: 'demos' }, twin: { label: 'Live twin', at: 'demos' },
    privacy: { label: 'Privacy', at: 'releases' },
    satellites: { label: 'Satellites', at: 'atlas' },
    worlds: { label: 'Mars and the Moon', at: 'atlas' },
    underground: { label: 'Underground', at: 'atlas' },
    sea: { label: 'The sea', at: 'atlas' },
    forum: { label: 'Forum', at: 'releases' }, atlasdocs: { label: 'Atlas docs', at: 'atlas' },
  };
  // The top-bar menu of a page: its own name or its swipe stop, except for these.
  const menuOf = { tech: 'project', parity: 'project', forum: 'project' };
  const menuKey = k => menuOf[k] || (extra[k] ? extra[k].at : k);
  const links = [...header.querySelectorAll('.links a[data-nav]')];
  const btn = header.querySelector('.here-btn');
  const title = header.querySelector('.here-t');
  const lbl = header.querySelector('.here-l');
  const sub = header.querySelector('.here-s');
  const dots = header.querySelector('.here-dots');
  const menu = header.querySelector('.here-menu');

  if (dots) dots.innerHTML = items.map(() => '<i></i>').join('');
  const markMenu = key => {
    for (const a of links) if (a.dataset.nav === key) a.setAttribute('aria-current', onHome ? 'location' : 'page'); else a.removeAttribute('aria-current');
    if (menu) for (const d of menu.querySelectorAll('[data-nav]')) d.toggleAttribute('data-cur', d.dataset.nav === key);
  };
  let cur = null, curSub = null;
  const set = (k, s = '') => {
    if (k === cur && s === curSub) return;
    cur = k; curSub = s;
    const ex = extra[k];
    const navKey = ex ? ex.at : k;
    markMenu(menuKey(k));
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
  const subSecs = onHome ? [] : [...document.querySelectorAll('main section.demo[id], main .doc h2[id], main [data-sec]')];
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
        s = el.dataset.sec || (h ? h.textContent.trim() : '');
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

  // Tap the label to open the menus
  if (btn && menu) {
    const close = () => { menu.hidden = true; btn.setAttribute('aria-expanded', 'false'); };
    btn.addEventListener('click', () => {
      const open = menu.hidden;
      menu.hidden = !open;
      btn.setAttribute('aria-expanded', String(open));
    });
    menu.addEventListener('click', e => { if (e.target.closest('a')) close(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && !menu.hidden) { close(); btn.focus(); } });
    document.addEventListener('click', e => { if (!header.contains(e.target)) close(); });
  }

  // Accounts and saved experiments (Propagon Cloud): a server of its own, next to this website
  const CLOUD = 'https://propagon-cloud.onrender.com/';
  const signIn = document.createElement('a');
  signIn.className = 'signin';
  signIn.href = CLOUD;
  signIn.title = 'Your own page: run experiments and keep the results';
  signIn.textContent = 'Sign in';
  const start = header.querySelector('nav > .btn');
  if (start) start.before(signIn); else bar.append(signIn);

  // Drop-down menus
  const esc = t => t.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const to = h => h.startsWith('http') ? h : onHome && h.startsWith('#') ? h : base + h;
  const item = l => `<a href="${esc(to(l.href))}"${l.more ? ' class="more"' : ''}>${l.code ? `<code>${esc(l.label)}</code>` : esc(l.label)}${l.href.startsWith('http') ? ' ↗' : ''}${l.note ? `<small>${esc(l.note)}</small>` : ''}</a>`;
  const build = data => {
    if (menu) {
      const now = menuKey(cur);
      menu.innerHTML = `<a class="mhome" href="${onHome ? '#top' : base}">Home</a><a class="mhome" href="${CLOUD}">Sign in</a>` + data.map(m => !m.columns.length ? `<a class="mhome" data-nav="${m.key}"${m.key === now ? ' data-cur' : ''} href="${esc(to(m.href))}">${esc(m.label)}</a>` :
        `<details name="site-menu" data-nav="${m.key}"${m.key === now ? ' data-cur' : ''}><summary>${esc(m.label)}</summary>${m.home ? `<a class="mall" href="${esc(to(m.href))}">${esc(m.home)}</a>` : ''}` +
        m.columns.map(c => `<p>${esc(c.title)}</p><div>${c.links.map(item).join('')}</div>`).join('') +
        (m.row ? `<p>More</p><div>${m.row.map(item).join('')}</div>` : '') + '</details>').join('');
    }
    let open = null, timer = 0, pinned = false;
    const close = () => {
      clearTimeout(timer);
      if (open) { open.panel.hidden = true; open.link.setAttribute('aria-expanded', 'false'); }
      open = null; pinned = false;
      header.classList.remove('menu-open');
    };
    const show = d => {
      clearTimeout(timer);
      if (open === d) return;
      close();
      open = d;
      d.panel.hidden = false;
      d.link.setAttribute('aria-expanded', 'true');
      header.classList.add('menu-open');
    };
    const later = (f, ms) => { clearTimeout(timer); timer = setTimeout(f, ms); };
    data.forEach(m => {
      const link = links.find(a => a.dataset.nav === m.key);
      if (!link || !m.columns.length) return;
      const panel = document.createElement('div');
      panel.className = 'mega';
      panel.id = 'menu-' + m.key;
      panel.hidden = true;
      panel.innerHTML = '<div class="mega-in">' +
        (m.home ? `<a class="mega-home" href="${esc(to(m.href))}">${esc(m.home)}</a>` : '') +
        `<div class="mega-cols">${m.columns.map(c => `<div${c.wide ? ' class="wide"' : ''}><p>${esc(c.title)}</p>${c.links.map(item).join('')}</div>`).join('')}</div>` +
        (m.row ? `<div class="mega-row">${m.row.map(item).join('')}</div>` : '') + '</div>';
      link.after(panel);                                 // next in tab order
      const d = { link, panel };
      link.classList.add('has-menu');
      link.setAttribute('role', 'button');
      link.setAttribute('aria-expanded', 'false');
      link.setAttribute('aria-controls', panel.id);
      const mouse = e => e.pointerType === 'mouse';
      link.addEventListener('pointerenter', e => { if (mouse(e)) later(() => show(d), open ? 120 : 60); });
      link.addEventListener('pointerleave', e => { if (mouse(e) && !pinned) later(close, 250); });
      panel.addEventListener('pointerenter', e => { if (mouse(e)) clearTimeout(timer); });
      panel.addEventListener('pointerleave', e => { if (mouse(e) && !pinned) later(close, 250); });
      link.addEventListener('click', e => {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return; // open the page itself in a new tab
        e.preventDefault();
        if (open === d && pinned) close(); else { show(d); pinned = true; }
      });
      link.addEventListener('keydown', e => {
        if (e.key === ' ') { e.preventDefault(); link.click(); }
        if (e.key === 'ArrowDown') { e.preventDefault(); show(d); pinned = true; panel.querySelector('a').focus(); }
      });
      panel.addEventListener('click', e => { if (e.target.closest('a')) close(); });
    });
    addEventListener('keydown', e => { if (e.key === 'Escape' && open) { const l = open.link; close(); l.focus(); } });
    document.addEventListener('click', e => { if (open && !header.contains(e.target)) close(); });
    header.addEventListener('focusin', e => { if (open && !open.panel.contains(e.target) && e.target !== open.link) close(); });
  };
  // Browsers may keep a file for ten minutes. "no-cache" makes them ask for a newer one first, so a new menu shows at once.
  fetch(base + 'assets/menu.json', { cache: 'no-cache' }).then(r => r.json()).then(build)
    .catch(e => console.error('no drop-down menus:', e));      // the links in the bar work without them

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
  s.src = (header.dataset.base || '') + 'assets/search.js?v=0e237604';
  s.dataset.siteSearch = '';
  document.head.appendChild(s);
})();

// Code colors like a code editor (assets/highlight.js) for every code block.
(() => {
  if (document.querySelector('script[data-site-hl]') || !document.querySelector('pre')) return;
  const header = document.querySelector('header.site');
  const s = document.createElement('script');
  s.src = ((header && header.dataset.base) || '') + 'assets/highlight.js?v=a5bcc9c6';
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

/* Long demo pages: a list of all demos at the top, from each demo's data-name or its small label. */
(() => {
  const demos = [...document.querySelectorAll('main section.demo[id]')].filter(d => d.querySelector('.controls, button'));
  if (demos.length < 6) return;
  const nav = document.createElement('nav');
  nav.className = 'demo-index';
  nav.setAttribute('aria-label', 'Demos on this page');
  const p = document.createElement('p');
  p.textContent = `${demos.length} demos on this page`;
  const list = document.createElement('div');
  for (const d of demos) {
    // "Link 2.0 · Module 2 · Beam management · Link 1.2" -> "Beam management"
    const cap = (d.querySelector('.cap')?.textContent || '').split(' · ').map(t => t.trim())
      .filter(t => !/^(module|release|quadriga parity|matching|roadmap)\b|^(link |system |v)?\d[\d.]*( to v[\d.]+)?$/i.test(t));
    const a = document.createElement('a');
    a.href = '#' + d.id;
    const name = (cap[0] || '').replace(/, (v[\d.]+|TR .*)$/, '');
    a.textContent = d.dataset.name || (name ? name[0].toUpperCase() + name.slice(1) : d.querySelector('h2').textContent);
    a.title = d.querySelector('h2').textContent;
    list.appendChild(a);
  }
  nav.append(p, list);
  const first = document.querySelector('main .status-line');
  if (first) first.after(nav); else demos[0].before(nav);
})();
