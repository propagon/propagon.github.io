/* Site search: a Search button in the top bar of every page (loaded by chrome.js).
   Press / or Ctrl+K (Cmd+K) anywhere to open it. The index is assets/search.json, built by
   tools/build_search.py from the docs, the Link and System guides, the demos, the Colab
   notebooks and the example scripts. A topic answers four questions: what Propagon does,
   how it generates the channel or link, the syntax, and where to try it (tutorial, demo,
   example). Typos are corrected against the topic words ("ttl" finds TDL).
   Open with a query from a link: any page URL with ?search=cdl */
(() => {
  const header = document.querySelector('header.site');
  if (!header || header.querySelector('.sbtn')) return;
  const base = header.dataset.base || '';
  const nav = header.querySelector('nav');
  const ICON = '<svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5" fill="none" stroke="currentColor" stroke-width="2.2"/><path d="M15.5 15.5 21 21" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>';
  const mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'sbtn';
  btn.setAttribute('aria-label', 'Search Propagon');
  btn.setAttribute('aria-haspopup', 'dialog');
  btn.innerHTML = `${ICON}<span>Search</span><kbd>${mac ? '⌘K' : '/'}</kbd>`;
  nav.insertBefore(btn, nav.querySelector(':scope > .btn'));

  const ov = document.createElement('div');
  ov.className = 'sov';
  ov.hidden = true;
  ov.innerHTML = `<div class="spanel" role="dialog" aria-modal="true" aria-label="Search Propagon">
  <div class="sbar">${ICON}<input type="search" placeholder="Search models, syntax and tutorials: CDL, TDL, RIS, ray tracing …" aria-label="Search Propagon" autocomplete="off" spellcheck="false" enterkeyhint="search"><button type="button" class="sx" aria-label="Close search">Esc</button></div>
  <div class="sbody" aria-live="polite"></div>
  <div class="sfoot"><span><kbd>↑</kbd><kbd>↓</kbd> move</span><span><kbd>Enter</kbd> open</span><span><kbd>Esc</kbd> close</span><span class="sfr">Docs, demos, tutorials and examples</span></div>
</div>`;
  document.body.appendChild(ov);
  const input = ov.querySelector('input');
  const out = ov.querySelector('.sbody');

  // ---------- index ----------
  const STOP = new Set('a an and are as at be by can do does for from get give go how i in into is it its me my of on or should show that the their them then there these this to use used using want what when where which who will with you your about associated related relating thing things stuff come comes please find tell see propagon'.split(' '));
  const INTENT = new Set('syntax tutorial tutorials example examples demo demos generated generate generates generating usecase usecases case cases code api guide docs documentation howto work works'.split(' '));
  const norm = s => (s || '').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
  const words = s => {
    const out = [];
    for (const w of norm(s).match(/[a-z0-9]+(?:[.\-_/][a-z0-9]+)*/g) || []) {
      out.push(w);
      if (/[.\-_/]/.test(w)) for (const p of w.split(/[.\-_/]/)) if (p) out.push(p);
    }
    return out;
  };
  let idx = null, vocab = null, all = null, loading = null;
  const load = () => loading || (loading = fetch(base + 'assets/search.json', { cache: 'no-cache' }).then(r => r.json()).then(j => {
    vocab = new Map(); all = new Set();
    idx = j.map(r => {
      const f = {
        A: new Set(words((r.a || []).join(' '))),
        T: new Set(words(r.t)),
        W: new Set(words([r.w, r.d, r.hd, r.s].join(' '))),
        C: new Set(words(r.c)),
        X: new Set(words([r.h, r.x, r.cx].join(' '))),
      };
      for (const k of 'ATWCX') for (const w of f[k]) all.add(w);
      if (r.k === 'topic') for (const k of 'ATW') for (const w of f[k]) if (w.length >= 3 && !/^\d/.test(w)) vocab.set(w, (vocab.get(w) || 0) + 1);
      return { r, f, phr: (r.a || []).map(norm), lt: norm(r.t) };
    });
    // prefix lookups over all words, for "intell" -> "intelligent"
    all = [...all];
  }).catch(() => { idx = []; vocab = new Map(); all = []; }));

  const dist = (a, b, max) => {          // Damerau-Levenshtein with an early exit
    if (Math.abs(a.length - b.length) > max) return max + 1;
    const d = [];
    for (let i = 0; i <= a.length; i++) { d[i] = [i]; }
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      let rowMin = Infinity;
      for (let j = 1; j <= b.length; j++) {
        const c = a[i - 1] === b[j - 1] ? 0 : 1;
        d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c);
        if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
        rowMin = Math.min(rowMin, d[i][j]);
      }
      if (rowMin > max) return max + 1;
    }
    return d[a.length][b.length];
  };
  const known = w => all.some(x => x === w || (w.length >= 3 && x.startsWith(w)));
  const correct = w => {
    if (w.length < 3 || /^\d/.test(w) || known(w)) return w;
    const max = w.length <= 5 ? 1 : 2;
    let best = null, bd = max + 1, bn = 0;
    for (const [v, n] of vocab) {
      if (w.length <= 4 && v[0] !== w[0]) continue;
      const d = dist(w, v, max);
      if (d < bd || (d === bd && n > bn)) { best = v; bd = d; bn = n; }
    }
    return best || w;
  };

  const W = { A: 12, T: 10, W: 5, C: 3, X: 1.5 };
  const KIND = { topic: 1.3, section: 1, demo: 0.85, tutorial: 1, example: 0.75 };
  const search = q => {
    const raw = words(q);
    // drop filler words, also misspelt ones ("assicated"), unless they are real index words
    const filler = w => STOP.has(w) || (w.length >= 6 && !known(w) && [...STOP].some(x => x.length >= 6 && dist(w, x, 2) <= 2));
    let toks = [...new Set(raw.filter(w => !filler(w)))];
    const intent = toks.filter(w => INTENT.has(w));
    let core = toks.filter(w => !INTENT.has(w));
    if (!core.length) core = intent.length ? intent : [...new Set(raw)];
    const fixed = core.map(correct);
    const changed = fixed.some((w, i) => w !== core[i]);
    const N = idx.length;
    const df = fixed.map(w => idx.reduce((n, e) => n + (e.f.A.has(w) || e.f.T.has(w) || e.f.W.has(w) || e.f.C.has(w) || e.f.X.has(w) ? 1 : 0), 0));
    const nq = norm(q).trim();
    const res = [];
    for (const e of idx) {
      let score = 0, hit = 0;
      fixed.forEach((w, i) => {
        let s = 0;
        for (const k of 'ATWCX') {
          const set = e.f[k];
          let m = set.has(w) ? 1 : 0;
          if (!m && w.length >= 3) for (const x of set) if (x.startsWith(w)) { m = 0.7; break; }
          if (m) s = Math.max(s, W[k] * m);
        }
        if (s) { hit++; score += s * Math.log(1 + N / (1 + df[i])); }
      });
      if (!hit) continue;
      const cov = hit / fixed.length;
      if (fixed.length > 1 && cov < 0.5) continue;
      const fq = fixed.join(' ');
      if (e.phr.some(p => p === fq || (p.includes(' ') && (fq.includes(p) || nq.includes(p))))) score += 40;
      else if (e.phr.includes(fixed[0]) && fixed.length === 1) score += 20;
      if (fq.length >= 4 && e.lt.includes(fq)) score += 15;
      let k = (KIND[e.r.k] || 1) * (e.r.id && e.r.id.startsWith('docs:') ? 1.15 : 1);   // the channel model first
      if (intent.some(w => w.startsWith('tutorial') || w === 'usecase' || w === 'case' || w === 'cases') && e.r.k === 'tutorial') k *= 1.6;
      if (intent.some(w => w.startsWith('demo')) && e.r.k === 'demo') k *= 1.6;
      if (intent.some(w => w.startsWith('example')) && e.r.k === 'example') k *= 1.6;
      res.push({ e, s: score * cov * cov * k });
    }
    res.sort((a, b) => b.s - a.s);
    return { res, fixed, changed };
  };

  // ---------- render ----------
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const href = u => /^https?:/.test(u) ? u : base + u;
  const ext = u => /^https?:/.test(u) ? ' target="_blank" rel="noopener"' : '';
  const markRe = toks => {
    const t = toks.filter(w => w.length >= 2).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    return t.length ? new RegExp('\\b(' + t.join('|') + ')', 'ig') : null;
  };
  const hl = (s, re) => re ? esc(s).replace(re, '<mark>$1</mark>') : esc(s);
  // syntax snippet: editor colours from assets/highlight.js when loaded, then the searched words marked
  const hlCode = (s, re) => {
    const H = window.pgHighlight, fn = H && H.langs[H.guess(s)];
    if (!fn) return hl(s, re);
    const box = document.createElement('code');
    box.innerHTML = fn(s);
    H.markWords(box, re);
    return box.innerHTML;
  };
  const codeWindow = (code, toks, n = 9) => {
    const lines = code.split('\n');
    let at = 0;
    const t = toks.filter(w => w.length >= 3 || /^[a-z]{2}$/.test(w));
    const i = lines.findIndex(l => t.some(w => norm(l).includes(w)));
    if (i > 0) { at = i; while (at > 0 && /^\s/.test(lines[at])) at--; }   // not in the middle of a call
    if (at + n > lines.length) at = Math.max(0, lines.length - n);
    return { text: lines.slice(at, at + n).join('\n'), more: lines.length - n };
  };
  const LBL = { tutorial: 'Tutorial', demo: 'Demo', example: 'Example', guide: 'Guide' };
  const linkRow = r => `<div class="slinks"><a class="sl guide" href="${href(r.u)}"><i>Guide</i>How it works</a>${(r.l || []).map(([k, t, u]) => `<a class="sl ${k}" href="${href(u)}"${ext(u)}><i>${LBL[k] || k}</i>${esc(t.replace(/^(Live demo|Colab tutorial|Example script): /, ''))}</a>`).join('')}</div>`;
  const card = (r, toks, open) => {
    const re = markRe(toks);
    let body = '';
    if (open) {
      const cw = r.c ? codeWindow(r.c, toks) : null;
      body = `<div class="sgrid">
  <div class="show"><h4>How Propagon generates it</h4><p>${hl(r.h || r.w, re)}</p></div>
  ${cw ? `<div class="ssyn"><h4>Syntax<button type="button" class="scopy" data-code="${esc(r.c)}">Copy</button></h4><pre class="hl"><code>${hlCode(cw.text, re)}</code></pre>${cw.more > 0 ? `<a class="smore" href="${href(r.u)}">${cw.more} more lines in the guide</a>` : ''}</div>` : ''}
</div>`;
    } else {
      body = `<button type="button" class="sexp">Show how it works and the syntax</button>`;
    }
    return `<article class="scard${open ? ' open' : ''}" data-id="${esc(r.id)}">
  <div class="ssec">${esc(r.s)}</div>
  <a class="st sitem" href="${href(r.u)}">${hl(r.t, re)}</a>
  ${r.w ? `<p class="sw">${hl(r.w, re)}</p>` : ''}
  ${body}
  ${linkRow(r)}
</article>`;
  };
  const row = (r, toks) => {
    const re = markRe(toks);
    const lbl = r.k === 'section' && r.u.startsWith('docs/') ? 'Docs' : r.s;
    const dl = r.dl ? ` <a class="sdl" href="${href(r.dl)}" download>.ipynb</a>` : '';
    return `<div class="srow"><a class="sitem" href="${href(r.u)}"${ext(r.u)}><span class="sk ${r.k}">${esc(lbl)}</span><b>${hl(r.t, re)}</b><small>${hl((r.d || r.x || '').slice(0, 170), re)}</small></a>${dl}</div>`;
  };
  const SUGGEST = ['CDL', 'TDL', 'RIS', 'Ray tracing', 'Satellite', 'Near field', 'ISAC', 'AI datasets', 'OFDM', 'LDPC', 'Handover', 'Install'];
  const empty = () => {
    out.innerHTML = `<div class="sempty"><p>Type a model, a feature or a 3GPP report. Each answer shows what Propagon does, how it generates the channel, the syntax, and a tutorial, demo or example to try it.</p>
<div class="schips">${SUGGEST.map(s => `<button type="button" class="schip">${s}</button>`).join('')}</div></div>`;
    items = [];
  };
  let items = [], sel = -1, lastQ = '', topicsShown = [];
  const run = () => {
    const q = input.value.trim();
    if (q !== lastQ) { lastQ = q; history.replaceState(history.state, '', setParam(q)); }
    if (!q) { empty(); return; }
    if (!idx) { out.innerHTML = '<div class="sempty"><p>Loading the index …</p></div>'; load().then(run); return; }
    const { res, fixed, changed } = search(q);
    const toks = fixed;
    const topics = res.filter(x => x.e.r.k === 'topic').slice(0, 5);
    const top = topics.length ? topics[0].s : 0;
    const shownTopics = topics.filter((x, i) => i === 0 || x.s > top * 0.25);
    const rest = res.filter(x => x.e.r.k !== 'topic').slice(0, 10);
    topicsShown = shownTopics.map(x => x.e.r);
    let h = '';
    if (changed) h += `<p class="sfix">Showing results for <b>${esc(fixed.join(' '))}</b></p>`;
    if (!res.length) h += `<div class="sempty"><p>Nothing matches <b>${esc(q)}</b>. Try another word, or one of these:</p><div class="schips">${SUGGEST.map(s => `<button type="button" class="schip">${s}</button>`).join('')}</div></div>`;
    const cards = shownTopics.length ? `<h3 class="sh">What Propagon does</h3>` + shownTopics.map((x, i) => card(x.e.r, toks, i === 0 || (i === 1 && x.s > top * 0.8))).join('') : '';
    const rows = rest.length ? `<h3 class="sh">Demos, tutorials, examples and docs sections</h3><div class="srows">${rest.map(x => row(x.e.r, toks)).join('')}</div>` : '';
    h += rest.length && rest[0].s > 2 * top ? rows + cards : cards + rows;     // the much better match first
    out.innerHTML = h;
    out.scrollTop = 0;
    items = [...out.querySelectorAll('.sitem')];
    sel = items.length ? 0 : -1;
    mark(false);
  };
  const mark = (scroll = true) => items.forEach((a, i) => {
    a.classList.toggle('on', i === sel);
    if (i === sel && scroll) a.scrollIntoView({ block: 'nearest' });
  });
  const setParam = q => {
    const u = new URL(location.href);
    if (q) u.searchParams.set('search', q); else u.searchParams.delete('search');
    return u.pathname + u.search + u.hash;
  };

  // ---------- open / close ----------
  let prevFocus = null, timer = 0;
  const open = (q = null) => {
    if (!ov.hidden) { input.focus(); input.select(); return; }
    prevFocus = document.activeElement;
    ov.hidden = false;
    document.documentElement.classList.add('s-open');
    btn.setAttribute('aria-expanded', 'true');
    if (q !== null) input.value = q;
    input.focus();                      // at once, so the next key typed lands here
    input.select();
    load();
    run();
  };
  const close = () => {
    if (ov.hidden) return;
    ov.hidden = true;
    document.documentElement.classList.remove('s-open');
    btn.setAttribute('aria-expanded', 'false');
    history.replaceState(history.state, '', setParam(''));
    lastQ = '';
    if (prevFocus && prevFocus.focus) prevFocus.focus();
  };
  btn.addEventListener('click', () => open());
  btn.addEventListener('pointerenter', load, { once: true });
  ov.querySelector('.sx').addEventListener('click', close);
  ov.addEventListener('mousedown', e => { if (e.target === ov) close(); });
  input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(run, idx ? 60 : 0); });
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!items.length) return;
      e.preventDefault();
      sel = (sel + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      mark();
    } else if (e.key === 'Enter') {
      clearTimeout(timer); if (lastQ !== input.value.trim()) run();
      const a = items[sel];
      if (a) { e.preventDefault(); a.click(); }
    }
  });
  out.addEventListener('click', e => {
    const chip = e.target.closest('.schip');
    if (chip) { input.value = chip.textContent; run(); input.focus(); return; }
    const ex = e.target.closest('.sexp');
    if (ex) {
      const art = ex.closest('.scard');
      const r = topicsShown.find(t => t.id === art.dataset.id);
      if (r) { const tmp = document.createElement('div'); tmp.innerHTML = card(r, search(lastQ).fixed, true); art.replaceWith(tmp.firstElementChild); items = [...out.querySelectorAll('.sitem')]; }
      return;
    }
    const cp = e.target.closest('.scopy');
    if (cp) {
      navigator.clipboard?.writeText(cp.dataset.code).then(() => { cp.textContent = 'Copied'; setTimeout(() => { cp.textContent = 'Copy'; }, 1500); });
      return;
    }
    const a = e.target.closest('a');
    if (a && !a.target) {
      // same-page anchors: close the overlay and jump
      const u = new URL(a.href, location.href);
      if (u.pathname === location.pathname && u.hash) { close(); }
    }
  });
  ov.addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
    if (e.key === 'Tab') {               // keep focus inside the dialog
      const f = [...ov.querySelectorAll('input, button, a[href]')].filter(x => x.offsetParent);
      if (!f.length) return;
      const i = f.indexOf(document.activeElement);
      if (e.shiftKey && i <= 0) { e.preventDefault(); f[f.length - 1].focus(); }
      else if (!e.shiftKey && i === f.length - 1) { e.preventDefault(); f[0].focus(); }
    }
  });
  addEventListener('keydown', e => {
    const typing = e.target.closest && e.target.closest('input, textarea, select, [contenteditable]');
    if ((e.key === 'k' || e.key === 'K') && (e.metaKey || e.ctrlKey)) { e.preventDefault(); open(); }
    else if (e.key === '/' && !typing && ov.hidden) { e.preventDefault(); open(); }
  });
  // Other parts of the site can open it: window.propagonSearch('cdl')
  window.propagonSearch = q => open(q == null ? null : String(q));
  const q0 = new URLSearchParams(location.search).get('search');
  if (q0) open(q0);
})();
