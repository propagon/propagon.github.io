/* Renders data/forum.json (synced from GitHub Discussions by .github/workflows/forum.yml). */
(() => {
  const list = document.getElementById('f-list');
  const tabs = document.getElementById('f-tabs');
  const q = document.getElementById('f-q');
  const closed = document.getElementById('f-closed');
  const note = document.getElementById('f-note');
  const newBtn = document.getElementById('f-new');
  const BASE = 'https://github.com/propagon/propagon/discussions';
  let data = null;
  let cat = new URLSearchParams(location.search).get('category') || 'all';

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const when = iso => new Date(iso).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
  const safe = u => (typeof u === 'string' && u.startsWith('https://')) ? u : BASE;

  function drawTabs() {
    tabs.textContent = '';
    const open = data.discussions.filter(d => closed.checked || !d.closed);
    const all = [{ slug: 'all', name: 'All topics', emoji: '' }, ...data.categories];
    for (const c of all) {
      const n = c.slug === 'all' ? open.length : open.filter(d => d.category === c.slug).length;
      const b = el('button');
      b.type = 'button'; b.setAttribute('role', 'tab'); b.dataset.slug = c.slug;
      b.setAttribute('aria-selected', String(c.slug === cat));
      b.textContent = (c.emoji ? c.emoji + ' ' : '') + c.name;
      b.append(el('span', 'n', String(n)));
      if (c.description) b.title = c.description;
      b.addEventListener('click', () => { cat = c.slug; update(); });
      tabs.append(b);
    }
    newBtn.href = cat === 'all' ? BASE + '/new/choose' : BASE + '/new?category=' + encodeURIComponent(cat);
  }

  function drawList() {
    const term = q.value.trim().toLowerCase();
    const cats = Object.fromEntries(data.categories.map(c => [c.slug, c]));
    const rows = data.discussions.filter(d =>
      (closed.checked || !d.closed) && (cat === 'all' || d.category === cat) &&
      (!term || (d.title + ' ' + d.excerpt + ' ' + d.author).toLowerCase().includes(term)));
    list.textContent = '';
    if (!rows.length) {
      const li = el('li', 'fempty');
      li.append(term ? 'No discussions match your search. ' : 'No discussions here yet. ');
      const a = el('a', null, 'Start the first one');
      a.href = newBtn.href; li.append(a);
      list.append(li); return;
    }
    for (const d of rows) {
      const li = el('li');
      const img = el('img'); img.alt = ''; img.loading = 'lazy'; img.width = 44; img.height = 44;
      if (safe(d.avatar) !== BASE) img.src = d.avatar + (d.avatar.includes('?') ? '&' : '?') + 's=88';
      const box = el('div');
      const h = el('h3'); const a = el('a'); a.href = safe(d.url);
      a.append(el('span', 'num', '#' + d.number), d.title); h.append(a);
      const meta = el('div', 'fmeta');
      const by = el('span'); by.append('by '); const au = el('a', null, d.author); au.href = safe(d.author_url); by.append(au, ' · ' + when(d.created));
      meta.append(by);
      const c = cats[d.category]; if (c) meta.append(el('span', 'tag', (c.emoji ? c.emoji + ' ' : '') + c.name));
      if (d.answered) meta.append(el('span', 'tag ok', 'Answered'));
      if (d.closed) meta.append(el('span', 'tag closed', 'Closed'));
      meta.append(el('span', null, d.comments + (d.comments === 1 ? ' comment' : ' comments')));
      if (d.upvotes) meta.append(el('span', null, '▲ ' + d.upvotes));
      box.append(h, meta);
      if (d.excerpt) box.append(el('p', 'fex', d.excerpt));
      li.append(img, box); list.append(li);
    }
  }

  function update() {
    drawTabs(); drawList();
    const u = new URL(location.href);
    if (cat === 'all') u.searchParams.delete('category'); else u.searchParams.set('category', cat);
    history.replaceState(null, '', u);
  }

  fetch('../data/forum.json', { cache: 'no-cache' }).then(r => r.json()).then(j => {
    data = j;
    if (cat !== 'all' && !data.categories.some(c => c.slug === cat)) cat = 'all';
    update();
    if (data.synced) note.textContent = 'Copied from GitHub Discussions every 30 minutes; last update ' + new Date(data.synced).toLocaleString() + '. Open a thread to read the replies and join in.';
    q.addEventListener('input', drawList);
    closed.addEventListener('change', update);
  }).catch(() => {
    list.textContent = '';
    const li = el('li', 'fempty'); li.append('Could not load the list here. ');
    const a = el('a', null, 'Read the discussions on GitHub'); a.href = BASE; li.append(a); list.append(li);
  });
})();
