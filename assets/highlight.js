// Code colors like a code editor (VS Code "Dark+" palette) for every code block on the site.
// Loaded by chrome.js. No build step: blocks are coloured in the browser from their plain text.
// Languages: Python (default), shell, TOML, JSON, XML. Output blocks (pre.out, "Press Run.") stay plain.
// Blocks filled later by a demo opt in with data-lang="toml|xml|..." and are re-coloured on change.
(() => {
  if (window.pgHighlight) return;
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const span = (c, s) => s ? `<span class="hl-${c}">${esc(s)}</span>` : '';

  // ---------- Python ----------
  const PY_CTRL = new Set('import from as if elif else for while return yield break continue pass try except finally raise with assert in not and or is del global nonlocal await async match case'.split(' '));
  const PY_DECL = new Set('def class lambda'.split(' '));
  const PY_CONST = new Set('True False None self cls'.split(' '));
  const PY_BUILTIN = new Set('print len range enumerate zip map filter sorted sum min max abs round int float complex str bool list dict set tuple open isinstance type super getattr setattr hasattr iter next any all repr format divmod pow reversed vars dir id input'.split(' '));
  const PY_RE = /(#[^\n]*)|([rRbBuUfF]{0,2})("""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?)|(@[A-Za-z_][\w.]*)|(\b0[xXbBoO][\da-fA-F_]+\b|(?:\b\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?j?)|([A-Za-z_]\w*)/g;

  function python(src, mods) {
    mods = mods || new Set();
    // names brought in by import lines are coloured like modules and classes
    for (const m of src.matchAll(/^\s*import\s+([\w., ]+)/gm))
      m[1].split(',').forEach(p => { const w = p.trim().split(/\s+as\s+/).pop().split('.')[0]; if (w) mods.add(w); });
    for (const m of src.matchAll(/^\s*from\s+[\w.]+\s+import\s+\(?([\w, \n]+)\)?/gm))
      m[1].split(',').forEach(p => { const w = p.trim().split(/\s+as\s+/).pop(); if (w) mods.add(w); });
    let out = '', last = 0, prev = '', depth = 0;
    for (const m of src.matchAll(PY_RE)) {
      const gap = src.slice(last, m.index);
      for (const ch of gap) { if ('([{'.includes(ch)) depth++; else if (')]}'.includes(ch)) depth = Math.max(0, depth - 1); }
      out += esc(gap);
      last = m.index + m[0].length;
      const after = src.slice(last, last + 40);
      if (m[1]) out += span('com', m[1]);
      else if (m[3] !== undefined) {
        const pre = m[2] || '';
        if (/f/i.test(pre)) out += fstring(pre, m[3], mods);
        else out += span(pre ? 'kw' : 'str', pre) + span('str', m[3]);
      }
      else if (m[4]) out += span('fn', m[4]);
      else if (m[5]) out += span('num', m[5]);
      else if (m[6]) {
        const w = m[6], dotted = /\.\s*$/.test(gap);
        const call = /^\s*\(/.test(after);
        let c;
        if (dotted) c = call ? (/^[A-Z][a-z]/.test(w) ? 'cls' : 'fn') : (/^[A-Z][A-Z0-9_]+$/.test(w) ? 'const' : (/^[A-Z]/.test(w) && /[a-z]/.test(w) ? 'cls' : 'var'));
        else if (PY_CTRL.has(w)) c = 'ctl';
        else if (PY_DECL.has(w) || PY_CONST.has(w)) c = 'kw';
        else if (/\bdef\s+$/.test(prev + gap)) c = 'fn';
        else if (/\bclass\s+$/.test(prev + gap)) c = 'cls';
        else if (depth > 0 && /^\s*=(?!=)/.test(after)) c = 'par';
        else if (mods.has(w)) c = 'cls';
        else if (PY_BUILTIN.has(w) && call) c = 'fn';
        else if (/^[A-Z][A-Z0-9_]+$/.test(w)) c = 'const';
        else if (/^[A-Z]/.test(w)) c = 'cls';
        else if (call) c = 'fn';
        else c = 'var';
        out += span(c, w);
      }
      prev = (gap + m[0]).slice(-12);
    }
    return out + esc(src.slice(last));
  }

  function fstring(pre, s, mods) {
    let out = span('kw', pre), buf = '';
    for (let i = 0; i < s.length; i++) {
      if (s[i] === '{' && s[i + 1] === '{') { buf += '{{'; i++; continue; }
      if (s[i] === '{') {
        let j = i + 1, d = 1;
        while (j < s.length && d) { if (s[j] === '{') d++; else if (s[j] === '}') d--; j++; }
        out += span('str', buf); buf = '';
        let inner = s.slice(i + 1, j - 1), spec = '';
        const k = inner.search(/(![rsa])?:[^)\]}]*$/);
        if (k > 0) { spec = inner.slice(k); inner = inner.slice(0, k); }
        out += span('kw', '{') + python(inner, mods) + span('str', spec) + span('kw', d ? '' : '}');
        i = j - 1; continue;
      }
      buf += s[i];
    }
    return out + span('str', buf);
  }

  // ---------- Shell ----------
  const SH_KW = new Set('if then else elif fi for in do done while case esac function export source set'.split(' '));
  function shell(src) {
    const re = /(^|\s)(#[^\n]*)|("(?:[^"\\]|\\.)*"?|'[^']*'?)|(\$\{?\w+\}?)|((?:^|[ \t])--?[\w-]+(?:=[^\s]*)?)|(&&|\|\||[|;<>])|([^\s"'|;&<>]+)/gm;
    let out = '', last = 0, start = true;
    for (const m of src.matchAll(re)) {
      const gap = src.slice(last, m.index);
      if (/\n/.test(gap) && !/\\\s*\n[^\n]*$/.test(src.slice(0, m.index))) start = true;
      out += esc(gap);
      last = m.index + m[0].length;
      if (m[2] !== undefined) { out += esc(m[1]) + span('com', m[2]); continue; }
      if (m[3]) out += span('str', m[3]);
      else if (m[4]) out += span('var', m[4]);
      else if (m[5]) { const lead = m[5].match(/^\s*/)[0]; out += esc(lead) + span('par', m[5].slice(lead.length)); }
      else if (m[6]) { out += esc(m[6]); if (m[6] !== '>' ) start = true; continue; }
      else if (m[7]) {
        const w = m[7];
        if (start && SH_KW.has(w)) { out += span('ctl', w); continue; }
        if (start && /^\w+=/.test(w)) { out += span('var', w); continue; }
        out += start ? span('fn', w) : (/^\d+(\.\d+)?$/.test(w) ? span('num', w) : esc(w));
      }
      start = false;
    }
    return out + esc(src.slice(last));
  }

  // ---------- TOML / INI ----------
  function toml(src) {
    return src.split('\n').map(line => {
      let m;
      if ((m = line.match(/^(\s*)(\[\[?[^\]]*\]\]?)(\s*)(#.*)?$/))) return esc(m[1]) + span('kw', m[2]) + esc(m[3]) + span('com', m[4] || '');
      if ((m = line.match(/^(\s*)(#.*)$/))) return esc(m[1]) + span('com', m[2]);
      if ((m = line.match(/^(\s*)([\w.\-"]+)(\s*=\s*)(.*)$/))) return esc(m[1]) + span('var', m[2]) + esc(m[3]) + value(m[4]);
      return value(line);
    }).join('\n');
  }
  function value(s) {
    const re = /(#.*$)|("(?:[^"\\]|\\.)*"?|'[^']*'?)|(\btrue\b|\bfalse\b|\bnull\b)|(-?\b\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?\b)/g;
    let out = '', last = 0;
    for (const m of s.matchAll(re)) {
      out += esc(s.slice(last, m.index)); last = m.index + m[0].length;
      out += m[1] ? span('com', m[1]) : m[2] ? span('str', m[2]) : m[3] ? span('kw', m[3]) : span('num', m[4]);
    }
    return out + esc(s.slice(last));
  }

  // ---------- JSON ----------
  function json(src) {
    return src.replace(/("(?:[^"\\]|\\.)*")(\s*:)?|(\btrue\b|\bfalse\b|\bnull\b)|(-?\d+\.?\d*(?:[eE][+-]?\d+)?)|([^"\dtfn-]+|[\s\S])/g,
      (all, str, colon, kw, num, rest) => str ? (colon ? span('var', str) + esc(colon) : span('str', str)) : kw ? span('kw', kw) : num ? span('num', num) : esc(rest));
  }

  // ---------- XML ----------
  function xml(src) {
    return src.replace(/(<!--[\s\S]*?-->)|(<\/?)([\w:.-]+)((?:\s+[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)(\s*\/?>)|([^<]+|<)/g,
      (all, com, open, tag, attrs, close, text) => {
        if (com) return span('com', com);
        if (text) return esc(text);
        const a = attrs.replace(/(\s+)([\w:.-]+)(\s*=\s*)("[^"]*"|'[^']*')/g, (x, sp, n, eq, v) => `${sp}\u0000${n}\u0001${eq}\u0002${v}\u0003`);
        const ae = esc(a).replace(/\u0000([^\u0001]*)\u0001([^\u0002]*)\u0002([^\u0003]*)\u0003/g, '<span class="hl-var">$1</span>$2<span class="hl-str">$3</span>');
        return span('pun', open) + span('tag', tag) + ae + span('pun', close);
      });
  }

  const LANGS = { python, py: python, shell, sh: shell, bash: shell, console: shell, toml, ini: toml, json, xml };

  function guess(text) {
    const t = text.replace(/^\s+/, '');
    if (!t) return null;
    if (/^</.test(t)) return 'xml';
    if (/^[{[]/.test(t) && /^[{[]\s*("|\]|\}|\d|\n)/.test(t)) {
      try { JSON.parse(t); return 'json'; } catch (e) { /* fall through */ }
      if (/^\{\s*\n?\s*"/.test(t)) return 'json';
    }
    if (/^@\w+\{/.test(t)) return null;  // BibTeX citation: keep plain
    const first = t.split('\n').find(l => l.trim() && !/^\s*#/.test(l)) || '';
    if (/^(\$ |python3? -[mc]\b|python3? --\w|python3? [\w./-]+\.py\b|py -|py --|pip3? |git |conda |uv |cd |source |export |\.venv|\.\\|propagon [a-z]|mkdir |curl |wget |nvidia-smi|brew |sudo |apt |winget |jupyter |ns3 |\.\/)/.test(first)) return 'shell';
    if (/^\s*#\s*\S+\.toml\b/.test(t) || (/^\s*\[[\w.\-]+\]\s*$/m.test(t) && /^\s*[\w.\-]+\s*=/m.test(t) && !/\b(import|def)\b/.test(t))) return 'toml';
    return 'python';
  }

  function highlight(pre, lang) {
    const el = pre.querySelector(':scope > code') || pre;
    const text = el.textContent;
    lang = lang || pre.dataset.lang || el.dataset.lang || ((el.className.match(/language-(\w+)/) || [])[1]) || guess(text);
    const fn = LANGS[lang];
    if (!fn) return;
    const html = fn(text);
    pre.dataset.hl = lang;
    pre.classList.add('hl');
    if (el.innerHTML !== html) { pre.__pgBusy = true; el.innerHTML = html; pre.__pgBusy = false; }
  }

  const skip = pre => pre.classList.contains('out') || pre.classList.contains('code-out') || pre.classList.contains('bib') ||
    pre.dataset.lang === 'none' || pre.closest('.ssyn, [data-no-hl]');

  function run(root) {
    (root || document).querySelectorAll('pre').forEach(pre => {
      if (skip(pre)) return;
      if (pre.dataset.lang) {           // filled by a demo: colour now and on every change
        if (!pre.__pgObs) {
          pre.__pgObs = new MutationObserver(() => { if (!pre.__pgBusy && !/^Press Run\.?$/.test(pre.textContent.trim())) highlight(pre); });
          pre.__pgObs.observe(pre, { childList: true, characterData: true, subtree: true });
        }
        if (/^Press Run\.?$/.test(pre.textContent.trim()) || !pre.textContent.trim()) return;
      } else if (pre.id) return;          // other demo output boxes stay plain
      highlight(pre);
    });
  }

  // Search answers (assets/search.js) colour their snippet, then mark the searched words.
  function markWords(root, re) {
    if (!re) return;
    const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = []; while (walk.nextNode()) nodes.push(walk.currentNode);
    const g = new RegExp(re.source, re.flags.includes('g') ? re.flags : re.flags + 'g');
    nodes.forEach(n => {
      const s = n.nodeValue; g.lastIndex = 0;
      if (!g.test(s)) return;
      const box = document.createElement('span');
      box.innerHTML = esc(s).replace(g, '<mark>$1</mark>');
      n.replaceWith(...box.childNodes);
    });
  }

  window.pgHighlight = { run, highlight, guess, markWords, langs: LANGS };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => run());
  else run();
})();
