"""Build the API reference under docs/api/ from the docstrings of the Propagon source.

    python3 tools/build_api.py --src ../propagon     (a checkout of propagon/propagon)
    python3 tools/build_docs.py

It reads the package with Python's ast module (nothing is imported, so optional dependencies
such as PyTorch are not needed) and writes, for every public module:

  docs/src/api/<module>.html   one page per module: its docstring, then every public class
                               (signature, docstring, methods and properties), function and
                               constant, each with a link to its source line on GitHub
  docs/src/api.html            the overview: packages and the most used names
  docs/src/api/genindex.html   every public name A to Z
  docs/nav-api.json            the sidebar groups, included by docs/nav.json
  docs/api-search.json         one site-search record per class and function (build_search.py)

A module is public if no part of its dotted name starts with an underscore. Names are public
if the module's __all__ lists them, or (without __all__) if they do not start with an
underscore and are defined in the module. Names a package imports from its submodules are
listed on the package page with a link to where they are documented; names imported from a
private module (such as propagon.link.engine._core) are documented on the package page.

Docstrings are numpydoc-style: sections underlined with dashes ("Parameters" and so on),
"name : description" entries, ``code``, and :class:`~propagon.x.Y` cross-references, which
become links. A function with ``@study(...)`` above it (propagon.studies) gets its question, its method
and a table of its settings from that line.
"""
import argparse
import ast
import html
import inspect
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "src" / "api"
GH = "https://github.com/propagon/propagon/blob/v{version}/"  # the release, so that the line numbers fit
VERSION = ""  # of the source, set by build()
PARAM_SECTIONS = {"parameters", "other parameters", "attributes", "returns", "yields", "raises", "keyword arguments",
                  "args", "arguments", "warns"}
GROUPS = [  # (title, package prefix) in sidebar order; the first match wins
    ("API · propagon.link.engine", "propagon.link.engine"),
    ("API · propagon.link", "propagon.link"),
    ("API · propagon.system", "propagon.system"),
    ("API · propagon.imt2030", "propagon.imt2030"),
    ("API · propagon.stack", "propagon.stack"),
    ("API · propagon.oran", "propagon.oran"),
    ("API · propagon.cosim", "propagon.cosim"),
    ("API · propagon.hil", "propagon.hil"),
    ("API · propagon.ai", "propagon.ai"),
    ("API · propagon.atlas", "propagon.atlas"),
    ("API · propagon.benchmarks", "propagon.benchmarks"),
    ("API · propagon.multimodal", "propagon.multimodal"),
    ("API · propagon.twin", "propagon.twin"),
    ("API · propagon.studies", "propagon.studies"),
    ("API · propagon.underground", "propagon.underground"),
    ("API · propagon.ocean", "propagon.ocean"),
    ("API · propagon", "propagon"),
]
GROUP_ORDER = ["API · propagon", "API · propagon.studies", "API · propagon.ai", "API · propagon.atlas", "API · propagon.underground",
               "API · propagon.ocean", "API · propagon.multimodal", "API · propagon.twin", "API · propagon.benchmarks",
               "API · propagon.link", "API · propagon.link.engine", "API · propagon.system", "API · propagon.imt2030",
               "API · propagon.stack", "API · propagon.oran", "API · propagon.cosim", "API · propagon.hil"]


def esc(s):
    return html.escape(s, quote=False)


# ---------------------------------------------------------------- reading the source

class Obj:
    def __init__(self, kind, name, node, module, doc, sig="", line=0):
        self.kind, self.name, self.node, self.module = kind, name, node, module
        self.doc, self.sig, self.line = doc, sig, line
        self.members = []          # methods and properties of a class
        self.bases = []
        self.anchor = name
        self.page = module         # module page the object is documented on


def args_sig(a, drop_first):
    """Signature text of ast.arguments, without self/cls when drop_first."""
    parts = []
    pos = list(a.posonlyargs) + list(a.args)
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for i, (arg, d) in enumerate(zip(pos, defaults)):
        if i == 0 and drop_first:
            continue
        s = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
        if d is not None:
            s += (" = " if arg.annotation else "=") + ast.unparse(d)
        parts.append(s)
        if a.posonlyargs and i == len(a.posonlyargs) - 1:
            parts.append("/")
    if a.vararg:
        parts.append("*" + a.vararg.arg + (f": {ast.unparse(a.vararg.annotation)}" if a.vararg.annotation else ""))
    elif a.kwonlyargs:
        parts.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        s = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
        if d is not None:
            s += (" = " if arg.annotation else "=") + ast.unparse(d)
        parts.append(s)
    if a.kwarg:
        parts.append("**" + a.kwarg.arg + (f": {ast.unparse(a.kwarg.annotation)}" if a.kwarg.annotation else ""))
    return parts


def deco_names(node):
    out = []
    for d in node.decorator_list:
        t = d.func if isinstance(d, ast.Call) else d
        out.append(ast.unparse(t).split(".")[-1])
    return out


def func_obj(node, module, in_class):
    decos = deco_names(node)
    kind = "function"
    if in_class:
        kind = "method"
        if "property" in decos or "cached_property" in decos:
            kind = "property"
        elif "staticmethod" in decos:
            kind = "staticmethod"
        elif "classmethod" in decos:
            kind = "classmethod"
        elif any(d in ("setter", "deleter") for d in decos):
            return None
    drop = in_class and kind not in ("staticmethod",)
    sig = args_sig(node.args, drop)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns and kind != "property" else ""
    if isinstance(node, ast.AsyncFunctionDef):
        kind = "async " + kind
    o = Obj(kind, node.name, node, module, ast.get_docstring(node) or "", sig, node.lineno)
    o.ret = ret
    return o


def class_obj(node, module):
    o = Obj("class", node.name, node, module, ast.get_docstring(node) or "", [], node.lineno)
    o.ret = ""
    o.bases = [ast.unparse(b) for b in node.bases if ast.unparse(b) not in ("object",)]
    decos = deco_names(node)
    init = None
    fields = []
    for b in node.body:
        if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if b.name == "__init__":
                init = b
            elif not b.name.startswith("_") or b.name in ("__call__",):
                m = func_obj(b, module, True)
                if m:
                    m.anchor = f"{node.name}.{b.name}"
                    o.members.append(m)
        elif isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name) and not b.target.id.startswith("_"):
            ann = ast.unparse(b.annotation)
            if "ClassVar" in ann:
                continue
            s = f"{b.target.id}: {ann}"
            if b.value is not None:
                v = b.value
                if isinstance(v, ast.Call) and ast.unparse(v.func).endswith("field"):
                    kw = {k.arg: k.value for k in v.keywords}
                    if "default" in kw:
                        s += " = " + ast.unparse(kw["default"])
                    elif "default_factory" in kw:
                        s += " = " + ast.unparse(kw["default_factory"]) + "()"
                    if any(k.arg == "init" and isinstance(k.value, ast.Constant) and k.value.value is False for k in v.keywords):
                        continue
                else:
                    s += " = " + ast.unparse(v)
            fields.append(s)
    if init is not None:
        o.sig = args_sig(init.args, True)
        if not o.doc and ast.get_docstring(init):
            o.doc = ast.get_docstring(init)
        elif ast.get_docstring(init):
            o.init_doc = ast.get_docstring(init)
    elif "dataclass" in decos:
        o.sig = fields
    elif any(b.endswith("NamedTuple") for b in o.bases):
        o.sig = fields
    else:
        o.sig = None                      # inherited constructor
    return o


def const_value(v):
    try:
        s = ast.unparse(v)
    except Exception:
        return ""
    s = " ".join(s.split())
    return s if len(s) <= 90 else s[:87] + "..."


class Module:
    def __init__(self, name, path, src_root):
        self.name, self.path = name, path
        self.rel = path.relative_to(src_root).as_posix()
        self.is_pkg = path.name == "__init__.py"
        tree = ast.parse(path.read_text())
        self.doc = ast.get_docstring(tree) or ""
        self.objs = []           # classes and functions, in source order
        self.consts = []         # (name, value, line, comment)
        self.reexports = []      # (name, from module)
        self.submods = []
        self.values = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        explicit = None
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets):
                try:
                    explicit = list(ast.literal_eval(n.value))
                except ValueError:
                    pass
        pkg = name if self.is_pkg else name.rsplit(".", 1)[0]
        imported = {}
        for n in tree.body:
            if isinstance(n, ast.ImportFrom) and n.level:
                base = pkg.split(".")
                base = base[:len(base) - (n.level - 1)] if n.level > 1 else base
                mod = ".".join(base + ([n.module] if n.module else []))
                for a in n.names:
                    imported[a.asname or a.name] = (mod, a.name)
        self.imported = imported
        public = (lambda k: k in explicit) if explicit is not None else (lambda k: not k.startswith("_"))
        defined = set()
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and public(n.name):
                self.objs.append(class_obj(n, name))
                defined.add(n.name)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and public(n.name):
                self.objs.append(func_obj(n, name, False))
                defined.add(n.name)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id.isupper() and public(t.id) and t.id != "__all__" and n.value is not None:
                        self.consts.append((t.id, const_value(n.value), n.lineno))
                        defined.add(t.id)
        studies = [o for o in self.objs if "study" in deco_names(o.node)]
        if studies:                       # the other functions of such a module are steps of the study, not API
            self.objs, self.consts = studies, []
            for o in studies:
                o.study = next(d for d in o.node.decorator_list if isinstance(d, ast.Call) and ast.unparse(d.func).split(".")[-1] == "study")
                o.doc = o.doc or "\n\n".join(ast.literal_eval(a) for a in o.study.args[1:3])
        # names taken from other modules of the package
        for k, (mod, orig) in imported.items():
            if k in defined or k.startswith("_"):
                continue
            if explicit is not None and k not in explicit:
                continue
            if explicit is None and not self.is_pkg:
                continue                  # plain modules: their imports are helpers, not API
            self.reexports.append((k, mod, orig))


def read_package(src):
    root = src / "propagon"
    mods = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(src).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts[-1] == "__main__" or any(x.startswith("_") for x in parts) or "data" in parts:
            continue
        name = ".".join(parts)
        mods[name] = Module(name, p, src)
    for m in mods.values():
        if m.is_pkg:
            m.submods = sorted(x for x in mods if x.rsplit(".", 1)[0] == m.name)
    return mods


# ---------------------------------------------------------------- cross references

class Index:
    def __init__(self, mods, src):
        self.mods = mods
        self.by_fq = {}          # "propagon.raytrace.RayTracer" -> Obj (and methods)
        self.private = {}        # objects of private modules, documented on the package page
        self.short = {}          # "RayTracer" -> [Obj]
        # objects of private modules that public packages re-export
        cache = {}
        for m in mods.values():
            for k, mod, orig in m.reexports:
                if mod not in mods and not mod.startswith("propagon."):
                    continue
                if mod not in mods:
                    path = src / Path(*mod.split("."))
                    path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
                    if not path.exists():
                        continue
                    if mod not in cache:
                        cache[mod] = Module(mod, path, src)
                    pm = cache[mod]
                    obj = next((o for o in pm.objs if o.name == orig), None)
                    if obj is not None:
                        obj.page = m.name
                        m.objs.append(obj)
                    else:
                        c = next((c for c in pm.consts if c[0] == orig), None)
                        if c:
                            m.consts.append((k,) + c[1:] + (pm.rel,))
        for m in mods.values():
            for o in m.objs:
                self.add(f"{m.name}.{o.name}", o)
                for mm in o.members:
                    mm.page = o.page
                    self.add(f"{m.name}.{o.name}.{mm.name}", mm)
        # methods without a docstring take the one of the method they override
        for m in mods.values():
            for o in m.objs:
                if o.kind != "class":
                    continue
                for mm in o.members:
                    if mm.doc:
                        continue
                    base = self.inherited_doc(o, mm.name, set())
                    if base:
                        mm.doc, mm.doc_from = base
        for m in mods.values():          # re-exported names resolve to their documented object
            for k, mod, orig in m.reexports:
                o = self.by_fq.get(f"{mod}.{orig}")
                if o is not None and f"{m.name}.{k}" not in self.by_fq:
                    self.by_fq[f"{m.name}.{k}"] = o
                    for mm in o.members:
                        self.by_fq.setdefault(f"{m.name}.{k}.{mm.name}", mm)

    def inherited_doc(self, cls, name, seen):
        for b in cls.bases:
            r = self.resolve(b, cls.module)
            if r is None or isinstance(r, str) or r.kind != "class" or id(r) in seen:
                continue
            seen.add(id(r))
            for mm in r.members:
                if mm.name == name and mm.doc:
                    return mm.doc, r
            got = self.inherited_doc(r, name, seen)
            if got:
                return got
        return None

    def add(self, fq, o):
        self.by_fq[fq] = o
        self.short.setdefault(o.anchor, []).append(o)

    def resolve(self, target, here):
        """Obj or module name for a cross-reference seen from module `here`."""
        t = target.strip().lstrip("~").rstrip("()")
        if t in self.mods:
            return t
        cands = [t, f"{here}.{t}"]
        parts = here.split(".")
        for i in range(len(parts) - 1, 0, -1):
            cands.append(".".join(parts[:i]) + "." + t)
        cands.append("propagon." + t)
        for c in cands:
            if c in self.by_fq:
                return self.by_fq[c]
            if c in self.mods:
                return c
        objs = self.short.get(t) or self.short.get(t.split(".")[-1] if "." not in t else t)
        if objs and len({id(o) for o in objs}) == 1:
            return objs[0]
        return None


def page_href(page, here_page):
    return f"../{page}/" if page != here_page else ""


def ref_html(idx, target, label, here, here_page):
    r = idx.resolve(target, here)
    text = f"<code>{esc(label)}</code>"
    if r is None:
        return text
    if isinstance(r, str):
        return f'<a href="{page_href(r, here_page)}">{text}</a>'
    return f'<a href="{page_href(r.page, here_page)}#{r.anchor}">{text}</a>'


# ---------------------------------------------------------------- docstrings

def inline(s, idx, here, page):
    """Inline markup of one paragraph (plain text in, HTML out)."""
    out, pos = [], 0
    pat = re.compile(r":(?:py:)?(?:class|func|meth|attr|mod|obj|data|exc|const):`([^`]+)`|``(.+?)``|`([^`]+)`_?|\*\*(.+?)\*\*")
    for m in pat.finditer(s):
        out.append(esc(s[pos:m.start()]))
        if m.group(1) is not None:
            t = m.group(1)
            if "<" in t and t.endswith(">"):
                label, target = t[:t.index("<")].strip(), t[t.index("<") + 1:-1]
            else:
                target = t
                label = t.lstrip("~").split(".")[-1] if t.startswith("~") else t
            out.append(ref_html(idx, target, label, here, page))
        elif m.group(2) is not None:
            out.append(f"<code>{esc(m.group(2))}</code>")
        elif m.group(3) is not None:
            g = m.group(3)
            lm = re.match(r"(.+?)\s*<(https?://[^>]+)>$", g)
            if lm:
                out.append(f'<a href="{esc(lm.group(2))}">{esc(lm.group(1))}</a>')
            else:
                out.append(f"<code>{esc(g)}</code>")
        else:
            out.append(f"<b>{esc(m.group(4))}</b>")
        pos = m.end()
    out.append(esc(s[pos:]))
    t = "".join(out)
    t = re.sub(r"(?<![\"=/])(https?://[^\s<>()]+[^\s<>().,;:])", r'<a href="\1">\1</a>', t)
    return t


def indent_of(line):
    return len(line) - len(line.lstrip())


RULE = re.compile(r"\s*={3,}(?: +={3,})+\s*")


def table_html(lines, idx, here, page):
    """A table of a docstring (columns under rules of "="); a row with an empty first column goes on with the row above."""
    cols = [m.start() for m in re.finditer(r"=+", lines[0])]
    parts, rows = [], []
    for line in lines[1:]:
        if RULE.fullmatch(line):
            parts.append(rows)
            rows = []
        elif line.strip():
            cells = [line[a:b].strip() for a, b in zip(cols, cols[1:] + [None])]
            if rows and not cells[0]:
                rows[-1] = [" ".join(x for x in pair if x) for pair in zip(rows[-1], cells)]
            else:
                rows.append(cells)
    head, body = parts if len(parts) == 2 else ([], sum(parts, []))
    tr = lambda cells, tag: "<tr>" + "".join(f"<{tag}>{inline(c, idx, here, page)}</{tag}>" for c in cells) + "</tr>"
    return ('<div class="table-wrap"><table class="api-table">'
            + (f'<thead>{"".join(tr(c, "th") for c in head)}</thead>' if head else "")
            + f'<tbody>{"".join(tr(c, "td") for c in body)}</tbody></table></div>')


def render_text(lines, idx, here, page):
    """Free text: paragraphs, bullet lists, literal blocks, doctest blocks."""
    out = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        base = indent_of(line)
        st = line.strip()
        if RULE.fullmatch(line):
            rules = [k for k in range(i, n) if RULE.fullmatch(lines[k])]
            # the last rule of a table has an empty line after it
            end = next((k for k in rules[1:] if k + 1 >= n or not lines[k + 1].strip()), None)
            if end is not None:
                out.append(table_html([x[base:] for x in lines[i:end + 1]], idx, here, page))
                i = end + 1
                continue
        if st.startswith(">>>"):
            blk = []
            while i < n and lines[i].strip():
                blk.append(lines[i][base:] if indent_of(lines[i]) >= base else lines[i].strip())
                i += 1
            out.append(f'<pre><code class="language-python">{esc(chr(10).join(blk))}</code></pre>')
            continue
        if re.match(r"[*\-•] ", st) or re.match(r"\d+[.)] ", st):
            ordered = bool(re.match(r"\d+[.)] ", st))
            items = []
            while i < n and lines[i].strip() and indent_of(lines[i]) == base and (re.match(r"[*\-•] ", lines[i].strip()) or re.match(r"\d+[.)] ", lines[i].strip())):
                item = [re.sub(r"^([*\-•]|\d+[.)]) ", "", lines[i].strip())]
                i += 1
                while i < n and lines[i].strip() and indent_of(lines[i]) > base:
                    item.append(lines[i].strip())
                    i += 1
                items.append(" ".join(item))
                while i < n and not lines[i].strip() and i + 1 < n and indent_of(lines[i + 1]) == base and re.match(r"([*\-•]|\d+[.)]) ", lines[i + 1].strip()):
                    i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t, idx, here, page)}</li>" for t in items) + f"</{tag}>")
            continue
        para = []
        while i < n and lines[i].strip() and indent_of(lines[i]) <= base + (4 if para else 0) and not lines[i].strip().startswith(">>>"):
            if para and RULE.fullmatch(lines[i]):
                break
            if para and indent_of(lines[i]) > base and para[-1].rstrip().endswith("::"):
                break
            if para and (re.match(r"[*\-•] ", lines[i].strip())) and indent_of(lines[i]) == base:
                break
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        literal = text.endswith("::")
        if literal:
            text = "" if text == "::" else text[:-3] if text.endswith(" ::") else text[:-1]
        if text.strip():
            out.append(f"<p>{inline(text, idx, here, page)}</p>")
        # an indented block after "::" or after a paragraph: literal code
        j = i
        while j < n and not lines[j].strip():
            j += 1
        if j < n and indent_of(lines[j]) > base and (literal or True):
            blk_base = indent_of(lines[j])
            blk = []
            k = j
            while k < n and (not lines[k].strip() or indent_of(lines[k]) >= blk_base):
                blk.append(lines[k][blk_base:])
                k += 1
            while blk and not blk[-1].strip():
                blk.pop()
            if literal:
                out.append(f'<pre><code class="language-python">{esc(chr(10).join(blk))}</code></pre>')
            else:
                out.append(f'<blockquote>{render_text(blk, idx, here, page)}</blockquote>')
            i = k
    return "\n".join(out)


def render_params(lines, idx, here, page):
    """'name : description' entries with indented continuation lines."""
    entries, cur = [], None
    base = min((indent_of(x) for x in lines if x.strip()), default=0)
    for line in lines:
        if not line.strip():
            if cur:
                cur[1].append("")
            continue
        if indent_of(line) == base:
            st = line.strip()
            m = re.match(r"^([\w*,.\s\[\]]+?|\*\*?\w+)\s+:\s*(.*)$", st)
            if m and len(m.group(1)) < 60:
                cur = [m.group(1).strip(), [m.group(2)] if m.group(2) else []]
            else:
                cur = ["", [st]]
            entries.append(cur)
        else:
            if cur is None:
                cur = ["", []]
                entries.append(cur)
            cur[1].append(line[base:] if indent_of(line) >= base else line.strip())
    if entries and all(not e[0] for e in entries):
        return render_text(lines, idx, here, page)
    out = ['<dl class="api-params">']
    for name, desc in entries:
        body_lines = desc
        first = body_lines[0] if body_lines else ""
        rest = body_lines[1:]
        # continuation lines are indented one level; dedent them for rendering
        rest_ind = min((indent_of(x) for x in rest if x.strip()), default=0)
        rest = [x[rest_ind:] for x in rest]
        body = render_text([first] + rest, idx, here, page) if (first or rest) else ""
        if name:
            out.append(f"<dt>{esc(name)}</dt><dd>{body}</dd>")
        else:
            out.append(f"<dd>{body}</dd>")
    out.append("</dl>")
    return "\n".join(out)


def render_doc(doc, idx, here, page):
    if not doc:
        return ""
    lines = inspect.cleandoc(doc).splitlines()
    sections, cur_title, cur = [], None, []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip() and re.fullmatch(r"\s*-{3,}\s*", lines[i + 1]) \
                and len(lines[i + 1].strip()) >= len(lines[i].strip()) * 0.6:
            sections.append((cur_title, cur))
            cur_title, cur = lines[i].strip(), []
            i += 2
            continue
        cur.append(lines[i])
        i += 1
    sections.append((cur_title, cur))
    out = []
    for title, body in sections:
        if title is None:
            out.append(render_text(body, idx, here, page))
            continue
        out.append(f'<p class="api-sec">{esc(title)}</p>')
        tl = title.lower()
        if tl in PARAM_SECTIONS:
            out.append(render_params(body, idx, here, page))
        elif tl == "examples":
            code = "\n".join(body).strip("\n")
            if ">>>" in code or not re.search(r"[.!?]\s*$", code.splitlines()[0] if code else ""):
                out.append(f'<pre><code class="language-python">{esc(inspect.cleandoc(code))}</code></pre>')
            else:
                out.append(render_text(body, idx, here, page))
        elif tl == "see also":
            names = re.findall(r"[:\w.`~]+", " ".join(x.split(":")[0] if " : " in x else x for x in body))
            links = [ref_html(idx, re.sub(r":\w+:|`", "", nm), re.sub(r":\w+:|`|~", "", nm).split(".")[-1], here, page)
                     for nm in names if nm.strip(",`")]
            out.append("<p>" + ", ".join(links) + "</p>")
        else:
            out.append(render_text(body, idx, here, page))
    return "\n".join(out)


def summary(doc):
    if not doc:
        return ""
    first = []
    for line in inspect.cleandoc(doc).splitlines():
        if not line.strip():
            break
        first.append(line.strip())
    s = " ".join(first)
    s = re.sub(r":(?:class|func|meth|attr|mod|obj|data|exc|const):`~?([^`]+)`", lambda m: m.group(1).split(".")[-1] if "." in m.group(1) else m.group(1), s)
    s = s.replace("``", "")
    if len(s) > 220:
        cut = s[:220]
        e = cut.rfind(". ")
        s = cut[:e + 1] if e > 80 else cut.rsplit(" ", 1)[0] + " …"
    return s


# ---------------------------------------------------------------- ready-made studies

FIELDS = {"Setting": ("key", "value", "help", "unit", "lo", "hi", "options"), "Rows": ("key", "help", "columns", "rows")}
PLAIN = {"tuple": tuple, "list": list, "dict": dict, "sorted": sorted}


def value_of(node, mod, mods):
    """What an expression of the source stands for, without running it: constants, lists, dicts, slices, and names of this or
    another module of the package. ``Setting`` and ``Rows`` come back as dicts. ValueError for anything beyond that."""
    def go(n):
        return value_of(n, mod, mods)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        out = []
        for e in node.elts:
            out += list(go(e.value)) if isinstance(e, ast.Starred) else [go(e)]
        return out if isinstance(node, ast.List) else tuple(out)
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            out.update(go(v) if k is None else {go(k): go(v)})
        return out
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -go(node.operand)
    if isinstance(node, ast.Subscript):
        i = node.slice
        i = slice(*(go(x) if x else None for x in (i.lower, i.upper, i.step))) if isinstance(i, ast.Slice) else go(i)
        return go(node.value)[i]
    if isinstance(node, ast.Name):
        if node.id in mod.values:
            return go(mod.values[node.id])
        other, name = mod.imported.get(node.id, ("", ""))
        if other in mods and name in mods[other].values:
            return value_of(mods[other].values[name], mods[other], mods)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {**FIELDS, **PLAIN}:
        args, kw, f = [go(a) for a in node.args], {}, node.func.id
        for k in node.keywords:
            kw.update(go(k.value) if k.arg is None else {k.arg: go(k.value)})
        return {**dict(zip(FIELDS[f], args)), **kw} if f in FIELDS else PLAIN[f](*args, **kw)
    raise ValueError(f"{mod.rel}:{getattr(node, 'lineno', 0)}: {ast.unparse(node)} is not plain data")


def plain_text(v):
    """A value as a setup file has it, for a table."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ", ".join(plain_text(x) for x in v)
    return f"{v:g}" if isinstance(v, float) else str(v)


def settings_html(rows):
    out = ['<div class="table-wrap"><table class="api-table"><thead><tr><th>Setting</th><th>As it comes</th><th>What it is</th><th>Allowed</th></tr></thead><tbody>']
    for s in rows:
        v, unit, lo, hi = plain_text(s["value"]), s.get("unit", ""), s.get("lo"), s.get("hi")
        ok = (", ".join(s["options"]) if s.get("options") else "true, false" if isinstance(s["value"], bool) else
              f"{lo:g} to {hi:g}" if lo is not None and hi is not None else "")
        out.append(f'<tr><td><code>{esc(s["key"])}</code></td><td>{esc(v) or "empty"}{" " + esc(unit) if v and unit else ""}</td>'
                   f'<td>{esc(s["help"])}</td><td>{esc(ok)}</td></tr>')
    return "".join(out) + "</tbody></table></div>"


def study_html(o, mod, mods):
    """How to run a study, and its settings."""
    given = dict(zip(("key", "question", "about", "settings", "rows"), o.study.args), **{k.arg: k.value for k in o.study.keywords})
    part = {k: value_of(given[k], mod, mods) if k in given else () for k in ("key", "settings", "rows")}
    key = esc(part["key"])
    out = [f'<pre><code class="language-python">from propagon import studies\n\nr = studies.run("{key}")          # as it comes, or with settings of your own by name\n'
           f'print(r.answer)\nr.save("study-{key}")             # the report, with charts and tables</code></pre>',
           f'<p>On the command line, <code>propagon study run {key}</code> runs it as it comes, and <code>propagon study new {key}</code> writes a setup file for you to change.</p>',
           '<p class="api-sec">Settings</p>', settings_html(part["settings"])]
    for r in part["rows"]:
        names = [x["name"] for x in r["rows"] if "name" in x]
        out += [f'<p class="api-sec">{esc(r["key"])}</p>',
                f'<p>{esc(r["help"])}{" As it comes: " + esc(", ".join(names)) + "." if names else ""} Each one has these settings:</p>', settings_html(r["columns"])]
    return "\n".join(out)


# ---------------------------------------------------------------- pages

def sig_html(name, parts, ret="", call=True):
    if parts is None:
        return f'<div class="api-sig"><b>{esc(name)}</b>(...)</div>'
    one = f"{name}({', '.join(parts)}){ret}"
    if len(one) <= 88:
        body = esc(", ".join(parts))
        return f'<div class="api-sig"><b>{esc(name)}</b>({body}){esc(ret)}</div>'
    inner = ",\n".join("    " + esc(p) for p in parts)
    return f'<div class="api-sig"><b>{esc(name)}</b>(\n{inner}\n){esc(ret)}</div>'


def src_link(o, rel):
    return f'<a class="api-src" href="{GH.format(version=VERSION)}{rel}#L{o.line}">source</a>'


def render_obj(o, idx, mod, rel_of):
    here, page = mod.name, mod.name
    rel = rel_of(o)
    out = [f'<div class="api-obj">']
    label = {"class": "class", "function": "def"}.get(o.kind, o.kind)
    out.append(f'<h2 id="{o.anchor}" class="api-h"><span class="k">{label}</span>{esc(o.name)}</h2>')
    if o.kind == "class":
        out.append(sig_html(o.name, o.sig))
        if o.bases:
            bl = []
            for b in o.bases:
                r = idx.resolve(b, o.module)
                if r is not None and not isinstance(r, str):
                    bl.append(f'<a href="{page_href(r.page, page)}#{r.anchor}"><code>{esc(b)}</code></a>')
                else:
                    bl.append(f"<code>{esc(b)}</code>")
            out.append(f'<p class="api-bases">Bases: {", ".join(bl)}{src_link(o, rel)}</p>')
        else:
            out.append(f'<p class="api-bases">{src_link(o, rel)}</p>')
    else:
        out.append(sig_html(o.name, o.sig, o.ret))
        out.append(f'<p class="api-bases">{src_link(o, rel)}</p>')
    out.append(render_doc(o.doc, idx, o.module, page) or '<p class="api-nodoc">No description yet.</p>')
    if getattr(o, "study", None) is not None:
        out.append(study_html(o, mod, idx.mods))
    if getattr(o, "init_doc", ""):
        out.append(render_doc(o.init_doc, idx, o.module, page))
    if o.members:
        out.append('<div class="api-meth">')
        for m in o.members:
            k = {"method": "", "property": "property", "staticmethod": "static", "classmethod": "classmethod"}.get(m.kind, m.kind)
            ktag = f'<span class="k">{k}</span>' if k else ""
            if m.kind == "property":
                head = f'{ktag}{esc(m.name)}'
                sig = ""
            else:
                head = f'{ktag}{esc(m.name)}'
                sig = sig_html(m.name, m.sig, m.ret)
            out.append(f'<h3 class="api-m" id="{m.anchor}">{head}</h3>')
            if sig:
                out.append(sig)
            d = render_doc(m.doc, idx, o.module, page)
            out.append(d)
            src_cls = getattr(m, "doc_from", None)
            if src_cls is not None:
                out.append(f'<p class="api-inh">Description from <a href="{page_href(src_cls.page, page)}#{src_cls.anchor}.{m.name}"><code>{esc(src_cls.name)}.{esc(m.name)}</code></a>.</p>')
        out.append("</div>")
    out.append("</div>")
    return "\n".join(out)


def group_of(name):
    for title, prefix in GROUPS:
        if name == prefix or name.startswith(prefix + "."):
            return title, prefix
    return GROUPS[-1]


def build(src):
    mods = read_package(src)
    idx = Index(mods, src)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.html"):
        f.unlink()
    try:
        commit = subprocess.run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    version = re.search(r'__version__\s*=\s*"([^"]+)"', (src / "propagon" / "__init__.py").read_text())
    version = version.group(1) if version else ""
    global VERSION
    VERSION = version
    rel_cache = {}

    def rel_of(o):
        if o.module not in rel_cache:
            m = mods.get(o.module)
            if m is not None:
                rel_cache[o.module] = m.rel
            else:
                p = src / Path(*o.module.split("."))
                rel_cache[o.module] = (p / "__init__.py" if p.is_dir() else p.with_suffix(".py")).relative_to(src).as_posix()
        return rel_cache[o.module]

    search = []
    names = []          # (name, kind, page, anchor, summary)
    for name, m in sorted(mods.items()):
        here = name
        parts = [f'<p class="crumb-mod"><code>import {name}</code>' if name.count(".") == 0 else
                 f'<p class="crumb-mod"><code>from {name.rsplit(".", 1)[0]} import {name.rsplit(".", 1)[1]}</code>']
        parts[-1] += f' · <a href="{GH.format(version=VERSION)}{m.rel}">{m.rel}</a></p>'
        parts.append(render_doc(m.doc, idx, here, here))
        classes = [o for o in m.objs if o.kind == "class"]
        funcs = [o for o in m.objs if o.kind != "class"]
        # summary tables
        if m.submods:
            parts.append('<h2 id="submodules">Submodules</h2>\n<table class="api-list"><tbody>')
            for s in m.submods:
                parts.append(f'<tr><td><a href="../{s}/"><code>{s}</code></a></td><td>{esc(summary(mods[s].doc))}</td></tr>')
            parts.append("</tbody></table>")
        if m.reexports:
            rows = []
            for k, mod, orig in sorted(m.reexports, key=lambda x: x[0].lower()):
                r = idx.by_fq.get(f"{mod}.{orig}")
                if r is not None and r.page != name:
                    rows.append(f'<tr><td><a href="../{r.page}/#{r.anchor}"><code>{esc(k)}</code></a></td><td>{esc(summary(r.doc))}</td></tr>')
                elif mod in mods and mod != name:
                    rows.append(f'<tr><td><a href="../{mod}/"><code>{esc(k)}</code></a></td><td>Module: {esc(summary(mods[mod].doc))}</td></tr>')
            if rows:
                parts.append(f'<h2 id="names">Names in <code>{name}</code></h2>\n<p>Imported here from the submodules, so <code>{name}.{m.reexports[0][0]}</code> works; each links to its documentation.</p>\n<table class="api-list"><tbody>' + "".join(rows) + "</tbody></table>")
        if (classes or funcs or m.consts) and not any(hasattr(o, "study") for o in funcs):       # a study is alone on its page
            parts.append('<h2 id="contents">Contents</h2>\n<table class="api-list"><tbody>')
            for o in classes + funcs:
                parts.append(f'<tr><td><a href="#{o.anchor}"><code>{esc(o.name)}</code></a></td><td>{"class · " if o.kind == "class" else ""}{esc(summary(o.doc))}</td></tr>')
            parts.append("</tbody></table>")
        for o in classes + funcs:
            parts.append(render_obj(o, idx, m, rel_of))
            fq = f"{name}.{o.name}"
            sm = summary(o.doc)
            names.append((o.name, "class" if o.kind == "class" else "function", name, o.anchor, sm))
            search.append({"k": "api", "t": fq, "s": "API reference", "u": f"docs/api/{name}/#{o.anchor}", "d": sm,
                           "x": " ".join([o.name] + [mm.name for mm in o.members])})
            for mm in o.members:
                names.append((f"{o.name}.{mm.name}", mm.kind, name, mm.anchor, summary(mm.doc)))
        if m.consts:
            parts.append('<h2 id="constants">Constants</h2>\n<table class="api-list"><tbody>')
            for c in m.consts:
                parts.append(f'<tr id="{c[0]}"><td><code>{esc(c[0])}</code></td><td><code>{esc(c[1])}</code></td></tr>')
                names.append((c[0], "constant", name, c[0], ""))
            parts.append("</tbody></table>")
        parts.append(f'<p class="api-gen">Generated from the docstrings of Propagon {version}{f" ({commit})" if commit else ""} by <code>tools/build_api.py</code>.</p>')
        body = "\n".join(p for p in parts if p)
        body = body.replace('href="../', 'href="{{docs}}api/').replace('href="{{docs}}api/../', 'href="{{docs}}')
        (OUT / f"{name}.html").write_text(body + "\n")

    # A-Z index
    names.sort(key=lambda x: (x[0].lower(), x[2]))
    az = ['<p class="lead-s">Every public class, function, method, property and constant of Propagon, with the module it lives in.</p>']
    letters = sorted({n[0][0].upper() for n in names})
    az.append('<p class="az">' + " ".join(f'<a href="#{l}">{l}</a>' for l in letters) + "</p>")
    cur = None
    for n, kind, page, anchor, sm in names:
        L = n[0].upper()
        if L != cur:
            if cur is not None:
                az.append("</tbody></table>")
            az.append(f'<h2 id="{L}">{L}</h2>\n<table class="api-list"><tbody>')
            cur = L
        az.append(f'<tr><td><a href="{{{{docs}}}}api/{page}/#{anchor}"><code>{esc(n)}</code></a></td><td><code>{page}</code> · {kind}</td></tr>')
    az.append("</tbody></table>")
    (OUT / "genindex.html").write_text("\n".join(az) + "\n")

    # overview
    nmods = len(mods)
    nobj = sum(1 for x in names if x[1] in ("class", "function"))
    nmeth = sum(1 for x in names if x[1] not in ("class", "function", "constant"))
    ov = [f'<p class="lead-s">Every public module, class and function of the <code>propagon</code> package, generated from the docstrings in the code: {nmods} modules, {nobj} classes and functions, {nmeth} methods and properties. Each entry shows the signature, the description, the parameters and a link to the source line on GitHub.</p>']
    ov.append('<p>Looking for a guide rather than a reference? Start with the <a href="{{docs}}quickstart/">quick start</a>, the <a href="{{docs}}tutorials/">tutorials</a> or the topic pages in the sidebar. Every public name A to Z is in the <a href="{{docs}}api/genindex/">index of names</a>, and the site search finds functions by name.</p>')
    ov.append('<h2 id="packages">Packages</h2>\n<table class="api-list"><thead><tr><th>Package</th><th>What it holds</th><th>Modules</th></tr></thead><tbody>')
    for title in GROUP_ORDER:
        prefix = dict(GROUPS)[title] if False else next(p for t, p in GROUPS if t == title)
        cnt = sum(1 for n in mods if group_of(n)[0] == title)
        ov.append(f'<tr><td><a href="{{{{docs}}}}api/{prefix}/"><code>{prefix}</code></a></td><td>{esc(summary(mods[prefix].doc))}</td><td>{cnt}</td></tr>')
    ov.append("</tbody></table>")
    top = mods["propagon"]
    ov.append('<h2 id="top-level">The names you use most</h2>\n<p><code>import propagon as pg</code> gives these directly, for example <code>pg.Simulation</code> and <code>pg.RayTracer</code>.</p>\n<table class="api-list"><tbody>')
    for k, mod, orig in sorted(top.reexports, key=lambda x: x[0].lower()):
        r = idx.by_fq.get(f"{mod}.{orig}")
        if r is not None and r.kind == "class":
            ov.append(f'<tr><td><a href="{{{{docs}}}}api/{r.page}/#{r.anchor}"><code>pg.{esc(k)}</code></a></td><td>{esc(summary(r.doc))}</td></tr>')
    ov.append("</tbody></table>")
    ov.append('<h2 id="conventions">Conventions</h2>\n<ul><li>Units are SI unless a name says otherwise: metres, seconds, hertz, watts; <code>_db</code> and <code>_dbm</code> mark decibels.</li><li>Positions are <code>(x, y, z)</code> in metres in a local east-north-up frame; arrays of positions have shape <code>(N, 3)</code>.</li><li>Functions take and return NumPy arrays; with a GPU backend (<a href="{{docs}}gpu/">GPU acceleration</a>) the same calls run on PyTorch or CuPy.</li><li>Which names are stable between releases: <a href="{{docs}}api-stability/">API stability</a>.</li></ul>')
    (DOCS / "src" / "api.html").write_text("\n".join(ov) + "\n")

    # sidebar groups
    groups = {t: [] for t in GROUP_ORDER}
    groups["API · propagon"] += [
        {"slug": "api", "title": "API reference", "short": "API overview",
         "desc": "Every public module, class and function of Propagon, generated from the code.",
         "edit": "tools/build_api.py"},
        {"slug": "api/genindex", "title": "Index of names", "short": "Index A to Z",
         "desc": "Every public name in Propagon, A to Z.", "edit": "tools/build_api.py"}]
    order = sorted(mods, key=lambda n: (n != group_of(n)[1], n.count("."), n))
    order = sorted(order, key=lambda n: (n != group_of(n)[1], n))
    for n in order:
        title, prefix = group_of(n)
        short = n if n == prefix else n[len(prefix) + 1:]
        groups[title].append({"slug": f"api/{n}", "title": n, "short": short,
                              "desc": summary(mods[n].doc)[:200], "edit": f"propagon:{mods[n].rel}"})
    nav = {"_about": "Written by tools/build_api.py; included by docs/nav.json.",
           "groups": [{"title": t, "collapsed": True, "pages": groups[t]} for t in GROUP_ORDER]}
    (DOCS / "nav-api.json").write_text(json.dumps(nav, indent=1, ensure_ascii=False) + "\n")
    (DOCS / "api-search.json").write_text(json.dumps(search, separators=(",", ":"), ensure_ascii=False) + "\n")
    # names a tutorial page can link: pg.X and module paths
    xref = {}
    for fq, o in idx.by_fq.items():
        xref[fq] = f"api/{o.page}/#{o.anchor}"
    for n in mods:
        xref[n] = f"api/{n}/"
    (DOCS / "api-xref.json").write_text(json.dumps(xref, separators=(",", ":"), sort_keys=True) + "\n")
    print(f"API reference: {nmods} modules, {nobj} classes and functions, {nmeth} methods, version {version}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(ROOT.parent / "propagon"), help="checkout of propagon/propagon")
    build(Path(ap.parse_args().src).resolve())
