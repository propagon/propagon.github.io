"""From the ASN.1 text of a specification to a table for
:class:`~propagon.stack.asn1.Asn1`.

The notation of ITU-T X.680 to X.683 as far as the protocols of 3GPP and of
the O-RAN ALLIANCE use it: all types with their constraints and extension
markers, information object classes, objects and object sets with a table
constraint (the containers of protocol elements in E2AP, NGAP, XnAP or F1AP)
and parameterised types. With it a protocol that does not come with Propagon,
such as an O-RAN service model you have a copy of, is one call away::

    from propagon.stack import compile_asn1, Asn1
    codec = Asn1(compile_asn1(open("e2sm-xy.asn").read()), aligned=True)
    codec.encode("E2SM-XY-ControlHeader", {...})
"""
from __future__ import annotations

import re

__all__ = ["compile_asn1"]

_TOKEN = re.compile(r'\s*(::=|\.\.\.|\.\.|\[\[|\]\]|"[^"]*"|[{}()\[\],|;:.<@^!]|-?\d+'
                    r"|&?[A-Za-z][A-Za-z0-9-]*[A-Za-z0-9]|&?[A-Za-z]|\S)")
_MODULE = re.compile(r"([A-Z][A-Za-z0-9-]*)\s*(?:\{[^{}]*\})?\s*DEFINITIONS\b[^=]*::=\s*BEGIN\b"
                     r"(.*?)(?<![-\w])END(?![-\w])", re.S)
_STRINGS = {"PrintableString": "p", "VisibleString": "p", "IA5String": "p", "UTF8String": "u"}
_CONTAINER = re.compile(r"(Protocol|Private)(IE|Extension)-?Container$")


def compile_asn1(text: str, source: str = "", aligned: bool = False, known=None) -> dict:
    """The types of all ASN.1 modules in ``text`` as a table.

    Parameters
    ----------
    text: str
        One or more modules (``Name DEFINITIONS ... ::= BEGIN ... END``), or
        assignments alone. Text between the modules is skipped.
    source, aligned:
        Go into the table: a name of the specification, and whether
        :class:`~propagon.stack.asn1.Asn1` uses the aligned variant.
    known: Asn1
        A codec whose types the text may import, for example
        :func:`propagon.oran.e2sm_asn1` with the elements that all service
        models share. The table gets those that it needs.

    Returns
    -------
    dict
        ``source``, ``aligned``, ``modules`` (names), ``constants`` (named
        whole numbers) and ``types``. A type is a name or a list that begins
        with a letter: ``["b"]`` BOOLEAN, ``["n"]`` NULL, ``["i", lo, hi]``
        INTEGER, ``["r"]`` REAL, ``["e", "names", "additions"]`` ENUMERATED,
        ``["t", lo, hi]`` BIT STRING, ``["o", lo, hi, contents]`` OCTET
        STRING, ``["p", lo, hi]`` PrintableString, VisibleString or
        IA5String, ``["u"]`` UTF8String, ``["l", lo, hi, type]`` SEQUENCE OF,
        ``["s", members, additions]`` SEQUENCE, ``["c", members, additions]``
        CHOICE. A bound that isn't there is None, or left out with the other
        one; an integer with an extension marker has a fourth entry 1, a
        string or a list a fifth. A member is ``[name, type]``, with a third
        entry 1 when optional, and 2 with the value when it has a default.
        ``["x", highest identifier, "criticalities", rows]`` is a protocol
        element and ``["f", lo, hi, element]`` a container of them; a row is
        ``[name, identifier, criticality, type, presence]``.
    """
    c = _Compiler(text, known)
    types = {k: c.finish(c.type_at(k)) for k in c.where if c.where[k][0] == "type"}
    more = [r for t in types.values() for r in sorted(_references(t))]
    while more:
        r = more.pop()
        if r not in types and r in c.known:
            types[r] = c.known[r]
            more += sorted(_references(c.known[r]))
    missing = {r for t in types.values() for r in _references(t)} - set(types)
    if missing:
        raise ValueError(f"undefined types: {', '.join(sorted(missing)[:10])}")
    return dict(source=source, aligned=aligned, modules=c.modules, types=types,
                constants={k: v for k, v in c.constants.items() if isinstance(v, int)})


def _plain(text: str) -> str:
    """The text without comments; a comment ends with its line or with the
    next two hyphens."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"--.*?(--|$)", " ", text, flags=re.M).replace("\xa0", " ").replace("\u2026", "...")


class _Compiler:
    """The assignments of all modules, read when they are needed: a
    definition may use names that are defined further below."""

    def __init__(self, text: str, known=None):
        text = _plain(text)
        self.known = known.types if known else {}
        self._numbers = known.constants if known else {}
        self.modules, bodies = [], []
        for m in _MODULE.finditer(text):
            self.modules.append(m[1])
            bodies.append(re.sub(r"\b(IMPORTS|EXPORTS)\b[^;]*;", "", m[2]))
        self.constants: dict = {}
        self.where: dict = {}                                         # name -> (kind, tokens, start, parameters)
        for body in bodies or [text]:
            self._assignments(_TOKEN.findall(body))
        self._sets: dict = {}

    # -- finding the assignments ----------------------------------------------
    def _assignments(self, tok: list):
        """Note where each name is defined: ``Name ::= type``,
        ``Name {parameters} ::= type`` or, for values, objects and sets,
        ``name Type ::= value``. A definition ends where the next begins."""
        starts, depth = [], 0
        for i, x in enumerate(tok):
            depth += (x == "{") - (x == "}")
            if x != "::=":
                continue
            if depth:
                raise ValueError(f"an assignment inside another one near {' '.join(tok[max(i - 8, 0):i + 4])}")
            k, governor, params, first = i - 1, None, [], tok[i + 1]
            if first in ("{", "TRUE", "FALSE") or not (first[0].isupper() or first == "["):
                k -= 1 + (tok[k] in ("STRING", "IDENTIFIER"))
                governor = tok[i - 1]
            elif tok[k] == "}":
                while tok[k] != "{":
                    k -= 1
                params = _split(tok[k + 1:i - 1])
                k -= 1
            starts.append((k, i, governor, params))
        ends = [s[0] for s in starts[1:]] + [len(tok)]
        for (k, i, governor, params), end in zip(starts, ends):
            self._note(tok[k], governor, params, tok[i + 1:end])

    def _note(self, name: str, governor, params, body: list):
        if governor is None:
            kind = "class" if body[:1] == ["CLASS"] else "template" if params else "type"
        elif re.fullmatch(r"-?\d+", body[0]) or body[0][0].islower():
            value = int(body[0]) if re.fullmatch(r"-?\d+", body[0]) else body[0]
            if name in self.constants and self.constants[name] != value:
                raise ValueError(f"{name} is defined twice")
            self.constants[name] = value
            return
        elif body[0] == "{":
            kind = "set" if name[0].isupper() else "object"
        else:
            return                                                    # a value of another type
        if name in self.where and self.where[name][1] != body:
            raise ValueError(f"{name} is defined twice")
        self.where[name] = (kind, body, governor, params)

    # -- values ---------------------------------------------------------------
    def value(self, x, env: dict):
        """A whole number, also one that a name stands for."""
        seen = set()
        while isinstance(x, str):
            x = env.get(x, self.constants.get(x, self._numbers.get(x, x)))
            if isinstance(x, str) and x in seen | {"MIN", "MAX"}:
                if x in ("MIN", "MAX"):
                    return None
                raise ValueError(f"unknown constant {x}")
            seen.add(x)
        return x

    # -- classes, objects and sets --------------------------------------------
    def fields(self, name: str) -> tuple[dict, list]:
        """The fields of a class (name -> tokens of its type, None for a type
        field) and its syntax."""
        body = self.where[name][1]
        end = _close(body, 1)
        out = {}
        for part in _split(body[2:end]):
            words = [w for w in part[1:] if w not in ("UNIQUE", "OPTIONAL")]
            if "DEFAULT" in words:
                words = words[:words.index("DEFAULT")]
            out[part[0]] = words or None
        k = body.index("SYNTAX", end) + 1 if "SYNTAX" in body[end:] else None
        return out, body[k + 1:_close(body, k)] if k else []

    def object(self, cls: str, body: list) -> dict:
        """The fields of an object, written in the syntax of its class."""
        fields, syntax = self.fields(cls)
        words = {}                                                    # the words in front of a field -> field
        lead: list = []
        for x in syntax:
            if x in "[]":
                continue
            if x[0] == "&":
                words[tuple(lead)] = x
                lead = []
            else:
                lead.append(x)
        out, k = {}, 0
        while k < len(body):
            if body[k] == ",":
                k += 1
                continue
            for w, field in sorted(words.items(), key=lambda p: -len(p[0])):
                if tuple(body[k:k + len(w)]) == w:
                    p = _Parser(self, body, {}, k + len(w))
                    if field[1].isupper():
                        out[field] = p.type()
                    else:
                        out[field] = p.next()
                    k = p.i
                    break
            else:
                raise ValueError(f"{' '.join(body[k:k + 4])} does not fit the syntax of {cls}")
        return out

    def objects(self, name: str) -> list[dict]:
        """The objects of a set, those of the sets inside it included."""
        if name not in self._sets:
            kind, body, cls, _ = self.where[name]
            if kind == "object":
                self._sets[name] = [self.object(cls, body[1:-1])]
            else:
                parts = [p for p in _split(body[1:-1], ("|", ",")) if p != ["..."]]
                self._sets[name] = [o for p in parts for o in (
                    [self.object(cls, p[1:-1])] if p[0] == "{" else self.objects(p[0]))]
        return self._sets[name]

    # -- types ------------------------------------------------------------------
    def type_at(self, name: str):
        """The definition of a type."""
        if name not in self.where and name in self.known:
            return self.known[name]
        body = self.where[name][1]
        p = _Parser(self, body, {})
        t = p.type()
        if p.i != len(body):
            raise ValueError(f"{name}: cannot read {' '.join(body[p.i:p.i + 8])}")
        return t

    def template(self, name: str, actual: list, env: dict):
        """A parameterised type with its actual parameters."""
        _, body, _, params = self.where[name]
        if len(actual) != len(params):
            raise ValueError(f"{name} has {len(params)} parameters")
        inner = {}
        for p, a in zip(params, actual):
            if len(p) == 3 and p[0] == "INTEGER":                       # INTEGER : lowerBound
                inner[p[2]] = self.value(int(a[0]) if a[0].isdigit() else a[0], env)
            elif len(p) == 3:                                           # CLASS : IEsSetParam, given as {Set}
                inner[p[2]] = env.get(a[1], a[1]) if a[0] == "{" else env.get(a[0], a[0])
            else:
                inner[p[0]] = _Parser(self, a, env).type()
        t = _Parser(self, body, inner).type()
        return ["f", *t[1:]] if _CONTAINER.match(name) and t[0] == "l" and t[3][0] == "x" else t

    def element(self, members: list) -> list:
        """A SEQUENCE {identifier, criticality, value} whose parts are fields
        of a class, tied together by a set of objects."""
        parts = {m[1][2]: m[1] for m in members}
        fields, _ = self.fields(members[0][1][1])
        key = next(f for f, m in parts.items() if not m[4])               # not tied to another field: the identifier
        crit = next(f for f in parts if fields[f] and f != key)
        value = next(f for f in parts if fields[f] is None)
        if [m[1][2] for m in members] != [key, crit, value]:
            raise ValueError("only elements made of identifier, criticality and value can be read")
        top = self.finish(_Parser(self, fields[key], {}).type())
        names = self.finish(_Parser(self, fields[crit], {}).type())
        rows = []
        for o in self.objects(members[0][1][3]):
            if value in o:
                ident = o[key]
                rows.append([re.sub("^id-", "", ident), self.value(int(ident) if ident.isdigit() else ident, {}),
                             o.get(crit, "ignore"), o[value], o.get("&presence", "")])
        return ["x", self.resolved(top)[2], self.resolved(names)[1], rows]

    def resolved(self, t):
        while isinstance(t, str):
            t = self.finish(self.type_at(t))
        return t

    def finish(self, t):
        """Replace the names of constants in constraints by their values and
        sequences of class fields by protocol elements."""
        if isinstance(t, str):
            return t
        if t[0] == "x":
            return [*t[:3], [[*r[:3], self.finish(r[3]), r[4]] for r in t[3]]]
        if t[0] in "tolpf" and len(t) > 3:
            return [*t[:3], None if t[3] is None else self.finish(t[3]), *t[4:]]
        if t[0] in "sc":
            def one(m):
                return ["[[", [one(x) for x in m[1]]] if m[0] == "[[" else [m[0], self.finish(m[1]), *m[2:]]
            return [t[0]] + [[one(m) for m in part] for part in t[1:]]
        return t


class _Parser:
    """Recursive descent over the tokens of one definition. ``env`` holds
    the actual parameters inside a parameterised type."""

    def __init__(self, unit: _Compiler, tok: list, env: dict, i: int = 0):
        self.unit, self.tok, self.env, self.i = unit, tok, env, i

    def peek(self, k: int = 0) -> str:
        return self.tok[self.i + k] if self.i + k < len(self.tok) else ""

    def next(self) -> str:
        self.i += 1
        if self.i > len(self.tok):
            raise ValueError(f"the definition ends early: {' '.join(self.tok[-12:])}")
        return self.tok[self.i - 1]

    def take(self, *want):
        for w in want:
            got = self.next()
            if got != w:
                raise ValueError(f"expected {w!r}, found {got!r} after {self.before()}")

    def before(self) -> str:
        """The tokens in front of the last one, for an error message."""
        return " ".join(self.tok[max(self.i - 13, 0):self.i - 1])

    def group(self) -> list:
        """The tokens inside a pair of braces."""
        a = self.i
        self.i = _close(self.tok, a) + 1
        return self.tok[a + 1:self.i - 1]

    def number(self):
        t = self.next()
        return self.unit.value(int(t) if re.fullmatch(r"-?\d+", t) else t, self.env)

    def bounds(self) -> list:
        """``lo..hi`` or a single value, with 1 when an extension marker
        follows."""
        lo = hi = self.number()
        if self.peek() == "..":
            self.next()
            hi = self.number()
        if self.peek() != ",":
            return [lo, hi]
        self.take(",", "...")
        return [lo, hi, 1]

    def constraint(self) -> tuple:
        """What stands in parentheses: ``(what, values)``."""
        self.take("(")
        kind = self.peek()
        if kind == "SIZE":
            self.take("SIZE", "(")
            v = self.bounds()
            self.take(")")
            if self.peek() == ",":                                      # (SIZE (..), ...)
                self.take(",", "...")
                v = [*v[:2], 1]
        elif kind == "CONTAINING":
            self.next()
            v = self.type()
        elif kind == "{":
            v = self.group()
            kind = "SET"
            if self.peek() == "{":                                      # {Set}{@field}
                self.group()
                kind = "TIED"
        else:
            kind, v = "VALUE", self.bounds()
        self.take(")")
        return kind, v

    def string(self, code: str) -> list:
        """A string type with its size, contents and extension marker."""
        if self.peek() == "{":
            self.group()                                               # names of bits
        lo = hi = inner = None
        more = 0
        while self.peek() == "(":
            kind, v = self.constraint()
            if kind == "CONTAINING":
                inner = v
            elif kind == "SIZE":
                lo, hi, more = v[0], v[1], len(v) > 2
            else:
                raise ValueError(f"constraint {kind} on a string")
        t = [code] if lo is None and inner is None else [code, lo, hi]
        return t + ([inner] if inner is not None or more else []) + ([1] if more else [])

    def type(self):
        t = self.next()
        if t == "[":                                                    # a tag does not change the encoding
            while self.next() != "]":
                pass
            if self.peek() in ("IMPLICIT", "EXPLICIT"):
                self.next()
            t = self.next()
        if t in ("SEQUENCE", "SET") and self.peek() in ("(", "OF"):
            size = [None, None]
            if self.peek() == "(":
                _, size = self.constraint()
            elif self.peek() == "SIZE":
                raise ValueError("SIZE without parentheses")
            self.take("OF")
            return ["l", *size[:2], self.type()] + ([1] if len(size) > 2 else [])
        if t in ("SEQUENCE", "CHOICE"):
            return self.members("s" if t == "SEQUENCE" else "c")
        if t == "ENUMERATED":
            return self.enumerated()
        if t == "INTEGER":
            if self.peek() == "{":
                self.group()                                           # names of values
            return ["i", *self.constraint()[1]] if self.peek() == "(" else ["i"]
        if t in ("BIT", "OCTET"):
            self.take("STRING")
            return self.string("t" if t == "BIT" else "o")
        if t in _STRINGS:
            return self.string(_STRINGS[t]) if t != "UTF8String" else self.string("u")[:1]
        if t in ("BOOLEAN", "NULL", "REAL"):
            return [{"BOOLEAN": "b", "NULL": "n", "REAL": "r"}[t]]
        if t in self.env:
            return self.env[t]
        if not t[0].isupper() or t in ("SET", "OBJECT", "ANY", "EXTERNAL"):
            raise ValueError(f"{t!r} is not a type that can be read, after {self.before()}")
        if self.peek() == ".":                                          # CLASS.&field ({Set}{@id})
            self.next()
            field = self.next()
            kind, v = self.constraint()
            return ["&", t, field, self.env.get(v[0], v[0]), kind == "TIED"]
        if self.peek() == "{":
            return self.unit.template(t, _split(self.group()), self.env)
        if self.peek() == "(":
            kind, v = self.constraint()
            inner = self.unit.type_at(t)
            if isinstance(inner, str) or inner[0] not in ("i" if kind == "VALUE" else "top"):
                raise ValueError(f"constraint on {t}")
            return [inner[0], *v] if kind == "VALUE" else [inner[0], *v[:2]] + ([None, 1] if len(v) > 2 else [])
        return t

    def enumerated(self) -> list:
        root, ext = [], None
        for part in _split(self.group()):
            if part == ["..."]:
                ext = []
                continue
            number = int(part[2]) if len(part) > 2 else None              # name(5)
            (root if ext is None else ext).append((part[0], number))
        if any(n is not None for _, n in root):
            if any(n is None for _, n in root):
                raise ValueError("an enumeration that numbers only some of its values")
            root.sort(key=lambda p: p[1])
        return ["e", " ".join(n for n, _ in root)] + ([] if ext is None else [" ".join(n for n, _ in ext)])

    def member(self, choice: bool) -> list:
        m = [self.next(), self.type()]
        if not choice and self.peek() == "OPTIONAL":
            self.next()
            m.append(1)
        elif not choice and self.peek() == "DEFAULT":
            self.next()
            x = self.next()
            if x == "{":                                                # only the empty list
                self.take("}")
            m += [2, int(x) if re.fullmatch(r"-?\d+", x) else {"TRUE": True, "FALSE": False, "{": []}.get(x, x)]
        return m

    def members(self, kind: str) -> list:
        """Body of a SEQUENCE or CHOICE: root members, then, when there is
        an extension marker, a list of additions, each a member or a list
        of members (a ``[[ ]]`` group). What follows a second marker is part
        of the root again."""
        self.take("{")
        root, ext, ended = [], None, False
        while self.peek() != "}":
            t = self.peek()
            if t == ",":
                self.next()
            elif t == "...":
                self.next()
                ext, ended = ([], False) if ext is None else (ext, True)
            elif t == "[[":
                self.next()
                group = []
                while self.peek() != "]]":
                    if self.peek() == ",":
                        self.next()
                    else:
                        group.append(self.member(kind == "c"))
                self.next()
                ext.append(["[[", group])
            else:
                (root if ext is None or ended else ext).append(self.member(kind == "c"))
        self.take("}")
        if kind == "s" and ext is None and root and all(m[1][0] == "&" for m in root):
            return self.unit.element(root)
        return [kind, root] + ([] if ext is None else [ext])


def _close(tok: list, i: int) -> int:
    """Index of the brace that closes the one at ``i``."""
    depth = 0
    for k in range(i, len(tok)):
        depth += (tok[k] == "{") - (tok[k] == "}")
        if not depth:
            return k
    raise ValueError(f"no end of the braces after {' '.join(tok[i:i + 8])}")


def _split(tok: list, by=(",",)) -> list[list]:
    """The parts between commas that are not inside braces or
    parentheses."""
    out, depth = [[]], 0
    for x in tok:
        depth += (x in "{([") - (x in "})]")
        if x in by and not depth:
            out.append([])
        else:
            out[-1].append(x)
    return [p for p in out if p]


def _references(t) -> set:
    """Names of the types that a type uses."""
    if isinstance(t, str):
        return {t}
    if t[0] == "x":
        return set().union(*(_references(r[3]) for r in t[3])) if t[3] else set()
    if t[0] in "tolf" and len(t) > 3 and t[3] is not None:
        return _references(t[3])
    if t[0] in "sc":
        return {r for part in t[1:] for m in part for x in (m[1] if m[0] == "[[" else [m]) for r in _references(x[1])}
    return set()
