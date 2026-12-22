"""The message format of the control plane: unaligned packed encoding rules
(UPER, ITU-T X.691) for every message and information element of TS 38.331
V19.5.0.

:func:`rrc_encode` and :func:`rrc_decode` turn Python values into the bits a
real network sends and back; :func:`rrc_describe` shows the definition of a
type. The definitions are read from the ASN.1 of the specification by
``tools/extract_rrc_asn1.py`` (2820 types: the modules NR-RRC-Definitions,
PC5-RRC-Definitions and NR-InterNodeDefinitions, and the two UE variables
that are encoded for an integrity code).

Values: a SEQUENCE is a dict (absent fields are left out), a CHOICE a dict
with one key, a SEQUENCE OF a list, an ENUMERATED its name, a BIT STRING a
string of 0 and 1, an OCTET STRING bytes, NULL None. An OCTET STRING that
contains another message takes that message's value (or its bytes) and
decodes to the value.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from importlib import resources

__all__ = ["Asn1", "rrc_asn1", "rrc_encode", "rrc_decode", "rrc_describe"]


def _length(n: int) -> str:
    """Length determinant without constraint (X.691 Clause 11.9)."""
    if n < 128:
        return f"0{n:07b}"
    if n < 16384:
        return f"10{n:014b}"
    raise ValueError("more than 16383 items")


def _small(n: int) -> str:
    """Normally small non-negative number (Clause 11.6)."""
    if n < 64:
        return f"0{n:06b}"
    k = (n.bit_length() + 7) // 8
    return "1" + _length(k) + f"{n:0{8 * k}b}"


def _whole(n: int, lo: int, hi: int) -> str:
    """Constrained whole number (Clause 11.5)."""
    if not lo <= n <= hi:
        raise ValueError(f"{n} is outside {lo}..{hi}")
    k = (hi - lo).bit_length()
    return f"{n - lo:0{k}b}" if k else ""


def _octets(data: bytes) -> str:
    """A length determinant and the octets, in fragments of 16K when
    needed."""
    out = []
    while len(data) >= 16384:
        k = min(len(data) // 16384, 4)
        out.append(f"11{k:06b}" + _bits(data[:k * 16384]))
        data = data[k * 16384:]
    return "".join(out) + _length(len(data)) + _bits(data)


def _bits(data: bytes) -> str:
    return f"{int.from_bytes(data, 'big'):0{8 * len(data)}b}" if data else ""


def _pack(bits: str) -> bytes:
    """Bits padded with zeros to whole octets, at least one."""
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b"\0"


class _At(ValueError):
    """An error in a value, with the path to its place."""

    def __init__(self, path: str, what):
        super().__init__(f"{path}: {what}")
        self.path, self.what = path, what


class _Reader:
    def __init__(self, data: bytes):
        self.b, self.p = _bits(data), 0

    def take(self, n: int) -> str:
        p = self.p
        self.p = p + n
        if self.p > len(self.b):
            raise ValueError("the message ends early")
        return self.b[p:self.p]

    def number(self, n: int) -> int:
        return int(self.take(n), 2) if n else 0

    def whole(self, lo: int, hi: int) -> int:
        return lo + self.number((hi - lo).bit_length())

    def small(self) -> int:
        return self.number(8 * self.length()) if self.number(1) else self.number(6)

    def length(self) -> int:
        if not self.number(1):
            return self.number(7)
        if self.number(1):
            raise ValueError("more than 16383 items")
        return self.number(14)

    def octets(self) -> bytes:
        out = b""
        while self.b[self.p:self.p + 2] == "11":
            k = self.number(8) & 63
            out += self.raw(k * 16384)
        return out + self.raw(self.length())

    def raw(self, n: int) -> bytes:
        return int(self.take(8 * n), 2).to_bytes(n, "big") if n else b""


class Asn1:
    """Encoder and decoder for a table of ASN.1 types (see
    ``tools/extract_rrc_asn1.py`` for its format)."""

    def __init__(self, table: dict):
        self.types, self.constants, self.source = table["types"], table.get("constants", {}), table.get("source", "")
        self._enum: dict = {}

    # -- the definitions ------------------------------------------------------
    def member(self, name: str, *path):
        """The type at ``path`` (field names, SetupRelease passed through)
        inside type ``name``: a type name or a table entry."""
        t = name
        for field in path:
            for _ in range(2):
                while isinstance(t, str):
                    t = self._type(t)
                members = {m[0]: m[1] for part in t[1:] for m in _flat(part)} if t[0] in "sc" else {}
                if field in members or set(members) != {"release", "setup"}:
                    break
                t = members["setup"]
            if field not in members:
                raise ValueError(f"{name} has no {field!r} at {'.'.join(path)}")
            t = members[field]
        return t

    def enumeration(self, name: str, *path) -> list[str]:
        """The values of the ENUMERATED type at ``path`` inside type
        ``name``, without spares."""
        t = self.member(name, *path)
        while isinstance(t, str) or (t[0] == "c" and [m[0] for m in t[1]] == ["release", "setup"]):
            t = self._type(t) if isinstance(t, str) else t[1][1][1]
        if t[0] != "e":
            raise ValueError(f"{'.'.join((name, *path))} is not an enumeration")
        return [x for part in t[1:] for x in part.split() if not re.fullmatch(r"spare\d*", x)]

    # -- encoding -----------------------------------------------------------
    def encode(self, name: str, value) -> bytes:
        """Complete encoding of ``value`` as type ``name``: whole octets."""
        return _pack(self._field(name, name, value))

    def _enc(self, t, v) -> str:
        while isinstance(t, str):
            t = self._type(t)
        return getattr(self, "_enc_" + t[0])(t, v)

    def _type(self, name: str):
        try:
            return self.types[name]
        except KeyError:
            raise ValueError(f"no type {name!r}") from None

    def _field(self, name: str, t, v) -> str:
        """Encode a member; errors name the path to it."""
        try:
            return self._enc(t, v)
        except _At as e:
            raise _At(f"{name}.{e.path}", e.what) from None
        except (ValueError, TypeError, AttributeError) as e:
            raise _At(name, e) from None

    def _enc_b(self, t, v):
        return "1" if v else "0"

    def _enc_n(self, t, v):
        return ""

    def _enc_i(self, t, v):
        return _whole(int(v), t[1], t[2])

    def _index(self, t):
        """Names of an ENUMERATED -> index, for its root and additions."""
        k = id(t)
        if k not in self._enum:
            self._enum[k] = [{x: i for i, x in enumerate(names.split())} for names in t[1:]]
        return self._enum[k]

    def _enc_e(self, t, v):
        maps = self._index(t)
        if v in maps[0]:
            return ("0" if len(maps) > 1 else "") + _whole(maps[0][v], 0, len(maps[0]) - 1)
        if len(maps) > 1 and v in maps[1]:
            return "1" + _small(maps[1][v])
        raise ValueError(f"{v!r} is not one of {' '.join(t[1:])}")

    def _count(self, t, n: int, what: str) -> str:
        """Length of a string or list with the size constraint ``t[1:3]``."""
        lo, hi = t[1:3] if len(t) > 2 and t[1] is not None else (0, math.inf)
        if not lo <= n <= hi:
            raise ValueError(f"{n} {what}, allowed are {lo} to {hi}")
        return "" if lo == hi < 65536 else _whole(n, lo, hi) if hi < 65536 else _length(n)

    def _enc_t(self, t, v):
        if v.strip("01"):
            raise ValueError("a BIT STRING is written as 0 and 1")
        return self._count(t, len(v), "bits") + v

    def _enc_o(self, t, v):
        if len(t) > 3 and not isinstance(v, (bytes, bytearray)):
            v = _pack(self._enc(t[3], v))
        v = bytes(v)
        return self._count(t, len(v), "octets") + _bits(v) if len(t) == 3 else _octets(v)

    def _enc_l(self, t, v):
        out = [self._count(t, len(v), "elements")]
        out += [self._field(f"[{i}]", t[3], x) for i, x in enumerate(v)]
        return "".join(out)

    def _enc_c(self, t, v):
        (name, x), = v.items()
        root = t[1]
        for i, m in enumerate(root):
            if m[0] == name:
                return ("0" if len(t) > 2 else "") + _whole(i, 0, len(root) - 1) + self._field(name, m[1], x)
        for i, m in enumerate(_flat(t[2]) if len(t) > 2 else ()):
            if m[0] == name:
                return "1" + _small(i) + _octets(_pack(self._field(name, m[1], x)))
        names = ", ".join(m[0] for m in root + (_flat(t[2]) if len(t) > 2 else []))
        raise ValueError(f"{name!r} is not one of {names}")

    def _enc_s(self, t, v):
        known = {m[0] for m in t[1]}
        out = []
        if len(t) > 2:
            known |= {m[0] for m in _flat(t[2])}
            add = [self._addition(m, v) for m in t[2]]
            more = any(a is not None for a in add)
            out.append("1" if more else "0")
        if not known.issuperset(v):
            raise ValueError(f"no field {sorted(set(v) - known)[0]!r}")
        out.append(self._members(t[1], v))
        if len(t) > 2 and more:
            out.append(_small(len(add) - 1) if len(add) <= 64 else "1" + _length(len(add)))
            out.append("".join("0" if a is None else "1" for a in add))
            out += [_octets(_pack(a)) for a in add if a is not None]
        return "".join(out)

    def _members(self, members, v) -> str:
        head, body = [], []
        for m in members:
            name, there = m[0], m[0] in v
            if len(m) > 2:
                there = there and not (m[2] == 2 and v[name] == m[3])
                head.append("1" if there else "0")
            elif not there:
                raise ValueError(f"field {name!r} is missing")
            if there:
                body.append(self._field(name, m[1], v[name]))
        return "".join(head + body)

    def _addition(self, m, v) -> str | None:
        """An extension addition or an addition group; None when absent."""
        if m[0] == "[[":
            return self._members(m[1], v) if any(x[0] in v for x in m[1]) else None
        return self._field(m[0], m[1], v[m[0]]) if m[0] in v else None

    # -- decoding -------------------------------------------------------------
    def decode(self, name: str, data: bytes):
        """The value of a complete encoding. Additions of later versions are
        skipped."""
        return self._dec(name, _Reader(bytes(data)))

    def _dec(self, t, r):
        while isinstance(t, str):
            t = self._type(t)
        return getattr(self, "_dec_" + t[0])(t, r)

    def _dec_b(self, t, r):
        return r.take(1) == "1"

    def _dec_n(self, t, r):
        return None

    def _dec_i(self, t, r):
        return r.whole(t[1], t[2])

    def _dec_e(self, t, r):
        ext = len(t) > 2 and r.number(1)
        names = t[2 if ext else 1].split()
        i = r.small() if ext else r.whole(0, len(names) - 1)
        if i < len(names):
            return names[i]
        if ext:
            return f"unknown{i}"
        raise ValueError("an enumerated value is out of range")

    def _size(self, t, r) -> int:
        if len(t) > 2 and t[1] is not None and t[2] < 65536:
            return r.whole(t[1], t[2])
        return r.length()

    def _dec_t(self, t, r):
        return r.take(self._size(t, r))

    def _dec_o(self, t, r):
        if len(t) == 3:
            return r.raw(self._size(t, r))
        data = r.octets()
        return self._dec(t[3], _Reader(data)) if len(t) > 3 else data

    def _dec_l(self, t, r):
        return [self._dec(t[3], r) for _ in range(self._size(t, r))]

    def _dec_c(self, t, r):
        if len(t) > 2 and r.number(1):
            i, data, more = r.small(), r.octets(), _flat(t[2])
            return {more[i][0]: self._dec(more[i][1], _Reader(data))} if i < len(more) else {f"unknown{i}": data}
        i = r.whole(0, len(t[1]) - 1)
        if i >= len(t[1]):
            raise ValueError("a choice is out of range")
        return {t[1][i][0]: self._dec(t[1][i][1], r)}

    def _dec_s(self, t, r):
        more = len(t) > 2 and r.number(1)
        out: dict = {}
        self._read(t[1], r, out)
        if more:
            n = r.length() if r.number(1) else r.number(6) + 1
            for i, there in enumerate(r.take(n)):
                if there == "0":
                    continue
                sub = _Reader(r.octets())
                if i >= len(t[2]):
                    continue
                m = t[2][i]
                if m[0] == "[[":
                    self._read(m[1], sub, out)
                else:
                    out[m[0]] = self._dec(m[1], sub)
        return out

    def _read(self, members, r, out: dict):
        there = r.take(sum(len(m) > 2 for m in members))
        k = 0
        for m in members:
            if len(m) > 2:
                k += 1
                if there[k - 1] == "0":
                    if m[2] == 2:
                        out[m[0]] = m[3]
                    continue
            out[m[0]] = self._dec(m[1], r)

    # -- help -------------------------------------------------------------------
    def describe(self, name: str, depth: int = 1) -> str:
        """The definition of a type as text; ``depth``: levels of nesting to
        write out."""
        return f"{name} ::= " + self._text(self._type(name), depth, 0)

    def _text(self, t, depth, pad) -> str:
        if isinstance(t, str):
            return t
        k, sp = t[0], "    " * (pad + 1)
        if k in "bn":
            return "BOOLEAN" if k == "b" else "NULL"
        if k == "i":
            return f"INTEGER ({t[1]}..{t[2]})"
        if k == "e":
            names = t[1].split() + (["...", *t[2].split()] if len(t) > 2 else [])
            return "ENUMERATED {" + ", ".join(names) + "}"
        size = f"{t[1]}" if len(t) > 2 and t[1] == t[2] else f"{t[1]}..{t[2]}" if len(t) > 2 else ""
        if k in "to":
            inner = f" (SIZE ({size}))" if size else ""
            if len(t) > 3:
                inner = f" (CONTAINING {self._text(t[3], depth, pad)})"
            return ("BIT" if k == "t" else "OCTET") + " STRING" + inner
        if k == "l":
            return f"SEQUENCE (SIZE ({size})) OF " + self._text(t[3], depth, pad)
        word = "SEQUENCE" if k == "s" else "CHOICE"
        if depth <= 0:
            return word + " {..}"
        lines = []
        for part, members in enumerate(t[1:]):
            if part:
                lines.append(sp + "...")
            for m in _flat(members):
                end = "" if len(m) < 3 else " OPTIONAL" if m[2] == 1 else f" DEFAULT {m[3]}"
                lines.append(f"{sp}{m[0]}: {self._text(m[1], depth - 1, pad + 1)}{end}")
        return word + " {\n" + ",\n".join(lines) + "\n" + "    " * pad + "}"


def _flat(additions) -> list:
    """Extension additions with the members of ``[[ ]]`` groups in line."""
    return [x for m in additions for x in (m[1] if m[0] == "[[" else [m])]


@lru_cache(maxsize=1)
def rrc_asn1() -> Asn1:
    """The codec for TS 38.331 V19.5.0 (loaded once)."""
    f = resources.files("propagon.stack") / "data" / "rrc_asn1.json"
    return Asn1(json.loads(f.read_text()))


def rrc_encode(name: str, value) -> bytes:
    """Encode ``value`` as the TS 38.331 type ``name``, for example
    ``"UL-CCCH-Message"`` or ``"SIB1"``."""
    return rrc_asn1().encode(name, value)


def rrc_decode(name: str, data: bytes):
    """The value in ``data``, an encoding of the TS 38.331 type ``name``."""
    return rrc_asn1().decode(name, data)


def rrc_describe(name: str, depth: int = 1) -> str:
    """The definition of the TS 38.331 type ``name`` as text."""
    return rrc_asn1().describe(name, depth)
