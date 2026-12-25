"""ASN.1 messages of the control protocols: the packed encoding rules of
ITU-T X.691 (02/2021), unaligned (UPER, used by RRC) and aligned (APER, used
by E2AP and the other protocols between network nodes).

:class:`Asn1` turns Python values into the bits a real network sends and
back, for a table of types. The table of TS 38.331 V19.5.0 comes with
Propagon (:func:`rrc_encode`, :func:`rrc_decode`, :func:`rrc_describe`; 2820
types: the modules NR-RRC-Definitions, PC5-RRC-Definitions and
NR-InterNodeDefinitions, and the two UE variables that are encoded for an
integrity code), as do those of the O-RAN E2 interface
(:mod:`propagon.oran`). :func:`propagon.stack.asn1c.compile_asn1` makes a
table from the ASN.1 text of any other protocol.

Values: a SEQUENCE is a dict (absent fields are left out), a CHOICE a dict
with one key, a SEQUENCE OF a list, an ENUMERATED its name, a BIT STRING a
string of 0 and 1, an OCTET STRING bytes, a character string text, NULL None.
An OCTET STRING that contains another message takes that message's value (or
its bytes) and decodes to the value. A container of protocol elements (an
identifier, a criticality and a value each, as in E2AP and NGAP) is a dict
from the names of the elements to their values.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from importlib import resources

__all__ = ["Asn1", "rrc_asn1", "rrc_encode", "rrc_decode", "rrc_describe"]


# Encodings are strings of 0 and 1. In the aligned variant a "|" (the argument
# ``a``, empty in the unaligned one) stands where an octet has to begin;
# _pack fills up the octet before it.
def _length(n: int, a: str = "") -> str:
    """Length determinant without constraint (X.691 Clause 11.9)."""
    if n < 128:
        return f"{a}0{n:07b}"
    if n < 16384:
        return f"{a}10{n:014b}"
    raise ValueError("more than 16383 items")


def _small(n: int, a: str = "") -> str:
    """Normally small non-negative number (Clause 11.6)."""
    return f"0{n:06b}" if n < 64 else "1" + _semi(n, a)


def _semi(n: int, a: str = "") -> str:
    """Whole number without an upper bound, counted from the lower one, with
    its length (Clause 11.7)."""
    k = max((n.bit_length() + 7) // 8, 1)
    return _length(k, a) + f"{n:0{8 * k}b}"


def _signed(n: int, a: str = "") -> str:
    """Whole number without bounds, with its length (Clause 11.8)."""
    k = (n if n >= 0 else ~n).bit_length() // 8 + 1
    return _length(k, a) + _bits(n.to_bytes(k, "big", signed=True))


def _whole(n: int, lo: int, hi: int, a: str = "") -> str:
    """Constrained whole number (Clause 11.5)."""
    if not lo <= n <= hi:
        raise ValueError(f"{n} is outside {lo}..{hi}")
    k = (hi - lo).bit_length()
    if not a or hi - lo < 255:
        return f"{n - lo:0{k}b}" if k else ""
    if hi - lo < 65536:                                              # one or two whole octets
        return f"{a}{n - lo:0{8 if hi - lo == 255 else 16}b}"
    size = max(((n - lo).bit_length() + 7) // 8, 1)                  # Clause 13.2.6 a: as short as possible
    return _whole(size, 1, (k + 7) // 8, a) + f"{a}{n - lo:0{8 * size}b}"


def _octets(data: bytes, a: str = "") -> str:
    """A length determinant and the octets, in fragments of 16K when
    needed."""
    out = []
    while len(data) >= 16384:
        k = min(len(data) // 16384, 4)
        out.append(f"{a}11{k:06b}" + _bits(data[:k * 16384]))
        data = data[k * 16384:]
    return "".join(out) + _length(len(data), a) + _bits(data)


def _bits(data: bytes) -> str:
    return f"{int.from_bytes(data, 'big'):0{8 * len(data)}b}" if data else ""


def _pack(bits: str) -> bytes:
    """Bits padded with zeros to whole octets, at least one."""
    if "|" in bits:
        *head, tail = bits.split("|")
        bits = "".join(p + "0" * (-len(p) % 8) for p in head) + tail
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b"\0"


def _real(x: float) -> bytes:
    """Contents octets of a REAL (X.690 Clauses 8.5 and 11.3): binary, with
    an odd mantissa."""
    x = float(x)
    if x == 0:
        return b"" if math.copysign(1, x) > 0 else b"\x43"
    if not math.isfinite(x):
        return b"\x42" if x != x else b"\x40" if x > 0 else b"\x41"
    m, d = abs(x).as_integer_ratio()                                  # d is a power of 2
    e = (m & -m).bit_length() - d.bit_length()
    m //= m & -m
    k = (e if e >= 0 else ~e).bit_length() // 8 + 1
    return bytes([0x80 | (x < 0) << 6 | k - 1]) + e.to_bytes(k, "big", signed=True) + m.to_bytes(
        (m.bit_length() + 7) // 8, "big")


def _read_real(data: bytes) -> float:
    if not data:
        return 0.0
    h = data[0]
    if not h & 0x80:                                                  # special values and decimal numbers
        return {0x40: math.inf, 0x41: -math.inf, 0x42: math.nan, 0x43: -0.0}[h] if h & 0x40 else float(
            data[1:].decode("ascii").replace(",", "."))
    k, p = (h & 3) + 1, 1
    if k == 4:
        k, p = data[1], 2
    e = int.from_bytes(data[p:p + k], "big", signed=True) * {0: 1, 1: 3, 2: 4}[h >> 4 & 3] + (h >> 2 & 3)
    m = int.from_bytes(data[p + k:], "big")
    return math.ldexp(-m if h & 0x40 else m, e)


class _At(ValueError):
    """An error in a value, with the path to its place."""

    def __init__(self, path: str, what):
        super().__init__(f"{path}: {what}")
        self.path, self.what = path, what


class _Reader:
    def __init__(self, data: bytes, aligned: bool = False):
        self.b, self.p, self.aligned = _bits(data), 0, aligned

    def align(self):
        """Go to the next octet, in the aligned variant."""
        if self.aligned:
            self.p += -self.p % 8

    def take(self, n: int) -> str:
        p = self.p
        self.p = p + n
        if self.p > len(self.b):
            raise ValueError("the message ends early")
        return self.b[p:self.p]

    def number(self, n: int) -> int:
        return int(self.take(n), 2) if n else 0

    def whole(self, lo: int, hi: int) -> int:
        k = (hi - lo).bit_length()
        if self.aligned and hi - lo >= 255:
            if hi - lo < 65536:
                k = 8 if hi - lo == 255 else 16
            else:
                k = 8 * self.whole(1, (k + 7) // 8)
            self.align()
        n = lo + self.number(k)
        if n > hi:
            raise ValueError(f"{n} is outside {lo}..{hi}")
        return n

    def small(self) -> int:
        return self.number(8 * self.length()) if self.number(1) else self.number(6)

    def length(self) -> int:
        self.align()
        if not self.number(1):
            return self.number(7)
        if self.number(1):
            raise ValueError("more than 16383 items")
        return self.number(14)

    def octets(self) -> bytes:
        out = b""
        self.align()
        while self.b[self.p:self.p + 2] == "11":
            k = self.number(8) & 63
            out += self.raw(k * 16384)
        return out + self.raw(self.length())

    def raw(self, n: int) -> bytes:
        return int(self.take(8 * n), 2).to_bytes(n, "big") if n else b""

    def signed(self) -> int:
        return int.from_bytes(self.raw(self.length()), "big", signed=True)

    def sub(self, data: bytes) -> "_Reader":
        """Reader for an encoding inside this one."""
        return _Reader(data, self.aligned)


class Asn1:
    """Encoder and decoder for a table of ASN.1 types (its format is
    described at :func:`propagon.stack.asn1c.compile_asn1`).

    Parameters
    ----------
    table: dict
        ``types`` and, if wanted, ``constants`` and ``source``.
    aligned: bool
        The aligned variant of the packed encoding rules (E2AP, NGAP, XnAP,
        F1AP), otherwise the unaligned one (RRC). Default: what the table
        says (``aligned``), else unaligned.
    """

    def __init__(self, table: dict, aligned: bool | None = None):
        self.types, self.constants, self.source = table["types"], table.get("constants", {}), table.get("source", "")
        self.aligned = bool(table.get("aligned", False) if aligned is None else aligned)
        self._a, self._enum = "|" if self.aligned else "", {}

    # -- the definitions ------------------------------------------------------
    def member(self, name: str, *path):
        """The type at ``path`` (field names, SetupRelease passed through)
        inside type ``name``: a type name or a table entry."""
        t = name
        for field in path:
            for _ in range(2):
                while isinstance(t, str):
                    t = self._type(t)
                members = _members(t)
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
        v = int(v)
        lo, hi = t[1:3] if len(t) > 2 else (None, None)
        if len(t) > 3:                                               # an extension marker: values outside are allowed
            if not lo <= v <= hi:
                return "1" + _signed(v, self._a)
            return "0" + _whole(v, lo, hi, self._a)
        if lo is None:
            return _signed(v, self._a)
        if hi is None:
            if v < lo:
                raise ValueError(f"{v} is below {lo}")
            return _semi(v - lo, self._a)
        return _whole(v, lo, hi, self._a)

    def _enc_r(self, t, v):
        return _octets(_real(v), self._a)

    def _index(self, t):
        """Names of an ENUMERATED -> index, for its root and additions."""
        k = id(t)
        if k not in self._enum:
            self._enum[k] = [{x: i for i, x in enumerate(names.split())} for names in t[1:]]
        return self._enum[k]

    def _enc_e(self, t, v):
        maps = self._index(t)
        if v in maps[0]:
            return ("0" if len(maps) > 1 else "") + _whole(maps[0][v], 0, len(maps[0]) - 1, self._a)
        if len(maps) > 1 and v in maps[1]:
            return "1" + _small(maps[1][v], self._a)
        raise ValueError(f"{v!r} is not one of {' '.join(t[1:])}")

    def _count(self, t, n: int, what: str) -> str:
        """Length of a string or list with the size constraint ``t[1:3]``;
        ``t[4]`` is set when the constraint has an extension marker."""
        lo, hi = t[1:3] if len(t) > 2 and t[1] is not None else (0, math.inf)
        more = ""
        if len(t) > 4 and t[4]:
            if not lo <= n <= hi:
                return "1" + _length(n, self._a)
            more = "0"
        if not lo <= n <= hi:
            raise ValueError(f"{n} {what}, allowed are {lo} to {hi}")
        return more + ("" if lo == hi < 65536 else _whole(n, lo, hi, self._a) if hi < 65536 else _length(n, self._a))

    def _string(self, t, n: int, what: str, bits: str) -> str:
        """Length and contents of a string of ``n`` units."""
        return self._count(t, n, what) + (self._a if self._apart(t, n, len(bits)) else "") + bits

    @staticmethod
    def _apart(t, n: int, bits: int) -> bool:
        """Whether the contents of a string begin a new octet in the aligned
        variant: not when they are empty, nor when they have a fixed length
        of up to 16 bits (Clauses 16, 17 and 30.5)."""
        if n and len(t) > 2 and t[1] is not None and t[1] <= n <= t[2]:
            return bits > 16 if t[1] == t[2] else t[0] != "p" or t[2] * bits // n >= 16
        return bits > 0

    def _enc_t(self, t, v):
        if v.strip("01"):
            raise ValueError("a BIT STRING is written as 0 and 1")
        return self._string(t, len(v), "bits", v)

    def _enc_o(self, t, v):
        if len(t) > 3 and t[3] is not None and not isinstance(v, (bytes, bytearray)):
            v = _pack(self._enc(t[3], v))
        v = bytes(v)
        return self._string(t, len(v), "octets", _bits(v)) if len(t) > 2 and t[1] is not None else _octets(v, self._a)

    def _enc_p(self, t, v):
        """PrintableString, VisibleString, IA5String (Clause 30.5)."""
        k = 8 if self.aligned else 7
        bits = "".join(f"{b:0{k}b}" for b in v.encode("ascii"))
        return self._string(t, len(v), "characters", bits)

    def _enc_u(self, t, v):
        return _octets(v.encode(), self._a)                           # UTF8String

    def _enc_x(self, t, v):
        """A protocol element of a container, ``{name: value}``; the value
        alone when only one element is possible."""
        rows = t[3]
        if len(rows) == 1 and not (isinstance(v, dict) and len(v) == 1 and _element_name(next(iter(v)), rows)):
            return self._element(t, rows[0][0], v)
        (name, x), = v.items()
        return self._element(t, name, x)

    def _element(self, t, name: str, x) -> str:
        """Identifier, criticality and value of an element. The identifier
        decides about the type of the value."""
        names = t[2].split()
        for label, key, criticality, inner, _ in t[3]:
            if label == name:
                data = _pack(self._field(name, inner, x))
                break
        else:
            if not _element_name(name, []):
                raise ValueError(f"{name!r} is not one of {', '.join(r[0] for r in t[3])}")
            key, criticality, data = int(name[7:]), x["criticality"], bytes(x["value"])
        return (_whole(key, 0, t[1], self._a) + _whole(names.index(criticality), 0, len(names) - 1, self._a)
                + _octets(data, self._a))

    def _enc_f(self, t, v):
        """A container: elements by name, each at most once."""
        x, place = t[3], {r[0]: i for i, r in enumerate(t[3][3])}
        for r in x[3]:
            if r[4] == "mandatory" and r[0] not in v:
                raise ValueError(f"element {r[0]!r} is missing")
        names = sorted(v, key=lambda k: place.get(k, len(place)))
        return self._count(t, len(names), "elements") + "".join(self._element(x, k, v[k]) for k in names)

    def _enc_l(self, t, v):
        out = [self._count(t, len(v), "elements")]
        out += [self._field(f"[{i}]", t[3], x) for i, x in enumerate(v)]
        return "".join(out)

    def _enc_c(self, t, v):
        (name, x), = v.items()
        root = t[1]
        for i, m in enumerate(root):
            if m[0] == name:
                return ("0" if len(t) > 2 else "") + _whole(i, 0, len(root) - 1, self._a) + self._field(name, m[1], x)
        for i, m in enumerate(_flat(t[2]) if len(t) > 2 else ()):
            if m[0] == name:
                return "1" + _small(i, self._a) + _octets(_pack(self._field(name, m[1], x)), self._a)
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
            out.append(_small(len(add) - 1) if len(add) <= 64 else "1" + _length(len(add), self._a))
            out.append("".join("0" if a is None else "1" for a in add))
            out += [_octets(_pack(a), self._a) for a in add if a is not None]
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
        return self._dec(name, _Reader(bytes(data), self.aligned))

    def _dec(self, t, r):
        while isinstance(t, str):
            t = self._type(t)
        return getattr(self, "_dec_" + t[0])(t, r)

    def _dec_b(self, t, r):
        return r.take(1) == "1"

    def _dec_n(self, t, r):
        return None

    def _dec_i(self, t, r):
        lo, hi = t[1:3] if len(t) > 2 else (None, None)
        if lo is None or len(t) > 3 and r.number(1):
            return r.signed()
        return r.whole(lo, hi) if hi is not None else lo + r.number(8 * r.length())

    def _dec_r(self, t, r):
        return _read_real(r.octets())

    def _dec_e(self, t, r):
        ext = len(t) > 2 and r.number(1)
        names = t[2 if ext else 1].split()
        i = r.small() if ext else r.whole(0, len(names) - 1)
        if i < len(names):
            return names[i]
        if ext:
            return f"unknown{i}"
        raise ValueError("an enumerated value is out of range")

    def _size(self, t, r, bits: int = 0) -> int:
        """Length of a string or list; for a string (``bits`` per unit) the
        reader is then at its contents."""
        if not (len(t) > 4 and t[4] and r.number(1)) and len(t) > 2 and t[1] is not None and t[2] < 65536:
            n = r.whole(t[1], t[2])
        else:
            n = r.length()
        if bits and self._apart(t, n, n * bits):
            r.align()
        return n

    def _dec_t(self, t, r):
        return r.take(self._size(t, r, 1))

    def _dec_o(self, t, r):
        if len(t) > 2 and t[1] is not None:
            data = r.raw(self._size(t, r, 8))
        else:
            data = r.octets()
        return self._dec(t[3], r.sub(data)) if len(t) > 3 and t[3] is not None else data

    def _dec_p(self, t, r):
        k = 8 if self.aligned else 7
        return "".join(chr(r.number(k)) for _ in range(self._size(t, r, k)))

    def _dec_u(self, t, r):
        return r.octets().decode()

    def _dec_x(self, t, r):
        name, v = self._read_element(t, r)
        if len(t[3]) == 1 and name != t[3][0][0]:
            raise ValueError(f"{name} instead of {t[3][0][0]}")
        return v if len(t[3]) == 1 else {name: v}

    def _read_element(self, t, r) -> tuple:
        key, names = r.whole(0, t[1]), t[2].split()
        criticality, data = names[r.whole(0, len(names) - 1)], r.octets()
        for row in t[3]:
            if row[1] == key:
                return row[0], self._dec(row[3], r.sub(data))
        return f"unknown{key}", dict(criticality=criticality, value=data)

    def _dec_f(self, t, r):
        out = dict(self._read_element(t[3], r) for _ in range(self._size(t, r)))
        for x in t[3][3]:
            if x[4] == "mandatory" and x[0] not in out:
                raise ValueError(f"element {x[0]!r} is missing")
        return out

    def _dec_l(self, t, r):
        return [self._dec(t[3], r) for _ in range(self._size(t, r))]

    def _dec_c(self, t, r):
        if len(t) > 2 and r.number(1):
            i, data, more = r.small(), r.octets(), _flat(t[2])
            return {more[i][0]: self._dec(more[i][1], r.sub(data))} if i < len(more) else {f"unknown{i}": data}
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
                sub = r.sub(r.octets())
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
                        out[m[0]] = list(m[3]) if isinstance(m[3], list) else m[3]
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
            top = "MAX" if len(t) > 2 and t[2] is None else t[-1]
            return "INTEGER" + (f" ({t[1]}..{top})" if len(t) == 3 else f" ({t[1]}..{t[2]}, ...)" if len(t) > 3 else "")
        if k == "e":
            names = t[1].split() + (["...", *t[2].split()] if len(t) > 2 else [])
            return "ENUMERATED {" + ", ".join(names) + "}"
        if k == "x":
            rows = [f"{sp}{name} (id {', '.join(filter(None, (str(key), criticality, there)))}): "
                    + self._text(inner, depth - 1, pad + 1) for name, key, criticality, inner, there in t[3]]
            return "ELEMENT {\n" + ",\n".join(rows) + "\n" + "    " * pad + "}" if depth > 0 else "ELEMENT {..}"
        size = "" if len(t) < 3 or t[1] is None else f"{t[1]}" if t[1] == t[2] else f"{t[1]}..{t[2]}"
        size += ", ..." if len(t) > 4 and t[4] else ""
        if k in "toprun":
            name = dict(t="BIT STRING", o="OCTET STRING", p="PrintableString", r="REAL", u="UTF8String")[k]
            if len(t) > 3 and t[3] is not None:
                return f"{name} (CONTAINING {self._text(t[3], depth, pad)})"
            return name + (f" (SIZE ({size}))" if size else "")
        if k in "lf":
            return ("CONTAINER OF " if k == "f" else f"SEQUENCE (SIZE ({size})) OF " if size else "SEQUENCE OF "
                    ) + self._text(t[3], depth, pad)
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


def _members(t) -> dict:
    """Name -> type of the parts of a structured type."""
    if t[0] in "xf":
        return {r[0]: r[3] for r in (t if t[0] == "x" else t[3])[3]}
    return {m[0]: m[1] for part in t[1:] for m in _flat(part)} if t[0] in "sc" else {}


def _element_name(name, rows) -> bool:
    """Whether ``name`` is a protocol element: one of ``rows`` or
    ``unknown<id>``."""
    return any(r[0] == name for r in rows) or isinstance(name, str) and re.fullmatch(r"unknown\d+", name) is not None


@lru_cache(maxsize=1)
def rrc_asn1() -> Asn1:
    """The codec for TS 38.331 V19.5.0 (loaded once)."""
    f = resources.files("propagon.stack") / "data" / "rrc_asn1.json"
    return Asn1(json.loads(f.read_text(encoding="utf-8")))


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
