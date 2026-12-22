"""Security of the access stratum.

* 128-NEA2 ciphering and 128-NIA2 integrity protection (TS 33.501 Annex D,
  which reuses 128-EEA2 / 128-EIA2 of TS 33.401 Annex B): AES-128 in counter
  mode and AES-128 CMAC;
* the keys: :class:`KeyChain` derives the key of every cell that a phone
  moves to, and the keys of the radio bearers from it (TS 33.501 V19.7.0
  Clause 6.9.2 and Annexes A.8 to A.11).

Pure Python and NumPy, for simulation and for checking byte streams; it is
not hardened against timing attacks and must not protect real traffic.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .tables import l3_tables

__all__ = ["KeyChain", "aes128_encrypt", "algorithm_key", "gnb_key", "kdf", "nea2", "next_hop", "nia2", "target_key"]


def _sbox() -> np.ndarray:
    """The AES S-box from its definition: inverse in GF(2^8), affine map."""
    exp, log, x = [0] * 255, [0] * 256, 1
    for i in range(255):
        exp[i], log[x] = x, i
        x ^= (x << 1) ^ (0x11B if x & 0x80 else 0)                   # times 3
        x &= 0xFF
    box = np.zeros(256, np.uint8)
    for a in range(256):
        b = exp[(255 - log[a]) % 255] if a else 0
        s = b
        for k in range(1, 5):
            s ^= ((b << k) | (b >> (8 - k))) & 0xFF
        box[a] = s ^ 0x63
    return box


_S = _sbox()
_X2 = np.array([((a << 1) ^ (0x1B if a & 0x80 else 0)) & 0xFF for a in range(256)], np.uint8)
_SHIFT = np.array([0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11])


@lru_cache(maxsize=256)
def _round_keys(key: bytes) -> np.ndarray:
    if len(key) != 16:
        raise ValueError("the key has 16 bytes")
    w = [list(key[i:i + 4]) for i in range(0, 16, 4)]
    rcon = 1
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = [int(_S[b]) for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = int(_X2[rcon])
        w.append([a ^ b for a, b in zip(w[i - 4], t)])
    return np.array(w, np.uint8).reshape(11, 16)


def aes128_encrypt(key: bytes, blocks) -> np.ndarray:
    """AES-128 of many 16-byte blocks at once: (n, 16) uint8 in and out."""
    rk = _round_keys(bytes(key))
    s = np.asarray(blocks, np.uint8).reshape(-1, 16) ^ rk[0]
    for r in range(1, 11):
        s = _S[s][:, _SHIFT]
        if r < 10:
            c = s.reshape(-1, 4, 4)
            t = c[..., [1, 2, 3, 0]]
            allx = c[..., 0] ^ c[..., 1] ^ c[..., 2] ^ c[..., 3]
            s = (c ^ allx[..., None] ^ _X2[c ^ t]).reshape(-1, 16)
        s = s ^ rk[r]
    return s


def _header(count: int, bearer: int, direction: int) -> bytes:
    if not 0 <= bearer < 32 or direction not in (0, 1):
        raise ValueError("bearer is a 5-bit value, direction is 0 (uplink) or 1 (downlink)")
    return int(count & 0xFFFFFFFF).to_bytes(4, "big") + bytes([(bearer << 3) | (direction << 2), 0, 0, 0])


def nea2(key: bytes, count: int, bearer: int, direction: int, data: bytes, bits: int | None = None) -> bytes:
    """128-NEA2 ciphering or deciphering of ``data`` (the same operation).
    ``bits``: length when the data are not a whole number of bytes; the
    result then has ``ceil(bits / 8)`` bytes and its unused low bits are
    zero."""
    if bits is not None:
        data = bytes(data)[:(bits + 7) // 8]
    n = len(data)
    if not n:
        return b""
    nb = (n + 15) // 16
    ctr = np.zeros((nb, 16), np.uint8)
    ctr[:, :8] = np.frombuffer(_header(count, bearer, direction), np.uint8)
    ctr[:, 8:] = np.arange(nb, dtype=">u8").view(np.uint8).reshape(nb, 8)
    out = np.frombuffer(bytes(data), np.uint8) ^ aes128_encrypt(key, ctr).ravel()[:n]
    if bits is not None and bits % 8:
        out[-1] &= (0xFF << (8 - bits % 8)) & 0xFF
    return out.tobytes()


def _double(b: bytes) -> bytes:
    v = int.from_bytes(b, "big") << 1
    if v >> 128:
        v = (v & ((1 << 128) - 1)) ^ 0x87
    return v.to_bytes(16, "big")


def nia2(key: bytes, count: int, bearer: int, direction: int, data: bytes, bits: int | None = None) -> bytes:
    """128-NIA2 message authentication code (4 bytes): AES-CMAC over
    COUNT | BEARER | DIRECTION | 26 zero bits | message. ``bits``: message
    length when it is not a whole number of bytes."""
    bits = 8 * len(data) if bits is None else int(bits)
    msg = _header(count, bearer, direction) + bytes(data)[:(bits + 7) // 8]
    total = 64 + bits
    k1 = _double(aes128_encrypt(key, np.zeros(16, np.uint8)).tobytes())
    n = max((total + 127) // 128, 1)
    last = bytearray(msg[16 * (n - 1):])
    if total % 128 == 0:
        k = k1
    else:
        k = _double(k1)
        if total % 8:
            last[-1] = (last[-1] & (0xFF << (8 - total % 8)) & 0xFF) | (0x80 >> (total % 8))
        else:
            last.append(0x80)
        last += bytes(16 - len(last))
    x = np.zeros(16, np.uint8)
    for i in range(n - 1):
        x = aes128_encrypt(key, x ^ np.frombuffer(msg, np.uint8, 16, 16 * i))[0]
    x = x ^ np.frombuffer(bytes(last), np.uint8) ^ np.frombuffer(k, np.uint8)
    return aes128_encrypt(key, x)[0].tobytes()[:4]


# --------------------------------------------------------------------------- keys
def kdf(key: bytes, clause: str, *parameters: bytes) -> bytes:
    """Key derivation function of TS 33.501 Annex A: HMAC-SHA-256 over the
    code FC of the ``clause`` (``"A.8"`` ...) and every parameter followed by
    its length in two octets."""
    text = bytes([l3_tables()["keys"]["fc"][clause]])
    return hmac.new(key, text + b"".join(p + len(p).to_bytes(2, "big") for p in parameters), hashlib.sha256).digest()


def algorithm_key(k_gnb: bytes, use: str, algorithm: int = 2) -> bytes:
    """128-bit key for one ``use`` (``"RRC-enc"``, ``"RRC-int"``, ``"UP-enc"``
    or ``"UP-int"``; from the key of the core network also ``"NAS-enc"`` or
    ``"NAS-int"``) with ``algorithm`` 1 to 3, here 2 for AES (Annex A.8)."""
    kind = l3_tables()["keys"]["algorithm_type"][f"N-{use}-alg"]
    return kdf(k_gnb, "A.8", bytes([kind]), bytes([algorithm]))[-16:]


def gnb_key(k_amf: bytes, nas_count: int = 0) -> bytes:
    """Initial K_gNB from the key of the core network and the uplink NAS
    COUNT of the message that asked for the connection (Annex A.9)."""
    return kdf(k_amf, "A.9", nas_count.to_bytes(4, "big"), b"\x01")


def next_hop(k_amf: bytes, sync: bytes) -> bytes:
    """The next hop key NH after ``sync``: the initial K_gNB or the previous
    NH (Annex A.10)."""
    return kdf(k_amf, "A.10", sync)


def target_key(key: bytes, pci: int, arfcn: int) -> bytes:
    """K_gNB for the cell with identity ``pci`` and SS/PBCH block at
    ``arfcn``, from the current K_gNB or a fresh NH (Annex A.11)."""
    return kdf(key, "A.11", pci.to_bytes(2, "big"), arfcn.to_bytes(3, "big"))


@dataclass
class KeyChain:
    """The keys of one end of a connection (TS 33.501 Clause 6.9.2.1.1).

    ``k_amf``: 256-bit key shared by phone and core network; ``nas_count``:
    uplink NAS COUNT at the start. ``k_gnb`` is the key in use, ``ncc`` its
    next hop chaining counter (3 bits). ``fresh``: the network holds a next
    hop key that was not used yet; it gets one when the core network has
    switched the path after a handover."""
    k_amf: bytes = bytes(range(32))
    nas_count: int = 0
    fresh: bool = False

    def __post_init__(self):
        self.k_gnb = self._sync = gnb_key(self.k_amf, self.nas_count)
        self.ncc = self._hops = 0

    def offer(self) -> int:
        """The counter value for the next key: of the unused next hop key if
        there is one, else the current value."""
        return (self.ncc + self.fresh) % 8

    def move(self, ncc: int, pci: int, arfcn: int) -> None:
        """Take the key for another cell (or the same one again): from the
        current key when ``ncc`` is the current value, else from the next hop
        key with that value."""
        key = self.k_gnb
        if ncc != self.ncc:
            while True:
                self._sync = key = next_hop(self.k_amf, self._sync)
                self._hops += 1
                if self._hops % 8 == ncc:
                    break
        self.k_gnb, self.ncc, self.fresh = target_key(key, pci, arfcn), ncc, False

    def key(self, use: str) -> bytes:
        """Key of the radio bearers, see :func:`algorithm_key`."""
        return algorithm_key(self.k_gnb, use)
