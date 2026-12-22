"""128-NEA2 ciphering and 128-NIA2 integrity protection (TS 33.501 Annex D,
which reuses 128-EEA2 / 128-EIA2 of TS 33.401 Annex B): AES-128 in counter
mode and AES-128 CMAC. Pure Python and NumPy, for simulation and for
checking byte streams; it is not hardened against timing attacks and must
not protect real traffic.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

__all__ = ["aes128_encrypt", "nea2", "nia2"]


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
