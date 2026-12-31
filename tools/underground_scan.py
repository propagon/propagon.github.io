"""Make the 3D model of the Sitarjevec mine for the page /underground/ from its open laser scan.

    python -I tools/underground_scan.py Cave_Segmen1_OctreeDepth-10.stl data/underground

The scan is by the authors of doi:10.5281/zenodo.18835599, licence CC BY 4.0. Here it is thinned out to about 30,000
triangles and turned to run along x. Needs numpy and fast-simplification.

mine.bin: a line of JSON (number of points and triangles, middle line, sizes), then per point 3 x uint16 position in the box, 3 x int8 normal, one
empty byte, 2 x uint16 place in the picture of the signal (65535 = 1.1), then 3 x uint16 per triangle.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

START, STOP, HEIGHT = np.array([8.5, -22.6]), np.array([37.2, -55.0]), 283.0        # a straight line through the drift, in m of the scan


def load(path):
    b = Path(path).read_bytes()
    n = int(np.frombuffer(b, "<u4", 1, 80)[0])
    if len(b) == 84 + 50 * n:
        return np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].astype(float)
    return np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", b), float).reshape(-1, 3, 3)


def mesh(path, out, triangles=30000):
    import fast_simplification
    T = load(path)
    u = (STOP - START) / np.linalg.norm(STOP - START)
    flat = T[:, :, :2] - START
    P = np.stack([flat @ u, flat @ np.array([-u[1], u[0]]), T[:, :, 2] - HEIGHT], -1)
    length = float(np.linalg.norm(STOP - START))
    P = P[(P[:, :, 0].max(1) > -0.5) & (P[:, :, 0].min(1) < length + 0.5)]
    V, F = np.unique(np.round(P.reshape(-1, 3), 5), axis=0, return_inverse=True)
    F = F.reshape(-1, 3)
    V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=triangles)
    V = V.astype(float)
    # the piece around the middle line only: the largest connected part
    lead = np.arange(len(V))
    while True:
        low = lead[F].min(1)
        new = lead.copy()
        np.minimum.at(new, F.ravel(), np.repeat(low, 3))
        new = new[new]
        if np.array_equal(new, lead):
            break
        lead = new
    names, count = np.unique(lead[F[:, 0]], return_counts=True)
    F = F[lead[F[:, 0]] == names[np.argmax(count)]]
    used, F = np.unique(F, return_inverse=True)
    V, F = V[used], F.reshape(-1, 3)
    # the middle of the drift: at every half metre, the middle of the walls seen from there
    s = np.arange(0, length + 0.01, 0.5)
    mid = np.zeros((len(s), 2))
    size = np.zeros((len(s), 2))
    c = np.zeros(2)
    for i, x in enumerate(s):
        near = V[np.abs(V[:, 0] - x) < 0.5]
        for _ in range(6):
            d = near[:, 1:] - c
            a, r = np.arctan2(d[:, 1], d[:, 0]), np.hypot(*d.T)
            k = ((a + np.pi) / (2 * np.pi) * 24).astype(int) % 24
            edge = np.array([np.min(r[k == j]) if (k == j).any() else np.nan for j in range(24)])        # the nearest wall in every direction
            t = (np.arange(24) + 0.5) / 24 * 2 * np.pi - np.pi
            y, z = c[0] + edge * np.cos(t), c[1] + edge * np.sin(t)
            c = np.array([(np.nanmax(y) + np.nanmin(y)) / 2, (np.nanmax(z) + np.nanmin(z)) / 2])
        mid[i], size[i] = c, (np.nanmax(y) - np.nanmin(y), np.nanmax(z) - np.nanmin(z))
    core = np.ones(5) / 5
    mid = np.stack([np.convolve(np.pad(m, 2, mode="edge"), core, "valid") for m in mid.T], 1)
    # place in the picture: metres along, and the share of the way around a square, from the middle of the floor over the left side
    y, z = V[:, 1] - np.interp(V[:, 0], s, mid[:, 0]), V[:, 2] - np.interp(V[:, 0], s, mid[:, 1])
    big = np.maximum(np.maximum(np.abs(y), np.abs(z)), 1e-9)
    y, z = y / big, z / big                                            # on a square of side 2
    share = np.where(z <= -1 + 1e-9, np.where(y >= 0, y, 8 + y), np.where(y >= 1 - 1e-9, 2 + z, np.where(z >= 1 - 1e-9, 4 - y, 6 - z))) / 8
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal = np.zeros_like(V)
    for j in range(3):
        np.add.at(normal, F[:, j], n)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    # triangles over the seam in the middle of the floor get points of their own
    w = share[F]
    seam = (w.max(1) - w.min(1)) > 0.5
    V, normal, share = list(V), list(normal), list(share)
    twin = {}
    for t in np.nonzero(seam)[0]:
        for j in range(3):
            i = int(F[t, j])
            if share[i] < 0.5:
                if i not in twin:
                    twin[i] = len(V)
                    V.append(V[i])
                    normal.append(normal[i])
                    share.append(share[i] + 1)
                F[t, j] = twin[i]
    V, normal, share = np.array(V), np.array(normal), np.minimum(np.array(share), 1.1)
    assert len(V) < 65536
    low, high = V.min(0), V.max(0)
    point = np.zeros(len(V), np.dtype([("p", "<u2", 3), ("n", "i1", 3), ("e", "i1"), ("t", "<u2", 2)]))
    point["p"] = np.round((V - low) / (high - low) * 65535)
    point["n"] = np.round(normal * 127)
    point["t"] = np.round(np.c_[np.clip(V[:, 0] / length, 0, 1.1), share] / 1.1 * 65535)
    head = json.dumps({"points": len(V), "triangles": len(F), "low": np.round(low, 4).tolist(), "high": np.round(high, 4).tolist(), "length": round(length, 2),
                       "path": np.round(np.c_[s, mid, size], 3).tolist(), "source": "https://doi.org/10.5281/zenodo.18835599", "licence": "CC BY 4.0"}, separators=(",", ":"))
    head += " " * (-(len(head) + 1) % 4)
    (Path(out) / "mine.bin").write_bytes(head.encode() + b"\n" + point.tobytes() + F.astype("<u2").tobytes())
    print(len(V), "points", len(F), "triangles", "size", np.median(size, 0), "low", low, "high", high)


if __name__ == "__main__":
    mesh(sys.argv[1], sys.argv[2])
