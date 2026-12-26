"""Compiler-free reference implementation of the swept-sphere queries.

As in the native probe, a single face intersects an affine-radius segment in
one closed interval. Minimize the convex gap and then bisect both boundaries.
"""

import itertools

import numpy as np

from .strand_binding import triangle_feet


def interval(p, d, r, dr, tri):
    a, b, c = tri
    normal = np.cross(b - a, c - a)
    n2 = normal @ normal
    e = np.roll(tri, -1, axis=0) - tri
    l2 = np.maximum(np.sum(e * e, 1), 1e-40)

    def gap(t):
        q = p + d * t
        h = (q - a) @ normal
        w = np.clip(np.sum((q - tri) * e, 1) / l2, 0, 1)
        dist = np.min(np.sum((q - tri - w[:, None] * e) ** 2, 1))
        if n2 > 1e-40 and (np.cross(e, q - tri) @ normal >= 0).all():
            dist = min(dist, h * h / n2)
        return np.sqrt(dist) - (r + t * dr)

    tol = 64 * np.finfo(float).eps * (np.sqrt(max(d @ d, l2.max())) + max(r, r + dr))
    left, right = gap(0) <= tol, gap(1) <= tol
    if left and right:
        return 0.0, 1.0
    seed = 0.0 if left else 1.0
    if not left and not right:
        lo, hi = 0.0, 1.0
        for _ in range(96):
            u, v = (lo * 2 + hi) / 3, (lo + hi * 2) / 3
            if gap(u) < gap(v):
                hi = v
            else:
                lo = u
        seed = (lo + hi) / 2
        if gap(seed) > tol:
            return None

    def border(outside):
        inside = seed
        for _ in range(56):
            mid = (inside + outside) / 2
            if gap(mid) <= tol:
                inside = mid
            else:
                outside = mid
        return outside

    return (0.0 if left else border(0.0), 1.0 if right else border(1.0))


def query(vertices, triangles, p, radius, mode):
    faces = np.asarray(vertices, "f4").astype(float)[triangles]
    p = p.astype(float)
    n, k = p.shape[:2]
    if mode == "nearest":
        out = np.empty((n, k), np.int32)
        for row, curve in enumerate(p):
            for j, q in enumerate(curve):
                feet, _ = triangle_feet(np.broadcast_to(q, (len(faces), 3)), faces)
                out[row, j] = np.argmin(np.sum((feet - q) ** 2, 1))
        return out
    low, high = faces.min(1), faces.max(1)
    radius = np.asarray(radius, "f4").astype(float)
    out = np.zeros((n, k - 1), np.uint8)
    spans = np.full((n, 2), -1.0)
    for row, curve in enumerate(p):
        arc = 0.0
        for j, (a, b) in enumerate(itertools.pairwise(curve)):
            r, s = radius[row, j : j + 2]
            length = np.linalg.norm(b - a)
            start = (
                np.clip((0.0005 - arc) / max(length, 1e-20), 0, 1)
                if mode == "seated"
                else 0.0
            )
            arc += length
            if start >= 1:
                continue
            a = a + start * (b - a)
            r = r + start * (s - r)
            pad = max(r, s) + 1.0e-12
            ids = np.flatnonzero(
                (
                    (low <= np.maximum(a, b) + pad) & (high >= np.minimum(a, b) - pad)
                ).all(1)
            )
            hits = []
            for i in ids:
                hit = interval(a, b - a, r, s - r, faces[i])
                if hit is not None:
                    hits.append(hit)
                    if not mode.startswith("support"):
                        break
            end = 0.0
            for left, right in sorted(hits):
                if left > end:
                    out[row, j] = 2 if mode.startswith("support") else 1
                    spans[row] = end, left
                    break
                end = max(end, right)
                out[row, j] = 1
                spans[row, 0] = end
    return spans if mode == "support_gap" else out
