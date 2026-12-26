"""Strand-driven, conflict-constrained guide selection on one scalp domain."""

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .precision_refine import elastic
from .strand_binding import unit


def frechet(paths, anchor=0):
    """Extrinsic squared-distance mean on common arc stations with tangent gates."""
    p = np.asarray(paths, float)
    t = unit(np.gradient(p, axis=1))
    cos = (t * t[anchor]).sum(2)
    valid = (cos >= 0.72) & (cos.mean(1, keepdims=True) >= 0.895)
    if not valid.any(0).all():
        raise ValueError("Undefined reference tangent")
    u = np.linspace(0, 1, p.shape[1])
    aligned = p + (p[anchor, 0] - p[:, :1]) * (1 - u[None, :, None]) ** 4
    average = (aligned * valid[..., None]).sum(0) / valid.sum(0)[:, None]
    guide = elastic(average)
    guide += (p[anchor, 0] - guide[0]) * (1 - u[:, None]) ** 4
    return guide


def bezier_spans(curve, tolerance=0.1):
    """Flatten cubic Hermite spans with a convex-hull interpolation error bound."""
    if tolerance <= 0:
        raise ValueError("Invalid chord tolerance")
    p = np.asarray(curve, float)
    d = np.gradient(p, axis=0) / 3
    spans = np.stack([p[:-1], p[:-1] + d[:-1], p[1:] - d[1:], p[1:]], axis=1)
    pieces = []
    for _ in range(18):
        a, b, c, e = spans.transpose(1, 0, 2)
        err = np.maximum(
            np.linalg.norm(b - (2 * a + e) / 3, axis=1),
            np.linalg.norm(c - (a + 2 * e) / 3, axis=1),
        )
        done = err <= tolerance
        pieces.append(np.stack([a[done], e[done]], axis=1))
        if done.all():
            return np.concatenate(pieces)
        a, b, c, e = spans[~done].transpose(1, 0, 2)
        x, y, z = (a + b) / 2, (b + c) / 2, (c + e) / 2
        u, v = (x + y) / 2, (y + z) / 2
        m = (u + v) / 2
        spans = np.concatenate(
            [np.stack([a, x, u, m], axis=1), np.stack([m, v, z, e], axis=1)]
        )
    raise ArithmeticError("Cubic flattening did not converge")


def _distance2(a, b, c, d):
    """Box-constrained minimum on paired chords, including parallel edges."""
    u, v, w = b - a, d - c, a - c

    def dot(x, y):
        return (x * y).sum(1)

    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    det = uu * vv - uv**2

    def norm(s, t):
        r = w + np.asarray(s).reshape(-1, 1) * u - np.asarray(t).reshape(-1, 1) * v
        return dot(r, r)

    best = np.full(len(a), np.inf)
    for side in (0.0, 1.0):
        best = np.minimum(
            best, norm(side, ((vw + side * uv) / np.maximum(vv, 1.0e-24)).clip(0, 1))
        )
        best = np.minimum(
            best, norm(((side * uv - uw) / np.maximum(uu, 1.0e-24)).clip(0, 1), side)
        )
    s = (uv * vw - vv * uw) / np.maximum(det, 1.0e-24)
    t = (uu * vw - uv * uw) / np.maximum(det, 1.0e-24)
    valid = (det > 1.0e-24) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    return np.where(valid, np.minimum(best, norm(s, t)), best)


class ConflictGraph:
    """Cache chord trees only for potential facility winners."""

    def __init__(self, guides, radius_mm, tolerance=0.1):
        self.guides = guides
        self.minimum = 0.016 * radius_mm
        self.tol = tolerance
        self.cache = {}

    def chords(self, i):
        if i not in self.cache:
            a, b = bezier_spans(self.guides[i], self.tol).transpose(1, 0, 2)
            self.cache[i] = (
                a,
                b,
                cKDTree((a + b) / 2),
                np.linalg.norm(b - a, axis=1).max() / 2,
            )
        return self.cache[i]

    def conflict(self, i, j):
        if np.linalg.norm(self.guides[i, 0] - self.guides[j, 0]) < self.minimum:
            return True
        a, b, ta, r = self.chords(i)
        c, d, tb, s = self.chords(j)
        far = 6.01 + 2 * self.tol
        if np.any(
            np.maximum(ta.mins, tb.mins) - np.minimum(ta.maxes, tb.maxes) > far + r + s
        ):
            return False
        pairs = ta.sparse_distance_matrix(tb, far + r + s, output_type="coo_matrix")
        if not pairs.nnz:
            return False
        a, b, c, d = a[pairs.row], b[pairs.row], c[pairs.col], d[pairs.col]
        opposed = (unit(b - a) * unit(d - c)).sum(1) < -0.7
        bound = np.where(opposed, far, 1.51 + 2 * self.tol)
        return bool(np.any(_distance2(a, b, c, d) < bound**2))


def facility(similarity, budget, conflict):
    """Lazy greedy maximum of sum_i max_{j selected} similarity[i,j]."""
    score = np.asarray(similarity, float)
    if not np.isfinite(score).all() or (score < 0).any():
        raise ValueError("Invalid affinity")
    best = np.zeros(len(score))
    queue = [(-gain, j, 0) for j, gain in enumerate(score.sum(0))]
    heapq.heapify(queue)
    selected = []
    while queue and len(selected) < budget:
        neg, j, version = heapq.heappop(queue)
        if version != len(selected):
            gain = np.maximum(score[:, j] - best, 0).sum()
            if gain > 0:
                heapq.heappush(queue, (-gain, j, len(selected)))
            continue
        if neg >= 0:
            break
        if any(conflict(j, i) for i in selected):
            continue
        selected.append(j)
        best = np.maximum(best, score[:, j])
    return np.asarray(selected, int)


def xpbd_bind_u(path, guide):
    """Monotone nearest chord projection, with a small strict material ramp."""
    p = np.asarray(path, float)
    g = np.asarray(guide, float)
    v = np.diff(g, axis=0)
    length = np.linalg.norm(v, axis=1)
    if len(p) < 2 or not len(v) or min(length) <= 0:
        raise ValueError("Invalid binding")
    delta = p[:, None] - g[:-1]
    t = ((delta * v).sum(2) / length**2).clip(0, 1)
    idx = np.argmin(np.linalg.norm(delta - t[..., None] * v, axis=2), axis=1)
    s = np.r_[0, length.cumsum()]
    u = (s[idx] + t[np.arange(len(p)), idx] * length[idx]) / s[-1]
    u[0], u[-1] = 0.0, 1.0
    return 0.999 * np.maximum.accumulate(u) + 0.001 * np.linspace(0, 1, len(u))


@dataclass
class Guides:
    curves: np.ndarray
    representatives: np.ndarray
    owner: np.ndarray
    bind_u: np.ndarray


def build(points, radius_mm, budget=None, *, pool_limit=1024):
    """Select guides within one bank. Unrepresented directions get owner -1."""
    p = np.asarray(points, float)
    n = len(p)
    if budget is None:
        budget = int(np.clip(round(2.30 * np.sqrt(n)), 16, 640))
    if budget < 1 or n == 0 or radius_mm <= 0 or pool_limit < 1:
        raise ValueError("Invalid guide budget")
    pool = np.linspace(0, n - 1, min(n, pool_limit), dtype=int)
    tree = cKDTree(p[:, 0])
    dist, neighbors = tree.query(p[pool, 0], k=list(range(1, min(12, n) + 1)))
    # A small control or isolated tuft may have no local neighbors. Never
    # converge distant parallel locks onto a common distal centerline.
    candidates = np.array(
        [
            frechet(p[np.r_[idx, row[(row != idx) & (d <= 0.2 * radius_mm)]]])
            for idx, row, d in zip(pool, neighbors, dist, strict=True)
        ]
    )
    graph = ConflictGraph(candidates, radius_mm)
    # Bound memory by the candidate pool and use 12 normalized stations.
    stations = np.linspace(0, p.shape[1] - 1, min(12, p.shape[1]), dtype=int)
    ref = candidates[:, stations]
    t = unit(np.diff(ref, axis=1))

    def affinity(batch):
        x = batch[:, stations]
        dot = np.einsum("ijk,mjk->im", unit(np.diff(x, axis=1)), t) / t.shape[1]
        from scipy.spatial.distance import cdist

        dist = cdist(
            x.reshape(len(x), -1), ref.reshape(len(ref), -1), "sqeuclidean"
        ) / len(stations)
        return np.where(dot >= 0.72, dot * np.exp(-dist / (0.35 * radius_mm) ** 2), 0.0)

    chosen = facility(affinity(p[pool]), budget, graph.conflict)
    if not len(chosen):
        raise ValueError("No representative guide")
    guides = candidates[chosen]
    owners = []
    for i in range(0, n, 512):
        scores = affinity(p[i : i + 512])[:, chosen]
        owners.extend(np.where(scores.max(1) > 1.0e-6, scores.argmax(1), -1))
    bind = np.array(
        [
            xpbd_bind_u(x, guides[j]) if j >= 0 else np.linspace(0, 1, len(x))
            for x, j in zip(p, owners, strict=True)
        ]
    )
    return Guides(guides, pool[chosen], np.array(owners), bind)
