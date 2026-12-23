"""Outgoing-sample, radius-and-direction strand metrics. Distances in mm."""

import numpy as np
from scipy.spatial import cKDTree


def _samples(paths):
    paths = [np.asarray(p, float) for p in paths]
    if not paths or any(p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 for p in paths):
        raise ValueError("Expected nonempty polylines with outgoing samples")
    lengths = np.array([len(p) - 1 for p in paths])
    xyz = np.concatenate([p[:-1] for p in paths])
    edge = np.concatenate([np.diff(p, axis=0) for p in paths])
    norm = np.linalg.norm(edge, axis=1)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Invalid outgoing tangent")
    return xyz, edge / norm[:, None], np.repeat(np.arange(len(paths)), lengths), lengths


def _votes(source, target, radius, threshold, bidirectional):
    p, u, sid, lengths = source
    q, v, other, counts = target
    tree = cKDTree(q)
    stride = len(counts)
    hits = 0
    best = np.zeros(len(lengths), int)
    # Keep complete strands together for the maximum. Deduplicate the
    # (sample, destination strand) pair, then count by strand pair.
    offsets = np.r_[0, lengths.cumsum()]
    start = 0
    while start < len(p):
        stop = offsets[np.searchsorted(offsets, min(start + 4096, len(p)))]
        near = tree.query_ball_point(p[start:stop], radius)
        i = np.repeat(np.arange(start, stop), np.fromiter(map(len, near), int))
        if i.size:
            j = np.concatenate(near).astype(np.intp)
            dots = np.einsum("ij,ij->i", u[i], v[j])
            ok = (abs(dots) if bidirectional else dots) >= threshold
            votes = np.unique(i[ok] * stride + other[j[ok]])
            sample, owner = divmod(votes, stride)
            hits += len(np.unique(sample))
            pairs, n = np.unique(sid[sample] * stride + owner, return_counts=True)
            np.maximum.at(best, pairs // stride, n)
        start = stop
    return hits / len(p), float(np.mean(best / lengths))


def evaluate(prediction, truth, distance_mm=2.0, angle_deg=20.0, *, bidirectional=True):
    """Point precision/recall and macro best-strand recall in both orders.

    Samples are taken as given, with no implicit resampling or tip duplication.
    """
    if not np.isfinite(distance_mm) or distance_mm < 0 or not 0 <= angle_deg <= 180:
        raise ValueError("Invalid matching tolerance")
    a, b = _samples(prediction), _samples(truth)
    args = (distance_mm, np.cos(np.deg2rad(angle_deg)) - 1.0e-14, bidirectional)
    p, reverse = _votes(a, b, *args)
    r, sc = _votes(b, a, *args)
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "sc": sc,
        "reverse_sc": reverse,
    }
