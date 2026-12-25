"""Robust axial observations and stitching of unrooted trace fragments."""

import numpy as np
from scipy.spatial import cKDTree

from .strand_binding import unit


def patch_max(axes, confidence, pixels, projected):
    """Max confidence times absolute alignment in a clipped 5 by 5 patch.

    axes contains ordinary 2-D vectors, pixels are (column,row) and
    projected has shape (observations,candidates,2). No border replication.
    """
    h, w = confidence.shape
    if (
        axes.shape != (h, w, 2)
        or projected.ndim != 3
        or projected.shape[0] != len(pixels)
    ):
        raise ValueError("Incompatible observations")
    xy = np.rint(pixels).astype(int)
    offsets = np.indices((5, 5)).reshape(2, -1).T - 2
    x, y = (xy[:, None] + offsets).transpose(2, 0, 1)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    y, x = y.clip(0, h - 1), x.clip(0, w - 1)
    weight = np.where(valid, confidence[y, x], 0)
    votes = np.einsum("npi,nki->npk", unit(axes[y, x]), unit(projected))
    return (abs(votes) * weight[:, :, None]).max(1)


def spherical_medoid(candidates, scores, k=8):
    """Top scoring axial candidate with maximum weighted pair agreement."""
    s = np.asarray(scores, float)
    if k < 1 or not np.isfinite(s).all() or np.any(s < 0) or not s.any():
        raise ValueError("Missing directional support")
    idx = np.argsort(-s, kind="stable")[:k]
    t = unit(np.asarray(candidates, float)[idx])
    if t.shape != (len(idx), 3) or not np.all(np.linalg.norm(t, axis=1) > 0.99):
        raise ValueError("Invalid candidates")
    return t[np.argmax(abs(t @ t.T) @ s[idx])]


def fuse(candidates, views, k=8):
    """Views are (axis image, confidence, projected centers, projected axes).

    Supply zero confidence or zero projected axes for occluded candidates.
    """
    scores = np.sum([patch_max(*v) for v in views], axis=0)
    if scores.shape != candidates.shape[:2]:
        raise ValueError("Expected aligned observations")
    return np.array(
        [
            spherical_medoid(t, s, k) if s.any() else np.zeros(3)
            for t, s in zip(candidates, scores, strict=True)
        ]
    )


def suppress(x, t, score, radius, half_length, angle_deg=30):
    """Greedy finite cylinders preserve orthogonal crossings."""
    if min(radius, half_length) <= 0:
        raise ValueError("Invalid cylinder")
    t = unit(t)
    tree = cKDTree(x)
    blocked = np.zeros(len(x), bool)
    keep = []
    for i in np.argsort(-np.asarray(score), kind="stable"):
        if blocked[i]:
            continue
        keep.append(i)
        j = np.array(tree.query_ball_point(x[i], np.hypot(radius, half_length)))
        d = x[j] - x[i]
        z = d @ t[i]
        r = np.linalg.norm(d - z[:, None] * t[i], axis=1)
        blocked[
            j[
                (r <= radius)
                & (abs(z) <= half_length)
                & (abs(t[j] @ t[i]) >= np.cos(np.deg2rad(angle_deg)))
            ]
        ] = True
    return np.asarray(keep, int)


def _project(a, b, cosine):
    """Distance to nearest compatible segment and continuous station."""
    edge = np.diff(b, axis=0)
    delta = a[:, None] - b[:-1]
    u = ((delta * edge).sum(2) / (edge * edge).sum(1)).clip(0, 1)
    d = np.linalg.norm(delta - u[:, :, None] * edge, axis=2)
    d[unit(np.gradient(a, axis=0)) @ unit(edge).T < cosine] = np.inf
    i = np.argmin(d, axis=1)
    return d[np.arange(len(a)), i], i + u[np.arange(len(a)), i]


def _merge(a, b, stage, radius, cosine):
    if stage == 0:
        if (
            np.linalg.norm(np.diff(a, axis=0), axis=1).sum()
            > np.linalg.norm(np.diff(b, axis=0), axis=1).sum()
        ):
            return None
        d, u = _project(a, b, cosine)
        if d.max() <= radius and np.all(np.diff(u) >= 0):
            return b
    elif stage == 1:
        gap = b[0] - a[-1]
        dist = np.linalg.norm(gap)
        if dist > radius:
            return None
        t = unit(a[-1] - a[-2])
        v = unit(b[1] - b[0])
        if t @ v < cosine:
            return None
        if dist < 1.0e-9:
            return np.vstack([a, b[1:]])
        if min(t @ gap, v @ gap) >= dist * cosine:
            return np.vstack([a, b])
    else:
        d, u = _project(a, b, cosine)
        # Require both a suffix and a prefix. Preserve the unmatched ends.
        for i in np.flatnonzero((d <= radius) & (u <= 0.5)):
            if i == 0 or i >= len(a) - 1 or u[-1] < 1 or u[-1] >= len(b) - 1:
                continue
            if d[i:].max() > radius or np.any(np.diff(u[i:]) < 0):
                continue
            j = int(np.floor(u[-1]))
            back, _ = _project(b[: j + 1], a[i:], cosine)
            if back.max() > radius:
                continue
            blend = np.linspace(0, 1, len(a) - i)[:, None]
            q = np.column_stack([np.interp(u[i:], np.arange(len(b)), v) for v in b.T])
            return np.vstack([a[:i], a[i:] * (1 - blend) + q * blend, b[j + 1 :]])
    return None


def stitch(fragments, radius=1.0, angle_deg=30, iterations=30):
    """Enclosed prune, tip link, then overlap merge until stable.

    Intended for local fragment sets, before seating. Recheck body clearance.
    """
    paths = [np.asarray(p, float) for p in fragments]
    if (
        radius <= 0
        or iterations < 1
        or any(
            len(p) < 2 or np.any(np.linalg.norm(np.diff(p, axis=0), axis=1) == 0)
            for p in paths
        )
    ):
        raise ValueError("Invalid fragments")
    cosine = np.cos(np.deg2rad(angle_deg))
    for _ in range(iterations):
        before = len(paths)
        for stage in range(3):
            merged = []
            used = set()
            for i, a in enumerate(paths):
                if i in used:
                    continue
                for j in range(i + 1, len(paths)):
                    b = paths[j]
                    if j in used or np.any(
                        np.maximum(a.min(0), b.min(0))
                        > np.minimum(a.max(0), b.max(0)) + radius
                    ):
                        continue
                    q = None
                    for left, right in ((a, b), (b, a)):
                        for u in (left, left[::-1]):
                            for v in (right, right[::-1]):
                                q = _merge(u, v, stage, radius, cosine)
                                if q is not None:
                                    break
                            if q is not None:
                                break
                        if q is not None:
                            break
                    if q is not None:
                        used.add(j)
                        a = q
                        break
                merged.append(a)
            paths = merged
        if len(paths) == before:
            break
    return paths
