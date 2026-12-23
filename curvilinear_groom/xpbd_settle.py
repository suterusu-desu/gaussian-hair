"""Offline XPBD rest proposals in mm and conformal Bishop-frame binding."""

import numpy as np
from scipy.spatial import cKDTree

from .scalp_uv import darboux
from .strand_binding import unit


def _rotate(a, b, v):
    k = np.cross(a, b)
    denominator = 1 + (a * b).sum(-1, keepdims=True)
    if np.any(denominator < 1.0e-10):
        raise ValueError("Antipodal tangent transport")
    return v + np.cross(k, v) + np.cross(k, np.cross(k, v)) / denominator


def _frames(tangent, start):
    normal = np.empty_like(tangent)
    normal[:, 0] = start
    for j in range(1, tangent.shape[1]):
        normal[:, j] = _rotate(tangent[:, j - 1], tangent[:, j], normal[:, j - 1])
    return np.stack([tangent, normal, np.cross(tangent, normal)], axis=-2)


def restore_lengths(rest, proposal):
    """Preserve direction of each proposed edge but its original rest length."""
    rest = np.asarray(rest, float)
    e = np.diff(proposal, axis=1)
    if not np.isfinite(e).all() or np.any(np.linalg.norm(e, axis=2) < 1.0e-12):
        raise ValueError("Collapsed proposal")
    e = unit(e) * np.linalg.norm(np.diff(rest, axis=1), axis=2, keepdims=True)
    return np.concatenate([rest[:, :1], rest[:, :1] + e.cumsum(1)], axis=1)


def conformal_skin(rest, guide, deformed, bind_u):
    """Rotate each rest edge from the old guide frame into the new one.

    The monotone coordinates address rest arc length on the guide. Material
    stations stay fixed as the guide stretches. Inputs are batched per child.
    """
    rest, guide, deformed, bind_u = (
        np.asarray(x, float) for x in (rest, guide, deformed, bind_u)
    )
    if (
        bind_u.shape != rest.shape[:2]
        or np.any(np.diff(bind_u, axis=1) <= 0)
        or not np.allclose(bind_u[:, 0], 0)
        or not np.allclose(bind_u[:, -1], 1)
    ):
        raise ValueError("Expected strictly increasing normalized binding")
    g = np.diff(guide, axis=1)
    h = np.diff(deformed, axis=1)
    length = np.linalg.norm(g, axis=2)
    if np.any(length <= 0) or np.any(np.linalg.norm(h, axis=2) <= 0):
        raise ValueError("Degenerate guide")
    u = (np.cumsum(length, axis=1) - 0.5 * length) / length.sum(1, keepdims=True)
    a, b = unit(g), unit(h)
    n = darboux(a[:, 0], np.eye(3)[np.argmin(abs(a[:, 0]), axis=1)])[:, 0]
    f = _frames(a, n)
    posed = _frames(b, _rotate(a[:, 0], b[:, 0], n))
    rotation = f.transpose(0, 1, 3, 2) @ posed
    mid = 0.5 * (bind_u[:, 1:] + bind_u[:, :-1])
    edge = np.diff(rest, axis=1)
    result = np.empty_like(edge)
    for i in range(len(rest)):
        r = np.searchsorted(u[i], mid[i]).clip(0, len(u[i]) - 1)
        l = np.maximum(0, r - 1)
        w = ((mid[i] - u[i, l]) / np.maximum(1.0e-12, u[i, r] - u[i, l])).clip(0, 1)[
            :, None, None
        ]
        mat = rotation[i, l] * (1 - w) + rotation[i, r] * w
        result[i] = np.einsum("ij,ijk->ik", edge[i], mat)
    if np.any(np.linalg.norm(result, axis=2) < 1.0e-12):
        raise ValueError("Collapsed skin edge")
    result = unit(result) * np.linalg.norm(edge, axis=2, keepdims=True)
    return np.concatenate([rest[:, :1], rest[:, :1] + result.cumsum(1)], axis=1)


def reciprocal_pairs(points):
    """Reciprocal nearest fibers at each free station, one mate at most."""
    n, m = points.shape[:2]
    pairs = []
    if n > 1:
        for j in range(2, m):
            x = points[:, j]
            row = np.arange(n)
            near = cKDTree(x).query(x, k=2)[1]
            mate = np.where(near[:, 0] == row, near[:, 1], near[:, 0])
            i = np.flatnonzero((row < mate) & (mate[mate] == row))
            pairs.append(np.column_stack([i * m + j, mate[i] * m + j]))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), int)


def _constraints(rest, stretch, bend, cohesion):
    n, m = rest.shape[:2]
    index = np.arange(n * m).reshape(n, m)
    tangent = unit(np.diff(rest, axis=1))
    curvature = 1 - (tangent[:, 1:] * tangent[:, :-1]).sum(2)
    for hop in range(1, min(4, m)):
        # Color edges so each substep is a disjoint Gauss-Seidel batch.
        active = np.ones((n, m - hop), bool)
        if hop > 1:
            active = (
                np.lib.stride_tricks.sliding_window_view(
                    curvature, hop - 1, axis=1
                ).max(2)
                > 0.02
            )
        for color in (0, 1):
            take = active & ((np.arange(m - hop) // hop) % 2 == color)
            i = index[:, :-hop][take]
            yield i, i + hop, stretch if hop == 1 else bend, False
    if cohesion is not None:
        i, j = reciprocal_pairs(rest).T
        yield i, j, cohesion, True


def settle(
    points,
    *,
    steps=5,
    sweeps=6,
    dt=1 / 60,
    cancel=0.88,
    rotation=None,
    stretch=1.0e-7,
    bend=1.0e-5,
    cohesion=1.0e-4,
    tether=0.12,
    project=None,
):
    """Damped predictions with within-step XPBD multipliers. Pin two stations.

    project may be a body projection called after each step. This output is a
    proposal, pending final clearance on the skinned physical fibers.
    """
    rest = np.asarray(points, float)
    if (
        rest.ndim != 3
        or rest.shape[1] < 3
        or dt <= 0
        or min(steps, sweeps) < 1
        or min(stretch, bend) < 0
        or (cohesion is not None and cohesion < 0)
        or not 0 <= tether <= 1
        or not 0 <= cancel <= 1
    ):
        raise ValueError("Invalid settling parameters")
    g = np.array([0.0, 9810.0, 0.0])
    acceleration = g - cancel * (g if rotation is None else rotation @ g)
    x = rest.reshape(-1, 3).copy()
    inv = np.ones(rest.shape[:2])
    inv[:, :2] = 0
    inv = inv.ravel()
    groups = []
    for i, j, c, cap in _constraints(rest, stretch, bend, cohesion):
        free = inv[i] + inv[j] > 0
        i, j = i[free], j[free]
        length = np.linalg.norm(x[i] - x[j], axis=1)
        if cap:
            length = 1.08 * length + 0.8
        groups.append((i, j, length, c / dt**2, cap))
    velocity = np.zeros_like(x)
    for _ in range(steps):
        old = x.copy()
        x += inv[:, None] * (0.55 * velocity + acceleration * dt**2)
        x += tether * (rest.reshape(-1, 3) - x)
        multipliers = [np.zeros(len(i)) for i, *_ in groups]
        for _ in range(sweeps):
            for (i, j, length, alpha, cap), lam in zip(
                groups, multipliers, strict=True
            ):
                d = x[i] - x[j]
                dist = np.linalg.norm(d, axis=1)
                delta = (length - dist - alpha * lam) / (inv[i] + inv[j] + alpha)
                if cap:
                    delta = np.minimum(delta, -lam)
                lam += delta
                move = unit(d) * delta[:, None]
                x[i] += inv[i, None] * move
                x[j] -= inv[j, None] * move
        if project is not None:
            x[:] = project(x.reshape(rest.shape)).reshape(-1, 3)
            x[inv == 0] = rest.reshape(-1, 3)[inv == 0]
        velocity = x - old
    return x.reshape(rest.shape)


def clear_rest(rest, proposal, host, faces, radii, attempts=4):
    """Backtrack after restoring lengths. host.bad wraps strand_clearance.

    host.bad must check physical radii, seating and applicable exclusion faces.
    Never return a failed fallback. No per-station mix across attempts.
    """
    rest = np.asarray(rest, float)
    out = rest.copy()
    unresolved = np.arange(len(rest))
    for level in range(attempts):
        if not len(unresolved):
            break
        base = rest[unresolved]
        trial = restore_lengths(
            base, base + (proposal[unresolved] - base) * (0.5**level)
        )
        ok = ~host.bad(trial, radii[unresolved], faces[unresolved])
        out[unresolved[ok]] = trial[ok]
        unresolved = unresolved[~ok]
    if (
        len(unresolved)
        and host.bad(rest[unresolved], radii[unresolved], faces[unresolved]).any()
    ):
        raise ValueError("No safe retained path")
    return out, len(unresolved)
