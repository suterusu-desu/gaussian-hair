"""Local curve energies and multi-directional sheet regularization in mm."""

import numpy as np
from scipy.linalg import solveh_banded

from .path_flux import fair_delta
from .strand_binding import unit


def elastic(points, weight=0.39):
    """Free-end pentadiagonal Cholesky fairing, with no endpoint padding."""
    p = np.asarray(points, float)
    if weight < 0 or p.ndim not in (2, 3):
        raise ValueError("Invalid elastic system")
    if p.shape[-2] < 3:
        return p.copy()
    return fair_delta(p.reshape(-1, *p.shape[-2:]), weight**0.25).reshape(p.shape)


def remove_kinks(path, ceiling=58.0, iterations=12):
    """Project a three-point turn onto the feasible cosine half-space."""
    q = np.array(path, float)
    bound = np.cos(np.deg2rad(ceiling))
    for _ in range(iterations):
        touched = False
        for i in range(1, len(q) - 1):
            a, b = q[i] - q[i - 1], q[i + 1] - q[i]
            u, v = unit(a), unit(b)
            c = u @ v
            if c >= bound - 1.0e-10:
                continue
            ga = (v - c * u) / max(np.linalg.norm(a), 1.0e-10)
            gb = (u - c * v) / max(np.linalg.norm(b), 1.0e-10)
            grad = np.stack([-ga, ga - gb, gb])
            if i == 1:
                grad[0] = 0
            if i == len(q) - 2:
                grad[-1] = 0
            if np.linalg.norm(grad) < 1.0e-10:
                q[i] = (q[i - 1] + q[i + 1]) * 0.5
            else:
                q[i - 1 : i + 2] += grad * ((bound - c) / (grad * grad).sum())
            touched = True
        if not touched:
            break
    return q


def fillet(a, b, c, radius, steps=6):
    """Sample only the tangent circular arc, trimming at most half either leg."""
    if radius <= 0 or steps < 1:
        raise ValueError("Invalid fillet")
    a, b, c = np.asarray([a, b, c], float)
    u, v = unit(b - a), unit(c - b)
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1.0e-10:
        if u @ v < 0.99:
            raise ValueError("No unique tangent circle")
        return b[None]
    theta = np.arccos(np.clip(u @ v, -1.0, 1.0))
    leg = min(
        radius * np.tan(theta / 2),
        0.5 * np.linalg.norm(b - a),
        0.5 * np.linalg.norm(c - b),
    )
    r = leg / np.tan(theta / 2)
    normal = np.cross(unit(axis), u)
    center = b - leg * u + r * normal
    t = np.linspace(0, theta, steps + 1)[:, None]
    return center + r * (np.sin(t) * u - np.cos(t) * normal)


def sheet_comb(points, cell_mm=4.0, cosine=0.8, weight=1.0, strength=0.25):
    """At most three directed modes per cell, then a tridiagonal shaft solve.

    Overflow modes abstain. Remove tangential attraction and pin both seat
    stations. This is a proposal and requires a clearance check.
    """
    p = np.asarray(points, float)
    if cell_mm <= 0 or weight < 0 or p.ndim != 3 or p.shape[1] < 3:
        raise ValueError("Invalid sheet dimensions")
    t = unit(np.gradient(p, axis=1)).reshape(-1, 3)
    x = p.reshape(-1, 3)
    cells = np.floor(x / cell_mm).astype(int)
    # First unmatched sample in each cell opens its next mode. Vectorizing
    # by mode keeps the number of passes bounded even in very dense patches.
    shape = np.ptp(cells, axis=0) + 1
    key = np.ravel_multi_index((cells - cells.min(0)).T, shape)
    _, cell = np.unique(key, return_inverse=True)
    cell = cell.ravel()
    count = int(cell.max()) + 1
    limit = len(cell)
    best = np.full(limit, -np.inf)
    owners = np.full(limit, -1, int)
    for mode in range(3):
        seed = np.full(count, limit, int)
        new = np.flatnonzero(best < cosine)
        if not len(new):
            break
        np.minimum.at(seed, cell[new], new)
        source = seed[cell]
        i = np.flatnonzero(source <= np.arange(limit))
        dot = np.einsum("ij,ij->i", t[i], t[source[i]])
        selected = (dot >= cosine) & (dot >= best[i])
        best[i[selected]] = dot[selected]
        owners[i[selected]] = mode * count + cell[i[selected]]
    valid = owners >= 0
    idx = owners[valid]
    sums = np.zeros((3 * count, 3))
    np.add.at(sums, idx, x[valid])
    delta = np.zeros_like(x)
    delta[valid] = sums[idx] / np.bincount(idx)[idx, None] - x[valid]
    delta -= t * (t * delta).sum(1, keepdims=True)
    m = p.shape[1] - 2
    band = np.full((2, m), -weight)
    band[0] = 1 + 2 * weight
    band[0, -1] -= weight
    rhs = delta.reshape(p.shape)[:, 2:].transpose(1, 0, 2).reshape(m, -1)
    result = p.copy()
    move = solveh_banded(band[: min(2, m)], rhs, lower=True)
    result[:, 2:] += strength * move.reshape(m, len(p), 3).transpose(1, 0, 2)
    return result
