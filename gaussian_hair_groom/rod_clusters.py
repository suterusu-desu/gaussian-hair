"""Metric, phase-aware nesting of microguides in arched macro ribbons."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .optical_depth import ease, unit
from .rod_geometry import distances, respace


def classify(points, count=208, seed=651):
    """Lloyd assignment in position and tangent space with real medoid spines.

    Emphasize the turning shaft over the staggered terminal lengths. Preserve
    each identity even when two locks cross or temporarily overlap in space.
    """
    if type(count) is not int or count < 1 or len(points) == 0:
        raise ValueError("Expected at least one ribbon and one microguide")
    p = respace(points, 11)
    t = unit(np.diff(p, axis=1))
    weights = np.array([0.28, 0.51, 0.69, 0.86, 1, 1, 1, 1, 1, 0.95, 0.66])
    x = np.column_stack(
        ((p * weights[None, :, None]).reshape(len(p), -1), 11 * t.reshape(len(t), -1))
    )
    rng = np.random.default_rng(seed)
    num = min(count, len(x))
    ids = [rng.integers(len(x))]
    error = np.full(len(x), np.inf)
    for _ in range(1, num):
        error = np.minimum(error, ((x - x[ids[-1]]) ** 2).sum(1))
        if error.sum() < 1e-6:
            break
        ids.append(rng.choice(len(x), p=error / error.sum()))
    center = x[ids]
    for _ in range(12):
        sq = cdist(x, center, "sqeuclidean")
        active, index = np.unique(sq.argmin(1), return_inverse=True)
        average = np.zeros((len(active), x.shape[1]))
        np.add.at(average, index, x)
        center = average / np.bincount(index)[:, None]
    cost = ((x - center[index]) ** 2).sum(1)
    rank = np.lexsort((cost, index))
    best = rank[np.r_[True, np.diff(index[rank]) != 0]]
    return index.astype("i4"), best.astype("i4")


def sheet_graph(p, neighbors=7):
    """Soft root sheet neighborhood, rejecting opposite departures along a seam."""
    x = respace(p, max(p.shape[1], 24))
    arc = np.column_stack((np.zeros(len(x)), distances(x).cumsum(1)))
    idx = (arc < 18).sum(1).clip(1, x.shape[1] - 1)
    t = unit(x[np.arange(len(x)), idx] - x[:, 0])
    delta, other = cKDTree(np.column_stack((x[:, 0], t * 10))).query(
        np.column_stack((x[:, 0], t * 10)), k=list(range(1, min(neighbors, len(x)) + 1))
    )
    aligned = (t[:, None] * t[other]).sum(2) > 0.5
    w = np.exp(-((delta / 6.2) ** 2)) * (aligned | (delta < 1.0e-7))
    return other, (w / w.sum(1, keepdims=True)).astype("f")


def nearest_phase(x, spine):
    """Find nearby material coordinates with a smooth, monotone time warp."""
    count, stations = x.shape[:2]
    j = np.arange(stations)[None, :]
    rows = np.arange(count)[:, None]
    best = np.full(x.shape[:2], np.inf)
    phase = np.zeros(x.shape[:2])
    for shift in range(-stations // 5, stations // 5 + 1):
        i = (j + shift).clip(0, stations - 1)
        trial = spine[rows, i]
        cost = ((x - trial) ** 2).sum(2) + (shift * 18 / stations) ** 2
        phase[cost < best] = shift
        best = np.minimum(best, cost)
    u = gaussian_filter1d(phase, stations / 23, axis=1) + j
    u = np.maximum.accumulate(u, axis=1).clip(0, stations - 1)
    return u.astype("f")


def interpolate(x, u):
    i = u.astype(int).clip(0, x.shape[1] - 2)
    r = np.arange(len(x))[:, None]
    return x[r, i] + (u - i)[..., None] * (x[r, i + 1] - x[r, i])


def ribbons(x, center, index, best, width, long):
    """Measure transverse offsets in a moving, outward-facing section.

    Draw shoulders toward an elliptical section, with the filaments near its
    middle slightly proud. Bound the pull on a short or incompatible arc.
    The arch depends on transverse distance, never on a periodic wave model.
    """
    p = x[best][index]
    u = nearest_phase(x, p)
    spine = interpolate(p, u)
    tangent = unit(interpolate(np.gradient(p, axis=1), u))
    radial = (spine - center).astype("f")
    if long:
        radial[..., 1] = np.minimum(radial[..., 1], 26)
    side = unit(np.cross(tangent, radial))
    out = np.cross(side, tangent)
    diff = x - spine
    y = (diff * side).sum(2)
    z = (diff * out).sum(2)
    radius = width[index, None] * 0.5
    b = np.tanh(y / (1.32 * radius))
    h = 0.46 * radius * (0.52 - b * b)
    squeeze = (radius * b - y)[..., None] * side
    camber = (h - 0.60 * z)[..., None] * out
    # Temper the pull for remote outliers. They retain their support without
    # compromising the phase agreement of the core of a wave.
    alignment = (tangent * unit(np.gradient(x, axis=1))).sum(2)
    delta = squeeze + camber
    length = np.linalg.norm(delta, axis=2)
    limit = 13 if long else 6
    gain = (0.48 + 0.52 * ease((alignment - 0.08) / 0.7)) / np.sqrt(
        1 + (length / limit) ** 2
    )
    sigma = max(0.7, x.shape[1] / 48)
    shift = gaussian_filter1d(delta * gain[..., None], sigma, axis=1)
    return u, shift.astype("f")
