"""Optional optical envelope, sparse spacing constraints and local reflectance."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree


def pigment(candidate, volume, splats):
    """Transfer local log-color residuals to three reflectance anchors per lock."""
    xyz, rgb, opacity = (splats[k] for k in ("x", "rgb", "opacity"))
    if (
        rgb.shape != xyz.shape
        or opacity.shape != (len(xyz),)
        or not np.isfinite(rgb).all()
        or rgb.min() < 0
        or rgb.max() > 1
    ):
        raise ValueError("Expected normalized splat RGB")
    weight = opacity * volume.lookup(volume.support, xyz)
    valid = weight > 0
    if not valid.any():
        raise ValueError("No supported pigment samples")
    x = xyz[valid]
    w = weight[valid]
    logs = np.log(np.maximum(rgb[valid], 0.01))
    logs = logs.clip(*np.percentile(logs, [5, 95], axis=0))
    # Normalize smooth illumination in optical-mass weighted log space.
    cells = np.floor((x - x.min(0)) / 5).astype(int)
    shape = cells.max(0) + 1
    if np.prod(shape) > 8_000_000:
        raise ValueError("Oversized color field")
    index = tuple(cells.T)

    def blur(values):
        grid = np.zeros(shape)
        np.add.at(grid, index, values * w)
        return gaussian_filter(grid, 4)[index]

    norm = blur(np.ones(len(x)))
    residual = logs - np.column_stack([blur(c) / norm for c in logs.T])
    groups, ids = np.unique(candidate["parent"], return_inverse=True)
    points = candidate["points"]
    sample = points[
        :, np.rint(np.linspace(0.07, 0.94, 9) * (points.shape[1] - 1)).astype(int)
    ]
    centers = np.zeros((len(groups), 9, 3))
    np.add.at(centers, ids, sample)
    centers /= np.bincount(ids)[:, None, None]
    distance, idx = cKDTree(x).query(centers, k=list(range(1, min(16, len(x)) + 1)))
    wt = w[idx] * np.exp(-0.5 * (distance / 6) ** 2)
    local = (residual[idx] * wt[..., None]).sum(2) / np.maximum(
        wt.sum(2)[..., None], 1e-8
    )
    local *= np.exp(-0.5 * (distance[:, :, :1] / 14) ** 2)
    # Use chromaticity for local variation. Residual studio light can
    # darken roots slightly, but never raise the root or lower the tip.
    signal = local.reshape(-1, 3, 3, 3).mean(2)
    value = signal.mean(2, keepdims=True)
    chroma = (signal - value).clip(-0.14, 0.14)
    gain = np.exp(chroma)
    base = candidate["colors"].astype(float)
    root = candidate.get("root_colors", base)
    luma = np.array([0.2126, 0.7152, 0.0722])
    mid = base @ luma
    targets = [
        np.minimum(root @ luma, mid) * np.exp(value[ids, 0, 0].clip(-0.24, 0)),
        mid,
        mid * np.exp(value[ids, 2, 0].clip(0, 0.12)),
    ]
    for j, (key, anchor) in enumerate(
        [("root_colors", root), ("colors", base), ("tip_colors", base)]
    ):
        color = anchor * gain[ids, j]
        color *= (targets[j] / np.maximum(color @ luma, 1e-12))[:, None]
        # Desaturate towards equal-energy gray if a channel leaves gamut.
        blend = np.clip(
            (1 - targets[j]) / np.maximum(color.max(1) - targets[j], 1e-10), 0, 1
        )
        candidate[key] = (
            (targets[j][:, None] + blend[:, None] * (color - targets[j][:, None]))
            .clip(0, 1)
            .astype("f4")
        )
    candidate.setdefault("root_fade", np.full(len(base), 0.28, "f4"))
    return {"locks": len(groups), "gain": np.percentile(gain, [5, 50, 95]).tolist()}


def spacing(points, gap):
    """One Jacobi step on nearest-neighbour pairs at a common shaft station."""
    d, j = cKDTree(points).query(points, k=2, distance_upper_bound=gap)
    i = np.flatnonzero(d[:, 1] < gap)
    j = j[i, 1]
    i, j = np.unique(np.sort(np.column_stack([i, j]), axis=1), axis=0).T
    diff = points[i] - points[j]
    length = np.linalg.norm(diff, axis=1)
    diff[length == 0] = [1, 0, 0]
    push = 0.5 * diff * ((gap - length) / np.where(length == 0, 1, length))[:, None]
    delta = np.zeros_like(points)
    np.add.at(delta, i, push)
    np.add.at(delta, j, -push)
    return (
        delta / np.maximum(1, np.bincount(np.r_[i, j], minlength=len(points)))[:, None]
    )


def settle(points, volume, margin_mm=3, spacing_mm=0.5, threshold=0.012, max_move_mm=4):
    """Soft distance-field projection with pinned seats. Always recheck the host."""
    settings = [margin_mm, spacing_mm, threshold, max_move_mm]
    if not np.isfinite(settings).all() or min(settings) < 0 or threshold == 0:
        raise ValueError("Invalid envelope settings")
    occupied = volume.density * volume.support >= threshold
    if not occupied.any():
        raise ValueError("Empty envelope")
    indices = distance_transform_edt(
        ~occupied, return_distances=False, return_indices=True
    )
    # Work at every third station, then diffuse along the shaft, retaining bends.
    n = points.shape[1]
    stations = np.unique(np.r_[np.arange(2, n, 3), n - 1])
    samples = points[:, stations]
    delta = np.empty_like(samples)
    for k, p in enumerate(samples.transpose(1, 0, 2)):
        cell = (
            np.rint((p - volume.origin) / volume.step)
            .astype(int)
            .clip(0, np.array(occupied.shape) - 1)
        )
        nearest = indices[(slice(None), *cell.T)].T * volume.step + volume.origin
        direction = nearest - p
        length = np.linalg.norm(direction, axis=1)
        pull = (length - margin_mm).clip(0, max_move_mm)
        delta[:, k] = direction * (pull / np.maximum(length, 1e-6))[:, None]
        if spacing_mm:
            delta[:, k] += 0.65 * spacing(p + delta[:, k], spacing_mm)
    delta = gaussian_filter1d(delta, 0.85, axis=1, mode="nearest")
    for k in range(2, n):
        hi = min(np.searchsorted(stations, k), len(stations) - 1)
        lo = max(hi - 1, 0)
        t = (k - stations[lo]) / max(1, stations[hi] - stations[lo])
        move = delta[:, lo] * (1 - t) + delta[:, hi] * t
        points[:, k] += min(1.0, (k - 1) / 5) * move
    return {
        "displacement_mm": np.percentile(
            np.linalg.norm(delta, axis=2), [50, 95, 100]
        ).tolist()
    }


def turn_allowance(points, ceiling=58.0):
    """Simultaneous per-vertex displacement balls, in input length units.

    Each end of an edge may move by half its rotation budget. The difference
    then fits in a ball subtending half the tighter adjacent angular slack.
    """
    if not 0 < ceiling < 180:
        raise ValueError("Invalid turn limit")
    edge = np.diff(np.asarray(points, float), axis=-2)
    length = np.linalg.norm(edge, axis=-1)
    if np.any(length <= 0):
        raise ValueError("Zero edge")
    t = edge / length[..., None]
    turn = np.arccos((t[..., 1:, :] * t[..., :-1, :]).sum(-1).clip(-1, 1))
    slack = np.maximum(0, np.deg2rad(ceiling) - turn)
    angle = np.full_like(length, np.deg2rad(ceiling))
    angle[..., :-1] = np.minimum(angle[..., :-1], slack)
    angle[..., 1:] = np.minimum(angle[..., 1:], slack)
    budget = 0.5 * length * np.sin(0.5 * angle)
    return np.concatenate(
        [
            np.zeros_like(budget[..., :1]),
            np.minimum(budget[..., 1:], budget[..., :-1]),
            budget[..., -1:],
        ],
        axis=-1,
    )


def clump_offset(offset, normal, damping=0.65, *, tangent=None, spread=None):
    """Damp normal pull. Optionally remove axial slip and limit ribbon travel."""
    if not 0 <= damping <= 1:
        raise ValueError("Invalid damping")
    delta = np.asarray(offset, float)
    n = np.asarray(normal, float)
    if tangent is not None:
        axis = np.asarray(tangent, float)
        axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1.0e-12)
        delta = delta - axis * (axis * delta).sum(-1, keepdims=True)
        n = n - axis * (axis * n).sum(-1, keepdims=True)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.0e-12)
    move = delta - damping * n * (delta * n).sum(-1, keepdims=True)
    if spread is not None:
        if np.any(np.asarray(spread) < 0):
            raise ValueError("Invalid clump spread")
        limit = (
            0.46
            * np.asarray(spread)
            / np.maximum(np.linalg.norm(move, axis=-1), 1.0e-12)
        )
        move = move * np.minimum(1.0, limit)[..., None]
    return move


def clamp_finish(points, offset, clearance, ceiling=58.0):
    limit = np.minimum(np.maximum(0, clearance), turn_allowance(points, ceiling))
    ratio = limit / np.maximum(1.0e-12, np.linalg.norm(offset, axis=-1))
    return offset * np.minimum(1, ratio)[..., None]


def laplacian_map(points, weight=1.0, k=4):
    """Frozen symmetric I + weight L, including strand edges and spatial kNN.

    Encode with A @ x.reshape(-1,3), decode by solving with the same matrix.
    """
    from scipy.sparse import coo_matrix, diags

    if weight < 0 or k < 0:
        raise ValueError("Invalid graph parameters")
    x = np.asarray(points, float)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("Expected a dense strand batch")
    ids = np.arange(x.shape[0] * x.shape[1]).reshape(x.shape[:2])
    a, b = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    if k:
        flat = x.reshape(-1, 3)
        j = cKDTree(flat).query(flat, k=list(range(1, min(k + 1, len(flat)) + 1)))[1]
        i = np.broadcast_to(np.arange(len(flat))[:, None], j.shape)
        valid = (i != j) & (np.cumsum(i != j, axis=1) <= k)
        a, b = np.r_[a, i[valid]], np.r_[b, j[valid]]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(ids.size,) * 2).tocsr()
    adj = adj.maximum(adj.T)
    adj.data.fill(1.0)
    return diags(1 + weight * adj.sum(1).A1) - weight * adj
