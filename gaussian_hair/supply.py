"""Share strands among measured guides by the amount of hair in the photographs.

Guides say where locks run. This says how full each one is, and roots a lock
along its whole path over the scalp instead of only where the guide begins.
"""

import numpy as np
from scipy.sparse import coo_matrix

from .hair_groom import (
    attach,
    place_roots,
    sample,
    scatter,
    settle_locks,
    strand_shape,
)
from .strand_clearance import check


def corners(points, origin, cell, shape):
    """Trilinear cells and weights for points on a coarse grid."""
    at = (points - origin) / cell
    low = np.floor(at).astype(int)
    part = at - low
    offsets = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1)
    offsets = offsets.reshape(-1, 3)
    cells = (low[:, None] + offsets).clip(0, np.asarray(shape) - 1)
    weight = np.where(offsets == 1, part[:, None], 1 - part[:, None]).prod(2)
    return np.ravel_multi_index(np.moveaxis(cells, 2, 0), shape), weight


def demand(curves, volume, scale=1.0, under=None, cell=9.0, rounds=40, cap=10.0):
    """Relative strand counts whose combined length best fills the hair mass.

    `under` holds locks already grown and the part of the total they make up.
    """
    mass = volume.density * volume.support
    index = np.argwhere(mass > 1e-3 * mass.max())
    cell = cell * scale
    origin = np.asarray(volume.origin) - cell
    span = np.asarray(mass.shape) * volume.step
    shape = tuple(np.ceil(span / cell).astype(int) + 3)
    size = int(np.prod(shape))
    ids, weight = corners(volume.origin + index * volume.step, origin, cell, shape)
    amount = weight * mass[tuple(index.T)][:, None]
    target = np.bincount(ids.ravel(), amount.ravel(), size)

    def deposit(lines):
        middle = 0.5 * (lines[:, 1:] + lines[:, :-1])
        length = np.linalg.norm(np.diff(lines, axis=1), axis=2)
        ids, weight = corners(middle.reshape(-1, 3), origin, cell, shape)
        return ids, (weight * length.reshape(-1, 1)).ravel()

    if under is not None and len(under[0]):
        ids, filled = deposit(under[0])
        made = np.bincount(ids.ravel(), filled, size)
        made *= under[1] * target.sum() / made.sum()
        target = np.maximum(target - made, 0.02 * target)
    ids, filled = deposit(curves)
    owner = np.repeat(np.arange(len(curves)), ids.size // len(curves))
    fill = coo_matrix((filled, (owner, ids.ravel())), (len(curves), size)).tocsr()
    total = np.asarray(fill.sum(1)).ravel().clip(min=1e-9)
    share = np.full(len(curves), target.sum() / total.sum())
    for _ in range(rounds):
        made = fill.T @ share
        ratio = np.divide(target, made, out=np.zeros(size), where=made > 1e-9)
        share *= (fill @ ratio) / total
        share = np.minimum(share, cap * share.mean())
    return share / share.sum()


def sound(scalp, probe, curves, host):
    """Guides whose own lock clears the host without folding."""
    trial = settle_locks(scalp, probe, curves.copy(), curves[:, 0], host, None, None)[
        0
    ].astype("f4")
    radii = np.full(trial.shape[:2], 0.043, "f4") * 0.001
    hits = check(probe, trial * 0.001, radii, host, scalp.v * 0.001, scalp.t)[0]
    good = ~(hits.any(1) | strand_shape(trial)[1])
    return good if good.any() else ~good


def curtain_target(config, splats):
    """Measure front share by optical cross section, only for long hanging cuts."""
    width = 146 * config.scale
    low = config.temple_stop_y
    start, stop = low - 0.45 * width, low + 0.84 * width
    divider = config.center_z + 0.12 * width
    _, y, z = splats["x"].T
    if np.quantile(y, 0.9) <= stop:
        return None
    axes = np.linalg.eigvalsh(splats["cov"]).clip(min=0)
    mass = splats["opacity"].ravel() * np.sqrt(axes[:, 1] * axes[:, 2])
    band = (y > start) & (y < stop)
    goal = mass[band & (y > low) & (z < divider)].sum() / max(mass[band].sum(), 1e-12)
    if not 0.01 < goal < 0.9:
        return None
    return tuple(map(float, (start, low, stop, divider, goal)))


def curtain_length(p, target):
    """Compare length in front with total length in an ear-to-shoulder band."""
    start, low, stop, divider, _ = target
    lengths = np.zeros((len(p), 2))
    for a in range(0, len(p), 4096):
        group = p[a : a + 4096]
        mid = 0.5 * (group[:, 1:] + group[:, :-1])
        y, z = mid[..., 1], mid[..., 2]
        edge = np.linalg.norm(np.diff(group, axis=1), axis=-1)
        band = edge * ((y > start) & (y < stop))
        lengths[a : a + len(group), 0] = (band * ((y > low) & (z < divider))).sum(1)
        lengths[a : a + len(group), 1] = band.sum(1)
    return lengths


def allocate(curves, share, target, count, rng):
    """Conserve lock count while matching observed hanging mass in front."""
    from .path_flux import quota

    if target is None:
        return rng.choice(len(share), count, p=share)
    front, length = curtain_length(curves, target).T
    margin = front - target[-1] * length
    groups = [np.flatnonzero(margin > 0), np.flatnonzero(margin <= 0)]
    if any(share[g].sum() <= 0 for g in groups):
        return rng.choice(len(share), count, p=share)
    means = [np.average(margin[g], weights=share[g]) for g in groups]
    fraction = -means[1] / (means[0] - means[1])
    # Keep scarce waves from being replicated into a single dense lock.
    original = share[groups[0]].sum()
    fraction = np.clip(fraction, 0.6 * original, min(1.0, 1.8 * original))
    chosen = [
        rng.choice(g, k, p=share[g] / share[g].sum())
        for g, k in zip(groups, quota([fraction, 1 - fraction], count), strict=True)
    ]
    return rng.permutation(np.concatenate(chosen))


def supply(scalp, probe, curves, host, width, rng, count, under=None, clear=26.0):
    """Grow `count` locks along the guides. Return curves, hosts, weights, owners."""
    scale = scalp.config.scale
    # Give the share of a guide that cannot grow to the neighbours that can.
    usable = np.flatnonzero(sound(scalp, probe, curves, host))
    share = demand(curves[usable], scalp.volume, scale, under)
    owner = usable[
        allocate(curves[usable], share, getattr(scalp, "curtain", None), count, rng)
    ]
    # A lock can be rooted anywhere along the stretch close over the scalp.
    half = curves.shape[1] // 2
    gap = scalp.tree.query(curves[:, :half].reshape(-1, 3), workers=-1)[0]
    over = np.logical_and.accumulate(gap.reshape(-1, half) < clear * scale, axis=1)
    reach = (over.sum(1) - 1).clip(min=0) / (curves.shape[1] - 1)
    start = rng.random(count) * reach[owner]
    start[rng.random(count) < 0.35] = 0
    t = np.linspace(0, 1, curves.shape[1])[None]
    start = start[:, None]
    p = sample(
        curves[owner], start + (1 - start) * t * rng.uniform(0.955, 1.012, (count, 1))
    )
    wide = width[owner, None]
    p += scatter(p, rng, wide[..., None] * rng.uniform(0.35, 2.05, (count, 1, 1)), 0)
    spread = np.where(start > 0, np.maximum(1.65 * wide, 4 * scale), 1.65 * wide)
    root, host, bary = attach(scalp, p[:, 0], rng, spread)
    return place_roots(p, root, scalp.normal[host], 4.0), root, host, bary, owner
