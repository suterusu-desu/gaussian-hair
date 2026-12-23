"""Derive late edits in the host frame from the calibrated training fit."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from .drape import shoulder_level
from .hair_sculpt import ease
from .raycast import cast


def crown(surface, points):
    """Fair the frontal arch against the scalp and support the rear with optical mass."""
    from .hair_groom import strand_shape

    v = surface.volume
    cfg = surface.config
    scale = cfg.scale
    lo, hi = surface.part[[0, -1], 0]
    filled = (v.support * v.density) > 0.018
    valid = filled.any(axis=1)
    height = v.origin[1] + v.step * filled.argmax(axis=1)
    blur = 4 * scale / v.step
    weight = gaussian_filter(valid.astype(float), blur)
    roof = gaussian_filter(height * valid, blur) / np.maximum(weight, 1e-8)
    start = surface.v[:, 1].min() - scale
    count = 0
    for i in range(0, len(points), 2048):
        p = points[i : i + 2048]
        x, y, z = p.transpose(2, 0, 1)
        distance = np.abs(x - np.interp(z, *surface.part.T))
        top = ease((cfg.tuft_y - y) / (25 * scale))
        zone = top * ease(1 - distance / (66 * scale))
        front = zone * ease((lo + 0.68 * (hi - lo) - z) / (0.35 * (hi - lo)))
        active = front > 0.01
        correction = np.zeros_like(y)
        if active.any():
            samples = p[active]
            samples[:, 1] = start
            rays = np.zeros_like(samples)
            rays[:, 1] = 1
            face, _, t = cast(surface.scene, samples, rays)
            gap = start + t - y[active]
            limit = (6 + 12 * ease(distance[active] / (50 * scale))) * scale
            correction[active] = np.where(
                face >= 0, (gap - limit).clip(0, 19 * scale) * front[active], 0
            )
        coords = np.stack([(x - v.origin[0]) / v.step, (z - v.origin[2]) / v.step])
        target = map_coordinates(roof, coords, order=1)
        evidence = map_coordinates(weight, coords, order=1)
        rear = (
            top
            * ease((94 * scale - distance) / (72 * scale))
            * ease((z - cfg.center_z + 20 * scale) / (51 * scale))
            * ease(evidence / 0.55)
        )
        correction -= rear * np.clip((y - target) * 0.68, 0, 18 * scale)
        # Pin the seated segment and fade in through the first bend.
        arc = np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1)
        fade = ease((arc - arc[:, :1]) / (29 * scale))
        delta = gaussian_filter1d(correction, 2.35, axis=1)[:, 1:] * fade
        # Backtrack on tight curls instead of losing otherwise valid locks.
        base = y[:, 1:].copy()
        pending = np.arange(len(p))
        for gain in (1.0, 0.65, 0.35):
            y[pending, 1:] = base[pending] + gain * delta[pending]
            _, bad = strand_shape(p[pending])
            pending = pending[bad]
            if not len(pending):
                break
        y[pending, 1:] = base[pending]
        delta = y[:, 1:] - base
        count += int((abs(delta).max(1) > scale).sum())
    return count


def recipe(surface, fit, views, count):
    """Use the strongest long arcs in each angular sector, including hidden rear locks."""
    cfg = surface.config
    scale = cfg.scale
    lo, hi = surface.part[[0, -1], 0]
    controls = {
        "views": views,
        "dress_part": {
            "depth_range_mm": [float(lo - 18 * scale), float(hi)],
            "arch_mm": 6.5 * scale,
            "width_mm": 56 * scale,
            "lift_mm": 4 * scale,
            "feather_mm": 20 * scale,
            "opening_mm": 32 * scale,
            "seam_mm": 1.1 * scale,
            "fringe_limit_mm": 2.5 * scale,
        },
    }
    reach = fit[:, -1, 1] - fit[:, 0, 1]
    middle = fit[:, fit.shape[1] // 2]
    angle = np.arctan2(middle[:, 2] - cfg.center_z, middle[:, 0] - cfg.center_x)
    length = np.linalg.norm(np.diff(fit, axis=1), axis=2).sum(1)
    ids = np.flatnonzero(length > np.median(length) * 0.65)
    sectors = np.array_split(ids[np.argsort(angle[ids])], min(20, max(1, len(ids))))
    controls["arcs"] = [
        [
            int(group[np.argmax(reach[group])]),
            0.18,
            1.0,
            max(1, count // 180),
            3.5 * scale,
        ]
        for group in sectors
        if len(group)
    ]
    rear = np.flatnonzero(
        (reach > 155 * scale)
        & (middle[:, 2] > cfg.center_z + 63 * scale)
        & (fit[:, -1, 2] > cfg.center_z + 35 * scale)
    )
    if len(rear):
        controls["underlayer"] = {
            "guides": rear.tolist(),
            "count": max(1, count // 6),
            "width_mm": 7 * scale,
        }
    return controls


def waves(surface, fit):
    """Identify front curtains from supported trajectories on each side of the bust."""
    level = shoulder_level(surface)
    if level is None:
        return
    cfg = surface.config
    scale = cfg.scale
    anchor = level - 58 * scale

    def at(h):
        return fit[np.arange(len(fit)), abs(fit[:, :, 1] - h).argmin(1)]

    high, mid, low = at(anchor), at(level), at(level + 70 * scale)
    for sign in (-1, 1):
        side = (high[:, 0] - cfg.center_x) * sign
        forward = (
            (side > 36 * scale)
            & ((mid[:, 0] - cfg.center_x) * sign > 32 * scale)
            & ((low[:, 0] - cfg.center_x) * sign > 38 * scale)
        )
        forward &= (
            (mid[:, 2] < cfg.center_z + 20 * scale)
            & (low[:, 2] < cfg.center_z + 28 * scale)
            & (high[:, 2] < cfg.center_z + 38 * scale)
        )
        forward &= (fit[:, -1, 1] > level + 72 * scale) & (
            abs(high[:, 1] - anchor) < 14 * scale
        )
        ids = np.flatnonzero(forward)
        if len(ids) < 2:
            continue
        # Exclude routes that cross the median plane again in the lower half.
        ids = ids[(fit[ids, -1, 0] - cfg.center_x) * sign > 18 * scale]
        if len(ids) < 2:
            continue
        order = ids[np.argsort(mid[ids, 0])]
        pick = order[np.linspace(0, len(order) - 1, min(18, len(order)), dtype=int)]
        bounds = sorted([cfg.center_x + sign * k * scale for k in (54, 133)])
        yield {
            "guides": pick.tolist(),
            "anchor_mm": anchor,
            "region_mm": [*bounds, cfg.center_z + 68 * scale],
            "blend_mm": [anchor - 83 * scale, level - 12 * scale],
            "shoulder_mm": level,
            "margin_mm": 4 * scale,
            "spread_mm": 8 * scale,
            "min_length_mm": 132 * scale,
        }


def spread_curtain(surface, points):
    """Redistribute clustered rear ends into neighboring supported gaps.

    Transport a fraction of each horizontal density slice toward its
    blurred density. Limit motion by the projected rear splat field so a
    true split or an unsupported outer edge remains open.
    """
    cfg = surface.config
    unit = cfg.scale
    v = surface.volume
    floor = surface.v[:, 1].max() + 4 * unit
    rear = cfg.center_z + 48 * unit
    z = v.origin[2] + np.arange(v.density.shape[2]) * v.step
    if not (z > rear).any():
        return 0
    region = (v.support * v.density)[:, :, z > rear].sum(2)
    field = gaussian_filter(region, (5 * unit / v.step, 6 * unit / v.step))
    hist = np.zeros_like(field)

    def sample(batch):
        _, y, d = batch.transpose(2, 0, 1)
        rows, cols = np.nonzero(
            (d > rear) & (y > floor) & (np.arange(batch.shape[1]) > 1)
        )
        ij = (batch[rows, cols, :2] - v.origin[:2]) / v.step
        return rows, cols, ij.T

    for start in range(0, len(points), 2048):
        _, _, ij = sample(points[start : start + 2048])
        ix, iy = ij.round().astype(int)
        ok = (ix >= 0) & (ix < len(field)) & (iy >= 0) & (iy < field.shape[1])
        np.add.at(hist, (ix[ok], iy[ok]), 1)
    sigma = unit / v.step
    density = gaussian_filter(hist, (2 * sigma, 7 * sigma))
    goal = gaussian_filter1d(density, 18 * sigma, axis=0)
    goal *= np.clip(field / 0.08, 0, 1)
    shift = np.zeros_like(field)
    grid = np.arange(len(field))
    for j, (src, dst) in enumerate(zip(density.T, goal.T, strict=True)):
        if min(src.sum(), dst.sum()) < 10:
            continue
        a, b = [(w.cumsum() - 0.5 * w) / w.sum() for w in (src, dst)]
        shift[:, j] = np.clip(
            (np.interp(a, b, grid) - grid) * v.step, -16 * unit, 16 * unit
        )
    count = 0
    for start in range(0, len(points), 2048):
        batch = points[start : start + 2048]
        rows, cols, ij = sample(batch)
        delta = np.zeros(batch.shape[:2])
        delta[rows, cols] = map_coordinates(shift, ij, order=1)
        # Shear only the inner layer toward the center of mass to stagger
        # gaps between layers. Retain the visible outer S contours.
        inner = ease(1 - (batch[rows, cols, 2] - rear) / (85 * unit))
        support = map_coordinates(field, ij, order=1)
        delta[rows, cols] -= (
            inner
            * np.clip(support / 0.08, 0, 1)
            * np.clip(
                (batch[rows, cols, 0] - cfg.center_x) * 0.33, -22 * unit, 22 * unit
            )
        )
        delta = gaussian_filter1d(delta, 2.1, axis=1)
        delta *= ease((batch[:, :, 1] - floor) / (24 * unit)) * ease(
            (batch[:, :, 2] - rear) / (21 * unit)
        )
        batch[:, 2:, 0] += delta[:, 2:] * 0.82
        count += int((np.max(abs(delta), axis=1) > unit).sum())
    return count


def round_ends(surface, points, fit):
    """Fit the lower hem to measured terminal support, preserving upstream phase."""
    cfg = surface.config
    scale = cfg.scale
    ends = fit[:, -1]
    lower = ends[:, 1] > cfg.nape_y + 102 * scale
    if lower.sum() < 4:
        return 0
    floor = np.percentile(ends[lower, 1], 86)
    # Only dress unlocked ends below the entire collision host.
    limit = surface.v[:, 1].max() + 4 * scale
    if floor - limit < 30 * scale:
        return 0
    count = 0
    for i in range(0, len(points), 2048):
        p = points[i : i + 2048]
        x, y, z = p.transpose(2, 0, 1)
        use = (y[:, -1] > floor - 65 * scale) & (y[:, -1] > limit + 18 * scale)
        if not use.any():
            continue
        lateral = (x[:, -1] - cfg.center_x) / scale
        side = np.sign(lateral)
        front = z[:, -1] < cfg.center_z + 52 * scale
        # The observed tips define the center of each local curl. Bend
        # toward that center progressively as the distal mass narrows.
        cx = np.full(len(p), cfg.center_x)
        for sign in [-1, 1]:
            group = (
                lower
                & ((ends[:, 0] - cfg.center_x) * sign > 0)
                & (ends[:, 2] < cfg.center_z + 52 * scale)
            )
            if group.any():
                cx[front & (side == sign)] = np.median(ends[group, 0])
        # Keep the actual variation of terminal lengths. Continue the inward
        # turn of each wave around its local center without collapsing the
        # entire curtain onto a single horizontal line.
        span = np.where(front, 44.0, 106.0) * scale
        dx = (x[:, -1] - cx) / span
        bend = np.tanh(dx * 1.6)
        travel = np.linalg.norm(np.diff(p, axis=1), axis=2)
        remaining = np.zeros_like(y)
        remaining[:, :-1] = np.cumsum(travel[:, ::-1], axis=1)[:, ::-1]
        u = np.clip(1 - remaining / (53 * scale), 0, 1) * ease(
            (y - limit) / (19 * scale)
        )
        u[:, :2] = 0
        u *= use[:, None]
        lift = np.clip(0.32 * (floor - y[:, -1] - 7 * scale), 0, 8 * scale)
        x -= u * u * ((np.where(front, 14, 10) * scale) * bend)[:, None]
        z += u * u * (np.where(front, -1, 1) * scale * 14)[:, None]
        delta = ease(u) * lift[:, None] - u**3 * (scale * (4 + 9 * bend**2))[:, None]
        y += np.maximum(delta, np.minimum(limit - y, 0))
        count += int(use.sum())
    return count
