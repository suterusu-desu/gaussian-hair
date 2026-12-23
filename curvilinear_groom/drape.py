"""Shape hanging locks around a registered bust using its actual surface."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .raycast import cast


def shoulder_route(
    scene, vertices, points, start, margin, forward_locks=(), *, hanging=False
):
    """Choose the less disruptive side of the bust for each whole lock.

    Cast parallel to the capture depth axis to avoid a nearest-surface flip
    through the middle of the neck. Propagate the required change in both
    directions along the strand so the ends can continue past a cut base.
    """
    if not np.isfinite([start, margin]).all() or margin <= 0:
        raise ValueError("Expected a finite start height and positive bust margin")
    selected = np.flatnonzero(points[:, :, 1].max(1) >= start)
    if not len(selected):
        return
    bounds = vertices[:, 2].min() - margin, vertices[:, 2].max() + margin
    for i in range(0, len(selected), 4096):
        ids = selected[i : i + 4096]
        p = points[ids]
        mask = p[:, :, 1] >= start
        samples = p[mask]
        rays = np.zeros_like(samples)
        changes = []
        for origin, sign in zip(bounds, (1, -1), strict=True):
            rays[:, 2] = sign
            samples[:, 2] = origin
            hit, _, distance = cast(scene, samples, rays)
            depth = origin + sign * distance
            delta = sign * (p[:, :, 2][mask] - depth) + margin
            change = np.zeros(mask.shape)
            change[mask] = np.where(hit >= 0, np.maximum(delta, 0), 0)
            changes.append(change)
        front, rear = changes
        forward = (front**2).sum(1) < (rear**2).sum(1)
        # Identify a lock by where it falls *above* the shoulder, before
        # a local nearest-side test could redirect its distal wave.
        anchor = p[np.arange(len(p)), abs(p[:, :, 1] - start).argmin(1)]
        for left, right, depth in forward_locks:
            if not np.isfinite([left, right, depth]).all() or left >= right:
                raise ValueError("Invalid front lock region")
            forward |= (
                (anchor[:, 0] >= left)
                & (anchor[:, 0] <= right)
                & (anchor[:, 2] <= depth)
            )
        offset = np.where(forward[:, None], front, rear)
        # Bound slope along the path independent of the number of stations.
        distance = np.linalg.norm(np.diff(p, axis=1), axis=2)
        slope = 0.58
        if hanging:
            # Do not wrap hanging ends underneath an artificial bust cut.
            # Carry clearance downstream and distribute the approach over
            # the upper shaft rather than tracing the edge of the shoulder.
            carried = np.maximum.accumulate(offset, axis=1)
            # Relax back toward the observed guide below the shoulder.
            below = (p[:, :, 1] - vertices[:, 1].max()).clip(min=0)
            span = max(1, np.ptp(vertices[:, 0]) * 0.35)
            offset = np.maximum(offset, carried * np.exp(-((below / span) ** 2)))
            slope = 0.5
        for j in range(1, p.shape[1]):
            offset[:, j] = np.maximum(
                offset[:, j], offset[:, j - 1] - slope * distance[:, j - 1]
            )
        for j in range(p.shape[1] - 2, -1, -1):
            offset[:, j] = np.maximum(
                offset[:, j], offset[:, j + 1] - slope * distance[:, j]
            )
        sigma = max(2, 15 / max(1, np.median(distance))) if hanging else 2
        smooth = gaussian_filter1d(
            maximum_filter1d(offset, int(2 * sigma) + 1, axis=1), sigma, axis=1
        )
        fade = np.clip((np.arange(p.shape[1]) - 1) / 6, 0, 1)
        points[ids, :, 2] += smooth * np.where(forward, -1, 1)[:, None] * fade


def forward_wave(
    scalp,
    probe,
    data,
    fit,
    *,
    guides,
    anchor_mm,
    region_mm,
    blend_mm,
    shoulder_mm,
    margin_mm,
    min_length_mm,
    spread_mm=0,
):
    """Drape selected lateral locks over a bust along measured hanging guides.

    Identify source locks above the shoulder. Match the shaft by height,
    preserve the existing cross-section and keep the exact seated edges.
    """
    from .hair_sculpt import ease, qualified

    left, right, depth = region_mm
    start, end = blend_mm
    indices = np.asarray(guides)
    if (
        not np.isfinite(
            [
                left,
                right,
                depth,
                start,
                end,
                anchor_mm,
                shoulder_mm,
                margin_mm,
                min_length_mm,
                spread_mm,
            ]
        ).all()
        or left >= right
        or end <= start
        or margin_mm <= 0
        or min_length_mm <= 0
        or spread_mm < 0
        or indices.ndim != 1
        or not len(indices)
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= len(fit)
    ):
        raise ValueError("Invalid drape region or guide list")
    p = data["points"]
    anchor = p[np.arange(len(p)), abs(p[:, :, 1] - anchor_mm).argmin(1)]
    x, y, z = anchor.T
    ids = np.flatnonzero(
        (x >= left)
        & (x <= right)
        & (z <= depth)
        & (abs(y - anchor_mm) < 10)
        & (p[:, :, 1].max(1) - anchor_mm >= min_length_mm)
    )
    if not len(ids):
        return {"attempted": 0, "changed": 0}
    parent, groups = np.unique(data["parent"][ids], return_inverse=True)
    centers = np.zeros((len(parent), 3))
    np.add.at(centers, groups, anchor[ids])
    centers /= np.bincount(groups)[:, None]
    # Assign outer locks to outer wave paths. Avoid a discontinuous switch
    # to the back of the shoulder when the terminal wave turns inwards.
    arcs = fit[indices]
    mid = arcs[np.arange(len(arcs)), abs(arcs[:, :, 1] - shoulder_mm).argmin(1)]
    order = np.argsort(centers[:, 0] + 0.16 * centers[:, 2])
    ranked = np.argsort(mid[:, 0] + 0.16 * mid[:, 2])
    # Interpolate between adjacent measured waves by parent rank. The
    # original strand offsets alone only reproduce the width of one bundle.
    rank = np.empty(len(parent), float)
    rank[order] = np.linspace(0, len(indices) - 1, len(order))
    assignment = np.rint(rank).astype(int)
    batches = []
    for j, guide in enumerate(arcs[ranked]):
        locks = np.flatnonzero(assignment == j)
        local = np.flatnonzero(np.isin(groups, locks))
        if not len(local):
            continue
        rows = ids[local]
        q = p[rows].copy()
        arc = guide[np.r_[True, np.diff(np.maximum.accumulate(guide[:, 1])) > 0]]
        if len(arc) < 3 or arc[-1, 1] < shoulder_mm:
            raise ValueError("Guide does not reach the shoulder")
        height = gaussian_filter1d(q[:, :, 1], 1, axis=1)
        t = ease((height - start) / (end - start))
        t[:, :2] = 0
        phase = centers[groups[local], 2] - np.median(centers[locks, 2])
        sample = height + t * np.tanh(phase[:, None] / 18) * spread_mm * 1.6
        for axis in (0, 2):
            target = np.interp(sample, arc[:, 1], arc[:, axis])
            if spread_mm:
                r = rank[groups[local]] - j
                for sign in [-1, 1]:
                    if not 0 <= j + sign < len(ranked):
                        continue
                    neighbor = arcs[ranked[j + sign]]
                    other = neighbor[
                        np.r_[True, np.diff(np.maximum.accumulate(neighbor[:, 1])) > 0]
                    ]
                    toward = np.interp(sample, other[:, 1], other[:, axis])
                    target += np.maximum(0, sign * r[:, None]) * (toward - target)
                deviation = centers[groups[local], axis] - centers[locks, axis].mean()
                target += spread_mm * np.tanh(deviation[:, None] / max(1, spread_mm))
            offset = anchor[rows, axis] - centers[groups[local], axis]
            residual = q[:, :, axis] - gaussian_filter1d(q[:, :, axis], 5, axis=1)
            q[:, :, axis] += t * (
                gaussian_filter1d(target, 1.6, axis=1)
                + offset[:, None]
                + 0.65 * residual
                - q[:, :, axis]
            )
        shoulder_route(
            scalp.scene,
            scalp.v,
            q,
            shoulder_mm,
            margin_mm,
            [(-1e6, 1e6, 1e6)],
            hanging=True,
        )
        # Redistribute stretched edges without disturbing the two pinned stations.
        from .hair_fit import resample

        for path in q:
            path[2:] = resample(path[1:], len(path) - 1)[1:]
        batches.append((rows, q))
    # Build the collision acceleration structure once for the whole proposal.
    rows = np.concatenate([a for a, _ in batches])
    q = np.concatenate([b for _, b in batches])
    good = qualified(scalp, probe, data, rows, q)
    p[rows[good]] = q[good]
    stops = np.cumsum([len(a) for a, _ in batches])
    accepted = [int(g.sum()) for g in np.split(good, stops[:-1])]
    return {"attempted": len(ids), "changed": sum(accepted), "by_guide": accepted}


def fair_part(points, part, envelope, width):
    """Ease raised arcs into a measured upper silhouette near the part."""
    curve = np.asarray(envelope, float)
    if (
        curve.ndim != 2
        or curve.shape[1] != 2
        or len(curve) < 2
        or np.any(np.diff(curve[:, 0]) <= 0)
        or not np.isfinite(curve).all()
        or not np.isfinite(width)
        or width <= 0
    ):
        raise ValueError(
            "Expected increasing depth, finite crown heights and positive band"
        )
    x, y, z = points.transpose(2, 0, 1)
    distance = abs(x - np.interp(z, *part.T))
    band = np.exp(-((distance / width) ** 4))
    raised = np.logaddexp(0, (np.interp(z, *curve.T) - y) / 2) * 2
    fade = np.clip((np.arange(y.shape[1]) - 1) / 6, 0, 1)
    y += gaussian_filter1d(raised * band, 1.6, axis=1) * fade


def conform(scalp, points, profile):
    """Initial shaping only. The release probe still qualifies every edge."""
    if "shoulder_y_mm" in profile:
        shoulder_route(
            scalp.scene,
            scalp.v,
            points,
            profile["shoulder_y_mm"],
            profile.get("shoulder_margin_mm", 4),
            profile.get("forward_locks", ()),
        )
    if "part_envelope_mm" in profile:
        fair_part(
            points, scalp.part, profile["part_envelope_mm"], profile["part_band_mm"]
        )


def shoulder_level(s):
    # Detect the first flare beyond head width below the scalp.
    cfg = s.config
    lateral = abs(s.v[:, 0] - cfg.center_x)
    flank = s.v[(lateral > 94 * cfg.scale) & (s.v[:, 1] > cfg.nape_y), 1]
    if not len(flank):
        return None
    return float(max(cfg.nape_y, np.percentile(flank, 1) - 45 * cfg.scale))
