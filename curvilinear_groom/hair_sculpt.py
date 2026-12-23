"""Registered strand editing. All distances are in the input head's millimetres."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .hair_groom import strand_shape
from .strand_binding import unit
from .strand_clearance import check


def ease(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def bridge(src, dst, stop, departure=None):
    """Hermite handoff with the exact incoming and outgoing discrete derivatives."""
    q = dst.copy()
    q[:, :2] = src[:, :2]
    a, b = src[:, 1:2], dst[:, stop : stop + 1]
    d = src[:, 1] - src[:, 0] if departure is None else departure
    e = dst[:, stop + 1] - dst[:, stop]
    u = np.linspace(0, 1, stop)[None, :, None]
    q[:, 1 : stop + 1] = (
        a
        + (b - a) * ease(u)
        + (stop - 1) * u * (1 - u) * ((1 - u) * d[:, None] - u * e[:, None])
    )
    return q


def qualified(s, probe, data, idx, q, early=0):
    if not len(idx):
        return np.zeros(0, bool)
    if not np.array_equal(data["points"][idx, :2], q[:, :2]):
        raise ValueError("Changed follicle or seated edge")
    _, bad = strand_shape(q)
    if early:
        d = unit(np.diff(q[:, : early + 2], axis=1))
        cos = (d[:, 1:] * d[:, :-1]).sum(2)
        bad |= (cos[:, 0] < 0.35) | (cos[:, 1:].min(1) < 0.65)
    v = s.v * 0.001
    r = data["radii"][idx] * 0.001
    hit, _ = check(probe, q * 0.001, r, data["host"][idx], v, s.t)
    shaft = probe.query(v, s.t, q[:, 1:] * 0.001, r[:, 1:], seated=False)
    return ~(bad | hit.any(1) | shaft.any(1))


def part_pairs(points, radius, part, top, width, scale):
    """Pair opposing departures by depth, height, caliber and early direction."""
    k = points.shape[1]
    j = max(3, round(k * 0.22))
    a = points[:, : j + 2]
    x, y, z = a.transpose(2, 0, 1)
    dx = x - np.interp(z, *part.T)
    side = np.sign(dx[:, 0])
    end = dx[:, j - 2 : j + 2].mean(1)
    crossing = (
        (side * end < -width)
        & (abs(dx[:, 0]) < 12 * scale)
        & (y[:, 0] < top)
        & (z[:, 0] >= part[0, 0])
        & (z[:, 0] <= part[-1, 0])
    )
    feat = np.column_stack(
        [
            z[:, 0],
            0.5 * y[:, 0],
            0.35 * abs(dx[:, 1]),
            0.35 * z[:, j // 2],
            0.25 * y[:, j // 2],
            radius * 100,
        ]
    )
    # Bound assignment memory by solving local depth neighborhoods.
    region = np.floor((z[:, 0] - part[0, 0]) / (20 * scale))
    matches = []
    for block in np.unique(region[crossing]):
        loc = crossing & (region == block)
        left = np.flatnonzero(loc & (side < 0))
        right = np.flatnonzero(loc & (side > 0))
        if not len(left) or not len(right):
            continue
        cost = cdist(feat[left], feat[right])
        row, col = linear_sum_assignment(np.minimum(cost, 9 * scale))
        keep = cost[row, col] < 8 * scale
        matches.extend(zip(left[row[keep]], right[col[keep]]))
    return np.asarray(matches, dtype=int).reshape(-1, 2)


def part(s, probe, data):
    p = data["points"]
    cfg = s.config
    x, y, z = p[:, 0].T
    crown = (
        (y < cfg.tuft_y)
        & (abs(x - np.interp(z, *s.part.T)) < 12 * cfg.scale)
        & ~data["wisp"]
    )
    pool = np.flatnonzero(crown)
    pairs = pool[
        part_pairs(
            p[pool], data["radii"][pool, 0], s.part, cfg.tuft_y, s.part_width, cfg.scale
        )
    ]
    stop = max(5, round(0.21 * p.shape[1]))
    idx = pairs.ravel()
    q = bridge(p[idx], p[pairs[:, ::-1].ravel()], stop)
    # Fair the interior of the bridge only, keeping both endpoint tangents.
    for _ in range(5):
        q[:, 3 : stop - 1] = 0.5 * q[:, 3 : stop - 1] + 0.25 * (
            q[:, 2 : stop - 2] + q[:, 4:stop]
        )
    valid = qualified(s, probe, data, idx, q, stop).reshape(-1, 2).all(1)
    used = pairs[valid].ravel()
    p[used] = q[np.repeat(valid, 2)]
    for key in ("parent", "contour"):
        data[key][used] = data[key][pairs[valid, ::-1].ravel()]
    return pairs[valid], {"requested": len(pairs), "accepted": int(valid.sum())}


def frontal(s, probe, data, rng):
    """Vary local exit directions in a surface frame and fair exposed loops."""
    p = data["points"]
    cfg = s.config
    x, y, z = p[:, 0].T
    line = np.interp(z, *s.boundary.T) - y
    seam = abs(x - np.interp(z, *s.part.T))
    edge = ((abs(line) < 12 * cfg.scale) & (z < cfg.front_z)) | (
        (seam < 3 * s.part_width)
        & (y < cfg.tuft_y)
        & (z >= s.part[0, 0])
        & (z <= s.part[-1, 0])
    )
    idx = np.flatnonzero(edge)
    a = p[idx]
    k = max(5, round(0.13 * p.shape[1]))
    n = s.normal[data["host"][idx]]
    tangent = unit(a[:, k] - a[:, 1])
    lateral = unit(np.cross(n, tangent))
    vect = unit(
        tangent
        + n * rng.uniform(0.08, 0.22, (len(a), 1))
        + lateral * rng.normal(0, 0.23, (len(a), 1))
    )
    stride = np.linalg.norm(a[:, k] - a[:, 1], axis=1, keepdims=True) / (k - 1)
    q = bridge(a, a, k, vect * stride)
    marked = (data["contour"][idx] >= 0) | data["wisp"][idx]
    u = np.linspace(0, 1, p.shape[1])
    fade = ease((u - 0.1) / 0.15) * ease((0.98 - u) / 0.15)
    q[marked] += (gaussian_filter1d(a[marked], 1.25, axis=1) - a[marked]) * fade[
        None, :, None
    ]
    good = qualified(s, probe, data, idx, q, k)
    p[idx[good]] = q[good]
    return {
        "requested": len(idx),
        "accepted": int(good.sum()),
        "faired": int((marked & good).sum()),
    }


def extend_underlayer(s, points, available, fit, settings, rng):
    """Continue concealed short fibers through the measured long-hair layer.

    Sort competing rows laterally to avoid crossed bundles. Preserve the
    incoming tangent, use a fitted distal path and spread in the cross-section
    of the layer. Each sublock is an independent optical screening unit.
    """
    import math

    from .hair_fit import resample

    indices = np.asarray(settings["guides"])
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or (indices < 0).any()
        or (indices >= len(fit)).any()
    ):
        raise ValueError("Expected valid underlayer guide indices")
    guides = fit[indices]
    count = int(settings["count"])
    width = float(settings["width_mm"])
    if count < 1 or not 0 < width or not np.isfinite(width) or not len(guides):
        raise ValueError("Expected measured guide indices, width and positive budget")
    scale = s.config.scale
    x, y, z = points[:, 0].T
    short = (points[:, -1, 1] - y) < 0.42 * np.median(
        guides[:, -1, 1] - guides[:, 0, 1]
    )
    rear = (z > s.config.center_z) & (y > s.config.tuft_y)
    ids = np.flatnonzero(short & rear & available)
    # Prefer outward nape departures. Keep enough short hair at the scalp.
    axis = unit(points[ids, 4] - points[ids, 0])
    score = z[ids] + scale * (25 * axis[:, 2] + rng.normal(0, 18, len(ids)))
    ids = ids[np.argsort(-score)[:count]]
    ids = ids[np.argsort(x[ids] + rng.normal(0, 5 * scale, len(ids)))]
    guides = guides[np.argsort(guides[:, len(guides[0]) // 2, 0])]
    k = points.shape[1]
    family = 0
    for guide, rows in zip(guides, np.array_split(ids, len(guides)), strict=True):
        arc, _ = spline(guide)
        for group in np.array_split(rows, max(1, math.ceil(len(rows) / 200))):
            if not len(group):
                continue
            original = points[group]
            level = np.median(original[:, 1, 1]) + 50 * scale
            start = np.argmin(abs(guide[:, 1] - level)) / (len(guide) - 1)
            start = np.clip(start, 0.20, 0.62)
            # Keep the actual measured turns. Vary only the offset and
            # length of each sublock, tapering the offset toward the tip.
            end = rng.uniform(0.945, 1.025)
            ti = np.linspace(start, end, k)
            shape = arc(ti)
            shift = np.array([rng.normal(0, width), 0.0, -rng.uniform(0, width * 2.5)])
            shift = shift + rng.normal(0, 0.4 * width, (len(group), 3))
            leading = np.linalg.norm(shape[0] + shift - original[:, 1], axis=1)
            remaining = np.linalg.norm(np.diff(shape, axis=0), axis=1).sum()
            stop = np.clip(
                round(k * np.median(leading) / (np.median(leading) + remaining)),
                5,
                k // 2,
            )
            dest = original.copy()
            u = np.linspace(0, 1, k - stop)
            dest[:, stop:] = arc(start + (end - start) * u)[None] + shift[:, None] * (
                1 - 0.12 * u[:, None]
            )
            stride = (leading + remaining) / (k - 1)
            initial = unit(original[:, 3] - original[:, 0])
            q = bridge(original, dest, stop, initial * stride[:, None])
            q[:, 2:] = gaussian_filter1d(q, 0.9, axis=1, mode="nearest")[:, 2:]
            for j in range(len(group)):
                q[j, 1:] = resample(q[j, 1:], k - 1)
            yield family, group, q
            family += 1


def dress_part(scalp, probe, data, settings):
    """Compress proud crossings over a measured part and soften its front.

    The vertical reference is a ray hit on the registered scalp. Restrict
    changes to the marked section and keep both seated stations fixed.
    """
    from .raycast import cast

    lo, hi = settings["depth_range_mm"]
    band = settings["width_mm"]
    limit = settings["lift_mm"]
    feather = settings["feather_mm"]
    opening = settings["opening_mm"]
    if not np.isfinite([lo, hi, band, limit, feather, opening]).all() or (
        hi <= lo or min(band, limit, feather, opening) <= 0
    ):
        raise ValueError("Invalid part dressing dimensions")
    p = data["points"]
    stats = {"attempted": 0, "changed": 0, "feathered": 0}
    ids, candidates = [], []
    for start in range(0, len(p), 4096):
        block = p[start : start + 4096]
        x, y, z = block.transpose(2, 0, 1)
        dx = x - np.interp(z, *scalp.part.T)
        band_weight = ease((band - abs(dx)) / (band * 0.55))
        depth = ease((z - lo) / feather) * ease((hi - z) / feather)
        crown = band_weight * depth * (y < scalp.config.tuft_y)
        # A crossed arch is a lock travelling across the part above its
        # neighbours. Retain the underlying volume and same-side sweeps.
        cross = (
            (dx * np.sign(dx[:, :1]) < -scalp.part_width)
            & (depth > 0)
            & (y < scalp.config.tuft_y)
        )
        center = (abs(dx) < 0.27 * band) & (depth > 0) & (y < scalp.config.tuft_y)
        arch = settings.get("arch_mm")
        if arch is None:
            crown *= (cross.any(1) & center.any(1))[:, None]
        elif not np.isfinite(arch) or arch <= 0:
            raise ValueError("Invalid part arch height")
        active = crown > 0
        delta = np.zeros_like(y)
        if active.any():
            samples = block[active]
            origin = scalp.v[:, 1].min() - 1
            samples[:, 1] = origin
            rays = np.zeros_like(samples)
            rays[:, 1] = 1
            hit, _, distance = cast(scalp.scene, samples, rays)
            gap = origin + distance - y[active]
            if arch is not None:
                # The vertical gap exaggerates stand-off at a sloping forehead.
                # Convert the target arch to a local tangent-plane distance.
                cosine = np.abs(scalp.normal[hit, 1])
                side = ease(abs(dx[active]) / band)
                target = arch * (1 + side) / np.maximum(cosine, 0.3)
                excess = (gap - target).clip(0, arch * 2.8)
                delta[active] = np.where(hit >= 0, excess * ease(cosine / 0.6), 0)
            else:
                delta[active] = np.where(hit >= 0, np.maximum(gap - limit, 0), 0)
                crown *= (np.where(center, delta, 0).max(1) > 0.5 * limit)[:, None]
        fade = ease((np.arange(p.shape[1]) - 1) / 6)
        correction = gaussian_filter1d(delta * crown, 1.6, axis=1) * fade
        # Thin only the inner fan at the front edge, leaving distal waves intact.
        edge = np.interp(z, *scalp.boundary.T) - y
        fan = ease((opening - abs(dx)) / (0.8 * opening)) * ease(
            (feather - edge) / feather
        )
        fan *= ease((scalp.config.front_z - z) / feather) * (
            y < scalp.config.frontage_y
        )
        weight = fan.max(1)
        stats["feathered"] += int((weight > 0.01).sum())
        arc = np.linalg.norm(np.diff(block, axis=1), axis=2).cumsum(1)
        falloff = np.column_stack(
            [np.ones(len(block)), ease(1 - arc / (feather * 2.5))]
        )
        data["radii"][start : start + len(block)] *= (
            1 - 0.84 * weight[:, None] * falloff
        )
        q = block.copy()
        q[:, :, 1] += correction
        q[:, :, 1] -= 0.35 * feather * gaussian_filter1d(fan, 1.5, axis=1) * fade
        if arch is not None:
            outward = gaussian_filter1d(fan, 1.5, axis=1) * fade
            q[:, :, 0] += np.sign(dx[:, :1]) * outward * arch
        sel = np.flatnonzero(np.max(abs(q[:, :, 1] - y), axis=1) > 0.05)
        ids.append(start + sel)
        candidates.append(q[sel])
    indices = np.concatenate(ids)
    trial = np.concatenate(candidates)
    valid = qualified(scalp, probe, data, indices, trial)
    for strength in (0.72, 0.42):
        remaining = np.flatnonzero(~valid)
        if not len(remaining):
            break
        choose = indices[remaining]
        partial = p[choose] + strength * (trial[remaining] - p[choose])
        ok = qualified(scalp, probe, data, choose, partial)
        trial[remaining[ok]] = partial[ok]
        valid[remaining[ok]] = True
    p[indices[valid]] = trial[valid]
    stats.update(attempted=len(indices), changed=int(valid.sum()))
    if "seam_mm" in settings:
        # Remove only stray locks that traverse the open part at height.
        # A root beside the part, or a crossing under its canopy, is retained.
        width = settings["seam_mm"]
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Invalid seam width")
        keep = np.ones(len(p), bool)
        for start in range(0, len(p), 4096):
            block = p[start : start + 4096]
            x, y, z = block.transpose(2, 0, 1)
            dx = x - np.interp(z, *scalp.part.T)
            cross = (
                (dx[:, 1:] * dx[:, :-1] <= 0)
                & (y[:, 1:] < scalp.config.tuft_y)
                & (z[:, 1:] > lo)
                & (z[:, 1:] < hi)
            )
            i, j = np.nonzero(cross)
            f = abs(dx[i, j]) / np.maximum(abs(dx[i, j]) + abs(dx[i, j + 1]), 1e-8)
            target = block[i, j] + f[:, None] * (block[i, j + 1] - block[i, j])
            rays = np.zeros_like(target)
            rays[:, 1] = 1
            if len(i):
                hit, _, gap = cast(scalp.scene, target, rays)
                threshold = width
                if "arch_mm" in settings:
                    threshold = width + feather * ease(
                        1 - (hi - target[:, 2]) / (2 * feather)
                    )
                keep[start + i[(hit >= 0) & (gap > threshold) & (j > 1)]] = False
            if "fringe_limit_mm" in settings:
                limit_mm = settings["fringe_limit_mm"]
                if not np.isfinite(limit_mm) or limit_mm <= 0:
                    raise ValueError("Invalid fringe extension")
                over = y - np.interp(z, *scalp.boundary.T)
                escaped = (
                    (z < scalp.config.front_z) & (abs(dx) < opening) & (over > limit_mm)
                )
                keep[start : start + len(block)] &= ~escaped.any(1)
        stats["seam_and_fringe_removed"] = int((~keep).sum())
        for key in data:
            data[key] = data[key][keep]
    return stats


def spline(points):
    d = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    keep = np.r_[True, np.diff(d) > 1e-6]
    if keep.sum() < 3:
        raise ValueError("Degenerate traced arc")
    return CubicSpline(d[keep] / d[-1], points[keep], bc_type="natural"), d[-1]


def sculpt_arc(points, eligible, arc, count, width, rng, tail=True, scale=1.0):
    """Match measured mid-shaft or terminal arcs, retaining coherent sublocks."""
    curve, length = spline(arc)
    tangent = unit(curve(0.1) - curve(0))
    n, k = points.shape[:2]
    cost = np.full(n, np.inf)
    starts = np.zeros(n, int)
    ends = np.zeros(n, int)
    for start in range(3, k - 7, max(1, k // 30)):
        delta = points[:, start] - arc[0]
        ids = np.flatnonzero(eligible & ((delta**2).sum(1) < (24 * scale) ** 2))
        if not len(ids):
            continue
        # Score lengths only for near starts, before assigning any fibers.
        row = points[ids, start:]
        align = unit(row[:, 2] - row[:, 0]) @ tangent
        final = np.linalg.norm(row - arc[-1], axis=2)
        last = (
            np.full(len(ids), row.shape[1] - 1) if tail else final[:, 6:].argmin(1) + 6
        )
        r = np.arange(len(ids))
        remain = np.linalg.norm(np.diff(row, axis=1), axis=2).cumsum(1)[r, last - 1]
        score = (
            np.linalg.norm(delta[ids], axis=1)
            + 5 * scale * (1 - align)
            + (0.32 if tail else 0.62) * final[r, last]
            + 0.37 * abs(remain - length)
        )
        win = (score < cost[ids]) & (score < 41 * scale) & (align > -0.2)
        selected = ids[win]
        starts[selected] = start
        ends[selected] = start + last[win]
        cost[selected] = score[win]
    take = np.argsort(cost)[:count]
    take = take[np.isfinite(cost[take])]
    q = points[take].copy()
    # Subgroups share a small arc-length offset. Retain cross-section from
    # the original locks, with no periodic displacement or invented waves.
    groups = max(1, round(np.sqrt(len(take))))
    phase = rng.uniform(-0.025, 0.025, groups)
    offset = rng.normal(0, width * 0.46, (groups, 3))
    for i, idx in enumerate(take):
        start, end = starts[idx], ends[idx]
        t = np.linspace(0, 1, end - start + 1)
        w = ease(t / 0.24)
        if not tail:
            w *= ease((1 - t) / 0.24)
        family = i % groups
        target = curve(t + phase[family] * t * (1 if tail else 1 - t))
        residual = q[i, start : end + 1] - curve(t)
        residual *= np.minimum(
            1, width / np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), 1e-6)
        )
        target += offset[family] + 0.48 * residual
        segment = q[i, start : end + 1]
        segment += w[:, None] * (
            gaussian_filter1d(target, 0.7, axis=0, mode="nearest") - segment
        )
    return take, q
