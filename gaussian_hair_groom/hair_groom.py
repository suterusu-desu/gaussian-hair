"""Turn fitted bundles into tapered connected strands seated on a triangle mesh.

All authoring coordinates are millimetres. The independent clearance probe,
including its follicle exception and barycentric transport, runs in metres.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .config import GroomConfig
from .hair_fit import Scalp, resample
from .hair_volume import Capture, Volume, validate_views
from .strand_binding import transport, triangle_feet, unit
from .strand_clearance import Probe, check


def attach(scalp, locations, rng, spread):
    """Choose a physical follicle on an eligible face near the inferred root."""
    variation = rng.normal(size=locations.shape).clip(-2, 2) * spread
    _, k = scalp.tree.query(locations + variation)
    host = scalp.eligible[k]
    bary = rng.dirichlet([1.2] * 3, len(k))
    root = np.einsum("bi,bij->bj", bary, scalp.v[scalp.t[host]])
    return root, host, bary


def sample(curves, parameter):
    """Per-strand linear interpolation, extrapolating short tip extensions."""
    q = parameter * (curves.shape[1] - 1)
    lo = np.floor(q).astype(int).clip(0, curves.shape[1] - 2)
    i = np.arange(len(curves))[:, None]
    return curves[i, lo] + (q - lo)[..., None] * (curves[i, lo + 1] - curves[i, lo])


def scatter(curves, rng, amplitude, cycles):
    """Smooth bundle separation in a rotation-minimizing normal frame."""
    tangent = unit(np.gradient(curves, axis=1))
    normal = np.empty_like(tangent)
    normal[:, 0] = unit(np.cross(tangent[:, 0], rng.normal(size=(len(curves), 3))))
    for j in range(1, curves.shape[1]):
        halfway = unit(tangent[:, j - 1] + tangent[:, j])
        last = normal[:, j - 1]
        normal[:, j] = last - 2 * halfway * (halfway * last).sum(1, keepdims=True)
    t = np.linspace(0, 1, curves.shape[1])[None, :, None]
    frequency = rng.normal(1, 0.42, (len(curves), 1, 1)) * cycles
    phase = rng.uniform(0, 2 * np.pi, (len(curves), 1, 1))
    angle = phase + 2 * np.pi * frequency * t
    offset = normal * np.cos(angle) + np.cross(normal, tangent) * np.sin(angle)
    return offset * amplitude * (1 - np.exp(-8 * t))


def place_roots(p, root, normal, blend):
    t = np.linspace(0, 1, p.shape[1])[None, :, None]
    p = p + (root[:, None] - p[:, :1]) * np.exp(-t * blend)
    p[:, 0] = root
    departure = p[:, 1] - root
    desired = np.maximum(0.24, 0.34 * np.linalg.norm(departure, axis=1))
    correction = np.maximum(0, desired - (departure * normal).sum(1))
    p[:, 1:4] += (
        normal[:, None]
        * correction[:, None, None]
        * np.array([1, 0.65, 0.25])[None, :, None]
    )
    return p


def clearance_margin(probe, scalp, curves, normal, root):
    """Give a bundle some space for children before their exact segment tests."""
    ids = probe.query(scalp.v * 0.001, scalp.t, curves * 0.001)
    tri = scalp.v[scalp.t[ids.ravel()]]
    feet = triangle_feet(curves.reshape(-1, 3), tri)[0].reshape(curves.shape)
    n = scalp.normal[ids]
    delta = curves - feet
    signed = (delta * n).sum(2)
    margin = np.minimum(np.arange(curves.shape[1]) * 0.68, 1.9)
    lift = np.maximum(0, margin[None, :] - signed)
    # A nearest triangle can end at a crease or the rim of the neck.
    # Its tangent plane is not a collision surface beyond the local patch.
    # Fade out the heuristic there. The exact swept-radius tests still
    # reject penetrating guides, children and finished strands.
    distance = np.linalg.norm(delta, axis=2)
    lift *= np.clip((12.0 - distance) / 6.0, 0, 1)
    lift[:, 0] = 0
    moved = curves + gaussian_filter1d(n * lift[:, :, None], 0.85, axis=1)
    moved[:, 0] = root
    return place_roots(moved, root, normal, 6.0)


def part_axis(scalp, z, sections):
    """Break up the comb line within the measured part width."""
    axis = np.interp(z, *scalp.part.T)
    if sections and not getattr(scalp, "config", GroomConfig.classic()).cohesion:
        distance = z - scalp.part[0, 0]
        axis += 1.9 * np.sin(0.22 * distance) + 1.25 * np.sin(0.47 * distance)
    return axis


def undercoat(scalp, primary, rng, count, sections=False):
    """Integrate projected photograph tangents along the concealed scalp.

    In the part region, signed distance to the annotated part selects
    which side to comb toward. Stop short over the temples to avoid growing
    a second long fringe on the pinna. Arc shape under the visible layer
    is inferred, not a triangulation of individual hidden follicles.
    """
    h = rng.choice(len(scalp.prob), count, p=scalp.prob)
    r, h, b = attach(scalp, scalp.centers[h], rng, 0.0)
    x, y, z = r.T
    part = part_axis(scalp, z, sections)
    side = np.sign(x - part)
    cfg = scalp.config
    top = y < cfg.top_y
    temple = (y > cfg.temple_y) & (z < cfg.center_z)
    crown = top & (z < cfg.crown_z)
    p = primary[:, 4:-4].reshape(-1, 3)
    field = unit(np.gradient(primary[:, 4:-4], axis=1)).reshape(-1, 3)
    tree = cKDTree(p)
    length = rng.uniform(57, 108, count) * cfg.scale
    # Bound under-coat growth by the back and temple extents.
    length = np.minimum(
        length, np.maximum(12, cfg.back_stop_y - y + rng.uniform(-11, 8, count))
    )
    length[temple] = np.maximum(
        8, np.minimum(length, cfg.temple_stop_y - y + rng.normal(0, 5, count))
    )[temple]
    station = length[:, None] / (primary.shape[1] - 1)
    amplitude = rng.uniform(2.5, 6.5 if sections else 9, (count, 1))
    phase = rng.uniform(0, 2 * np.pi, (count, 1))
    points = [r]
    axis = scalp.normal[h]
    prior = np.stack(
        [side * top, np.where(top, 0.18, 1.0), np.where(temple, 0, 0.4)], axis=1
    )
    direction = unit(prior - axis * (prior * axis).sum(1, keepdims=True))
    for j in range(1, primary.shape[1]):
        t = j / (primary.shape[1] - 1)
        prev = points[-1]
        if j % 3 == 1:
            distance, idx = tree.query(prev, k=min(24, len(p)))
            weight = 1 / (distance + 4) ** 2
            # Avoid cross-part pulls from the opposing section.
            same = (p[idx, 0] - part[:, None]) * side[:, None] > 0
            weight *= np.where(crown[:, None] & ~same, 0.05, 1.0)
            flow = unit((field[idx] * weight[:, :, None]).sum(1))
        _, f = scalp.tree.query(prev)
        nearest = scalp.eligible[f]
        face = scalp.normal[nearest]
        center = scalp.centers[nearest]
        n = unit(0.6 * axis + 0.4 * face)
        reference = flow + 0.7 * prior
        reference[temple] = prior[temple]
        desired = unit(reference - (reference * n).sum(1, keepdims=True) * n)
        wave = np.sin(t * 9 + phase) * 0.44 * (1 - cfg.cohesion)
        direction = unit(0.83 * direction + 0.17 * desired)
        tangent = unit(direction + wave * np.cross(n, direction))
        base = prev + tangent * station
        goal = amplitude * (1 - np.exp(-t * 6))
        error = goal - ((base - center) * n).sum(1, keepdims=True)
        lift = np.clip(error * 0.4, -0.5 * station, 0.8 * station)
        point = base + n * lift
        axis = n
        points.append(point)
    curves = np.stack(points, axis=1)
    _, index = tree.query(curves[:, curves.shape[1] // 2])
    return curves, h, b, index // (primary.shape[1] - 8)


def part_extensions(scalp, primary, count, rng):
    """Fill the near-part band with roots that join the same side's observed locks.

    In tangential views the first visible station is often far from the real
    root. Fit the hidden run as an elevated arc, leaving the distal wave intact.
    """
    x, y, z = scalp.centers.T
    dx = x - np.interp(z, *scalp.part.T)
    width = scalp.part_width
    band = (y < scalp.config.tuft_y) & (z > scalp.part[0, 0]) & (z < scalp.part[-1, 0])
    weights = (
        scalp.prob
        * band
        * np.exp(-((dx / (1.65 * width)) ** 2))
        * (abs(dx) > 0.5 * width)
    )
    if not weights.sum():
        raise ValueError("No scalp support along part")
    h = rng.choice(len(x), count, p=weights / weights.sum())
    bary = rng.dirichlet([2, 2, 2], count)
    roots = np.einsum("bi,bij->bj", bary, scalp.v[scalp.t[h]])
    side = np.sign(dx[h])
    k = primary.shape[1]
    end = max(4, round((k - 1) * 10 / 51))
    samples = primary[:, round(end * 0.7)]
    direction = np.sign(samples[:, 0] - np.interp(samples[:, 2], *scalp.part.T))
    owner = np.empty(count, int)
    for sign in (-1, 1):
        ids = np.where(direction == sign)[0]
        rows = np.where(side == sign)[0]
        if not len(rows):
            continue
        if not len(ids):
            raise ValueError("Both sides of the part need observed strokes")
        delta = roots[rows, None, 2] - samples[ids, 2]
        score = delta**2 + 0.15 * (roots[rows, None, 1] - samples[ids, 1]) ** 2
        # Prefer continuing arcs to short marks that stop above the temple.
        fall = primary[ids, -1, 1] - primary[ids, 0, 1]
        score += (
            scalp.config.cohesion * np.maximum(0, 0.65 * np.median(fall) - fall) ** 2
        )
        owner[rows] = ids[np.argmin(score + rng.exponential(135, score.shape), axis=1)]
    path = primary[owner].copy()
    u = np.linspace(0, 1, end + 1)[None, :, None]
    to = path[:, end : end + 1]
    chord = np.linalg.norm(to - roots[:, None], axis=2, keepdims=True)
    start = roots[:, None]
    normal = scalp.normal[h, None]
    if scalp.config.legacy:
        first = start + 0.46 * chord * normal
    else:
        # A normal-only control handle balloons on long locks. Follow the
        # lateral tangent and bound lift in physical units instead.
        travel = to - start
        planar = unit(travel - normal * (travel * normal).sum(2, keepdims=True))
        first = (
            start
            + 0.35 * chord * planar
            + np.minimum(7 * scalp.config.scale, 0.2 * chord) * normal
        )
    tangent = unit(path[:, end + 1 : end + 2] - path[:, end - 1 : end])
    second = to - 0.36 * chord * tangent
    path[:, : end + 1] = (
        (1 - u) ** 3 * start
        + 3 * (1 - u) ** 2 * u * first
        + 3 * (1 - u) * u**2 * second
        + u**3 * to
    )
    path += scatter(
        path,
        rng,
        rng.uniform(1.2, 4, (count, 1, 1)),
        0.85 * (1 - scalp.config.cohesion),
    )
    path = np.array([resample(q, len(q)) for q in path])
    return path, h, bary, owner


def primary_curves(curves, roots, stations=None):
    """Keep one station count across a batch, including its longest lock."""
    paths = gaussian_filter1d(curves, 1.05, axis=1)
    long = np.ptp(curves[:, :, 1], axis=1) > 215
    if long.any():
        paths[long] = gaussian_filter1d(curves[long], 0.63, axis=1, mode="nearest")
        paths[long, -1] = curves[long, -1]
    lengths = np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(1)
    lengths += np.linalg.norm(paths[:, 0] - roots, axis=1)
    # Leave room below the 9 mm release limit for tip extension, curl and scatter.
    if stations is None:
        stations = max(52, 1 + int(np.ceil(lengths.max() / 5.5)))
    if stations > 52:
        # Include the seated root in arc length to avoid an oversized first edge.
        paths[:, 0] = roots
    primary = np.array([resample(q, stations) for q in paths])
    primary[:, 0] = roots
    return primary


def drape(scalp, primary, rng, count):
    """Connect area-sampled follicles to hanging locks on the same side.

    Follow the observed distal waves at several depths. The hidden segment
    leaves the scalp along its normal and joins the downward tangent.
    """
    cfg = scalp.config
    axis = np.array([cfg.center_x, 0, cfg.center_z])
    fall = primary[:, -1, 1] - primary[:, 0, 1]
    ids = np.flatnonzero(fall > 130 * cfg.scale)
    if not len(ids):
        raise ValueError("Drape needs observed hanging locks")
    weights = scalp.prob * np.clip(
        1 + (scalp.centers[:, 2] - cfg.center_z) / (40 * cfg.scale), 0.05, 2
    )
    hosts = rng.choice(len(weights), count, p=weights / weights.sum())
    roots, h, bary = attach(scalp, scalp.centers[hosts], rng, 0.0)
    n = primary.shape[1]
    level = np.maximum(roots[:, 1] + 60 * cfg.scale, cfg.side_y + 65 * cfg.scale)
    mid = np.argmin(abs(primary[ids, :, 1] - np.median(level)), axis=1)
    target = primary[ids, mid] - axis
    target[:, 1] = 0
    direction = roots - axis
    direction[:, 1] = 0
    side = roots[:, 0] - part_axis(scalp, roots[:, 2], True)
    cost = 1 - unit(direction) @ unit(target).T
    cost += 2 * (side[:, None] * target[:, 0] < 0)
    owner = ids[np.argmin(cost + rng.exponential(0.14, cost.shape), axis=1)]
    locks = primary[owner]
    if cfg.cohesion:
        # Enter a real hanging trajectory at the station nearest the root.
        # Preserve every downstream turn, including phase at the distal hook.
        dist = np.linalg.norm(locks[:, : n // 2] - roots[:, None], axis=2)
        start = dist.argmin(1)[:, None] / (n - 1)
        u = np.linspace(0, 1, n)[None, :]
        paths = sample(
            locks, start + (1 - start) * u * rng.uniform(0.97, 1.01, (count, 1))
        )
        paths += scatter(paths, rng, rng.uniform(1, 7, (count, 1, 1)) * cfg.scale, 0)
        paths = place_roots(paths, roots, scalp.normal[h], 7)
        return np.array([resample(q, n) for q in paths]), h, bary, owner
    join = np.argmin(abs(locks[:, :, 1] - level[:, None]), axis=1).clip(2, n - 4)
    t = np.linspace(0, 1, n)[None, :]
    start = join[:, None] / (n - 1)
    end = np.maximum(start + 0.02, rng.uniform(0.88, 1.025, (count, 1)))
    tail = sample(locks, start + (end - start) * t)
    # Compress the volume around the growth axis to fill behind the outer layer.
    depth = rng.uniform(0.60, 1.01, (count, 1, 1))
    tail += (axis - tail) * (1 - depth) * [1, 0, 1]
    tail += rng.normal(0, 5 * cfg.scale, (count, 1, 3))
    a, b = roots[:, None], tail[:, :1]
    span = np.linalg.norm(b - a, axis=2, keepdims=True)
    c = a + scalp.normal[h, None] * np.minimum(0.58 * span, 65 * cfg.scale)
    tangent = unit(tail[:, 3:4] - b + [0, 8 * cfg.scale, 0])
    e = b - tangent * np.minimum(0.26 * span, 40 * cfg.scale)
    u = t[:, ::2, None]
    bridge = (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * c
    bridge += 3 * (1 - u) * u**2 * e + u**3 * b
    path = np.concatenate([bridge[:, :-1], tail], axis=1)
    paths = np.array([resample(q, n) for q in path])
    return paths, h, bary, owner


def follow_flow(volume, paths, strength):
    """Integrate oriented tangent residuals locally, anchored to the lifted stroke."""
    if not strength:
        return paths
    delta = np.diff(paths, axis=1)
    mid = (paths[:, 1:] + paths[:, :-1]) * 0.5
    residual = volume.flow(mid, unit(delta))
    # Smooth the integrated correction over a short arc, removing low-frequency
    # drift so an uncertain deep layer cannot drag the entire tail sideways.
    drift = np.zeros_like(paths)
    drift[:, 1:] = np.cumsum(
        residual * np.linalg.norm(delta, axis=2, keepdims=True), axis=1
    )
    drift -= gaussian_filter1d(
        drift, max(2, paths.shape[1] * 0.06), axis=1, mode="nearest"
    )
    drift = gaussian_filter1d(drift, 0.85, axis=1)
    drift[:, :2] = 0
    drift /= np.maximum(1, np.linalg.norm(drift, axis=2, keepdims=True) / 4)
    return paths + strength * drift


def covered(scalp, primary, rng, count):
    """Roots by area under the locks, each following a nearby arc downstream."""
    cfg = scalp.config
    t = np.linspace(0, 1, primary.shape[1])[None, :]
    h = rng.choice(len(scalp.prob), count, p=scalp.prob)
    r, h, b = attach(scalp, scalp.centers[h], rng, 0.0)
    cut = primary.shape[1] * 2 // 3
    tree = cKDTree(primary[:, :cut].reshape(-1, 3))
    _, near = tree.query(r, k=10)
    chosen = near[np.arange(count), rng.integers(0, 10, count)]
    guide, index = np.divmod(chosen, cut)
    start = index[:, None] / (primary.shape[1] - 1)
    u = start + (1 - start) * t * rng.uniform(
        0.93 if cfg.cohesion else 0.68, 1.02, (count, 1)
    )
    q = sample(primary[guide], u)
    q += scatter(q, rng, rng.uniform(0.4, 4, (count, 1, 1)), 1.25 * (1 - cfg.cohesion))
    q = place_roots(q, r, scalp.normal[h], 3.5)
    return q, r, h, b, guide


def settle_locks(scalp, probe, p, root, host, bary, owners, profile=None):
    """Follow the local field, then clear the host."""
    cfg = scalp.config
    if cfg.flow_strength and scalp.volume.orientation is not None:
        for start in range(0, len(p), 1024):
            sl = slice(start, start + 1024)
            p[sl] = follow_flow(scalp.volume, p[sl], cfg.flow_strength)
    if not profile or "shoulder_y_mm" not in profile:
        from .drape import shoulder_level, shoulder_route

        level = shoulder_level(scalp)
        if level is not None:
            shoulder_route(scalp.scene, scalp.v, p, level, 7 * cfg.scale)
    if profile:
        from .drape import conform

        conform(scalp, p, profile)
    p = clearance_margin(probe, scalp, p, scalp.normal[host], root)
    return p, host, bary, owners


def bundles(scalp, fit, probe, rng, count, sections=False, profile=None):
    """Outer photographic guides and shorter inferred fibers under them."""
    if getattr(scalp, "measured", False):
        from .supply import supply

        # Roots by area keep unphotographed scalp covered under the locks.
        inner = round(count * 0.15)
        primary = primary_curves(fit["curves"], scalp.centers[fit["host"]])
        q, r, h, b, guide = covered(scalp, primary, rng, inner)
        p, root, host, bary, owners = supply(
            scalp,
            probe,
            primary,
            fit["host"],
            fit["width"],
            rng,
            count - inner,
            (q, inner / count),
        )
        return settle_locks(
            scalp,
            probe,
            np.concatenate([p, q]),
            np.concatenate([root, r]),
            np.r_[host, h],
            np.concatenate([bary, b]),
            np.r_[owners, guide],
            profile,
        )
    part_count = round(count * scalp.config.part_fraction)
    if part_count:
        # An isolated patch or side shave may have no supported crown.
        x, y, z = scalp.centers[scalp.eligible].T
        offset = abs(x - np.interp(z, *scalp.part.T))
        near = (
            (y < scalp.config.tuft_y) & (z > scalp.part[0, 0]) & (z < scalp.part[-1, 0])
        )
        side = fit["curves"][:, 5, 0] - np.interp(fit["curves"][:, 5, 2], *scalp.part.T)
        if (
            not (
                near
                & (offset > 0.5 * scalp.part_width)
                & (offset < 8 * scalp.part_width)
            ).any()
            or not side.min() < 0 < side.max()
        ):
            part_count = 0
    count -= part_count
    hanging = round(count * scalp.config.drape_fraction)
    if (
        hanging
        and (fit["curves"][:, -1, 1] - fit["curves"][:, 0, 1]).max()
        <= 130 * scalp.config.scale
    ):
        hanging = 0
    count -= hanging
    outer = round(count * (0.54 if sections else 0.45))
    inner = round(count * 0.15)
    primary = primary_curves(fit["curves"], scalp.centers[fit["host"]])
    cfg = scalp.config
    weight = fit["width"] ** 1.35
    idx = rng.choice(len(primary), outer, p=weight / weight.sum())
    width = fit["width"][idx, None, None]
    t = np.linspace(0, 1, primary.shape[1])[None, :]
    low, high = (0.955, 1.012) if cfg.cohesion else (0.89 if sections else 0.81, 1.05)
    p = sample(primary[idx], t * rng.uniform(low, high, (outer, 1)))
    root, host, bary = attach(scalp, p[:, 0], rng, 1.65 * width[:, 0])
    if cfg.cohesion:
        # A parallel offset in the transported normal plane retains wave phase.
        p += scatter(p, rng, width * rng.uniform(0.35, 2.05, (outer, 1, 1)), 0)
        p += scatter(p, rng, width * (1 - cfg.cohesion), 1.25)
    elif sections:
        # Each observed lock carries a few shared sub-sections. Keep much of
        # the low-frequency wave coherent across adjacent follicles.
        section = idx * 3 + rng.integers(0, 3, outer)
        centers = primary.repeat(3, axis=0)
        center_width = fit["width"].repeat(3)[:, None, None]
        shift = scatter(
            centers,
            rng,
            center_width * rng.uniform(0.55, 1.85, (len(centers), 1, 1)),
            0.65,
        )
        shift += scatter(
            centers,
            rng,
            center_width * rng.uniform(0.45, 1.45, (len(centers), 1, 1)),
            1.78,
        )
        p += shift[section]
        p += scatter(p, rng, width * rng.uniform(0.22, 0.94, (outer, 1, 1)), 0.33)
        p += scatter(p, rng, width * rng.uniform(0.13, 0.42, (outer, 1, 1)), 2.45)
    else:
        p += scatter(p, rng, width * rng.uniform(0.45, 2.5, (outer, 1, 1)), 0.18)
        p += scatter(p, rng, width * rng.uniform(0.12, 1.0, (outer, 1, 1)), 1.75)
    p = place_roots(p, root, scalp.normal[host], 4.0)
    # Sample the concealed undercoat by area and graded root occupancy.
    # Follow the nearest fitted downstream arc (not necessarily its own follicle).
    q, r, h, b, guide = covered(scalp, primary, rng, inner)
    p = np.concatenate([p, q])
    root = np.concatenate([root, r])
    host = np.concatenate([host, h])
    bary = np.concatenate([bary, b])
    coat, h, b, other = undercoat(scalp, primary, rng, count - outer - inner, sections)
    p = np.concatenate([p, coat])
    host = np.concatenate([host, h])
    bary = np.concatenate([bary, b])
    root = np.concatenate([root, coat[:, 0]])
    owners = np.r_[idx, guide, other]
    if hanging:
        locks, faces, weights, source = drape(scalp, primary, rng, hanging)
        p = np.concatenate([p, locks])
        host = np.r_[host, faces]
        bary = np.concatenate([bary, weights])
        root = np.concatenate([root, locks[:, 0]])
        owners = np.r_[owners, source]
    if part_count:
        locks, faces, weights, source = part_extensions(scalp, primary, part_count, rng)
        p = np.concatenate([p, locks])
        host = np.r_[host, faces]
        bary = np.concatenate([bary, weights])
        root = np.concatenate([root, locks[:, 0]])
        owners = np.r_[owners, source]
    return settle_locks(scalp, probe, p, root, host, bary, owners, profile)


def children(scalp, p, rng, copies, sections=False):
    owner = np.repeat(np.arange(len(p)), copies)
    n = len(owner)
    t = np.linspace(0, 1, p.shape[1])[None, :]
    root, host, bary = attach(scalp, p[owner, 0], rng, 2.3)
    cfg = getattr(scalp, "config", GroomConfig.classic())
    if cfg.cohesion:
        # Children inherit the field-corrected parent, without re-estimating
        # noisy wave phase independently at every neighboring follicle.
        result = np.empty((n, p.shape[1], 3), dtype="f4")
        for start in range(0, n, 2048):
            sl = slice(start, start + 2048)
            m = len(owner[sl])
            extent = 1 + rng.uniform(-0.065, 0.025, (m, 1)) * (1 - 0.76 * cfg.cohesion)
            strand = sample(p[owner[sl]], t * extent)
            spread = rng.uniform(0.35, 1.8, (m, 1, 1))
            strand += scatter(strand, rng, spread, 0) * (
                1 - cfg.tip_taper * t[..., None]
            )
            strand += scatter(strand, rng, spread * (1 - cfg.cohesion), 1.6)
            result[sl] = place_roots(strand, root[sl], scalp.normal[host[sl]], 7)
        return result, host, bary, owner
    # Taper sub-clumps towards textured ends. A small fraction leaves the clump.
    loose = rng.random((n, 1, 1)) < (0.028 if sections else 0.14)
    scale = rng.uniform(0.3, 1.58 if sections else 2.1, (n, 1, 1)) * (1 + loose * 2.2)
    extent = (0.919, 1.032) if sections else (0.87, 1.06)
    strand = sample(p[owner], t * rng.uniform(*extent, (n, 1)))
    taper = 0.63 if sections else 0.45
    strand += scatter(strand, rng, scale, 0.28) * (1 - taper * t[..., None])
    strand += scatter(strand, rng, scale * (0.28 if sections else 0.42), 2.1)
    strand += scatter(strand, rng, scale * (0.075 if sections else 0.15), 5.6)
    strand = place_roots(strand, root, scalp.normal[host], 5.0)
    return strand, host, bary, owner


def photograph_support(capture, scalp, curves, views, vote=False):
    """Reject lock candidates with a sustained run in clear skin or backdrop.

    Perform the visibility test against the entire calibrated head. A modest
    dilation accommodates the slight view-dependent changes in the capture.
    With `vote` a station counts only where a quarter of the cameras that see
    it agree, so one inconsistent photograph cannot remove a measured lock.
    """
    import cv2

    from .hair_volume import observable, project

    stations = curves[:, ::2].astype("f4")
    worst = np.zeros(len(curves))
    against, seen = np.zeros((2, *stations.shape[:2]))

    def longest(missing):
        run = np.zeros(len(curves))
        for station in missing.T:
            run = (run + 1) * station
            np.maximum(worst, run, out=worst)

    for i in views:
        W, K = capture.W[i], capture.K[i]
        frame = capture.frames[i]
        _, hair, _ = capture.observation(i)
        allowed = cv2.dilate(hair, np.ones((11, 11), "u1"))
        # Measured locks may hang behind a body the photographs leave out.
        zbuffer = scalp.zbuffer(W, K, frame.shape[:2], *([hair] if vote else []))
        uv, d = project(stations, W, K)
        u, v = uv.astype("i4").transpose(2, 0, 1)
        visible = (u >= 0) & (u < frame.shape[1]) & (v >= 0) & (v < frame.shape[0])
        u = u.clip(0, frame.shape[1] - 1)
        v = v.clip(0, frame.shape[0] - 1)
        visible &= observable(capture, W, stations)
        visible &= d < zbuffer[v, u]
        missing = (allowed[v, u] < 0.28) & visible
        if vote:
            seen += visible
            against += missing
        else:
            longest(missing)
    if vote:
        longest((seen >= 2) & (against > 0.25 * seen))
    return worst


def strand_shape(points):
    """Return segment lengths in mm and the per-strand rejection mask."""
    segments = np.diff(points, axis=1)
    lengths = np.linalg.norm(segments, axis=2)
    axes = unit(segments)
    turn = (axes[:, 1:] * axes[:, :-1]).sum(2)
    bad = (lengths.min(1) < 0.035) | (lengths.max(1) > 9) | (turn.min(1) < -0.15)
    return lengths, bad


def export(
    path,
    scalp,
    probe,
    p,
    host,
    bary,
    owner,
    rng,
    poses,
    capture,
    views,
    wisp,
    sections=False,
):
    taper = np.linspace(0, 1, p.shape[1])
    radii = rng.uniform(0.034, 0.052, (len(p), 1)) * (1 - 0.9 * taper[None, :] ** 4)
    # Test the exact exported float32 representation, including root attachment.
    p = p.astype("f4")
    radii = radii.astype("f4")
    radii[wisp] *= 0.72
    reports = {}
    bind = np.column_stack([bary[:, 1:], np.zeros(len(p))])
    rest = scalp.v * 0.001
    failures = np.zeros(len(p), bool)
    for name, v in poses.items():
        moved = (
            p * 0.001
            if name == "neutral"
            else transport(p * 0.001, host, bind, rest, v, scalp.t)
        )
        bad, stats = check(probe, moved, radii * 0.001, host, v, scalp.t)
        reports[name] = stats
        failures |= bad.any(1)
    lengths, shape_bad = strand_shape(p)
    runs = photograph_support(
        capture, scalp, p, views, vote=getattr(scalp, "measured", False)
    )
    # Leave a fine, irregular seam on the photographed part. Suppress only
    # fibers lying across it, without moving roots after attachment.
    x, y, z = p.transpose(2, 0, 1)
    offset = x - part_axis(scalp, z, sections)
    in_part = (
        (y < scalp.config.seam_y) & (z > scalp.part[0, 0] + 8) & (z < scalp.part[-1, 0])
    )
    extent = np.where(
        in_part
        & (np.abs(offset) < (min(0.87, scalp.part_width * 0.45) if sections else 1.55)),
        lengths.mean(1)[:, None],
        0,
    ).sum(1)
    # Fine annotated flyaways are semi-transparent in the photographs.
    # The dark-hair mask alone can miss these over lit forehead skin.
    wrong = (runs >= np.where(wisp, 15, 4)) | (
        (extent > 3.8) & (rng.random(len(p)) < (0.29 if sections else 0.83))
    )
    valid = ~(failures | shape_bad | wrong)
    if not valid.any():
        raise ValueError(f"No valid fibers: {reports}")
    # Linear reflectance, shared across views. No photo lighting baked in.
    base = np.array(
        [0.014, 0.011, 0.010] if scalp.config.legacy else scalp.config.color
    )
    colors = base * rng.lognormal(0, 0.24, (len(p), 1))
    count = int(valid.sum())
    np.savez(
        path,
        points=p[valid].reshape(-1, 3),
        radii=radii[valid].ravel(),
        offsets=np.arange(count + 1, dtype="i4") * p.shape[1],
        colors=colors[valid].astype("f4"),
        host=host[valid],
        bary=bary[valid],
        root_uv=np.einsum("bi,bij->bj", bary[valid], scalp.uv[host[valid]]),
        udim=scalp.udim[host[valid]],
        parent=owner[valid],
        wisp=wisp[valid],
    )
    stats = {
        "candidates": len(p),
        "contacts": reports,
        "shape_rejected": int(shape_bad.sum()),
        "photo_rejected": int(wrong.sum()),
        "retained": count,
        "length_mm": np.percentile(lengths[valid].sum(1), [0, 5, 50, 95, 100]).tolist(),
    }
    print(path.name, stats, flush=True)
    return valid, stats


def verify(path, scalp, probe, poses):
    with np.load(path) as data:
        return verify_arrays(data, scalp, probe, poses)


def verify_arrays(data, scalp, probe, poses):
    """Run the same full checks on the same physical samples for each host."""
    host, bary = data["host"], data["bary"]
    p = data["points"].reshape(len(host), -1, 3) * 0.001
    radius = data["radii"].reshape(p.shape[:2]) * 0.001
    bind = np.column_stack([bary[:, 1:], np.zeros(len(p))])
    report = {}
    for name, v in poses.items():
        moved = (
            p
            if name == "neutral"
            else transport(p, host, bind, scalp.v * 0.001, v, scalp.t)
        )
        bad, stats = check(probe, moved, radius, host, v, scalp.t)
        report[name] = stats
        if bad.any():
            raise ValueError(f"Exported fibers intersect {name}: {stats}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("surface", "volume", "annotations", "fit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bundles", type=int, default=2100)
    parser.add_argument("--copies", type=int, default=32)
    parser.add_argument(
        "--sections",
        action="store_true",
        help="Grow larger coherent locks with a staggered part",
    )
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument(
        "--initial", type=Path, help="3D stroke seeds for translucent details"
    )
    parser.add_argument("--pose", type=Path, action="append", default=[])
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    scalp = Scalp(
        np.load(args.surface),
        Volume(**dict(np.load(args.volume))),
        json.loads(args.annotations.read_text())["cap"],
    )
    probe = Probe(out / "cache")
    poses = {"neutral": scalp.v * 0.001}
    for path in args.pose:
        v = np.load(path)["vertices"] * 0.001
        if path.stem in poses or v.shape != scalp.v.shape or not np.isfinite(v).all():
            raise ValueError("Duplicate or invalid pose")
        poses[path.stem] = v
    capture = Capture(args.capture)
    annotations = json.loads(args.annotations.read_text())
    validate_views(
        len(capture.frames), annotations["train"], annotations["hold"], annotations
    )
    views = annotations["prune"]
    rng = np.random.default_rng(47)
    q, h, b, i = bundles(
        scalp, np.load(args.fit), probe, rng, args.bundles, args.sections
    )
    wisp = np.zeros(len(q), bool)
    if args.initial:
        strokes = annotations.get("wisps", [])
        if strokes:
            # Keep measured stroke geometry dominant where alpha observations are weak.
            total = len(np.load(args.initial)["curves"])
            if any(type(i) is not int or not 0 <= i < total for i in strokes):
                raise ValueError("Wisp index outside flattened traces")
            ids = np.repeat(strokes, 4)
            p0 = np.load(args.initial)["curves"][ids]
            p1 = np.load(args.fit)["curves"][ids]
            p = np.array([resample(a, q.shape[1]) for a in 0.78 * p0 + 0.22 * p1])
            root, hh, bb = attach(scalp, p[:, 0], rng, 1.2)
            p += scatter(p, rng, rng.uniform(0.2, 1.1, (len(p), 1, 1)), 0.5)
            p = clearance_margin(probe, scalp, p, scalp.normal[hh], root)
            q, h, b, i = (
                np.concatenate([q, p]),
                np.r_[h, hh],
                np.concatenate([b, bb]),
                np.r_[i, ids],
            )
            wisp = np.r_[wisp, np.ones(len(p), bool)]
    valid, guides = export(
        out / "guides.npz",
        scalp,
        probe,
        q,
        h,
        b,
        i,
        rng,
        poses,
        capture,
        views,
        wisp,
        args.sections,
    )
    p, h, b, i = children(scalp, q[valid], rng, args.copies, args.sections)
    _, groom = export(
        out / "groom.npz",
        scalp,
        probe,
        p,
        h,
        b,
        i,
        rng,
        poses,
        capture,
        views,
        wisp[valid][i],
        args.sections,
    )
    receipt = {"guides": guides, "groom": groom}
    for group in ("guides", "groom"):
        receipt[group]["final"] = verify(out / f"{group}.npz", scalp, probe, poses)
    (out / "clearance.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
