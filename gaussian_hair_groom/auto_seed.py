"""Infer a scalp boundary, part and connected guide candidates from optical mass."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .config import domain
from .hair_fit import resample
from .strand_binding import unit


def boundary(mesh, volume):
    vertices, _ = domain(mesh)
    v = mesh["vertices"][vertices]
    if len(v) < 6:
        raise ValueError("Too few scalp samples")
    v = v[:: max(1, len(v) // 18000)]
    low, high = v.min(0), v.max(0)
    scale = max(high[0] - low[0], 1)
    center = 0.5 * (low + high)
    n = unit(v - [center[0], high[1], center[2]])
    samples = (
        v[:, None, :]
        + n[:, None, :] * np.linspace(0.02, 0.28, 10)[None, :, None] * scale
    )
    strength = (
        volume.lookup(volume.density, samples) * volume.lookup(volume.support, samples)
    ).sum(1)
    if not (strength > 0).any():
        raise ValueError("No hair support on the scalp")
    keep = strength >= np.quantile(strength[strength > 0], 0.12)
    z = np.linspace(low[2], high[2], 12)
    levels = []
    for depth in z:
        near = abs(v[:, 2] - depth) < 0.09 * (high[2] - low[2])
        use = near & keep
        levels.append(
            np.percentile(v[use if use.any() else near, 1], 96)
            if near.any()
            else high[1]
        )
    # Trace a low-mass channel between divergent tangent fields. The
    # tensors use signless axes, so a change of eigenvector sign is harmless.
    xs = center[0] + np.linspace(-0.24, 0.24, 31) * scale
    part = []
    previous = center[0]
    for depth in z[1:9]:
        loc = (abs(v[:, 2] - depth) < 0.1 * scale) & (v[:, 1] < center[1])
        if not loc.any():
            continue
        q = v[loc]
        index = cKDTree(q[:, [0, 2]]).query(
            np.column_stack([xs, np.full(len(xs), depth)])
        )[1]
        pos = q[index].copy()
        pos[:, 1] -= 0.075 * scale
        mass = strength[loc][index]
        cost = mass / (mass.max() + 1e-9)
        if volume.orientation is not None:
            coords = np.array(
                [volume.lookup(field, pos) for field in volume.orientation]
            ).T
            jump = np.linalg.norm(np.gradient(unit(coords), axis=0), axis=1)
            cost -= 0.7 * jump
        previous = xs[
            np.argmin(
                cost + 6 * abs(xs - previous) / scale + 2 * abs(xs - center[0]) / scale
            )
        ]
        part.append([depth, previous])
    if len(part) < 2:
        part = [[low[2], center[0]], [high[2], center[0]]]
    part = np.asarray(part)
    part[:, 1] = gaussian_filter1d(part[:, 1], 1.25)
    # Extend the frontal line to the mask and avoid a kink at the whorl.
    if part[0, 0] > low[2]:
        part = np.vstack([[low[2], part[0, 1]], part])
    return {
        "height_by_z": np.column_stack([z, gaussian_filter1d(levels, 0.65)]).tolist(),
        "part_x_by_z": np.asarray(part).tolist(),
        "width": max(0.6, scale * 0.012),
    }


def weighted_cloud(volume, splats):
    xyz = splats["x"]
    support = volume.lookup(volume.support, xyz)
    weights = volume.lookup(volume.density, xyz) * support * splats["opacity"]
    valid = weights > 0
    if valid.sum() < 24:
        raise ValueError("Insufficient occupied splats for tracing")
    valid &= weights >= np.quantile(weights[valid], 0.1)
    return xyz[valid], np.sqrt(weights[valid])


def streamlines(volume, cloud, weights, count, seed=42):
    """Integrate up and down from shaft samples, correcting drift into supported ridges."""
    if type(count) is not int or not 1 <= count <= 4096:
        raise ValueError("Invalid guide count")
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(cloud[:, 1], [0.5, 99.7])
    step = max(1.0, (hi - lo) / 82)
    start = cloud[
        (cloud[:, 1] > lo + 0.35 * (hi - lo)) & (cloud[:, 1] < lo + 0.62 * (hi - lo))
    ]
    if not len(start) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Missing shaft support")
    tree = cKDTree(cloud)
    # Farthest point sampling spreads traces around the whole circumference.
    center = start[rng.integers(len(start))]
    anchors = []
    distance = np.full(len(start), np.inf)
    for _ in range(count):
        anchors.append(center)
        distance = np.minimum(
            distance, ((start[:, [0, 2]] - center[[0, 2]]) ** 2).sum(1)
        )
        center = start[distance.argmax()]
    halves = []
    for sign in [-1, 1]:
        p = np.array(anchors, dtype=float)
        axis = np.broadcast_to([0.0, sign, 0.0], p.shape).copy()
        trace = []
        for _ in range(84):
            if volume.orientation is not None:
                axis = unit(axis + volume.flow(p, axis))
            axis[:, 1] = sign * np.maximum(sign * axis[:, 1], 0.58)
            pred = p + unit(axis) * step
            dist, idx = tree.query(pred, k=min(len(cloud), 16))
            evidence = weights[idx] * np.exp(-0.5 * (dist / (1.5 * step)) ** 2)
            mean = (cloud[idx] * evidence[:, :, None]).sum(1) / np.maximum(
                evidence.sum(1)[:, None], 1e-16
            )
            drift = mean - pred
            drift[:, 1] = 0
            shift = unit(axis) * step + 0.52 * drift
            valid = (
                (dist[:, 0] < step * 3.7)
                & (pred[:, 1] >= lo - step)
                & (pred[:, 1] <= hi + step)
            )
            p = np.where(valid[:, None], p + shift, p)
            axis = unit(0.55 * axis + 0.45 * unit(shift))
            trace.append((p.copy(), valid))
        halves.append(trace)
    for i, anchor in enumerate(anchors):
        paths = []
        for half in halves:
            path = []
            for p, valid in half:
                if not valid[i]:
                    break
                path.append(p[i])
            paths.append(path)
        line = paths[0][::-1] + [anchor] + paths[1]
        if len(line) >= 16:
            yield np.array(line)


def connect(scalp, paths):
    """Backtrack each rootward tangent onto the eligible scalp and join to the trace."""
    curves, hosts = [], []
    for path in paths:
        p = gaussian_filter1d(path, 1.15, axis=0, mode="nearest")
        q = p[: max(3, len(p) // 3)]
        tangent = unit(np.gradient(q, axis=0))
        distance, idx = scalp.tree.query(q - tangent * 4)
        i = np.argmin(distance + np.arange(len(q)) * 0.48)
        face = scalp.eligible[idx[i]]
        root = scalp.centers[face]
        delta = p[i] - root
        reach = np.linalg.norm(delta)
        if (scalp.normal[face] @ delta) < -3:
            continue
        t = np.linspace(0, 1, 10, endpoint=False)[:, None]
        stub = (
            root
            + delta * t * t * (3 - 2 * t)
            + min(1.1 * reach, 42)
            * t
            * (1 - t)
            * ((1 - t) * scalp.normal[face] - t * tangent[i])
        )
        curves.append(resample(np.vstack([stub, p[i:]]), 36))
        hosts.append(face)
    if len(curves) < 2:
        raise ValueError("Not enough attached streamlines")
    return np.array(curves), np.array(hosts)


def seed(scalp, volume, splats, count):
    cloud, weight = weighted_cloud(volume, splats)
    paths = list(streamlines(volume, cloud, weight, count))
    curves, host = connect(scalp, paths)
    gray = np.full(len(curves), 0.4)
    if "rgb" in splats:
        idx = cKDTree(splats["x"]).query(curves[:, ::3])[1]
        gray = np.median(splats["rgb"][idx].mean(2), 1).clip(0.08, 0.8)
    return {
        "curves": curves,
        "host": host,
        "gray": gray,
        "width": np.full(len(curves), 3.7 * scalp.config.scale),
        "confidence": np.ones(len(curves)),
        "view": np.full(len(curves), -1),
    }


def combine(automatic, manual):
    # Old recipes address lifted strokes by ordinal. Preserve that prefix.
    return {k: np.concatenate((manual[k], values)) for k, values in automatic.items()}


def local_bounds(inferred, authored):
    from .config import hairline

    result = dict(inferred)
    if not authored:
        return result
    if set(authored) - set(inferred):
        raise ValueError("Unknown boundary field")
    # Validate the incoming control order before merging intervals.
    hairline(np.array([[0, 0, 0], [1, 1, 1]]), result | authored)
    for key in ("height_by_z", "part_x_by_z"):
        if key in authored:
            knots = np.asarray(authored[key])
            base = np.asarray(inferred[key])
            result[key] = np.vstack(
                (base[base[:, 0] < knots[0, 0]], knots, base[base[:, 0] > knots[-1, 0]])
            ).tolist()
    if "width" in authored:
        result["width"] = authored["width"]
    return result


def defaults(mesh, volume, style, source):
    if style.get("preset") == "classic":
        return style
    v = mesh["vertices"][domain(mesh)[0]]
    scale = np.ptp(v[:, 0]) / 146
    active = np.flatnonzero((volume.density * volume.support).max(axis=(0, 2)) > 0.001)
    hanging = (
        len(active) > 0
        and volume.origin[1] + active[-1] * volume.step > v[:, 1].max() + 95 * scale
    )
    options = {
        "cohesion": 0.86,
        "flow_strength": 0.78,
        "edge_thinning": 0.34,
        "pigment_variation": 0.46,
        "tip_taper": 0.5,
        "part_fraction": 0.105,
        "split_probability": 0.018,
        "split_start": 0.88,
        "support_depth_mm": float(np.clip(110 * scale, 10, 245)),
        "drape_fraction": 0.22 if hanging else 0,
    }
    if source.exists() and "color" not in style:
        with np.load(source) as field:
            if "rgb" in field:
                # Fit a dark diffuse anchor from robust RGB, suppressing specular tails.
                x = field["x"]
                valid = volume.lookup(volume.support, x) > 0.2
                if "dark_ridge" in field:
                    valid &= ~field["dark_ridge"]
                rgb = field["rgb"][valid]
                if len(rgb):
                    options["color"] = (
                        0.24 * np.median(rgb, axis=0).clip(0.02, 1) ** 1.52
                    ).tolist()
    options.update(style)
    if "color" in options and "root_color" not in options:
        options["root_color"] = (np.asarray(options["color"]) * 0.23).tolist()
    return options
