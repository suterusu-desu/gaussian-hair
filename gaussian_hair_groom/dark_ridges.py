"""Restore unkeyed dark ridges that continue optically supported 3D locks."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .config import domain


def ridge_rows(field):
    selected = np.asarray(field["dark_ridge"])
    if selected.dtype != np.bool_ or selected.shape != (len(field["x"]),):
        raise ValueError("Expected one binary ridge flag per splat")
    return selected


def keyed(splats, field=None):
    """Isolate the primary fit from random reseeding and changes of grid extent."""
    if "dark_ridge" not in splats:
        return splats, field
    keep = ~ridge_rows(splats)
    base = {
        k: v if k == "train" else v[keep]
        for k, v in splats.items()
        if k != "dark_ridge"
    }
    if field is None:
        return base, None
    index = field["index"]
    selected = keep[index]
    primary = {k: v[selected] for k, v in field.items()}
    primary["index"] = (np.cumsum(keep) - 1)[index[selected]]
    return base, primary


def siblings(points, owner):
    """Pairs in a guide family, sorted by path similarity. Keep one of each pair."""
    length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(1)
    order = np.lexsort((length, owner))
    _, first, counts = np.unique(owner[order], return_index=True, return_counts=True)
    within = np.arange(len(points)) - np.repeat(first, counts)
    pos = np.flatnonzero(within % 2)
    a, b = order[pos], order[pos - 1]
    diff = points[a] - points[b]
    return a[np.argsort(np.sum(diff * diff, axis=(1, 2)), kind="stable")]


def rod_slots(routes, ranked, count, stations, seed):
    """Read the original short-hair allocation and its swept replacements."""
    ids = routes["ridge_rods"]
    restored = routes["ridge_replaced"]
    if (
        ids.dtype.kind not in "iu"
        or ids.shape != (count,)
        or len(np.unique(ids)) != count
        or not np.isin(ids, ranked).all()
        or restored.dtype != bool
        or restored.shape != ids.shape
        or not restored.any()
        or routes["ridge_stations"].item() != stations
        or seed != 712
    ):
        raise ValueError("Rebuild ridge routes with matching rod controls")
    return ids, restored


def insert_routes(scalp, probe, extra, start, routes, rods):
    """Spend a redundant trial on each new family without changing the route budget."""
    from .hair_fit import resample
    from .hair_groom import strand_shape
    from .rod_geometry import ranked_guides, respace
    from .strand_binding import triangle_feet
    from .strand_clearance import check

    if not len(extra["host"]):
        return
    points, host, bary, owner = (
        routes[k] for k in ("points", "host", "bary", "parent")
    )
    count = points.shape[1]
    seats = extra["host"]
    q = np.array([resample(row, count) for row in extra["curves"]], dtype=points.dtype)
    feet, weights = triangle_feet(q[:, 0], scalp.v[scalp.t[seats]])
    q[:, 0] = feet
    # The storage type of the routes is float32. Test that representation too.
    saved = q.astype("f4")
    radii = np.full(saved.shape[:2], 0.000055)
    bad, _ = check(probe, saved * 0.001, radii, seats, scalp.v * 0.001, scalp.t)
    good = np.flatnonzero(~bad.any(1) & ~strand_shape(saved)[1])
    if not len(good):
        return
    # A new parent changes the RNG order after sorting by family. Reserve
    # the original short-hair rods first, then replace only redundant pairs
    # *inside* that allocation. Long styles use a separate curtain budget.
    budget = rods.get("count", 6200)
    ranked, typical = ranked_guides(routes, scalp, budget, 712)
    width = np.ptp(scalp.centers[scalp.eligible, 0])
    if typical <= 1.45 * width:
        stations = rods.get("stations", 56)
        compact = respace(saved[good].astype(float), stations)
        bad, _ = check(
            probe,
            compact * 0.001,
            np.full(compact.shape[:2], 0.000055),
            seats[good],
            scalp.v * 0.001,
            scalp.t,
        )
        good = good[
            ~bad.any(1)
            & ~strand_shape(compact)[1]
            & np.isin(seats[good], scalp.eligible)
        ]
        primary = ranked[:budget]
        candidates = siblings(points[primary], owner[primary])[: len(good)]
        if not len(candidates):
            return
        marked = np.zeros(budget, bool)
        marked[candidates] = True
        routes.update(
            ridge_rods=primary,
            ridge_replaced=marked,
            ridge_stations=np.asarray(stations),
        )
        slots = primary[candidates]
    else:
        slots = siblings(points, owner)[: len(good)]
    ids = good[: len(slots)]
    points[slots], host[slots], bary[slots], owner[slots] = (
        q[ids],
        seats[ids],
        weights[ids],
        start + ids,
    )


def connected(x, axes, anchors, scale):
    """New samples must lead into an existing lock, along a supported axis.

    Reject adjacent parallel traces that only touch across their tangents.
    Resolve distances at the point level. Shared coarse cells can bridge a
    temple strand to an eyebrow. Never change the seed membership here.
    """
    if not len(x) or not len(anchors):
        return np.zeros(len(x), bool)
    radius = 2.8 * scale
    edges = cKDTree(x).query_pairs(radius, output_type="ndarray")
    delta = x[edges[:, 0]] - x[edges[:, 1]]
    along = abs((axes[edges] * delta[:, None, :]).sum(2)).max(1)
    agree = abs((axes[edges[:, 0]] * axes[edges[:, 1]]).sum(1))
    ok = (along > 0.4 * np.linalg.norm(delta, axis=1)) & (agree >= 0.25)
    graph = coo_matrix((np.ones(ok.sum()), edges[ok].T), shape=(len(x), len(x)))
    n, labels = connected_components(graph, directed=False)
    d, near = cKDTree(anchors).query(x, k=list(range(1, min(10, len(anchors)) + 1)))
    rays = x[:, None, :] - anchors[near]
    follows = abs((rays * axes[:, None, :]).sum(2)) > 0.4 * d
    reaches = np.any((d < radius) & follows, axis=1)
    return np.bincount(labels[reaches], minlength=n)[labels] > 0


def protected(mesh, brow):
    mask = brow.copy()
    if "group_names" in mesh:
        for name, weights in zip(mesh["group_names"], mesh["groups"], strict=True):
            if name in {
                "eyes",
                "eye_sockets",
                "eyelid_keepabove",
                "eye_interiors",
                "upper_lip",
                "lower_lip",
                "mouth_sock",
                "nose_region",
                "left_orbital_region",
                "right_orbital_region",
            }:
                mask |= np.asarray(weights)[mesh["triangles"]].mean(1) > 0.1
    return mask


class DarkRidges:
    """Accumulate line evidence independently of the automatic color key."""

    def __init__(self, size):
        self.planes = np.zeros((size, 6), "f4")
        self.strength = np.zeros(size, "f4")
        self.views = np.zeros(size, "i4")

    def observe(self, splats, w, k, rgb, alpha, bg, depth, ears, weight):
        from .fiber_evidence import interpretation_planes, ordered_votes
        from .fiber_sensor import exposure

        pixels, _ = exposure(rgb, alpha, bg, dark_ridges=True)
        votes = ordered_votes(splats, w, k, pixels, depth, ears)
        amount = votes[:, 0]
        a, b, confidence = votes[:, 4:].T
        signal = np.hypot(a, b)
        self.strength += signal * weight
        self.views += (amount > 0.0004) & (signal > amount * 0.1)
        active = (confidence > 1e-5) & (amount > 0.0001)
        if active.any():
            local = interpretation_planes(splats["x"][active], w, k, votes[active, 4:])
            self.planes[active] += local * weight[active, None]

    def extensions(self, mesh, brow, splats, support, host, distance, keep):
        # The same exterior and growth envelope as rooted_support. This is
        # additional evidence for ownership, never permission to grow on skin.
        x = splats["x"]
        region, eligible = domain(mesh)
        skin = mesh["vertices"][region]
        scale = max(np.ptp(skin[:, 0]) / 146.0, 0.05)
        dark = (splats["rgb"].max(1) < 0.25) & (splats["opacity"] > 0.04)
        mass, wall = support[:, 0], support[:, 2]
        candidate = (
            dark
            & ~keep
            & (distance > -1.5)
            & ~protected(mesh, brow)[host]
            & (mass > 0.002)
            & (wall < 0.1 * mass)
            & (self.strength > 0.05 * mass)
            & (self.views >= 3)
        )
        rows = np.flatnonzero(candidate)
        close = cKDTree(skin).query(x[rows])[0] < 9 * scale
        rows = rows[eligible[host[rows]] | close | (distance[rows] > 1.15 * scale)]
        # The planes must intersect in a line, with separation from the
        # common-view and isotropic cases. The direction has no sign.
        matrix = self.planes[rows][:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
        eig, axes = np.linalg.eigh(matrix)
        values = np.maximum(0, eig)
        values /= values.sum(1, keepdims=True).clip(1e-10)
        strong = (values[:, 0] < 0.095) & (values[:, 1] - values[:, 0] > 0.045)
        ids = rows[strong]
        reached = connected(x[ids], axes[strong, :, 0], x[keep & dark], scale)
        result = np.zeros_like(keep)
        result[ids[reached]] = True
        return result


def rooted_intervals(lines, scalp, samples, axes, scale):
    """Trim the borrowed run before a genuine local seat, end at the last observation."""
    from .flow_guides import unit

    result = []
    for path, normal in lines:
        if len(path) < 9:
            continue
        tangent = unit(np.gradient(path, axis=0))
        d, i = samples.query(path, k=3)
        agree = abs((axes[i] * tangent[:, None, :]).sum(2))
        supported = np.flatnonzero(np.any((d < 2 * scale) & (agree > 0.72), axis=1))
        if len(supported) < 2 or supported[-1] < 8:
            continue
        stop = supported[-1] + 1
        gap = scalp.tree.query(path[: stop - 7])[0]
        start = gap.argmin()
        if gap[start] <= 12 * scale:
            result.append((path[start:stop], normal[start:stop]))
    return result


def coverage(paths, samples, axes, scale):
    from .flow_guides import unit

    direction = unit(np.gradient(paths, axis=1))
    d, i = samples.query(paths, k=5)
    agree = abs((axes[i] * direction[:, :, None, :]).sum(3))
    return i, (d < 2.4 * scale) & (agree > 0.71)


def covering_paths(index, mask, count):
    """Select paths that explain new observations instead of tracing a lock repeatedly."""
    seen = np.zeros(count, bool)
    selected = []
    ids = [np.unique(ix[ok]) for ix, ok in zip(index, mask, strict=True)]
    for j in sorted(range(len(ids)), key=lambda k: -len(ids[k])):
        if np.count_nonzero(~seen[ids[j]]) >= 3:
            selected.append(j)
            seen[ids[j]] = True
    return np.asarray(selected, int)


def prepare_paths(scalp, probe, paths, hosts, samples, axes, scale):
    """Qualify new shafts only. Reject a repaired route if the evidence no longer fits."""
    from .strand_clearance import adjust, check
    from .strand_fit import prepare_guides

    v, t = scalp.v * 0.001, scalp.t
    original = paths * 0.001
    # Clearance at 55 micrometres. The downstream groom has its own
    # widths and moving bodies and must still run its own clearance pass.
    radii = np.full(paths.shape[:2], 0.000055)
    moved = original.copy()
    for _ in range(3):
        bad, _ = check(probe, moved, radii, hosts, v, t)
        if not bad.any():
            break
        moved = adjust(probe, moved, radii, hosts, v, t, bad, 0.000075)
    _, matches = coverage(paths, samples, axes, scale)
    bad, _ = check(probe, moved, radii, hosts, v, t)
    change = np.linalg.norm(moved - original, axis=2) * 1000
    # At measured locations a repair may only move within a fraction
    # of the search radius. Between them stay inside the tracer corridor.
    within = change < scale * np.where(matches.any(2), 0.6, 2.4)
    keep = ~bad.any(1) & within.all(1)
    if not keep.any():
        return paths[:0], hosts[:0]
    adjusted = prepare_guides(moved[keep] * 1000, scale)
    change = np.linalg.norm(adjusted - paths[keep], axis=2)
    within = change < scale * np.where(matches[keep].any(2), 0.6, 2.4)
    bad, _ = check(probe, adjusted * 0.001, radii[keep], hosts[keep], v, t)
    valid = ~bad.any(1) & within.all(1)
    return adjusted[valid], hosts[keep][valid]


def extend(initial, scalp, field, splats, capture, views, probe):
    """Append measured, seated guide paths to a prepared rod seed."""
    from . import flow_guides as fg

    scale = scalp.config.scale
    paths = initial["curves"]
    x = field["x"]
    recovered = ridge_rows(splats)[field["index"]]
    if recovered.sum() < 5:
        return initial
    spot = x[recovered]
    axes = field["direction"][recovered]
    distance = cKDTree(paths.reshape(-1, 3)).query(spot)[0]
    seeds = np.flatnonzero(recovered)[distance > 3 * scale]
    if len(seeds) < 2:
        return initial
    if len(seeds) > 4096:
        seeds = np.random.default_rng(42).choice(seeds, 4096, replace=False)

    body = splats["x"][splats["opacity"] >= np.quantile(splats["opacity"], 0.3)]
    tracer = fg.Tracer(field, scale, body)
    knots = np.linspace(scalp.part[0, 0], scalp.part[-1, 0], 48)
    seam, _ = fg.on_scalp(
        scalp.scene,
        np.interp(knots, *scalp.part.T),
        knots,
        scalp.v[:, 1].min() - 50 * scale,
    )
    lines = fg.trace(tracer, seeds, 1.4 * np.ptp(x[:, 1]))
    samples = cKDTree(spot)
    lines = rooted_intervals(
        fg.orient(lines, seam, 25 * scale, scale), scalp, samples, axes, scale
    )
    if len(lines) < 2:
        return initial
    new, hosts = fg.root(scalp, lines, seam, scale, paths.shape[1])
    # The color key cannot veto a station with an actual nearby measured
    # line in the same direction. Everywhere else keep the usual test.
    exposed = fg.bare(capture, scalp, new, views)
    _, matches = coverage(new, samples, axes, scale)
    new, valid = fg.trim(new, exposed & ~matches.any(2), 40 * scale)
    if not valid.any():
        return initial
    new, hosts = prepare_paths(
        scalp, probe, new[valid], hosts[valid], samples, axes, scale
    )
    if not len(new):
        return initial
    index, mask = coverage(new, samples, axes, scale)
    chosen = covering_paths(index, mask & (distance[index] > 3 * scale), len(spot))
    if not len(chosen):
        return initial
    chosen = chosen[fg.distinct(new[chosen], 2 * scale)]
    new = new[chosen]
    ids = cKDTree(splats["x"]).query(new[:, ::3])[1]
    extra = {
        "curves": new,
        "host": hosts[chosen],
        "gray": np.median(splats["rgb"][ids].mean(2), 1).clip(0.08, 0.8),
        "width": np.full(len(new), np.min(initial["width"])),
        "confidence": np.ones(len(new)),
        "view": np.full(len(new), -1),
    }
    return {k: np.concatenate([value, extra[k]]) for k, value in initial.items()}
