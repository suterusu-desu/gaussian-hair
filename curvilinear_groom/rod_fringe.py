"""Local baby hairs, interleaved part seats, and curved silhouette tips."""

import numpy as np
from scipy.spatial import cKDTree

from .optical_depth import ease, unit
from .raycast import cast
from .rod_geometry import distances, respace, smooth, upsample


def tangent_plane(a, n):
    return a - np.sum(a * n, axis=-1, keepdims=True) * n


def fringe_geometry(host, chart, rng, count, stations, *, curly):
    """Area sample an eligible fringe. Trace a shallow arc over the curved host.

    The forehead and temples use the tangent of the local mask boundary. A
    short underlayer at the part closes gaps between observable outer curls.
    Length and lift vary independently, without changing the scalp shader.
    """
    x = host.centers
    side = abs(host.side(x))
    gap = chart.edge.query(x)[0]
    front = (x[:, 2] < host.center[2]) & (x[:, 1] < host.center[1] + 0.29 * host.width)
    rim = ease((8 - gap) / 6) * front
    proximity = ease((0.31 * host.width - side) / (0.23 * host.width))
    if curly:
        # The two shorter front fans and the temple down-sweep can
        # expose a small patch between their attachment footprints.
        weight = (
            rim * (0.35 + 1.6 * proximity)
            + 2.4 * ease((14 - side) / 9) * ease((41 - gap) / 15) * front
        )
        flank = (abs(x[:, 0] - host.center[0]) > 0.37 * host.width) & (
            x[:, 1] > host.center[1] - 0.08 * host.width
        )
        weight += 3.5 * (flank & front) * ease((12 - gap) / 8)
    else:
        weight = rim * (0.055 + proximity**2)
        weight += 1.25 * ease((6 - side) / 3) * ease((53 - gap) / 15) * front
    weight *= host.area
    if not count or weight.sum() <= 0:
        return None
    i = rng.choice(len(x), count, p=weight / weight.sum())
    face = host.eligible[i]
    bary = rng.dirichlet(np.ones(3), count).astype("f")
    root = np.einsum("bi,bij->bj", bary, host.v[host.t[face]])
    n = host.normals(face)
    # A chord between opposite ends of the local boundary window avoids
    # inheriting facet noise and follows a receding hairline into a temple.
    near = chart.boundary[
        chart.edge.query(root, k=min(13, len(chart.boundary)))[1].reshape(count, -1)
    ]
    center = near.mean(1)
    q = near - center[:, None]
    along = np.linalg.eigh(q.transpose(0, 2, 1) @ q)[1][:, :, -1]
    sign = np.sign(host.side(root))
    toward_ear = np.column_stack((sign, np.full(count, 0.63), np.full(count, 0.5)))
    along = unit(tangent_plane(along, n))
    along *= np.where((along * toward_ear).sum(1) < 0, -1, 1)[:, None]
    inward = np.cross(n, along)
    inward *= np.where(((root - center) * inward).sum(1) < 0, -1, 1)[:, None]

    depth = np.linalg.norm(root - center, axis=1)
    temple = ease((abs(root[:, 0] - host.center[0]) / host.width - 0.32) / 0.15)
    under = depth > 7
    # A minority bridge the seam below the top sheet instead of tracing a line.
    across = (
        under
        & (rng.random(count) < (0.72 if curly else 0.64))
        & (abs(host.side(root)) < 14)
    )
    along[across] *= -1
    low = rng.uniform(12, 26, count) + 9 * temple
    length = np.where(under, rng.uniform(18, 39, count), low)
    if curly:
        down = unit(tangent_plane(np.broadcast_to([0.0, 1.0, 0.0], root.shape), n))
        along = unit(along + (temple * 1.8)[:, None] * down)
    pitch = np.deg2rad(rng.uniform(20, 38, count))
    out = (rng.uniform(-0.58, 0.53, count) - 0.30 * temple) * ease((7 - depth) / 5)
    turn = rng.uniform(0.3, 1.32, count) - 0.65 * under
    if not curly:
        # Feather the front opening with a few flyaways curving out onto
        # the brow and away from the square growth boundary.
        veil = ease((8 - depth) / 6) * ease((26 - abs(host.side(root))) / 16)
        veil *= rng.random(count) < 0.62
        length += 4 * veil
        out += rng.uniform(0.65, 1.25, count) * veil
        turn -= 0.78 * veil
    if curly:
        length += 9 * temple
        turn -= 0.67 * temple
        # At the anterior end of the ear the edge stops at the temple.
        # Release a graded fan into gravity here, in front of the pinna.
        low = (root[:, 1] - host.center[1]) / host.width
        sideburn = temple * ease((low + 0.17) / 0.12)
        sideburn *= ease(((host.center[2] - root[:, 2]) / host.width - 0.07) / 0.1)
        down = unit(tangent_plane(np.broadcast_to([0.0, 1.0, -0.08], n.shape), n))
        along = unit(along * (1 - sideburn[:, None]) + down * sideburn[:, None])
        length += sideburn * rng.uniform(11, 28, count)
        turn = (1 - sideburn) * turn + sideburn * rng.normal(0, 0.09, count)
        out *= 1 - 0.64 * sideburn
        # Vary curl as a function of the root row, adding a shallow
        # bend toward the cheek before a loose return toward the ear.
        anterior = unit(tangent_plane(np.broadcast_to([0.0, 0.0, -1.0], n.shape), n))
        along = unit(along - (0.24 * sideburn)[:, None] * anterior)
    t = np.linspace(0, 1, 17)[None]
    u = length[:, None] * t
    # Leave the edge, then turn back into the neighboring measured lock.
    a = u * (1 - 0.24 * t**2)
    b = u * (turn[:, None] * t - out[:, None] * (1 - 1.25 * t))
    surface = (
        root[:, None] + a[..., None] * along[:, None] + b[..., None] * inward[:, None]
    )
    if curly:
        ripple = 0.14 * rng.normal(size=(count, 1)) + 0.28
        hook = (u * sideburn[:, None]) * (ripple * t + 0.25 * ease((t - 0.4) / 0.5))
        surface += hook[..., None] * anterior[:, None]
    # Reproject a sparse path onto the skin and fair before adding the lift.
    ray = np.broadcast_to(n[:, None], surface.shape).reshape(-1, 3)
    tri, _, dist = cast(host.scene, surface.reshape(-1, 3) + 12 * ray, -ray)
    depth = np.where((tri >= 0) & (abs(dist - 12) < 11), 12 - dist, 0).reshape(u.shape)
    depth[:, 0] = 0
    surface += depth[..., None] * n[:, None]
    height = rng.uniform(1.35, 5.7, (count, 1)) + 1.25 * under[:, None]
    if curly:
        height += 2.8 * sideburn[:, None]
    lift = height * (1 - np.exp(-u * np.tan(pitch[:, None]) / height))
    lift *= 1 - 0.35 * ease((t - 0.55) / 0.45)
    p = smooth(surface + lift[..., None] * n[:, None], 1.04)
    p = respace(upsample(p, stations), stations).astype("f")
    p[:, 0] = root
    return face, bary, p


def seat_nearby(roots, guides, *, capacity=5):
    """Associate fine roots with nearby guide arclines at bounded multiplicity."""
    tree = cKDTree(guides)
    d, indices = tree.query(roots, k=list(range(1, min(48, len(guides)) + 1)))
    free = np.full(len(guides), capacity, int)
    owner = np.full(len(roots), -1, int)
    for i in np.argsort(d[:, 0]):
        ok = (free[indices[i]] > 0) & (d[i] < 22)
        if ok.any():
            owner[i] = indices[i, ok.argmax()]
            free[owner[i]] -= 1
    return owner


def curl_tips(host, chart, p, rng, *, views=None, copies=15):
    """Continue selective outer locks into a tapered curling arc.

    Extrapolate the observed tangent and its bend, biased towards open air.
    Only a small tapered subset of a selected lock follows each extension.
    """
    # Many real curls turn inwards before ending. The terminal vertex may
    # lie well inside the volume, so find glancing crests on the last half.
    count, stations = p.shape[:2]
    t = np.linspace(0, 1, stations)
    steps = np.arange(stations // 2, stations, 4)
    q = p[:, steps]
    radial = unit(q - host.center)
    gap = np.linalg.norm(q - host.center, axis=2) - chart.sample(q)[:, :, 0]
    tangent = unit(np.gradient(q, axis=1))
    back = np.maximum(abs(radial[..., 0]), radial[..., 2])
    facing = (tangent * radial).sum(2)
    keep = (back > 0.63) & (gap > 10) & (facing > -0.27) & (facing < 0.55)
    keep &= abs(q[:, :, 1] - host.center[1]) < 0.58 * host.width
    keep &= q[:, :, 2] > host.center[2] - 0.3 * host.width
    keep &= distances(p).sum(1)[:, None] > 54
    rank = gap - 9 * abs(facing) + rng.normal(0, 1.7, gap.shape)
    rank[~keep] = -np.inf
    at = rank.argmax(1)
    value = rank[np.arange(count), at]
    exterior = value.copy()
    valid = np.flatnonzero(np.isfinite(value))
    taken = np.zeros(count, bool)
    fraction = np.full(count, 0.82)
    out = p.copy()
    if not len(valid):
        return taken, out, fraction
    sites = q[np.arange(count), at]
    flow = tangent[np.arange(count), at]
    tree = cKDTree(sites)
    # A cubic continuation has the same initial tangent and a free,
    # outward turning tip. Evaluate every plausible exit before thinning.
    k = steps[at]
    normal = radial[np.arange(count), at]
    a = unit(sites - p[np.arange(count), k - 4])
    b = unit(tangent_plane(normal, a))
    c = unit(np.cross(a, b))
    extent = rng.uniform(10, 17.5, (count, 1))
    p1 = sites + a * extent
    p2 = p1 + (0.85 * a + b * rng.uniform(0.8, 1.3, (count, 1))) * extent
    p3 = sites + (1.08 * b + a * rng.uniform(-0.24, 0.63, (count, 1))) * extent
    p3 += c * np.sign(a[:, 1:2]) * rng.uniform(-4, 4, (count, 1))

    def bend(i, u):
        return (
            (1 - u) ** 3 * sites[i, None, :]
            + 3 * u * (1 - u) ** 2 * p1[i, None, :]
            + 3 * (1 - u) * u**2 * p2[i, None, :]
            + u**3 * p3[i, None, :]
        )

    if views:
        from .rod_support import tip_margins

        tip = bend(valid, np.linspace(0.0, 1.0, 17)[:, None])
        credit, cost = tip_margins(p, tip, views, copies=copies)
        support = (credit - 1.2 * cost) / (credit + cost + 1.0)
        value[valid] += 32 * support
        value[valid[cost > credit * 1.85 + 2.2]] = -np.inf
    active = np.isfinite(value)
    for i in np.argsort(-value):
        if not active[i]:
            continue
        taken[i] = True
        near = tree.query_ball_point(sites[i], rng.uniform(16, 23))
        active[near] = False
    if views and taken.any():
        # Dense exits follow the evidence. Keep a much smaller population
        # at isolated glancing extrema that a binary matte may miss.
        open_air = np.isfinite(exterior)
        open_air &= cKDTree(sites[taken]).query(sites)[0] > 10
        for i in np.argsort(-exterior):
            if not open_air[i]:
                continue
            taken[i] = True
            fraction[i] = 0.39
            open_air[tree.query_ball_point(sites[i], 23)] = False
    for i in np.flatnonzero(taken):
        u = t[1:, None]
        arc = bend(i, u)
        path = np.vstack((p[i, : k[i] + 1], arc))
        out[i] = smooth(respace(path[None], stations), 1.35)[0]
        if fraction[i] < 0.8:
            continue
        dist, choice = tree.query(sites[i], k=min(15, count))
        choice, dist = np.atleast_1d(choice), np.atleast_1d(dist)
        ok = (dist > 0.15) & (dist < 7) & ((flow[choice] @ flow[i]) > 0.87)
        ok &= np.linalg.norm(p[choice, 0] - p[i, 0], axis=1) > 0.15
        for j in choice[ok & ~taken[choice]][:2]:
            first = steps[at[j]]
            delta = sites[j] - sites[i]
            # Hermite offset preserves the neighboring tangent at join.
            off = delta * (1 - 0.81 * ease(u))
            off += (flow[j] - a[i]) * (3 * extent[i] * u * (1 - u) ** 2)
            companion = np.vstack((p[j, : first + 1], arc + off))
            out[j] = smooth(respace(companion[None], stations), 1.35)[0]
            taken[j] = True
    return taken, out, fraction


def comb_part(host, chart, path, rng):
    """Route high axial paths into banks, leaving a low open part trough.

    Use the shaft's downstream side. A strand above the part is not evidence
    of a follicle directly below it. Fade the constraint at the whorl.
    """
    from scipy.ndimage import gaussian_filter1d

    p = path.astype("f", copy=True)
    rel = p - host.center
    side = host.side(p)
    bank = (rel[:, :, 1] < -0.2 * host.width) & (abs(side) < 24)
    use = np.flatnonzero(bank.any(1))
    if not len(use):
        return p
    q = p[use]
    s = side[use]
    arc = np.c_[np.zeros(len(q)), distances(q).cumsum(1)]
    r, tau, ceiling, _ = np.moveaxis(chart.sample(q), -1, 0)
    h = np.linalg.norm(rel[use], axis=2) - r
    # Choose a continuous side across an unsupported axial run.
    anchor = (arc < 34).sum(1).clip(1, q.shape[1] - 1)
    sign = np.where(s[np.arange(len(q)), anchor] > 0, 1.0, -1.0)[:, None]
    sign = np.where(abs(s) > 12, np.sign(s), sign)
    end = host.part[-1, 0]
    length = max(end - host.part[0, 0], 1.0)
    fade = ease((end - q[:, :, 2]) / (0.50 * length))
    fade *= 1 - 0.58 * ease((tau / chart.reference - 0.17) / 0.47)
    fade *= ease((-rel[use, :, 1] / host.width - 0.24) / 0.24)
    fade *= ease((30 - abs(s)) / 20)
    room = rng.uniform(0.64, 1.14, (len(q), 1)) * np.minimum(19, h.clip(0))
    delta = (room - s * sign).clip(0, 13) * sign
    # Low roots stay near the measured sheet. Tall strands arch outwards
    # into the nearest lock instead of following a raised line along the part.
    move = np.zeros_like(q)
    move[:, :, 0] = delta * 0.79
    excess = (h - 3.4 - 0.75 * abs(s + 0.43 * move[:, :, 0])).clip(0, 18)
    move -= (1.04 * excess)[:, :, None] * unit(rel[use])
    # Broad terminal whorl. Where extinction recovers, interpolate to a
    # local field-derived crest instead of carrying the trough backwards.
    normal = unit(rel[use])
    sector = ease((q[:, :, 2] - host.center[2] + 12) / 33)
    sector *= ease((0.34 * host.width - abs(s)) / (0.21 * host.width))
    sector *= ease((-rel[use, :, 1] / host.width - 0.27) / 0.22)
    top = gaussian_filter1d(ceiling, 3.4, axis=1)
    shift = (0.96 * top - h).clip(-7, 5)
    crest = (sector * (1 - fade) * shift * ease(h / 11))[:, :, None] * normal
    support = ease(arc / 13)
    total = move * fade[..., None] + crest
    bias = gaussian_filter1d(total * support[..., None], 3.4, axis=1)
    p[use] += bias * support[..., None]
    # Low loft where the shaft would track the axis of the part. A
    # smoothly varying clearance keeps the terminal whorl intact.
    q = p[use]
    h = np.linalg.norm(q - host.center, axis=2) - chart.sample(q)[:, :, 0]
    lateral = abs(host.side(q))
    across = abs(unit(np.gradient(q, axis=1))[:, :, 0])
    flat = ease((11 - lateral) / 9) * (1 - ease((across - 0.28) / 0.52))
    flat *= ease((end - q[:, :, 2]) / (0.29 * length)) * ease(
        (-rel[use, :, 1] / host.width - 0.25) / 0.2
    )
    low = (h - 2.7 - 0.46 * lateral).clip(0, 10) * flat * support
    p[use] -= (gaussian_filter1d(low, 2.85, axis=1) * support)[..., None] * normal
    return p


def gather_ends(points, rng):
    """Gather nearby like-directed free falls through their last turn.

    Resolve compatible neighbors by three trajectory samples. An elongated
    kernel along the final tangent retains separate terminal lengths.
    """
    tail = points[:, -1]
    phase = np.linspace(0, 1, points.shape[1])
    band = points[:, (phase > 0.61)]
    if len(points) < 5 or band.shape[1] < 6:
        return points
    v = unit(tail - band[:, -max(2, len(phase) // 16)])
    features = np.column_stack(
        (tail, 0.8 * band[:, len(phase) // 5], 0.45 * band[:, 0], 11 * v)
    )
    tree = cKDTree(features)
    # Nonmaximum suppression in the space of ending arcs. A strand keeps
    # its owner through the shaft, even as two different locks pass.
    ids = np.full(len(points), -1)
    for i in rng.permutation(len(ids)):
        if ids[i] >= 0:
            continue
        dist, near = tree.query(features[i], k=min(42, len(points)))
        selected = near[(ids[near] < 0) & (dist < rng.uniform(13, 22))]
        ids[selected] = i
        ids[i] = i
    centers = np.zeros_like(band)
    np.add.at(centers, ids, band)
    centers /= np.maximum(1, np.bincount(ids, minlength=len(ids)))[:, None, None]
    delta = centers[ids] - band
    tangent = unit(np.gradient(band, axis=1))
    offset = tangent_plane(delta, tangent)
    w = ease((phase[phase > 0.61] - 0.61) / 0.24)
    gain = (0.45 + 0.20 * ease((phase[phase > 0.61] - 0.83) / 0.17)) * w
    y = points.copy()
    y[:, -len(w) :] += offset * gain[None, :, None]
    return y


def part_spacing(host, roots):
    """Disperse local root piles along an irregular center part.

    Diffuse the empirical one-dimensional root count. Pair the cumulative
    distributions monotonically and limit the correction to one launch arc.
    This leaves the two sides of the measured part independent.
    """
    from scipy.ndimage import gaussian_filter1d

    start, stop = host.part[[0, -1], 0]
    span = stop - start
    x = roots[:, 2]
    side = host.side(roots)
    active = (
        (abs(side) < 7) & (roots[:, 1] < host.center[1]) & (x >= start) & (x <= stop)
    )
    delta = np.zeros(len(x))
    if span < 16 or active.sum() < 4:
        return delta
    bins = np.linspace(start, stop, 1 + round(span))
    for bank in (side < 0, side >= 0):
        take = active & bank
        if take.sum() < 4:
            continue
        counts = np.histogram(x[take], bins)[0]
        broad = gaussian_filter1d(counts.astype(float), min(14, span / 6))
        before = np.r_[0, counts.cumsum()]
        after = np.r_[0, (0.65 * broad + 0.35 * broad.mean()).cumsum()]
        offset = np.interp(np.interp(x[take], bins, before), after, bins) - x[take]
        delta[take] = offset.clip(-9, 9) * ease((7 - abs(side[take])) / 3)
    return delta
