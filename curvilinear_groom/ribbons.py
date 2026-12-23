"""Separate real shafts in a curvilinear crown chart without moving follicles."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .path_flux import arc, ease


def arch(host, p, scale, phase):
    """Warp the near shaft into two banks. Leave the whorl and fall free."""
    q = p / scale
    a = arc(q)
    start = host.part[0, 0] / scale
    extent = np.ptp(host.part[:, 0]) / scale
    crown = host.centers[:, 1].min() / scale
    z = q[..., 2] - start
    y = q[..., 1] - crown
    x = host.side(p) / scale
    # Choose the bank by the outbound shaft, allowing a root on the other
    # side to pass under the part while it is still close to the skin.
    row = np.arange(len(q))
    sign = np.where(x[row, (a < 68).sum(1).clip(max=q.shape[1] - 1)] >= 0, 1.0, -1.0)[
        :, None
    ]
    gain = (
        ease((extent * 0.83 - z) / 32) * ease((65 - abs(x)) / 34) * ease((114 - y) / 40)
    )
    front = ease((48 - z) / 57)
    launch = ease(a / 7)
    delta = np.zeros_like(q)
    # On the forehead the lateral departure must precede forward fall.
    width = (2.2 + front * (5 + ease((6 - z) / 32) * 17)) * (0.9 + 0.2 * phase)
    shift = (width - x * sign).clip(0, 30) * ease((45 + x * sign) / 30)
    delta[..., 0] = sign * shift * gain * launch
    delta[..., 1] = -front * gain * launch * (4 + 11 * ease((11 - z) / 35))
    # Arc distance around the sagittal plane follows the meridian through
    # the forehead slope. Each bank has independently spaced ribbon crests.
    dz = z - extent * 0.58
    dy = y - 90
    r = np.hypot(dy, dz).clip(1)
    lateral = abs(x + delta[..., 0])
    u = np.arctan2(dz, -dy) * 90 + 0.23 * lateral
    ridges = np.arange(-144, 88, 13.0)
    rng = np.random.default_rng(17)
    target = np.zeros_like(u)
    for bank in (-1, 1):
        grid = ridges + rng.uniform(-2.3, 2.3, len(ridges))
        ids = np.searchsorted((grid[1:] + grid[:-1]) * 0.5, u)
        target = np.where(sign == bank, grid[ids], target)
    offset = (target - u).clip(-8, 8)
    envelope = (
        ease((86 - lateral) / 42)
        * ease((105 - u) / 54)
        * ease((u + 155) / 39)
        * ease(a / 13)
    )
    envelope *= ease((125 - y) / 42)
    crest = np.exp(-0.5 * (offset / 3.9) ** 2)
    lift = (5.15 * crest - 1.5) * envelope
    comb = 0.59 * offset * envelope
    delta[..., 1] += (lift * dy + comb * dz) / r
    delta[..., 2] += (lift * dz - comb * dy) / r
    return delta * scale


def separate(host, g, seed=17):
    """Style-dependent separation in mm. Reject the complete invalid trajectory."""
    p = g["points"]
    scale = host.width / 146.0
    rng = np.random.default_rng(seed)
    long = np.median(np.linalg.norm(p[:, -1] - p[:, 0], axis=1)) > host.width
    _, family = np.unique(g["parent"], return_inverse=True)
    noise = rng.normal(size=(family.max() + 1, 3))
    phase = rng.random((len(p), 1))
    front = host.part[0, 0]
    crown = host.centers[:, 1].min()
    if long:
        ids = np.flatnonzero(
            (p[:, 0, 1] < crown + 105 * scale) & (p[:, 0, 2] < host.part[-1, 0])
        )
    else:
        ids = np.arange(len(p))
    accepted = 0
    # Estimate local support along the meridian. Sparse follicles in the
    # steep transition from the brow to the dome need a gentler exclusion.
    if long:
        seam = p[abs(host.side(p[:, 0])) < 3 * scale, 0]
        edges = np.linspace(front, host.part[-1, 0], 49)
        count = gaussian_filter1d(
            np.histogram(seam[:, 2], edges)[0].astype(float), 1.65
        )
        median = np.median(count[count > 0]) if count.any() else 1.0

        def density(z):
            return np.interp(z, (edges[1:] + edges[:-1]) * 0.5, count / median)

    proposal = p[ids].copy()
    for region in np.array_split(np.arange(len(ids)), max(1, len(ids) // 4096)):
        sl = ids[region]
        a = p[sl]
        dist = arc(a) / scale
        off = host.side(a) / scale
        if long:
            delta = arch(host, a, scale, phase[sl])
        else:
            # Keep some strands close to the scalp across a deep slit. Separate
            # outer locks coherently per family, with fine peripheral exceptions.
            n = noise[family[sl]]
            fall = ease(dist / 15) * ease((dist[:, -1:] - dist + 10) / 27)
            loose = phase[sl] < 0.059
            delta = (
                n[:, None, :].clip(-2, 2)
                * fall[..., None]
                * (1.18 + 1.8 * loose[..., None])
            )
            w = ease((20 - abs(off)) / 12) * ease(
                (crown + 54 * scale - a[..., 1]) / (26 * scale)
            )
            delta[..., 0] -= (
                w * ease(dist / 8) * np.tanh(off / 3) * (1.7 + 4.7 * (phase[sl] < 0.35))
            )
            delta[..., 1] -= fall * loose * 1.65
            delta *= scale
        taper = ease(dist / (4.0 if long else 7.0))
        move = gaussian_filter1d(delta, 1.15, axis=1, mode="nearest") * taper[..., None]
        q = (a + move).astype("f4")
        if long:
            # Resolve counterflow near the skin rather than halfway up the
            # arch. Cross-bank follicles travel under the exposed layer.
            side = host.side(q) / scale
            bank = np.where(side[:, [min(q.shape[1] - 1, 12)]] >= 0, 1.0, -1.0)
            proximity = ease((18 - abs(side)) / 11) * ease(
                (host.part[-1, 0] - q[..., 2]) / (54 * scale)
            )
            low = ease((front + 14 * scale - q[..., 2]) / (28 * scale))
            gap = 1.45 + phase[sl] + low * (7 + 4 * phase[sl])
            pull = (gap - bank * side).clip(0, 12) * bank * proximity * ease(dist / 6)
            q[..., 0] += scale * gaussian_filter1d(pull, 0.86, axis=1) * ease(dist / 4)
            support = density(q[..., 2])
            # Vary near-shaft spread smoothly across banks. Retain a layer
            # of fine staggered arches under the sparse sections.
            fold = ease((1.55 - support) / 0.92) * ease(
                (q[..., 2] - front) / (24 * scale)
            )
            cover = (0.20 + 0.74 * (phase[sl] < 0.22)) * fold
            q[..., 0] -= (
                scale
                * cover
                * proximity
                * ease(dist / 6)
                * np.tanh(host.side(q) / (4 * scale))
                * 3.9
            )
            q[..., 0] += (
                scale
                * ease((support - 1.5) / 1.25)
                * proximity
                * ease(dist / 6)
                * bank
                * 2.1
            )
        proposal[region] = q
    good = ~host.bad(proposal, g["radii"][ids], g["host"][ids])
    p[ids[good]] = proposal[good]
    accepted = int(good.sum())
    if long and (~good).any():
        # Retain original seating on especially constrained follicles.
        old = p[ids[~good]]
        d = arc(old) / scale
        diff = gaussian_filter1d(proposal[~good] - old, 1.65, axis=1)
        retry = (old + diff * ease((d - 4) / 18)[..., None]).astype("f4")
        todo = ids[~good]
        valid = ~host.bad(retry, g["radii"][todo], g["host"][todo])
        p[todo[valid]] = retry[valid]
        accepted += int(valid.sum())
    if long:
        for sl in np.array_split(ids, max(1, len(ids) // 4096)):
            side = abs(host.side(p[sl]) / scale)
            root = arc(p[sl]) / scale
            gap = ease((3.9 - side) / 2.7) * ease(
                (host.part[-1, 0] - p[sl, :, 2]) / (64 * scale)
            )
            g["radii"][sl] *= 1 - gap * ease((28 - root) / 16) * (
                0.4 + 0.29 * phase[sl]
            ) * ease(density(p[sl, :, 2]) / 2.2)
    # Feather the edge of a compact style, without a sharp uniform boundary.
    if not long:
        weight = ease((front + 25 * scale - p[:, 0, 2]) / (22 * scale))
        g["radii"] *= 1 - (weight[:, None] * (0.18 + 0.35 * phase)) * ease(
            (42 - arc(p) / scale) / 29
        )
    return {"bank_sweep": bool(long), "tested": len(ids), "accepted": accepted}


def equalize_part(host, p, scale):
    """Match near-shaft density along the scalp, including steep regions.

    Count non-root stations in meridian strips. Invert each strip's cumulative
    distribution to move a thin layer inward at a hole or outward at a plug.
    The foreground is allowed to fan wider than the crown.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates

    extent = np.ptp(host.part[:, 0]) / scale
    y0 = host.centers[:, 1].min() / scale
    z0 = host.part[0, 0] / scale
    a = p[:, : min(p.shape[1], 34)]
    side = host.side(a) / scale
    y = a[..., 1] / scale - y0
    z = a[..., 2] / scale - z0
    strip = (z - y + extent * 0.5) * 0.7071
    # Use millimetres rather than a fixed number of stations.
    ds = np.linalg.norm(np.diff(a, axis=1), axis=-1).clip(0, 6) / scale
    abscissa = np.arange(-40, 121, 3.0)
    width = np.arange(0, 25, 0.5)
    h = np.histogram2d(
        strip[:, 1:].ravel(),
        abs(side[:, 1:]).ravel(),
        bins=(abscissa, width),
        weights=ds.ravel(),
    )[0]
    h = gaussian_filter(h, (1.08, 0.85))
    cum = h.cumsum(1)
    middle = (abscissa[:-1] + abscissa[1:]) * 0.5
    normal = np.median(cum[(middle > 10) & (middle < 75), 15])
    if normal < 1:
        return
    x = width[1:] - 0.25
    # Match a recessed channel with density increasing smoothly into banks.
    curve = normal * (0.016 * x + 0.014 * x * x)
    warp = np.array([np.interp(c, curve, x) - x for c in cum])
    warp = gaussian_filter(warp.clip(-6, 6), (0.7, 2))
    diff = map_coordinates(
        warp, [(strip - middle[0]) / 3, (abs(side) - 0.25) * 2], order=1, mode="nearest"
    )
    amount = (
        ease((17 - abs(side)) / 8) * ease((103 - strip) / 30) * ease((strip + 9) / 22)
    )
    # Relax the forehead fan into a widening opening at the lower rim.
    diff += ease((32 - strip) / 31) * ease((17 - abs(side)) / 14) * 4.0
    shift = diff * np.tanh(side / 0.9) * amount
    move = gaussian_filter1d(shift, 0.68, axis=1) * ease(arc(a) / (3.5 * scale))
    move *= ease((a.shape[1] - 1 - np.arange(a.shape[1])) / 6.0)
    a[..., 0] += scale * move


def collect(host, g, graph, original, seed=198):
    """Comb short fibers toward neighboring fitted locks, preserving free tips."""
    from scipy.spatial import cKDTree

    from .strand_binding import unit

    p = g["points"]
    scale = host.width / 146.0
    long = np.median(np.linalg.norm(p[:, -1] - p[:, 0], axis=1)) > host.width
    rng = np.random.default_rng(seed)
    q = p.copy()
    if long:
        equalize_part(host, q, scale)
    else:
        # Select exposed, photographically supported centerlines by their
        # fitted optical mass. Use only real shafts as attractors.
        from scipy.special import expit

        strength = expit(graph["controls"][..., 3]).mean(1)
        weight = strength**2
        picks = graph["ids"][
            rng.choice(
                len(strength),
                min(740, len(strength)),
                replace=False,
                p=weight / weight.sum(),
            )
        ]
        paths = p[picks]
        guide = gaussian_filter1d(paths, 1.2, axis=1)
        bend = guide - gaussian_filter1d(guide, 5.7, axis=1)
        lift = (
            1.05 * bend / np.maximum(1, np.linalg.norm(bend, axis=2, keepdims=True) / 2)
        )
        attractor = (guide + lift).reshape(-1, 3)
        direction = unit(np.gradient(guide, axis=1)).reshape(-1, 3)
        tree = cKDTree(guide.reshape(-1, 3))
        _, family = np.unique(g["parent"], return_inverse=True)
        # A small lock can lift together without turning into a uniform halo.
        release = rng.random(family.max() + 1)[family]
        loose = (release < 0.009) | g["wisp"].astype(bool)
        center = host.center
        for rows in np.array_split(np.arange(len(p)), max(1, len(p) // 4096)):
            a = p[rows]
            tang = unit(np.gradient(a, axis=1))
            dist = arc(a) / scale
            d, k = tree.query(a, k=4, workers=6)
            score = (tang[:, :, None] * direction[k]).sum(-1)
            idx = (d + 8 * (1 - score)).argmin(2)
            match = np.take_along_axis(k, idx[..., None], axis=2)[..., 0]
            agree = (direction[match] * tang).sum(2)
            move = attractor[match] - a
            move -= tang * (tang * move).sum(2, keepdims=True)
            gain = ease((agree - 0.5) / 0.37) * ease(
                (12 - np.linalg.norm(move, axis=2) / scale) / 7
            )
            move = gaussian_filter1d(move * gain[..., None], 5.0, axis=1)
            move *= 0.47 * ease(dist / 21)[..., None]
            # Open up existing outer curls and let occasional tips depart
            # in their measured normal planes.
            radial = unit(a - center)
            radial -= tang * (tang * radial).sum(2, keepdims=True)
            free = loose[rows]
            strength = (4 + 5 * release[rows, None]) * ease(dist / 52)
            move[free] = (
                gaussian_filter1d(radial * strength[..., None], 7, axis=1) * scale
            )[free]
            q[rows] += move * ease(dist / 7)[..., None]
            g["radii"][rows] *= np.where(free[:, None], 0.76, 0.99)
    invalid = host.bad(q, g["radii"], g["host"])
    p[~invalid] = q[~invalid]
    if invalid.any():
        ix = np.flatnonzero(invalid)
        still = host.bad(p[ix], g["radii"][ix], g["host"][ix])
        p[ix[still]] = original[ix[still]]
    return {"accepted": int((~invalid).sum()), "fallback": int(invalid.sum())}


def underlayer(host, g, seed=442):
    """Bend some proximal tangents across under-supported part intervals."""
    p = g["points"]
    scale = host.width / 146.0
    start = host.part[0, 0]
    top = host.centers[:, 1].min()
    radius = host.width * 0.56
    center = np.array([top + radius, start + radius])

    def meridian(x):
        y, z = np.moveaxis(x[..., 1:] - center, -1, 0)
        return np.arctan2(z, -y) * radius / scale

    root = host.side(p[:, 0]) / scale
    compact = (abs(root) < 24) & (p[:, 0, 1] < top + 80 * scale)
    index = np.flatnonzero(compact)
    if not len(index):
        return {"attempted": 0, "accepted": 0}
    a = p[index, : min(10, p.shape[1])]
    # Estimate interior support from shafts only. An abundance of seated
    # roots with strictly outward tangents can conceal a large bare patch.
    s = meridian(a)
    side = host.side(a) / scale
    edges = np.arange(-160, 86, 2.0)
    valid = abs(side[:, 1:]) < 4
    density = gaussian_filter1d(
        np.histogram(s[:, 1:][valid], edges)[0].astype(float), 1.65
    )
    target = np.percentile(density[density > 0], 55) if density.any() else 1.0
    level = np.interp(s[:, 0], edges[1:] - 1, density) / target
    rng = np.random.default_rng(seed)
    prob = (
        ease((0.55 - level) / 0.4)
        * ease((13 - abs(root[index])) / 7)
        * ease((s[:, 0] + 77) / 24)
    )
    use = rng.random(len(a)) < 0.72 * prob
    ids = index[use]
    if not len(ids):
        return {"attempted": 0, "accepted": 0}
    q = p[ids].copy()
    n = host.normals(g["host"][ids])
    d = np.diff(q[:, :2], axis=1)[:, 0]
    toward = np.sign(host.side(q[:, 1]))
    # Draw staggered, short arcs in the root's own tangent plane. Spread
    # compensation over several edges to preserve the length and turn gates.
    delta = -(np.abs(d[:, 0]) + 0.6 + rng.random(len(ids)) * 3.6) * toward
    vec = np.zeros_like(n)
    vec[:, 0] = delta
    vec += n * (rng.uniform(1.9, 4.1, len(ids)) - (vec * n).sum(1))[:, None]
    k = min(8, q.shape[1] - 1)
    q[:, 1 : k + 1] += (
        vec[:, None, :] * (1 - ease(np.arange(k) / (k - 1)))[None, :, None]
    )
    q[:, 1:k] = 0.66 * q[:, 1:k] + 0.17 * (q[:, : k - 1] + q[:, 2 : k + 1])
    good = ~host.bad(q, g["radii"][ids], g["host"][ids])
    p[ids[good]] = q[good]
    # Keep a continuously fine edge in dense areas. Taper only locally
    # around crossing segments, leaving the shafts at physical width.
    for chunk in np.array_split(index, max(len(index) // 4096, 1)):
        shaft = p[chunk, : min(22, p.shape[1])]
        u = meridian(shaft)
        density_ratio = np.interp(u, edges[1:] - 1, density) / target
        feather = (
            ease((density_ratio - 0.17) / 0.68)
            * ease((u + 112) / 30)
            * ease((35 - u) / 33)
        )
        x = abs(host.side(shaft)) / scale
        feather *= ease((5 - x) / 3.8)
        g["radii"][chunk, : shaft.shape[1]] *= 1 - 0.6 * gaussian_filter1d(
            feather, 0.6, axis=1
        )
    return {"attempted": len(ids), "accepted": int(good.sum())}


def sweep(host, g):
    """Round the fan above the forehead while preserving tangential flow."""
    p = g["points"]
    scale = host.width / 146.0
    front = host.part[0, 0]
    crown = host.centers[:, 1].min()
    rows = np.flatnonzero(
        (p[:, 0, 2] < front + scale * 88) & (p[:, 0, 1] < crown + 84 * scale)
    )
    q = p[rows].copy()
    k = min(42, q.shape[1])
    a = q[:, :k]
    x = host.side(a) / scale
    z = (a[..., 2] - front) / scale
    h = (a[..., 1] - crown) / scale
    d = arc(a) / scale
    taper = ease((k - 1 - np.arange(k)) / 9)
    fan = ease((36 - z) / 51) * ease((74 - abs(x)) / 50) * ease((97 - h) / 41)
    weight = ease(d / 22) * taper * fan
    shift = np.zeros_like(a)
    shift[..., 0] = np.tanh(x / 9) * (6 + 4 * ease((10 - z) / 38))
    shift[..., 1] = -4 + 7 * ease((abs(x) - 20) / 36)
    shift[..., 2] = 12 * ease((6 - z) / 38)
    adjust = scale * shift * weight[..., None]
    adjust += 1.1 * fan[..., None] * (gaussian_filter1d(a, 3.5, axis=1) - a)
    # Use a small amount of launch overlap at the hairline and allow
    # bank width to follow its roots, with an open midline above it.
    offset = 2.8 * np.tanh(x / 3) * ease((16 - abs(x)) / 12) * ease((44 - z) / 48)
    adjust[..., 0] -= offset
    a += gaussian_filter1d(adjust, 1.1, axis=1) * (taper * ease(d / 12))[..., None]
    # Fair the departure while retaining the measured shaft outside the rim.
    forward = ease((55 - z) / 55) * ease((64 - abs(x)) / 30)
    a += (gaussian_filter1d(a, 2.3, axis=1) - a) * (taper * ease(d / 11) * forward)[
        ..., None
    ]
    good = ~host.bad(q, g["radii"][rows], g["host"][rows])
    p[rows[good]] = q[good]
    return {"eligible": len(rows), "accepted": int(good.sum())}


def filaments(host, g, graph, seed=54):
    """Keep thin, softly returning tendrils outside compact curl families."""
    from scipy.spatial import cKDTree
    from scipy.special import expit

    from .strand_binding import unit

    rng = np.random.default_rng(seed)
    p = g["points"]
    scale = host.width / 146.0
    _, family = np.unique(g["parent"], return_inverse=True)
    release = rng.random(family.max() + 1)
    # Project fitted bundles to a soft ribbon core, reducing the opacity
    # of intervening fibers without moving the photographed boundary.
    prob = expit(graph["controls"][..., 3]).mean(1) ** 2
    ids = graph["ids"][
        rng.choice(len(prob), min(510, len(prob)), replace=False, p=prob / prob.sum())
    ]
    tree = cKDTree(p[ids].reshape(-1, 3))
    for rows in np.array_split(np.arange(len(p)), max(1, len(p) // 4096)):
        distance = tree.query(p[rows], workers=6)[0] / scale
        weight = gaussian_filter1d(ease((distance - 1.6) / 4.0), 3, axis=1)
        g["radii"][rows] *= 1 - 0.19 * weight
        contrast = 0.62 + 0.54 * (1 - weight.mean(1))
        for key in ("colors", "root_colors"):
            if key in g:
                g[key][rows] *= contrast[:, None]
    # Isolated groups follow their own bend beyond the outer surface, then
    # turn back toward the head along the observed final tangent.
    roots = p[:, 0]
    eligible = (roots[:, 2] > host.part[0, 0] + scale * 14) | (
        abs(roots[:, 0] - host.center[0]) > host.width * 0.24
    )
    ix = np.flatnonzero((release[family] < 0.0026) & eligible)
    a = p[ix]
    if not len(a):
        return {"attempted": 0, "accepted": 0}
    d = arc(a)
    t = d / d[:, [-1]]
    radial = unit(a - host.center)
    tangent = unit(np.gradient(a, axis=1))
    normal = radial - tangent * (tangent * radial).sum(-1, keepdims=True)
    lift = gaussian_filter1d(normal, 6, axis=1)
    bend = gaussian_filter1d(a, 2, axis=1) - gaussian_filter1d(a, 7, axis=1)
    wave = 12 * scale * lift + 1.3 * bend
    q = (
        a
        + wave
        * (ease(t / 0.84) * ease((1.12 - t) / 0.29) * ease(d / (48 * scale)))[..., None]
    ).astype("f4")
    good = ~host.bad(q, g["radii"][ix], g["host"][ix])
    p[ix[good]] = q[good]
    g["radii"][ix[good]] *= 0.70
    return {"attempted": len(ix), "accepted": int(good.sum())}
