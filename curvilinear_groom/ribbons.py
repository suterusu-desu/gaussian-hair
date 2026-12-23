"""Separate real shafts in a curvilinear crown chart without moving follicles."""

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .path_flux import arc, ease


def crown_crests(host, field, scale):
    """Find ridge centers in the photographed crown shell, along each bank.

    Remove broad lighting changes from the radial envelope and log intensity.
    Only use this signal for geometry, never as a multiplier on pigment.
    """
    from scipy.signal import find_peaks

    if field is None:
        return None
    x = host.side(field["x"]) / scale
    y = (field["x"][:, 1] - host.centers[:, 1].min()) / scale - 90.0
    z = (field["x"][:, 2] - host.part[0, 0] - 0.58 * np.ptp(host.part[:, 0])) / scale
    u = np.arctan2(z, -y) * 90 + 0.23 * abs(x)
    r = np.hypot(y, z)
    shade = (
        np.log(0.035 + field["rgb"].mean(1).clip(0, 1))
        if "rgb" in field
        else np.zeros(len(x))
    )
    profiles = []
    bins = np.arange(-150.0, 101.0)
    for side in (-1, 1):
        use = (x * side > 5) & (x * side < 42) & (r > 70) & (r < 125) & (y < 10)
        weights = field["opacity"][use].reshape(-1).clip(0, 1) * np.exp(
            (r[use] - 90) / 9
        )

        def avg(signal, use=use, weights=weights):
            def hist(w):
                return gaussian_filter1d(
                    np.histogram(u[use], bins, weights=w)[0].astype(float), 1.55
                )

            return hist(weights * signal[use]) / hist(weights).clip(1.0e-8)

        signal = avg(shade) + 0.025 * (avg(r) - 90)
        contrast = signal - gaussian_filter1d(signal, 6)
        peaks = find_peaks(contrast, distance=6, prominence=0.006)[0]
        if len(peaks) < 3:
            return None
        centers = bins[peaks] + 0.5
        # Subdivide only long unsupported intervals. Measured minima
        # determine width independently of the distance to the next crest.
        grid = [centers[0]]
        for a, b in itertools.pairwise(centers):
            grid.extend(np.linspace(a, b, 1 + max(1, round((b - a) / 11)))[1:])
        grid = np.asarray(grid)
        widths = np.clip(0.66 * np.gradient(grid), 4, 9)
        profiles.append((grid, widths))
    return profiles


def arch(host, p, scale, phase, profiles=None):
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
    if profiles is None:
        return delta * scale
    target = np.zeros_like(u)
    width = np.zeros_like(u)
    for bank, (grid, span) in zip((-1, 1), profiles, strict=True):
        ids = np.searchsorted((grid[1:] + grid[:-1]) * 0.5, u)
        target = np.where(sign == bank, grid[ids], target)
        width = np.where(sign == bank, span[ids], width)
    offset = (target - u).clip(-8, 8)
    envelope = (
        ease((86 - lateral) / 42)
        * ease((105 - u) / 54)
        * ease((u + 155) / 39)
        * ease(a / 13)
    )
    envelope *= ease((125 - y) / 42)
    crest = np.exp(-0.5 * (offset / (0.46 * width)) ** 2)
    # Keep the photographed broad wave. Narrow crests only displace
    # a small component transverse to it.
    lift = (3.1 * crest - 1.05) * envelope
    comb = 0.33 * offset * envelope
    delta[..., 1] += (lift * dy + comb * dz) / r
    delta[..., 2] += (lift * dz - comb * dy) / r
    return delta * scale


def separate(host, g, seed=17, *, field=None):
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
    profiles = crown_crests(host, field, scale) if long else None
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
            delta = arch(host, a, scale, phase[sl], profiles)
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
    return {
        "bank_sweep": bool(long),
        "tested": len(ids),
        "accepted": accepted,
        "crests": [{"center": c.tolist(), "width": w.tolist()} for c, w in profiles]
        if profiles
        else [],
    }


def part_roots(host, points):
    root = points[:, 0]
    side = host.side(root)
    eligible = (abs(side) < 0.08 * host.width) & (root[:, 1] < host.center[1])
    return eligible & (root[:, 2] >= host.part[0, 0]) & (root[:, 2] <= host.part[-1, 0])


def launch(host, data, seed=71):
    """Set a shallow Darboux departure on the existing bank, retaining roots."""
    p = data["points"]
    rows = np.flatnonzero(part_roots(host, p))
    if not len(rows):
        return {"corrected": 0}
    q = p[rows].copy()
    n = host.normals(data["host"][rows])
    k = min(8, p.shape[1] - 1)
    root = q[:, 0].copy()
    sign = np.where(host.side(root) >= 0, 1.0, -1.0)
    length = arc(q[:, : k + 1])
    from .strand_binding import unit

    # Estimate the outgoing slope outside the first compressed edge.
    heading = unit(q[:, min(k, 4)] - root)
    outward = np.zeros_like(n)
    outward[:, 0] = sign
    tangent = heading + 0.45 * outward
    tangent[:, 0] = sign * np.maximum(0.32, sign * tangent[:, 0])
    tangent = unit(tangent - (n * tangent).sum(1, keepdims=True) * n)
    angle = np.deg2rad(np.random.default_rng(seed).uniform(20.8, 27.5, len(rows)))[
        :, None
    ]
    direction = tangent * np.cos(angle) + n * np.sin(angle)
    scale = host.width / 146
    run = length[:, 1:].clip(max=18 * scale)
    desired = root[:, None] + direction[:, None] * run[..., None]
    weight = ease(
        (length[:, [-1]] - length[:, 1:])
        / (length[:, [-1]] - length[:, [1]]).clip(1.0e-5)
    )
    weight *= ease((23 * scale - length[:, 1:]) / (17 * scale))
    weight[:, 0] = 1
    q[:, 1 : k + 1] += (desired - q[:, 1 : k + 1]) * weight[..., None]
    # Do not fold a returning shaft back through the center to meet an
    # unrelated bank. Crossing candidates are filtered before sampling.
    good = ~host.bad(q, data["radii"][rows], data["host"][rows])
    p[rows[good]] = q[good]
    return {"tested": len(rows), "corrected": int(good.sum())}


def outward(host, p):
    """Reject root-side switches inside the proximal bank."""
    rows = np.flatnonzero(part_roots(host, p))
    path = p[rows]
    side = host.side(path)
    crossed = (side * side[:, [0]] < 0) & (arc(path) <= 0.18 * host.width)
    keep = np.ones(len(p), bool)
    keep[rows[crossed.any(1)]] = False
    return keep


def choose_banks(host, data):
    """Sample the seam from naturally outward-going paths on each side."""
    keep = outward(host, data["points"])
    return {k: a[keep] for k, a in data.items()}


def seam_support(host, g, seed=348):
    """Stagger diagonal root fans in thin sections, with no part underpasses."""
    from .fiber_families import hairpins
    from .strand_binding import unit

    rows = np.flatnonzero(part_roots(host, g["points"]))
    if not len(rows):
        return {"accepted": 0}
    p = g["points"][rows]
    r = g["radii"][rows].copy()
    scale = host.width / 146
    root = p[:, 0]
    x = host.side(root) / scale
    z = (root[:, 2] - host.part[0, 0]) / scale
    sign = np.where(x >= 0, 1.0, -1.0)
    # A subset of follicles turns along the part before fanning away.
    # Use a wider fan at the hairline and a tighter one around the whorl.
    rng = np.random.default_rng(seed)
    k = min(p.shape[1], 11)
    dist = arc(p[:, :k]) / scale
    w = ease((6 - abs(x)) / 4.5) * ease((z - 5) / 24)
    n = host.normals(g["host"][rows])
    tangent = np.zeros_like(n)
    tangent[:, 0] = sign * rng.uniform(0.04, 0.38, len(p))
    tangent[:, 2] = np.where(rng.random(len(p)) < 0.5, -1, 1)
    tangent = unit(tangent - (tangent * n).sum(1, keepdims=True) * n)
    direction = unit(p[:, 1] - root)
    angle = np.deg2rad(rng.uniform(21, 27, len(p)))[:, None]
    along = tangent * np.cos(angle) + n * np.sin(angle)
    strength = w * rng.uniform(0.20, 1.15, len(p)).clip(0, 1)
    delta = along - direction
    feather = ease((17 - dist) / 13) * ease((dist[:, [-1]] - dist) / 7)
    proposal = p.copy()
    proposal[:, :k] += (
        scale * (dist * strength[:, None] * feather)[..., None] * delta[:, None]
    )
    # Re-establish the selected departure angle after changing azimuth.
    first = proposal[:, 1] - root
    axis = unit(first - n * (first * n).sum(1, keepdims=True))
    proposal[:, 1] = root + np.linalg.norm(first, axis=1, keepdims=True) * (
        axis * np.cos(angle) + n * np.sin(angle)
    )
    side = host.side(proposal[:, :k]) * sign[:, None]
    proposal[:, 1:k, 0] += sign[:, None] * np.maximum(0.08 * scale - side[:, 1:], 0)
    # Restore proximal density up to the lock's own physical radius.
    shaft = np.percentile(r, 65, axis=1)
    gain = ease((9 - abs(x)) / 6) * ease((z - 3) / 22)
    r[:, :k] += (
        gain[:, None] * ease((15 - dist) / 9) * np.maximum(shaft[:, None] - r[:, :k], 0)
    )
    ok = ~host.bad(proposal, r, g["host"][rows]) & ~hairpins(proposal)
    g["points"][rows[ok]] = proposal[ok]
    g["radii"][rows[ok]] = r[ok]
    return {"tested": len(rows), "accepted": int(ok.sum())}


def curl_groups(host, g, seed=851):
    """Group visible compact curls by tangent and bending plane.

    Adjacent directions vote for the closest supported curl through each bend.
    The destination axes come from the trained graph. Root and tip weights
    preserve seating, free contours and low-density perimeter flyaways.
    """
    from scipy.spatial import cKDTree

    from .fiber_families import hairpins
    from .strand_binding import unit

    p = g["points"]
    s = host.width / 146
    t = unit(np.gradient(p, axis=1))
    rng = np.random.default_rng(seed)
    active = (~g["wisp"]) & (g["support"] > 0.17)
    candidates = np.flatnonzero(active)
    if not len(candidates):
        return {"accepted": 0}
    weights = g["support"][candidates] ** 2
    leaders = rng.choice(
        candidates,
        max(1, len(candidates) // 35),
        replace=False,
        p=weights / weights.sum(),
    )
    active[leaders] = False
    rows = np.flatnonzero(active)
    if not len(rows):
        return {"accepted": 0}
    centers = p[leaders].reshape(-1, 3) / s
    axes = t[leaders].reshape(-1, 3)
    tree = cKDTree(np.column_stack((centers, axes * 7)))
    q = p[rows].copy()
    # Align a window on each side of a fixed arc sample. Penalize lock
    # changes during a bend by blurring the attraction over several mm.
    for sl in np.array_split(np.arange(len(rows)), 1 + len(rows) // 3072):
        a = q[sl] / s
        u = t[rows[sl]]
        dist, ix = tree.query(
            np.concatenate([a[:, ::3], u[:, ::3] * 7], axis=2), workers=5
        )
        dx = centers[ix] - a[:, ::3]
        tangents = u[:, ::3]
        dx -= tangents * np.sum(dx * tangents, axis=2, keepdims=True)
        w = ease((8.5 - dist) / 5)
        pull = np.zeros_like(a)
        pull[:, ::3] = w[..., None] * dx
        length = arc(a)
        width = 4.3 / np.median(np.diff(length, axis=1)).clip(0.65, 2.7)
        shift = gaussian_filter1d(pull, width, axis=1) * 3
        aim = ease(length / 14) * (0.55 + 0.45 * ease((length[:, [-1]] - length) / 9))
        # Dense banks tolerate a stronger pull than sparse temple curls.
        crown = ease((host.center[1] / s - a[..., 1] + 15) / 55)
        q[sl] += s * (0.31 + 0.56 * crown)[..., None] * aim[..., None] * shift
    ok = ~host.bad(q, g["radii"][rows], g["host"][rows]) & ~hairpins(q)
    p[rows[ok]] = q[ok]
    # Release a sparse subset on the perimeter along its own measured
    # bend. Retain the tip tangent and the seated length, and avoid
    # widening the part where it meets the hairline.
    radial = unit(p - host.center)
    lateral = np.abs(p[:, 0, 0] - host.center[0]) > 0.25 * host.width
    edge = (p[:, 0, 2] > host.part[0, 0] + 15 * s) | lateral
    ids = np.flatnonzero(edge & (rng.random(len(p)) < np.where(lateral, 0.012, 0.004)))
    released = 0
    if len(ids):
        a = p[ids]
        d = arc(a) / s
        axis = unit(np.gradient(a, axis=1))
        outward = radial[ids] - axis * np.sum(radial[ids] * axis, axis=2, keepdims=True)
        bend = gaussian_filter1d(a, 1.7, axis=1) - gaussian_filter1d(a, 6.7, axis=1)
        movement = 8 * s * gaussian_filter1d(outward, 5, axis=1) + 1.4 * bend
        weight = ease(d / 46) * ease((d[:, [-1]] - d + 9) / 22)
        trial = (a + movement * weight[..., None]).astype("f4")
        good = ~host.bad(trial, g["radii"][ids], g["host"][ids]) & ~hairpins(trial)
        p[ids[good]] = trial[good]
        g["radii"][ids[good]] *= 0.69
        g["wisp"][ids[good]] = True
        released = int(good.sum())
    return {
        "tested": len(rows),
        "leaders": len(leaders),
        "accepted": int(ok.sum()),
        "released": released,
    }


def lining(host, g, seed=137):
    """Give the sparse seam a shallow, longitudinal layer of real shaft material.

    Slide entire families together, preserving the center's bank and a
    submillimeter channel. Reject the entire proposal on any invalid member.
    """
    from .fiber_families import family_index, hairpins
    from .strand_binding import unit

    rows, link = family_index(g)
    p = g["points"]
    s = host.width / 146
    root = p[rows, 0]
    z = (root[:, 2] - host.part[0, 0]) / np.ptp(host.part[:, 0])
    side = host.side(root) / s
    rng = np.random.default_rng(seed)
    thin = ease((z - 0.06) / 0.22) * ease((0.88 - z) / 0.3)
    bins = np.linspace(0, 1, 40)
    count = gaussian_filter1d(
        np.histogram(z[abs(side) < 8], bins)[0].astype(float), 1.3
    )
    density = np.interp(z, 0.5 * (bins[:-1] + bins[1:]), count)
    low = ease(1 - density / max(1.0, np.percentile(count, 80)))
    spread = (abs(side) < 6.5 + 8 * low) & (
        rng.random(len(rows)) < thin * (0.5 + 0.38 * low)
    )
    inner = spread & (root[:, 1] < host.center[1])
    # Loose, low forehead loops get their own outward direction.
    fringe = (z < 0.28) & (abs(side) < 39) & (root[:, 1] < host.center[1])
    work = np.flatnonzero(inner | fringe)
    if not len(work):
        return {"accepted": 0}
    k = min(32, p.shape[1])
    q = p[rows[work], :k]
    n = host.normals(g["host"][rows[work]])
    r = root[work]
    sign = np.where(side[work] >= 0, 1.0, -1.0)
    d = arc(q) / s
    a = np.deg2rad(rng.uniform(21.5, 26.5, len(q)))
    along = np.zeros_like(n)
    along[:, 2] = np.where(rng.random(len(q)) < 0.5, -1.0, 1.0)
    along[:, 0] = -sign * np.minimum(0.69, abs(side[work]) / 6.0)
    tangent = unit(along - (along * n).sum(1, keepdims=True) * n)
    v = tangent * np.cos(a)[:, None] + n * np.sin(a)[:, None]
    path = r[:, None] + s * d[..., None] * v[:, None]
    # Follow the measured meridian, including any lateral drift.
    # Shingle a progressively wider strip of each sparse bank. Avoid
    # concentrating every strand on one bright longitudinal ridge.
    gap = rng.uniform(0.08, 0.93, len(q))
    band = abs(side[work])
    gap += rng.uniform(0.15, 0.85, len(q)) * np.maximum(band - 3, 0)
    travel = np.maximum(8, 1.55 * (band - gap))
    lateral = gap[:, None] + (band - gap)[:, None] * ease(1 - d / travel[:, None])
    path[..., 0] += s * lateral * sign[:, None] - host.side(path)
    offset = (path - q) * inner[work, None, None] * ease((26.0 - d) / 14.0)[..., None]
    offset[:, 0] = 0
    u = q + offset
    x = host.side(u) / s
    front = (u[..., 2] - host.part[0, 0]) / s
    loose = ease((6 - front) / 22) * ease((27 - abs(x)) / 15) * ease((d - 6) / 16)
    move = np.zeros_like(u)
    move[..., 0] = sign[:, None] * loose * 14
    move[..., 1] = -loose * 6
    move[..., 2] = loose * 7
    offset += gaussian_filter1d(move, 1.7, axis=1) * ease((d - 4) / 12)[..., None]
    offset *= ease((d[:, [-1]] - d) / 10)[..., None]
    offset[:, 0] = 0
    changed = np.max(np.linalg.norm(offset, axis=2), axis=1) > 0.04
    local = np.full(len(rows), -1)
    local[work[changed]] = np.flatnonzero(changed)
    members = np.flatnonzero(local[link] >= 0)
    if not len(members):
        return {"accepted": 0}
    ids = local[link[members]]
    trial = p[members].copy()
    trial[:, :k] += offset[ids]
    bad = host.bad(trial, g["radii"][members], g["host"][members]) | hairpins(trial)
    bad |= ~outward(host, trial)
    exit_angle = (
        unit(trial[:, 1] - trial[:, 0]) * host.normals(g["host"][members])
    ).sum(1)
    bad |= inner[work[ids]] & ((exit_angle < 0.29) | (exit_angle > 0.55))
    keep = np.bincount(ids[bad], minlength=len(q)) == 0
    good = keep[ids]
    p[members[good]] = trial[good]
    return {
        "families": int(changed.sum()),
        "accepted": int((keep & changed).sum()),
        "members": int(good.sum()),
    }
