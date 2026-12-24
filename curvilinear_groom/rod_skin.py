"""Root-bound transported microbundles and independently released fine fibers."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .fiber_families import hairpins, transport_offset
from .optical_depth import ease, unit
from .raycast import cast
from .rod_fringe import comb_part, curl_tips, fringe_geometry, gather_ends, seat_nearby
from .rod_geometry import bend_admissible, distances, respace, smooth, turns, upsample
from .rod_halo import choose_singles, peel, release_families
from .strand_binding import triangle_feet


def local_planes(host, points):
    """Closest-surface normals for linearized bundle contact near the host."""
    q = points.reshape(-1, 3).astype(float)
    from scipy.spatial import cKDTree

    # Broad phase only. The farthest vertex distance on the largest
    # triangle bounds how much the vertex estimate can overstate a gap.
    side = np.linalg.norm(host.v[host.t] - host.v[np.roll(host.t, 1, axis=1)], axis=2)
    tree = cKDTree(host.v)
    # Oversized faces (e.g. a closing cap) need a separate broad phase.
    big = side.max(1) > 12
    keep = np.zeros(len(q), bool)
    if big.any():
        large = host.v[host.t[big]]
        keep = ((q >= large.min((0, 1)) - 8) & (q <= large.max((0, 1)) + 8)).all(1)
    keep |= np.isfinite(tree.query(q, distance_upper_bound=20, workers=3)[0])
    dist = np.full(len(q), 8.0, "f")
    normals = np.zeros_like(q, dtype="f")
    if not keep.any():
        return dist.reshape(points.shape[:2]), normals.reshape(points.shape)
    q = q[keep]
    ids = host.probe.query(host.vm, host.t, q[None] * 0.001)[0]
    face = host.normals(ids)
    feet = triangle_feet(q, host.v[host.t[ids]])[0]
    d = np.linalg.norm(q - feet, axis=1)
    signed = np.where((((q - feet) * face).sum(1) < 0) & (d < 4), -d, d)
    dist[keep] = signed
    normals[keep] = face
    return dist.reshape(points.shape[:2]), normals.reshape(points.shape)


def fair(points, ceiling=10):
    """Fair only offending bends. Final resolution still requires exact rejection."""
    x = points.copy()
    for sigma in (1.25, 1.95, 2.7, 3.5):
        bad = (turns(x) > ceiling).any(1)
        if not bad.any():
            break
        p = x[bad]
        a = np.pad(turns(p), ((0, 0), (1, 1)))
        w = maximum_filter1d((a > ceiling).astype("f"), int(7 * sigma) | 1, axis=1)
        w = gaussian_filter1d(w, sigma, axis=1)
        x[bad] = p + (smooth(p, sigma) - p) * w[..., None]
    return x


def frames(host, seed, model, settled):
    p = respace(smooth(settled, 1.25), settled.shape[1]).astype("f")
    p = fair(p)
    d, n = local_planes(host, p)
    arc = np.column_stack((np.zeros(len(p), "f"), distances(p).cumsum(1)))
    # The bundle's support plane is a local linearization. Move a guide
    # only where the exact triangle is inside its centerline clearance.
    wanted = np.minimum(0.15, arc * 0.28)
    lift = maximum_filter1d((wanted - d).clip(0, 3), 5, axis=1)
    p += gaussian_filter1d(lift, 1.0, axis=1)[..., None] * n * ease(arc / 4)[..., None]
    p = fair(p)
    d, n = local_planes(host, p)
    front = seed["normal"].astype("f")
    axis = transport_offset(p, front)
    tangent = unit(np.gradient(p, axis=1))
    roll = upsample(model["roll"], p.shape[1])[..., None]
    axis = (axis * np.cos(roll) + np.cross(axis, tangent) * np.sin(roll)).astype("f")
    # Directional disorder in the Gaussian field modulates local bending
    # around a more coherent long path or a succession of tight curls.
    rank = upsample(seed["rank"], p.shape[1]).astype("f")
    ratio = (arc[:, -1] / host.width).clip(0.4, 3)
    curl = 1 - ease((ratio - 0.63) / 0.85)
    spread = (0.035 + 0.15 * curl[:, None]) * (0.55 + 0.6 * ease((rank - 1.75) / 1.1))
    return {
        "p": p,
        "arc": arc,
        "d": d,
        "n": n,
        "axis": axis,
        "up": np.cross(axis, tangent),
        "spread": spread.astype("f"),
        "curl": curl,
    }


def follicles(host, g, ids, rng, scale, depart, curly, spacing=None):
    old = g["host"][ids]
    x = g["points"][ids, 0]
    n = host.normals(old)
    shift = rng.normal(size=x.shape)
    shift -= (shift * n).sum(1, keepdims=True) * n
    bank = (
        (abs(host.side(x)) < 7)
        & (x[:, 1] < host.center[1])
        & (x[:, 2] < host.part[-1, 0])
    )
    # Spread roots along the part to avoid periodically exposed tufts.
    shift[bank, 2] *= 2.6
    aim = x + unit(shift) * scale[:, None] * np.sqrt(rng.random((len(ids), 1)))
    if spacing is not None:
        axial = unit(np.array([0.0, 0.0, 1.0]) - n[:, 2:] * n)
        # Keep an uneven mixture of old and new seats, with a fixed
        # transition at the start of the part near the forehead.
        blend = ease((x[:, 2] - host.part[0, 0] - 1.5) / 12)
        blend *= (0.5 + 0.5 * np.tanh(shift[:, 0])) * 1.18
        aim += axial * (spacing * blend)[:, None]
    switch = bank & (host.side(aim) * host.side(x) < 0)
    aim[switch, 0] = x[switch, 0]
    # Opposing proximal directions can excavate a gap even on a densely
    # seeded scalp. Seat according to the outgoing bundle rather than the
    # displaced first sample. Stagger the launch in the seam direction.
    side = np.sign(depart[:, 0] - x[:, 0])
    seam = np.interp(aim[:, 2], *host.part.T)
    fan = bank & (abs(depart[:, 0] - x[:, 0]) > 4) & (abs(host.side(depart)) > 3)
    # Free curls need a broken part. Retain natural departures except
    # for the most oblique opposite-bank starts on that shorter path.
    if curly:
        fan &= (host.side(x) * host.side(depart) < 0) & (abs(host.side(x)) > 2.5)
    else:
        fan = bank & (abs(host.side(depart)) > 1)
    side = np.where(fan, np.sign(host.side(depart)), side)
    depth = abs(host.side(x))
    target = 0.18 + depth * 0.64
    desired = np.maximum(0.12, target + rng.normal(size=len(x)) * 0.85)
    if not curly:
        # Irregularly interlace near-bank seats. Opposite starts are
        # individual roots within 2.75 mm, never whole clumps or long
        # free bridges across the crown.
        desired = abs(0.15 + 0.78 * depth + rng.normal(size=len(x)) * 1.06)
        front = ease((host.part[0, 0] + 47 - aim[:, 2]) / 18)
        cross = (desired < 2.75) & (rng.random(len(x)) < 0.055 + 0.087 * front)
        desired[cross] *= -0.73
    aim[fan, 0] = (seam + side * desired)[fan]
    aim -= ((aim - x) * n).sum(1, keepdims=True) * n
    face, bary, t = cast(host.scene, aim + 2 * n, -n)
    ok = (
        (face >= 0)
        & (host.cell[face] >= 0)
        & (abs(t - 2) < (1.1 if spacing is not None else 0.45))
        & (bary >= 0).all(1)
        & ((host.normals(face) * n).sum(1) > 0.90)
    )
    # Do not collapse a rejected sample back to a duplicate follicle.
    face[~ok] = old[~ok]
    bary[~ok] = rng.dirichlet(np.ones(3), (~ok).sum())
    root = np.einsum("ij,ijk->ik", bary, host.v[host.t[face]])
    return face, bary, root, fan


def palette(g, model, ids, owners, rng, feather, wisp, stations):
    """Infer a bounded local value shift without baking the studio into roots."""
    value = model["color"].mean((1, 2))
    relative = (value[owners] / max(np.median(value), 0.01)).clip(0.6, 1.4)
    # Log-uniform diversity, with muted bundle-level optical modulation.
    gain = np.exp(rng.uniform(-0.56, 0.56, len(ids))) * relative**0.38
    mid = np.median(g["colors"], axis=0)
    colors = {}
    # Stabilize the very dark end of measured reflectance. Limit color
    # change to the same range as the fine pigment jitter.
    gain *= 0.76 + 0.24 * ease(np.array(mid.mean() / 0.022))
    for k in ("colors", "root_colors", "tip_colors"):
        c = np.median(g.get(k, g["colors"]), axis=0)
        colors[k] = (gain[:, None] * c.clip(0.0001, 1)).astype("f")
    colors["root_fade"] = np.full(len(ids), 0.36, "f")
    if not np.isfinite(mid).all():
        raise ValueError("Missing linear seed reflectance")
    radius = rng.uniform(0.028, 0.052, len(ids)) * feather + (
        1 - feather
    ) * rng.uniform(0.020, 0.026, len(ids))
    radius[wisp] = rng.uniform(0.018, 0.026, wisp.sum())
    t = np.linspace(0, 1, stations, dtype="f")
    taper = (1 - 0.17 * t) * (1 - ease((t - 0.80) / 0.20))
    colors["radii"] = (0.004 + (radius[:, None] - 0.004) * taper).astype("f")
    return colors


def skin(host, scalp, chart, g, seed, model, frame, owners, wisp, rng):
    ids = seed["ids"][owners]
    p, arc, d, n, u, v, spread = (
        frame[k][owners] for k in ("p", "arc", "d", "n", "axis", "up", "spread")
    )
    count, k = p.shape[:2]
    j = (arc < 16).sum(1).clip(1, k - 1)
    depart = p[np.arange(count), j]
    face, bary, root, fan = follicles(
        host,
        g,
        ids,
        rng,
        2.25 + 2.5 * (1 - seed["feather"][owners]),
        depart,
        frame["curly"],
        frame["spacing"][owners] if "spacing" in frame else None,
    )
    feather = chart.feather(root)
    # Independent control offsets in the transported cross-section. Short
    # and long scales are interpolated along the material coordinate.
    offset = np.zeros((count, k, 2), "f")
    for modes, weight in ((5, 0.95), (11, 0.48)):
        coeff = rng.normal(size=(count, modes, 2)).clip(-2, 2).astype("f")
        offset += upsample(coeff, k).astype("f") * weight
    tight = rng.uniform(0.62, 1.15, (count, 1)).astype("f")
    offset *= (tight * (0.36 + spread * 2.85))[..., None]
    move = offset[:, :, :1] * u + 0.55 * offset[:, :, 1:] * v
    # Preserve the free offset until the actual companions have been
    # chosen. Closed locks can still use their original pointed endings.
    loose = move.copy()
    # Keep terminal companions together through the last lower wave.
    if not frame["curly"]:
        move *= (
            1
            - 0.42
            * (~wisp)[:, None, None]
            * ease((arc / arc[:, -1:].clip(1) - 0.48) / 0.26)[..., None]
        )
    if "macro" in model:
        # A fitted microguide already carries the phase and curvature of the
        # ribbon. Narrow transverse spread through each pointed terminal tuft.
        fraction = arc / arc[:, -1:].clip(1)
        pin = ease((fraction - (0.62 if frame["curly"] else 0.72)) / 0.26)
        group = 1 - (0.18 if frame["curly"] else 0.12) * ease((arc - 12) / 22)
        loose *= group[..., None]
        pin[wisp] = 0
        move *= (group * (1 - 0.51 * pin))[..., None]
    release_delta = loose - move
    # Stagger the tips along their own terminal tangent.
    t = np.linspace(0, 1, k, dtype="f")
    taper = ease((t - 0.62) / 0.38) if frame["curly"] else ease((t - 0.82) / 0.18)
    tangent = unit(np.gradient(p, axis=1))
    stagger = rng.uniform(-1, 1, (count, 1, 1)).astype("f") * np.minimum(
        arc[:, -1, None, None] * 0.037, 8
    )
    move += tangent * taper[None, :, None] * stagger
    if wisp.any():
        # Release the end once, with no second anchor at the tip.
        a = arc[wisp]
        start = rng.uniform(0.28, 0.64, (len(a), 1)) * a[:, -1:]
        t0 = ((a - start) / (a[:, -1:] - start).clip(1.0e-6)).clip(0, 1)
        reach = (
            rng.uniform(3, 10, len(a))
            if frame["curly"]
            else rng.uniform(1.6, 4.5, len(a))
        )
        move[wisp] += peel(
            p[wisp], host.center, t0, reach, rng.uniform(-0.9, 0.9, len(a))
        )
    blend = ease(arc / np.minimum(arc[:, -1:] * 0.52, 16).clip(5))
    move = move * blend[..., None] + (root.astype("f") - p[:, 0])[:, None] * (
        1 - blend[..., None]
    )
    if "spacing" in frame:
        # Carry an along-part displacement into the neighboring shaft.
        # Pulling just the first station would make the guide double back.
        along = root.astype("f") - p[:, 0]
        along[:, 0] = 0
        follow = ease(arc / 13) * (1 - ease((arc - 13) / 23))
        move += (follow * fan[:, None])[..., None] * along[:, None]
    if fan.any():
        normal = host.normals(face[fan])
        side = np.sign(host.side(depart[fan]))
        forward = depart[fan] - root[fan]
        if "spacing" in frame:
            forward += 0.84 * along[fan]
        forward[:, 0] = side * np.maximum(abs(forward[:, 0]), 8.0)
        forward[:, 2] = 0.55 * forward[:, 2] + rng.normal(0, 2.75, len(side))
        if "spacing" in frame:
            corner = ease((host.part[0, 0] + 20 - root[fan, 2]) / 16)
            forward[:, 2] += 9 * corner
        forward -= (forward * normal).sum(1, keepdims=True) * normal
        theta = np.deg2rad(rng.uniform(17, 26, len(side)))[:, None]
        if not frame["curly"]:
            crossed = host.side(root[fan]) * side < 0
            theta[crossed] = np.deg2rad(rng.uniform(18, 33, (crossed.sum(), 1)))
        if "spacing" in frame:
            theta += np.deg2rad(5 * corner[:, None])
        tangent = unit(forward) * np.cos(theta) + normal * np.sin(theta)
        s = arc[fan]
        launch = root[fan, None] + s[..., None] * tangent[:, None]
        w = ease((24 - s) / 21)[..., None]
        move[fan] += w * (launch - p[fan] - move[fan])
        release_delta[fan] *= 1 - w
    surface = d + (move * n).sum(2)
    lift = (np.minimum(arc * 0.34, 0.15) - surface).clip(0, 3)
    spread_lift = gaussian_filter1d(maximum_filter1d(lift, 5, axis=1), 1.2, axis=1)
    move += n * (spread_lift * ease(arc / 3))[..., None]
    points = smooth(p + move, 0.85)
    if "spacing" in frame and fan.any():
        rough = fan & (turns(points[:, : min(k, 26)]).max(1) > 14)
        if rough.any():
            points[rough] = fair(points[rough], ceiling=12.5)
    points[:, 0] = root
    # No subsequent smoothing after the final radius-aware tests.
    colors = palette(g, model, ids, owners, rng, feather, wisp, k)
    extended = np.zeros(count, bool)
    ok = (
        bend_admissible(points, host.center, wisp & frame["curly"])
        & (bary >= 0).all(1)
        & ~hairpins(points)
    )
    ok[ok] &= ~host.bad(points[ok], colors["radii"][ok], face[ok])
    data = dict(
        points=points,
        host=face.astype("i4"),
        bary=bary.astype("f"),
        parent=owners.astype("i4"),
        _open=smooth(release_delta * blend[..., None], 0.85).astype("f"),
        wisp=wisp,
        fine=np.zeros(count, bool),
        extended=extended,
        contour=np.full(count, -1, "i4"),
        udim=scalp.udim[face],
        root_uv=np.einsum("bi,bij->bj", bary, scalp.uv[face]).astype("f"),
        **colors,
    )
    return {k: v[ok] for k, v in data.items()}, ok


def fringe(host, scalp, chart, g, seed, model, frame, rng, target):
    """Spend part of the same fixed strand budget on bound fine roots."""
    curly = frame["curly"]
    count = round(target * (0.047 if curly else 0.021))
    stations = frame["p"].shape[1]
    result = fringe_geometry(host, chart, rng, count, stations, curly=curly)
    if result is None:
        return None
    face, bary, points = result
    parent = seat_nearby(points[:, 0], frame["p"][:, 0], capacity=9)
    fine = np.ones(count, bool)
    colors = palette(
        g, model, seed["ids"][parent], parent, rng, np.zeros(count), fine, stations
    )
    radius = rng.uniform(0.018, 0.024, (count, 1))
    u = np.linspace(0, 1, stations)
    colors["radii"] = (0.004 + (radius - 0.004) * (1 - ease((u - 0.34) / 0.66))).astype(
        "f"
    )
    ok = (parent >= 0) & (turns(points).max(1) < 14.94) & ~hairpins(points)
    ok[ok] &= ~host.bad(points[ok], colors["radii"][ok], face[ok])
    data = dict(
        points=points,
        host=face.astype("i4"),
        bary=bary,
        parent=parent.astype("i4"),
        _open=np.zeros_like(points, dtype="f"),
        wisp=~fine,
        fine=fine,
        extended=~fine,
        contour=np.full(count, -1, "i4"),
        udim=scalp.udim[face],
        root_uv=np.einsum("bi,bij->bj", bary, scalp.uv[face]).astype("f"),
        **colors,
    )
    return {k: v[ok] for k, v in data.items()}


def trial_fibers(want, reserved, support, goal, step, rng):
    """Allocate new trials without excluding a full yet wisp-free bundle.

    Qualification may already have filled every core slot on a guide. A
    successful singleton on that guide replaces a core fiber at selection
    time. Failed trials never count toward the requested wisp quota.
    """
    num = want.copy() if step == 0 else (want * 1.6).astype(int).clip(0, 10)
    retry = step > 0 and reserved.sum() < goal
    active = np.flatnonzero(~reserved if retry else ((num > 0) & ~reserved))
    slots = min(len(active), max(0, round(1.38 * goal) - reserved.sum()))
    select = (
        rng.choice(
            active, slots, replace=False, p=support[active] / support[active].sum()
        )
        if slots
        else np.empty(0, int)
    )
    num[select] = np.maximum(1, num[select])
    owners = np.repeat(np.arange(len(num)), num)
    wisps = np.zeros(len(owners), bool)
    wisps[np.cumsum(num)[select] - 1] = True
    return owners, wisps


def synthesize(
    host,
    scalp,
    chart,
    g,
    seed,
    model,
    settled,
    *,
    target=94000,
    random_seed=318,
    views=None,
):
    """Spend the density budget only on qualified strands in distinct families."""
    rng = np.random.default_rng(random_seed)
    accent_rng = np.random.default_rng(random_seed + 1)
    curly = np.median(distances(settled).sum(1)) < 1.45 * host.width
    if not curly:
        settled = comb_part(host, chart, settled, accent_rng)
        settled = gather_ends(settled, np.random.default_rng(554))
    frame = frames(host, seed, model, settled)
    frame["curly"] = curly
    if not curly:
        from .rod_fringe import part_spacing

        frame["spacing"] = part_spacing(host, g["points"][seed["ids"], 0])
    plan = curl_tips(
        host,
        chart,
        frame["p"],
        np.random.default_rng(random_seed + 2),
        views=views,
        copies=target / len(settled),
        curly=curly,
        details=True,
    )
    count = len(settled)
    if not 0 < target <= count * 20:
        raise ValueError("A guide may carry at most twenty fibers")
    goal = round(target * (0.0175 if curly else 0.015))
    want = np.full(count, 20)
    accents = fringe(host, scalp, chart, g, seed, model, frame, accent_rng, target)
    parts = [accents] if accents is not None else []
    passes = []
    reserved = np.zeros(count, bool)
    outer = frame["p"][:, ::5]
    radial = np.linalg.norm(outer - host.center, axis=2)
    exposed = (radial - chart.sample(outer)[:, :, 0]) * (
        outer[:, :, 1] < host.center[1] + 0.2 * host.width
    )
    # Favor exterior paths over invisible wisps buried inside a lock.
    support = exposed.max(1).clip(2, 30)
    support *= 1 + 2 * (plan.votes > 0)
    for step in range(5):
        owners, wisps = trial_fibers(want, reserved, support, goal, step, rng)
        if not len(owners):
            break
        passed = 0
        for start in range(0, len(owners), 6144):
            b = slice(start, start + 6144)
            out, ok = skin(
                host, scalp, chart, g, seed, model, frame, owners[b], wisps[b], rng
            )
            parts.append(out)
            passed += int(ok.sum())
            reserved[out["parent"][out["wisp"]]] = True
        room = np.bincount(
            np.concatenate([a["parent"] for a in parts]), minlength=count
        ).clip(max=20)
        passes.append((len(owners), passed))
        print("Qualified", passes[-1], "capacity", room.sum(), flush=True)
        # Do not count excess singleton candidates towards core capacity.
        usable = room.sum() - max(0, reserved.sum() - goal)
        if usable >= target * 1.015 and reserved.sum() >= goal:
            break
        want = 20 - room
    if room.sum() < target or reserved.sum() < goal:
        raise ValueError(
            f"Insufficient qualified rods for requested density ({room.sum()}, {reserved.sum()} wisps)"
        )
    parent, wisp = (np.concatenate([a[k] for a in parts]) for k in ("parent", "wisp"))
    released, votes = choose_singles(
        frame["p"], parts, views, target / count, goal, rng
    )
    goal = len(released)
    start = np.bincount(parent[released], minlength=count)
    core = np.flatnonzero(~wisp)
    order = core[np.argsort(parent[core], kind="stable")]
    pop = np.bincount(parent[order], minlength=count)
    position = (
        np.arange(len(order))
        - np.repeat(np.cumsum(pop) - pop, pop)
        + start[parent[order]]
    )
    allowed = position < 20
    # Feather both count and radius. Keep light terminal hairs at the
    # anatomical edge, with no abrupt secondary density step.
    support = 0.29 + 0.71 * seed["feather"][parent[order]]
    if frame["curly"] and views:
        from .rod_support import marginal_support

        support *= marginal_support(frame["p"], views, target / count)[parent[order]]
    seam = abs(host.side(frame["p"][:, 0]))
    support *= 1 + 0.35 * ease((6 - seam[parent[order]]) / 5)
    priority = (position + rng.random(len(order))) / support
    fine = np.concatenate([a["fine"] for a in parts])
    priority[fine[order]] = -1
    pick = order[allowed][np.argsort(priority[allowed])[: target - goal]]
    if curly and views:
        from .rod_support import compare_siblings

        # Reprice individual, already qualified trajectories. Protect
        # a small nucleus of each supported arc and the fine fringe.
        gain = compare_siblings(parts, np.r_[released, pick], views)
        merit = priority * np.exp(-np.clip(5.5 * gain[order], -2.6, 1.6))
        protected = fine[order] | ((position < 5) & (plan.mode[parent[order]] == 2))
        merit[protected] = -1
        pick = order[allowed][np.argsort(merit[allowed])[: target - goal]]
    ids = np.sort(np.r_[released, pick])
    if len(ids) != target:
        raise ValueError("Insufficient qualified core fibers")
    output = {k: np.concatenate([a[k] for a in parts])[ids] for k in parts[0]}
    if "macro" in model:
        output["macro"] = model["macro"][output["parent"]]
    output["halo_votes"] = votes[ids]
    halo = release_families(
        output,
        host,
        frame["p"],
        plan,
        accent_rng,
        curly=curly,
        views=views,
        copies=target / count,
    )
    groups = np.bincount(output["parent"])
    return output, {
        "halo": halo,
        "qualified": passes,
        "retained": len(ids),
        "bundles": int((groups > 0).sum()),
        "max_bundle": int(groups.max()),
        "wisps": len(released),
        "fine": int(output["fine"].sum()),
        "extended": int(output["extended"].sum()),
    }
