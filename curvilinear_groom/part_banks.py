"""Keep the two banks of a part independent, from the traced routes to the roots.

A route traced over the crown can start on one side of the part and leave on
the other. The shaft was measured, the hidden start was not. Root such a route
where it crosses the part, so nothing passes over the open line.
"""

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter1d,
)
from scipy.spatial import cKDTree

from .face_frame import displace
from .fiber_families import hairpins
from .optical_depth import ease, unit
from .raycast import cast
from .rod_geometry import distances, respace, smooth, turns, upsample


def crown(host, p):
    """Stations above the scalp between the two ends of the part line."""
    return (
        (p[..., 1] < host.center[1] - 0.12 * host.width)
        & (p[..., 2] > host.part[0, 0] - 4)
        & (p[..., 2] < host.part[-1, 0])
    )


def crossings(host, p):
    """Last station before each path leaves the part for good, or -1."""
    s = host.side(p)
    swap = (s[:, 1:] * s[:, :-1] < 0) & crown(host, p)[:, 1:]
    k = swap.shape[1]
    return np.where(swap.any(1), k - 1 - swap[:, ::-1].argmax(1), -1)


def zigzag(host, z, rng, amplitude=(0.25, 0.65), spacing=(5.0, 10.0)):
    """Irregular lateral wander of the seam in mm, continuous along the part."""
    start, end = host.part[0, 0] - 12, host.part[-1, 0] + 12
    knots = [start]
    while knots[-1] < end:
        knots.append(knots[-1] + rng.uniform(*spacing))
    turn = np.where(np.arange(len(knots)) % 2, 1, -1) * rng.uniform(
        *amplitude, len(knots)
    )
    i = np.clip(np.searchsorted(knots, z) - 1, 0, len(knots) - 2)
    a, b = np.asarray(knots)[i], np.asarray(knots)[i + 1]
    return turn[i] + (turn[i + 1] - turn[i]) * ease((z - a) / (b - a))


def seat(host, x, z, reach=30.0):
    """Drop points at (x, z) onto eligible scalp triangles."""
    top = host.v[:, 1].min() - reach
    origin = np.column_stack((x, np.full(len(x), top), z))
    face, bary, depth = cast(host.scene, origin, np.tile([0.0, 1, 0], (len(x), 1)))
    origin[:, 1] += np.where(face >= 0, depth, 0)
    ok = (face >= 0) & (host.cell[face] >= 0) & (bary >= 0).all(1)
    return ok, face, bary, origin


def strays(host, p, way=1, *, lean=50.0, edge=20.0, ahead=16.0):
    """Station where a route that follows the part finally leaves it.

    Hair at an open part falls to its side. A trace that first runs along the
    line has overshot its follicle, which lies next to the place where the
    shaft leaves the line or, for the longest ones, at its end. `way` is 1 for
    routes that run back and -1 for those that run to the forehead. Returns -1
    for every other route.
    """
    s = host.side(p)
    row = np.arange(len(p))
    z = way * p[..., 2]
    away = (abs(s) > edge) | (z > (way * host.part[:, 0]).max() - 5)
    away[:, 0] = False
    at = np.where(away.any(1), away.argmax(1), -1)
    run = z[row, at] - z[:, 0]
    ok = (at > 0) & crown(host, p[:, 0]) & (abs(s[:, 0]) < edge)
    ok &= run > np.maximum(ahead, np.tan(np.deg2rad(lean)) * abs(s[row, at]))
    ok &= p[row, at, 1] < host.center[1] - 0.12 * host.width
    return np.where(ok, at, -1)


def reroot(host, out, ids, i, hit, x, z):
    """Start routes at new follicles below (x, z) and ease into the shaft."""
    ok, face, bary, root = seat(host, x, z)
    ids, i, hit, root = ids[ok], i[ok], hit[ok], root[ok]
    for j, k in enumerate(ids):
        tail = np.vstack((hit[j], out["points"][k, i[j] + 1 :]))
        tail = respace(tail[None], out["points"].shape[1])[0]
        arc = np.r_[0, distances(tail[None])[0].cumsum()]
        drop = root[j] - hit[j]
        span = np.clip(3 * np.linalg.norm(drop) + 12, 15, 48)
        tail += (1 - ease(arc / min(span, 0.7 * arc[-1])))[:, None] * drop
        out["points"][k] = tail
    out["host"][ids] = face[ok]
    out["bary"][ids] = bary[ok]
    return len(ids)


def open_part(host, routes, rng, *, depth=(0.6, 5.0)):
    """Re-root every route that passes over the part at its last crossing.

    Only the first few centimetres change, easing from the new root into the
    measured shaft. Routes behind the whorl keep their natural spiral. Routes
    that run along the line start where they leave it instead.
    """
    out = {k: v.copy() for k, v in routes.items()}
    moved = 0
    p = out["points"].astype(float)
    at = crossings(host, p)
    ids = np.flatnonzero((at >= 0) & (at < p.shape[1] - 4))
    if len(ids):
        i = at[ids]
        q, r = p[ids, i], p[ids, i + 1]
        a, b = host.side(q), host.side(r)
        hit = q + (r - q) * (a / (a - b))[:, None]
        # Denser with distance from the line, so the opening stays clear.
        away = depth[0] + (depth[1] - depth[0]) * np.sqrt(rng.random(len(ids)))
        x = np.interp(hit[:, 2], *host.part.T) + np.sign(b) * away
        moved += reroot(host, out, ids, i, hit, x, hit[:, 2])
    for way in (1, -1):
        p = out["points"].astype(float)
        at = strays(host, p, way)
        ids = np.flatnonzero(at >= 0)
        if not len(ids):
            continue
        q = p[ids, at[ids]]
        z = way * p[ids, :, 2]
        away = abs(host.side(q))
        # Leave at a natural angle, or spread out just before the end.
        goal = way * q[:, 2] - away * np.tan(np.deg2rad(rng.uniform(0, 42, len(ids))))
        last = (way * host.part[:, 0]).max() - 5 - 17 * rng.random(len(ids)) ** 1.5
        goal = np.maximum(np.minimum(goal, last), z[:, 0])
        i = (z < goal[:, None]).argmin(1).clip(1) - 1
        hit = p[ids, i]
        side = np.sign(host.side(q))
        most = np.clip(abs(host.side(hit)), 2.0, 12.0)
        gap = depth[0] + (most - depth[0]) * np.sqrt(rng.random(len(ids)))
        x = np.interp(hit[:, 2], *host.part.T) + side * gap
        moved += reroot(host, out, ids, i, hit, x, hit[:, 2])
    return (out, moved) if moved else (routes, 0)


def hold_banks(host, points, *, clearance=4.5, fade=26.0):
    """Keep fitted shafts on their own side of the open part.

    The image fits move guides freely. Next to the line, give a shaft that
    drifted back across just enough room to clear it. The detour fades along
    the shaft, so its lower part stays where it was measured, and it ends well
    before the crown. Hair behind the part rises across the middle and forms one
    dome. Held apart there, it would leave a dip between two humps. Height above
    the scalp is kept.
    """
    s = host.side(points)
    arc = np.c_[np.zeros(len(points)), distances(points).cumsum(1)]
    # Where a shaft ends up decides, not a small detour close to its root.
    window = (arc > 35) & (arc < 120)
    lean = np.where(window, s, 0).sum(1)
    bank = np.where(abs(lean) > 1e-6, np.sign(lean), np.sign(s[:, 0]))[:, None]
    bank[bank == 0] = 1
    limit = 1 + (clearance - 1) * ease(arc / 14)
    miss = (limit - s * bank).clip(0, 2 * clearance) * crown(host, points)
    # The highest scalp below the line is the top of the head.
    z = np.linspace(host.part[0, 0], host.part[-1, 0], 129)
    line = seat(host, np.interp(z, *host.part.T), z)[3][:, 1]
    top = z[line <= line.min() + 1e-6].max()
    miss *= ease((top + 6 - points[..., 2]) / (0.2 * host.width))
    # A root on the far side is moved with its follicle, not dragged across.
    miss *= ease((24 - abs(s[:, :1])) / 12)
    # Widen before smoothing, so a narrow dip still gets its full correction.
    push = maximum_filter1d(miss, 5, axis=1)
    keep = np.exp(-np.diff(arc, axis=1) / fade)
    for k in range(1, push.shape[1]):
        push[:, k] = np.maximum(push[:, k], push[:, k - 1] * keep[:, k - 1])
    push = gaussian_filter1d(push, 2.4, axis=1) * ease(arc / 6)
    moved = points.copy()
    moved[..., 0] += push * bank
    at = np.nonzero((push > 0.3) & crown(host, points) & crown(host, moved))
    if len(at[0]):
        old, _, _, was = seat(host, points[at][:, 0], points[at][:, 2])
        new, _, _, now = seat(host, moved[at][:, 0], moved[at][:, 2])
        drop = np.zeros(points.shape[:2])
        drop[at] = np.where(old & new, now[:, 1] - was[:, 1], 0)
        moved[..., 1] += gaussian_filter1d(drop, 3.0, axis=1) * ease(arc / 6)
    return moved


def even_banks(host, points, *, reach=66.0, limit=13.0, fine=2.5, broad=15.0):
    """Close wide bare streaks between the shafts of one bank.

    The photographs guide only what they show, so a stretch of the part can be
    left with too few shafts and show the scalp far from the line. At growing
    distance from the part, slide the shafts along it until their count varies
    slowly. Bunches narrower than `fine` mm are locks and stay as they are.
    """
    away = abs(host.side(points))
    sign = np.sign(np.median(host.side(points)[:, 1:24], axis=1))
    top = crown(host, points - [0, 0, 6.0])
    levels = np.arange(3.0, reach, 3.0)
    start, stop = host.part[0, 0] - 12, host.part[-1, 0] + 12
    bins = np.linspace(start, stop, 1 + round(stop - start))
    move = np.zeros(points.shape[:2])
    for bank in (-1, 1):
        rows = np.flatnonzero((sign == bank) & top[:, :24].any(1))
        if len(rows) < 40:
            continue
        shifts = np.zeros((len(levels), len(bins)))
        for i, level in enumerate(levels):
            past = away[rows] > level
            at = past.argmax(1)
            use = past.any(1) & top[rows, at]
            z = points[rows[use], at[use], 2]
            if use.sum() < 20:
                continue
            count = np.histogram(z, bins)[0].astype(float)
            before, after = (
                np.r_[0, gaussian_filter1d(count, s, mode="nearest").cumsum()]
                + 1e-3 * bins
                for s in (fine, broad)
            )
            before, after = ((a - a[0]) / (a[-1] - a[0]) for a in (before, after))
            shifts[i] = np.interp(before, after, bins) - bins
        shifts = gaussian_filter1d(shifts.clip(-limit, limit), 1.2, axis=0)
        shifts *= ease((reach - levels) / 24)[:, None]
        u = np.interp(away[rows], levels, np.arange(len(levels)))
        v = np.interp(points[rows, :, 2], bins, np.arange(len(bins)))
        move[rows] = map_coordinates(shifts, [u, v], order=1)
    arc = np.c_[np.zeros(len(points)), distances(points).cumsum(1)]
    move = gaussian_filter1d(move * top * ease((reach - away) / 24), 2.0, axis=1)
    out = points.copy()
    # The follicle stays where it is.
    out[..., 2] += move * ease(arc / 9)
    return out


# Where the crown is seen from: above, and tilted to each side of that.
SIGHT = unit(
    np.float64([[0, -1, 0], [0, -1, -0.8], [0, -1, 0.7], [-0.6, -1, 0], [0.6, -1, 0]])
)


def thin_places(host, points, radii, spots, *, cell=0.6):
    """Optical depth of hair over each spot of scalp, in the thinnest direction."""
    t = (np.arange(4)[:, None] + 0.5) / 4
    mid = (points[:, :-1, None] * (1 - t) + points[:, 1:, None] * t).reshape(-1, 3)
    area = np.repeat(distances(points) * 2 * radii[:, :-1] / 4, 4)
    near = crown(host, mid - [0, 0, 6.0])
    mid, area = mid[near], area[near]
    depth = []
    for look in SIGHT:
        u = unit(np.cross(look, [0.0, 0.0, 1.0]))
        frame = np.stack((u, np.cross(look, u)), 1)
        flat, at = mid @ frame, spots @ frame
        low = at.min(0) - 3
        size = np.ceil((at.max(0) + 3 - low) / cell).astype(int)
        i = np.floor((flat - low) / cell).astype(int)
        ok = ((i >= 0) & (i < size)).all(1)
        total = np.bincount(
            np.ravel_multi_index(i[ok].T, size), area[ok], minlength=size.prod()
        )
        total = gaussian_filter(total.reshape(size) / cell**2, 0.8)
        depth.append(map_coordinates(total, ((at - low) / cell - 0.5).T, order=1))
    return np.min(depth, 0)


def crowded(host, points, *, cell=4.0, below=0.1):
    """Mean density of the hair around each hair, zero for hair near the top."""
    p = points[:, ::4].astype(float)
    low = p.min((0, 1))
    i = ((p - low) / cell).astype(int)
    size = i.max((0, 1)) + 1
    flat = np.ravel_multi_index(np.moveaxis(i, 2, 0), size)
    step = distances(p).mean(1)
    many = np.bincount(flat.ravel(), np.repeat(step, p.shape[1]), size.prod())
    many = gaussian_filter(many.reshape(size), 0.7).ravel()[flat]
    under = p[..., 1] > host.center[1] - below * host.width
    return (many * under).mean(1) * under[:, p.shape[1] // 2 :].all(1)


def on_part(host, p, width=1.5):
    """Rows of the shafts that lie on or above the open part line."""
    first, last = host.part[0, 0], host.part[-1, 0]
    u = (p[..., 2] - first) / (last - first)
    on = (abs(host.side(p)) < width) & (u > 0) & (u < 0.95)
    return (on & crown(host, p)).any(1)


def on_outline(host, p, *, deep=2.5):
    """Rows of the shafts that come within `deep` mm of the surface over the crown."""
    from .photo_locks import Envelope

    shape = Envelope(p, np.asarray(host.center, float))
    q = p[:, ::2]
    place, far, _ = shape.unroll(q)
    return ((far > shape.limit(place) - deep) & crown(host, q)).any(1)


def cover_bare(
    host, groom, rng, *, reach=40.0, depth=3.0, rounds=9, pull=8.0, lend=0, before=()
):
    """Draw a few neighboring hairs over thin places beside the part.

    Finishing gathers hairs into locks and can open a hole that shows the scalp
    from some side. Follicles stay in place, and a hair that would touch the skin
    or bend too sharply moves less or not at all. Returns the number of chosen
    hairs and the thin area in mm2 before and after.

    With `lend`, no neighbor moves. Up to that many hairs from the densest places
    below become second hairs of the follicles beside the gap, the rows `before`
    ahead of all others. A hair that covers a thin place itself or forms the outline
    of the crown is not lent, and
    hairs on the part line get no second hair and none moves onto it.
    """
    from .fiber_finish import relax_bends

    points, step = groom["points"], 0.6
    rows = np.flatnonzero(~(groom["wisp"] | groom["fine"] | groom["extended"]))
    side = np.r_[np.arange(-reach, -3, step), np.arange(3 + step, reach, step)]
    z = np.arange(host.part[0, 0] + 5, host.part[-1, 0] - 6, step)
    side, z = (a.ravel() for a in np.meshgrid(side, z))
    fits, face, _, spots = seat(host, np.interp(z, *host.part.T) + side, z)
    fits &= crown(host, spots)
    spots, normal = spots[fits], host.normals(face[fits])
    # Hair lies on this part of the head within the first stations.
    arc = np.c_[np.zeros(len(rows)), distances(points[rows]).cumsum(1)]
    k = int(np.clip((arc < 110).sum(1).max() + 2, 8, points.shape[1]))
    width = 2 * float(np.median(groom["radii"][rows, 2]))
    still, area = np.ones(len(rows), bool), []
    spare = np.zeros(0, int)
    if lend:
        p = points[rows, :k].astype(float)
        seen = thin_places(host, p, groom["radii"][rows, :k], spots)
        poor = cKDTree(spots[seen < 1.5 * depth])
        far = poor.query(p[:, ::2], distance_upper_bound=6.0)[0]
        outer = on_outline(host, p)
        useful = np.isfinite(far).any(1) | outer
        before = np.setdiff1d(before, rows[outer])
        dense = rows[np.argsort(-crowded(host, points[rows]))]
        dense = dense[~np.isin(dense, before) & ~np.isin(dense, rows[useful])]
        spare = np.r_[before.astype(int), dense][:lend]
        still[np.isin(rows, spare)] = False
        # Second hairs on the line itself would close the part.
        still[on_part(host, p) | (abs(host.side(p[:, 0])) < 2.5)] = False
        used = 0
    for turn in range(rounds + 1):
        p = points[rows, :k].astype(float)
        seen = thin_places(host, p, groom["radii"][rows, :k], spots)
        area.append(float((seen < 0.5 * depth).sum() * step**2))
        lack = (depth - seen).clip(0) * (seen < 0.8 * depth)
        # One hair closes a strip as wide as itself over about 8 mm.
        count = int(lack.sum() * step**2 / (8 * width))
        if turn == rounds or count < 5:
            break
        # Nobody moves twice, or a hair could wander across the bank.
        reachable = crown(host, p - [0, 0, 6.0]) & (arc[:, :k] > 5) & still[:, None]
        owner, station = np.nonzero(reachable)
        # Take hair from well covered places only.
        cover = seen[cKDTree(spots).query(p[owner, station])[1]]
        rich = cover > 1.3 * depth
        owner, station = owner[rich], station[rich]
        if len(owner) < 100:
            break
        goal = rng.choice(len(spots), count, p=lack / lack.sum())
        want = spots[goal] + rng.uniform(-0.6, 0.6, (count, 3)) * step
        near = cKDTree(p[owner, station]).query(want, k=48)[1]
        # A random one of the nearest hairs, so no neighbor is emptied.
        pick = near[np.arange(count), rng.integers(0, 48, count)]
        ok = np.linalg.norm(p[owner[pick], station[pick]] - want, axis=1) < pull + 4
        first = np.unique(owner[pick[ok]], return_index=True)[1]
        pick, want, n = pick[ok][first], want[ok][first], normal[goal[ok][first]]
        r, at = owner[pick], station[pick]
        shift = want - p[r, at]
        shift -= (shift * n).sum(1, keepdims=True) * n
        length = np.linalg.norm(shift, axis=1, keepdims=True)
        shift *= np.minimum(1, pull / length.clip(1e-6))
        # A second hair keeps beside its neighbor, a moved one returns.
        off = arc[r] - arc[r, at, None]
        size = np.where((off > 0) & bool(lend), 45.0, 11.0)
        window = np.exp(-0.5 * (off / size) ** 2) * ease(arc[r] / 7)
        q0 = points[rows[r]].astype("f4")
        shift = relax_bends(q0, (window[..., None] * shift[:, None]).astype("f4"))
        still[r] = False
        r = rows[r]
        if lend:
            more = min(len(r), len(spare) - used)
            into, source = spare[used : used + more], r[:more]
            q0, shift, used = q0[:more], shift[:more], used + more
            for value in groom.values():
                # A constant shared by all hairs is one read-only row.
                own = np.ndim(value) and len(value) == len(points)
                if own and value.flags.writeable:
                    value[into] = value[source]
            r = into
        for part in (1.0, 0.6):
            q = q0 + part * shift
            q[:, 0] = q0[:, 0]
            good = (turns(q).max(1) < 14.9) & ~hairpins(q)
            if lend:
                good &= ~on_part(host, q[:, :k])
            i = np.flatnonzero(good)
            good[i] = ~host.bad(q[i], groom["radii"][r[i]], groom["host"][r[i]])
            points[r[good]] = q[good]
            r, q0, shift = r[~good], q0[~good], shift[~good]
        if lend and used == len(spare):
            break
    count = used if lend else int((~still).sum())
    return {"hairs": count, "thin_mm2": [area[0], area[-1]]}


def crown_dip(host, points, *, spread=0.4, bin_mm=3.0, layer=60):
    """Depth in mm of the deepest dip in the top of the hair, seen from the front.

    Combed hair closes over the head in one convex dome. Compare the height of the
    solid hair in every column with the convex hull of all columns. The highest
    `layer` stations of a column are flyaways and do not count.
    """
    p = points[points[..., 1] < host.center[1]]
    edges = np.arange(-spread, spread + 1e-6, bin_mm / host.width) * host.width
    column = np.digitize(p[:, 0] - host.center[0], edges) - 1
    at, height = [], []
    for c in range(len(edges) - 1):
        y = p[column == c, 1]
        if len(y) > 2 * layer:
            at.append(0.5 * (edges[c] + edges[c + 1]))
            height.append(-np.partition(y, layer)[layer])
    hull = []
    for q in zip(at, height, strict=True):
        while len(hull) > 1 and (
            (hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1])
            >= (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0])
        ):
            hull.pop()
        hull.append(q)
    if len(hull) < 2:
        return 0.0
    return float((np.interp(at, *np.transpose(hull)) - height).max())


def layer_roots(host, points, rng, *, copies, density=3.0, band=16.0, reach=85.0):
    """Give the hair next to the part follicles at a natural density.

    A photograph shows every visible hair starting at the line, so traced roots
    pile up there twenty times denser than hair grows. In a real head only the
    top layer grows beside the part. What lies below it is rooted farther out,
    under that layer. Go through the shafts from the top down and let each one
    start at the first place along its own path that still has room, or behind
    that path, as hair around the forehead comes from farther back.

    Returns the new paths, the moved rows and their scalp triangles.
    """
    p = points.astype(float)
    root = p[:, 0].copy()
    s = host.side(root)
    near = crown(host, root - [0, 0, 6.0]) & (abs(s) < band)
    rows = np.flatnonzero(near)
    empty = np.empty(0, int)
    if not len(rows):
        return points, empty, empty
    arc = np.c_[np.zeros(len(rows)), distances(p[rows]).cumsum(1)]
    stops, behind = (
        a.ravel()
        for a in np.meshgrid(np.arange(0.0, reach, 3.5), [0, 6, 12, 18], indexing="ij")
    )
    first = np.argsort(stops + 2 * behind, kind="stable")
    stops, behind = stops[first], behind[first]
    path = np.stack(
        [
            np.stack([np.interp(stops, a, q[:, k]) for k in range(3)], 1)
            for a, q in zip(arc, p[rows], strict=True)
        ]
    )
    # Every candidate seat of a shaft lies on the scalp below or behind it.
    spot = path + behind[None, :, None] * np.array([0, 0, 1.0])
    flat = spot.reshape(-1, 3)
    ok, _, _, seats = seat(host, flat[:, 0], flat[:, 2])
    ok, seats = ok.reshape(path.shape[:2]), seats.reshape(path.shape)
    height = np.where(ok, seats[..., 1] - path[..., 1], np.inf)
    away = host.side(spot) * np.sign(s[rows])[:, None]
    # A deeper drop would pull the dome down beside the part.
    ok &= (height < 14) & (away > 1) & (stops < 0.4 * arc[:, -1:])
    level = np.where(np.isfinite(height), height, 0) * (behind == 0)
    zone = (behind == 0) & (stops > 16) & (stops < 34)
    high = level[:, zone].mean(1)
    order = np.argsort(-(high + rng.normal(0, 1.5, len(rows))))
    size = 6.0
    room = density * np.pi * size**2 / copies
    taken = cKDTree(root[~near])
    count = np.zeros(ok.shape)
    count[ok] = taken.query_ball_point(seats[ok], size, return_length=True)
    placed = np.empty((0, 3))
    choice = np.zeros(len(rows), int)
    for i in order:
        full = count[i].copy()
        if len(placed):
            gap = seats[i][:, None] - placed[None]
            full += (np.einsum("ijk,ijk->ij", gap, gap) < size**2).sum(1)
        load = np.where(ok[i], full / room, np.inf)
        free = np.flatnonzero(load < 1)
        choice[i] = free[0] if len(free) else load.argmin()
        if np.isfinite(load[choice[i]]):
            placed = np.vstack((placed, seats[i, choice[i]]))
    move = np.flatnonzero(choice > 0)
    ids, out = rows[move], {"points": p.copy()}
    out["host"] = np.full(len(p), -1)
    out["bary"] = np.zeros((len(p), 3))
    i = np.array(
        [np.searchsorted(arc[m], stops[choice[m]], "right") - 1 for m in move], int
    )
    hit = path[move, choice[move]]
    # Independent seats around the shaft, or roots would line up below it.
    aim = spot[move, choice[move]] + rng.normal(0, 0.9, (len(ids), 3))
    reroot(host, out, ids, i, hit, aim[:, 0], aim[:, 2])
    ids = ids[out["host"][ids] >= 0]
    return out["points"].astype(points.dtype), ids, out["host"][ids]


def open_banks(host, chart, g, seed, settled, rng, *, copies):
    """Hold the fitted guides on their banks and re-root them in natural layers.

    Returns the guides with matching copies of the routes and their root data.
    """
    settled = even_banks(host, hold_banks(host, settled))
    settled, rows, face = layer_roots(host, settled, rng, copies=copies)
    g, seed = dict(g), dict(seed)
    ids = seed["ids"][rows]
    g["points"], g["host"] = g["points"].copy(), g["host"].copy()
    g["points"][ids, 0], g["host"][ids] = settled[rows, 0], face
    normal, feather = seed["normal"].copy(), seed["feather"].copy()
    normal[rows] = host.normals(face)
    feather[rows] = chart.feather(settled[rows, 0])
    seed |= {"normal": normal, "feather": feather}
    return settled, g, seed, len(rows)


def root_locks(host, groom, rng, *, width=(3.5, 7.5), band=14.0, lift=(0.7, 2.4)):
    """Let the hair beside the part leave the skin in separate raised locks.

    Follicles stay where they are. Between the skin and the measured shaft, hair
    that leaves side by side draws together and arches up, with an open gap to the
    next lock. Without it, single hairs fan out evenly and lie like felt.
    """
    points = groom["points"]
    root = points[:, 0].astype(float)
    s = host.side(root)
    free = ~(groom["wisp"] | groom["fine"] | groom["extended"])
    free &= (abs(s) < band) & crown(host, root)
    grid = np.arange(0.0, 46.0)
    total = np.zeros(len(points), bool)
    for bank in (-1, 1):
        rows = np.flatnonzero(free & (np.sign(s) == bank))
        if len(rows) < 40:
            continue
        p = points[rows].astype(float)
        arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)]
        lane = np.stack(
            [
                np.stack([np.interp(grid, a, q[:, k]) for k in range(3)], 1)
                for a, q in zip(arc, p, strict=True)
            ]
        )
        # Hairs that run side by side a centimetre out belong together.
        along = lane[:, 13, 2]
        knots = [along.min() - rng.uniform(0, width[0])]
        while knots[-1] < along.max():
            knots.append(knots[-1] + rng.uniform(*width))
        lock = np.searchsorted(knots, along) - 1
        size = np.bincount(lock, minlength=len(knots)).clip(1)
        middle = np.zeros((len(knots), len(grid)))
        np.add.at(middle, lock, lane[..., 2])
        middle = gaussian_filter1d(middle / size[:, None], 2.0, axis=1)
        # A soft wander keeps neighboring gaps from running parallel.
        bend = np.sin(grid / rng.uniform(9, 15, (len(knots), 1)) + rng.uniform(0, 6))
        middle += rng.uniform(-0.9, 0.9, (len(knots), 1)) * bend
        # Thin places have no hair to spare for a gap.
        dense = size / np.diff(np.r_[knots, knots[-1] + width[1]]) / 60
        firm = rng.uniform(0.5, 0.8, len(knots)) * dense.clip(0.15, 1)
        firm = firm[lock, None]
        hold = firm * ease(grid / 11) * (1 - ease((grid - 17) / 28))
        aside = hold * (middle[lock] - lane[..., 2])
        half = 0.5 * np.diff(np.r_[knots, knots[-1] + width[1]])[lock, None]
        round_ = (1 - ((lane[..., 2] - middle[lock]) / half) ** 2).clip(0, 1)
        tall = rng.uniform(*lift, len(knots))[lock, None]
        up = tall * round_ * ease(grid / 9) * (1 - ease((grid - 13) / 30))
        aside, up = (
            np.stack([np.interp(a, grid, v) for a, v in zip(arc, m, strict=True)])
            for m in (aside, up)
        )
        up[arc > grid[-1]] = aside[arc > grid[-1]] = 0
        normal = host.normals(groom["host"][rows])
        moved = p + up[..., None] * normal[:, None]
        moved[..., 2] += aside
        moved = moved.astype(points.dtype)
        good = ~host.bad(moved, groom["radii"][rows], groom["host"][rows])
        good &= turns(moved).max(1) < 14.9
        points[rows[good]] = moved[good]
        total[rows[good]] = True
    return int(total.sum())


def feather_front(host, groom, rng, *, count=200, reach=24.0, clump=5):
    """Let short hairs at the front end of the part lie out onto the forehead.

    A growth mask ends in a sharp edge. Turn a few hairs of the densest first
    row into baby hairs of mixed length. They fan forward from the opening and
    curl back to their own side in small pointed groups.
    """
    points = groom["points"]
    root = points[:, 0].astype(float)
    s = host.side(root)
    free = ~(groom["wisp"] | groom["fine"] | groom["extended"])
    free &= (abs(s) < reach) & crown(host, root + [0, 0, 4.0])
    free &= root[:, 2] < host.part[0, 0] + 25
    rows = np.flatnonzero(free)
    if len(rows) < 6 * count:
        return 0
    # The hairline recedes to the sides, so measure from its local front.
    slot = np.clip((s[rows] + reach) // 4, 0, 2 * reach // 4 - 1).astype(int)
    line = np.full(slot.max() + 1, np.inf)
    np.minimum.at(line, slot, root[rows, 2])
    gap = root[rows, 2] - line[slot]
    weight = ease((5.5 - gap) / 5) * (0.2 + np.exp(-((s[rows] / 9) ** 2)))
    if (weight > 0).sum() < 2 * count:
        return 0
    seeds = rng.choice(rows, count // clump, replace=False, p=weight / weight.sum())
    near = cKDTree(root[rows]).query(root[seeds], k=8 * clump)[1]
    pick = np.stack([rng.choice(a, clump, replace=False) for a in near])
    pick, first = np.unique(rows[pick], return_index=True)
    family = first // clump
    m, n = len(pick), len(seeds)
    side = np.sign(s[seeds] + 1e-3 * rng.normal(size=n))
    aim = 8 + 62 * abs(s[seeds]) / reach + rng.normal(0, 20, n)
    curl = rng.uniform(15, 105, n)
    size = np.exp(rng.normal(np.log(15), 0.36, n)).clip(7, 28)
    aim = np.deg2rad(aim[family] + rng.normal(0, 6, m))
    curl = np.deg2rad(curl[family] + rng.normal(0, 10, m))
    size = size[family] * rng.uniform(0.75, 1.1, m)
    side = side[family]
    steps = 15
    x = root[pick]
    normal = host.normals(groom["host"][pick])
    lane, normals = [x], [normal]
    for j in range(steps - 1):
        turn = aim + curl * j / (steps - 1)
        front = unit(tangent([0.0, 0.5, -1.0], normal))
        across = unit(tangent([1.0, 0.0, 0.0], normal)) * side[:, None]
        way = front * np.cos(turn)[:, None] + across * np.sin(turn)[:, None]
        q = x + way * (size / (steps - 1))[:, None]
        face, _, depth = cast(host.scene, q + 10 * normal, -normal)
        hit = (face >= 0) & (abs(depth - 10) < 6)
        x = q + np.where(hit, 10 - depth, 0)[:, None] * normal
        fresh = np.where(hit[:, None], host.normals(np.maximum(face, 0)), normal)
        normal = unit(0.5 * normal + 0.5 * fresh)
        lane.append(x)
        normals.append(normal)
    lane, normals = np.stack(lane, 1), np.stack(normals, 1)
    u = np.linspace(0, 1, steps)[None]
    height = rng.uniform(0.5, 2.2, (m, 1))
    lift = height * (1 - np.exp(-u * size[:, None] * 0.6 / height)) + 0.12 * (u > 0)
    k = points.shape[1]
    path = lane + lift[..., None] * normals
    # Hairs of one group meet, or each would be too thin to be seen at all.
    _, own, many = np.unique(family, return_inverse=True, return_counts=True)
    mean = np.zeros((len(many), steps, 3))
    np.add.at(mean, own, path)
    mean = (mean / many[:, None, None])[own]
    join = 0.93 * ease(u[..., None] * size[:, None, None] / 7)
    p = smooth(path + join * (mean - path), 0.8)
    p = respace(upsample(p, k), k)
    p[:, 0] = root[pick]
    p = p.astype(points.dtype)
    t = np.linspace(0, 1, k)
    radius = groom["radii"][pick, :1] * rng.uniform(0.75, 1.0, (m, 1))
    radius = 0.006 + (radius - 0.006) * (1 - ease((t - 0.35) / 0.65))
    good = ~host.bad(p, radius.astype("f"), groom["host"][pick])
    good &= turns(p).max(1) < 14.9
    pick = pick[good]
    points[pick] = p[good]
    groom["radii"][pick] = radius[good]
    groom["fine"][pick] = True
    # They no longer belong to the hair that was opened at the outline.
    for key in ("outer", "curly_tip", "release", "halo_votes", "reach_mm"):
        if key in groom:
            groom[key][pick] = 0
    return len(pick)


def tangent(v, n):
    v = np.broadcast_to(np.asarray(v, float), n.shape)
    return v - (v * n).sum(-1, keepdims=True) * n


def clear_part(host, groom, *, width=1.5, back=0.45):
    """Move shafts off the part line where they lie across it.

    Every shaft goes to the side on which it lies further on. The line stays
    `width` mm open to each side, a third less at its two ends. The hindmost
    `back` of the line, seen at a low angle, gets half as much again. Returns the
    number of moved hairs and the rows that still lie on the line.
    """
    points = groom["points"]
    keep = ~(groom["wisp"] | groom["fine"])
    near = crown(host, points[:, 0]) & (abs(host.side(points[:, 0])) < 30)
    rows = np.flatnonzero(keep & near)
    p = points[rows].astype(float)
    arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)]
    side = host.side(p)
    row = np.arange(len(p))
    later = side[row, np.argmin(abs(arc - 16), axis=1)]
    way = np.where(later >= 0, 1.0, -1.0)
    first, last = host.part[0, 0], host.part[-1, 0]
    u = ((p[..., 2] - first) / (last - first)).clip(0, 1)
    wide = width * (1 - 0.35 * np.exp(-((u / 0.08) ** 2)))
    wide *= 1 + 0.5 * ease((u - (1 - back)) / 0.15)
    wide *= 1 - ease((u - 0.93) / 0.07)
    low = host.v[host.t[host.cell >= 0]].min((0, 1))[1]
    lies = (p[..., 1] < low + 60) & crown(host, p) & (arc < 40)
    short = (wide - side * way[:, None]).clip(0, 6) * lies * ease(arc / 2.5)
    short = gaussian_filter1d(short, 1.5, axis=1, mode="nearest")
    move = np.zeros_like(p)
    move[..., 0] = short * way[:, None]
    some = short.max(1) > 0.05
    moved = displace(groom, host, rows[some], move[some])
    left = abs(host.side(points[rows])) < 0.6 * wide
    return moved, rows[(left & lies & (u > 0.5)).any(1)]
