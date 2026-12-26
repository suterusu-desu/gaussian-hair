"""Scalp potentials, part slots and curvature-matched launch corridors."""

from collections import defaultdict
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from .path_flux import arc, hermite, quota
from .scalp_uv import darboux
from .strand_binding import unit


class FlowBasin:
    """Surface gradient of distance from a part, optionally drawn to a sink."""

    def __init__(
        self, vertices, faces, bank_distance, sink=None, drift=(0, 0.65, 0.25)
    ):
        q = np.asarray(vertices, float)
        bank = np.asarray(bank_distance, float)
        phi = (
            bank + q @ drift
            if sink is None
            else 0.18 * bank - np.linalg.norm(q - sink, axis=1)
        )
        tri = q[faces]
        e = tri[:, 1:] - tri[:, :1]
        normal = np.cross(e[:, 0], e[:, 1])
        area = np.linalg.norm(normal, axis=1)
        if np.any(area < 1.0e-12):
            raise ValueError("Degenerate scalp face")
        self.faces = faces
        self.normals = unit(normal)
        rhs = phi[faces[:, 1:]] - phi[faces[:, :1]]
        coeff = np.linalg.solve(e @ e.transpose(0, 2, 1), rhs[..., None])
        self.gradient = (coeff * e).sum(1)
        self.smooth = np.zeros_like(q)
        np.add.at(self.smooth, faces, (self.gradient * area[:, None])[:, None])

    def direction(self, face, bary):
        n = self.normals[face]
        t = (self.smooth[self.faces[face]] * np.asarray(bary)[..., None]).sum(-2)
        t = t - n * (t * n).sum(-1, keepdims=True)
        return unit(
            np.where(
                (t * self.gradient[face]).sum(-1, keepdims=True) > 0,
                t,
                self.gradient[face],
            )
        )


def whorl(roots, normals, center, swirl=0.35):
    """Radial crown fallback with controllable handedness."""
    frame = darboux(normals, roots - center)
    return unit(frame[..., 0, :] + swirl * frame[..., 1, :])


def settle_launches(
    roots, normals, directions, targets, project, *, spacing=1.65, rings=2
):
    """Resolve local opposition by reseating in a golden-angle stencil.

    project(i, point) returns (seat, unit normal, launch) or None. It owns
    re-projection, bank and corridor checks. Return unresolved rows explicitly.
    """
    if spacing <= 0 or rings < 1:
        raise ValueError("Invalid stencil")
    x = np.array(roots, float)
    t = unit(np.asarray(directions, float))
    frame = darboux(normals, t)
    grid = defaultdict(set)

    def key(p):
        return tuple(np.floor(p / spacing).astype(int))

    for i, p in enumerate(x):
        grid[key(p)].add(i)

    def penalty(i, p, v):
        near = set()
        for offset in product((-1, 0, 1), repeat=3):
            near.update(grid.get(tuple(np.asarray(key(p)) + offset), ()))
        near.discard(i)
        against = [
            j for j in near if np.linalg.norm(x[j] - p) <= spacing and v @ t[j] < -0.24
        ]
        forward = float(unit(targets[i] - p) @ v)
        return len(against) + max(0, 0.747 - forward)

    angle = np.pi * (3 - np.sqrt(5))
    for i in range(len(x)):
        best = penalty(i, x[i], t[i])
        if not best:
            continue
        chosen = None
        for j in range(rings * 8):
            c = np.array([np.cos(j * angle), np.sin(j * angle)])
            candidate = project(i, x[i] + spacing * (1 + j // 8) * (c @ frame[i, :2]))
            if candidate is None:
                continue
            p, n, v = candidate
            v = unit(v)
            if v @ unit(n) <= 0.1:
                continue
            score = penalty(i, p, v)
            if score < best:
                best, chosen = score, (p, v)
                if score == 0:
                    break
        if chosen is not None:
            grid[key(x[i])].remove(i)
            x[i], t[i] = chosen
            grid[key(x[i])].add(i)
    return (
        x,
        t,
        np.asarray(
            [penalty(i, p, v) > 0 for i, (p, v) in enumerate(zip(x, t, strict=True))]
        ),
    )


def quintic(a, b, v0, v1, k0, k1, u):
    """Endpoint jets in normalized parameter units, broadcast over stations."""
    delta = b - a - v0 - 0.5 * k0
    dv = v1 - v0 - k0
    dk = k1 - k0
    c3 = 10 * delta - 4 * dv + 0.5 * dk
    c4 = -15 * delta + 7 * dv - dk
    c5 = 6 * delta - 3 * dv + 0.5 * dk
    return a + u * (v0 + u * (0.5 * k0 + u * (c3 + u * (c4 + u * c5))))


def roll_part_launch(path, normal, outward, *, span_mm=16.0, angle_deg=32.0):
    """Round a returning proximal stub while keeping the distal shaft fixed."""
    p = np.array(path, float)
    edge = np.diff(p, axis=0)
    t = unit(edge)
    n = unit(np.asarray(normal, float))
    side = unit(outward - n * (n @ outward))
    s = np.r_[0, np.cumsum(np.linalg.norm(edge, axis=1))]
    stop = np.searchsorted(s, span_mm)
    if stop >= len(edge) or stop < 2 or np.all(t[:stop] @ side >= 0):
        return p
    theta = np.deg2rad(angle_deg)
    launch = np.sin(theta) * n + np.cos(theta) * side
    cost = np.maximum(
        np.diff(s[: stop + 1]) / 5.2,
        np.arccos((t[:stop] * t[1 : stop + 1]).sum(1).clip(-1, 1)) / 0.38,
    )
    u = np.r_[0, cost.cumsum()] / cost.sum()
    p[:stop] = hermite(p[0], p[stop], s[stop] * launch, s[stop] * t[stop], u[:-1, None])
    return p


def dimensional_arch(host, g, field):
    """Quintic emergence with zero endpoint curvature at straight join edges."""
    return arch(host, g, field, curvature_match=True)


def stagger(points, radius):
    """Maximal separated centers in the longitudinal part coordinate."""
    # Greedy farthest insertion on a line, split at the nearest midpoint.
    # Input points are actual follicles rather than a regular grid.
    import heapq

    order = np.argsort(points, kind="stable")
    x = points[order]
    if not len(x):
        return order
    ids = [0]
    if x[-1] - x[0] < radius:
        return order[ids]
    ids.append(len(x) - 1)
    intervals = [(x[0] - x[-1], 0, len(x) - 1)]
    while intervals:
        _, i, j = heapq.heappop(intervals)
        if j - i < 2:
            continue
        k = np.searchsorted(x, (x[i] + x[j]) / 2)
        k = max(i + 1, min(j - 1, k))
        if min(x[k - 1] - x[i], x[j] - x[k - 1]) > min(x[k] - x[i], x[j] - x[k]):
            k -= 1
        if min(x[k] - x[i], x[j] - x[k]) >= radius:
            ids.append(k)
            heapq.heappush(intervals, (x[i] - x[k], i, k))
            heapq.heappush(intervals, (x[k] - x[j], k, j))
    return order[np.sort(ids)]


def lift_axis(host, field, roots, normals, tangent):
    """Local unoriented tensor, projected to the tangent plane of the bank."""
    result = tangent.copy()
    sign = host.side(roots)
    q = field["x"]
    bank = host.side(q)
    for s in (-1, 1):
        ids = np.flatnonzero(s * sign > 0)
        keep = np.flatnonzero(
            (bank * s > 0.03 * host.width) & (q[:, 1] < host.center[1])
        )
        if not len(ids) or len(keep) < 8:
            continue
        d, index = cKDTree(q[keep]).query(roots[ids], k=min(len(keep), 24))
        axis = field["direction"][keep[index]]
        n = normals[ids, None, :]
        a = axis - (axis * n).sum(2, keepdims=True) * n
        weight = (
            field["confidence"][keep[index]]
            * np.maximum(0, 1 - (d / (0.16 * host.width)) ** 2) ** 2
        )
        # Half of the observed trace is a chord-direction prior. Degenerate
        # tensors leave the original launch untouched.
        c = tangent[ids]
        tensor = np.einsum("nk,nki,nkj->nij", weight, a, a)
        tensor += (
            0.5
            * np.trace(tensor, axis1=1, axis2=2)[:, None, None]
            * c[:, :, None]
            * c[:, None, :]
        )
        values, basis = np.linalg.eigh(tensor)
        direction = basis[:, :, -1]
        direction *= np.sign((direction * c).sum(1))[:, None]
        good = (values[:, 2] - values[:, 1] > 1.0e-6) & (direction[:, 0] * s > 0)
        result[ids[good]] = direction[good]
    return result


def arch(host, g, field, *, curvature_match=False):
    """Staggered clamped micro-locks. Never move a follicle or a distal station."""
    p = g["points"]
    w = host.width
    root = p[:, 0]
    _x, y, z = root.T
    side = host.side(root)
    selected = (z >= host.part[0, 0]) & (z <= host.part[-1, 0]) & (y < host.center[1])
    selected &= abs(side) < 0.095 * w
    rows = np.flatnonzero(selected)
    if not len(rows):
        return {"proposed": 0, "accepted": 0}
    base = p[rows].copy()
    normal = host.normals(g["host"][rows])
    s = arc(base)
    # Pool both banks for coverage and offset the second bank by half a gap.
    seam = np.r_[0, np.linalg.norm(np.diff(host.part, axis=0), axis=1).cumsum()]
    depth = np.interp(z[rows], host.part[:, 0], seam)
    centers = depth[stagger(depth, 0.025 * w)]
    if len(centers) < 2:
        return {"proposed": 0, "accepted": 0}
    opposite = (centers[1:] + centers[:-1]) / 2
    near = np.empty(len(rows))
    for flag, seq in [(True, centers), (False, opposite)]:
        ids = (side[rows] < 0) == flag
        near[ids] = seq[np.abs(depth[ids, None] - seq).argmin(1)]
    strength = np.maximum(0.0, 1 - ((depth - near) / (0.025 * w)) ** 2) ** 2
    angle = np.deg2rad(24 + 11 * strength)
    # Pick the first knot beyond a physical arc-length target. Do not
    # replace the terminal edge or invent joins on very short curls.
    length = w * (0.24 + 0.065 * strength)
    stop = np.minimum((s < length[:, None]).sum(1), base.shape[1] - 2)
    i = np.arange(len(rows))
    end = base[i, stop]
    span = s[i, stop]
    chord = end - base[:, 0]
    projected = chord - normal * (normal * chord).sum(1, keepdims=True)
    tangent = unit(projected)
    tangent = lift_axis(host, field, base[:, 0], normal, tangent)
    launch = tangent * np.cos(angle[:, None]) + normal * np.sin(angle[:, None])
    arrive = unit(base[i, stop + 1] - end)
    t = np.clip(s / np.maximum(span[:, None], 1.0e-8), 0, 1)
    bridge = quintic if curvature_match else hermite
    jets = (0.0, 0.0) if curvature_match else ()
    q = bridge(
        base[:, :1],
        end[:, None],
        (span[:, None] * launch)[:, None],
        (span[:, None] * arrive)[:, None],
        *jets,
        t[:, :, None],
    )
    before = np.arange(base.shape[1]) < stop[:, None]
    trial = np.where(before[:, :, None], q, base).astype(base.dtype)
    bad = (span < length) | (stop < 4)
    # Test the new station samples on their original bank.
    bad |= np.any(before & (host.side(trial) * np.sign(side[rows, None]) < 0), axis=1)
    bad |= host.bad(trial, g["radii"][rows], g["host"][rows])
    p[rows[~bad]] = trial[~bad]
    return {
        "proposed": len(rows),
        "accepted": int((~bad).sum()),
        "centers": len(centers),
    }


def seam_slots(host, root, rng):
    """Sample only the missing area quota, with a finite exclusion distance."""
    w = host.width
    density = len(root) / host.area.sum()
    pitch = 0.027 * w
    part = host.part
    length = np.r_[0.0, np.linalg.norm(np.diff(part, axis=0), axis=1).cumsum()]

    def band(x):
        s = np.interp(x[:, 2], part[:, 0], length)
        dx = host.side(x)
        # Stagger the two banks half a cell in arc length.
        u = s / pitch + 0.5 * (dx > 0)
        center = abs(u - np.round(u))
        half = (0.4 + center * 2) / np.sqrt(density)
        ok = (
            (x[:, 1] < host.center[1])
            & (x[:, 2] > part[0, 0])
            & (x[:, 2] < part[-1, 0])
        )
        ok &= (abs(dx) > half) & (abs(dx) < w * 0.10)
        return ok, 2 * np.rint(u).astype(int) + (dx > 0)

    allowed, bins = band(host.centers)
    valid, original = band(root)
    n = max(bins.max(), original.max()) + 1
    budget = np.rint(
        density * np.bincount(bins[allowed], weights=host.area[allowed], minlength=n)
    ).astype(int)
    budget -= np.bincount(original[valid], minlength=n)
    choices = np.flatnonzero(allowed & (budget[bins] > 0))
    if not len(choices):
        return np.empty(0, int)
    # Weighted exponential race gives an area-proportional visit order.
    order = np.argsort(
        rng.exponential(size=len(choices)) / np.maximum(host.area[choices], 1.0e-12)
    )
    candidates = host.centers[choices]
    exclusion = 0.42 / np.sqrt(density)
    blocked = cKDTree(root).query(candidates)[0] < exclusion
    tree = cKDTree(candidates)
    take = []
    for j in order:
        b = bins[choices[j]]
        if blocked[j] or budget[b] <= 0:
            continue
        budget[b] -= 1
        take.append(host.eligible[choices[j]])
        blocked[tree.query_ball_point(candidates[j], exclusion)] = True
    return np.asarray(take, int)


def rebind(host, g, rng):
    """Exchange surplus follicles for staggered part slots with clamped joins."""
    w = host.width
    p = g["points"]
    root = p[:, 0]
    face = seam_slots(host, root, rng)
    if not len(face):
        return {"proposed": 0, "accepted": 0}
    target = host.v[host.t[face]].mean(1)
    normal = host.normals(face)
    side = np.sign(host.side(target))
    cell = host.cell[g["host"]]
    surplus = np.bincount(cell, minlength=len(host.measure)) - quota(
        host.measure, len(root)
    )
    # Only release roots above the area quota; after the new join all stations
    # including the chest section must be unchanged.
    join = min(p.shape[1] - 2, max(6, round(p.shape[1] * 0.12)))
    eligible = (root[:, 1] < host.center[1]) & (abs(host.side(root)) > 0.11 * w)
    eligible &= (surplus[cell] > 0) & (p[:, join, 1] < host.center[1] + 0.15 * w)
    rows = np.flatnonzero(eligible)
    # Prefer transverse endpoints with enough length for a gentle bend.
    arrival = unit(p[:, join + 1] - p[:, join])
    forward = np.column_stack([side, np.zeros((len(side), 2))])
    outward = unit(forward - normal * (forward * normal).sum(1, keepdims=True))
    from scipy.optimize import linear_sum_assignment

    # Draw at most the surplus in each patch. A donor participates once.
    selected = []
    for c in np.flatnonzero(surplus > 0):
        choices = rows[cell[rows] == c]
        selected.extend(rng.permutation(choices)[: surplus[c]])
    pool = np.asarray(selected, int)
    destination = np.full(len(face), -1, int)
    for s in (-1, 1):
        slots = np.flatnonzero(side == s)
        possible = pool[
            (host.side(root[pool]) * s > 0) & (host.side(p[pool, join]) * s > 0.10 * w)
        ]
        if not len(slots) or not len(possible):
            continue
        # Dummy columns enforce optional matching. Solve small dense blocks
        # of features before the exact rectangular assignment.
        cost = np.full((len(slots), len(possible) + len(slots)), 4.0, dtype=float)
        for a in range(0, len(slots), 96):
            sl = slots[a : a + 96]
            chord = p[possible, join] - target[sl, None]
            length = np.linalg.norm(chord, axis=2)
            direction = unit(chord)
            aligned = (arrival[possible] * direction).sum(2)
            transverse = (outward[sl, None] * direction).sum(2)
            value = (1 - aligned) + (1 - transverse) + ((length / w - 0.35) / 0.25) ** 2
            value[(aligned < -0.10) | (transverse < 0.25) | (length > w * 0.65)] = 5.0
            cost[a : a + len(sl), : len(possible)] = value
        left, right = linear_sum_assignment(cost)
        use = right < len(possible)
        destination[slots[left[use]]] = possible[right[use]]
    hit = destination >= 0
    rows = destination[hit]
    if not len(rows):
        return {"proposed": len(face), "accepted": 0}
    start = target[hit]
    end = p[rows, join]
    n = normal[hit]
    chord = end - start
    tangent = unit(chord - n * (chord * n).sum(1, keepdims=True))
    scale = np.linalg.norm(chord, axis=1, keepdims=True) * 1.12
    launch = unit(tangent + 0.55 * n)
    t = np.linspace(0, 1, join + 1)[None, :, None]
    trial = p[rows].copy()
    trial[:, :join] = hermite(
        start[:, None],
        end[:, None],
        (scale * launch)[:, None],
        (scale * arrival[rows])[:, None],
        t[:, :join],
    )
    keep = (host.side(trial[:, :join]) * side[hit, None] > 0).all(1)
    keep &= ~host.bad(trial, g["radii"][rows], face[hit])
    p[rows[keep]] = trial[keep]
    g["host"][rows[keep]] = face[hit][keep]
    g["bary"][rows[keep]] = 1 / 3
    return {"proposed": len(face), "matched": len(rows), "accepted": int(keep.sum())}


def pair_crossings(host, g):
    """Exchange opposing distal routes only as a jointly valid pair.

    Preserve face, seat and shaft population. Match on the curved seam,
    normalized station lengths and caliber. Return unmatched routes untouched.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    p = g["points"]
    w = host.width
    _x, y, z = p[:, 0].T
    signed = host.side(p[:, 0])
    near = (abs(signed) < 0.095 * w) & (y < host.center[1])
    near &= (z >= host.part[0, 0]) & (z <= host.part[-1, 0])
    idx = np.flatnonzero(near)
    if not len(idx):
        return {"pairs": 0}
    u = arc(p[idx])
    side = np.sign(signed[idx])
    bank = host.side(p[idx]) * side[:, None]
    cross = ((u < 0.16 * w) & (bank < 0)).any(1)
    # Join at a comparable arc length, with old shaft stations after that point.
    j = np.minimum((u < 0.30 * w).sum(1), p.shape[1] - 2)
    cross &= (
        (j >= 4)
        & (u[np.arange(len(idx)), j] >= 0.30 * w)
        & (bank[np.arange(len(idx)), j] < -0.04 * w)
    )
    left, right = [np.flatnonzero(cross & (side == s)) for s in (-1, 1)]
    if not len(left) or not len(right):
        return {"pairs": 0}
    features = np.column_stack(
        [
            z[idx],
            y[idx],
            abs(signed[idx]),
            w * g["radii"][idx, 0],
            u[np.arange(len(idx)), j],
            j * 0.004 * w,
        ]
    )
    # The dummy assignment costs one quarter width. No long jumps.
    distance = cdist(features[left], features[right]) / w
    a, b = linear_sum_assignment(
        np.column_stack([distance, np.full((len(left), len(left)), 0.25)])
    )
    match = b < len(right)
    pair = np.column_stack([left[a[match]], right[b[match]]])
    if not len(pair):
        return {"pairs": 0}
    local = pair.ravel()
    rows = idx[local]
    donor = pair[:, ::-1].ravel()
    q = p[idx[donor]].copy()
    stop = j[donor]
    s = u[donor]
    i = np.arange(len(q))
    length = s[i, stop, None]
    end = q[i, stop]
    start = p[rows, 0]
    normal = host.normals(g["host"][rows])
    tangent = unit(end - start)
    tangent = unit(tangent - normal * (normal * tangent).sum(1, keepdims=True))
    launch = unit(tangent + 0.56 * normal)
    out = unit(q[i, stop + 1] - end)
    transition = quintic(
        start[:, None],
        end[:, None],
        (launch * length)[:, None],
        (out * length)[:, None],
        0.0,
        0.0,
        np.minimum(s / length, 1.0)[..., None],
    )
    early = np.arange(q.shape[1]) < stop[:, None]
    q[early] = transition[early]
    r = g["radii"][idx[donor]].copy()
    r += (g["radii"][rows, 0] - r[:, 0])[:, None] * (1 - np.minimum(s / length, 1)) ** 2
    valid = ~host.bad(q, r, g["host"][rows])
    valid &= (r > 0).all(1)
    valid &= ~((host.side(q) * side[local, None] < 0) & (arc(q) < 0.24 * w)).any(1)
    both = np.repeat(valid.reshape(-1, 2).all(1), 2)
    p[rows[both]] = q[both]
    g["radii"][rows[both]] = r[both]
    return {"pairs": len(pair), "accepted": int(both.sum() // 2)}
