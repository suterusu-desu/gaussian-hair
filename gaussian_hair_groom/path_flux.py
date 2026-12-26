"""Discrete path transport and root attachment in mm, +Y down, +Z posterior."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, eye, hstack
from scipy.spatial import cKDTree

from gaussian_hair_groom.hair_groom import strand_shape
from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh, cast
from gaussian_hair_groom.strand_binding import unit


def quota(weights, total):
    """Largest remainders with a stable tie break."""
    a = np.asarray(weights, float)
    if (
        a.ndim != 1
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.sum() <= 0
        or total < 0
    ):
        raise ValueError("Invalid measure")
    real = total * a / a.sum()
    result = np.floor(real).astype(int)
    result[np.argsort(result - real, kind="stable")[: total - result.sum()]] += 1
    return result


def transport(
    source, demand, lower, upper, costs, penalty=(1.0, 2.0), stock_limit=None
):
    """Integer min-cost flow with elastic marginals, hard stock and route caps."""
    n, m = lower.shape
    total = int(np.sum(source))
    if (
        total != np.sum(demand)
        or np.any(lower < 0)
        or np.any(lower > upper)
        or not lower.sum() <= total <= upper.sum()
        or any(np.any(a != np.round(a)) for a in (source, demand, lower, upper))
    ):
        raise ValueError("Infeasible stock or non-integral capacities")
    # Bulk edges i->j. Signed slack edges couple each side to its own
    # reservoir; the reservoirs have no net supply.
    i, j = np.nonzero(upper)
    k = len(i)
    incidence = coo_matrix(
        (np.ones(2 * k), (np.r_[i, n + j], np.tile(np.arange(k), 2))), shape=(n + m, k)
    )
    equal = hstack([incidence, eye(n + m), -eye(n + m)]).tolil()
    equal.resize((n + m + 1, k + 2 * (n + m)))
    equal[-1, :k] = 1
    prices = np.repeat(penalty, [n, m])
    cost = np.r_[costs[i, j], prices, prices]
    bounds = np.zeros((len(cost), 2))
    bounds[:, 1] = total
    bounds[:k] = np.column_stack([lower[i, j], upper[i, j]])
    if stock_limit is not None:
        cap = np.asarray(stock_limit)
        if cap.shape != (n,) or np.any(cap < 0) or np.any(cap != np.round(cap)):
            raise ValueError("Expected nonnegative integer patch limits")
        bounds[k : k + n, 0] = np.maximum(0, source - cap)
        bounds[k + n + m : k + n + m + n, 1] = np.maximum(0, cap - source)
    result = linprog(
        cost,
        A_eq=equal.tocsr(),
        b_eq=np.r_[source, demand, total],
        bounds=bounds,
        method="highs-ds",
    )
    if not result.success or np.max(abs(result.x - np.rint(result.x))) > 1e-5:
        raise ArithmeticError("Transport has no certified integral solution")
    plan = np.zeros((n, m), int)
    plan[i, j] = np.rint(result.x[:k]).astype(int)
    if plan.sum() != total or (plan < lower).any() or (plan > upper).any():
        raise ArithmeticError("Capacity check failed")
    if stock_limit is not None and (plan.sum(1) > cap).any():
        raise ArithmeticError("Source cap exceeded")
    return plan


def crossing(p, height):
    """First downward passage, not nearest vertex. Invalid rows have no passage."""
    edge = (p[:, :-1, 1] < height) & (p[:, 1:, 1] >= height)
    i = np.flatnonzero(edge.any(1))
    j = edge[i].argmax(1)
    a = p[i, j]
    delta = p[i, j + 1] - a
    q = a + delta * ((height - a[:, 1]) / delta[:, 1])[:, None]
    return i, q


def hermite(a, b, da, db, u):
    """Clamped minimizer of integrated squared acceleration on [0,1]."""
    return (
        a + (b - a) * u**2 * (3 - 2 * u) + da * u * (1 - u) ** 2 - db * u**2 * (1 - u)
    )


def arc(p):
    return np.column_stack(
        [np.zeros(len(p)), np.linalg.norm(np.diff(p, axis=1), axis=-1).cumsum(1)]
    )


def ease(u):
    t = np.clip(u, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sectors(q, center):
    return (q[:, 0] > center[0]).astype(int) + 2 * (q[:, 2] >= center[2])


def shell_flux(field, center, height, pitch):
    """One representative per occupied cell, integrated through a transverse slab."""
    q = field["x"]
    rows = np.flatnonzero(abs(q[:, 1] - height) <= 2 * pitch)
    if not len(rows):
        return None
    _, index = np.unique(
        np.floor((q[rows] - center) / pitch), axis=0, return_inverse=True
    )
    index = index.ravel()
    votes = abs(field["direction"][rows, 1]) / np.bincount(index)[index]
    return np.bincount(sectors(q[rows], center), weights=votes, minlength=4)


def partitions(points, n):
    """Farthest point sampling for a coarse Voronoi quadrature."""
    keep = [int(np.argmin(points[:, 1]))]
    dist = np.full(len(points), np.inf)
    for _ in range(min(n, len(points)) - 1):
        delta = points - points[keep[-1]]
        dist = np.minimum(dist, np.einsum("ij,ij->i", delta, delta))
        if not dist.max():
            break
        keep.append(int(dist.argmax()))
    return cKDTree(points[keep])


@dataclass
class Host:
    v: np.ndarray
    t: np.ndarray
    eligible: np.ndarray
    excluded: np.ndarray
    part: np.ndarray
    probe: object

    def __post_init__(self):
        self.scene = EmbreeScene()
        self.handle = TriangleMesh(
            self.scene,
            np.ascontiguousarray(self.v, "f4"),
            np.ascontiguousarray(self.t, "i4"),
        )
        tri = self.v[self.t[self.eligible]]
        self.centers = tri.mean(1)
        a, b, c = tri.transpose(1, 0, 2)
        self.area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        lo, hi = self.centers.min(0), self.centers.max(0)
        self.center = (lo + hi) / 2
        self.width = hi[0] - lo[0]
        self.bottom = hi[1]
        self.height = hi[1] + 1.1 * self.width
        tree = partitions(self.centers[:: max(1, len(self.centers) // 8192)], 160)
        self.cell = np.full(len(self.t), -1, int)
        labels = tree.query(self.centers)[1]
        self.cell[self.eligible] = labels
        self.measure = np.bincount(labels, weights=self.area)
        self.vm = self.v * 0.001

    def side(self, q):
        return q[..., 0] - np.interp(q[..., 2], *self.part.T)

    def normals(self, ids):
        a, b, c = self.v[self.t[ids]].transpose(1, 0, 2)
        return unit(np.cross(b - a, c - a))

    def bad(self, points, radii, faces, *, seated=True):
        """Recheck the whole changed polyline with physical radii in metres."""
        if not len(points):
            return np.zeros(0, bool)
        p, r = points * 0.001, radii * 0.001
        _, bad = strand_shape(points)
        bad |= self.probe.query(self.vm, self.t, p[:, 1:], r[:, 1:], seated=False).any(
            1
        )
        if seated:
            bad |= self.cell[faces] < 0
            bad |= np.sum((p[:, 1] - p[:, 0]) * self.normals(faces), axis=1) <= 0
            bad |= self.probe.seat_contacts(self.vm, self.t, p[:, :2], r[:, :2])[1]
            # A continuous contact patch can overrun the follicle allowance
            # without ever leaving and returning. Check that case as well.
            bad |= self.probe.query(self.vm, self.t, p[:, :2], r[:, :2]).any(1)
            if len(self.excluded):
                bad |= self.probe.query(
                    self.vm, self.excluded, p[:, :2], r[:, :2], seated=False
                ).any(1)
        return bad


def front_bank(host, g, donors, rng, *, copies=7):
    """Generate physically distinct, rooted alternatives on already draped routes."""
    from scipy.stats import qmc

    w = host.width
    # Sample local surface area without duplicating centerlines.
    i = np.repeat(donors, copies)
    p = g["points"][i].copy()
    n = host.normals(g["host"][i])
    u = qmc.Halton(6, seed=rng).random(len(p))
    a = unit(np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)]))
    theta = u[:, 0:1] * 2 * np.pi
    offset = (a * np.cos(theta) + np.cross(n, a) * np.sin(theta)) * (
        w * 0.065 * np.sqrt(u[:, 1:2])
    )
    dist, j = cKDTree(host.centers).query(p[:, 0] + offset)
    face = host.eligible[j]
    r = np.sqrt(u[:, 2])
    bary = np.column_stack([1 - r, r * (1 - u[:, 3]), r * u[:, 3]])
    root = np.einsum("ijk,ij->ik", host.v[host.t[face]], bary)
    ok = (dist < 0.015 * w) & (host.side(root) * host.side(p[:, 0]) > 0)
    i, p, face, bary, root, u = (item[ok] for item in (i, p, face, bary, root, u))
    # A transverse disk outside the existing curtain: lateral and anterior.
    # Clamped transfer gives independent tails, with zero offset derivative at the root.
    delta = root - p[:, 0]
    tail = np.column_stack([u[:, 4] - 0.5, np.zeros(len(u)), -u[:, 5]]) * 0.05 * w
    along = arc(p) / w
    p += (1 - ease(along / 0.37))[:, :, None] * delta[:, None] + ease(along / 0.48)[
        :, :, None
    ] * tail[:, None]
    p[:, 0] = root
    normal = host.normals(face)
    # Retain the donor's observed azimuth in the new tangent plane.
    start = p[:, 3] - root
    tangent = unit(start - normal * (start * normal).sum(1, keepdims=True))
    exit_dir = unit(tangent + 0.5 * normal)
    j = min(8, p.shape[1] - 2)
    span = along[:, j : j + 1] * w
    p[:, :j] = hermite(
        root[:, None],
        p[:, j : j + 1],
        (span * exit_dir)[:, None],
        (span * unit(p[:, j + 1] - p[:, j]))[:, None],
        (along[:, :j] * w / span)[:, :, None],
    )
    bad = host.bad(p, g["radii"][i], face)
    valid, q = crossing(p, host.height)
    sector = np.full(len(p), 4, int)
    sector[valid] = sectors(q, host.center)
    ok = (~bad) & (sector < 2)
    return {
        "points": p[ok],
        "host": face[ok],
        "bary": bary[ok],
        "donor": i[ok],
        "sector": sector[ok],
    }


def support_score(paths, field, width):
    """Route priority from tangent agreement on a sparse quadrature of the shaft."""
    tree = cKDTree(field["x"])
    scores = []
    for start in range(0, len(paths), 1024):
        p = paths[start : start + 1024]
        q = p[:, 1:-1:3]
        axis = unit(p[:, 2::3] - p[:, :-2:3])
        d, j = tree.query(q, workers=2)
        agreement = np.sum(axis * field["direction"][j], axis=2) ** 2
        weight = (
            field["confidence"][j] * np.maximum(1 - (d / (width * 0.05)) ** 2, 0) ** 2
        )
        scores.extend((weight * (2 * agreement - 1)).sum(1))
    return np.asarray(scores)


def redistribute(host, g, field, rng, *, curtain=None):
    """Optimize a bounded stock of guide paths rather than unrendered fractional weights."""
    rows, q = crossing(g["points"], host.height)
    desired = shell_flux(field, host.center, host.height, 0.04 * host.width)
    if desired is None or desired.sum() == 0 or not len(rows):
        return {"status": "no transverse support"}
    if g["points"].shape[1] < 5:
        return {"status": "insufficient launch stations"}
    sector = sectors(q, host.center)
    old = np.bincount(sector, minlength=4)
    demand = quota(desired, len(rows))
    if curtain is not None:
        # A seat near the temple is often oversubscribed. Measure what survived
        # seating, then convert the remaining deficit to a count of whole paths.
        from .supply import curtain_length

        front, total = curtain_length(g["points"], curtain).T
        residual = front - curtain[-1] * total
        eligible = (sector < 2) & (residual[rows] > 0)
        spare = (sector >= 2) & (residual[rows] < 0)
        if residual.sum() >= 0 or not eligible.any() or not spare.any():
            return {"status": "no supported mass deficit"}
        gain = residual[rows[eligible]].mean() - residual[rows[spare]].mean()
        move = min(round(-residual.sum() / gain), int(spare.sum() * 0.4))
        demand = old.copy()
        demand[:2] += quota(np.bincount(sector[eligible], minlength=2), move)
        demand[2:] -= quota(old[2:], move)
    else:
        eligible = sector < 2
    donors = rows[eligible & (demand[sector] > old[sector])]
    if not len(donors):
        return {"status": "no supported front deficit"}
    bank = front_bank(host, g, donors, rng, copies=3 if curtain is not None else 7)
    source = quota(host.measure, len(rows))
    cell = host.cell[g["host"][rows]]
    table = np.zeros((len(source), 4), int)

    def count(c, s):
        a = table.copy()
        np.add.at(a, (c, s), 1)
        return a

    # Lock at least one route per clump, and a majority of each rear patch.
    existing = count(cell, sector)
    _, once = np.unique(g["parent"][rows], return_index=True)
    locked = count(cell[once], sector[once])
    lower = np.maximum(locked, np.ceil(existing * 0.60).astype(int))
    lower[:, :2] = existing[:, :2]
    fresh = host.cell[bank["host"]]
    upper = existing + count(fresh, bank["sector"])
    costs = np.zeros_like(table, dtype=float)
    costs[:, :2] = 0.25
    limit = np.maximum((3 * source) // 2, existing.sum(1))
    if curtain is not None:
        # Permit a second layer locally, proportional to successful seats.
        limit += np.minimum(np.ceil(1.3 * existing[:, :2].sum(1)).astype(int), source)
    plan = transport(source, demand, lower, upper, costs, stock_limit=limit)
    if (plan.sum(1) > limit).any():
        raise ArithmeticError("Scalp patch overload")
    protect = np.zeros(len(rows), bool)
    protect[once] = True
    priority = support_score(g["points"][rows], field, host.width)
    fidelity = support_score(bank["points"], field, host.width)
    take, replace = [], []
    for c, s in zip(*np.nonzero(existing != plan), strict=True):
        amount = plan[c, s] - existing[c, s]
        if amount > 0:
            can = np.flatnonzero((fresh == c) & (bank["sector"] == s))
            take.extend(can[np.argsort(-fidelity[can], kind="stable")[:amount]])
        else:
            can = np.flatnonzero((cell == c) & (sector == s) & ~protect)
            replace.extend(
                rows[can[np.argsort(priority[can], kind="stable")[:-amount]]]
            )
    if take:
        for k, values in g.items():
            values[replace] = (
                bank[k][take]
                if k in ("points", "host", "bary")
                else values[bank["donor"][take]]
            )
        # Refresh binding-dependent texture attributes on the host after exchange.
    return {
        "status": "solved",
        "before": old.tolist(),
        "target": demand.tolist(),
        "bank": len(fresh),
        "after": plan.sum(0).tolist(),
        "exchanges": len(take),
        "missing": int(np.maximum(demand - plan.sum(0), 0).sum()),
    }


def fair_delta(raw, length):
    """Solve (I + length^4 D2.T D2) delta = raw, free-end difference stencil."""
    from scipy.linalg import solveh_banded
    from scipy.sparse import diags

    n = raw.shape[1]
    d = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    a = eye(n) + length**4 * (d.T @ d)
    band = np.stack([np.pad(a.diagonal(-k), (0, k)) for k in range(3)])
    rhs = raw.transpose(1, 0, 2).reshape(n, -1)
    return (
        solveh_banded(band, rhs, lower=True).reshape(n, len(raw), -1).transpose(1, 0, 2)
    )


def radial_chart(host, q):
    """Inner endpoints of horizontal intervals terminating at observed paths."""
    ray = q - host.center
    ray[:, 1] = 0.0
    length = np.linalg.norm(ray, axis=1)
    direction = unit(ray)
    # Start outside the bust. Invalid intervals supply no depth information.
    extent = (
        np.max(np.linalg.norm((host.v - host.center)[:, [0, 2]], axis=1)) + host.width
    )
    source = q + (extent - length)[:, None] * direction
    face, _, dist = cast(host.scene, source, -direction)
    inner = extent - dist
    valid = (face >= 0) & (inner > 0) & (inner < length)
    return direction, np.where(valid, length - inner, 0)


def layers(host, g, field, rng, share=0.24, *, interior=None):
    """Stratify the inner portion of each rear bundle in ray-harmonic depth."""
    width = host.width
    y0 = host.bottom + 0.42 * width
    points = g["points"]
    rows, q = crossing(points, y0)
    if not len(rows) or not (points[rows, -1, 1] > host.height).any():
        return {"proposed": 0, "accepted": 0}
    radial, gap = radial_chart(host, q)
    valid = (q[:, 2] > host.center[2] + 0.25 * width) & (gap > 0.18 * width)
    valid &= points[rows, -1, 1] > host.height
    if not valid.any():
        return {"proposed": 0, "accepted": 0}
    i = rows[valid]
    phi = np.arctan2(radial[valid, 0], radial[valid, 2])
    # Stratified sampling in azimuth. The outer majority is pinned.
    priority = support_score(points[i], field, width)
    order = np.argsort(phi, kind="stable")
    cut = np.flatnonzero(np.diff(np.floor((phi[order] + np.pi) * 10))) + 1
    take, levels = [], []
    for group in np.split(order, cut):
        k = int(len(group) * share)
        if not k:
            continue
        group = rng.permutation(group)
        pick = group[np.argsort(priority[group], kind="stable")[:k]]
        # Monotone displacement coupling on each pencil of rays.
        take.extend(i[pick[np.argsort(gap[valid][pick])]])
        levels.extend((np.arange(k) + 0.5) / k)
    if not take:
        return {"proposed": 0, "accepted": 0}
    take = np.asarray(take)
    depth = np.asarray(levels)
    base = points[take]
    y = base[:, :, 1]
    # Same depth label throughout the run. Clamped ramps return exactly
    # to the existing draped lock by the chest section.
    window = ease((y - (y0 - 0.89 * width)) / (0.71 * width)) * ease(
        (host.height - y) / (0.52 * width)
    )
    window[:, :2] = 0
    window[:, :-1] *= y[:, 1:] < host.height
    target = np.zeros_like(base)
    a, b = np.nonzero(window > 0)
    direction, gap = radial_chart(host, base[a, b])
    movement = (1 - depth[a]) * np.maximum(gap - 0.025 * width, 0)
    target[a, b] = -movement[:, None] * direction
    if interior is not None:
        # One gradient step for the first-difference directional penalty,
        # weighted by confidence of the unnormalized harmonic vector.
        placed = base + window[..., None] * target
        edge = np.diff(placed, axis=1)
        i, j = np.nonzero(window[:, :-1] * window[:, 1:])
        vector = interior((placed[i, j] + placed[i, j + 1]) / 2)
        confidence = np.linalg.norm(vector, axis=1, keepdims=True).clip(0, 1)
        desired = unit(vector) * np.linalg.norm(edge[i, j], axis=1, keepdims=True)
        adjust = 0.24 * confidence * (desired - edge[i, j])
        target[i, j] -= adjust
        target[i, j + 1] += adjust
    # Clamped window outside the linear solve keeps the two joins exact.
    delta = fair_delta(target, 2.2) * window[:, :, None]
    trial = base.copy()
    trial += delta
    # Redistribute excessive segment stretch inside the modified interval.
    for path, start, end in zip(
        trial,
        (window > 0).argmax(1),
        window.shape[1] - (window[:, ::-1] > 0).argmax(1),
        strict=True,
    ):
        block = path[start - 1 : end + 1]
        u = np.r_[0.0, np.linalg.norm(np.diff(block, axis=0), axis=1).cumsum()]
        stations = np.linspace(0, u[-1], len(block))
        for axis in (0, 2, 1):
            block[1:-1, axis] = np.interp(stations[1:-1], u, block[:, axis])
    bad = host.bad(trial, g["radii"][take], g["host"][take], seated=False)
    points[take[~bad]] = trial[~bad]
    return {"proposed": len(take), "accepted": int((~bad).sum())}


def close_layers(host, g, field, *, staggered=False):
    """Relax sparse depth intervals behind a neck without changing the outline.

    Sample transverse cuts from the actual bust to robust shell depth. Transfer
    a few neighboring interior fibers from crowded depth intervals with a
    compact, clamped displacement. The extremal front and back paths stay put.
    """
    width = host.width
    p = g["points"]
    x0, _, z0 = host.center
    # A second, offset lattice fills cavities between pencils when each
    # movable line carries several physical members.
    x = x0 + width * 0.04 * (np.arange(-8, 9) + (0.5 if staggered else 0.0))
    taken = np.zeros(len(p), bool)
    requests = []
    for y in np.arange(
        host.bottom + (0.235 if staggered else 0.19) * width,
        host.height - 0.35 * width,
        0.09 * width,
    ):
        rows, q = crossing(p, y)
        if len(rows) < 128:
            continue
        ray = np.column_stack(
            [x, np.full_like(x, y), np.full_like(x, host.v[:, 2].max() + width)]
        )
        face, _, dist = cast(host.scene, ray, np.tile([0.0, 0.0, -1.0], (len(x), 1)))
        wall = ray[:, 2] - dist
        shell = field["x"]
        shell = shell[(shell[:, 2] > z0) & (abs(shell[:, 1] - y) < 0.055 * width)]
        for col, mid in enumerate(x):
            points = shell[abs(shell[:, 0] - mid) < 0.04 * width, 2]
            if len(points) < 8 or face[col] < 0:
                continue
            span = np.percentile(points, 90) - wall[col]
            if span < 0.16 * width:
                continue
            idx = np.flatnonzero(
                (abs(q[:, 0] - mid) < 0.02 * width) & (q[:, 2] > wall[col])
            )
            if len(idx) < (66 if staggered else 140):
                continue
            depth = (q[idx, 2] - wall[col]) / span
            bin_id = np.floor(depth * 12).astype(int)
            levels = np.bincount(bin_id, minlength=12)
            floor = min(12, len(idx) // 20) if staggered else min(16, len(idx) // 30)
            for k in np.argsort(levels[:12]):
                amount = floor - levels[k]
                if amount <= 0:
                    break
                # Move only from overfilled intervals. Leave the silhouette fixed.
                pool = np.flatnonzero(
                    (levels[bin_id] > (1.6 if staggered else 3) * floor)
                    & (depth < 1.0)
                    & (~taken[rows[idx]])
                )
                goal = (k + 0.5) / 12
                pool = pool[np.argsort(abs(depth[pool] - goal))[:amount]]
                for j, u in zip(
                    pool, np.linspace(-0.028, 0.028, len(pool)), strict=True
                ):
                    shift = (goal + u - depth[j]) * span
                    if abs(shift) > (0.29 if staggered else 0.15) * width:
                        continue
                    row = rows[idx[j]]
                    taken[row] = True
                    levels[bin_id[j]] -= 1
                    requests.append((row, y, shift))
    if not requests:
        return {"proposed": 0, "accepted": 0}
    ids, height, delta = map(np.asarray, zip(*requests, strict=True))
    trial = p[ids].copy()
    distance = arc(trial)
    j = np.abs(trial[:, :, 1] - height[:, None]).argmin(1)
    reach = 0.34 * width
    u = (distance - distance[np.arange(len(j)), j, None]) / reach
    fade = np.maximum(1 - u * u, 0) ** 3
    fade *= ease((distance - distance[:, 1:2]) / (0.15 * width))
    trial[:, :, 2] += fade * delta[:, None]
    good = ~host.bad(trial, g["radii"][ids], g["host"][ids], seated=False)
    p[ids[good]] = trial[good]
    return {"proposed": len(ids), "accepted": int(good.sum())}
