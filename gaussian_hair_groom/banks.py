"""Optical underfill of a curved part, and sparse free fibers at the outer shell."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .path_flux import arc, ease
from .root_throat import quintic
from .strand_binding import unit


def bank_depth(host, g, axis):
    """Top-view optical depth along each bank. Integrate projected diameters in mm."""
    w = host.width
    lo, hi = host.part[[0, -1], 0]
    if axis[1]:
        centers = host.centers
        front = (
            (abs(host.side(centers)) < 0.07 * w)
            & (centers[:, 2] >= lo)
            & (centers[:, 2] < hi)
            & (centers[:, 1] < host.center[1])
        )
        if front.any():
            lo, hi = np.percentile(centers[front] @ axis, [1, 99])
    edges = np.linspace(lo, hi, 1 + max(2, int(np.ceil((hi - lo) / (0.034 * w)))))
    width = (0.135 if axis[1] else 0.085) * w
    area = np.diff(edges) * width
    rows = np.flatnonzero(
        (abs(host.side(g["points"][:, 0])) < 0.32 * w)
        & (g["points"][:, 0, 1] < host.center[1])
    )
    depth = np.zeros((2, len(area)))
    for sub in np.array_split(rows, 1 + len(rows) // 2048):
        p = g["points"][sub, : min(42, g["points"].shape[1])]
        edge = np.diff(p, axis=1)
        length = np.hypot(edge[:, :, 0], edge @ axis)
        thick = g["radii"][sub, : p.shape[1] - 1] + g["radii"][sub, 1 : p.shape[1]]
        for t in (0.125, 0.375, 0.625, 0.875):
            q = p[:, :-1] + t * edge
            dx = host.side(q)
            valid = (abs(dx) < width) & (q[:, :, 1] < host.center[1])
            for j in range(2):
                use = valid & ((dx > 0) == j)
                depth[j] += (
                    np.histogram(
                        q[use] @ axis,
                        edges,
                        weights=(length * thick * 0.25)[use].astype(float),
                    )[0]
                    / area
                )
    return edges, depth


def shade_banks(host, g, rng, axis):
    """Redirect surplus routes to sparse banks. Preserve every distal station.

    A cell can have plenty of roots and still be bare when every fiber bends
    toward the other bank. Only move roots from optically saturated cells.
    """
    edges, depth = bank_depth(host, g, axis)
    p = g["points"]
    w = host.width
    step = edges[1] - edges[0]
    # Keep a fine scalloped central opening. Budget from missing optical
    # thickness, then match each donor only once.
    need = np.clip(3.2 - depth, 0, 3.2)
    need[:, 0] = 0
    need[:, -1] = 0
    diameter = 2 * np.median(g["radii"][:, 0])
    budget = np.ceil(need * step / max(diameter, 1e-6)).astype(int)
    report = {"requested": int(budget.sum()), "accepted": 0}
    if not budget.any() or p.shape[1] < 8:
        return report
    root = p[:, 0]
    dx = host.side(root)
    side = (dx > 0).astype(int)
    z = root[:, 2]
    col = np.searchsorted(edges, root @ axis) - 1
    eligible = (
        (col >= 0)
        & (col < depth.shape[1])
        & (abs(dx) > 0.045 * w)
        & (abs(dx) < 0.26 * w)
    )
    eligible &= (root[:, 1] < host.center[1]) & (
        depth[side, col.clip(0, depth.shape[1] - 1)] > 3.0
    )
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return report
    s = arc(p[ids])
    stop = np.minimum((s < 0.24 * w).sum(1), p.shape[1] - 2)
    end = p[ids, stop]
    ready = (stop >= 4) & (s[np.arange(len(ids)), stop] > 0.18 * w)
    ready &= (host.side(end) * np.sign(dx[ids]) > 0.13 * w) & (
        end[:, 1] < host.center[1]
    )
    span = np.zeros(len(p), int)
    span[ids] = stop
    centers = host.centers
    cx = host.side(centers)
    chart = centers @ axis
    batches = []
    for j, sign in enumerate((-1, 1)):
        pool = ids[ready & (side[ids] == j)]
        if not len(pool):
            continue
        # Avoid concentrating the replacement in one clump.
        tree = cKDTree(np.column_stack([p[pool, span[pool], 2], 0.35 * z[pool]]))
        used = np.zeros(len(pool), bool)
        for col_id in np.argsort(-budget[j]):
            n = budget[j, col_id]
            if not n:
                continue
            near = (
                (cx * sign > 0.003 * w)
                & (cx * sign < 0.035 * w)
                & (centers[:, 1] < host.center[1])
            )
            near &= (chart >= edges[col_id]) & (chart < edges[col_id + 1])
            options = np.flatnonzero(near)
            if not len(options):
                continue
            samples = rng.choice(
                options, n, p=host.area[options] / host.area[options].sum()
            )
            face = host.eligible[samples]
            bary = rng.dirichlet(np.ones(3), n)
            x = np.einsum("ij,ijk->ik", bary, host.v[host.t[face]])
            goal = np.column_stack(
                [x[:, 2] + rng.normal(0, 0.036 * w, n), 0.35 * x[:, 2]]
            )
            dist, choices = tree.query(goal, k=np.arange(1, min(256, len(pool)) + 1))
            for k in range(n):
                available = np.flatnonzero((~used[choices[k]]) & (dist[k] < 0.145 * w))
                if not len(available) or host.side(x[k]) * sign < 0.0015 * w:
                    continue
                pick = choices[k, available[0]]
                used[pick] = True
                batches.append((pool[pick], face[k], bary[k], x[k]))
    if not batches:
        return report
    rows, face, bary, start = map(np.asarray, zip(*batches, strict=True))
    trial = p[rows].copy()
    end = p[rows, span[rows]]
    n = host.normals(face)
    delta = end - start
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    outward = np.column_stack([np.sign(host.side(start)), np.zeros((len(start), 2))])
    v = unit(delta) + outward
    tangent = unit(v - (v * n).sum(1, keepdims=True) * n)
    launch = unit(tangent + n * rng.uniform(0.46, 0.67, (len(rows), 1)))
    arrive = unit(p[rows, span[rows] + 1] - end)
    t = np.minimum(np.arange(p.shape[1])[None, :] / span[rows, None], 1.0)
    join = quintic(
        start[:, None],
        end[:, None],
        (launch * dist)[:, None],
        (arrive * dist)[:, None],
        0.0,
        0.0,
        t[:, :, None],
    )
    trial[t < 1] = join[t < 1]
    good = ((host.side(trial) * np.sign(dx[rows, None]) > 0) | (t >= 1)).all(1)
    good &= ~host.bad(trial, g["radii"][rows], face)
    p[rows[good]] = trial[good]
    g["host"][rows[good]] = face[good]
    g["bary"][rows[good]] = bary[good]
    report["accepted"] = int(good.sum())
    return report


def loosen(host, g, field, rng):
    """Open sparse outer fibers toward the measured surface normal. Keep the seated edge."""
    p = g["points"]
    w = host.width
    ids = rng.permutation(len(p))[: int(0.004 * len(p))]
    if not len(ids):
        return 0
    q = p[ids].copy()
    distance, index = cKDTree(field["x"]).query(q)
    length = arc(q)
    # Prefer long supported strokes along the shell. Avoid framing the part
    # with loose threads or sprouting an isolated strand out of the forehead.
    valid = (
        (distance < 0.035 * w) & (length > 0.15 * w) & (abs(host.side(q)) > 0.10 * w)
    )
    normal = field["normal"][index]
    support = gaussian_filter1d(valid.astype(float), 2.4, axis=1)
    envelope = ease((length - 0.09 * w) / (0.28 * w)) * ease(
        (length[:, -1:] - length + 0.09 * w) / (0.25 * w)
    )
    delta = normal * (support * envelope)[:, :, None]
    delta = gaussian_filter1d(delta, 2.0, axis=1)
    delta[:, :2] = 0.0
    q += delta * rng.uniform(0.032, 0.092, (len(q), 1, 1)) * w
    ok = (support.max(1) > 0.52) & ~host.bad(q, g["radii"][ids], g["host"][ids])
    p[ids[ok]] = q[ok]
    g["radii"][ids[ok]] *= 0.75
    g["wisp"][ids[ok]] = True
    return int(ok.sum())


def ease_peaks(host, g):
    """Soften an isolated high bundle only when separated from the canopy."""
    p = g["points"]
    tops = p[:, :, 1].min(1)
    peak, bulk = np.quantile(tops, [0.003, 0.012])
    if bulk - peak < 0.05 * host.width:
        return 0
    ids = np.flatnonzero(tops < bulk)
    q = p[ids].copy()
    rise = np.maximum(bulk - q[:, :, 1], 0.0)
    taper = ease((arc(q) - 0.025 * host.width) / (0.15 * host.width))
    q[:, :, 1] += 0.68 * gaussian_filter1d(rise, 1.7, axis=1) * taper
    q[:, :2] = p[ids, :2]
    ok = ~host.bad(q, g["radii"][ids], g["host"][ids])
    p[ids[ok]] = q[ok]
    return int(ok.sum())


def finish_banks(host, g, field, scalp):
    """Finish optical coverage and recompute all root texture bindings."""
    rng = np.random.default_rng(671)
    report = {"accepted": 0, "requested": 0}
    # Project along two inclinations. A top view alone misses exposed
    # scalp on the sloping forehead behind an elevated curtain.
    for axis in [np.array([0.0, 0, 1]), unit(np.array([0.0, -1.0, 0.8]))]:
        for _ in range(3):
            if np.min(bank_depth(host, g, axis)[1][:, 1:-1], initial=9.0) > 1.7:
                break
            more = shade_banks(host, g, rng, axis)
            report["accepted"] += more["accepted"]
            report["requested"] += more["requested"]
            if more["accepted"] < 5:
                break
    report["isolated"] = ease_peaks(host, g)
    report["loose"] = loosen(host, g, field, rng)
    g["udim"] = scalp.udim[g["host"]]
    g["root_uv"] = np.einsum("bi,bij->bj", g["bary"], scalp.uv[g["host"]])
    return report
