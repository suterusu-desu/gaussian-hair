"""Photo-supported single flyaways and small terminal curl families.

The dense carriers and their signed distances never expand to accommodate a
flyaway. Only a subset of a qualified lock may continue into the soft layer.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .fiber_families import hairpins
from .optical_depth import ease, unit
from .rod_geometry import bend_admissible, distances, respace, smooth
from .rod_support import Contours, tip_margins
from .rod_tracks import lift_profiles


@dataclass
class Release:
    mode: np.ndarray
    points: np.ndarray
    share: np.ndarray
    reach: np.ndarray
    votes: np.ndarray
    traced: np.ndarray | None = None


def peel(points, center, u, reach, roll):
    """Increasing radial displacement with a free transverse bend at the end."""
    ray = points[:, -1] - center
    # On a descending curtain the exterior is horizontal, not below the tips.
    ray[:, 1] = np.minimum(ray[:, 1], 0)
    outward = unit(ray)
    edge = unit(points[:, -1] - points[:, -4])
    side = unit(np.cross(outward, edge))
    lift = reach[:, None] * u**1.85
    return lift[..., None] * (
        outward[:, None] + (roll[:, None] * u)[..., None] * side[:, None]
    )


def falloff(x, start):
    return np.clip((x - start) / (1 - start), 0, 1)


def candidates(host, chart, p, rng, curly):
    """Test several tangent-continuous open hooks and a lifted original path.

    The launch is taken from a local glancing crest in the distal half.
    The two control arms span the osculating profile and a rotated plane.
    Varying their ratio gives C bends or a reversal of signed curvature.
    """
    n, k = p.shape[:2]
    row = np.arange(n)
    steps = np.arange(max(4, k // 2), k, max(1, k // 32))
    q = p[:, steps]
    direction = unit(q - host.center)
    gap = np.linalg.norm(q - host.center, axis=2) - chart.sample(q)[:, :, 0]
    tangent = unit(np.gradient(q, axis=1))
    incidence = (direction * tangent).sum(2)
    keep = (gap > 5.5) & (incidence > -0.38) & (incidence < 0.67)
    keep &= distances(p).sum(1)[:, None] > 32
    rank = np.minimum(gap, 29) - 8 * abs(incidence) + rng.normal(0, 1.9, gap.shape)
    at = np.where(keep, rank, -np.inf).argmax(1)
    idx = steps[at]
    start = p[row, idx]
    a = unit(start - p[row, idx - 3])
    ray = unit(start - host.center)
    b = unit(ray - a * (a * ray).sum(1, keepdims=True))
    c = unit(np.cross(a, b))
    support = keep.any(1)
    # Secondary companions stay on the measured lock, peeling off the last
    # wave. Test them together with the open hooks so the votes are comparable.
    u = np.linspace(0, 1, k, dtype="f")
    begin = rng.uniform(0.52, 0.75, (n, 1))
    reach = rng.uniform(1.8, 6.1, n) if curly else rng.uniform(1.4, 4.7, n)
    q = p + peel(p, host.center, falloff(u, begin), reach, rng.uniform(-0.68, 0.68, n))
    probe = np.linspace(k // 2, k - 1, 20, dtype=int)
    trials = [q[:, probe]]
    reaches = [reach]
    controls = []
    for j in range(8 if curly else 0):
        reach = rng.uniform(8, 22, n)
        length = reach * rng.uniform(0.48, 1.11, n)
        tilt = rng.uniform(-0.86, 0.86, n)
        normal = unit(b + c * tilt[:, None])
        arm = start + a * length[:, None]
        turn = rng.uniform(0.56, 1.16, n)
        end = rng.uniform(-0.66, 0.28, n) if j < 6 else rng.uniform(0.18, 1.04, n)
        elbow = start + (turn * length)[:, None] * a
        elbow += normal * (reach * rng.uniform(0.48, 0.99, n))[:, None]
        elbow += c * (length * rng.uniform(-0.43, 0.43, n))[:, None]
        tip = start + (end * length)[:, None] * a + normal * reach[:, None]
        controls.append(np.stack((start, arm, elbow, tip), axis=1))
        trials.append(cubic(controls[-1], 20))
        reaches.append(reach)
    return np.asarray(trials), np.asarray(reaches), q, controls, support, idx


def cubic(controls, k):
    u = np.linspace(0, 1, k)
    basis = np.stack(
        ((1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u**2, u**3), axis=1
    )
    return basis @ controls


def hooks(p, controls, score, station, plan, depth, votes, rng, views, copies):
    """Choose a local crest, then carry aligned neighboring locks into its arc."""
    n, k = p.shape[:2]
    choice = 1 + score[1:].argmax(0)
    best = score[choice, np.arange(n)]
    sites = p[np.arange(n), station]
    tangent = unit(sites - p[np.arange(n), station - 3])
    tree = cKDTree(sites)
    active = np.isfinite(best)
    supervised = bool(views)
    if supervised and active.any():
        arc = cubic(np.asarray(controls)[choice - 1, np.arange(n)], 20)
        seen = Contours(p, arc, views, copies)
        # A turntable frequently visits the sides more often than the
        # back. Normalize the score relative to the local pool of visible
        # crests before spending any of the shared silhouette budget.
        pool = cKDTree(sites[active])
        ids = pool.query(
            sites[active], k=list(range(1, min(240, int(active.sum())) + 1))
        )[1]
        local = np.quantile(best[active][ids], 0.91, axis=1)
        best[active] -= 0.68 * local
    maximum = max(1, round(n * 0.029))
    measured = plan.traced.copy()
    plan.traced.fill(False)
    u = np.linspace(0, 1, 48)[:, None]
    while active.any():
        merit = best + 1.38 * seen.priority() if supervised else best
        i = np.argmax(np.where(active, merit, -np.inf))
        if supervised:
            seen.occupy(i)
        j = choice[i]
        control = controls[j - 1][i]
        count = votes[j, i]
        arm = 3 * np.linalg.norm(control[1] - control[0])
        arc = cubic(control, len(u))
        # A strong feature can comprise several little curls. Start each
        # on its *own* glancing crest, carrying its position and tangent
        # smoothly into a loosely converging, individually tapered ending.
        group = [i]
        if supervised:
            dist, idx = tree.query(sites[i], k=list(range(1, min(n, 72) + 1)))
            dot = tangent[idx] @ tangent[i]
            good = (dist > 0.25) & (dist < 12) & (dot > 0.46) & (plan.mode[idx] == 0)
            near = idx[good]
            rank = dist[good] + 6 * (1 - dot[good]) + rng.uniform(0, 1, len(near))
            limit = int(rng.integers(5, 10)) if maximum > round(n * 0.015) else 0
            rise = np.ptp(arc[:, 1]) / np.linalg.norm(
                np.diff(arc, axis=0), axis=1
            ).sum().clip(1.0e-6)
            limit = round(limit * (0.18 + 0.82 * ease((rise - 0.16) / 0.20)))
            group.extend(near[np.argsort(rank)[:limit]])
        for a in group:
            off = sites[a] - sites[i]
            diff = tangent[a] - tangent[i]
            end = arc + off * (1 - 0.92 * ease(u / 0.61))
            end += diff * (arm * u * (1 - u) ** 2)
            if a != i:
                # Keep a longer leader and dissolve the base of the fan.
                # A companion can travel a shorter arc in the same curl plane.
                centerline = arc - arc[0]
                squeeze = min(0.38, abs(rng.normal(0, 0.205)))
                end -= squeeze * centerline * ease(u / 0.67)
                # Fan the individual small curls about the common tangent.
                # Stagger the free arms across the width of the lock.
                turn = np.cross(tangent[i], centerline)
                end += (
                    np.clip(rng.normal(0, 0.145), -0.27, 0.27) * turn * ease(u / 0.73)
                )
                end += rng.normal(0, 0.57, 3) * ease(u)
                end += rng.normal(0, 0.99, 3) * 6.75 * u**2 * (1 - u)
            path = np.concatenate((p[a, : station[a] + 1], end[1:]))
            plan.points[a] = smooth(respace(path[None], k), 1.05)[0]
            plan.mode[a] = 2
            plan.traced[a] = measured[i]
            plan.votes[a] = count
            plan.share[a] = rng.uniform(0.45, 0.67)
            plan.reach[a] = depth[j, i]
        radius = np.clip(14.5 - 0.55 * count, 5.7, 14)
        active[group] = False
        active[tree.query_ball_point(sites[i], radius)] = False
        # Soft inhibition at a second, coarser scale spreads the strongest
        # curls without forbidding several close witnesses at a dense edge.
        d2 = np.square(sites - sites[i]).sum(1)
        best -= 1.04 * np.exp(-d2 / (2 * 20.0**2))
        maximum -= 1
        if not maximum:
            break


def allocate(host, chart, p, rng, *, views, copies, curly=True):
    """Spatial inhibition follows silhouette evidence, never a fixed haircut."""
    trials, depth, q, control, support, station = candidates(host, chart, p, rng, curly)
    options, n, stations = trials.shape[:3]
    plan = Release(
        np.zeros(n, "u1"), p.copy(), np.zeros(n), np.zeros(n), np.zeros(n, "i4")
    )
    if views:
        measured = tip_margins(
            p, trials.reshape(-1, stations, 3), views, copies=copies, details=True
        )
        credit, cost, signal, votes, peak, exposure, arc_peak, air, bend = (
            x.reshape(options, n) for x in measured
        )
        # A very small curl may be visible in only a few cameras. Reward
        # repeated strong local witnesses while charging for all clear rays.
        score = (credit - 0.75 * cost + 1.5 * signal + 0.030 * peak) / (
            1 + credit + cost
        )
        supported = (votes >= min(2, len(views))) & (peak > 0.39)
        score[~supported] = -np.inf
        score[0, cost[0] > 1.85 * credit[0] + 1.2] = -np.inf
        if curly:
            rank = (
                np.sqrt(exposure) * 0.23
                + 0.91 * arc_peak
                + 1.19 * bend
                + 0.028 * peak
                + 0.35 * np.minimum(1, signal)
                - 0.069 * cost
                - 0.16 * (air - 14).clip(0)
            )
            rank[
                (air < 4.2) | (arc_peak < 0.09) | (votes < min(2, len(views)))
            ] = -np.inf
            rank[(cost > 4.8 * credit + 5.5) | (air > 15.55)] = -np.inf
            # Tall arches at the top are more likely to be glints or
            # stray singles. Prefer well-supported, compact glancing hooks.
            apex = -((p[np.arange(n), station, 1] - host.center[1]) / host.width)
            rank -= 0.64 * ease((apex - 0.28) / 0.27)[None]
            score[1:] = rank[1:]
    else:
        # Without image evidence an explicit geometric query returns only
        # sparse, conservative continuations.
        score = np.zeros((options, n))
        score[0] = -np.inf
        votes = np.zeros_like(score, int)
    if curly:
        score[1:, ~support] = -np.inf
        plan.traced = np.zeros(n, bool)
        traces = lift_profiles(host, chart, p, views) if views else None
        if traces is not None:
            # The first free-arc slot can be reused without changing the
            # comparison: the calibrated track won against every option.
            ids, sites, curves, gains, extents, witnesses = match_profiles(
                traces, p, views, copies, score[1:].max(0)
            )
            plan.traced[ids] = True
            station[ids] = sites
            control[0][ids] = curves
            score[1, ids] = gains
            depth[1, ids] = extents
            votes[1, ids] = witnesses
        hooks(p, control, score, station, plan, depth, votes, rng, views, copies)
    active = np.isfinite(score[0]) & (plan.mode == 0)
    targets = round(n * (0.138 if curly else 0.122))
    order = np.argsort(-score[0], kind="stable")
    ids = order[active[order]][:targets]
    plan.mode[ids] = 1
    plan.votes[ids] = votes[0, ids]
    plan.share[ids] = (
        rng.uniform(0.31, 0.54, len(ids))
        if curly
        else rng.uniform(0.27, 0.49, len(ids))
    )
    plan.reach[ids] = depth[0, ids]
    plan.points[ids] = q[ids]
    plan.points[:, 0] = p[:, 0]
    return plan


def choose_singles(guides, parts, views, copies, goal, rng):
    """Rank *actual qualified* single departures, never just their carrier.

    Spend the available quota only on directly witnessed
    exposures. With an unsupported blank background there is no requirement
    to spend a fixed number of the candidates outside the photographed core.
    """
    source = np.concatenate([a["wisp"] for a in parts])
    ids = np.flatnonzero(source)
    order = rng.permutation(len(ids))
    votes = np.zeros(len(source), "i4")
    if views and len(ids):
        ends = np.concatenate([a["points"][a["wisp"]] for a in parts])
        q = ends[:, np.linspace(ends.shape[1] // 2, ends.shape[1] - 1, 20, dtype=int)]
        credit, cost, soft, seen, *_ = tip_margins(
            guides, q, views, copies=copies, details=True
        )
        votes[ids] = seen
        worth = (credit - cost + 2 * soft) / (1 + credit + cost)
        order = order[seen[order] >= min(2, len(views))]
        order = order[np.argsort(-worth[order], kind="stable")]
    return ids[order[:goal]], votes


def release_families(data, host, p, plan, rng, *, curly, views=None, copies=15):
    """Spend only qualified siblings, preserving the follicles and dense root sheet."""
    parent = data["parent"]
    data.setdefault("halo_votes", np.zeros(len(parent), "i4"))
    free = data.pop("_open", None)
    mode = plan.mode[parent].copy()
    mode[data["fine"] | data["wisp"]] = 0
    eligible = np.flatnonzero(mode)
    order = eligible[np.argsort(parent[eligible], kind="stable")]
    size = np.bincount(parent[order], minlength=len(p))
    wanted = np.rint(plan.share * size)
    wanted = np.where(size >= 5, np.clip(wanted, 3, 9), 1)
    wanted = np.minimum(wanted, np.maximum(0, size - 2))
    number = np.arange(len(order)) - np.repeat(np.cumsum(size) - size, size)
    ids = order[number < wanted[parent[order]]]
    k = p.shape[1]
    marked = np.zeros(len(parent), bool)
    if len(ids):
        g = parent[ids]
        prior = data["points"][ids]
        if free is not None:
            prior += free[ids]
        delta = plan.points[g] - p[g]
        # The carrier spread was chosen for the dense lock. Individual free ends flare
        # slightly about the common centerline instead of closing at the tip.
        end = plan.points[g]
        edge = unit(end[:, -1] - end[:, -3])
        u = np.linspace(0, 1, k, dtype="f")
        height = falloff(u, 0.55) ** 2
        cone = rng.normal(0, 0.29, edge.shape) + edge * rng.uniform(
            -1.7, 1.7, (len(g), 1)
        )
        # Stagger the ends in arc length as well as radius. Coincident
        # tapers can add up to an optically blunt, wire-like termination.
        hook = mode[ids] == 2
        cone[hook] += edge[hook] * rng.uniform(-3.15, 2.05, (hook.sum(), 1))
        cone[hook] += rng.normal(0, 0.47, (hook.sum(), 3))
        change = height[:, None] * cone[:, None]
        q = (prior + delta + change).astype("f")
        if hook.any():
            # Fade differences on the old tail. Its varying wavelength is
            # unrelated to the free hook and can make a tight inside kink.
            q[hook] -= (prior[hook] - p[g[hook]]) * (0.79 * ease((u - 0.33) / 0.43))[
                :, None
            ]
        q[:, 0] = prior[:, 0]
        radii = data["radii"][ids].copy()
        coat = rng.uniform(0.69, 0.91, (len(g), 1))
        radii[:] = 0.004 + (radii - 0.004) * (1 + (coat - 1) * ease((u - 0.45) / 0.33))
        trim = rng.uniform(0.09, 0.166, (hook.sum(), 1))
        radii[hook] = 0.004 + (radii[hook, :1] - 0.004) * (1 - 0.16 * u) * (
            1 - ease(1 + (u - 1) / trim)
        )
        radii[:, -1] = 0.004
        good = bend_admissible(q, host.center, np.full(len(g), curly)) & ~hairpins(q)
        good[good] &= ~host.bad(q[good], radii[good], data["host"][ids[good]])
        if views and good.any():
            idx = np.flatnonzero(good)
            trial = q[idx][:, np.linspace(k // 2, k - 1, 20, dtype=int)]
            _, _, _, seen, *_ = tip_margins(
                p, trial, views, copies=copies, details=True
            )
            data["halo_votes"][ids[idx]] = seen
            good[idx] &= seen >= min(2, len(views))
        count = np.bincount(g[good], minlength=len(p))
        # A pair without support for a third companion becomes a singleton.
        pair = np.flatnonzero(good & (count[g] == 2))
        good[pair[1::2]] = False
        pick = ids[good]
        data["points"][pick] = q[good]
        data["radii"][pick] = radii[good]
        marked[pick] = True
    data["extended"] = marked & (mode == 2)
    data["traced"] = (
        data["extended"] & plan.traced[parent]
        if plan.traced is not None
        else np.zeros(len(parent), bool)
    )
    data["outer"] = marked | data["wisp"]
    data["curly_tip"] = data["outer"] & curly
    data["release"] = np.where(marked, mode, np.where(data["wisp"], 3, 0)).astype("u1")
    if not views:
        data["halo_votes"][marked] = plan.votes[parent[marked]]
    data["halo_votes"][~data["outer"]] = 0
    data["reach_mm"] = np.where(marked, plan.reach[parent], 0).astype("f")
    return {
        "outer": int(data["outer"].sum()),
        "traced": int(data["traced"].sum()),
        "hook": int(data["extended"].sum()),
        "swept": int(np.sum(marked & (mode == 1))),
        "singles": int(data["wisp"].sum()),
        "groups": int(np.unique(parent[marked]).size),
    }


def match_profiles(traces, p, views, copies, baseline):
    """Return lifted trajectories that beat procedurally continued tips."""
    ctr, confidence, parent, idx, reach = traces
    # Camera depth is uncertain for an isolated filament. Test both
    # senses of a shallow turn around the free arm while preserving its
    # launch, and keep the lift preferred by the complete turntable.
    length = np.linalg.norm(ctr[:, 3] - ctr[:, 0], axis=1)
    chord = unit(ctr[:, 3] - ctr[:, 0])
    normal = np.array([0.0, 1.0, 0.0]) - chord * chord[:, 1:2]
    normal *= np.minimum(17.0, length)[:, None]
    variants = [ctr]
    for sign in (-1, 1):
        q = ctr.copy()
        q[:, 2] -= normal * (0.44 * sign)
        q[:, 3] += normal * (0.265 * sign)
        variants.append(q)
    ctr = np.concatenate(variants)
    confidence, parent, idx, reach = [
        np.tile(a, 3) for a in (confidence, parent, idx, reach)
    ]
    confidence[len(ctr) // 3 :] -= 0.26
    arcs = cubic(ctr, 20)
    credit, cost, soft, witness, peak, length, visible, air, bend = tip_margins(
        p, arcs, views, copies=copies, details=True
    )
    rank = (
        0.25 * np.sqrt(length)
        + 0.73 * visible
        + 1.46 * bend
        + 1.21 * confidence
        + 0.025 * peak
        + 0.26 * np.minimum(1, soft)
        - 0.086 * cost
        - 0.17 * np.maximum(0, air - 14)
    )
    keep = (
        (witness >= min(2, len(views)))
        & (air > 4)
        & (air <= 15.45)
        & (visible > 0.12)
        & (cost < 4.8 * credit + 5.5)
    )
    # Award the best match per glancing lock.
    tested = np.flatnonzero(keep)
    order = tested[np.argsort(-rank[tested])]
    parents, ix = np.unique(parent[order], return_index=True)
    selected = order[ix]
    active = rank[selected] > baseline[parents]
    selected = selected[active]

    return (
        parent[selected],
        idx[selected],
        ctr[selected],
        rank[selected],
        reach[selected],
        witness[selected],
    )
