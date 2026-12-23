"""Visibility of complete curve families in calibrated training views."""

import math

import numpy as np
from numba import njit


@njit
def coverage(points, radii, W, K, depth, front, cut):
    """Rasterize projected area at subpixel midpoints, bilinear and depth tested."""
    h, w = depth.shape
    field = np.zeros((h, w), np.float32)
    for row in range(len(points)):
        u = v = z = 0.0
        for j in range(points.shape[1]):
            x, y, d = points[row, j]
            cx = W[0, 0] * x + W[0, 1] * y + W[0, 2] * d + W[0, 3]
            cy = W[1, 0] * x + W[1, 1] * y + W[1, 2] * d + W[1, 3]
            cz = W[2, 0] * x + W[2, 1] * y + W[2, 2] * d + W[2, 3]
            a = (K[0, 0] * cx + K[0, 1] * cy) / max(cz, 1e-6) + K[0, 2] - 0.5
            b = (K[1, 0] * cx + K[1, 1] * cy) / max(cz, 1e-6) + K[1, 2] - 0.5
            if (
                j > 0
                and z > 0
                and cz > 0
                and max(a, u) >= 0
                and min(a, u) < w
                and max(b, v) >= 0
                and min(b, v) < h
            ):
                length = math.hypot(a - u, b - v)
                samples = max(1, min(2 * (h + w), math.ceil(length)))
                for sample in range(samples):
                    t = (sample + 0.5) / samples
                    sx = u + (a - u) * t
                    sy = v + (b - v) * t
                    if sx < 0 or sy < 0 or sx >= w - 1 or sy >= h - 1:
                        continue
                    if (
                        front
                        and y * t + points[row, j - 1, 1] * (1 - t) >= cut[0]
                        and d * t + points[row, j - 1, 2] * (1 - t) >= cut[1]
                    ):
                        continue
                    distance = z + (cz - z) * t
                    radius = radii[row, j - 1] * (1 - t) + radii[row, j] * t
                    mass = (
                        2
                        * radius
                        * math.sqrt(K[0, 0] * K[1, 1])
                        / distance
                        * length
                        / samples
                    )
                    ix, iy = int(sx), int(sy)
                    for xx in range(ix, ix + 2):
                        for yy in range(iy, iy + 2):
                            if distance <= depth[yy, xx]:
                                field[yy, xx] += (
                                    mass * (1 - abs(xx - sx)) * (1 - abs(yy - sy))
                                )
            u, v, z = a, b, cz
    return field


def screen(states, changes):
    """Choose reversible, all-or-nothing edits. Never trade clutter for coverage."""
    chosen = set()

    def benefit(key, sign):
        per_camera = []
        for view, (field, hair, bg) in states.items():
            pix, change = changes[key][view]
            before = field[pix]
            gain = np.exp(-before) - np.exp(-np.maximum(0, before + sign * change))
            per_camera.append([(gain * hair[pix]).sum(), -(gain * bg[pix]).sum()])
        return np.asarray(per_camera, dtype=float)

    def score(pair):
        support, removal = pair.sum(0)
        if support <= 0 or removal < 0:
            return 0.0
        return float(support + removal)

    # Strong families first. Re-evaluate marginal transmission after every
    # accepted change, including reverse moves when other fibers now occlude it.
    order = sorted(changes, key=lambda g: -score(benefit(g, 1)))
    totals = np.zeros((len(states), 2))
    for _ in range(4):
        count = 0
        for key in order:
            sign = -1 if key in chosen else 1
            pair = benefit(key, sign)
            if score(pair) <= 1.0e-5:
                continue
            totals += pair
            chosen.symmetric_difference_update([key])
            for view, (field, _, _) in states.items():
                pix, delta = changes[key][view]
                field[pix] = np.maximum(0, field[pix] + sign * delta)
            count += 1
        if not count:
            break
    return sorted(chosen), totals


def select_families(capture, scalp, views, points, radii, ids, proposal, groups):
    """Compare old and new optical coverage under the same skin depth buffer."""
    families = {int(g): np.flatnonzero(groups == g) for g in np.unique(groups)}
    states = {}
    changes = {k: {} for k in families}
    cut = np.array(capture.bust if capture.bust is not None else [np.inf, np.inf])
    for i in views:
        W, K = capture.W[i], capture.K[i]
        subject, hair, _ = capture.observation(i)
        depth = scalp.zbuffer(W, K, hair.shape, hair)
        front = W[2, 2] > 0.20
        state = coverage(points, radii, W, K, depth, front, cut).ravel()
        states[i] = (state, hair.ravel(), (1 - subject).ravel())
        for g, selected in families.items():
            source = ids[selected]
            r = radii[source]
            delta = coverage(proposal[selected], r, W, K, depth, front, cut)
            delta -= coverage(points[source], r, W, K, depth, front, cut)
            pix = np.flatnonzero(delta)
            changes[g][i] = pix, delta.ravel()[pix]
        print("Optical coverage", i, flush=True)
    chosen, gain = screen(states, changes)
    return np.isin(groups, chosen), {
        "views": views,
        "proposed_groups": len(families),
        "accepted_groups": chosen,
        "columns": ["hair_gain_px", "background_removed_px"],
        "per_view": gain.tolist(),
        "total": gain.sum(0).tolist(),
    }
