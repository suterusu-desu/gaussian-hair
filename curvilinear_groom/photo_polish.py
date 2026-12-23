"""Project visible strand slopes onto measured image tangent planes."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d


@njit(nogil=True)
def accumulate(p, w, k, depth, planes, out):
    """Accumulate a robust slope residual per segment, with two depth passes."""
    h, b = depth.shape
    front = depth.copy()
    for step in range(2):
        for i in range(len(p)):
            u = v = z = 0.0
            for j in range(p.shape[1]):
                x, y, t = p[i, j]
                a = w[0, 0] * x + w[0, 1] * y + w[0, 2] * t + w[0, 3]
                c = w[1, 0] * x + w[1, 1] * y + w[1, 2] * t + w[1, 3]
                d = w[2, 0] * x + w[2, 1] * y + w[2, 2] * t + w[2, 3]
                if d <= 0:
                    z = 0.0
                    continue
                a = a * k[0, 0] / d + k[0, 2]
                c = c * k[1, 1] / d + k[1, 2]
                if j and z > 0:
                    du, dv = a - u, c - v
                    count = min(64, 1 + int(max(abs(du), abs(dv))))
                    for r in range(count):
                        s = (r + 0.5) / count
                        ix = int(np.floor(u + du * s))
                        iy = int(np.floor(v + dv * s))
                        if ix < 0 or iy < 0 or ix >= b or iy >= h:
                            continue
                        dist = z + (d - z) * s
                        if step == 0:
                            front[iy, ix] = min(front[iy, ix], dist)
                        elif dist < depth[iy, ix] and dist < front[iy, ix] + 5:
                            nx, ny, nz, weight = planes[iy, ix]
                            if weight <= 0.01:
                                continue
                            dx, dy, dz = (
                                x - p[i, j - 1, 0],
                                y - p[i, j - 1, 1],
                                t - p[i, j - 1, 2],
                            )
                            dot = dx * nx + dy * ny + dz * nz
                            weight *= 1 / (
                                1
                                + 3 * dot * dot / (dx * dx + dy * dy + dz * dz + 1.0e-8)
                            )
                            weight *= max(0.1, 1 - (dist - front[iy, ix]) / 5) / count
                            out[i, j - 1, 0] -= nx * dot * weight
                            out[i, j - 1, 1] -= ny * dot * weight
                            out[i, j - 1, 2] -= nz * dot * weight
                            out[i, j - 1, 3] += weight
                u, v, z = a, c, d


def tangent_planes(view):
    """Pull back an unoriented image line through the perspective camera."""
    a = view["axis"].astype("f4")
    k = view["K"]
    theta = np.arctan2(a[..., 1], a[..., 0]) * 0.5
    y, x = np.indices(theta.shape, dtype="f4")
    u, v = -np.sin(theta), np.cos(theta)
    n = np.stack(
        [k[0, 0] * u, k[1, 1] * v, (k[0, 2] - x - 0.5) * u + (k[1, 2] - y - 0.5) * v],
        -1,
    )
    n = n @ view["W"][:3, :3]
    norm = np.linalg.norm(n, axis=-1)
    confidence = np.linalg.norm(a, axis=-1) * view["weight"]
    return np.dstack([n / norm[..., None].clip(1.0e-6), confidence]).astype("f4")


def polish(host, g, views, *, strength=1.08, workers=5, protect_mm=2.0):
    """One screened integration on centerlines, before sibling construction."""
    from .fiber_families import hairpins
    from .path_flux import arc, ease

    p = g["points"]
    if not len(views) or workers < 1:
        raise ValueError("Need training views and workers")
    workers = min(workers, len(views))

    def measure(group):
        acc = np.zeros((len(p), p.shape[1] - 1, 4), "f4")
        for index in group:
            view = views[index]
            accumulate(
                p, view["W"], view["K"], view["depth"], tangent_planes(view), acc
            )
        return acc

    with ThreadPoolExecutor(workers) as pool:
        votes = pool.map(measure, np.array_split(np.arange(len(views)), workers))
        total = next(votes)
        for batch in votes:
            total += batch
    accepted = visible = 0
    for lo in range(0, len(p), 2048):
        ix = slice(lo, lo + 2048)
        q = p[ix]
        votes = gaussian_filter1d(total[ix], 0.92, axis=1)
        visible += int((votes[:, :, 3] > 0.1).sum())
        delta = votes[:, :, :3] / (votes[:, :, 3:] + 0.15)
        # A screened antiderivative corrects local slopes while suppressing
        # large translation and low frequency drift in invisible intervals.
        s = np.zeros_like(q)
        s[:, 1:] = np.cumsum(delta, axis=1)
        s -= gaussian_filter1d(s, 6.0, axis=1, mode="nearest")
        weight = ease((arc(q) - protect_mm) / 8.0) * strength
        shift = s * weight[..., None]
        shift /= np.maximum(1.0, np.linalg.norm(shift, axis=-1, keepdims=True) / 2.5)
        shift[:, :2] = 0
        total[ix, :, :3] = shift[:, 1:]
    candidate = p.copy()
    candidate[:, 1:] += total[:, :, :3]
    ok = ~host.bad(candidate, g["radii"], g["host"]) & ~hairpins(candidate)
    accepted = int(ok.sum())
    p[ok] = candidate[ok]
    return {"views": len(views), "accepted": accepted, "visible_segments": visible}
