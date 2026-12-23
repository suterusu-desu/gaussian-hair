"""Marginal projected strand support for a fixed number of hair fibers."""

import cv2
import numpy as np

from .optical_depth import ease


def projected_area(x, view):
    """Visible centerline samples with foreshortened area per mm of diameter."""
    k, w = view["K"], view["W"]
    height, width = view["matte"].shape
    q = x @ w[:3, :3].T + w[:3, 3]
    z = q[:, :, 2].clip(1.0e-6)
    u, v = np.moveaxis((q @ k.T)[:, :, :2] / z[..., None], -1, 0)
    ix = u.astype(int).clip(0, width - 1)
    iy = v.astype(int).clip(0, height - 1)
    ok = (q[:, :, 2] > 0) & (z < view["depth"][iy, ix] + 0.5)
    ok &= (u >= 0) & (v >= 0) & (u < width) & (v < height)
    area = np.hypot(np.gradient(u, axis=1), np.gradient(v, axis=1)) * ok
    return iy, ix, area * (k[0, 0] / z)


def marginal_support(points, views, copies):
    """Approximate the change in visible agreement for an extra companion.

    Estimate the optical area of a bundle at roughly one pixel of blur.
    Weight each centerline sample by its visible, unabsorbed fraction.
    Saturated pixels have little influence on the population of a curl.
    """
    if not views:
        return np.ones(len(points))
    p = np.ascontiguousarray(points[:, ::2], dtype="f")
    value = np.zeros(len(points))
    observed = np.zeros(len(points))
    u = np.linspace(0, 1, p.shape[1])
    diameter = (0.078 * (1 - 0.17 * u) * (1 - 0.91 * ease((u - 0.80) / 0.20))).astype(
        "f"
    )
    for view in views:
        m = view["matte"].astype("f")
        iy, ix, area = projected_area(p, view)
        area *= diameter
        idx = iy * m.shape[1] + ix
        mass = np.bincount(idx.ravel(), weights=area.ravel(), minlength=m.size)
        tau = cv2.GaussianBlur(mass.reshape(m.shape).astype("f") * copies, (0, 0), 1.3)
        trans = np.exp(-tau[iy, ix])
        matte = cv2.GaussianBlur(m, (0, 0), 1.15)[iy, ix]
        value += (area * trans * (2 * matte - 1)).sum(1)
        observed += area.sum(1)
    ratio = value / (observed + 0.12 * np.mean(observed) + 1.0e-6)
    return np.exp(np.clip(8.5 * ratio, -2.5, 0.60))


def tip_margins(points, arcs, views, *, copies):
    """Score alternate endings against visible residual hair, in pixel area.

    The derivative of front-to-back alpha with respect to extra optical
    thickness is local transmittance. Reward covering a translucent pocket
    of foreground and charge for bare skin and clear background.
    """
    base = np.ascontiguousarray(points[:, ::3], dtype="f")
    candidates = np.ascontiguousarray(arcs, dtype="f")
    credit = np.zeros(len(arcs))
    cost = np.zeros(len(arcs))
    for view in views:
        mask = view["matte"].astype("f")
        y, x, a = projected_area(base, view)
        h, wid = mask.shape
        flat = np.bincount((y * wid + x).ravel(), weights=a.ravel(), minlength=h * wid)
        field = cv2.GaussianBlur(
            (flat.reshape(h, wid) * (0.06 * copies)).astype("f"), (0, 0), 1.75
        )
        y, x, a = projected_area(candidates, view)
        tail = np.linspace(1, 0.28, a.shape[1])
        optical = a * tail * np.exp(-field[y, x])
        matte = cv2.GaussianBlur(mask, (0, 0), 1.2)[y, x]
        credit += (optical * matte).sum(1)
        cost += (optical * (1 - matte)).sum(1)
    return credit / max(1, len(views)), cost / max(1, len(views))
