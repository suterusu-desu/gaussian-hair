"""Marginal projected strand support for a fixed number of hair fibers."""

from typing import NamedTuple

import cv2
import numpy as np
from numba import njit

from .optical_depth import ease
from .view_sampling import representative_indices


def projected_area(x, view, *, heading=False):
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
    du, dv = np.gradient(u, axis=1), np.gradient(v, axis=1)
    area = np.hypot(du, dv) * ok * (k[0, 0] / z)
    if heading:
        length = np.hypot(du, dv).clip(1.0e-8)
        return iy, ix, area, du / length, dv / length
    return iy, ix, area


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
        # The adjoint has the same footprint as the forward projection.
        # Reading only the pixel directly under a bundle misses most of
        # its exposed edge. Differentiate intersection - IoU * union.
        transmission = np.exp(-tau)
        intersection = ((1 - transmission) * m).sum()
        union = (1 - transmission * (1 - m)).sum()
        price = intersection / max(1.0, float(union))
        grad = transmission * (m - price * (1 - m))
        footprint = cv2.GaussianBlur(grad, (0, 0), 1.3)[iy, ix]
        value += (area * footprint).sum(1)
        # Keep saturated fibers in the competition. Their low visible
        # support is not evidence for removal from the dense volume.
        observed += (area * np.exp(-np.minimum(5, 0.6 * tau[iy, ix]))).sum(1)
    ratio = value / (observed + 0.19 * len(views) + 1.0e-6)
    return np.exp(np.clip(10 * ratio, -2.5, 0.7))


def halo_alpha(view):
    """Fractional opacity of photographed flyaways outside the dense mask.

    A dark-hair segmentation can be zero on a perfectly real subpixel strand.
    Reconstruct its missing alpha against the local studio surround, requiring
    a narrow negative luminance residual. Never infer hair from skin shading
    or a dark patch of the background alone.
    """
    m = view["matte"].astype("f")
    partial = np.where((m > 0.03) & (m < 0.55), m, 0.0)
    core = m > 0.5
    if "rgb" not in view or not core.any():
        return partial
    luma = cv2.cvtColor(view["rgb"], cv2.COLOR_RGB2GRAY).astype("f") / 255
    size = max(5, round(min(m.shape) / 100) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    # Estimate a local upper envelope. Unlike the global backdrop median
    # this follows low-frequency changes in exposure across the studio.
    bg = cv2.morphologyEx(luma, cv2.MORPH_CLOSE, se)
    fine = cv2.GaussianBlur(luma, (0, 0), max(0.65, size * 0.20)) - luma
    dark = float(np.median(luma[core]))
    mixed = (bg - luma) / np.maximum(bg - dark, 0.15)
    # A two-sided line residual rejects isolated low-frequency changes.
    alpha = (
        mixed.clip(0, 0.54)
        * ease((mixed - 0.022) / 0.04)
        * ease((fine - 0.003) / 0.025)
    )
    # RGB-only recovery is restricted to visible background near observed
    # hair. Supplied translucent mattes also remain valid over the host.
    dist = cv2.distanceTransform((~core).astype("u1"), cv2.DIST_L2, 3)
    alpha *= ease((10 * size - dist) / (3 * size))
    alpha[(view["depth"] < 1.0e5) | core] = 0
    return np.maximum(partial, alpha).astype("f")


def halo_texture(view):
    """Allow subpixel camera drift and retain local double-angle line direction."""
    a = halo_alpha(view)
    if not a.any():
        return np.zeros((*a.shape, 3), "f")

    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    sx, sy = cv2.Sobel(a, -1, 1, 0), cv2.Sobel(a, -1, 0, 1)
    # Gradient covariance rotated by ninety degrees. Low-coherence
    # intersections lose their angle vote without erasing opacity.
    moments = blur(
        np.stack((sy**2 - sx**2, -2 * sx * sy, sx**2 + sy**2), axis=-1), 1.75
    )
    tangent = moments[:, :, :2] / (moments[:, :, 2:] + 0.012)
    signal = 1 - np.exp(-13 * a)
    strength = (0.55 * blur(signal, 0.84) + 0.65 * blur(signal, 2.45)).clip(0, 1)
    return np.dstack((strength, tangent))


class ArcSupport(NamedTuple):
    """Per-trajectory evidence from the training split, before spatial competition."""

    credit: np.ndarray
    cost: np.ndarray
    signal: np.ndarray
    votes: np.ndarray
    peak: np.ndarray
    exposure: np.ndarray
    arc_peak: np.ndarray
    air: np.ndarray
    bend: np.ndarray


def tip_margins(points, arcs, views, *, copies, details=False, windows=None):
    """Visible credit, overdraw and multi-view evidence for a free curve.

    The opaque guide loss is deliberately unchanged. For a sparse bundle
    compare its much smaller optical depth against measured soft coverage,
    using directional agreement to resolve competing extensions.
    """
    base = np.ascontiguousarray(points[:, ::3], dtype="f")
    candidates = np.ascontiguousarray(arcs, dtype="f")
    credit = np.zeros(len(arcs))
    cost = np.zeros(len(arcs))
    signal = np.zeros(len(arcs))
    count = np.zeros(len(arcs), int)
    peak = np.zeros(len(arcs))
    exposed = np.zeros(len(arcs))
    arc_peak = np.zeros(len(arcs))
    air = np.zeros(len(arcs))
    hooks = np.zeros(len(arcs))
    # An arc lying in the horizon plane projects to a flat blade for
    # practically the entire orbit. Penalize these only for free curls;
    # do not change directional scores of the dense sheet or the singles.
    silhouette = np.ptp(arcs[:, :, 1], axis=1) / np.linalg.norm(
        np.diff(arcs, axis=1), axis=2
    ).sum(1).clip(1e-6)
    blade = ease((0.33 - silhouette) / 0.21)
    total_bend = np.zeros(len(arcs))
    side_weight = np.zeros(len(arcs))
    spurs = np.zeros(len(arcs))
    for view in views:
        mask = view["matte"].astype("f")
        y, x, a = projected_area(base, view)
        h, wid = mask.shape
        flat = np.bincount((y * wid + x).ravel(), weights=a.ravel(), minlength=h * wid)
        field = cv2.GaussianBlur(
            (flat.reshape(h, wid) * (0.06 * copies)).astype("f"), (0, 0), 1.75
        )
        y, x, a, dx, dy = projected_area(candidates, view, heading=True)
        cos, sin = dx * dx - dy * dy, 2 * dx * dy
        tail = np.linspace(1, 0.28, a.shape[1], dtype="f")
        optical = a * tail * np.exp(-field[y, x])
        matte = cv2.GaussianBlur(mask, (0, 0), 1.2)[y, x]
        soft, tx, ty = np.moveaxis(halo_texture(view)[y, x], -1, 0)
        aligned = soft * (0.80 + 0.20 * (tx * cos + ty * sin))
        support = matte + (1 - matte) * (1 - np.exp(-5 * aligned))
        if details:
            z0 = max(
                1.0, float(view["W"][2, :3] @ base[:, 0].mean(0) + view["W"][2, 3])
            )
            px = max(0.25, float(view["K"][0, 0]) / z0)
            empty = (field < 0.52).astype("u1")
            empty[view["depth"] < 1.0e5] = 0
            d = cv2.distanceTransform(empty, cv2.DIST_L2, 3)[y, x] / px
            span = d.max(1)
            # Demand actual open space outside the optically thick sheet.
            # Reward an observed *arc* rather than a single grazing pixel.
            matched = (a * support * ease(d / 5.0)).sum(1) / px**2
            egress = ease((span - 1.8) / 6.8) * ease((25 - span) / 9)
            # A strong space curve seen end-on can project to a spike.
            # Compare exposed arc length to its projected chord in views
            # with evidence for the entire bend, including its far side.
            ds = a * ease(d / 2.2)
            chord = np.hypot((ds * dx).sum(1), (ds * dy).sum(1))
            bend = 1 - chord / ds.sum(1).clip(1.0e-6)
            visible = egress * (1 - np.exp(-matched / 4))
            hooks = np.maximum(hooks, visible * ease((bend - 0.008) / 0.11))
            # A single curved view may hide an almost straight extension
            # against every other silhouette. Accumulate across glancing
            # views, weighting the visible portion outside the thick sheet.
            wing = ease((span - 4) / 6) * (1 - np.exp(-ds.sum(1) / (6 * px**2)))
            if windows is not None:
                # Save the location in millimeters of the most exposed
                # sample in each view for projected coverage allocation.
                row = np.arange(len(x))
                j = d.argmax(1)
                strength = wing * (0.18 + 0.82 * visible) * ease((bend - 0.002) / 0.044)
                windows.append((x[row, j] / px, y[row, j] / px, strength))
            side_weight += wing
            total_bend += wing * ease((bend - 0.002) / 0.037)
            supported_ray = (ds * support).sum(1) / ds.sum(1).clip(1.0e-6)
            needle = wing * ease((0.018 - bend) / 0.017) * (1 - supported_ray)
            spurs = np.maximum(spurs, needle)
            exposed += visible
            arc_peak = np.maximum(arc_peak, egress * (1 - np.exp(-matched / 7)))
            air = np.maximum(air, span)
        positive = (optical * support).sum(1)
        negative = (optical * (1 - support)).sum(1)
        witness = (optical * aligned * (1 - matte)).sum(1)
        credit += positive
        cost += negative
        signal += witness
        count += witness > 0.28
        peak = np.maximum(peak, witness)
    n = max(1, len(views))
    if details:
        return ArcSupport(
            credit / n,
            cost / n,
            signal / n,
            count,
            peak,
            exposed,
            arc_peak,
            air,
            0.44 * hooks
            + 1.04 * total_bend / side_weight.clip(1.0)
            - 0.86 * spurs
            - 0.72 * blade * (side_weight > 0),
        )
    return credit / n, cost / n


@njit
def _masses(p, r, K, W, depth, selected):
    # Midpoint quadrature in material coordinates. Each segment contributes
    # its area in the projected plane after a visibility test.
    h, w = depth.shape
    n, k = p.shape[:2]
    total = np.zeros(h * w, np.float32)
    rows = np.zeros((n, k - 1), np.int32)
    m = np.zeros((n, k - 1), np.float32)
    scale = np.sqrt(K[0, 0] * K[1, 1])
    for i in range(n):
        a = b = z = 0.0
        for j in range(k):
            x, y, d = p[i, j]
            cx = W[0, 0] * x + W[0, 1] * y + W[0, 2] * d + W[0, 3]
            cy = W[1, 0] * x + W[1, 1] * y + W[1, 2] * d + W[1, 3]
            cz = W[2, 0] * x + W[2, 1] * y + W[2, 2] * d + W[2, 3]
            u = (K[0, 0] * cx + K[0, 1] * cy) / max(cz, 1.0e-6) + K[0, 2]
            v = K[1, 1] * cy / max(cz, 1.0e-6) + K[1, 2]
            if j > 0 and z > 0 and cz > 0 and 0 <= u + a < 2 * w and 0 <= v + b < 2 * h:
                ix = int((u + a) * 0.5)
                iy = int((v + b) * 0.5)
                if 0.5 * (cz + z) <= depth[iy, ix] + 0.3:
                    flat = iy * w + ix
                    mass = (
                        2
                        * scale
                        * np.hypot(u - a, v - b)
                        * (r[i, j] + r[i, j - 1])
                        / (cz + z)
                    )
                    if selected[i]:
                        total[flat] += mass
                    rows[i, j - 1] = flat
                    m[i, j - 1] = mass
            a, b, z = u, v, cz
    return total.reshape((h, w)), rows, m


@njit
def _readout(rows, area, footprint):
    value = np.zeros(len(rows))
    for i in range(len(rows)):
        for j in range(rows.shape[1]):
            value[i] += footprint[rows[i, j]] * area[i, j]
    return value


def compare_siblings(parts, selected, views):
    """Spend opaque density on the individual companions with residual support."""
    p = np.concatenate([x["points"][:, ::3] for x in parts])
    r = np.concatenate([x["radii"][:, ::3] for x in parts])
    if not views:
        return np.zeros(len(p))
    live = np.zeros(len(p), bool)
    live[selected] = True
    gain = np.zeros(len(p))
    views = [views[j] for j in representative_indices(views, 26)]
    for v in views:
        m = v["matte"].astype("f")
        field, pixel, amount = _masses(
            p, r, v["K"], v["W"], v["depth"].astype("f"), live
        )
        tau = cv2.GaussianBlur(field, (0, 0), 1.38)
        transmission = np.exp(-tau)
        intersection = ((1 - transmission) * m).sum()
        price = intersection / max(1.0, float((1 - transmission * (1 - m)).sum()))
        partial = halo_texture(v)[:, :, 0]
        # Charge clear rays and reward newly covered matte. The
        # continuous min/max transition has no positive lobe in empty
        # space, even on a view with a very small overlap price.
        expected = m + 0.08 * partial * (1 - m)
        prediction = cv2.GaussianBlur(1.0 - transmission, (0, 0), 0.76)
        benefit = ease((expected - prediction + 0.11) / 0.22) * np.minimum(
            1.0, expected / 0.10
        )
        grad = transmission * ((0.45 * expected + 0.55 * benefit) * (1 + price) - price)
        readout = cv2.GaussianBlur(grad, (0, 0), 1.38)
        gain += _readout(pixel, amount, readout.ravel())
    gain /= len(views)
    return gain


class Contours:
    """Diminishing returns for overlapping curl silhouettes in each view."""

    def __init__(self, points, arcs, views, copies):
        windows = []
        tip_margins(points, arcs, views, copies=copies, details=True, windows=windows)
        self.x, self.y, self.weight = np.stack(windows, axis=-1).astype("f")
        self.total = self.weight.sum(1).clip(0.25)
        self.free = self.weight.copy()

    def priority(self):
        """Fraction of evidence still unexplained, discounting weak traces."""
        return (self.free.sum(1) / self.total) * np.minimum(1.0, self.total / 1.4)

    def occupy(self, index):
        d2 = (self.x - self.x[index]) ** 2 + (self.y - self.y[index]) ** 2
        self.free *= 1 - np.exp(-d2 / (2 * 12.0**2)) * np.minimum(
            1.0, self.weight[index] * 1.9
        )
