"""Optical thickness and unsigned orientational order in a radial scalp chart."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr

from .raycast import cast


def unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-10)


def optical_integrals(
    origin, direction, field, *, reach, quantile=0.88, neighbors=384, footprint=0.65
):
    """Integrate finite half-rays through anisotropic extinction kernels in mm.

    Calibrate each Gaussian to its peak alpha on a central ray. Completing
    the square leaves one Gaussian CDF per ray/splat pair. The footprint
    is a world-space pixel filter, with mass compensation in the ray plane.
    A directional neighbor list truncates the angular tails of the mixture.
    """
    if not (0 < quantile < 1 and reach > 0 and neighbors >= 1 and footprint >= 0):
        raise ValueError("Invalid optical integration domain")
    x, cov, opacity = (np.asarray(field[k], float) for k in ("x", "cov", "opacity"))
    if not len(x) or cov.shape != (len(x), 3, 3) or opacity.size != len(x):
        raise ValueError("Malformed Gaussian field")
    val, vec = np.linalg.eigh(cov)
    axis = vec[:, :, 2]
    var = val.clip(1e-6)
    inv = (vec / (var[:, None] + footprint**2)) @ vec.transpose(0, 2, 1)
    weight = -np.log1p(-opacity.reshape(-1).clip(0, 1 - 1e-7))
    weight *= np.sqrt(np.prod(var[:, 1:] / (var[:, 1:] + footprint**2), axis=1))
    tree = cKDTree(unit(x - origin))
    ray = unit(direction)
    start = np.linalg.norm(direction, axis=1)
    result = np.zeros((len(ray), 4))
    for lo in range(0, len(ray), 384):
        block = slice(lo, lo + 384)
        d = ray[block]
        j = tree.query(d, k=min(len(x), neighbors), workers=3)[1].reshape(len(d), -1)
        r = (x[j] - origin) - direction[block, None]
        Q = inv[j]
        a = np.einsum("ni,nkij,nj->nk", d, Q, d).clip(1e-10)
        mu = np.einsum("ni,nkij,nkj->nk", d, Q, r) / a
        miss = (np.einsum("nki,nkij,nkj->nk", r, Q, r) - a * mu**2).clip(0)
        scale = np.sqrt(a)
        bottom = ndtr(-mu * scale)
        tau = weight[j] * np.exp(-0.5 * miss)
        mass = tau * (ndtr((reach - mu) * scale) - bottom)
        total = mass.sum(1)
        lower, upper = np.zeros(len(d)), np.full(len(d), float(reach))
        for _ in range(11):
            mid = (lower + upper) / 2
            under = ((ndtr((mid[:, None] - mu) * scale) - bottom) * tau).sum(
                1
            ) < total * quantile
            lower, upper = np.where(under, mid, lower), np.where(under, upper, mid)
        # A nearly isotropic splat has little authority over the director.
        orient = mass * (1 - var[j, 1] / var[j, 2])
        moment = np.einsum("nk,nki,nkj->nij", orient, axis[j], axis[j])
        p = np.linalg.eigvalsh(moment).clip(0)
        p /= p.sum(1, keepdims=True).clip(1e-14)
        rank = np.exp(-np.sum(p * np.log(p.clip(1e-14)), 1))
        result[block] = np.stack(
            (start[block], total, np.where(total > 1e-9, (lower + upper) / 2, 0), rank),
            1,
        )
    return result


def ease(t):
    u = t.clip(0, 1)
    return u * u * (3 - 2 * u)


@dataclass
class ScalpChart:
    center: np.ndarray
    rays: np.ndarray
    stats: np.ndarray
    boundary: np.ndarray

    def __post_init__(self):
        self.tree = cKDTree(self.rays)
        self.edge = cKDTree(self.boundary)
        self.reference = max(1e-6, np.percentile(self.stats[:, 1], 75))

    def sample(self, points):
        flat = points.reshape(-1, 3) - self.center
        d, idx = self.tree.query(unit(flat), k=6, workers=4)
        w = 1 / (d * d + 1e-4)
        z = np.einsum("ij,ijk->ik", w / w.sum(1, keepdims=True), self.stats[idx])
        return z.reshape(*points.shape[:-1], 4)

    def feather(self, roots):
        optical = self.sample(roots)[:, 1]
        depth = ease(optical / self.reference)
        width = 10 - 3 * depth
        edge = self.edge.query(roots)[0]
        return ease(edge / width) * (0.76 + 0.24 * depth)

    @classmethod
    def build(cls, host, field, *, rays=24576, quantile=0.88):
        # The chart includes the temples and forehead beyond the growth mask.
        i = np.arange(rays) + 0.5
        y = 1 - 2 * i / rays
        angle = np.pi * (3 - np.sqrt(5)) * i
        r = np.sqrt(1 - y * y)
        unit_ray = np.column_stack((r * np.cos(angle), y, r * np.sin(angle)))
        face, _, dist = cast(
            host.scene, np.broadcast_to(host.center, unit_ray.shape), unit_ray
        )
        ok = (face >= 0) & (dist > host.width * 0.15) & (dist < host.width)
        if ok.sum() < 6:
            raise ValueError("Unable to trace the radial scalp chart")
        ray = unit_ray[ok]
        stats = optical_integrals(
            host.center,
            ray * dist[ok, None],
            field,
            reach=host.width * 0.55,
            quantile=quantile,
        )
        t = host.t[host.eligible]
        edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        e, n = np.unique(edges, axis=0, return_counts=True)
        return cls(host.center, ray, stats, host.v[e[n == 1]].mean(1))
