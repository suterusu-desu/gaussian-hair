"""Area-preserving voxelization of finite optical fibers in millimeters."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates


@njit
def _sweep(p, radius, origin, step, cells):
    # Integrate projected strip area. No bridging between adjacent curves.
    # Sub-cell quadrature matters on decimated guides and long LOD chords.
    n = cells.shape[0]
    for i in range(len(p)):
        for j in range(1, p.shape[1]):
            x, y, z = p[i, j - 1]
            dx = p[i, j, 0] - x
            dy = p[i, j, 1] - y
            dz = p[i, j, 2] - z
            length = np.sqrt(dx * dx + dy * dy + dz * dz)
            count = max(1, int(np.ceil(2 * length / step)))
            for s in range(count):
                t = (s + 0.5) / count
                a = min(n - 1, max(0, int((x + t * dx - origin[0]) / step)))
                b = min(n - 1, max(0, int((y + t * dy - origin[1]) / step)))
                c = min(n - 1, max(0, int((z + t * dz - origin[2]) / step)))
                diameter = 2 * ((1 - t) * radius[i, j - 1] + t * radius[i, j])
                weight = diameter / (count * step * step)
                cells[a, b, c, 0] += weight * np.sqrt(dy * dy + dz * dz)
                cells[a, b, c, 1] += weight * np.sqrt(dx * dx + dz * dz)
                cells[a, b, c, 2] += weight * np.sqrt(dx * dx + dy * dy)


@dataclass(frozen=True)
class OpticalGrid:
    origin: np.ndarray
    step: float
    area: np.ndarray
    escape: np.ndarray

    def depth(self, xyz):
        """Effective optical depth, with free escape outside the padded box."""
        ijk = (np.asarray(xyz) - self.origin) / self.step - 0.5
        probability = map_coordinates(
            self.escape, np.moveaxis(ijk, -1, 0), order=1, mode="constant", cval=1.0
        )
        return -np.log(probability.clip(1e-6, 1))


def optical_grid(points, radii, resolution=64):
    """Six directional transmittances reduced after exponentiation.

    Coordinates use XYZ array order. Origin is the minimum voxel corner.
    Area is projected fiber area per cross section per axis, already
    integrated over one voxel. Include half the local voxel at its center.
    """
    p, r = np.asarray(points), np.asarray(radii)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or not len(p)
        or p.shape[1] < 2
        or r.shape != p.shape[:2]
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or (r <= 0).any()
        or type(resolution) is not int
        or not 8 <= resolution <= 256
    ):
        raise ValueError(
            "Expected finite 3D curves with positive station radii and a valid resolution"
        )
    lo = p.reshape(-1, 3).min(0).astype(float)
    hi = p.reshape(-1, 3).max(0).astype(float)
    step = float((hi - lo).max()) / (resolution - 4)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Zero optical volume")
    origin = (lo + hi - resolution * step) * 0.5
    cells = np.zeros((resolution,) * 3 + (3,), np.float32)
    _sweep(p.astype("f", copy=False), r.astype("f", copy=False), origin, step, cells)
    area = gaussian_filter(cells, (0.56, 0.56, 0.56, 0))
    out = np.zeros(area.shape[:-1], np.float32)
    for k in range(3):
        a = area[..., k]
        left = np.cumsum(a, axis=k) - 0.5 * a
        right = np.flip(np.cumsum(np.flip(a, k), axis=k), k) - 0.5 * a
        out += np.exp(-left) + np.exp(-right)
    return OpticalGrid(origin, step, area, out / 6)
