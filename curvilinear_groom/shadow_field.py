"""Bake how strands shadow each other into a small volume for real-time shading.

Dual scattering needs the number of fibers between a shading point and the
light. Voxelize projected fiber area together with its direction, march rays
from every voxel and keep the count as first-order harmonics over direction,
along with ambient visibility and the average unshadowed direction.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange


@njit
def _deposit(p, radius, origin, step, cells):
    n = cells.shape[0]
    for i in range(len(p)):
        for j in range(1, p.shape[1]):
            dx = p[i, j, 0] - p[i, j - 1, 0]
            dy = p[i, j, 1] - p[i, j - 1, 1]
            dz = p[i, j, 2] - p[i, j - 1, 2]
            length = np.sqrt(dx * dx + dy * dy + dz * dz)
            if length < 1e-9:
                continue
            count = max(1, int(np.ceil(2 * length / step)))
            area = (radius[i, j] + radius[i, j - 1]) * length / (count * step**3)
            x, y, z = dx / length, dy / length, dz / length
            for s in range(count):
                t = (s + 0.5) / count
                a = min(
                    n - 1, max(0, int((p[i, j - 1, 0] + t * dx - origin[0]) / step))
                )
                b = min(
                    n - 1, max(0, int((p[i, j - 1, 1] + t * dy - origin[1]) / step))
                )
                c = min(
                    n - 1, max(0, int((p[i, j - 1, 2] + t * dz - origin[2]) / step))
                )
                cell = cells[a, b, c]
                cell[0] += area
                cell[1] += area * x * x
                cell[2] += area * y * y
                cell[3] += area * z * z
                cell[4] += area * x * y
                cell[5] += area * x * z
                cell[6] += area * y * z


@njit(fastmath=True)
def _fetch(cells, x, y, z, ray):
    """Fibers crossed per mm in the ray direction, trilinear."""
    n = cells.shape[0]
    if not (-1 < x < n and -1 < y < n and -1 < z < n):
        return 0.0
    i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    fx, fy, fz = x - i, y - j, z - k
    value = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                u, v, w = i + a, j + b, k + c
                if not (0 <= u < n and 0 <= v < n and 0 <= w < n):
                    continue
                cell = cells[u, v, w]
                if cell[0] <= 0:
                    continue
                along = (
                    cell[1] * ray[0] ** 2
                    + cell[2] * ray[1] ** 2
                    + cell[3] * ray[2] ** 2
                    + 2 * cell[4] * ray[0] * ray[1]
                    + 2 * cell[5] * ray[0] * ray[2]
                    + 2 * cell[6] * ray[1] * ray[2]
                )
                # A fiber seen end-on hides nothing.
                density = np.sqrt(max(0.0, cell[0] * (cell[0] - along)))
                weight = (fx if a else 1 - fx) * (fy if b else 1 - fy)
                value += density * weight * (fz if c else 1 - fz)
    return value


@njit(parallel=True, fastmath=True)
def _march(cells, step, rays, out):
    n = cells.shape[0]
    for i in prange(n):
        for j in range(n):
            for k in range(n):
                for r in range(len(rays)):
                    ray = rays[r]
                    depth = 0.0
                    # Start half a voxel out, a strand does not shade itself.
                    t = 0.5
                    while True:
                        x, y, z = i + t * ray[0], j + t * ray[1], k + t * ray[2]
                        if not (-1 < x < n and -1 < y < n and -1 < z < n):
                            break
                        depth += _fetch(cells, x, y, z, ray)
                        t += 1.0
                    depth *= step
                    seen = np.exp(-depth)
                    out[i, j, k, 0] += depth
                    out[i, j, k, 4] += seen
                    for a in range(3):
                        out[i, j, k, 1 + a] += 3 * depth * ray[a]
                        out[i, j, k, 5 + a] += seen * ray[a]


@dataclass
class ShadowField:
    """Channels: mean fiber count, its slope over direction (3), visibility,
    mean visible direction (3), fiber area per volume. Voxel centers sit at
    origin + (index + 0.5) * step, in mm."""

    origin: np.ndarray
    step: float
    values: np.ndarray

    def sample(self, points):
        from scipy.ndimage import map_coordinates

        at = np.moveaxis((np.asarray(points) - self.origin) / self.step - 0.5, -1, 0)
        return np.stack(
            [
                map_coordinates(self.values[..., c], at, order=1, mode="nearest")
                for c in range(self.values.shape[-1])
            ],
            -1,
        )

    def count(self, points, direction):
        """Mean number of fibers from each point towards a unit direction."""
        v = self.sample(points)
        return (v[..., 0] + (v[..., 1:4] * direction).sum(-1)).clip(0)


def bake(points, radii, *, resolution=64, rays=48):
    """Shadow volume of rectangular strands."""
    p, r = np.asarray(points, "f8"), np.asarray(radii, "f8")
    if p.ndim != 3 or r.shape != p.shape[:2] or not 8 <= resolution <= 256 or rays < 8:
        raise ValueError("Expected rectangular strands and a sensible resolution")
    low, high = p.min((0, 1)), p.max((0, 1))
    step = float((high - low).max() * 1.04 / (resolution - 2))
    origin = (low + high) / 2 - step * resolution / 2
    cells = np.zeros((resolution,) * 3 + (7,))
    _deposit(p, r, origin, step, cells)
    from .light_meter import sphere

    out = np.zeros((resolution,) * 3 + (8,))
    _march(cells, step, sphere(rays), out)
    out /= rays
    values = np.concatenate((out, cells[..., :1]), -1).astype("f4")
    return ShadowField(origin, step, values)


def forward_attenuation(absorption, *, reflectance=0.046, samples=64):
    """Mean color kept by light that passes through one fiber.

    Absorption is per unit of fiber radius, as in the shading model.
    """
    a = np.asarray(absorption, float)
    h = (np.arange(samples) + 0.5) / samples
    path = 2 * np.sqrt(1 - (h / 1.55) ** 2)
    return (1 - reflectance) ** 2 * np.exp(-a[..., None] * path).mean(-1)


def write_dds(path, volume):
    """Store an XYZ RGBA half-float volume as a DirectX volume texture."""
    v = np.asarray(volume)
    if v.ndim != 4 or v.shape[3] != 4:
        raise ValueError("Expected four channels")
    x, y, z = v.shape[:3]
    # Caps, height, width, pitch and depth are set. DX10 header follows.
    head = struct.pack("<7I", 124, 0x80100F, y, x, x * 8, z, 1) + bytes(44)
    head += struct.pack("<2I4s5I", 32, 4, b"DX10", 0, 0, 0, 0, 0)
    head += struct.pack("<5I", 0x1000, 0x200000, 0, 0, 0)
    head += struct.pack("<5I", 10, 4, 0, 1, 0)
    with Path(path).open("wb") as f:
        f.write(b"DDS " + head)
        f.write(v.transpose(2, 1, 0, 3).astype("<f2").tobytes())


def read_dds(path):
    raw = Path(path).read_bytes()
    if raw[:4] != b"DDS " or raw[84:88] != b"DX10":
        raise ValueError("Unexpected texture header")
    y, x, _, z = struct.unpack_from("<4I", raw, 12)
    a = np.frombuffer(raw, "<f2", offset=148)
    return a.reshape(z, y, x, 4).transpose(2, 1, 0, 3)
