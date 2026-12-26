"""Convex scalp transport and a density measured per unit UV area."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _cubic(t):
    """Value and two derivatives in the local coordinate of a unit cell."""
    s = 1 - t
    return (
        torch.stack(
            (s**3, 4 - 6 * t * t + 3 * t**3, 4 - 6 * s * s + 3 * s**3, t**3), -1
        )
        / 6,
        torch.stack(
            (-0.5 * s * s, 1.5 * t * t - 2 * t, 2 * s - 1.5 * s * s, 0.5 * t * t), -1
        ),
        torch.stack((s, 3 * t - 2, 3 * s - 2, t), -1),
    )


@dataclass(frozen=True)
class Footprint:
    site: torch.Tensor
    weight: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    size: int


def stencil(uv, size):
    """Reusable differentiable cubic stencil for the equal-area scalp disk."""
    if uv.ndim != 2 or uv.shape[1] != 2 or type(size) is not int or size < 4:
        raise ValueError("Expected disk UV samples and a cubic lattice")
    extent = size - 3
    coord = uv.clamp(0, 1) * extent
    start = coord.long().clamp(0, extent - 1)
    x, y = (coord - start).unbind(-1)
    a, da, dda = _cubic(x)
    b, db, ddb = _cubic(y)
    base = start[:, 0] + size * start[:, 1]
    i = torch.arange(4, device=uv.device)
    site = base[:, None] + (i[None, :] + size * i[:, None]).flatten()

    def cross(u, v):
        return (v[:, :, None] * u[:, None, :]).flatten(1)

    return Footprint(
        site,
        cross(a, b),
        torch.stack((cross(da, b), cross(a, db)), 2),
        torch.stack((cross(dda, b), cross(da, db), cross(a, ddb)), 2),
        size,
    )


@dataclass(frozen=True)
class Allocation:
    offset: torch.Tensor
    mass: torch.Tensor
    determinant: torch.Tensor
    radius: torch.Tensor
    launch: torch.Tensor

    @property
    def density(self):
        """Relative area density in destination space, before normalization."""
        return self.mass / self.determinant


def transport(coefficients, stencil):
    """Evaluate T = grad(0.5 |u|² + phi) and the pullback mass.

    Bound each potential control by 0.10 cell². The two pure second
    derivatives of a cardinal cubic have absolute row sum at most 4,
    the mixed derivative at most 2.25. Thus the map's symmetric Jacobian
    has minimum eigenvalue >= 1 - 0.10 * 6.25, even across cell boundaries.
    Sampling already moves mass through T. Multiplying that same mass by
    the inverse determinant again would double count geometric compression.
    """
    size = stencil.size
    if coefficients.shape != (size, size, 5):
        raise ValueError("Expected potential, log mass, radius and two launch controls")
    values = coefficients.tanh().reshape(-1, 5)[stencil.site]
    phi = 0.10 * values[:, :, :1]
    offset = (stencil.first * phi).sum(1) / (size - 3)
    xx, xy, yy = (stencil.second * phi).sum(1).unbind(-1)
    jacobian = (1 + xx) * (1 + yy) - xy.square()
    prop = (values[:, :, 1:] * stencil.weight[:, :, None]).sum(1)
    return Allocation(
        offset,
        (0.53 * prop[:, 0]).exp(),
        jacobian,
        (0.208 * prop[:, 1]).exp(),
        prop[:, 2:] * prop.new_tensor([0.115, 0.19]),
    )


def direction(uv):
    """Inverse Lambert equal-area chart with a finite southern rim."""
    xy = 2 * uv - 1
    r2 = xy.square().sum(-1).clamp_max(1 - 1.0e-7)
    x, z = (xy * (2 * (1 - r2).sqrt())[:, None]).unbind(1)
    return torch.stack((x, 2 * r2 - 1, z), dim=1)


def tangent_patch(root, normal, center, uv, delta):
    """Local ray/plane intersection with a fade at chart tangencies."""
    radius = root - center
    ray = direction(uv + delta)
    cosine = (normal * ray).sum(-1, keepdim=True)
    fade = ((cosine - 0.30) / 0.28).clamp(0, 1)
    hit = ray * (radius * normal).sum(-1, keepdim=True) / cosine.clamp_min(0.30)
    return (hit - radius) * fade


def departure(q, normal, arc, offset, launch):
    """C2 return to the unchanged shaft, with a steered root derivative."""
    tangent = F.normalize(q[:, 1] - q[:, 0], dim=1)
    up = F.normalize(
        normal - (normal * tangent).sum(1, keepdim=True) * tangent, dim=1, eps=1.0e-6
    )
    side = torch.linalg.cross(tangent, up)
    turn = launch[:, 0:1] * up + launch[:, 1:2] * side
    length = arc[:, -1:]
    span = (0.56 * length).clamp(4, 26)
    u = (arc / span).clamp(0, 1)
    fade = (1 - u) ** 3 * (1 + 3 * u + 6 * u * u)
    return q + fade[..., None] * (offset[:, None] + arc[..., None] * turn[:, None])


def physical_radius(radii, gain, fine):
    """Preserve the independently measured fine-fiber band and terminal taper."""
    t = torch.linspace(0, 1, radii.shape[1], device=radii.device, dtype=radii.dtype)
    root = radii[:, 0]
    upper = torch.where(fine, 0.024, 0.052).to(radii.dtype)
    gain = (root * gain).clamp_min(0.018).minimum(upper) / root
    return radii * (1 + (gain[:, None] - 1) * (1 - t.square())[None])
