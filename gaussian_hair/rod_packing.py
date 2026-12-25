"""Eulerian volume constraint and compliant rest-length relaxation on guide rods."""

from itertools import product

import numpy as np
import torch
import torch.nn.functional as F

from .rod_geometry import respace, smooth, upsample


def pressure_step(points, volume, *, cell=3.5, limit=0.105):
    """Cloud-in-cell deposition and trilinear projection of excess density.

    Each quadrature sample carries its share of actual fiber volume in mm³.
    Air and underfilled cells never attract isolated fibers.
    """
    if cell <= 0 or limit <= 0:
        raise ValueError("Positive cell width and packing limit required")
    x = points.reshape(-1, 3)
    grid = (x - x.amin(0)) / cell + 2
    shape = (grid.amax(0).ceil().long() + 3).tolist()
    if np.prod(shape) > 64_000_000:
        raise ValueError("Packing grid too large")
    rho = x.new_zeros(shape)
    stride = torch.tensor([shape[1] * shape[2], shape[2], 1], device=x.device)
    p = grid.long()
    f = grid - p
    base = (p * stride).sum(1)
    mass = volume.flatten() / cell**3
    for corner in product((0, 1), repeat=3):
        offset = x.new_tensor(corner, dtype=torch.long)
        w = torch.where(offset.bool(), f, 1 - f).prod(1)
        rho.view(-1).scatter_add_(0, base + (offset * stride).sum(), mass * w)
    excess = (rho / limit - 1).clamp(min=0)
    gradient = torch.stack(torch.gradient(excess))
    uvw = 2 * grid / (x.new_tensor(shape) - 1) - 1
    push = (
        F.grid_sample(gradient[None], uvw.flip(1)[None, None, None], align_corners=True)
        .reshape(3, -1)
        .T
    )
    return (
        -0.08 * cell * push / push.norm(dim=1, keepdim=True).clamp(min=1)
    ).reshape_as(points), rho


def constraint(x, delta, inv_mass, rest, multiplier, compliance):
    """One Jacobi XPBD sweep with compliance scaled by the time step squared."""
    d = x[:, delta:] - x[:, :-delta]
    scale = inv_mass[:, :-delta] + inv_mass[:, delta:] + compliance
    change = -(d.norm(dim=2) - rest + compliance * multiplier) / scale
    multiplier.add_(change)
    force = change[:, :, None] * F.normalize(d, dim=2)
    return (F.pad(force, (0, 0, delta, 0)) - F.pad(force, (0, 0, 0, delta))) * inv_mass[
        ..., None
    ]


@torch.no_grad()
def settle_rods(
    model,
    seed,
    solid,
    *,
    stations=160,
    device="cuda",
    copies=16,
    steps=14,
    iterations=6,
):
    """Settle finite-volume guides under gravity with clamped follicle frames."""
    if steps < 1 or iterations < 1 or stations < 8 or copies < 1:
        raise ValueError("Invalid packing resolution")
    solid.to(device)
    p = smooth(respace(upsample(model["points"], stations), stations), 1.45)

    def send(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    rest = send(p)
    n = send(seed["normal"])
    spans = (1, 3)
    lengths = [(rest[:, k:] - rest[:, :-k]).norm(dim=2) for k in spans]
    arc = F.pad(lengths[0].cumsum(1), (1, 0))
    mobility = (arc / 12).clamp(0, 1)
    mass = mobility.square() * (3 - 2 * mobility)
    volume = (
        0.5
        * (F.pad(lengths[0], (1, 0)) + F.pad(lengths[0], (0, 1)))
        * np.pi
        * 0.04**2
        * copies
    )
    x = rest.clone()
    # Blend a tangent-plane cantilever into the fitted shape over the
    # first 12 mm. Do not prescribe a fixed height along the remaining arc.
    depth = ((rest - rest[:, :1]) * n[:, None]).sum(2)
    lift = (0.385 * arc - depth).clamp(min=0) * (1 - mass)
    x.add_(lift[..., None] * n[:, None])
    grav = x.new_tensor([0, 9806.65, 0]) * (1 / 300) ** 2
    velocity = torch.zeros_like(x)
    report = []
    for step in range(steps):
        last = x.clone()
        push, rho = pressure_step(x, volume)
        x.add_(mass[..., None] * (grav + 0.42 * velocity + push + 0.035 * (rest - x)))
        lambdas = [torch.zeros_like(a) for a in lengths]
        for _ in range(iterations):
            corr = sum(
                constraint(x, k, mass, l, lam, a)
                for k, l, lam, a in zip(
                    spans, lengths, lambdas, (0.003, 0.055), strict=True
                )
            )
            x += 0.23 * corr
            d, norm = solid(x.reshape(-1, 3))
            correction = (0.15 - d).clamp(0, 2.5)[:, None] * norm
            x[:, 1:] += correction.reshape_as(x)[:, 1:]
        velocity = x - last
        if step in (0, steps - 1):
            report.append(
                {
                    "peak_density": float(rho.max()),
                    "mean_pressure_step_mm": float(push.norm(dim=2).mean()),
                    "mean_move_mm": float((x - rest).norm(dim=2).mean()),
                    "min_distance_mm": float(d.reshape(x.shape[:2])[:, 1:].min()),
                }
            )
    return x.cpu().numpy(), report
