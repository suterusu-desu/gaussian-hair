"""Three optical paths in an analytic cuticle model, with a tensor reference.

SH coefficients describe log radiance. Each cone samples an order-two
environment, convolved with its own angular spread. Distances inside a
fiber are measured in fiber radii. Only E, P and beta are intrinsic.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .pigment import ETA, EU, PHEO


@dataclass(frozen=True)
class FiberLight:
    tangent: torch.Tensor
    view: torch.Tensor
    material: torch.Tensor
    illumination: torch.Tensor
    basis: torch.Tensor | None = None

    def normalized(self):
        t, v, m, sh = self.tangent, self.view, self.material, self.illumination
        if (
            t.ndim != 2
            or t.shape[1] != 3
            or v.shape != t.shape
            or m.shape != (len(t), 4)
            or sh.shape != (9, 3)
            or not t.is_floating_point()
            or any(a.device != t.device or a.dtype != t.dtype for a in (v, m, sh))
        ):
            raise ValueError(
                "Expected matching fiber directions, E/P/beta/depth and RGB SH2"
            )
        if self.basis is not None and (
            self.basis.shape != (2, 3)
            or self.basis.dtype != t.dtype
            or self.basis.device != t.device
        ):
            raise ValueError("Invalid absorption basis")
        return (F.normalize(t, dim=1), F.normalize(v, dim=1), m, sh)


def absorption(eu, pheo, basis=None):
    """Beer extinction from eumelanin and pheomelanin, per fiber radius."""
    if basis is None:
        basis = eu.new_tensor([EU, PHEO])
    return eu[..., None] * basis[0] + pheo[..., None] * basis[1]


def light_basis(d, variance):
    """Unnormalized real harmonics weighted by the spherical heat kernel."""
    x, y, z = d.unbind(-1)
    b = torch.stack((x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1), -1)
    r = (-variance[..., None]).exp()
    return torch.cat((torch.ones_like(r), d * r, b * r.pow(3)), -1)


def path_amplitudes(sin_view, extinction, depth):
    """R, TT, TRT and a local two-stream approximation for diffuse return."""
    mu = (1.000001 - sin_view.square()).clamp_min(1.0e-6).sqrt()
    f0 = ((ETA - 1) / (ETA + 1)) ** 2
    fresnel = f0 + (1 - f0) * (1 - mu).pow(5)
    chord = 2 * (1 - sin_view.square() / ETA**2).rsqrt()
    att = (-chord * extinction).exp()
    transmit = (1 - fresnel).square()
    # Single-scattered radiance is lost to neighbors. Of the intercepted
    # flux only the surviving, returned fraction illuminates this segment.
    direct = (-0.49 * depth).exp()
    thru = (-0.88 * depth).exp()
    rho = fresnel + transmit * att * (1 + fresnel * att)
    diffuse = (1 - direct) * 0.46 * rho.square() / (1 - 0.48 * rho)
    return (
        direct * fresnel,
        thru * transmit * att,
        direct * transmit * fresnel * att.square(),
        diffuse,
    )


def lobes(t, v, mat, sh, basis=None):
    """Reference paths ordered as surface, transmission, internal and scatter.

    The longitudinal half-angle shifts are -2a, a and 4a for a 3 degree
    cuticle tilt. The transmitted path comes from the opposite azimuth.
    Longitudinal and azimuthal spreads use an isotropic SH moment match.
    """
    eu, ph, beta, tau = mat.split(1, dim=-1)
    s = (t * v).sum(-1, keepdim=True).clamp(-1, 1)
    c = (1.000001 - s.square()).clamp_min(1.0e-6).sqrt()
    b = (v - s * t) / c
    sigma = absorption(eu[:, 0], ph[:, 0], basis)
    powers = path_amplitudes(s, sigma, tau)
    tilt = t.new_tensor([-12.0, 6.0, 24.0]).deg2rad()
    paths = []
    for j, (az, k, floor) in enumerate(
        ((1.0, 1.0, 0.09), (-1.0, 0.38, 0.025), (1.0, 2.4, 0.07))
    ):
        sin, cos = tilt[j].sin(), tilt[j].cos()
        ray = (c * sin - s * cos) * t + (c * cos + s * sin) * az * b
        h = light_basis(ray, floor + k * beta[:, 0].square())
        light = (h @ sh).clamp(-11, 7).exp()
        paths.append(light * powers[j])
    paths.append(sh[0].clamp(-11, 7).exp() * powers[3])
    return torch.stack(paths, dim=1)


def radiance(optics, *, native=True):
    """Linear RGB before per-pixel depth testing and ordered transmittance."""
    t, v, m, sh = optics.normalized()
    if native and t.is_cuda and t.dtype == torch.float32 and len(t):
        from .hair_splat_gpu import shade_fibers

        sigma = absorption(m[:, 0], m[:, 1], optics.basis)
        return shade_fibers(t, v, torch.cat((sigma, m[:, 2:]), dim=1), sh)
    return lobes(t, v, m, sh, optics.basis).sum(1)
