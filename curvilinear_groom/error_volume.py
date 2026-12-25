"""Where in space a groom disagrees with the photographs.

An error image tells which pixels are wrong, not at what depth. Take it as an X-ray
of an unknown error density: many views then fix the depth, as in tomography. The
density is a sum of ellipsoids, fitted to the error image of every rendered view.
Written from the equations of Hahlbohm et al., arXiv:2612.39566: line integrals of
truncated falloffs (4, 5), the fit (7, 8), the surface weighting (9), the score of a
primitive (10) and the choice of sources (11). The depth is z in the camera frame.

Differences for hair. Errors are compared at about a millimetre, because single
hairs never match pixel by pixel. Hair outside the solid outline adds its own error,
since a matte loses it. Nothing behind the skin can explain an error.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from . import eye_scores as eye

CUTOFF = {"gaussian": 2 * math.log(255), "epanechnikov": 7.0}
BAND = 0.02


def line_integral(r2, kind="gaussian"):
    """Exact integral of a unit falloff along a line at squared distance `r2`."""
    c = CUTOFF[kind]
    h = (c - r2).clamp_min(1e-9).sqrt()
    if kind == "epanechnikov":
        return 4 * h**3 / (3 * c)
    return math.sqrt(2 * math.pi) * (-0.5 * r2).exp() * torch.erf(h / math.sqrt(2))


def surface_weight(z, variance, moments, beta=BAND):
    """Share of an error that belongs to depth `z`, given what the pixel shows.

    An opaque surface keeps its errors near itself. Where light passes, an error
    may lie anywhere on the ray, and only other views can tell.
    """
    mean, spread, clear = moments.unbind(-1)
    band = spread + (beta * mean).square()
    wide = variance + band
    near = (band / wide.clamp_min(1e-12)).sqrt()
    near = near * (-0.5 * (z - mean).square() / wide.clamp_min(1e-12)).exp()
    return (1 - clear) * near + clear


def rotation(quaternion):
    w, x, y, z = F.normalize(quaternion, dim=-1).unbind(-1)
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )
    return torch.stack([torch.stack(row, -1) for row in rows], -2)


@dataclass
class Ellipsoids:
    """Error density in the scene: centers, orientations, log sizes, log densities."""

    mean: torch.Tensor
    quaternion: torch.Tensor
    log_scale: torch.Tensor
    log_density: torch.Tensor

    @classmethod
    def at(cls, points, size, density=1e-3):
        n = len(points)
        turn = points.new_zeros((n, 4))
        turn[:, 0] = 1
        return cls(
            points.clone(),
            turn,
            torch.full_like(points, math.log(size)),
            points.new_full((n,), math.log(density)),
        )

    def parameters(self):
        return [self.mean, self.quaternion, self.log_scale, self.log_density]

    def __len__(self):
        return len(self.mean)

    def in_camera(self, W, K, blur=0.3):
        """Center (3), precision matrix (6) and density (1) seen by one camera.

        Every ellipsoid grows by the footprint of a pixel and keeps its mass, or
        small ones would fall between the pixels.
        """
        R, t = W[:3, :3], W[:3, 3]
        m = self.mean @ R.T + t
        axes = (R @ rotation(self.quaternion)) * self.log_scale.exp()[:, None]
        grow = (blur * m[:, 2].clamp_min(1e-3) / K[0, 0]) ** 2
        s = axes @ axes.transpose(1, 2)
        a, b, c = s[:, 0, 0] + grow, s[:, 0, 1], s[:, 0, 2]
        d, e, f = s[:, 1, 1] + grow, s[:, 1, 2], s[:, 2, 2] + grow
        x, y, z = d * f - e * e, c * e - b * f, b * e - c * d
        det = a * x + b * y + c * z
        cofactors = (x, y, z, a * f - c * c, b * c - a * e, a * d - b * b)
        precision = torch.stack(cofactors, 1) / det[:, None]
        mass = self.log_density + self.log_scale.sum(1) - 0.5 * det.log()
        return torch.cat((m, precision, mass.exp()[:, None]), 1), (a, b, c, d, e, f)


@torch.no_grad()
def outline(blob, covariance, K, shape, cutoff):
    """Pixel box of the exact silhouette, as (x0, y0, x1, y1)."""
    h, w = shape
    x, y, z = blob[:, :3].double().unbind(1)
    a, b, c, d, e, f = (cutoff * v.double() for v in covariance)
    low = z * z - f
    ok = (low > 0) & (z > 1e-3)
    low = torch.where(ok, low, 1.0)
    # Image lines that touch the dual quadric of the ellipsoid.
    rows = []
    for (p, q, shift), size in zip(K[:2].tolist(), (w, h), strict=True):
        along = p * x + q * y
        middle = (along * z - p * c - q * e) / low
        spread = p * p * a + 2 * p * q * b + q * q * d
        half = middle.square() - (along.square() - spread) / low
        half = half.clamp_min(0).sqrt()
        rows.append((middle - half + shift - 0.5).floor().clamp(0, size))
        rows.append((middle + half + shift + 0.5).ceil().clamp(0, size))
    x0, x1, y0, y1 = rows
    out = torch.stack((x0, y0, x1, y1), 1).int()
    out[~ok] = 0
    return out.contiguous()


def _reference(blob, box, inverse, shape, moments, wall, kind, beta):
    """Differentiable sum over all ellipsoid and pixel pairs, for any device."""
    h, w = shape
    span = (box[:, 2:] - box[:, :2]).clamp_min(0).long()
    count = span.prod(1)
    own = torch.arange(len(box), device=box.device).repeat_interleave(count)
    lane = torch.arange(len(own), device=box.device) - (count.cumsum(0) - count)[own]
    x = box[own, 0] + lane % span[own, 0].clamp_min(1)
    y = box[own, 1] + lane // span[own, 0].clamp_min(1)
    pixel = y.long() * w + x.long()
    at = torch.stack((x + 0.5, y + 0.5, torch.ones_like(x, dtype=blob.dtype)), 1)
    d = at.to(blob) @ inverse.T
    m, g, rho = blob[own, :3], blob[own, 3:9], blob[own, 9]
    G = g[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].view(-1, 3, 3)
    e = m - m[:, 2:] * d
    Gd, Ge = ((G * v[:, None]).sum(2) for v in (d, e))
    k2 = (d * Gd).sum(1)
    a = (e * Gd).sum(1)
    r2 = (e * Ge).sum(1) - a * a / k2
    z = m[:, 2] + a / k2
    hit = r2 < CUTOFF[kind]
    if wall is not None:
        hit = hit & (z <= wall.flatten()[pixel])
    size = rho * (d.square().sum(1) / k2).sqrt() * line_integral(r2.clamp_max(20), kind)
    if moments is not None:
        size = size * surface_weight(z, 1 / k2, moments.view(-1, 3)[pixel], beta)
    size = torch.where(hit, size, 0.0)
    return size.new_zeros(h * w).index_add(0, pixel, size).view(h, w)


class _Cast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blob, box, inverse, shape, moments, wall, kind, beta, probe):
        from .hair_splat_gpu import _backend, _launch

        h, w = shape
        image = blob.new_zeros((h, w))
        ctx.fixed = (w, h, int(kind == "gaussian"), beta)
        ctx.probe = probe
        ctx.save_for_backward(blob, box, inverse, moments, wall, image)
        with torch.cuda.device(blob.device):
            args = (inverse, blob, box, moments, wall, image, None, None, None, None)
            _launch(_backend(), "cast_errors", len(blob), *ctx.fixed, *args)
        return image

    @staticmethod
    def backward(ctx, grad):
        from .hair_splat_gpu import _backend, _launch

        blob, box, inverse, moments, wall, image = ctx.saved_tensors
        out, share, error = torch.empty_like(blob), None, None
        if ctx.probe is not None:
            error = ctx.probe["error"].contiguous()
            share = ctx.probe["share"] = blob.new_empty(len(blob))
        with torch.cuda.device(blob.device):
            grad = grad.contiguous()
            args = (inverse, blob, box, moments, wall, image, grad, error, out, share)
            _launch(_backend(), "cast_errors", len(blob), *ctx.fixed, *args)
        return out, *[None] * 8


def project(
    volume,
    W,
    K,
    shape,
    moments=None,
    wall=None,
    *,
    kind="gaussian",
    beta=BAND,
    backend="auto",
    probe=None,
):
    """Optical depth of the error density along every pixel ray of a camera.

    With `moments` (depth, variance and transmittance of the judged model) the
    contribution of every ellipsoid is weighted toward the visible surface. `wall`
    is the depth of the skin. A `probe` holds the error image and receives the part
    of it that every ellipsoid explains.
    """
    blob, covariance = volume.in_camera(W, K)
    box = outline(blob, covariance, K, shape, CUTOFF[kind])
    inverse = torch.linalg.inv(K.double()).to(blob).contiguous()
    if backend == "native" or (backend == "auto" and blob.is_cuda):
        if blob.dtype != torch.float32:
            raise ValueError("The native projector works in float32")
        moments = None if moments is None else moments.contiguous()
        wall = None if wall is None else wall.contiguous()
        blob = blob.contiguous()
        return _Cast.apply(blob, box, inverse, shape, moments, wall, kind, beta, probe)
    return _reference(blob, box, inverse, shape, moments, wall, kind, beta)


def similarity(a, b, sigma=1.5):
    """SSIM of every pixel for images with channels first."""
    mean_a, mean_b = eye.blur(a, sigma), eye.blur(b, sigma)
    var_a = eye.blur(a * a, sigma) - mean_a.square()
    var_b = eye.blur(b * b, sigma) - mean_b.square()
    both = eye.blur(a * b, sigma) - mean_a * mean_b
    top = (2 * mean_a * mean_b + 1e-4) * (2 * both + 9e-4)
    return top / ((mean_a.square() + mean_b.square() + 1e-4) * (var_a + var_b + 9e-4))


@torch.no_grad()
def error_image(image, photo, *, halo=None, mix=0.2, halo_weight=0.5):
    """Error of every pixel. `halo` holds the loose hair of both pictures."""
    a, b = (x.permute(2, 0, 1) for x in (image, photo))
    out = (1 - mix) * (a - b).abs().mean(0)
    out = out + mix * (1 - similarity(a, b)).mean(0)
    if halo is not None:
        out = out + halo_weight * (halo[0] - halo[1]).abs()
    return out


def volume_loss(depth, error, mass=0.01):
    return ((depth - error).square() + mass * depth).mean()


@dataclass
class ErrorVolume:
    """Ellipsoids that follow the errors of a model while it is being changed."""

    body: Ellipsoids
    smallest: float
    largest: float
    kind: str = "gaussian"
    rate: float = 1.0
    seed: int = 0
    steps: int = 0
    log: list = field(default_factory=list)

    def __post_init__(self):
        for p in self.body.parameters():
            p.requires_grad_()
        # Rates in mm for places, and per e-fold for sizes and densities.
        rates = [0.12 * self.smallest, 0.006, 0.02, 0.05]
        groups = [
            {"params": [p], "lr": lr}
            for p, lr in zip(self.body.parameters(), rates, strict=True)
        ]
        self.solver = torch.optim.Adam(groups, eps=1e-12)
        self.rng = torch.Generator(self.body.mean.device).manual_seed(self.seed)
        n = len(self.body)
        self.explained = self.body.mean.new_zeros(n)
        self.pull = self.body.mean.new_zeros(n)
        self.seen = self.body.mean.new_zeros(n)

    @classmethod
    def around(cls, points, count, extent, *, spacing=1.0, reach=16.0, seed=0, **kw):
        """Start on the hair and in the open air within `reach` mm around it."""
        rng = torch.Generator(points.device).manual_seed(seed)
        pick = torch.randint(len(points), (count,), generator=rng, device=points.device)
        start = points[pick].clone()
        far = torch.rand(count, 1, generator=rng, device=points.device)
        # Two thirds start on the hair itself.
        far = torch.where(far < 0.67, 0.1, (far - 0.67) / 0.33) * reach
        way = torch.randn(count, 3, generator=rng, device=points.device)
        start += F.normalize(way, dim=1) * far
        small, large = 1.2 * spacing, 0.03 * extent
        body = Ellipsoids.at(start, min(2.5 * spacing, large))
        return cls(body, small, large, seed=seed, **kw)

    def update(self, cam, error, moments=None, wall=None, *, beta=BAND):
        """One step toward the error image of one view. Returns its projection."""
        self.solver.zero_grad(set_to_none=True)
        probe = {"error": error}
        depth = project(
            self.body,
            *cam,
            error.shape,
            moments,
            wall,
            kind=self.kind,
            beta=beta,
            probe=probe,
        )
        loss = volume_loss(depth, error)
        # Per pixel means would make the step depend on the size of the picture.
        (loss * error.numel()).backward()
        with torch.no_grad():
            grad = self.body.mean.grad.norm(dim=1)
            self.pull += grad
            self.seen += grad > 0
            if "share" in probe:
                self.explained += probe["share"]
        for p in self.body.parameters():
            p.grad.nan_to_num_(0, 0, 0)
        self.solver.step()
        with torch.no_grad():
            low, high = math.log(self.smallest), math.log(self.largest)
            self.body.log_scale.clamp_(low, high)
            self.body.log_density.clamp_(-16, 1)
        self.steps += 1
        self.log.append(float(loss.detach()))
        return depth.detach()

    @torch.no_grad()
    def relocate(self, share=0.05):
        """Turn the ellipsoids that explain least into copies where most is missing."""
        n, k = len(self.body), max(1, round(share * len(self.body)))
        mean = self.pull / self.seen.clamp_min(1)
        value = torch.where(self.seen > 0, self.explained / self.seen.clamp_min(1), 0)
        poor = value.argsort()[:k]
        rich = mean.clone()
        rich[poor] = -1
        rich = rich.argsort(descending=True)[:k]
        b = self.body
        axes = rotation(b.quaternion[rich]) * b.log_scale[rich].exp()[:, None]
        way = torch.randn(k, 3, generator=self.rng, device=axes.device).to(axes)
        shift = (axes @ way[..., None])[..., 0]
        b.mean[poor] = b.mean[rich] + 0.7 * shift
        for p in (b.quaternion, b.log_scale, b.log_density):
            p[poor] = p[rich]
        # Both halves share the density, so the projection stays the same.
        both = torch.cat((poor, rich))
        b.log_density[both] -= math.log(2)
        for p in b.parameters():
            state = self.solver.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key][poor] = 0
        for a in (self.explained, self.pull, self.seen):
            a.zero_()
        return n - k

    @torch.no_grad()
    def density(self, points, chunk=2048):
        """Error density at some places in space, per mm."""
        b = self.body
        inverse = rotation(b.quaternion) / b.log_scale.exp()[:, None]
        rho, out = b.log_density.exp(), []
        for q in points.split(chunk):
            near = q[:, None] - b.mean[None]
            r2 = torch.einsum("qnc,ncd->qnd", near, inverse).square().sum(2)
            fall = torch.where(r2 < CUTOFF["gaussian"], (-0.5 * r2).exp(), 0.0)
            out.append(fall @ rho)
        return torch.cat(out)


def rank(values):
    """Place of every value from 0, the smallest, to 1. Equal values share one."""
    values = np.asarray(values)
    return (rankdata(values) - 1) / max(1, len(values) - 1)


def sources(gradient, score, count, progress, rng, *, allowed=None):
    """Draw the primitives that deserve company, with replacement.

    Four fifths by gradient, which the error score takes over as the volume
    settles (`progress` from 0 to 1). The rest by the score itself.
    """
    score = np.asarray(score, float).clip(0)
    weight = rank(gradient) * ((1 - progress) + progress * (0.2 + rank(score)))
    if allowed is not None:
        weight, score = weight * allowed, score * allowed
    if not weight.sum() > 0 or not score.sum() > 0:
        return np.empty(0, int)
    first = round(0.8 * count)
    return np.r_[
        rng.choice(len(weight), first, p=weight / weight.sum()),
        rng.choice(len(score), count - first, p=score / score.sum()),
    ]
