"""Image statistics that follow what an eye notices in hair.

Overlap and direction error reward a smooth helmet. These measures compare the
texture instead: how far neighboring strands disagree, how soft fine detail is,
how much translucent hair floats outside the outline and how broken the
profile looks. All are differentiable, so the same code scores and supervises.
"""

import math
from itertools import pairwise

import torch
import torch.nn.functional as F

BANDS = (0.7, 1.4, 2.8, 5.6, 11.2)


def blur(x, sigma):
    """Separable Gaussian over the last two axes. Edge pixels extend outward."""
    if sigma <= 0:
        return x
    radius = max(1, math.ceil(3.2 * sigma))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma).square())
    k = k / k.sum()
    flat = x.reshape(-1, 1, *x.shape[-2:])
    flat = F.pad(flat, (radius, radius, radius, radius), mode="replicate")
    flat = F.conv2d(flat, k[None, None, None])
    flat = F.conv2d(flat, k[None, None, :, None])
    return flat.reshape(x.shape)


def local_mean(x, mask, sigma):
    """Average over the part of a Gaussian window that lies inside the mask."""
    return blur(x * mask, sigma) / blur(mask, sigma).clamp_min(1e-4)


def log_luminance(rgb):
    """Display values in 0..1 to a log scale that resembles perceived contrast."""
    weight = rgb.new_tensor([0.2126, 0.7152, 0.0722])
    return ((rgb * weight).sum(-1).clamp_min(0) + 0.03).log()


def fill(image, mask, sigma=9.0):
    """Extend values smoothly past the mask so its edge is not a contrast."""
    return torch.lerp(local_mean(image, mask, sigma), image, mask)


def contrast(image, mask, window=12.0, bands=BANDS):
    """Local variance of each octave of detail, stacked over bands."""
    x = fill(image, mask)
    levels = [blur(x, s) for s in bands] + [blur(x, 2 * bands[-1])]
    rows = [
        local_mean((a - b).square(), mask, max(window, 2 * s))
        for s, (a, b) in zip(bands, pairwise(levels), strict=True)
    ]
    return torch.stack(rows)


def orientation(image, mask, scale=1.0, pool=2.5):
    """Unit double-angle strand axis per pixel from a structure tensor."""
    g = blur(fill(image, mask), scale)
    gx = F.pad((g[:, 2:] - g[:, :-2]) * 0.5, (1, 1))
    gy = F.pad((g[2:] - g[:-2]) * 0.5, (0, 0, 1, 1))
    # The gradient is across a strand, hence the reversed sign.
    c, s = blur(torch.stack((gy.square() - gx.square(), -2 * gx * gy)), pool)
    size = (c.square() + s.square() + 1e-14).sqrt()
    return torch.stack((c, s)) / size


def flow_mean(axis, mask, window=12.0):
    """Mean axis of a neighborhood. Its length is 1 when all strands agree."""
    return local_mean(axis, mask, window)


def variety(axis, mask, window=12.0):
    """Zero for perfectly combed hair, one where directions cancel out."""
    mean = flow_mean(axis, mask, window)
    return 1 - (mean.square().sum(0) + 1e-10).sqrt()


def linear(v):
    """Light behind display values in 0..1."""
    v = v.clamp(0, 1)
    return torch.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92)


def soft_alpha(rgb, dark=0.082):
    """Coverage by dark hair against a plain, brighter backdrop in 0..1 RGB.

    A pixel half covered by hair has half the light, but far more than half the
    display value. Coverage must be read from light, as a renderer reports it.
    """
    lum = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])).sum(-1)
    n = max(4, min(lum.shape) // 36)
    backdrop = lum[:n, :n].median()
    shade = (backdrop - lum) / (backdrop - dark).clamp_min(0.05)
    top, low = linear(backdrop), linear(backdrop.new_tensor(dark))
    a = ((top - linear(lum)) / (top - low).clamp_min(0.02)).clamp(0, 1)
    # The noise of the backdrop is even in display values.
    return torch.where(shade > 0.045, a, 0.0)


def _morph(mask, radius, grow):
    size = 2 * max(1, round(radius)) + 1
    t = torch.arange(size, device=mask.device) - size // 2
    disk = (t[:, None] ** 2 + t[None] ** 2) <= (size / 2) ** 2
    count = F.conv2d(
        mask[None, None].float(), disk[None, None].float(), padding=size // 2
    )[0, 0]
    if grow:
        return count > 0.5
    # Beyond the frame counts as inside, so a cropped shape keeps its edge.
    full = F.conv2d(
        torch.ones_like(mask[None, None], dtype=torch.float32),
        disk[None, None].float(),
        padding=size // 2,
    )[0, 0]
    return count > full - 0.5


def core(alpha, px):
    """Opaque bulk with every thin wisp removed. px is pixels per mm."""
    solid = _morph(_morph(alpha > 0.55, 2.3 * px, True), 2.3 * px, False)
    return _morph(_morph(solid, 7.5 * px, False), 7.5 * px, True)


def distance(mask, limit):
    """Pixel distance outside a mask, up to a limit."""
    import cv2
    import numpy as np

    free = (~mask).cpu().numpy().astype("u1")
    d = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    return torch.as_tensor(np.minimum(d, limit), device=mask.device)


def halo(alpha, px, allowed=None, bands=((2, 6), (6, 12), (12, 22))):
    """Area of loose hair at increasing distances from the bulk, in mm²."""
    d = distance(core(alpha, px), 40 * px) / px
    valid = torch.ones_like(alpha) if allowed is None else allowed.to(alpha)
    return torch.stack(
        [(alpha * valid * ((d > lo) & (d <= hi))).sum() / px**2 for lo, hi in bands]
    )


def profile(alpha, center, px, sector, *, rays=240, reach=190.0):
    """Radial reach of the solid outline and of its loose ends, in mm.

    Cast rays from the projected head center over a sector of screen angles.
    """
    lo, hi = sector
    angle = torch.linspace(lo, hi, rays, device=alpha.device)
    r = torch.arange(0, reach * px, 0.5, device=alpha.device)
    x = center[0] + r[None] * angle.cos()[:, None]
    y = center[1] + r[None] * angle.sin()[:, None]
    h, w = alpha.shape
    grid = torch.stack((2 * x / w - 1, 2 * y / h - 1), -1)[None].to(alpha.dtype)
    ray = F.grid_sample(alpha[None, None], grid, align_corners=False)[0, 0]
    index = torch.arange(len(r), device=alpha.device)

    def outermost(hit):
        return (hit * index).amax(1) * 0.5 / px

    bulk = F.grid_sample(
        core(alpha, px)[None, None].to(alpha.dtype), grid, align_corners=False
    )[0, 0]
    return outermost(ray > 0.12), outermost(bulk > 0.5)


def looseness(alpha, center, px, sector):
    """Air between loose ends and bulk, and how broken the outline is, in mm."""
    outer, bulk = profile(alpha, center, px, sector)
    seen = bulk > 0
    if seen.sum() < 24:
        return alpha.new_tensor([float("nan")] * 2)
    air = (outer - bulk).clamp(0, 30)[seen].mean()
    line = outer[seen]
    # Remove the head's own curve, leaving bumps shorter than about 25 degrees.
    k = max(3, len(line) // 9) | 1
    base = F.avg_pool1d(
        F.pad(line[None, None], (k // 2, k // 2), mode="replicate"), k, 1
    )[0, 0]
    return torch.stack((air, (line - base).square().mean().sqrt()))


@torch.no_grad()
def measure(rgb, mask, px, *, allowed=None, body=None, center=None, sector=None):
    """Score one image. rgb and mask are 0..1 arrays with matching pixels.

    `body` marks the head. It belongs to the bulk, so thin hair lying on it is
    not taken for loose hair. `allowed` limits where loose hair is counted.
    """
    rgb = torch.as_tensor(rgb, dtype=torch.float32)
    mask = torch.as_tensor(mask, dtype=torch.float32, device=rgb.device)
    if rgb.shape[:2] != mask.shape or rgb.shape[2] != 3 or not px > 0:
        raise ValueError("Expected RGB, a matching hair mask and pixels per mm")
    inside = _morph(mask > 0.85, max(2, 1.2 * px), False).float()
    if inside.sum() < 200:
        raise ValueError("Too little hair to measure")
    image = log_luminance(rgb)
    total = inside.sum()
    detail = (contrast(image, inside) * inside).sum((1, 2)) / total
    spread = (variety(orientation(image, inside), inside) * inside).sum() / total
    out = {
        f"contrast_{s:g}": float(v.sqrt()) for s, v in zip(BANDS, detail, strict=True)
    }
    out["variety"] = float(spread)
    # Lighter hair is opaque at its own tone, not only when it is black.
    tone = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])).sum(-1)[inside > 0]
    alpha = soft_alpha(rgb, max(0.082, float(tone.median())))
    if body is not None:
        body = torch.as_tensor(body, dtype=torch.float32, device=rgb.device)
        alpha = torch.maximum(alpha, body)
    near, soft, far = halo(alpha, px, allowed).tolist()
    out |= {"halo_2_6": near, "halo_6_12": soft, "halo_12_22": far}
    if center is not None:
        air, broken = looseness(alpha, center, px, sector).tolist()
        out |= {"profile_air": air, "profile_broken": broken}
    return out


def distance_to(score, target):
    """Mean absolute log ratio to the photograph. Zero is indistinguishable."""
    keys = [k for k in target if k in score and math.isfinite(target[k])]
    floor = {"halo": 4.0, "profile": 0.3}
    total = 0.0
    for k in keys:
        e = floor.get(k.split("_")[0], 1e-3)
        total += abs(math.log((score[k] + e) / (target[k] + e)))
    return total / max(1, len(keys))
