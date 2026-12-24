"""Signed, steerable scale-space measurements of a photographed hair mass."""

import torch
import torch.nn.functional as F


def hessian_kernel(like, sigma=1.33, radius=4):
    """Negative Gaussian Hessian, scale normalized and exactly DC rejecting."""
    x = torch.arange(-radius, radius + 1, device=like.device, dtype=like.dtype)
    x = x / sigma
    g = (-0.5 * x.square()).exp()
    g = g / g.sum()
    first = g * x
    second = g * ((g * x.square()).sum() - x.square())
    return torch.stack((g.outer(second), -first.outer(first), second.outer(g)))[:, None]


def hessian(value, kernel, stride):
    """Pool before filtering. Keep every source pixel, even on odd rectangles."""
    x = F.avg_pool2d(value[None, None], stride, ceil_mode=True)
    radius = kernel.shape[-1] // 2
    return F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"), kernel)[0]


def steer(field):
    """Dominant normal dyad, signed curvature and confidence, for either polarity.

    Choose the eigenspace with larger absolute curvature. Orientations are
    axial, so changing a tangent's sign has no effect on the measurement.
    """
    xx, xy, yy = field
    trace = xx + yy
    split = torch.sqrt((xx - yy).square() + 4 * xy.square() + 1.0e-12)
    polarity = torch.where(trace >= 0, 1.0, -1.0)
    cos = (xx - yy) * polarity / split
    sin = 2 * xy * polarity / split
    dyad = torch.stack(((1 + cos) * 0.5, sin, (1 - cos) * 0.5))
    curvature = (field * dyad).sum(0)
    # Both a blob and a saddle have poor one-dimensional support.
    coherence = torch.minimum(trace.abs(), split) / curvature.abs().clamp_min(1.0e-5)
    return dyad, curvature, coherence.clamp(0, 1)


def observations(rgb, mask, kernel, scales):
    """Extract log-contrast crest (+) and trough (-) responses inside the matte."""
    luma = rgb @ rgb.new_tensor((0.2126, 0.7152, 0.0722))
    source = (0.045 + luma).log()
    result = []
    for stride in scales:
        field = hessian(source, kernel, stride)
        direction, signal, confidence = steer(field)
        interior = F.avg_pool2d(mask[None, None], stride, ceil_mode=True)
        usable = (-F.max_pool2d(-interior, 7, stride=1, padding=3)[0, 0] - 0.75) * 5
        weight = usable.clamp(0, 1) * confidence * (signal.abs() / 0.035).clamp(0, 1)
        result.append(torch.cat((direction, signal[None], weight[None])))
    return result


def ridge_loss(relief, targets, kernel, scales):
    """Fit signed directional curvature, without rewarding contrast reversal.

    Saturate unreliable depth steps at occlusions and normalize for changes
    in hair area. A pyramid level with no reliable detections has zero cost.
    """
    costs = []
    for target, stride in zip(targets, scales, strict=True):
        response = (hessian(relief, kernel, stride) * target[:3]).sum(0)
        ref, weight = target[3], target[4]
        error = (response / 0.115).tanh() - (ref / 0.115).tanh()
        costs.append((weight * error.square()).sum() / weight.sum().clamp_min(1))
    return torch.stack(costs)
