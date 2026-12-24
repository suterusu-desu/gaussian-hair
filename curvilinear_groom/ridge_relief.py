"""Backproject coherent, visible crest evidence into the packed ribbon surface."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .optical_depth import ease
from .rod_geometry import distances


def transverse_map(targets, scales):
    """Estimate signed relief and transverse attraction from the two larger bands."""
    shape = targets[0].shape[-2:]
    features = []
    for level, step in zip(targets[1:], scales[1:], strict=True):
        xx, xy, yy, val, confidence = level.float()
        x = F.avg_pool2d(val[None, None], 3, stride=1, padding=1)[0, 0]
        dx = torch.gradient(x, dim=1)[0] if x.shape[1] > 1 else x * 0
        dy = torch.gradient(x, dim=0)[0] if x.shape[0] > 1 else x * 0
        # Project across the ribbon, not along a specular running up its axis.
        v = torch.stack(
            (
                x,
                (xx * dx + 0.5 * xy * dy) / step,
                (yy * dy + 0.5 * xy * dx) / step,
                (0.3 + 0.7 * confidence),
            )
        )
        features.append(
            F.interpolate(v[None], size=shape, mode="bilinear", align_corners=False)
        )
    return 0.60 * features[0] + 0.40 * features[1]


@torch.no_grad()
def project_valleys(q, views, depth_range):
    """Front-layer visibility, normalized splat-frame height and cross-flow.

    A guide a few mm behind another one should follow the same depression.
    A strand on the opposite side of the scalp must never inherit its flow.
    Use the local foremost guide and the bust as separate occluders.
    """
    x = q.flatten(0, 1)
    total = x.new_zeros((len(x), 7))
    for v in views:
        h, w = v["depth"].shape
        mat = v["W"]
        cam = x @ mat[:3, :3].T + mat[:3, 3]
        pix = cam @ v["K"].T
        z = pix[:, 2]
        uv = pix[:, :2] / z[:, None].clamp_min(1e-5)
        grid = (2 * uv / x.new_tensor([w, h]) - 1)[None, None]
        ix, iy = uv.long().unbind(1)
        ok = (z > 0) & (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        cell = iy.clamp(0, h - 1) * w + ix.clamp(0, w - 1)
        top = x.new_full((h * w,), float("inf"))
        top.scatter_reduce_(0, cell, z.masked_fill(~ok, float("inf")), "amin")
        front = -F.max_pool2d(-top.view(1, h, w), 5, stride=1, padding=2).flatten()
        vis = (
            ok & (v["depth"].flatten()[cell] > z) & (v["matte"].flatten()[cell] > 0.85)
        )
        gap = (z - front[cell]).clamp(0, 1e4)
        weight = torch.exp(-(gap / depth_range).square()) * vis
        signal = F.grid_sample(
            transverse_map(v["target"], v["scales"]), grid, align_corners=False
        )
        height, dx, dy, confidence = signal[0, :, 0]
        shift = (
            (dx[:, None] * mat[0, :3] + dy[:, None] * mat[1, :3])
            * v["K"][0, 0]
            / z.clamp_min(1)[:, None]
        )
        outward = -F.normalize(cam, dim=-1) @ mat[:3, :3]
        weight = weight * confidence
        total[:, :3] += outward * (height * weight)[:, None]
        total[:, 3:6] += shift * weight[:, None]
        total[:, 6] += weight
    support = total[:, 6:].clamp_min(len(views) * 0.032)
    return (total[:, :6] / support).view(*q.shape[:2], 6)


def sculpt(points, measurements, strength, *, long):
    """Fair the measured 3D shift and project out tangential shortening."""
    delta = distances(points)
    s = np.column_stack((np.zeros(len(points)), delta.cumsum(1)))
    sigma = max(0.5, (7 if long else 3) / max(0.1, float(np.median(delta))))
    cues = gaussian_filter1d(measurements, sigma, axis=1)
    lift, shift = np.split(cues, 2, axis=2)

    def bound(x, limit):
        return x / np.sqrt(1 + (np.linalg.norm(x, axis=2, keepdims=True) / limit) ** 2)

    normal = bound(125 * lift, 9.5)
    lateral = bound(590 * shift, 5.6)
    tangent = np.gradient(points, axis=1)
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True).clip(1e-5)
    move = normal + lateral
    move -= tangent * (move * tangent).sum(2, keepdims=True)
    motion = gaussian_filter1d(move, sigma, axis=1)
    return (motion * (strength * ease((s - 12) / 26))[..., None]).astype("f")


def preserve_support(points, displacement, center, *, long):
    """Guard calibrated upper scanlines and let the lower curtains fall freely.

    Above the jaw, motion tangent to the frontal silhouette is useful, whereas
    even a small radial expansion there biases every view of the forehead.
    Blend in material space to keep the release smooth.
    """
    if not long:
        return displacement
    r = points - center
    fall = ease((r[..., 1] - 90) / 74)
    side = ease((abs(r[..., 0]) - 40) / 33)
    scale = fall + (1 - fall) * (0.015 + 0.91 * (1 - side))
    guard = np.stack((scale, scale, 0.24 + 0.76 * scale), axis=-1)
    guard = gaussian_filter1d(guard, points.shape[1] / 56, axis=1)
    return displacement * guard.astype("f")


def contour_guard(points, center, views):
    """Distance in mm to the observed outer contour of a hanging style.

    Estimate a sweep of nearly level, frontal views from extrinsics. Fill the
    interior of each scanline first so a hole in a matte, or the visible
    face inside a framing lock, cannot freeze an entire curtain.
    """
    import cv2

    flat = np.asarray(points, dtype="f").reshape(-1, 3)
    depth = np.full(len(flat), 40, dtype="f")
    cameras = [v for v in views if v["W"][2, 2] > 0.93 and abs(v["W"][2, 1]) < 0.20]
    for v in cameras[:: max(1, len(cameras) // 16)]:
        K, W = v["K"], v["W"]
        mask = v["matte"].astype("f") > 0.5
        rows, cols = mask.shape
        y = np.arange(cols)[None, :]
        lo = mask.argmax(1)[:, None]
        hi = cols - mask[:, ::-1].argmax(1)[:, None]
        inside = (y >= lo) & (y < hi) & mask.any(1)[:, None]
        d = cv2.distanceTransform(inside.astype("u1"), cv2.DIST_L2, 5)
        q = flat @ W[:3, :3].T + W[:3, 3]
        p = q @ K.T
        u, w = np.rint(p[:, :2] / p[:, 2:].clip(1)).astype(int).T
        ok = (p[:, 2] > 0) & (u >= 0) & (w >= 0) & (u < cols) & (w < rows)
        clearance = d[w.clip(0, rows - 1), u.clip(0, cols - 1)] * q[:, 2] / K[0, 0]
        depth = np.where(ok, np.minimum(clearance, depth), depth)
    weight = ease((depth.reshape(points.shape[:2]) - 5.5) / 14)
    fall = ease((points[..., 1] - center[1] - 97) / 65)
    mask = fall + (1 - fall) * weight
    return gaussian_filter1d(mask, max(0.55, points.shape[1] / 75), axis=1)[..., None]


def support_sheet(points, chart, field, strength=1.14):
    """Recover opacity lost to gathering and restrain inflated root arches.

    In short styles the directional evidence is often carried by one dark
    loop against background. Lifting that loop while compacting the whole
    sheet beneath it creates a discontinuity. Fill according to integrated
    optical support, sharing the inward correction across only the high cap.
    """
    from .optical_depth import unit
    from .rod_geometry import shell_deficit

    pos = points - chart.center
    normal = unit(pos)
    radius, tau, core, _ = np.moveaxis(chart.sample(points), -1, 0)
    height = np.linalg.norm(pos, axis=2) - radius
    missing = shell_deficit(chart, field, height, points)
    cap = ease((-normal[..., 1] - 0.68) / 0.24)
    supported = ease(tau / (0.32 * chart.reference))
    cover = ease((core + 8 - height) / 9)
    # Suppress only the unsupported arch, not loose tips beside it.
    s = np.column_stack((np.zeros(len(points)), distances(points).cumsum(1)))
    outward = (
        strength * missing * cover * ease((0.42 - normal[..., 1]) / 0.5) * supported
    )
    above = np.maximum(0, height - core - 0.8).clip(0, 5)
    # Share one bound along the unsupported arch. It often sits more than
    # one launch length from the follicle, so use remaining shaft length.
    seat = cap * ease((s[:, -1:] - s) / 20)
    high = maximum_filter1d(above, 2 * (points.shape[1] // 25) + 1, axis=1)
    adjust = outward * (1 - seat * ease(high / 4)) - 0.77 * high * seat
    spread = gaussian_filter1d(adjust, points.shape[1] / 21, axis=1)
    return (points + (spread * ease(s / 13))[..., None] * normal).astype(points.dtype)
