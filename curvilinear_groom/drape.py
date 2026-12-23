"""Shape hanging locks around a registered bust using its actual surface."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .raycast import cast


def shoulder_route(scene, vertices, points, start, margin):
    """Choose the less disruptive side of the bust for each whole lock.

    Cast parallel to the capture depth axis to avoid a nearest-surface flip
    through the middle of the neck. Propagate the required change in both
    directions along the strand so the ends can continue past a cut base.
    """
    if not np.isfinite([start, margin]).all() or margin <= 0:
        raise ValueError("Expected a finite start height and positive bust margin")
    selected = np.flatnonzero(points[:, :, 1].max(1) >= start)
    if not len(selected):
        return
    bounds = vertices[:, 2].min() - margin, vertices[:, 2].max() + margin
    for i in range(0, len(selected), 4096):
        ids = selected[i : i + 4096]
        p = points[ids]
        mask = p[:, :, 1] >= start
        samples = p[mask]
        rays = np.zeros_like(samples)
        changes = []
        for origin, sign in zip(bounds, (1, -1), strict=True):
            rays[:, 2] = sign
            samples[:, 2] = origin
            hit, _, distance = cast(scene, samples, rays)
            depth = origin + sign * distance
            delta = sign * (p[:, :, 2][mask] - depth) + margin
            change = np.zeros(mask.shape)
            change[mask] = np.where(hit >= 0, np.maximum(delta, 0), 0)
            changes.append(change)
        front, rear = changes
        forward = (front**2).sum(1) < (rear**2).sum(1)
        offset = np.where(forward[:, None], front, rear)
        # Bound slope along the path independent of the number of stations.
        distance = np.linalg.norm(np.diff(p, axis=1), axis=2)
        for j in range(1, p.shape[1]):
            offset[:, j] = np.maximum(
                offset[:, j], offset[:, j - 1] - 0.58 * distance[:, j - 1]
            )
        for j in range(p.shape[1] - 2, -1, -1):
            offset[:, j] = np.maximum(
                offset[:, j], offset[:, j + 1] - 0.58 * distance[:, j]
            )
        smooth = gaussian_filter1d(maximum_filter1d(offset, 5, axis=1), 2, axis=1)
        fade = np.clip((np.arange(p.shape[1]) - 1) / 6, 0, 1)
        points[ids, :, 2] += smooth * np.where(forward, -1, 1)[:, None] * fade


def fair_part(points, part, envelope, width):
    """Ease raised arcs into a measured upper silhouette near the part."""
    curve = np.asarray(envelope, float)
    if (
        curve.ndim != 2
        or curve.shape[1] != 2
        or len(curve) < 2
        or np.any(np.diff(curve[:, 0]) <= 0)
        or not np.isfinite(curve).all()
        or not np.isfinite(width)
        or width <= 0
    ):
        raise ValueError(
            "Expected increasing depth, finite crown heights and positive band"
        )
    x, y, z = points.transpose(2, 0, 1)
    distance = abs(x - np.interp(z, *part.T))
    band = np.exp(-((distance / width) ** 4))
    raised = np.logaddexp(0, (np.interp(z, *curve.T) - y) / 2) * 2
    fade = np.clip((np.arange(y.shape[1]) - 1) / 6, 0, 1)
    y += gaussian_filter1d(raised * band, 1.6, axis=1) * fade


def conform(scalp, points, profile):
    """Initial shaping only. The release probe still qualifies every edge."""
    if "shoulder_y_mm" in profile:
        shoulder_route(
            scalp.scene,
            scalp.v,
            points,
            profile["shoulder_y_mm"],
            profile.get("shoulder_margin_mm", 4),
        )
    if "part_envelope_mm" in profile:
        fair_part(
            points, scalp.part, profile["part_envelope_mm"], profile["part_band_mm"]
        )
