"""Native-resolution scalp observations from calibrated stills and close-ups."""

import cv2
import numpy as np

from .fiber_evidence import HostDepth
from .fiber_sensor import line_signal, still_hair, training_palette
from .hair_volume import project
from .raycast import cast


def front_facing(points, w, scene, *, tolerance=1.0):
    """Keep a point only if its line of sight reaches the mesh at that depth."""
    if not len(points):
        return np.zeros(0, bool)
    eye = -w[:3, 3] @ w[:3, :3]
    ray = points - eye
    hit, _, fraction = cast(scene, np.broadcast_to(eye, ray.shape), ray)
    return (hit >= 0) & (abs(1 - fraction) * np.linalg.norm(ray, axis=1) <= tolerance)


def part_contrast(stills, scene, points, valid, scale):
    """Measure a visible seam against its two banks at physical distances."""
    signal, weights = np.zeros((2, len(points)))
    for still in stills:
        if not still.tags.intersection({"top", "part", "parting", "hairline"}):
            continue
        seen = np.flatnonzero(valid & front_facing(points, still.W, scene))
        if not len(seen):
            continue
        w, h = still.resolution
        p = points[seen, None] + (scale * np.array([-3.5, -0.45, 0, 0.45, 3.5]))[
            None, :, None
        ] * [1, 0, 0]
        uv, depth = project(p, still.W, still.K)
        inside = ((uv >= 0.5) & (uv <= [w - 0.5, h - 0.5])).all((1, 2)) & (
            depth > 0
        ).all(1)
        if not inside.any():
            continue
        rgb, _ = still.read()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        samples = cv2.remap(
            gray, (uv[inside] - 0.5).astype("f4"), None, cv2.INTER_LINEAR
        )
        log = np.log(8.0 + samples.astype(float))
        d = log[:, 1:-1].mean(1, keepdims=True) - log[:, [0, -1]]
        both = np.sign(d[:, 0]) == np.sign(d[:, 1])
        strength = np.sign(d[:, 0]) * np.min(abs(d), axis=1)
        ids = seen[inside]
        signal[ids] += still.weight * np.where(both, strength, 0)
        weights[ids] += still.weight
    return signal / np.maximum(weights, 1e-8), np.minimum(weights, 1)


def sensor_bands(root, chart, host, tags):
    """Use the actual hairline boundary, including its posterior and lateral edges."""
    margin = chart.edge.query(root)[0] < 9.0
    seam = (
        (abs(host.side(root)) < 3.0)
        & (root[:, 1] < host.center[1])
        & (root[:, 2] <= host.part[-1, 0])
        & (root[:, 2] >= host.part[0, 0] - 3)
    )
    if "macro" in tags:
        local = (root - host.center) / host.width
        if "nape" in tags:
            margin &= (local[:, 2] > 0) & (local[:, 1] > 0)
            seam[:] = False
        elif {"hairline", "part", "parting"}.intersection(tags):
            margin &= (local[:, 2] < 0) & (local[:, 1] < 0)
        else:
            # The camera selects the visible side. Avoid an anatomical
            # left/right convention for mirrored or rear-facing captures.
            margin &= (abs(local[:, 0]) > 0.27) & (local[:, 2] < 0.24)
            seam[:] = False
    return root[margin], root[seam]


def windows(still, scene, bands, alpha, *, side, budget):
    """Pick supported native crops, favoring the seam and soft hairline transition."""
    w, h = still.resolution
    width, height = min(side, w), min(side, h)
    points = np.concatenate(bands)
    visible = front_facing(points, still.W, scene)
    uv, z = project(points, still.W, still.K)
    ok = visible & (z > 0) & ((uv >= 0) & (uv < [w, h])).all(1)
    if not ok.any():
        return
    xy = uv[ok]
    x, y = np.floor(xy).astype(int).T
    # The mean represents the fraction of the patch covered by fibers.
    span = max(3, round(min(width, height) / 5))
    local = cv2.blur(alpha, (span, span))[y, x]
    variation = 4 * local * (1 - local)
    part = np.flatnonzero(ok) >= len(bands[0])
    scores = (local > 0.015) * (0.08 + variation + 0.6 * part)
    # Deterministic non-maximum suppression in screen space. Reserve
    # neighboring patches for other bangs, banks and terminal tufts.
    for _ in range(budget):
        if scores.max() <= 0:
            break
        candidate = xy[np.argmax(scores)]
        nearby = (abs(xy - candidate) < [0.3 * width, 0.3 * height]).all(1)
        center = np.average(xy[nearby], weights=scores[nearby], axis=0)
        origin = np.clip(
            np.rint(center - [width / 2, height / 2]), 0, [w - width, h - height]
        ).astype(int)
        u, v = origin
        yield u, v, width, height
        covered = ((xy >= origin) & (xy < origin + [width, height])).all(1)
        scores[covered | nearby] = 0


def native_windows(job, points, chart, host, *, side=512):
    """Read one photograph at a time and depth-test the contributing crops."""
    stills = getattr(job.capture, "stills", ())
    if not stills:
        return []
    capture = job.capture
    palette = training_palette(capture, job.views(12))
    host_depth = HostDepth(job.mesh)
    views = []
    for still in stills:
        bands = sensor_bands(points[:, 0], chart, host, still.tags)
        if not sum(map(len, bands)):
            continue
        rgb, matte = still.read()
        alpha = still_hair(
            rgb,
            matte,
            still.tags,
            capture.mode,
            palette,
            capture.options.get("tolerance", 55),
        )
        seen = []
        for u, v, w, h in windows(
            still,
            host_depth.scene,
            bands,
            alpha,
            side=side,
            budget=4 if still.macro else 2,
        ):
            k = still.K.copy()
            k[:2, 2] -= [u, v]
            image = rgb[v : v + h, u : u + w].copy()
            hair = alpha[v : v + h, u : u + w].copy()
            depth, pinna, brows = host_depth(still.W, k, hair.shape, with_brows=True)
            axis, weight, _ = line_signal(image, hair)
            # A macro may deliberately sweep curls off the ear. Evidence
            # over the pinna is positive only in this case.
            reliability = np.ones_like(hair)
            if "hair-matte" not in still.tags:
                reliability[brows] = 0
            if still.macro:
                reliability[pinna > 0.01] = hair[pinna > 0.01]
            z = float(still.W[2, :3] @ host.center + still.W[2, 3])
            seen.append(
                {
                    "sensor": still.id,
                    "origin": (int(u), int(v)),
                    "W": still.W,
                    "K": k,
                    "rgb": image,
                    "matte": hair,
                    "weight": weight,
                    "axis": axis,
                    "depth": np.minimum(depth, 1e6),
                    "root_bands": bands,
                    "reliability": reliability,
                    "part": bool(len(bands[1])),
                    "lateral_blur": float(np.clip(0.9 * z / k[0, 0], 0.024, 0.19)),
                }
            )
        for view in seen:
            view["camera_share"] = still.weight / len(seen)
        views.extend(seen)
    if views:
        # Every sensor gets one vote, distributed over its crops. Keep
        # absolute confidence even when the only close-up is weak.
        sensors = len({view["sensor"] for view in views})
        scale = len(views) / max(sensors, sum(view["camera_share"] for view in views))
        for view in views:
            view["camera_share"] *= scale
    return views
