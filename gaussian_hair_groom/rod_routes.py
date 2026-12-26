"""Training-only route and fiber reflectance initialization for optical rods."""

import numpy as np


def reflectance(capture, rows, *, style=None):
    """Estimate scene-linear color anchors from the inside of each hair matte.

    Absolute absorption is not identifiable without calibrated illumination.
    Take low and middle quantiles in each view to avoid copying highlights.
    Equal camera weights keep an overhead close-up from setting the exposure.
    """
    from scipy.ndimage import minimum_filter

    observed = []
    for row in rows:
        rgb = capture.frames[row]
        mask = capture.observation(row)[1]
        stride = max(1, min(mask.shape) // 220)
        # Avoid bright rims, skin visible at a thin edge and subpixel flyaways.
        inside = minimum_filter(mask.astype("f"), 5)[::stride, ::stride] > 0.82
        samples = rgb[::stride, ::stride][inside]
        if len(samples):
            observed.append(np.percentile(samples, [13, 25, 38], axis=0))
    if not observed:
        raise ValueError("No reliable training hair pixels for rod reflectance")
    levels = np.median(observed, axis=0) / 255
    linear = np.where(
        levels <= 0.04045, levels / 12.92, ((levels + 0.055) / 1.055) ** 2.4
    )
    # Subtract only an achromatic component supported by all channels.
    # A nearly black neutral swatch provides no evidence for a hue change.
    chroma = np.ptp(levels[1]) / max(levels[1].max(), 0.02)
    veil = np.minimum(0.52, 1.25 * chroma) * linear.min(axis=1, keepdims=True)
    dark, shaft, light = linear - veil
    # The root zone receives less light, even on a uniform clay host. Limit
    # the gradient on neutral dark fibers where camera noise dominates.
    root = np.minimum(dark, shaft) * (1 - 0.6 * min(1.0, chroma * 2))
    tip = shaft + np.minimum(1, 2 * chroma) * np.minimum(light - shaft, shaft * 0.5)
    style = style or {}
    mid = style.get("color")
    if mid is None:
        mid = shaft.clip(0.0001, 1)
    bases = {
        "colors": mid,
        "root_colors": style.get("root_color", mid if "color" in style else root),
        "tip_colors": mid if "color" in style else tip,
    }
    colors = {}
    for name, value in bases.items():
        a = np.asarray(mid if value is None else value, dtype="f")
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Expected three finite linear reflectance channels")
        colors[name] = a.clip(0.0001, 1)
    return colors


def measured_routes(job, points, host, bary, parent):
    """Save only trial routes. Final roots are rebound and checked after XPBD."""
    colors = reflectance(job.capture, job.views(64), style=job.meta.get("style"))
    n = len(points)
    return dict(
        points=points.astype("f"),
        host=host,
        bary=bary,
        parent=parent,
        wisp=np.zeros(n, bool),
        **{name: np.broadcast_to(v, (n, 3)) for name, v in colors.items()},
    )


def drape_rest(job, scalp, body, seed):
    """Correct depth of entire cutout locks before taking local SDF steps."""
    from .body import lay_over
    from .rod_geometry import respace

    options = dict(job.meta.get("drape", {}))
    scale = scalp.config.scale
    start = options.pop("start_mm", float(scalp.v[:, 1].max()) - 12 * scale)
    p = seed["rest"]
    if not (p[:, :, 1] > start).any():
        return {"strands": len(p), "through_body": 0}
    report = lay_over(p, body.v, body.t, start, scale, **options)
    if report["through_body"]:
        seed["rest"] = respace(p, p.shape[1])
    return report
