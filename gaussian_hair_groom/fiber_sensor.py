"""Signed line evidence at the native pixel spacing of a calibrated camera."""

import cv2
import numpy as np


def _ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def background(rgb, supplied=None):
    """An exterior swatch for a plain studio background."""
    if supplied is not None:
        return np.asarray(supplied, "f4")
    return np.median(
        np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])), axis=0
    ).astype("f4")


def training_palette(capture, rows):
    """Estimate a chroma key for stills missing *hair-specific* masks."""
    if capture.mode != "supplied":
        return capture.options.get("palette")
    swatches = []
    for i in rows:
        matte = capture.observation(i)[1]
        interior = cv2.erode(matte, np.ones((5, 5), np.uint8)) > 0.95
        if interior.any():
            swatches.append(
                np.percentile(capture.frames[i][interior], [20, 50, 80], axis=0)
            )
    if not swatches:
        return None
    return np.median(swatches, axis=0).tolist()


def still_hair(rgb, matte, tags, mode, palette, tolerance=55):
    """Soft hair coverage. A close-up may have no background at any corner."""
    if "hair-matte" in tags:
        return matte.astype("f4") / 255
    if mode == "dark":
        r, g = rgb[:, :, 0].astype("f4"), rgb[:, :, 1].astype("f4")
        alpha = np.minimum(
            np.clip((85 - r) / 35, 0, 1), np.clip((20 - r + g) / 14, 0, 1)
        )
    else:
        if not palette:
            raise ValueError(
                "Supply hair mattes or calibrated hair swatches for stills"
            )
        swatches = cv2.cvtColor(np.float32([palette]) / 255, cv2.COLOR_RGB2LAB)[0]
        lab = cv2.cvtColor(rgb.astype("f4") / 255, cv2.COLOR_RGB2LAB)
        distance = np.full(rgb.shape[:2], np.inf, "f4")
        for c in swatches:
            d = (lab - c) * np.float32([0.65, 1, 1])
            np.minimum(distance, np.sqrt((d * d).sum(2)), out=distance)
        alpha = np.clip(2 - 2 * distance / tolerance, 0, 1)
    return alpha if matte is None else alpha * (matte.astype("f4") / 255)


def line_signal(rgb, alpha):
    """Double-angle tangent and reliability of narrow dark or bright lines.

    Normalize gradient energy before pooling so a high-contrast silhouette
    does not dominate finer bends. A ridge must have the same polarity on
    both sides of its normal. A highlight needs neighboring hair as well.
    """
    y = (rgb.astype("f4") @ np.float32([0.28, 0.59, 0.13])) / 255
    log = np.log(0.046 + y)
    moments = np.zeros((*y.shape, 3), "f4")
    for width, span, weight in ((1, 7, 0.58), (3, 11, 0.84), (7, 21, 0.62)):
        src = cv2.blur(log, (width, width)) if width > 1 else log
        x = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=1, scale=0.5)
        v = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=1, scale=0.5)
        xx, vv = x * x, v * v
        power = xx + vv
        votes = np.stack((xx - vv, 2 * x * v, power), axis=2)
        votes *= (weight / np.sqrt(0.0025 + power))[..., None]
        moments += cv2.blur(votes, (span, span))
    a, b, power = np.moveaxis(moments, 2, 0)
    length = np.hypot(a, b)
    coherence = length / (power + 0.0015)
    confidence = _ramp((coherence - 0.14) / 0.75) * _ramp((power - 0.005) / 0.047)
    # A perpendicular rotates double angles by pi.
    axis = -moments[..., :2] / np.maximum(length[..., None], 1e-8)
    theta = 0.5 * np.arctan2(b, a)
    ny, nx = np.sin(theta), np.cos(theta)
    j, i = np.indices(y.shape, dtype="f4")
    ridge = np.zeros_like(y)
    for distance in (1.68, 3.31):
        u, v = distance * nx, distance * ny
        pos, neg = [
            cv2.remap(
                y,
                i + sign * u,
                j + sign * v,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for sign in (1, -1)
        ]
        signed = np.minimum(pos - y, neg - y).clip(0)
        glint = np.minimum(y - pos, y - neg).clip(0)
        nearby = cv2.blur(alpha, (9, 9))
        response = np.maximum(signed, glint * _ramp((nearby - 0.3) / 0.48))
        np.maximum(ridge, response, out=ridge)
    strength = _ramp((ridge - 0.005) / 0.045) * confidence
    lines = cv2.blur(strength, (5, 5))
    reliability = confidence * _ramp(lines * 8) * cv2.blur(alpha, (5, 5))
    return axis, reliability, strength


def exposure(rgb, alpha, swatch, *, max_side=1280, tile=512, dark_ridges=False):
    """Reduce *measurements*, never the input to the ridge detector.

    The first two channels are area coverage of hair and studio background.
    Remaining channels hold the weighted interpretation tensor and its trace.
    Tiles overlap for the convolution support and partition the final pixels.
    A stride of one retains the exact original sample grid.
    """
    if min(max_side, tile) < 1 or alpha.shape != rgb.shape[:2]:
        raise ValueError("Expected aligned masks and positive sensor budgets")
    h, w = alpha.shape
    stride = max(1, (max(h, w) + max_side - 1) // max_side)
    step = max(1, tile // stride) * stride
    result = np.zeros(((h + stride - 1) // stride, (w + stride - 1) // stride, 5), "f4")
    for y in range(0, h, step):
        for x in range(0, w, step):
            y0, x0 = max(0, y - 24), max(0, x - 24)
            window = np.s_[y0 : y + step + 24, x0 : x + step + 24]
            img, a = rgb[window], alpha[window]
            tile_rgb = img.astype("f4")
            bg = _ramp(1 - (np.abs(tile_rgb - swatch).max(2) - 4) / 20) * (1 - a)
            if dark_ridges:
                # Zero nearby alpha excludes glints. Measure the unmasked
                # dark-valley response even where the color key failed.
                axis, _, valid = line_signal(img, np.zeros_like(a))
            else:
                axis, valid, _ = line_signal(img, a)
            values = np.concatenate(
                (
                    a[..., None],
                    bg[..., None],
                    axis * valid[..., None],
                    valid[..., None],
                ),
                2,
            )
            sy, sx = y - y0, x - x0
            block = values[sy : sy + step, sx : sx + step]
            dh, dw = block.shape[:2]
            if stride > 1:
                block = np.pad(
                    block, ((0, -dh % stride), (0, -dw % stride), (0, 0)), mode="edge"
                )
                block = block.reshape(
                    block.shape[0] // stride, stride, -1, stride, 5
                ).mean((1, 3))
            i, j = y // stride, x // stride
            result[i : i + len(block), j : j + block.shape[1]] = block
    return result, stride
