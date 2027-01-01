"""Physical seed reduction and regularized guide rest geometry in millimeters."""

import cv2
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.ndimage import gaussian_filter1d

from .optical_depth import ease, unit


def spline_basis(stations, modes):
    """Open cubic knot vector. Both endpoint coefficients interpolate."""
    if modes < 4 or modes > stations:
        raise ValueError("Cubic control count must be between 4 and the sample count")
    knots = np.r_[np.zeros(3), np.linspace(0, 1, modes - 2), np.ones(3)]
    return BSpline.design_matrix(np.linspace(0, 1, stations), knots, 3).toarray()


def distances(p):
    return np.linalg.norm(np.diff(p, axis=1), axis=2)


def turns(p):
    e = unit(np.diff(p, axis=1))
    return np.degrees(np.arccos((e[:, 1:] * e[:, :-1]).sum(2).clip(-1, 1)))


def bend_admissible(points, center, loose=None):
    """Only released curly ends below the crown may use the larger turn.

    Test both physical arc and sample fraction. A change in sampling cannot
    move a tight hook into the root half, and a returning tip that rises
    back into the crown is subject to the original cap again.
    """
    angle = turns(points)
    ok = (angle < 14.94).all(1)
    if loose is not None:
        i = np.flatnonzero(~ok & loose)
        if len(i):
            arc = distances(points[i]).astype(float).cumsum(1)
            end = arc[:, :-1] > 0.55 * arc[:, -1:]
            end &= np.arange(1, points.shape[1] - 1) > 0.55 * (points.shape[1] - 1)
            end &= points[i, 1:-1, 1] >= center[1]
            ok[i] = (angle[i] < np.where(end, 34.9, 14.94)).all(1)
    return ok


def root_dense_fractions(count, *, root_scale=0.22, knee=0.08):
    """Smooth monotone arc-length fractions concentrated near the root arch.

    Starts at `root_scale` times uniform spacing at the follicle and eases
    exponentially to uniform spacing along the hanging shaft, preventing coarse
    polylines from chord-cutting a convex scalp near the part.
    """
    if count < 2:
        raise ValueError("Need at least two stations")
    if not (0.0 < root_scale <= 1.0) or knee <= 0.0:
        raise ValueError("Expected root_scale in (0, 1] and positive knee")
    u = np.linspace(0.0, 1.0, count)
    raw = u - (1.0 - root_scale) * knee * (1.0 - np.exp(-u / knee))
    return raw / raw[-1]


def respace(p, count, *, fractions=None):
    """Arc-length samples without cubic overshoot at short edges.

    Uniform by default; pass monotonic `fractions` in `[0, 1]` for non-uniform spacing.
    """
    d = np.cumsum(distances(p).clip(1e-7), 1)
    if fractions is None:
        frac = np.linspace(0, 1, count)
    else:
        frac = np.asarray(fractions, dtype=float)
        if frac.ndim != 1 or len(frac) != count or frac[0] != 0 or frac[-1] != 1:
            raise ValueError("Expected 1-D fractions of length count spanning [0, 1]")
        if (np.diff(frac) <= 0).any():
            raise ValueError("Station fractions must be strictly increasing")
    t = frac[None, :] * d[:, -1:]
    u = np.column_stack((np.zeros(len(p)), d))
    loc = np.stack(
        [np.searchsorted(row, values) for row, values in zip(u, t, strict=True)]
    ).clip(1, d.shape[1])
    i = np.arange(len(p))[:, None]
    f = ((t - u[i, loc - 1]) / (u[i, loc] - u[i, loc - 1]).clip(1e-10))[..., None]
    return p[i, loc - 1] * (1 - f) + p[i, loc] * f


def smooth(x, sigma):
    """Convolve with linear continuation at both ends."""
    pad = int(4 * sigma) + 1
    return gaussian_filter1d(
        np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="reflect", reflect_type="odd"),
        sigma,
        axis=1,
    )[:, pad:-pad]


def signed_mask(matte):
    """Distance for dense carrier guides only. Soft fibers use separate photo evidence."""
    mask = (matte > 0.5).astype("u1")

    def dt(x):
        return cv2.distanceTransform(x, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    if mask.all() or not mask.any():
        raise ValueError("Silhouette needs foreground and background")
    return dt(1 - mask) - dt(mask)


def silhouette_fit(p, center, views, width):
    """Precondition the bundle fit with calibrated scanline support.

    Bound left/right excess only at grazing angles. Interior holes caused
    by the face or a neck cutout impose no scanline constraints.
    """
    x = p.reshape(-1, 3)
    delta = x - center
    radial = unit(delta * np.array([1, 0, 1]))
    miss = []
    for view in views:
        w, k = view["W"], view["K"]
        a = cv2.GaussianBlur(view["matte"].astype("f4"), (0, 0), 2) > 0.46
        lo = a.argmax(1)
        hi = a.shape[1] - a[:, ::-1].argmax(1)
        q = x @ w[:3, :3].T + w[:3, 3]
        uv = q @ k.T
        u, v = (uv[:, :2] / q[:, 2:]).T
        j = v.astype(int).clip(0, len(a) - 1)
        sign = radial @ w[0, :3]
        dx = np.where(sign > 0, u - hi[j], lo[j] - u)
        good = (abs(sign) > 0.8) & (v >= 0) & (v < len(a)) & (q[:, 2] > 0) & a.any(1)[j]
        miss.append(np.where(good, (dx + 1) * q[:, 2] / k[0, 0], -width).astype("f4"))
    errors = np.stack(miss, 1)
    top = max(2, len(miss) // 12)
    pull = np.partition(errors, -top, axis=1)[:, -top:].clip(0, width * 0.19).mean(1)
    # Only the cranial envelope is star-shaped. Defer the hanging
    # lengths and draped shoulders to the visible, depth-tested objective.
    fall = ease((width * 0.95 - delta[:, 1]) / (width * 0.65))
    return (radial * (pull * fall)[:, None]).reshape(p.shape)


def curtain_budget(host, g, ranked, field, count):
    """Allocate front routes from the observed depth distribution below the jaw.

    Splats emphasize the visible skin of a lock. Shrink their estimate
    toward the existing route prior before spending the finite rod budget.
    """
    delta = field["x"] - host.center
    band = (delta[:, 1] > host.width) & (delta[:, 1] < host.width * 1.9)
    if not band.any():
        return ranked[:count]
    weights = -np.log1p(-field["opacity"].reshape(-1)[band].clip(0, 1 - 1e-6))
    if weights.sum() <= 0:
        return ranked[:count]
    tips = g["points"][ranked, -1] - host.center
    front = (tips[:, 1] > 0.98 * host.width) & (tips[:, 2] < 0)
    chosen = []
    for left in (True, False):
        observed = (delta[band, 2] < 0) & ((delta[band, 0] < 0) == left)
        fraction = weights[observed].sum() / weights.sum()
        side = front & ((tips[:, 0] < 0) == left)
        quota = round(count * (0.72 * fraction + 0.28 * side.mean()))
        chosen.extend(ranked[side][:quota])
    rest = ranked[~np.isin(ranked, chosen) & ~front]
    ids = np.r_[np.asarray(chosen, int), rest][:count]
    if len(ids) < count:
        ids = np.r_[ids, ranked[~np.isin(ranked, ids)][: count - len(ids)]]
    return ids


def ranked_guides(g, host, count, seed):
    """Select one smooth real trajectory per seed family before filling vacancies."""
    rng = np.random.default_rng(seed)
    ok = np.flatnonzero(np.isin(g["host"], host.eligible) & ~g["wisp"].astype(bool))
    if len(ok) < count or g["points"].shape[1] < 3:
        raise ValueError("Insufficient physical seed curves or samples")
    length, kink = [], []
    for block in np.array_split(ok, max(1, len(ok) // 4096)):
        q = g["points"][block]
        length.append(distances(q).sum(1))
        kink.append(turns(q).max(1))
    length, kink = np.concatenate(length), np.concatenate(kink)
    quality = rng.random(len(ok)) + 0.9 * (kink / 40) ** 2 + 10 * (length < 16)
    parent = g.get("parent", np.arange(len(g["host"])))[ok]
    order = np.lexsort((quality, parent))
    fresh = np.r_[True, np.diff(parent[order]) != 0]
    priority = ~fresh + rng.random(len(order)) * 0.85 + (length[order] < 16) * 5
    ranked = ok[order[np.argsort(priority)]]
    return ranked, np.median(length)


def reduce_guides(
    g, host, chart, views, *, field=None, count=6200, stations=56, seed=712
):
    """Fit the chart envelope without reseeding unrelated families."""
    ranked, typical = ranked_guides(g, host, count, seed)
    ids = ranked[:count]
    if "ridge_rods" in g:
        from .dark_ridges import rod_slots

        ids, restored = rod_slots(g, ranked, count, stations, seed)
    elif field is not None and typical > 1.45 * host.width:
        ids = curtain_budget(host, g, ranked, field, count)
    if len(ids) < count:
        raise ValueError("Insufficient distinct physical seed curves")
    q = g["points"][ids].astype(float)
    q = respace(q, max(stations * 2, 96))
    length = distances(q).sum(1)
    long = np.median(length) / host.width > 1.45
    q = smooth(q, 1.65 if long else 2.25)
    p = respace(q, stations)
    r, tau, h, rank = np.moveaxis(chart.sample(p), -1, 0)
    radial = p - host.center
    height = np.linalg.norm(radial, axis=-1) - r
    u = np.linspace(0, 1, stations)
    root = ease(length[:, None] * u / 13)
    cap = ease((host.width * 0.68 - radial[:, :, 1]) / (host.width * 0.58))
    authority = ease(tau / (chart.reference * 0.24))
    # Cap the supported core and preserve ordering within it. Low-opacity
    # rays cannot collapse a part, sideburn or a disconnected curtain.
    over = (height - (0.91 if long else 1.18) * h).clip(0)
    shift = (
        (over * (0.84 if long else 0.32) + height.clip(0) * (0.18 if long else -0.11))
        * cap
        * authority
    )
    move = shift.clip(-host.width * 0.03, host.width * 0.17)[..., None] * unit(radial)
    p -= root[..., None] * smooth(move, 1.15)
    if len(views) >= 2:
        dx = silhouette_fit(p, host.center, views, host.width)
        p -= root[..., None] * smooth(dx, 1.1) * (0.9 if long else 0.08)
    p = respace(smooth(p, 0.64), stations)
    if "ridge_rods" in g:
        # Already swept at this resolution. Smoothing through a tight
        # bend here can put the recovered shaft back inside the head.
        p[restored] = respace(g["points"][ids[restored]].astype(float), stations)
        rank[restored] = chart.sample(p[restored])[..., 3]
    return {
        "rest": p,
        "ids": ids,
        "rank": rank,
        "normal": host.normals(g["host"][ids]),
        "feather": chart.feather(p[:, 0]),
        "pigment": g["colors"][ids],
    }


def upsample(x, stations):
    return CubicSpline(np.linspace(0, 1, x.shape[1]), x, axis=1, bc_type="natural")(
        np.linspace(0, 1, stations)
    )


def envelope(points, chart, views, strength=1.0):
    """Tighten the dense envelope against soft silhouette edges after fitting.

    Test scanline overhang only where the tangent plane faces away from
    the optical axis. Pool across adjacent cameras before fairing the
    correction. The upper silhouette can be multi-valued at the temples.
    """
    center = chart.center
    x = points.reshape(-1, 3)
    q = x - center
    w = np.median(chart.stats[:, 0])
    total = np.zeros_like(x)
    weights = np.zeros(len(x))
    for view in views:
        W, K = view["W"], view["K"]
        if abs(W[2, 1]) > 0.36:
            continue
        mask = cv2.GaussianBlur(view["matte"].astype("f4"), (0, 0), 2.3) > 0.55
        lo = mask.argmax(1)
        hi = mask.shape[1] - mask[:, ::-1].argmax(1)
        z = x @ W[:3, :3].T + W[:3, 3]
        p = z @ K.T
        u, v = (p[:, :2] / z[:, 2:]).T
        j = v.astype(int).clip(0, len(mask) - 1)
        facing = q @ W[0, :3]
        over = np.where(facing > 0, u - hi[j], lo[j] - u)
        extra = (over + 2) * z[:, 2] / K[0, 0]
        good = (
            (extra > 0)
            & (abs(facing) > 0.7 * w)
            & (v >= 0)
            & (v < len(mask))
            & mask.any(1)[j]
        )
        weight = good * np.sqrt(extra.clip(0, 2)) * (0.25 + abs(W[2, 2]) ** 4)
        total += (np.sign(facing) * extra.clip(0, 15) * weight)[:, None] * W[0, :3]
        weights += weight
    movement = total / (weights[:, None] + 0.45)
    release = ease(np.c_[np.zeros(len(points)), distances(points).cumsum(1)] / 15)
    fade = ease((1.73 - q[:, 1] / w) / 0.78).reshape(points.shape[:2])
    return points - strength * release[..., None] * fade[..., None] * smooth(
        movement.reshape(points.shape), 1.2
    )


def support_residual(points, views, chart, *, copies=16):
    """Fill concave gaps in a translucent curtain without expanding wisps.

    A few distant fibers can reach the matte while attenuating almost no
    light. Estimate projected length density from packed guides. Move the
    inside edge of a thin patch, tapering to zero at its outer contour.
    """
    width = np.median(chart.stats[:, 0])
    shifts = np.zeros_like(points)
    apex = []
    weight = np.zeros(points.shape[:2], "f")
    for v in views:
        w, k = v["W"], v["K"]
        if w[2, 2] < 0.895 or abs(w[2, 1]) > 0.26:
            continue
        mask = cv2.GaussianBlur(v["matte"].astype("f"), (0, 0), 2.0) > 0.70
        h, b = mask.shape
        q = points @ w[:3, :3].T + w[:3, 3]
        pix = q @ k.T
        x, y = np.moveaxis(pix[:, :, :2] / q[:, :, 2:].clip(1e-4), 2, 0)
        edge = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))
        ix, iy = x.astype(int), y.astype(int)
        valid = (ix >= 0) & (ix < b) & (iy >= 0) & (iy < h) & (q[:, :, 2] > 0)
        scale = k[0, 0] / q[:, :, 2].clip(0.001)
        # Projected optical area of the bundle, in pixel units.
        area = 0.076 * copies * scale * np.pad(edge, ((0, 0), (1, 0)))
        dense = np.bincount((iy * b + ix)[valid], weights=area[valid], minlength=h * b)
        dense = cv2.GaussianBlur(dense.reshape(h, b), (0, 0), 2.25) > 1.45
        ok = mask.any(1) & dense.any(1)
        if ok.any():
            missed = dense.any(1).argmax() - mask.any(1).argmax()
            apex.append(float(missed / np.median(scale)))
        for sign in (-1, 1):
            m = mask[:, ::-sign].argmax(1)
            r = dense[:, ::-sign].argmax(1)
            residual = gaussian_filter1d(
                np.where(ok, r - m, 0.0).astype(float).clip(0, 15), 3
            )
            row = iy.clip(0, h - 1)
            gap = ((x if sign < 0 else b - x) - m[row]) / scale
            importance = ease((gap + 1) / 10) * ease((38 - gap) / 22)
            active = valid & ok[row] & (importance > 0.01)
            shifts += (sign * importance * residual[row] / scale * active)[
                ..., None
            ] * w[0, :3]
            weight += active
    # Keep the follicle and contact tube intact. Screen the displacement
    # along the path to avoid creasing the guide at an occluding contour.
    delta = points - chart.center
    lift = np.linalg.norm(delta, axis=2) - chart.sample(points)[:, :, 0]
    fade = ease((lift - 4) / 15) * ease((width * 1.3 - delta[:, :, 1]) / (width * 0.5))
    movement = shifts / np.maximum(weight, 1)[..., None]
    fitted = points + 1.28 * gaussian_filter1d(movement, 2.8, axis=1) * fade[..., None]
    # A matte apex can be a single stray. Accept only a persistent height
    # deficit and distribute it across the upper cap, with a 2 mm trust region.
    if len(apex) >= 3:
        amount = np.clip(0.55 * np.median(apex), 0, 2)
        y = points[:, :, 1]
        crest = np.percentile(y, 0.2)
        fitted[:, :, 1] -= (
            amount * ease((crest + 0.43 * width - y) / (0.39 * width)) * ease(lift / 10)
        )
    return fitted


def shell_deficit(chart, field, height, points):
    """Match the central and outer quantiles of short hair to outward opacity."""
    x = field["x"]
    opacity = field["opacity"].reshape(-1).clip(0, 1 - 1.0e-6)
    surface = chart.sample(x)[:, 0]
    gap = np.linalg.norm(x - chart.center, axis=1) - surface
    valid = (x[:, 1] < chart.center[1]) & (gap >= 0)
    sampled = height[(points[:, :, 1] < chart.center[1]) & (height >= 0)]
    if not valid.any() or not len(sampled) or not opacity[valid].sum():
        return np.zeros_like(height)
    order = np.argsort(gap[valid])
    cdf = np.cumsum(-np.log1p(-opacity[valid][order]).astype(float))
    goal = np.interp([0.5, 0.9], cdf / cdf[-1], gap[valid][order])
    actual = np.quantile(sampled, [0.5, 0.9])
    correction = (goal - actual).clip(0, 4)
    return np.interp(height, actual, correction) * ease(height / 5)


def fill_core(points, chart, field):
    """Redistribute thin cranial interiors without inflating a frontal outline.

    A photograph can fix the two silhouette edges while leaving the back of
    the head underfilled. Use opacity quantiles in depth, retaining the
    width at grazing rays and the surface at every seated endpoint.
    """
    radius, tau, h, _ = np.moveaxis(chart.sample(points), -1, 0)
    rel = points - chart.center
    height = np.linalg.norm(rel, axis=2) - radius
    deficit = shell_deficit(chart, field, height, points)
    arc = np.c_[np.zeros(len(points)), distances(points).cumsum(1)]
    normal = unit(rel)
    side = abs(normal[:, :, 0])
    # Distribute in depth near a width constraint. Core shafts can also
    # spread laterally while the outermost layer stays inside the matte.
    inside = ease((h + 12 - height) / 17)
    core = ease((0.90 * h - height) / 15)
    fade = ease((0.85 - rel[:, :, 1] / np.median(radius)) / 0.69)
    fade *= ease(tau / (0.24 * chart.reference)) * inside
    axis = normal.copy()
    axis[:, :, 0] *= 1.28 * core - 0.38 * (1 - core)
    axis[:, :, 1] *= 0.01 + 0.84 * core
    axis[:, :, 2] *= 1.83 + 0.45 * side
    shift = (deficit * fade)[:, :, None] * axis
    # Raise the underfilled center of a broad crown independently of its
    # sloped silhouette. The latter is sensitive to vertical displacement.
    mid = ease((0.34 - side) / 0.18) * ease((-normal[:, :, 1] - 0.62) / 0.25)
    slope = ease((-normal[:, :, 1] - 0.55) / 0.28)
    shift[:, :, 1] -= (
        (0.31 * mid + 0.21 * slope + 0.24 * slope * (1 - slope) * 4) * deficit * fade
    )
    # A lateral correction to a lifted core must not extend through
    # the glancing top sheet. Taper it off where the ray grazes the cap.
    rolloff = ease((-normal[:, :, 1] - 0.725) / 0.135) * ease((side - 0.18) / 0.15)
    shift[:, :, 1] += 0.78 * rolloff * ease(height / 10)
    spread = gaussian_filter1d(shift, 2.6, axis=1)
    return points + spread * ease(arc / 21)[..., None]


def packed_envelope(points, views, chart, *, copies=16, field=None):
    """Preserve thin curtains and fair isolated unsupported short curls."""
    if np.median(distances(points).sum(1)) > 2.5 * np.median(chart.stats[:, 0]):
        p = support_residual(points, views, chart, copies=copies)
        return fill_core(p, chart, field) if field is not None else p
    radius, tau, h, rank = np.moveaxis(chart.sample(points), -1, 0)
    height = np.linalg.norm(points - chart.center, axis=2) - radius
    excess = (height - h).clip(0)
    authority = ease(tau / (0.25 * chart.reference))
    # Only adjust a supported crest. Share the motion along the material
    # coordinate to prevent a sharp corner where the optical limit changes.
    cap = ease((chart.center[1] + 40 - points[:, :, 1]) / 52)
    shift = 0.26 * np.minimum(excess, 12) * authority * cap
    if field is not None:
        # Prefer lifting the body of a curl over pushing a sparse arch
        # further out. Taper the correction across the local core radius.
        deficit = shell_deficit(chart, field, height, points)
        shift -= deficit * ease((h + 8 - height) / 10) * cap
    # Detect compact duplicate loops over an empty air gap. Probe inside
    # each bundle, then stagger the contraction across its constituent
    # guides. This retains curl when the neighborhood is already filled.
    from scipy.spatial import cKDTree

    outer = (height > 10) & (cap > 0.15)
    if outer.any():
        tree = cKDTree(points.reshape(-1, 3))
        probe = points[outer] - 6 * unit(points[outer] - chart.center)
        gap = tree.query(probe, k=[8], workers=3)[0][:, 0]
        stagger = np.random.default_rng(822).uniform(0.42, 1.0, len(points))
        strength = ease((gap - 1.5) / 3.6) * ease((height[outer] - 10) / 8)
        shift[outer] += 7 * strength * cap[outer] * stagger[np.nonzero(outer)[0]]
    # Coherent but optically faint rays can represent a single wisp.
    # Keep a replicated core bundle inside that sparse outer shell.
    thin = ease((0.68 - tau / chart.reference) / 0.45) * ease((2.56 - rank) / 0.55)
    shift += np.minimum(6.0, 0.4 * height.clip(0)) * thin * cap * ease((height - 6) / 6)
    weight = ease(
        np.column_stack((np.zeros(len(points)), distances(points).cumsum(1))) / 20
    )
    return points - (gaussian_filter1d(shift, 5.0, axis=1) * weight)[..., None] * unit(
        points - chart.center
    )


def crown_contrast(points, chart, views, *, copies):
    """Refine sloped cap width using optical area and the observed backdrop.

    On a dark root sheet the half-opacity edge can outrun the matte.
    Use only level, front-facing training cameras with an identifiable
    background. Compare strip widths relative to scalp radius. Keep the
    apex and all seated points fixed and limit motion to a thin surface.
    """
    from .visibility import coverage

    cameras = [v for v in views if v["W"][2, 2] > 0.92 and abs(v["W"][2, 1]) < 0.16]
    if len(cameras) < 3:
        return points
    scale = float(np.median(chart.stats[:, 0]))
    radius = np.full(points.shape[:2], 0.032 * copies, dtype="f")
    bias = []
    for j in np.linspace(0, len(cameras) - 1, min(12, len(cameras)), dtype=int):
        v = cameras[j]
        w, k, rgb = v["W"], v["K"], v["rgb"]
        sample = rgb[: max(1, len(rgb) // 16) : 2, ::3].astype("f")
        bg = np.median(sample, axis=(0, 1))
        if np.percentile(abs(sample - bg), 90) > 12:
            continue
        center = w[:3, :3] @ chart.center + w[:3, 3]
        if center[2] <= 0:
            continue
        px = k[0, 0] / center[2]
        sigma = float(np.clip(1.8 * px, 0.8, 4))
        image = abs(rgb.astype("f") - bg).max(2)
        target = cv2.GaussianBlur(image, (0, 0), sigma) > 36
        pred = coverage(points, radius, w, k, v["depth"], False, (0.0, 0.0))
        mask = cv2.GaussianBlur(1 - np.exp(-pred), (0, 0), sigma) > 0.46

        def extent(binary):
            return np.where(
                binary.any(1),
                binary.shape[1] - binary[:, ::-1].argmax(1) - binary.argmax(1),
                0,
            )

        actual = extent(target)
        projected = extent(mask)
        y = (k @ center)[1] / center[2]
        ok = (
            (np.arange(len(image)) < y - 0.72 * px * scale)
            & (actual > 0.76 * px * scale)
            & (actual < 1.37 * px * scale)
            & (projected > 0)
        )
        if ok.sum() >= 4:
            bias.append(float(np.median((projected - actual)[ok] / px)))
    if len(bias) < 3 or np.median(bias) <= 0:
        return points
    rel = points - chart.center
    normal = unit(rel)
    lift = np.linalg.norm(rel, axis=2) - chart.sample(points)[:, :, 0]
    band = ease((-normal[:, :, 1] - 0.765) / 0.106) * ease(
        (abs(normal[:, :, 0]) - 0.12) / 0.18
    )
    band *= ease((lift - 5) / 9)
    limit = min(0.019 * scale, 0.25 * np.median(bias))
    amount = gaussian_filter1d(np.sign(normal[:, :, 0]) * band, 1.9, axis=1)
    arc = np.c_[np.zeros(len(points)), distances(points).cumsum(1)]
    out = points.copy()
    out[:, :, 0] -= limit * amount * ease(arc / 22)
    return out
