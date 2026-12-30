"""Image-space supervision of the continuous scalp allocation model."""

import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .follicle_field import (
    departure,
    physical_radius,
    stencil,
    tangent_patch,
    transport,
)
from .hair_splat import rasterize
from .rod_fit import camera_batches
from .rod_hierarchy import projection
from .scalp_uv import sphere_dir_to_uv


def witnesses(points, chart, host):
    """Surface points in two narrow bands. No camera or identity assumptions."""
    root = points[:, 0]
    early = root[:, 2] < host.center[2] + 0.06 * host.width
    rim = (chart.edge.query(root)[0] < 8) & early
    seam = (
        (abs(host.side(root)) < 2.25)
        & (root[:, 1] < host.center[1])
        & (root[:, 2] < host.part[-1, 0])
        & (root[:, 2] > host.part[0, 0] - 3)
    )
    return root[rim], root[seam]


def observation(view, bands, center):
    """Locate visible roots and estimate a partial line behind an opaque matte.

    Restrict the local luminance cue to the actual projected part. Bright
    crests far away and dark eyes inside the skin domain are not root labels.
    """
    w, k = view["W"], view["K"]
    z = view["depth"]
    h, b = z.shape
    projection = (w[:3, :3] @ center + w[:3, 3])[2]
    px = float(np.clip(k[0, 0] / max(1, projection), 0.25, 6))

    def region(roots, width):
        xy = (roots @ w[:3, :3].T + w[:3, 3]) @ k.T
        x, y = np.floor(xy[:, :2] / xy[:, 2:].clip(1)).astype(int).T
        ok = (xy[:, 2] > 0) & (x >= 0) & (x < b) & (y >= 0) & (y < h)
        good = xy[ok, 2] <= z[y[ok], x[ok]] + 3
        if not good.any():
            return np.zeros((h, b), dtype="f")
        holes = np.ones((h, b), "u1")
        holes[y[ok][good], x[ok][good]] = 0
        d = cv2.distanceTransform(holes, cv2.DIST_L2, 3)
        return np.exp(-0.5 * (d / max(1, width * px)) ** 2)

    edge = region(bands[0], 6)
    seam = region(bands[1], 3.3)
    matte = view["matte"].astype("f")
    lum = cv2.cvtColor(view["rgb"], cv2.COLOR_RGB2GRAY).astype("f") / 255
    surround = cv2.GaussianBlur(lum, (0, 0), max(1.1, 5.5 * px))
    trough = np.clip((lum - surround - 0.015) / (0.5 + 0.25 * surround), 0, 0.44)
    # Locally mixed boundary pixels carry useful information missing
    # from hard segmentations. Estimate opacity between nearby swatches.
    span = max(5, round(10 * px) | 1)
    se = np.ones((span, span), "u1")
    lo = cv2.erode(lum, se)
    hi = cv2.dilate(lum, se)
    value = np.clip((hi - lum) / np.maximum(hi - lo, 0.12), 0, 1)
    boundary = cv2.dilate(matte, se) - cv2.erode(matte, se)
    mix = edge * 0.58 * boundary * np.clip((hi - lo - 0.08) / 0.3, 0, 1)
    goal = (matte + (value - matte) * mix) * (1 - seam * trough)
    weights = np.maximum(edge, seam)
    if "reliability" in view:
        weights *= view["reliability"]
        seam *= view["reliability"]
    return goal, weights, seam


def render_allocation(points, radii, mass, arc, camera, edges):
    """Composite physical area, root fraction and screen-space direction."""
    q = points.flatten(0, 1)
    a, b, u, w = projection(q, edges, camera)
    r = 0.5 * (radii[:, :-1] + radii[:, 1:])
    # Integrating (1-d²)^4 over its disk gives pi/5. Normalize projected
    # mass to diameter times screen length, with a smooth subpixel floor.
    scale = camera["K"][0, 0] / (0.5 * (a[:, 2] + b[:, 2])).clamp_min(0.01)
    length = ((w - u).square().sum(1) + 1.0e-5).sqrt() / scale
    sigma = r.flatten() + camera.get("lateral_blur", 0.19)
    beta_norm = math.sqrt(12) * 256 / 315
    strength = (
        (2 * beta_norm * 5 / (math.pi * 12)) * (r * mass[:, None]).flatten() / sigma
    )
    root = (-arc[:, :-1] / 18).exp().flatten()
    return rasterize(
        (u, w),
        (a[:, 2], b[:, 2]),
        None,
        length,
        camera["K"],
        camera["depth"].shape,
        sigma,
        strength,
        root,
        "beta",
        camera["depth"],
        depth_mode="midpoint",
        softening=0.25,
    )


def allocation_loss(result, view):
    """A soft photograph target, gradients across the rim and local directions."""
    alpha = result[..., 0]
    axis = result[..., -2:]
    target, roi, seam = view["evidence"].float().unbind(-1)
    diff = alpha - target
    mask = roi + 1.25 * seam
    denom = mask.sum().clamp_min(1)
    # Discourage an abrupt artificial crease while preserving the location
    # and polarity of the edge at both fine and coarse spatial scales.
    sm = F.avg_pool2d(diff[None, None], 5, 1, 2)[0, 0]
    shape = ((0.38 * diff.square() + 0.62 * sm.square()) * mask).sum() / denom
    ridge = ((diff - sm).abs() * mask).sum() / denom
    orient = axis.norm(dim=2) - (axis * view["axis"].float()).sum(-1)
    flow = (orient * view["weight"].float() * mask).sum() / denom
    outline = diff.square() * (0.15 + 0.85 * target)
    if view.get("local", False):
        outline = outline * roi
    outline = outline.mean()
    return torch.stack((shape, ridge, flow, outline))


def partial_transmission(result, view, fraction):
    """Bracket opacity in bright, partially exposed part pixels.

    Render a second optical exposure for the part, where the derivative of
    1-exp(-tau) can be nearly zero. For continuously distributed fibers the
    same pixels should transmit (1-alpha)**fraction at this lower mass.
    Ignore hard foreground and background labels, where the target depth
    is unknown. No image or host appearance changes between exposures.
    """
    target, _, seam = view["evidence"].float().unbind(-1)
    part = (
        seam.square()
        * ((1 - target) / 0.12).clamp(0, 1)
        * ((target - 0.48) / 0.28).clamp(0, 1)
    )
    residual = result[..., 0] - 1 + (1 - target).clamp_min(0.001) ** fraction
    broad = F.avg_pool2d(residual[None, None], 3, 1, 1)[0, 0]
    return (
        (broad.square() + 0.25 * residual.square()) * part
    ).sum() / part.sum().clamp_min(40)


def line_measure(host, src, radius, patch_roots, send):
    """Build a 1D marginal along the seam from its *two* observed banks.

    A locally regular marginal avoids opaque piles alternating with isolated
    pinholes. Only smooth variations shorter than about a centimeter. Use
    arc on the part chart and leave the ends unconstrained. This term does
    not impose a line width, a color or equal density on the two sides.
    """
    start, end = host.part[[0, -1], 0]
    side = host.side(patch_roots)
    good = (
        (abs(side) < 4.5)
        & (patch_roots[:, 1] < host.center[1])
        & (patch_roots[:, 2] >= start)
        & (patch_roots[:, 2] <= end)
    )
    if good.sum() < 70 or end - start < 24:
        return lambda q, r, m: q.new_zeros(())
    ids = torch.as_tensor(np.flatnonzero(good), device=src.device)
    near = send(np.exp(-0.5 * (side[good] / 2.6) ** 2))
    side_mask = send(np.stack((side[good] < 0, side[good] >= 0), axis=1))
    bank = side_mask * near[:, None]
    sample = send(np.arange(start + 8, end - 8, 2.0))

    def marginal(p, r, weights):
        dz = p[ids, 0, 2][None] - sample[:, None]
        kernel = torch.exp(-0.5 * (dz / 2.7).square())
        return kernel @ (bank * (r[ids, 0] * weights[ids])[:, None])

    with torch.no_grad():
        base = marginal(src, radius, torch.ones_like(radius[:, 0]))
        delta = sample[:, None] - sample[None]
        ideal = torch.softmax(-0.5 * (delta / 11.5).square(), dim=1) @ base
        floor = ideal.mean().clamp_min(1.0e-6)
        support = ideal / (ideal + 0.38 * floor)

    def loss(q, r, m):
        actual = marginal(q, r, m / m.mean())
        # The robust residual discourages concentrated banks without
        # dragging roots out to fill genuinely unsupported chart cells.
        err = (actual - ideal) / (0.18 * floor + ideal)
        return (support * torch.log1p(err.square())).mean()

    return loss


def fit_distribution(
    groom,
    host,
    chart,
    views,
    *,
    device="cuda",
    batch=8,
    steps=None,
    resolution=84,
    samples=24576,
    random_seed=924,
    details=(),
):
    """Optimize a fixed quadrature of the source distribution, before any LOD."""
    start = time.monotonic()
    if (
        type(batch) is not int
        or not 8 <= batch <= min(16, len(views))
        or type(resolution) is not int
        or not 8 <= resolution <= 128
        or type(samples) is not int
        or samples < 16
        or (steps is not None and (type(steps) is not int or steps <= 0))
        or type(random_seed) is not int
        or not 0 <= random_seed < 2**32
    ):
        raise ValueError("Invalid scalp transport configuration")
    n, k = groom["points"].shape[:2]
    if steps is None:
        steps = max(
            192 if n > 4096 else 3, (len(views) + batch - 1) // batch, len(details)
        )
    rng = np.random.default_rng(random_seed)
    detail_rng = np.random.default_rng([random_seed, 1])

    def send(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    # Stratify over ordered families so the quadrature includes the fringe.
    size = min(n, samples)
    ids = ((np.arange(size) + rng.random(size)) * n / size).astype(int)
    m = min(k, 44 if n > 4096 else 20)
    first = min(9, m // 2)
    nodes = np.unique(
        np.r_[
            np.arange(first), np.linspace(first, k - 1, m - first).round().astype(int)
        ]
    )
    m = len(nodes)
    p = groom["points"][ids]
    lengths = np.linalg.norm(np.diff(p, axis=1), axis=2)
    arc = send(np.c_[np.zeros(size), np.cumsum(lengths, axis=1)][:, nodes])
    src = send(p[:, nodes])
    edges = (
        torch.arange(size, device=device)[:, None] * m
        + torch.arange(m - 1, device=device)
    ).flatten()
    normal = send(host.normals(groom["host"][ids]))
    uv = send(sphere_dir_to_uv(p[:, 0] - chart.center))
    patch = stencil(uv, resolution)
    radius = send(groom["radii"][ids][:, nodes])
    fine = send(groom["fine"][ids]).bool()
    center = send(chart.center)
    regularizer = line_measure(host, src, radius, p[:, 0], send)
    bands = witnesses(groom["points"], chart, host)

    def camera(v):
        signals = observation(v, v.get("root_bands", bands), chart.center)
        return {
            "W": send(v["W"]),
            "K": send(v["K"]),
            "depth": send(v["depth"]) + 0.45,
            "axis": send(v["axis"]).half(),
            "weight": send(v["weight"]).half(),
            "evidence": send(np.stack(signals, -1)).half(),
            "overhead": 1.0
            if v.get("part")
            else float(np.clip((v["W"][2, 1] - 0.25) * 3, 0, 1)),
            "local": "sensor" in v,
            "lateral_blur": v.get("lateral_blur", 0.19),
        }

    photos = [camera(v) for v in views]
    detail_photos = [camera(v) for v in details]
    detail_visits = np.zeros(len(details), int)
    params = src.new_zeros((resolution, resolution, 5), requires_grad=True)
    optimizer = torch.optim.Adam([params], lr=0.095, eps=2.0e-9)
    loss_weights = src.new_tensor([1.0, 0.22, 0.23, 1.1])
    visits = np.zeros(len(views), int)
    history = []
    print("Scalp transport", size, "samples", steps, "batches", flush=True)
    for step, indices in enumerate(camera_batches(len(views), batch, steps, rng)):
        optimizer.zero_grad(set_to_none=True)
        visits[indices] += 1
        field = transport(params, patch)
        offset = tangent_patch(src[:, 0], normal, center, uv, field.offset)
        q = departure(src, normal, arc, offset, field.launch)
        mass = field.mass * n / (size * field.mass.mean())
        r = physical_radius(radius, field.radius, fine)
        paths, width, pop = [x.detach().requires_grad_() for x in (q, r, mass)]
        losses = 0
        exposures = [
            (photos[j], views[j].get("camera_share", 1.0) / batch) for j in indices
        ]
        if details:
            # Preserve every scheduled orbit visit. A native crop is one
            # extra bounded gradient, independent of its pixel count.
            if step % len(details) == 0:
                detail_order = detail_rng.permutation(len(details))
            detail = detail_order[step % len(details)]
            detail_visits[detail] += 1
            exposures.append(
                (detail_photos[detail], 0.18 * details[detail]["camera_share"])
            )
        for v, share in exposures:
            img = render_allocation(paths, width, pop, arc, v, edges)
            loss = allocation_loss(img, v)
            ((loss @ loss_weights) * share).backward()
            depth = loss.new_zeros(())
            if v["overhead"] > 0:
                exposed = render_allocation(paths, width, 0.22 * pop, arc, v, edges)
                depth = partial_transmission(exposed, v, 0.22) * v["overhead"]
                (0.38 * depth * share).backward()
            losses = losses + share * torch.cat((loss.detach(), depth.detach()[None]))
        prior = params.square().mean()
        smooth = sum(params.diff(dim=i).square().mean() for i in (0, 1))
        reg = (
            0.00038 * prior
            + 0.00057 * smooth
            + 0.0045 * field.determinant.log().square().mean()
            + 0.0012 * offset.square().sum(1).mean()
            + 0.022 * field.launch.square().mean()
            + 0.13 * regularizer(q, r, mass)
            + 0.032 * field.mass.log().square().mean()
            + 0.033 * field.radius.log().square().mean()
        )
        torch.autograd.backward(
            (q, r, mass, reg), (paths.grad, width.grad, pop.grad, torch.ones_like(reg))
        )
        optimizer.param_groups[0]["lr"] = 0.095 * (1 - 0.92 * (step / steps) ** 2)
        optimizer.step()
        history.append(losses.cpu().numpy())
        if (step + 1) % 48 == 0:
            print("Scalp fit", step + 1, np.mean(history[-24:], axis=0), flush=True)
    history = np.stack(history)
    with torch.no_grad():
        learned = transport(params, patch)
        jac = learned.determinant.cpu().numpy()
        shift = (
            tangent_patch(src[:, 0], normal, center, uv, learned.offset)
            .norm(dim=1)
            .cpu()
            .numpy()
        )
    values = params.detach().cpu().numpy()
    if not (
        np.isfinite(values).all() and np.isfinite(history).all() and np.all(jac > 0)
    ):
        raise ValueError("Invalid follicle transport solution")
    state = {
        "coefficients": values,
        "center": chart.center,
        "random_seed": np.int64(random_seed),
        "visits": visits,
        "detail_visits": detail_visits,
        "history": history,
        "source_count": np.int64(n),
    }
    report = {
        "batch": batch,
        "steps": steps,
        "samples": size,
        "resolution": resolution,
        "min_jacobian": float(jac.min()),
        "max_jacobian": float(jac.max()),
        "travel_mm": np.percentile(shift, [50, 90, 99]).tolist(),
        "cameras": int((visits > 0).sum()),
        "stills": [
            {"sensor": view["sensor"], "origin": list(view["origin"]), "visits": int(n)}
            for view, n in zip(details, detail_visits, strict=True)
        ],
        "loss": np.mean(history, axis=0).tolist(),
        "seconds": time.monotonic() - start,
    }
    return state, report
