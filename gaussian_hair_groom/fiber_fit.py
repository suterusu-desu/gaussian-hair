"""Joint, training-only material and illumination inversion on physical rods."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .fiber_light import FiberLight
from .hair_splat import mip_filter, rasterize
from .optical_grid import optical_grid
from .pigment import ATTRIBUTES, EU, PHEO
from .rod_fit import camera_batches
from .rod_geometry import respace
from .rod_hierarchy import projection
from .scalp_uv import sphere_dir_to_uv


def calibrate(groom, knots):
    """Resolve the global pigment/exposure ambiguity with an albedo prior.

    Fit *changes* to a common pigment scale. No positions, photograph
    intensities, SH values or world directions enter the reference profile.
    """
    mid = np.median(groom["colors"], axis=0)
    root = np.median(groom.get("root_colors", groom["colors"]), axis=0)
    tip = np.median(groom.get("tip_colors", groom["colors"]), axis=0)
    c = np.clip(np.stack((root, mid, tip)), 0.00015, 0.92)
    fade = float(np.clip(np.median(groom.get("root_fade", 0.36)), 0.12, 0.58))
    red = c[:, 0]
    chroma = (1 - c[:, 2] / red).clip(0, 1)
    # A log-reflectance prior for optically thick bundles. Chromatic
    # attenuation is assigned to the second absorber before solving for E.
    p = 0.03 + 0.18 * chroma
    e = np.maximum(0.045, 0.073 * np.log(red) ** 2 - 0.29 * p)
    # Dense dark bundles become opaque well before the specular floor
    # reaches black. Do not attribute that achromatic return to transmission.
    e *= 1 + 0.19 * np.maximum(0, -np.log(red) - 3.3) ** 2
    # Estimate the unweathered root fraction from the common root/shaft
    # contrast. This operates on optical density, never on a lit pixel.
    warm = np.clip(1.3 * chroma[1], 0, 1)
    contrast = warm * np.log(red[1] / red[0]).clip(0, 1.4)
    # Even light of second order cannot show a narrow highlight, so the pictures
    # never argue for a smooth cuticle. Stay near measured human hair.
    beta = np.full(3, 0.40 + 0.02 * warm)
    # Knots of the lattice, see coordinates().
    s = np.linspace(0, 1, knots) ** 2
    profile = np.stack([np.interp(s, [0, fade, 1], q) for q in (e, p, beta)], axis=-1)
    profile[:, :2] *= 1 - 0.22 * warm
    profile[:, 0] *= 1 + 1.3 * contrast / (1 + np.exp(4 * (s / fade - 0.8)))
    # The first centimetres lie in the part, which level cameras hardly see. The
    # fit leaves them at this prior, and unweathered roots are darkest there.
    profile[:, 0] *= 1 + contrast * np.exp(-((s / (0.25 * fade)) ** 2))
    profile[:, 0] = np.minimum(profile[:, 0], 24)
    return profile.astype("f")


def spectral_basis(groom, prior):
    """Estimate broadband spectral *ratios* from median diffuse albedo.

    A single optical density scale is unidentifiable against exposure.
    Fix the red band, fit the other two relative to it, and bound departure
    from the narrowband model. This is a shared extinction basis before Beer
    attenuation. It cannot recolor a specular reflection or shade a surface.
    """
    albedo = np.median(groom["colors"], axis=0).clip(0.00015, 0.92)
    basis = np.asarray([EU, PHEO], dtype="f")
    reference = prior[len(prior) // 2, :2] @ basis
    ratios = (np.log(albedo) / np.log(albedo[0])) ** 2
    scale = (ratios * reference[0] / reference).clip(0.48, 1.32)
    return basis * scale


def concentration(prior, shift):
    """Positive pigment and bounded cuticle roughness at each control site."""
    eu, ph, beta = prior.unbind(-1)
    a, b, c = shift.tanh().unbind(-1)
    return torch.stack(
        (eu * (0.38 * a).exp(), ph * (0.55 * b).exp(), beta + 0.035 * c), dim=-1
    )


def coordinates(uv, arc):
    """Equal-area scalp disk and root-to-tip arc in unit cube coordinates.

    The square root spaces the knots closely near the root, where pigment and
    launch change within a centimetre even on long hair.
    """
    along = arc.clamp(0, 1).sqrt()
    return torch.cat(
        (uv[:, None, :].expand(-1, arc.shape[1], -1), along[..., None]), dim=-1
    )


def sample_lattice(lattice, coord):
    """Trilinear sample with coordinates (u,v,s), storage (s,v,u,channel)."""
    src = lattice.permute(3, 0, 1, 2)[None]
    values = F.grid_sample(
        src,
        2 * coord[None, None] - 1,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return values[0, :, 0].permute(1, 2, 0)


def pigment_reach(groom):
    """Length that pigment is spread over, where the hair itself is shorter.

    A baby hair is as dark as the first centimetres of its neighbors. Measured
    once on the full groom, or it would change color between levels of detail.
    """
    length = np.linalg.norm(np.diff(groom["points"], axis=1), axis=2).sum(1)
    own, long = groom["parent"], ~groom["fine"]
    near = np.bincount(own[long], length[long], own.max() + 1)
    near /= np.bincount(own[long], minlength=own.max() + 1).clip(1)
    return np.where(long, 0, near[own]).astype("f")


def follicle_noise(roots):
    """An even spread over -1 to 1 that depends only on the place of a root in mm.

    Any subset or order of the same hairs gives every hair the same value again.
    """
    phase = np.asarray(roots, float) @ [3.71, 6.13, 4.57]
    return (4 * abs(phase - np.floor(phase) - 0.5) - 1).astype("f")


def apply_material(groom, model):
    """Evaluate the intrinsic field at each actual hair, on normalized arc.

    This evaluation has no dependence on a camera, lighting or occlusion.
    The material can be transported unchanged with a moving or decimated rod.
    With `sheen` in the model, the roughness of single hairs differs by up to
    this share, as cuticles do.
    """
    p = groom["points"]
    n, k = p.shape[:2]
    disk = sphere_dir_to_uv(p[:, 0] - model["center"]).astype("f")
    field = torch.as_tensor(model["lattice"], dtype=torch.float32, device="cpu")
    layers = np.empty((3, n, k), dtype=np.float16)
    length = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
    if "pigment_mm" in groom:
        length = np.maximum(length, groom["pigment_mm"])
    length = torch.from_numpy(length.astype("f")).clamp_min(1e-5)
    for first in range(0, n, 4096):
        sl = slice(first, first + 4096)
        q = torch.from_numpy(p[sl]).float()
        arc = F.pad(q.diff(dim=1).norm(dim=2).cumsum(1), (1, 0))
        coord = coordinates(torch.from_numpy(disk[sl]), arc / length[sl, None])
        sample = sample_lattice(field, coord)
        layers[:, sl] = sample.permute(2, 0, 1).numpy()
    if not np.isfinite(layers).all():
        raise ValueError("Nonfinite intrinsic material")
    if "sheen" in model:
        own = 1 + float(model["sheen"]) * follicle_noise(p[:, 0])[:, None]
        layers[2] = (layers[2] * own).clip(0.05, 1)
    groom.update(zip(ATTRIBUTES, layers, strict=True))
    groom["absorbers"] = np.broadcast_to(model["basis"], (n, 2, 3))


def camera(view, send):
    """Reject background, exposed scalp and matte boundary pixels."""
    mask = send(view["matte"])
    interior = -F.max_pool2d(-mask[None, None], 9, 1, 4)[0, 0]
    return {
        "W": send(view["W"]),
        "K": send(view["K"]),
        "depth": send(view["depth"]) + 1,
        "mask": interior > 0.84,
        "rgb": torch.as_tensor(view["rgb"], device=mask.device),
    }


def image(q, i, cam, radius, strength, mip, optical, light, basis):
    """Evaluate view-dependent three-path RGB and ordered transmittance."""
    a, b, u, w = projection(q, i, cam)
    tangent = q[i + 1] - q[i]
    view = -(a + b) @ cam["W"][:3, :3]
    appearance = FiberLight(tangent, view, optical, light, basis)
    return rasterize(
        (u, w),
        (a[:, 2], b[:, 2]),
        None,
        tangent.norm(dim=1),
        cam["K"],
        cam["depth"].shape,
        radius,
        strength,
        None,
        "beta",
        cam["depth"],
        depth_mode="midpoint",
        mip_variance=mip,
        appearance=appearance,
    )


def display(rgb):
    """Encode the linear estimator in the photographs' display space."""
    return torch.where(
        rgb < 0.0031308,
        rgb * 12.92,
        1.055 * rgb.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
    )


def photo_loss(render, camera):
    alpha = render[..., :1].detach()
    confidence = camera["mask"][..., None] * (2.5 * alpha - 1.45).clamp(0, 1)
    rgb = display(render[..., 1:4] / alpha.clamp_min(0.2))
    residual = rgb - camera["rgb"] / 255.0
    denom = confidence.sum().clamp_min(1)
    err = (residual.square() + 0.0004).sqrt() - 0.02
    # A pooled chromaticity constraint prevents the optimizer from minimizing
    # a per-pixel absolute error by desaturating a transmission lobe.
    bias = (residual * confidence).sum((0, 1)) / denom
    return (err * confidence).sum() / (3 * denom) + 0.76 * bias.square().mean()


def regularization(shift, global_shift, light, progress, meter=None):
    lap = sum(shift.diff(dim=k).square().mean() for k in range(3))
    # During exposure calibration the material degrees of freedom are stiff.
    # Keep the spatial prior after warm-up to prevent view-specific patches.
    # A reading from bare skin replaces the assumption of even, neutral light.
    guess = torch.zeros_like(light) if meter is None else meter
    neutral = (light - guess) - (light - guess).mean(1, keepdim=True)
    level = 0 if meter is None else 0.05 * (light[0] - meter[0]).square().mean()
    if meter is not None:
        # The hue was measured. Pigment has to explain the color of the hair.
        level = level + 0.6 * neutral[0].square().mean()
    return (
        (1 + 4 * (1 - progress) ** 4)
        * (
            0.0035 * shift.square().mean()
            + 0.006 * global_shift.square().mean()
            + 0.0025 * lap
        )
        + (0.0012 if meter is None else 0.004) * (light - guess)[1:].square().mean()
        + 0.036 * neutral.square().mean()
        + level
    )


def fit_material(
    groom,
    guides,
    feather,
    center,
    views,
    *,
    device="cuda",
    batch=8,
    steps=None,
    resolution=20,
    knots=9,
    random_seed=313,
    meter=None,
):
    """Invert a low-frequency spatial field and one shared log-SH environment.

    The guide raster approximates the areal coverage of the dense sub-bundles.
    Neighbor depth is integrated on the physical groom, including fine fibers.
    Only the intrinsic lattice is used for rendering or subsequent resampling.
    """
    start = time.monotonic()
    if (
        type(batch) is not int
        or not 8 <= batch <= min(len(views), 16)
        or type(resolution) is not int
        or not 4 <= resolution <= 64
        or type(knots) is not int
        or not 3 <= knots <= 32
        or (steps is not None and (type(steps) is not int or steps <= 0))
    ):
        raise ValueError("Invalid optical inversion settings")
    n = len(guides)
    if steps is None:
        steps = max(3 if n <= 512 else 192, (len(views) + batch - 1) // batch)

    def send(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    rng = np.random.default_rng(random_seed)
    k = min(56 if n > 512 else 24, guides.shape[1])
    path = respace(guides, k).astype("f")
    grid = optical_grid(groom["points"], groom["radii"], 80)
    depth = grid.depth((path[:, 1:] + path[:, :-1]) * 0.5).reshape(-1, 1)
    photos = [camera(v, send) for v in views]
    q = send(path).flatten(0, 1)
    i = (
        torch.arange(n, device=device)[:, None] * k + torch.arange(k - 1, device=device)
    ).flatten()
    edge = send(feather).repeat_interleave(k - 1)
    radius = 0.165 + 0.034 * edge
    strength = 1.9 + 1.2 * edge
    mip = mip_filter(
        q[i], q[i + 1], [(v["W"], v["K"]) for v in photos], photos[0]["mask"].shape
    )
    arc = (torch.arange(k - 1, device=device) + 0.5) / (k - 1)
    coord = coordinates(
        send(sphere_dir_to_uv(path[:, 0] - center)), arc[None].expand(n, -1)
    )
    init = calibrate(groom, knots)
    basis = send(spectral_basis(groom, init))
    prior = send(init)[:, None, None]
    local = q.new_zeros((knots, resolution, resolution, 3), requires_grad=True)
    trend = q.new_zeros((knots, 1, 1, 3), requires_grad=True)
    light = q.new_zeros((9, 3))
    if meter is None:
        light[0] = -1.1
        light[2] = -0.45
        reading = None
    else:
        reading = send(meter)
        light += reading
    light.requires_grad_()
    tau = send(depth)
    solver = torch.optim.Adam(
        [
            {"params": [local], "lr": 0.031},
            {"params": [trend], "lr": 0.022},
            {"params": [light], "lr": 0.054},
        ],
        eps=1e-9,
    )
    seen = np.zeros(len(views), int)
    history = []
    print("Optics", n, "guides", steps, "updates", len(views), "views", flush=True)
    for step, indices in enumerate(camera_batches(len(views), batch, steps, rng)):
        seen[indices] += 1
        progress = step / steps
        solver.zero_grad(set_to_none=True)
        lattice = concentration(prior, trend + local)
        mat = sample_lattice(lattice, coord).reshape(-1, 3)
        optical = torch.cat((mat, tau), dim=1)
        data = optical.detach().requires_grad_()
        err = 0
        for j in indices:
            rendered = image(q, i, photos[j], radius, strength, mip, data, light, basis)
            loss = (
                photo_loss(rendered, photos[j])
                * views[j].get("camera_share", 1.0)
                / batch
            )
            loss.backward()
            err = err + loss.detach()
        reg = regularization(local, trend, light, progress, reading)
        torch.autograd.backward((optical, reg), (data.grad, torch.ones_like(reg)))
        for group, rate in zip(solver.param_groups, (0.031, 0.022, 0.054), strict=True):
            ramp = (
                min(1, max(0, (progress - 0.15) * 5))
                if steps > 2 and group is not solver.param_groups[-1]
                else 1
            )
            group["lr"] = rate * ramp * (1 - 0.87 * progress**2)
        solver.step()
        history.append(float(err))
        if (step + 1) % 48 == 0:
            print("Optical fit", step + 1, float(np.mean(history[-24:])), flush=True)
    lattice = concentration(prior, trend + local).detach().cpu().numpy()
    fitted = light.detach().cpu().numpy()
    if not (
        np.isfinite(lattice).all()
        and np.isfinite(fitted).all()
        and np.isfinite(history).all()
    ):
        raise ValueError("Nonfinite optical inversion")
    state = {
        "center": center,
        "basis": basis.cpu().numpy(),
        "lattice": lattice,
        "sh": fitted,
        "prior": prior[:, 0, 0].cpu().numpy(),
        "loss": np.array(history),
        "observations": seen,
    }
    apply_material(groom, state)
    window = max(1, min(24, len(history) // 5))
    summary = {
        k: np.median(
            groom[k][:, [0, groom[k].shape[1] // 2, -1]].astype("f"), axis=0
        ).tolist()
        for k in ATTRIBUTES
    }
    return state, {
        "steps": steps,
        "cameras": int((seen > 0).sum()),
        "batch": batch,
        "initial": float(np.mean(history[:window])),
        "final": float(np.mean(history[-window:])),
        "depth_percentiles": np.percentile(depth, [10, 50, 90]).tolist(),
        "median_root_mid_tip": summary,
        "seconds": time.monotonic() - start,
    }
