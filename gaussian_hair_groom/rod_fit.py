"""Multi-camera inverse rendering in a clamped cubic elastic-rod subspace."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .direct_fit import arc_controls, render, train_view
from .hair_splat import mip_filter
from .rod_geometry import signed_mask, spline_basis
from .strand_fit import Strands, angular_loss, photometric


def camera_batches(count, batch, steps, rng):
    """Balanced epochs with distinct cameras in every gradient average."""
    if batch < 8 or batch > 16 or count < batch or steps < 1:
        raise ValueError("Each update requires 8 to 16 distinct training views")
    pool = []
    for _ in range(steps):
        if len(pool) < batch:
            epoch = rng.permutation(count).tolist()
            pool.extend(sorted(epoch, key=set(pool).__contains__))
        yield pool[:batch]
        pool = pool[batch:]


def contact(x, solid):
    """One-sided tangent plane linearization of the signed distance."""
    p = x.reshape(-1, 3)
    d, n = solid(p)
    return (d + ((p - p.detach()) * n).sum(1)).reshape(x.shape[:-1])


def rod_energy(x, rest, roll, solid):
    """Discrete stretch, Darboux bending in a rotating section, twist and weight.

    Compare to the intrinsic curvature transported by the material roll
    about the local tangent. The gravity potential uses metres and +Y down.
    """
    edge = x.diff(dim=1)
    dx = rest.diff(dim=1)
    ref = dx.norm(dim=2).clamp(min=0.1)
    stretch = ((edge.norm(dim=2) - ref) / ref).square().mean()
    t, t0 = F.normalize(edge, dim=2), F.normalize(dx, dim=2)
    bend0 = t0.diff(dim=1)
    axis = F.normalize(t0[:, 1:] + t0[:, :-1], dim=2)
    phi = roll[:, 1:-1, None]
    rotated = bend0 * phi.cos() + torch.linalg.cross(axis, bend0) * phi.sin()
    bend = (t.diff(dim=1) - rotated).square().sum(2).mean()
    twist = (roll.diff(dim=1).square() / ref).mean()
    gravity = (-9.80665e-3 * (x[:, :, 1] - rest[:, :, 1])).mean()
    d = contact(x[:, 1:], solid)
    wall = F.relu(0.15 - d).square().mean()
    return torch.stack((stretch, bend, twist, gravity, wall))


def train_data(view, device):
    v = dict(view)
    # Signed distance is positive outside. A negative value halfway
    # between the two nearest pixel centers puts the target inside.
    sd = signed_mask(v["matte"])
    v["away"] = np.maximum(sd + 1.0, 0)
    v["distance"] = sd.clip(-12, 16)
    v.pop("cell", None)
    return train_view(v, device)


def optimize_rods(
    seed,
    views,
    solid,
    *,
    device="cuda",
    modes=16,
    steps=256,
    batch=8,
    random_seed=712,
    lr=0.103,
    angle_weight=1.25,
    silhouette_weight=7.0,
):
    """Accumulate projection gradients at quadrature points before pulling
    back through the rod basis. Only spline coefficients carry geometry state.
    """
    start = time.monotonic()
    rng = np.random.default_rng(random_seed)
    n, stations, _ = seed["rest"].shape
    if n < 1 or not 8 <= batch <= min(16, len(views)) or steps <= 0:
        raise ValueError("Invalid number of rods, optimizer steps or training views")

    def send(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rest = send(seed["rest"])
    solid.to(device)
    basis = send(spline_basis(stations, modes))
    # The first 12 mm smoothly release the clamped follicle displacement.
    length = rest.diff(dim=1).norm(dim=2).cumsum(1)
    u = F.pad(length, (1, 0)).div(12).clamp(0, 1)
    weight = (u * u * (3 - 2 * u))[..., None]
    coeff = rest.new_zeros((n, modes, 4), requires_grad=True)
    q = rest.flatten(0, 1)
    strands = Strands(q, torch.arange(n, device=device).repeat_interleave(stations))
    i = strands.edge
    targets = [
        v["rgb"][v["matte"] > 0.8].mean(0) for v in views if (v["matte"] > 0.8).any()
    ]
    if not targets:
        raise ValueError("No confident foreground observations")
    target = send(np.median(targets, axis=0) / 255)
    photo = [train_data(v, device) for v in views]
    cameras = [(v["W"], v["K"]) for v in photo]
    mip = mip_filter(q[i], q[i + 1], cameras, photo[0]["matte"].shape)
    knots = 7
    l, f, _ = arc_controls(q, strands, knots)
    base = 2.9 + send(seed["feather"]) * 2.7
    shade = rest.new_zeros(n, 3, 3, requires_grad=True)
    color = rest.new_zeros(n, knots, 5)
    color[:, :, :3] = target.clamp(0.01, 0.96).logit()
    color[:, :, 3] = 0.52
    color[:, -1, 3] = -0.75
    color.requires_grad_()
    solver = torch.optim.Adam(
        [{"params": [coeff], "lr": lr}, {"params": [color, shade], "lr": 0.026}],
        eps=1e-9,
    )
    log, history = [], []
    seen = np.zeros(len(views), int)
    for step, indices in enumerate(camera_batches(len(views), batch, steps, rng)):
        seen[indices] += 1
        solver.zero_grad(set_to_none=True)
        motion = (basis @ coeff) * weight
        x = rest + motion[:, :, :3]
        roll = motion[:, :, 3] * 0.12
        sample = x.detach().flatten(0, 1).requires_grad_()
        for j in indices:
            v = photo[j]
            image, outside, _ = render(
                sample, strands, v, shade, color, base, mip, (l, f), "beta"
            )
            a = image[:, :, 0]
            mask = v["matte"]
            # Only the true background is observed behind a fiber. Use a
            # neutral plate under the masked foreground to avoid RGB leakage.
            bg = torch.lerp(v["rgb"], target, mask[..., None])
            rgb = image[..., 1:4] + (1 - a[..., None]) * bg
            photo_loss = photometric(rgb, v["rgb"])
            silhouette = ((a - mask).abs() * (1 + v["distance"].abs() * 0.24)).mean()
            angular = angular_loss(image, v["axis"], v["weight"])
            loss = (
                2 * photo_loss
                + silhouette_weight * silhouette
                + angle_weight * angular
                + 0.32 * outside
            )
            # Keep distinct cameras per update. Only measured image terms
            # carry importance, leaving the elastic energy in physical units.
            (loss * v.get("camera_share", 1.0) / batch).backward()
            history.append(
                torch.stack([photo_loss, silhouette, angular, outside]).detach()
            )
        physical = rod_energy(x, rest, roll, solid)
        reg = physical @ rest.new_tensor([0.13, 0.11, 0.025, 0.025, 0.62])
        reg = reg + 0.00014 * motion.square().mean() + 0.001 * shade.square().mean()
        (reg + (x.flatten(0, 1) * sample.grad).sum()).backward()
        solver.param_groups[0]["lr"] = lr * (0.16 ** (step / steps))
        solver.step()
        with torch.no_grad():
            color[:, :, 3:].clamp_(-1.4, 2.6)
            if step == 0 or (step + 1) % 32 == 0 or step == steps - 1:
                values = torch.cat((torch.stack(history).mean(0), physical)).tolist()
                if not np.isfinite(values).all():
                    raise FloatingPointError("Unstable rod optimization")
                row = dict(
                    zip(
                        (
                            "photo",
                            "silhouette",
                            "angle",
                            "outside",
                            "stretch",
                            "bend",
                            "twist",
                            "gravity",
                            "contact",
                        ),
                        values,
                        strict=True,
                    )
                )
                row.update(step=step + 1, seconds=time.monotonic() - start)
                print(row, flush=True)
                log.append(row)
                history.clear()
    with torch.no_grad():
        motion = (basis @ coeff) * weight
        fit = {
            "points": rest + motion[:, :, :3],
            "roll": motion[:, :, 3] * 0.12,
            "coeff": coeff,
            "color": color[:, :, :3].sigmoid(),
            "sh": shade,
        }
        return {k: v.cpu().numpy() for k, v in fit.items()}, {
            "log": log,
            "visits": seen.tolist(),
            "batch": batch,
            "modes": modes,
            "steps": steps,
            "angle_weight": angle_weight,
            "silhouette_weight": silhouette_weight,
            "peak_bytes": torch.cuda.max_memory_allocated(rest.device)
            if rest.is_cuda
            else 0,
        }
