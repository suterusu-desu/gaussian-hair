"""Three coupled scales of motion supervised by observed crests and troughs."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .hair_splat import mip_filter, rasterize
from .optical_depth import ease
from .ridge_maps import hessian_kernel, observations, ridge_loss
from .ridge_relief import contour_guard, preserve_support, project_valleys, sculpt
from .rod_clusters import classify, ribbons, sheet_graph
from .rod_fit import camera_batches, contact
from .rod_geometry import distances, respace, signed_mask, spline_basis, upsample
from .strand_fit import Strands, angular_loss
from .view_sampling import representative_indices


def intervals(view, center):
    """Choose comparable physical scales at different focal lengths."""
    z = (view["W"][:3, :3] @ center + view["W"][:3, 3])[2]
    px = view["K"][0, 0] / max(1, z)
    return tuple(max(1, round(float(px * mm))) for mm in (1.7, 3.5, 6.8))


def camera_data(view, center, kernel):
    def send(x):
        return torch.as_tensor(x, dtype=kernel.dtype, device=kernel.device)

    scales = intervals(view, center)
    mask = send(view["matte"])
    maps = observations(send(view["rgb"]) / 255, mask, kernel, scales)
    return {
        "W": send(view["W"]),
        "K": send(view["K"]),
        "depth": send(view["depth"]) + 1,
        "matte": mask.half(),
        "weight": send(view["weight"]).half(),
        "axis": send(view["axis"]).half(),
        "distance": send(signed_mask(view["matte"]).clip(-10, 12)).half(),
        "target": [m.half() for m in maps],
        "scales": scales,
    }


def projection(q, i, camera):
    w, intrinsic = camera["W"], camera["K"]
    xyz = q @ w[:3, :3].T + w[:3, 3]
    screen = xyz @ intrinsic.T
    uv = screen[:, :2] / screen[:, 2:].clamp_min(1e-4)
    return xyz[i], xyz[i + 1], uv[i], uv[i + 1]


def render_relief(q, i, v, center, radius, strength, mip, gain=0.039):
    """Visibility resolved relief under a constant albedo.

    Depth and an end-on darkening cue share the very same sorted transmittance
    as the coverage and direction channels. Normals toward the viewer lift a
    crest. The fitter has no color parameters to paint a simulated shadow.
    """
    a, b, u, w = projection(q, i, v)
    mid = (a + b) * 0.5
    z0 = center @ v["W"][2, :3] + v["W"][2, 3]
    end = (F.normalize(a - b, dim=1) * F.normalize(mid, dim=1)).sum(1)
    value = gain * (z0 - mid[:, 2]) - 0.14 * end.square()
    image = rasterize(
        (u, w),
        (a[:, 2], b[:, 2]),
        None,
        (a - b).norm(dim=1),
        v["K"],
        v["depth"].shape,
        radius,
        strength,
        value,
        "beta",
        v["depth"],
        depth_mode="midpoint",
        softening=0.25,
        mip_variance=mip,
    )
    alpha = image[..., 0]
    relief = image[..., 1] / alpha.clamp_min(0.02) + 0.21 * alpha
    return image, relief


def sheet_motion(residual, other, weight, release):
    """Diffuse the launch correction across compatible roots only."""
    shared = (residual[other] * weight[..., None, None]).sum(1)
    return torch.lerp(shared, residual, release)


def hierarchy_motion(args, macro, local, section):
    """Transport a spline on the common material coordinate of each ribbon."""
    basis, owner, phase, sheet, release, shape, mobility, envelope = args
    i = phase.long().clamp(0, phase.shape[1] - 2)
    spine = basis @ macro
    shape_fit = 1 + 0.45 * (basis @ section).tanh()
    row = owner[:, None]
    f = (phase - i)[..., None]
    common = torch.lerp(spine[row, i], spine[row, i + 1], f)
    ratio = torch.lerp(shape_fit[row, i], shape_fit[row, i + 1], f)
    local_motion = basis @ local
    # Release the root sheet continuously over the first 25 mm.
    motion = sheet_motion(local_motion, *sheet, release)
    return envelope * (shape * ratio + mobility * (motion + release * common))


def fit_hierarchy(
    points,
    seed,
    views,
    solid,
    center,
    *,
    long,
    device="cuda",
    count=208,
    batch=8,
    steps=None,
    random_seed=176,
    ridge_weight=None,
    cohesion=None,
    lr=0.092,
    relief_strength=None,
):
    """Optimize ribbon transport, arched sections and residual guide splines.

    Every update accumulates derivatives over distinct training cameras before
    differentiating the full three-level deformation. Return actual macro IDs
    and motion, suitable for replay on denser station grids and for export.
    """
    start = time.monotonic()
    n, k = points.shape[:2]
    if type(batch) is not int or not 8 <= batch <= min(16, len(views)):
        raise ValueError("A hierarchy batch needs 8 to 16 distinct cameras")
    if steps is None:
        steps = max(
            (len(views) + batch - 1) // batch, 3 if n <= 512 else (480 if long else 448)
        )
    if relief_strength is None:
        relief_strength = 0.94 if long else 0.29
    if ridge_weight is None:
        ridge_weight = 1.12 if long else 0.90
    if cohesion is None:
        cohesion = 0.82 if long else 0.72
    if (
        type(steps) is not int
        or steps < 1
        or not 0 <= cohesion <= 1
        or not 0 <= relief_strength <= 2
        or not 0 < ridge_weight <= 10
        or not 0 < lr <= 1
        or k < 4
    ):
        raise ValueError("Invalid hierarchy settings")
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def send(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    rng = np.random.default_rng(random_seed)
    center = np.asarray(center)
    stations = min(k, 64 if long else 48)
    modes = min(stations, 20 if long else 11)
    dense = respace(points, k).astype("f")
    x = respace(dense, stations).astype("f")
    index, best = classify(x, count)
    width = rng.uniform(10, 18, len(best)).astype("f")
    phase, shape = ribbons(x, center, index, best, width, long)
    arc = np.column_stack((np.zeros(n), distances(x).cumsum(1)))
    release = ease((arc - 5) / 20)
    lift = ease(arc / 14)
    if long:
        # Anchor the resolved upper silhouette while leaving both curtains
        # free. Apply the taper to the motion and to gathering alike.
        drape = ease((x[..., 1] - center[1] - 74) / 68)
        freedom = 0.31 + 0.69 * drape
    else:
        freedom = np.full_like(arc, 0.85)
    gain = cohesion * release * freedom
    share, weights = sheet_graph(x)
    rest = send(x)
    origin = send(center)
    basis = send(spline_basis(stations, modes))
    owner = torch.as_tensor(index, dtype=torch.long, device=device)
    sheet = torch.as_tensor(share, device=device), send(weights)
    contour = contour_guard(x, center, views) if long else 1
    params = (
        basis,
        owner,
        send(phase),
        sheet,
        send(release[..., None]),
        send(shape * gain[..., None]),
        send(freedom[..., None]),
        send(
            contour
            * preserve_support(x, np.ones_like(x), center, long=long)
            * lift[..., None]
        ),
    )
    macro = rest.new_zeros((len(best), modes, 3), requires_grad=True)
    micro = rest.new_zeros((n, modes, 3), requires_grad=True)
    section = rest.new_zeros((len(best), modes, 1), requires_grad=True)
    solver = torch.optim.Adam(
        [{"params": [macro, section]}, {"params": [micro]}], lr=lr, eps=1e-9
    )
    solid.to(device)
    q = rest.flatten(0, 1)
    strands = Strands(q, torch.arange(n, device=device).repeat_interleave(stations))
    i = strands.edge
    who = strands.owner[i]
    radius = 0.165 + 0.034 * send(seed["feather"])[who]
    strength = 1.9 + 1.2 * send(seed["feather"])[who]
    kernel = hessian_kernel(q)
    photos = [camera_data(v, center, kernel) for v in views]
    mip = mip_filter(
        q[i], q[i + 1], [(v["W"], v["K"]) for v in photos], photos[0]["matte"].shape
    )
    seen = np.zeros(len(views), int)
    history, log = [], []
    scales = rest.new_tensor([0.23, 0.46, 0.31])
    base = rest.diff(dim=1)
    length = base.norm(dim=2).clamp_min(0.18)
    surface = np.zeros_like(dense)
    bias = torch.zeros_like(rest)
    for step, indices in enumerate(camera_batches(len(views), batch, steps, rng)):
        seen[indices] += 1
        solver.zero_grad(set_to_none=True)
        delta = hierarchy_motion(params, macro, micro, section)
        # Reproject a second time after lifting the observed relief. This
        # lets camera support, axial alignment and contact correct the lift.
        if step == steps // 2 and relief_strength:
            deformed = dense + upsample(delta.detach().cpu().numpy(), k).astype("f")
            pick = representative_indices(views, 72)
            measurements = project_valleys(
                send(deformed), [photos[j] for j in pick], 17 if long else 9
            )
            surface = sculpt(
                deformed, measurements.cpu().numpy(), relief_strength, long=long
            )
            if long:
                fall = ease((dense[..., 1] - center[1] + 35) / 121)
                surface *= (0.12 + 0.88 * fall)[..., None]
                surface = preserve_support(
                    dense, surface, center, long=long
                ) * upsample(contour, k).clip(0, 1)
            bias = send(upsample(surface, stations))
        p = rest + delta + bias
        q = p.detach().flatten(0, 1).requires_grad_()
        for j in indices:
            v = photos[j]
            image, relief = render_relief(
                q, i, v, origin, radius, strength, mip, 0.023 if long else 0.031
            )
            ridges = ridge_loss(relief, v["target"], kernel, v["scales"])
            edge = (
                (image[..., 0] - v["matte"]).abs() * (1 + 0.28 * v["distance"].abs())
            ).mean()
            direction = angular_loss(image, v["axis"].float(), v["weight"].float())
            loss = (
                (ridges @ scales) * ridge_weight
                + edge * (10 if long else 12)
                + direction * (2.25 if long else 2.7)
            )
            (loss * views[j].get("camera_share", 1.0) / batch).backward()
            history.append(torch.cat((ridges, edge[None], direction[None])).detach())
        edge = p.diff(dim=1)
        strain = ((edge.norm(dim=2) - length) / length).square().mean()
        d = F.normalize(edge, dim=2) - F.normalize(base, dim=2)
        bend = d.diff(dim=1).square().sum(2).mean()
        wall = F.relu(0.2 - contact(p[:, 1:], solid)).square().mean()
        reg = (
            0.2 * strain
            + 0.19 * bend
            + 0.45 * wall
            + 0.00035 * micro.square().mean()
            + 0.0001 * macro.square().mean()
        )
        (reg + (p.flatten(0, 1) * q.grad).sum()).backward()
        main = lr * (0.19 ** (step / steps))
        solver.param_groups[0]["lr"] = main
        solver.param_groups[1]["lr"] = main * (0.67 if long else 0.51)
        solver.step()
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == steps:
            values = (
                torch.cat(
                    (torch.stack(history).mean(0), torch.stack((strain, bend, wall)))
                )
                .detach()
                .tolist()
            )
            if not np.isfinite(values).all():
                raise FloatingPointError("Unstable ribbon update")
            row = dict(
                zip(
                    (
                        "fine",
                        "middle",
                        "coarse",
                        "edge",
                        "direction",
                        "strain",
                        "bend",
                        "wall",
                    ),
                    values,
                    strict=True,
                )
            )
            row.update(step=step + 1, seconds=time.monotonic() - start)
            log.append(row)
            print("Ribbons", row, flush=True)
            history.clear()
    with torch.no_grad():
        motion = hierarchy_motion(params, macro, micro, section).cpu().numpy()
        change = upsample(motion, k).astype("f") + surface
        moved = dense + change
        moved[:, 0] = points[:, 0]
        state = {
            "macro": index,
            "spine": best,
            "width": width,
            "phase": phase,
            "motion": motion,
            "surface": surface,
            "change": change,
            "coeff": macro.cpu().numpy(),
            "micro": micro.cpu().numpy(),
            "section": section.cpu().numpy(),
        }
    return (
        moved,
        state,
        {
            "locks": len(best),
            "micro": n,
            "steps": steps,
            "batch": batch,
            "visits": seen.tolist(),
            "log": log,
            "peak_bytes": torch.cuda.max_memory_allocated(device)
            if rest.is_cuda
            else 0,
        },
    )
