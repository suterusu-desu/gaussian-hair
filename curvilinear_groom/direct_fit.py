"""Native multiview optimization of connected, independently movable fibers."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .flow import tangents
from .hair_splat import rasterize
from .raycast import cast
from .strand_fit import Hull, Strands, coverage, topology


def photograph(capture, scalp, index):
    """Prepare full-resolution evidence and visibility of fixed head primitives."""
    W, K = capture.W[index], capture.K[index]
    rgb = capture.frames[index]
    hair = capture.observation(index)[1].astype("f4")
    y, x = np.indices(hair.shape, dtype="f4")
    ray = np.stack((x.ravel() + 0.5, y.ravel() + 0.5, np.ones(x.size, "f4")), 1)
    d = ray @ np.linalg.inv(K).T @ W[:3, :3]
    o = np.broadcast_to(-W[:3, 3] @ W[:3, :3], d.shape)
    hit, bary, depth = cast(scalp.scene, o, d)
    # One dual cell per vertex plus a separate background primitive.
    cells = np.where(hit < 0, 0, 1 + scalp.t[hit, bary.argmax(1)])
    depth = np.where(hit < 0, 1e6, depth)
    if scalp.torso is not None:
        gap = np.flatnonzero(hair.ravel() < 0.5)
        if len(gap):
            body, _, z = cast(scalp.torso, o[gap], d[gap])
            depth[gap] = np.minimum(depth[gap], np.where(body < 0, 1e6, z))
    axis, weight = tangents(rgb, hair)
    inside = cv2.dilate((hair > 0.05).astype("u1"), np.ones((3, 3), "u1"))
    away = cv2.distanceTransform(1 - inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return {
        "W": W.astype("f4"),
        "K": K.astype("f4"),
        "rgb": rgb.copy(),
        "matte": hair.astype("f2"),
        "depth": depth.reshape(hair.shape).astype("f4"),
        "cell": cells.reshape(hair.shape).astype("i4"),
        "away": away.astype("f2"),
        "axis": axis.astype("f2"),
        "weight": weight.astype("f2"),
    }


def observations(capture, scalp, rows, workers=4):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda i: photograph(capture, scalp, i), rows))


def samples(p, u):
    """Sample uniform-index paths at a matrix of fractional locations."""
    f = np.clip(u, 0, 1) * (p.shape[1] - 1)
    i = f.astype(int).clip(max=p.shape[1] - 2)
    row = np.arange(len(p))[:, None]
    return p[row, i] + (p[row, i + 1] - p[row, i]) * (f - i)[..., None]


def select_fibers(data, count, stations, rng):
    """Stratify by existing lock, then fill the budget with actual fibers."""
    p = data["points"]
    order = rng.permutation(len(p))
    first = np.unique(data["parent"][order], return_index=True)[1]
    pick = order[
        np.r_[rng.permutation(first), np.delete(np.arange(len(p)), first)][:count]
    ]
    u = np.broadcast_to(np.linspace(0, 1, stations), (len(pick), stations))
    return pick, samples(p[pick], u).astype("f4")


def arc_controls(x, strands, count):
    """Arc interpolation indices, held fixed during a gradient step."""
    i = strands.edge
    ds = torch.zeros_like(x[:, 0])
    ds[i + 1] = (x[i + 1] - x[i]).norm(dim=1)
    distance = ds.double().cumsum(0)
    distance = (distance - distance[strands.root][strands.owner]).float()
    u = distance / distance[strands.tip][strands.owner].clamp_min(1.0e-7)
    at = 0.5 * (u[i] + u[i + 1]) * (count - 1)
    left = at.long().clamp_max(count - 2)
    return left, at - left, distance


@torch.no_grad()
def direction_field(x, strands, exposure, radius=5.0, neighbors=64):
    """Consensus axes among visible nearby *other* shafts, independent of sign."""
    from scipy.spatial import cKDTree

    edge = strands.edge
    dx = x[edge + 1] - x[edge]
    mid = (x[edge] + x[edge + 1]) * 0.5
    importance = (exposure[edge] + exposure[edge + 1]) * 0.5
    idx = importance.topk(max(1, int(len(edge) * 0.3))).indices
    idx = idx[importance[idx] > 0]
    target = torch.zeros_like(mid)
    if len(idx) < 2:
        return target
    others = mid[idx].cpu().numpy()
    tree = cKDTree(others)
    n = min(neighbors, len(idx))
    t = F.normalize(dx[idx], dim=1)
    tensor = (t[:, :, None] * t[:, None, :]).flatten(1)
    owner = strands.owner[edge]
    # Accumulate in bounded chunks even for multi-million-edge models.
    for j in range(0, len(edge), 32768):
        sl = slice(j, j + 32768)
        d, k = tree.query(
            mid[sl].cpu().numpy(), k=n, distance_upper_bound=radius, workers=6
        )
        ids = torch.as_tensor(k.clip(max=len(idx) - 1), device=x.device)
        w = (
            (
                1
                - torch.as_tensor(d, device=x.device, dtype=x.dtype).square()
                / radius**2
            )
            .clamp_min(0)
            .square()
        )
        w *= owner[sl, None] != owner[idx[ids]]
        mat = (tensor[ids] * w[..., None]).sum(1).view(-1, 3, 3)
        # Symmetric 3x3 eigensolves on CPU avoid per-matrix GPU launch overhead.
        values, vectors = np.linalg.eigh(mat.cpu().numpy())
        keep = (values[:, -1] - values[:, -2]) >= 0.25 * values.sum(1)
        keep &= values.sum(1) >= 1
        target[sl] = torch.as_tensor(vectors[:, :, -1] * keep[:, None], device=x.device)
    return target


def field_loss(dx, axes):
    length = dx.norm(dim=1).detach()
    w = length * (axes.square().sum(1) > 0.5)
    mismatch = 1 - (F.normalize(dx, dim=1) * axes).sum(1).abs()
    return (w * mismatch).sum() / w.sum().clamp_min(1.0e-7)


@torch.no_grad()
def project_solid(x, solid, margin, root):
    """Cancel penetration in bounded steps, report unresolved vertices."""
    for i in range(11):
        d, n = solid(x)
        deficit = (margin - d).clamp_min(0).masked_fill_(root, 0)
        if i == 10 or deficit.max() < 0.005:
            return d, n, deficit > 0.005
        x.add_(n * deficit.clamp_max(0.5)[:, None])


def train_view(view, device):
    data = {k: torch.as_tensor(v, device=device) for k, v in view.items()}
    return {
        k: (v if k == "cell" else v.float() / 255 if k == "rgb" else v.float())
        for k, v in data.items()
    }


def hull_for(views, volume):
    hull = Hull.__new__(Hull)
    hull.views = [
        (
            v["W"],
            v["K"],
            cv2.dilate(v["matte"].astype("f4"), np.ones((5, 5), "u1")),
            v["depth"],
        )
        for v in views[:: max(1, len(views) // 24)]
    ]
    hull.volume = volume
    return hull


def render(x, strands, view, sh, controls, base, mip, indices, kernel):
    W, K = view["W"], view["K"]
    cam = x @ W[:3, :3].T + W[:3, 3]
    p = cam @ K.T
    uv = p[:, :2] / p[:, 2:].clamp_min(1.0e-4)
    i = strands.edge
    s = strands.owner[i]
    a, b = cam[i], cam[i + 1]
    look = F.normalize(-(a + b) @ W[:3, :3], dim=1)
    # Degree-one real spherical harmonics, with basis scales in the weights.
    l, f = indices
    knots = torch.lerp(controls[s, l], controls[s, l + 1], f[:, None])
    rgb = torch.sigmoid(knots[:, :3] + (sh[s] * look[:, :, None]).sum(1))
    optical = knots[:, 3].sigmoid() * base[s]
    width = 0.08 + 0.185 * knots[:, 4].sigmoid()
    strength = optical * ((a[:, 2] > 0) & (b[:, 2] > 0))
    wall = view["depth"] + 1.0
    image = rasterize(
        (uv[i], uv[i + 1]),
        (a[:, 2], b[:, 2]),
        None,
        (a - b).norm(dim=1),
        K,
        wall.shape,
        width,
        strength,
        rgb,
        kernel,
        wall,
        depth_mode="midpoint",
        softening=0.25,
        mip_variance=mip,
    )
    h, w = wall.shape
    at = (2 * uv / uv.new_tensor([w, h]) - 1)[None, None]
    z = F.grid_sample(
        wall[None, None], at, mode="nearest", align_corners=False
    ).flatten()
    dist = F.grid_sample(
        view["away"][None, None], at, align_corners=False, padding_mode="border"
    ).flatten()
    seen = (cam[:, 2] < z) & (cam[:, 2] > 0)
    return image, (dist * seen).mean(), rgb


def adapt(solver, x, u, pull, exposure, strands, hull, solid, limits):
    """Reseat Adam buffers on the edited graph, including bisected edges."""
    pts, pos, ids, (a, b), report = topology(x, u, pull, strands, hull, solid, limits)

    def send(v):
        return torch.as_tensor(v, device=x.device)

    left, right = send(a), send(b)

    def remap(v):
        return 0.5 * (v[left] + v[right])

    y = send(pts).requires_grad_()
    state = solver.state.pop(x)
    for key in ("exp_avg", "exp_avg_sq"):
        state[key] = remap(state[key])
    solver.param_groups[0]["params"] = [y]
    solver.state[y] = state
    return y, send(pos), remap(pull), remap(exposure), Strands(y, send(ids)), report


def optimize(
    data,
    views,
    volume,
    solid,
    n_cells,
    out,
    *,
    device="cuda",
    count=20480,
    stations=40,
    steps=600,
    knots=8,
    interval=200,
    kernel="beta",
    seed=713,
    lr=0.026,
):
    """Fit actual fibers. Serialize ragged polylines with their original strand IDs."""
    from .hair_splat import mip_filter
    from .strand_fit import angular_loss, photometric, routed_backward, scale_turn

    if count < 1 or steps < 1 or interval < 1 or stations < 5 or knots < 2 or not views:
        raise ValueError("Invalid direct fitting budget")
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    ids, initial = select_fibers(data, count, stations, rng)
    count = len(ids)

    def send(x, dtype=torch.float32):
        return torch.as_tensor(x, device=device, dtype=dtype)

    hull = hull_for(views, volume)
    cameras = [(send(v["W"]), send(v["K"])) for v in views]
    shape = views[0]["matte"].shape
    if any(v["matte"].shape != shape for v in views):
        raise ValueError("Training photos must have equal extents")
    x = send(initial.reshape(-1, 3)).clone().requires_grad_()
    u = send(np.tile(np.linspace(0.0, 1.0, stations), count))
    strands = Strands(x, torch.arange(count, device=device).repeat_interleave(stations))
    roots = x.detach()[::stations].clone()
    solid.to(device)
    pigment = send(data["colors"][ids]).clamp(0.001, 0.7).pow(0.45)
    target = (
        np.median(
            [
                v["rgb"][v["matte"] > 0.8].mean(0)
                for v in views
                if (v["matte"] > 0.8).any()
            ],
            axis=0,
        )
        / 255
    )
    if not np.isfinite(target).all():
        raise ValueError("No confident foreground")
    color = (pigment / pigment.mean(0) * send(target)).clamp(0.023, 0.87)
    controls = x.new_zeros(count, knots, 5)
    controls[:, :, :3] = color.logit()[:, None]
    controls[:, :, 3] = 0.6
    controls[:, -1, 3] = -0.65
    controls[:, :, 4] = -0.55
    controls.requires_grad_()
    sh = x.new_zeros(count, 3, 3, requires_grad=True)
    base = send((np.median(data["radii"][ids], axis=1) / 0.04).clip(0.4, 1.5)) * 2.8
    proxy = x.new_full((n_cells + 1, 3), 0.6, requires_grad=True)
    solver = torch.optim.Adam(
        [
            {"params": [x], "lr": lr},
            {"params": [controls, sh], "lr": 0.023},
            {"params": [proxy], "lr": 0.045},
        ],
        eps=1.0e-12,
    )
    logs = []
    events = []
    pull = torch.zeros_like(x)
    exposure = torch.zeros_like(u)
    axes = None
    longest = (
        float(np.linalg.norm(np.diff(initial, axis=1), axis=2).sum(1).max()) * 1.05
    )
    queue = []
    steps_log = []
    rollback = 0
    for step in range(steps):
        if not queue:
            queue = list(rng.permutation(len(views)))
        view = train_view(views[queue.pop()], device)
        if step and step % interval == 0:
            x, u, pull, exposure, strands, event = adapt(
                solver, x, u, pull, exposure, strands, hull, solid, (0.6, longest, 1.5)
            )
            axes = direction_field(x, strands, exposure)
            event.update(
                step=step, axis_support=int((axes.square().sum(1) > 0.5).sum())
            )
            events.append(event)
            print(event, flush=True)
        with torch.no_grad():
            i = strands.edge
            if step % 100 == 0 or step % interval == 0:
                mip = mip_filter(x[i], x[i + 1], cameras, shape)
            if step % 10 == 0 or step % interval == 0:
                l, f, arc = arc_controls(x, strands, knots)
                margin = (0.3 * arc).clamp(max=0.27)
            if step % interval == 0:
                d, n, failed = project_solid(x, solid, margin, strands.root)
                if failed.any():
                    raise ValueError("Unresolved initial SDF projection")
        solver.zero_grad(set_to_none=True)
        solver.param_groups[0]["lr"] = lr * (0.1 ** (step / max(steps - 1, 1)))
        image, away, rgb = render(
            x, strands, view, sh, controls, base, mip, (l, f), kernel
        )
        rgb.retain_grad()
        matte = view["matte"]
        alpha = image[..., 0]
        backdrop = proxy[view["cell"]].sigmoid()
        comp = routed_backward(image[..., 1:4], alpha, backdrop, matte)
        photo = photometric(comp, view["rgb"])
        cov = coverage(alpha, matte)
        angle = angular_loss(image, view["axis"], view["weight"])
        turn = scale_turn(x, strands, 0.265)
        direct = (
            field_loss(x[i + 1] - x[i], axes) if axes is not None else x.new_zeros(())
        )
        loss = (
            photo
            + 10 * cov
            + 10 * away
            + 0.08 * angle
            + 0.00195 * turn
            + 0.0047 * direct
        )
        loss.backward()
        with torch.no_grad():
            exposure.mul_(0.95)
            visible = rgb.grad.norm(dim=1) * 0.025
            exposure[i] += visible
            exposure[i + 1] += visible
            pull.lerp_(x.grad, 0.05)
            x.grad.sub_(
                n
                * (x.grad * n).sum(1, keepdim=True).clamp_min(0)
                * (d < margin + 0.05)[:, None]
            )
            x.grad[strands.root] = 0
            before = x.clone()
            solver.step()
            x[strands.root] = roots
            d, n, failed = project_solid(x, solid, margin, strands.root)
            failed |= (x - before).norm(dim=1) > 3
            if failed.any():
                rollback += int(failed.sum())
                x[failed] = before[failed]
                d, n = solid(x)
            steps_log.append(torch.stack((loss, photo, cov, angle, away, turn, direct)))
            if step in (0, 9) or (step + 1) % 48 == 0 or step + 1 == steps:
                stats = torch.stack(steps_log).mean(0).tolist()
                if not np.isfinite(stats).all():
                    raise FloatingPointError("Nonfinite direct optimization")
                logs.append(
                    dict(
                        step=step + 1,
                        vertices=len(x),
                        elapsed=time.perf_counter() - started,
                        **dict(
                            zip(
                                (
                                    "loss",
                                    "photo",
                                    "coverage",
                                    "angle",
                                    "edt",
                                    "turn",
                                    "direction",
                                ),
                                stats,
                            )
                        ),
                    )
                )
                print(
                    step + 1,
                    len(x),
                    round(logs[-1]["elapsed"], 2),
                    [round(a, 6) for a in stats],
                    flush=True,
                )
                steps_log.clear()

    def array(v):
        return v.detach().cpu().numpy()

    if not torch.equal(x[strands.root], roots):
        raise RuntimeError("Follicle displacement")
    _, _, arc = arc_controls(x.detach(), strands, knots)
    np.savez(
        out,
        ids=ids,
        points=array(x),
        owner=array(strands.owner),
        u=array(u),
        seed=initial,
        controls=array(controls),
        sh=array(sh),
        proxy=array(proxy),
        arc=array(arc),
    )
    return {
        "count": count,
        "stations": stations,
        "steps": steps,
        "knots": knots,
        "seed": seed,
        "events": events,
        "history": logs,
        "shape": shape,
        "rollbacks": rollback,
        "views": len(views),
        "elapsed": time.perf_counter() - started,
    }


def recover(model, stations):
    """Resolve ragged topology back onto the original high-resolution station grid.

    Apply displacements relative to the seed interpolant so sub-sample bends
    are preserved. Arc growth extends the tail beyond the last original node.
    """
    from scipy.special import expit

    from .strand_fit import opacity_surgery

    q, u, owner, seed = (model[k] for k in ("points", "u", "owner", "seed"))
    edges = np.r_[0, np.cumsum(np.bincount(owner))]
    controls = expit(model["controls"])
    cut, bridge = opacity_surgery(controls[:, :, 3])
    count = len(seed)
    delta = np.empty((count, stations, 3), "f4")
    fraction = np.empty(count, "f4")
    t = np.linspace(0, 1, stations)
    base = np.linspace(0, 1, seed.shape[1])
    knots = np.linspace(0, 1, controls.shape[1])
    for j in range(count):
        sl = slice(edges[j], edges[j + 1])
        p = q[sl]
        s = u[sl].copy()
        arc = model["arc"][sl]
        arc = arc / max(arc[-1], 1.0e-7)
        tip = s.searchsorted(1.0)
        if tip + 1 < len(s):
            s[tip:] = 1 + (arc[tip:] - arc[tip]) / max(arc[tip], 0.5)
        # The low-opacity tip itself is the end of the taper, not the last
        # high-opacity sample. A fully suppressed curve retains a fine stump.
        end = min(1.0, cut[j] + 0.5 / (len(knots) - 1)) if cut[j] < 1 else 1.0
        fraction[j] = np.interp(end, arc, s)
        across = np.interp(arc, knots, bridge[j]) > 0.5
        across[0] = across[-1] = False
        param = t * fraction[j]
        for axis in range(3):
            high = np.interp(param, s[~across], p[~across, axis])
            ref = np.interp(param, base, seed[j, :, axis])
            delta[j, :, axis] = high - ref
    return (
        delta,
        fraction,
        controls,
        {"low_tail": int((cut < 1).sum()), "bridged": int(bridge.any(1).sum())},
    )


def apply_fit(data, model, host, *, sharing=0.72, smoothing=1.15):
    """Update existing fibers, optionally sharing only local, compatible residuals.

    No additional strands are generated here. Preserve roots and physical
    radii bounds. Angular SH terms belong only to the splat appearance model.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    from .path_flux import arc, ease

    p = data["points"]
    active = model["ids"]
    if not np.array_equal(model["seed"][:, 0], p[active, 0]):
        raise ValueError("Direct graph and root binding disagree")
    s = p.shape[1]
    delta, fraction, controls, report = recover(model, s)
    # Match measured path signatures, so opposing locks sharing a follicle
    # neighbourhood cannot exchange their displacement.
    signature = p[:, np.linspace(0, s - 1, 6, dtype=int)].reshape(len(p), -1)
    distance, donor = cKDTree(signature[active]).query(signature, workers=6)
    w = sharing * np.exp(-0.5 * (distance / 18) ** 2)
    w[active] = 1.0
    donor[active] = np.arange(len(active))
    direct = np.zeros(len(p), bool)
    direct[active] = True
    proposal = np.empty_like(p)
    change = np.empty_like(data["radii"])
    t = np.linspace(0, 1, s)
    for rows in np.array_split(np.arange(len(p)), max(1, len(p) // 4096)):
        ix = donor[rows]
        source = p[rows]
        # Topology surgery belongs to the fitted fiber alone. Adjacent
        # qualified fibers receive the smooth component of its motion.
        end = np.where(direct[rows], fraction[ix], 1.0)
        u = end[:, None] * t
        raw = samples(source, u)
        residual = gaussian_filter1d(delta[ix], smoothing, axis=1)
        gated = w[rows, None] * ease(arc(source) / 6.0)
        gated *= np.where(direct[rows, None], 1.0, ease((1 - t) * 4))
        gated *= np.where((~direct[rows, None]) & (fraction[ix, None] < 0.85), 0.0, 1.0)
        proposal[rows] = raw + gated[..., None] * residual
        alpha = samples(controls[ix, :, 3:4], u)[..., 0]
        change[rows] = 1 - w[rows, None] * 0.84 * (1 - (alpha / 0.58).clip(0, 1) ** 0.5)
    proposal[:, 0] = p[:, 0]
    radii = data["radii"] * change
    allowed = ~host.bad(proposal, radii, data["host"])
    p[allowed] = proposal[allowed]
    data["radii"][allowed] = radii[allowed]
    # Use only relative diffuse colour. Neither camera-direction coefficients
    # nor the tone of the proxy should enter the physical hair shader.
    tone = controls[:, :, :3].mean(1)
    ratio = (tone / np.median(tone, axis=0).clip(0.01)).clip(0.5, 1.55)
    for key in ("colors", "root_colors", "tip_colors"):
        if key in data:
            data[key] *= 1 + 0.48 * w[:, None] * (ratio[donor] - 1.0)
    report.update(
        accepted=int(allowed.sum()),
        active_accepted=int(allowed[active].sum()),
        reverted=int((~allowed).sum()),
        trimmed=int((allowed[active] & (fraction < 1)).sum()),
        extended=int((allowed[active] & (fraction > 1)).sum()),
    )
    return report
