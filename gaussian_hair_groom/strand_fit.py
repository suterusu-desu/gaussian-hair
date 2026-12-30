"""Fit measured guides as free polylines, after the hair mode of Shramko et al.

Written from the equations in arXiv:2611.12716v2, supplement S6. Every vertex
moves except the follicle. The turning angle keeps strands smooth without
holding them to their starting shape, missing hair costs twice as much as
excess, stray vertices are pulled back to the hair from any distance, and the
head is solid. Segments divide where the images pull their ends apart. Tips
grow into photographed hair and retreat from clear background.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .flow import tangents
from .hair_splat import projected_nodes, rasterize
from .hair_volume import project, validate_views
from .raycast import EmbreeScene, TriangleMesh, cast
from .view_sampling import camera_shares, select_views


class Solid:
    """Signed distance to a closed host on a regular grid, positive outside.

    Below the last height `floor` the final cross-section continues, so a head
    cut at the neck still stands on one.
    """

    def __init__(
        self, vertices, triangles, probe, step, reach, floor=None, *, resolution=None
    ):
        self.floor = floor
        self.low = vertices.min(0) - reach
        if resolution is None:
            shape = (
                np.ceil((np.ptp(vertices, axis=0) + 2 * reach) / step).astype(int) + 1
            )
        else:
            if resolution < 8:
                raise ValueError("Insufficient SDF resolution")
            shape = np.full(3, resolution)
            step = (np.ptp(vertices, axis=0).max() + 2 * reach) / (resolution - 1)
            self.low = (
                vertices.min(0) + vertices.max(0) - step * (resolution - 1)
            ) * 0.5
        self.step = step
        # Construct the same regular lattice without three full index
        # volumes and a second, double precision XYZ grid.
        points = np.empty((*shape, 3), "f4")
        for i in range(3):
            line = self.low[i] + step * np.arange(shape[i])
            dims = [1, 1, 1]
            dims[i] = shape[i]
            points[..., i] = line.reshape(dims)
        points = points.reshape(-1, 3)
        scene = EmbreeScene()
        TriangleMesh(scene, vertices.astype("f4"), triangles.astype("i4"))
        face = np.cross(
            vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
            vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
        )
        # Leaving through a back face means the ray began inside. Three axes
        # vote, which tolerates a small opening in the host.
        votes = np.zeros(len(points), "u1")
        for i, axis in enumerate(np.eye(3, dtype="f4")):
            for start in range(0, len(points), 524288):
                sl = slice(start, start + 524288)
                rays = points[sl]
                hit = cast(scene, rays, np.broadcast_to(axis, rays.shape))[0]
                votes[sl] += (hit >= 0) & (face[hit, i] > 0)
        # Exact distances matter only near the surface.
        from scipy.ndimage import distance_transform_edt

        inside = (votes >= 2).reshape(shape)
        del scene, face, votes
        rough = distance_transform_edt(~inside) - distance_transform_edt(inside)
        distance = rough * step
        near = abs(rough) < 4
        near_points = points[near.ravel()]
        del points, rays
        ids = probe.query(vertices * 0.001, triangles, near_points[None] * 0.001)[0]
        from .strand_binding import triangle_feet

        exact = np.empty(len(ids))
        for start in range(0, len(ids), 65536):
            sl = slice(start, start + 65536)
            feet = triangle_feet(near_points[sl], vertices[triangles[ids[sl]]])[0]
            exact[sl] = np.linalg.norm(near_points[sl] - feet, axis=1)
        distance[near] = np.where(inside[near], -exact, exact)
        self.grid = distance.astype("f4")

    def to(self, device):
        self.field = torch.as_tensor(self.grid, device=device)[None, None]
        size = torch.tensor(self.grid.shape, device=device) - 1
        self.origin = torch.as_tensor(self.low, device=device, dtype=torch.float32)
        self.span = size * self.step
        return self

    def __call__(self, x):
        """Distance and outward direction at each point."""
        with torch.enable_grad():
            y = x.detach().clone().requires_grad_()
            z = (
                y
                if self.floor is None
                else torch.stack((y[:, 0], y[:, 1].clamp(max=self.floor), y[:, 2]), 1)
            )
            at = 2 * (z - self.origin) / self.span - 1
            # grid_sample orders coordinates from the last axis to the first.
            d = F.grid_sample(
                self.field,
                at.flip(1)[None, None, None],
                align_corners=True,
                padding_mode="border",
            ).flatten()
            (slope,) = torch.autograd.grad(d.sum(), y)
        return d.detach(), F.normalize(slope, dim=1)


@dataclass
class Strands:
    """Polylines of different lengths stored end to end."""

    x: torch.Tensor
    owner: torch.Tensor

    def __post_init__(self):
        same = self.owner[1:] == self.owner[:-1]
        self.edge = torch.nonzero(same).flatten()
        self.joint = torch.nonzero(same[1:] & same[:-1]).flatten() + 1
        self.root = torch.ones_like(self.owner, dtype=torch.bool)
        self.root[1:] = ~same
        self.tip = torch.ones_like(self.root)
        self.tip[:-1] = ~same


def turning(x, strands, unit):
    """Mean squared turning over a length `unit`, however finely it is divided."""
    j = strands.joint
    a, b = x[j] - x[j - 1], x[j + 1] - x[j]
    sine = torch.linalg.cross(a, b).square().sum(1).add(1e-12).sqrt()
    angle = torch.atan2(sine, (a * b).sum(1))
    span = 0.5 * (a.norm(dim=1) + b.norm(dim=1)).detach().clamp(min=0.05 * unit)
    return (angle.square() / span).sum() * unit**2 / span.sum()


def coverage(alpha, matte):
    """Missing hair costs twice as much as excess."""
    return (F.relu(matte - alpha) + 0.5 * F.relu(alpha - matte)).mean()


def direction(image, observed, weight):
    """Angle between rendered and photographed strands, free of coverage."""
    alpha = image[:, :, 0]
    axis = image[:, :, 2:]
    length = torch.linalg.vector_norm(axis, dim=-1)
    clear = (alpha > 0.02) & (length > 0.1 * alpha) & (weight > 0)
    if not clear.any():
        return alpha.sum() * 0
    a, b = axis[clear], observed[clear]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    # Half of the double angle, in radians.
    angle = 0.5 * torch.atan2(cross, (a * b).sum(1)).abs()
    return (angle * weight[clear]).sum() / weight.sum().clamp_min(1e-6)


def stray(x, view, size):
    """Mean distance in pixels from visible vertices back to the hair."""
    camera = x @ view["W"][:3, :3].T + view["W"][:3, 3]
    p = camera @ view["K"].T
    uv = p[:, :2] / p[:, 2:]
    at = (2 * uv / size - 1)[None, None]
    host = F.grid_sample(
        view["depth"][None, None], at, mode="nearest", align_corners=False
    ).flatten()
    away = F.grid_sample(
        view["away"][None, None], at, align_corners=False, padding_mode="border"
    ).flatten()
    seen = (camera[:, 2] < host) & (at[0, 0].abs() < 1).all(1)
    return (away * seen).sum() / len(x)


def observe(capture, scalp, i, size, device):
    """One training photograph at the working resolution."""
    W, K = capture.W[i], capture.K[i].copy()
    frame = capture.frames[i]
    h, w = frame.shape[:2]
    K[0] *= size / w
    K[1] *= size / h
    matte = capture.observation(i)[1].astype("f4")
    small = cv2.resize(matte, (size, size), interpolation=cv2.INTER_AREA)
    z = scalp.zbuffer(W, K, (size, size), small)
    gray = frame.astype("f4").mean(2).clip(0, capture.gray_scale) / capture.gray_scale
    axis, contrast = tangents(frame, matte)
    axis *= contrast[..., None]
    small = np.dstack(
        [
            cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)
            for a in (matte, matte * gray, axis, contrast)
        ]
    )
    hair = cv2.dilate((small[:, :, 0] > 0.05).astype("u1"), np.ones((3, 3), "u1"))
    away = cv2.distanceTransform(1 - hair, cv2.DIST_L2, 5)
    z = np.where(np.isfinite(z), z, 1e6)
    tensors = {
        "W": W,
        "K": K,
        "depth": z,
        "away": away,
        "matte": small[:, :, 0],
        "gray": small[:, :, 1],
        "axis": small[:, :, 2:4],
        "weight": small[:, :, 4],
    }
    return {
        k: torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)
        for k, a in tensors.items()
    }


def draw(x, width, gray, strands, view, size, kernel):
    W, K = view["W"], view["K"]
    camera = x @ W[:3, :3].T + W[:3, 3]
    uv, cov = projected_nodes(
        camera[:, None], K, (size, size), width[strands.owner], "gsplat"
    )
    uv, cov = uv[:, 0], cov[:, 0]
    a, b = strands.edge, strands.edge + 1
    return rasterize(
        (uv[a], uv[b]),
        (camera[a, 2], camera[b, 2]),
        0.5 * (cov[a] + cov[b]),
        torch.linalg.vector_norm(x[b] - x[a], dim=1),
        K,
        (size, size),
        width[strands.owner[a]],
        torch.full_like(uv[a, 0], 2.6),
        0.5 * (gray[a] + gray[b]),
        kernel,
        view["depth"] + 0.2,
        softening=0.25,
    )


def respace(points, spacing):
    from .hair_fit import resample

    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    return resample(points, max(5, 1 + int(np.ceil(length / spacing))))


class Hull:
    """Where the training photographs say a tip may or may not be."""

    def __init__(self, capture, scalp, volume, rows):
        self.views = []
        for i in rows:
            hair = cv2.dilate(
                capture.observation(i)[1].astype("f4"), np.ones((5, 5), "u1")
            )
            W, K = capture.W[i], capture.K[i]
            self.views.append((W, K, hair, scalp.zbuffer(W, K, hair.shape, hair)))
        self.volume = volume

    def outside(self, points):
        """Share of the cameras seeing each point that see no hair there."""
        against, seen = np.zeros((2, len(points)))
        for W, K, hair, depth in self.views:
            h, w = hair.shape
            uv, z = project(points, W, K)
            u, v = np.floor(uv).astype(int).T
            visible = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u, v = u.clip(0, w - 1), v.clip(0, h - 1)
            visible &= z < depth[v, u]
            seen += visible
            against += visible & (hair[v, u] < 0.05)
        return against / np.maximum(seen, 1)

    def hairy(self, points):
        v = self.volume
        return v.lookup(v.density, points) * v.lookup(v.support, points)


def topology(x, gray, pull, strands, hull, solid, limits):
    """Divide contested segments, then grow or shorten each tip by one step.

    Returns new vertex arrays and, for each new vertex, the one or two old ones
    it came from so the optimiser can keep its momentum.
    """
    finest, longest, stride = limits
    x, gray, pull = (a.detach().cpu().numpy() for a in (x, gray, pull))
    owner = strands.owner.cpu().numpy()
    a = strands.edge.cpu().numpy()
    b = a + 1
    v = x[b] - x[a]
    length = np.linalg.norm(v, axis=1)
    t = v / np.maximum(length, 1e-9)[:, None]
    ga, gb = (pull[k] - (pull[k] * t).sum(1, keepdims=True) * t for k in (a, b))
    na, nb = np.linalg.norm(ga, axis=1), np.linalg.norm(gb, axis=1)
    strong = np.minimum(na, nb)
    opposed = (ga * gb).sum(1) < -0.5 * na * nb
    ready = opposed & (length > 2 * finest)
    ready &= strong > np.median(strong)
    if ready.sum() > 0.15 * len(a):
        ready &= (
            strong
            >= np.partition(strong[ready], -int(0.15 * len(a)))[-int(0.15 * len(a))]
        )
    divide = np.zeros(len(x), bool)
    divide[a[ready]] = True
    tips = np.flatnonzero(strands.tip.cpu().numpy())
    first = np.flatnonzero(strands.root.cpu().numpy())
    arc = np.zeros(len(x))
    arc[b] = length
    total = np.add.reduceat(arc, first)
    end = x[tips] - x[tips - 1]
    end /= np.linalg.norm(end, axis=1, keepdims=True).clip(1e-9)
    ahead = x[tips] + stride * end
    clear = hull.outside(x[tips]) > 0.25
    room = (hull.outside(ahead) < 0.1) & (hull.hairy(ahead) > 0.02)
    room &= (total < longest) & ~clear
    room &= (
        solid(torch.as_tensor(ahead, device=solid.field.device).float())[0]
        .cpu()
        .numpy()
        > 0
    )
    count = tips - first + 1
    drop = clear & (count > 5)
    rows = np.arange(len(x))
    keep = np.ones(len(x), bool)
    keep[tips[drop]] = False
    # Lay out kept vertices, midpoints after their segment and grown tips last.
    order = np.r_[rows[keep], rows[divide & keep] + 0.5, tips[room] + 0.75]
    points = np.concatenate(
        [
            x[keep],
            0.5 * (x[divide & keep] + x[np.flatnonzero(divide & keep) + 1]),
            ahead[room],
        ]
    )
    left = np.r_[rows[keep], rows[divide & keep], tips[room]]
    right = np.r_[rows[keep], rows[divide & keep] + 1, tips[room]]
    valid = np.r_[
        np.ones(keep.sum(), bool),
        keep[np.minimum(rows[divide & keep] + 1, len(x) - 1)],
        np.ones(room.sum(), bool),
    ]
    order, points, left, right = (q[valid] for q in (order, points, left, right))
    rank = np.argsort(order, kind="stable")
    report = {
        "divided": int(valid[keep.sum() : len(valid) - room.sum()].sum()),
        "grown": int(room.sum()),
        "shortened": int(drop.sum()),
    }
    left, right = left[rank], right[rank]
    return (
        points[rank],
        0.5 * (gray[left] + gray[right]),
        owner[left],
        (left, right),
        report,
    )


def prepare_guides(curves, scale):
    """Remove resampling noise before the free-vertex solve and its collision projection."""
    from .finish_fields import turn_allowance
    from .precision_refine import elastic, sheet_comb

    p = np.asarray(curves, float)
    if p.shape[1] < 4:
        return p.copy()
    fair = elastic(p, 0.12)
    combed = sheet_comb(fair, cell_mm=3.5 * scale, strength=0.14)
    d = combed - p
    d[:, :2] = d[:, -1:] = 0
    valid = (np.linalg.norm(np.diff(p, axis=1), axis=-1) > 1e-8).all(1)
    if valid.any():
        cap = turn_allowance(p[valid])
        d[valid] *= np.minimum(
            1.0, cap / np.maximum(np.linalg.norm(d[valid], axis=-1), 1e-8)
        )[..., None]
    d[~valid] = 0
    return p + d


def fit(capture, scalp, probe, initial, out, device, train, hold, steps, options=None):
    """Optimise measured guides against the training photographs."""
    started = time.monotonic()
    validate_views(len(capture.frames), train, hold)
    scale = scalp.config.scale
    o = {
        "size": 256,
        "fine": 448,
        "views": 96,
        "spacing_mm": 11.0 * scale,
        "finest_mm": 2.5 * scale,
        "rate_mm": 0.30 * scale,
        "clear_mm": 1.4 * scale,
        "event": max(25, steps // 12),
        "coverage": 10.0,
        "photo": 0.8,
        # One guide stands for about a hundred hairs, so its bends cost more
        # than those of a single published strand.
        "direction": 2.5,
        "turn": 0.1,
        "stray": 10.0,
        "kernel": "beta",
    } | dict(options or {})
    if not (32 <= o["size"] <= o["fine"] <= 2048 and o["spacing_mm"] > 0):
        raise ValueError("Invalid strand fit options")
    skip = set(o.pop("skip", []))
    usable = [i for i in train if i not in skip]
    rows = select_views(capture, usable, o["views"])
    shares = dict(zip(rows, camera_shares(capture, rows), strict=True))

    def prepare(ids, size):
        with ThreadPoolExecutor(8) as pool:
            return dict(
                zip(
                    ids,
                    pool.map(lambda i: observe(capture, scalp, i, size, device), ids),
                    strict=True,
                )
            )

    coarse = prepare(rows + hold, o["size"])
    detail = prepare(rows, o["fine"])
    v = scalp.v
    solid = Solid(
        v,
        scalp.t,
        probe,
        1.6 * scale,
        8 * scale,
        float(v[:, 1].max() - 4 * scale),
    ).to(device)
    hull_rows = (
        select_views(capture, rows, 32)
        if getattr(capture, "view_plan", None) is not None
        else rows[:: max(1, len(rows) // 32)]
    )
    hull = Hull(capture, scalp, scalp.volume, hull_rows)
    lines = [
        respace(p, o["spacing_mm"]) for p in prepare_guides(initial["curves"], scale)
    ]
    make = lambda a, kind=torch.float32: torch.as_tensor(a, device=device, dtype=kind)
    strands = Strands(
        make(np.concatenate(lines)),
        make(np.repeat(np.arange(len(lines)), [len(p) for p in lines]), torch.long),
    )
    longest = float(
        np.quantile(
            [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in lines], 0.98
        )
    )
    base = make(initial["width"]) * 1.35
    x = strands.x.clone().requires_grad_()
    gray = make(initial["gray"])[strands.owner].clone().requires_grad_()
    size = torch.zeros(len(lines), device=device, requires_grad=True)
    solver = torch.optim.Adam(
        [{"params": [x]}, {"params": [gray]}, {"params": [size]}], eps=1e-15
    )
    pull = torch.zeros_like(x)
    rng = np.random.default_rng(6081)
    queue, logs = [], []

    def margin():
        # Clearance opens gradually from the follicle.
        step = torch.zeros(len(x), device=device)
        step[strands.edge + 1] = (x[strands.edge + 1] - x[strands.edge]).norm(dim=1)
        arc = step.detach().cumsum(0)
        arc = arc - arc[strands.root][strands.owner]
        return (0.3 * arc).clamp(max=o["clear_mm"])

    def width():
        return base * size.clamp(-0.5, 0.35).exp()

    def project_out():
        with torch.no_grad():
            need = margin()
            for _ in range(4):
                d, n = solid(x)
                short = (need - d).clamp(min=0, max=1.5 * scale)
                short[strands.root] = 0
                if short.max() < 0.02 * scale:
                    break
                x.add_(n * short[:, None])

    def score(i, view, resolution):
        image = draw(x, width(), gray, strands, view, resolution, o["kernel"])
        weight = view["weight"] * view["matte"]
        return image, torch.stack(
            [
                coverage(image[:, :, 0], view["matte"]),
                (image[:, :, 1] - view["gray"]).abs().mean(),
                direction(image, view["axis"], weight),
            ]
        )

    def record(step):
        with torch.no_grad():
            values = []
            for i in hold:
                image, value = score(i, coarse[i], o["size"])
                values.append(value.cpu().numpy())
                panel = torch.cat((coarse[i]["gray"], image[:, :, 1]), 1).cpu().numpy()
                cv2.imwrite(
                    str(out / f"check-{step}-{i}.png"),
                    np.uint8(np.clip(panel * 360, 0, 255)),
                )
        mean = np.mean(values, 0)
        logs.append(
            {
                "step": step,
                "holdout": [*mean[:2].tolist(), float(np.degrees(mean[2]))],
                "vertices": len(x),
                "elapsed": round(time.monotonic() - started, 1),
            }
        )
        print(logs[-1], flush=True)
        store(out / f"fit-{step}.npz")

    def store(path):
        from .hair_fit import resample

        p = x.detach().cpu().numpy().astype(float)
        cut = np.flatnonzero(strands.root.cpu().numpy())[1:]
        pieces = np.split(p, cut)
        tone = [g.mean() for g in np.split(gray.detach().cpu().numpy(), cut)]
        length = max(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in pieces)
        count = int(np.clip(1 + np.ceil(length / (4.5 * scale)), 52, 180))
        np.savez(
            path,
            curves=np.stack([resample(q, count) for q in pieces]).astype("f4"),
            host=initial["host"],
            width=width().detach().cpu().numpy(),
            gray=np.asarray(tone, "f4"),
        )

    project_out()
    record(0)
    for step in range(steps):
        part = step / steps
        rate = o["rate_mm"] * 0.04**part
        for group, lr in zip(solver.param_groups, (rate, 0.012, 0.01), strict=True):
            group["lr"] = lr
        if not queue:
            queue = rng.permutation(rows).tolist()
        i = queue.pop()
        resolution, views = (o["size"], coarse) if part < 0.35 else (o["fine"], detail)
        solver.zero_grad()
        _, value = score(i, views[i], resolution)
        # Resolution must not change the balance, so distances use coarse pixels.
        away = stray(x, views[i], resolution) * o["size"] / resolution
        image_error = (
            o["coverage"] * value[0] + o["photo"] * value[1] + o["stray"] * away
        )
        error = (
            shares[i] * (image_error + o["direction"] * value[2])
            + o["turn"] * turning(x, strands, o["spacing_mm"])
            + 0.002 * size.square().mean()
        )
        if not torch.isfinite(error):
            raise ValueError("Non-finite strand fit")
        error.backward()
        with torch.no_grad():
            x.grad[strands.root] = 0
            pull.lerp_(x.grad, 0.05)
            # Never push a strand further into the head.
            d, n = solid(x)
            inward = (x.grad * n).sum(1, keepdim=True).clamp(min=0)
            close = (d < margin() + 0.3 * scale)[:, None]
            x.grad -= n * inward * close
        solver.step()
        project_out()
        if step and step % o["event"] == 0 and part < 0.8:
            points, tone, owner, (left, right), report = topology(
                x,
                gray,
                pull,
                strands,
                hull,
                solid,
                (o["finest_mm"], longest, 8 * scale),
            )
            left, right = make(left, torch.long), make(right, torch.long)
            memory = [
                {
                    k: s if s.ndim == 0 else 0.5 * (s[left] + s[right])
                    for k, s in solver.state[p].items()
                }
                for p in (x, gray)
            ] + [solver.state[size]]
            pull = 0.5 * (pull[left] + pull[right])
            strands = Strands(make(points), make(owner, torch.long))
            x = strands.x.clone().requires_grad_()
            gray = make(tone).requires_grad_()
            solver = torch.optim.Adam(
                [{"params": [x]}, {"params": [gray]}, {"params": [size]}], eps=1e-15
            )
            for p, state in zip((x, gray, size), memory, strict=True):
                solver.state[p] = state
            project_out()
            print(step, report, "vertices", len(x), flush=True)
        if step + 1 == steps // 2:
            record(steps // 2)
    record(steps)
    (out / "fit.json").write_text(
        json.dumps(
            {
                "train": train,
                "hold": hold,
                "views": rows,
                "columns": ["coverage", "gray_l1", "direction_degrees"],
                "history": logs,
                "device": str(device),
                "options": o,
            },
            indent=2,
        )
    )


def routed_backward(foreground, alpha, proxy, mask):
    """Composite normally, routing appearance derivatives by observed ownership."""

    def route(x, w):
        return x.detach() + (x - x.detach()) * w[..., None]

    return route(foreground, mask) + (1 - route(alpha[..., None], mask)) * route(
        proxy, 1 - mask
    )


def photometric(prediction, reference):
    """RGB L1 and local D-SSIM in unit-range image coordinates."""

    def pack(a):
        return a.movedim(-1, 0)[None]

    x, y = pack(prediction), pack(reference)
    m, n, xx, yy, xy = F.avg_pool2d(
        torch.cat([x, y, x * x, y * y, x * y], 1), 7, 1, 3, count_include_pad=False
    ).chunk(5, 1)
    luminance = (2 * m * n + 0.01**2) / (m.square() + n.square() + 0.01**2)
    structure = (2 * (xy - m * n) + 0.03**2) / (xx + yy - m * m - n * n + 0.03**2)
    return 0.8 * (x - y).abs().mean() + 0.1 * (1 - (luminance * structure).mean())


def scale_turn(x, strands, width):
    """Angle change per unit length. Ignore joints unresolved at fiber scale."""
    j = strands.joint
    a, b = x[j] - x[j - 1], x[j + 1] - x[j]
    s, t = a.norm(dim=1), b.norm(dim=1)
    span = ((s + t) * 0.5).detach().clamp_min(1.0e-5)
    angle = torch.atan2(torch.linalg.cross(a, b).norm(dim=1), (a * b).sum(1))
    keep = (s >= 2 * width) & (t >= 2 * width)
    return (angle.square() * keep / span).sum() / (span * keep).sum().clamp_min(1.0e-5)


def angular_loss(image, observed, weight):
    """Opacity normalized axial alignment, weighted by multiband evidence."""
    alpha = image[..., 0]
    axis = image[..., -2:] / alpha[..., None].clamp_min(1.0e-6)
    good = (axis.norm(dim=2) > 0.1) & (alpha > 0.1)
    a, b = axis.unbind(-1)
    c, d = observed.unbind(-1)
    angle = torch.atan2(
        torch.where(good, a * d - b * c, 0.0),
        torch.where(good, a * c + b * d, 1.0) + 1.0e-8,
    )
    return 0.5 * (angle.abs() * weight).sum() / weight.sum().clamp_min(1.0e-6)


def opacity_surgery(values, threshold=0.1):
    """Return retained arc fractions and interior gaps to reconnect.

    Only a contiguous low-opacity terminal run can shorten a rooted strand.
    An interior dip gets bridged by the two supported endpoints.
    """
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected two or more control values per fiber")
    k = values.shape[1]
    idx = np.arange(k)
    live = values >= threshold
    last = np.where(live, idx, 0).max(1)
    count = np.maximum(last, 1)
    gaps = (~live) & (idx > 0) & (idx < last[:, None])
    return count / (k - 1), gaps
