"""Let small locks curl away from the head where the photographs show it.

Fitted guides follow the surface of the hair, so nothing ever leaves it. In
the photographs small locks hook outward all around the outline. Propose many
hooks for every small lock and keep those that explain hair seen against the
backdrop which the render does not cover yet. A hook that would cross plain
backdrop in the other pictures is rejected, as in carving a visual hull.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .optical_depth import ease, unit
from .rod_geometry import distances


def rotate(v, axis, angle):
    """Rotate vectors about unit axes by angles in radians."""
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    along = (v * axis).sum(-1, keepdims=True)
    return v * c + np.cross(axis, v) * s + axis * along * (1 - c)


def hook(path, start, radius, axis, *, onset=10.0):
    """Bend paths progressively about an axis from an arc length on.

    Segment lengths stay as they are and the lock keeps its own waves.
    """
    step = np.diff(path, axis=1)
    size = np.linalg.norm(step, axis=2)
    arc = np.c_[np.zeros(len(path)), size.cumsum(1)]
    middle = 0.5 * (arc[:, 1:] + arc[:, :-1])
    bend = ease((middle - start[:, None]) / onset) / radius[:, None]
    turn = (bend * size).cumsum(1)
    wide = np.broadcast_to(axis[:, None], step.shape)
    out = np.concatenate((path[:, :1], rotate(step, wide, turn)), 1)
    return out.cumsum(1)


@dataclass
class Proposals:
    """Hooked versions of every lock: locks x choices x stations.

    `start` is the arc length where a hook begins and `arc` that of every
    station.
    """

    points: np.ndarray
    start: np.ndarray
    arc: np.ndarray


def shorten(path, share):
    """Paths cut to a share of their length, on as many stations as before."""
    k = path.shape[1]
    at = np.linspace(0, 1, k) * share[:, None] * (k - 1)
    i = at.astype(int).clip(max=k - 2)
    row = np.arange(len(path))[:, None]
    return path[row, i] + (at - i)[..., None] * (path[row, i + 1] - path[row, i])


def propose(path, center, rng, wavelength, *, choices=44):
    """Random outward hooks, about as wide as the waves of the hair itself.

    Fitted guides often run on below a curl that ends higher up, in a shorter
    layer. Half of the proposals therefore belong to a lock trimmed by up to
    about half a wave, but never by more than half its length.
    """
    n, k = path.shape[:2]
    wave = float(np.median(wavelength))
    most = np.minimum(0.5, 0.6 * wave / distances(path).sum(1))[:, None]
    share = 1 - rng.uniform(0, 1, (n, choices)) * most
    share = np.where(rng.random((n, choices)) < 0.5, share, 1.0)
    path = shorten(np.repeat(path, choices, 0), share.reshape(-1))
    arc = np.c_[np.zeros(len(path)), distances(path).cumsum(1)]
    arc = arc.reshape(n, choices, k)
    path = path.reshape(n, choices, k, 3)
    length = arc[..., -1]
    natural = wave / (2 * np.pi)
    radius = natural * np.exp(rng.uniform(np.log(0.65), np.log(1.5), (n, choices)))
    # From a slight flick to a little more than half a turn.
    tail = radius * rng.uniform(1.0, 3.6, (n, choices)) + 5
    start = length - np.minimum(tail, 0.6 * length)
    at = (start[..., None] > arc).sum(2).clip(1, k - 2)
    row, pick = np.arange(n)[:, None], np.arange(choices)[None]
    along = unit(path[row, pick, at + 1] - path[row, pick, at - 1])
    ray = path[row, pick, at] - center
    # Below the widest part of the head, away means sideways, not down.
    ray[..., 1] = ray[..., 1].clip(max=0)
    out = unit(ray - (ray * along).sum(-1, keepdims=True) * along)
    out = rotate(out, along, rng.normal(0, 0.9, (n, choices)))
    axis = np.cross(along, out)
    points = hook(
        path.reshape(-1, k, 3),
        start.reshape(-1),
        radius.reshape(-1),
        axis.reshape(-1, 3),
    ).reshape(n, choices, k, 3)
    return Proposals(points.astype("f"), start.astype("f"), arc.astype("f"))


def grow(image, radius):
    """Largest value within a pixel radius."""
    size = 2 * max(1, round(radius)) + 1
    return F.max_pool2d(image[None, None], size, 1, size // 2)[0, 0]


def pursue(
    found,
    cameras,
    seen,
    covered,
    sky,
    scale,
    *,
    width=1.7,
    slack=1.6,
    cost=2.4,
    support=0.015,
    most=0.4,
    rounds=24,
    strands=None,
    front=None,
    aim=8.0,
):
    """Choose hooks greedily, each one explaining hair that none explained yet.

    `cameras` holds (W, K) of every view. `seen` is the opacity of hair in the
    photograph, `covered` the opacity of the render and `sky` the backdrop not
    hidden by the head. `scale` is pixels per mm. Returns the chosen proposal
    of every lock or -1.

    The outline alone says nothing about pictures that see a hook against other
    hair. There, `strands` holds the photographed double-angle direction, as long
    as it is clear, and `front` the depth of the fitted hair. A hook in front of
    that hair must follow its strands.
    """
    device = seen[0].device
    n, choices, k = found.points.shape[:3]
    at = np.linspace(0, k - 1, min(k, 56)).round().astype(int)
    p = torch.as_tensor(found.points[:, :, at], device=device).reshape(-1, 3)
    free = (found.arc[..., at] > found.start[..., None] + 5).reshape(-1)
    pace = np.gradient(found.arc[..., at], axis=2)
    pace = torch.as_tensor(pace.reshape(-1) * free, dtype=torch.float32, device=device)
    where, allowed, kept = [], [], []
    across = torch.zeros(len(p), device=device)
    tangent = np.gradient(found.points[:, :, at], axis=2).reshape(-1, 3)
    tangent = torch.as_tensor(tangent, dtype=torch.float32, device=device)
    for view, ((W, K), photo, own, back, px) in enumerate(
        zip(cameras, seen, covered, sky, scale, strict=True)
    ):
        h, w = photo.shape
        c = p @ W[:3, :3].T + W[:3, 3]
        uv = (c @ K.T)[:, :2] / c[:, 2:].clamp_min(1e-3)
        x, y = uv.round().long().unbind(1)
        ok = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (c[:, 2] > 1e-3)
        flat = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
        # 32 bits, since this holds every station of every proposal and view.
        where.append(torch.where(ok, flat, -1).int())
        if strands is not None:
            d = tangent @ W[:3, :3].T
            slope = d[:, :2] * c[:, 2:] - c[:, :2] * d[:, 2:]
            double = torch.stack(
                (
                    slope[:, 0].square() - slope[:, 1].square(),
                    2 * slope[:, 0] * slope[:, 1],
                )
            )
            size = double.square().sum(0).add(1e-12).sqrt()
            goal = strands[view].flatten(1)[:, flat]
            clear = goal.square().sum(0).add(1e-8).sqrt()
            miss = 0.5 * (1 - (double * goal).sum(0) / (size * clear))
            # Within about 20 degrees a lock belongs to its surroundings.
            open_ = ok & (c[:, 2] < front[view].flatten()[flat] + 3)
            across += (miss - 0.12).clamp_min(0) * clear * open_
        # Pictures drift by about a millimetre, so a near miss is no miss.
        near = grow(photo, slack * px)
        allowed.append(cost * (0.35 - near).clamp_min(0) / 0.35 * back)
        kept.append([(photo * back), own.clone()])
    chosen = np.full(n, -1)
    limit = max(1, round(most * n))
    batch = max(1, limit // rounds)
    total = torch.zeros(len(p), device=device)
    for _ in range(4 * rounds):
        torch.mul(across, -aim, out=total)
        for index, bad, (photo, own) in zip(where, allowed, kept, strict=True):
            value = (photo - own).clamp_min(0) - bad
            found_here = value.flatten()[index.clamp_min(0)]
            total += torch.where(index >= 0, found_here, 0.0)
        score = (total * pace).view(n * choices, -1).sum(1)
        # Mean evidence per view and mm. One picture alone is never enough.
        length = pace.view(n * choices, -1).sum(1).clamp_min(8)
        rate = (score / length / len(seen)).view(n, choices).cpu().numpy()
        score = score.view(n, choices).cpu().numpy()
        rate[chosen >= 0] = -np.inf
        best = np.where(rate > support, score, -np.inf).argmax(1)
        value = np.where(rate > support, score, -np.inf)[np.arange(n), best]
        order = np.argsort(-value)[: min(batch, limit - int((chosen >= 0).sum()))]
        order = order[np.isfinite(value[order])]
        if not len(order):
            break
        chosen[order] = best[order]
        rows = torch.as_tensor(order * choices + best[order], device=device)
        for index, (photo, own), px in zip(where, kept, scale, strict=True):
            spot = index.view(n * choices, -1)[rows].flatten()
            spot = spot[(spot >= 0) & (pace.view(n * choices, -1)[rows].flatten() > 0)]
            mark = torch.zeros(photo.numel(), device=device)
            mark[spot] = 1.0
            own.copy_(torch.maximum(own, grow(mark.view_as(photo), width * px)))
    return chosen


def displacements(path, found, chosen):
    """Motion of every small lock and how far each station belongs to a hook."""
    n, k = path.shape[:2]
    move = np.zeros((n, k, 3), "f")
    part = np.zeros((n, k), "f")
    rows = np.flatnonzero(chosen >= 0)
    move[rows] = found.points[rows, chosen[rows]] - path[rows]
    start = found.start[rows, chosen[rows]]
    part[rows] = ease((found.arc[rows, chosen[rows]] - start[:, None] + 4) / 22)
    return move, part
