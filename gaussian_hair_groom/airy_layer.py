"""Loose hair around the outline, placed where the photographs show dark strands.

A matte turns thin hair in front of a bright backdrop into nothing, so every fit
against it combs the outline flat. The photographs still show those strands as a
darkening. This layer is built after the dense hair is settled and is judged only
against that darkening, outside the solid part of the matte:

- crescents: a few hairs of one lock that curl away together and meet in a point,
- sweeps: a few hairs of long, combed hair that leave a lock sideways, for example
  across the cheek and the ear,
- flyaways: single fine hairs that rise off the surface in one long arc.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter,
    minimum_filter,
)
from scipy.spatial import cKDTree

from .face_frame import beside_face, inside_outline, sharp_turn
from .optical_depth import ease, unit
from .rod_geometry import distances, respace, smooth, turns

CORE, CRESCENT, FLYAWAY, SWEEP = 0, 1, 2, 3
CELL = 4


def light(v):
    """Light behind display values in 0..1."""
    return np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92)


def skin_beside_hair(view, px):
    """Bare skin next to the hair, without the edges of face, ear and neck."""
    depth, matte = np.asarray(view["depth"]), np.asarray(view["matte"])
    solid = (depth < 1e5) & (matte < 0.5)
    if not solid.any() or not (matte > 0.5).any():
        return np.zeros(depth.shape, bool)
    near = np.where(depth < 1e5, depth, 1e4)
    fold = maximum_filter(near, 3) - minimum_filter(near, 3) > 6 / px
    fold &= distance_transform_edt(matte < 0.5) > 2 * px
    away = distance_transform_edt(~fold) if fold.any() else np.inf
    beside = distance_transform_edt(matte < 0.5)
    return solid & (away > 2 * px) & (beside < 10 * px)


def dark_strands(view, center, *, face=False):
    """Coverage by dark hair per cell, the part of a cell with open air, and scale."""
    import cv2
    import torch

    from . import eye_scores as eye

    rgb = np.asarray(view["rgb"], "f4") / 255
    z = (view["W"][:3, :3] @ center + view["W"][:3, 3])[2]
    px = float(view["K"][0, 0] / max(1.0, z))
    # Beside the skin a dark pixel may be a shadow. Only the backdrop is plain.
    air = distance_transform_edt(np.asarray(view["depth"]) > 1e5) > 1.5 * px
    alpha = eye.soft_alpha(torch.as_tensor(rgb)).numpy()
    # A single hair darkens a pixel by little more than the backdrop varies over the
    # frame. Compare it with the backdrop right beside it instead.
    lum = rgb @ np.array([0.299, 0.587, 0.114], "f4")
    hair = np.asarray(view["matte"]) > 0.9
    dark = np.median(lum[hair]) if hair.any() else 0.082
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(3 * px) + 1,) * 2)
    beside = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, disk)
    n = max(4, min(lum.shape) // 12)
    noise = 2.5 * np.median(beside[:n, :n] - lum[:n, :n]) + 1 / 255
    thin = (light(beside) - light(lum)) / (light(beside) - light(dark)).clip(0.05)
    thin = np.where(beside - lum > noise, thin, 0).clip(0, 1)
    alpha = np.maximum(alpha, thin)
    if face:
        # Wisps also sweep across the cheek and the ear. Skin is shaded, so only a
        # line much narrower than a shadow counts as hair there.
        skin = skin_beside_hair(view, px)
        disk = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * round(1.6 * px) + 1,) * 2
        )
        beside = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, disk)
        noise = 2.5 * np.median((beside - lum)[skin]) + 1 / 255 if skin.any() else 0
        line = (light(beside) - light(lum)) / (light(beside) - light(dark)).clip(0.05)
        line = np.where(beside - lum > noise, line, 0).clip(0, 1)
        alpha, air = np.where(skin, line, alpha), air | skin

    def pool(a):
        h, w = (n // CELL for n in a.shape)
        return a[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).mean((1, 3))

    return pool(alpha * air).astype("f4"), pool(air.astype("f4")).astype("f4"), px


def cast_shadow(points, radii, view, share, block=None):
    """Cells of one view that each hair darkens: rows, cells and optical depth.

    `block` is the distance to the skin per cell. Hair behind it is not seen.
    """
    p = points @ view["W"][:3, :3].T + view["W"][:3, 3]
    q = p @ view["K"].T
    uv = q[..., :2] / q[..., 2:].clip(1e-3)
    a, b = uv[:, :-1], uv[:, 1:]
    size = np.linalg.norm(b - a, axis=2)
    wide = (radii[:, 1:] + radii[:, :-1]) * view["K"][0, 0] / q[:, 1:, 2].clip(1e-3)
    x, y = np.moveaxis(0.5 * (a + b) / CELL, -1, 0)
    h, w = share.shape
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    x, y = (np.where(ok, v, 0).astype("i4") for v in (x, y))
    amount = np.where(ok, size * wide / CELL**2 * share[y, x], 0)
    if block is not None:
        amount = np.where(q[:, 1:, 2] > block[y, x] + 2, 0, amount)
    row, station = np.nonzero(amount)
    return row, (y * w + x)[row, station], amount[row, station]


def outside(points, center):
    """Direction away from the head, and level with the ground below its middle."""
    ray = points - center
    ray[..., 1] = np.minimum(ray[..., 1], 0)
    return unit(ray)


def hair_surface(points, center):
    """Distance from the center to the hair surface, by direction."""

    def key(p):
        ray = p - center
        r = np.linalg.norm(ray, axis=-1)
        d = ray / r[..., None].clip(1e-6)
        a = ((np.arctan2(d[..., 0], d[..., 2]) / np.pi + 1) * 24).astype(int) % 48
        b = ((d[..., 1].clip(-1, 1) + 1) * 14).astype(int).clip(0, 27)
        return b * 48 + a, r

    cell, r = key(points)
    cell, r = cell.ravel(), r.ravel()
    order = np.lexsort((r, cell))
    count = np.bincount(cell, minlength=48 * 28)
    top = (np.cumsum(count) - 1 - 0.04 * count).astype(int).clip(0)
    high = np.where(count > 0, r[order][top], np.inf)

    def measure(p):
        at, distance = key(p)
        return distance, high[at]

    return measure


def station_at(arc, value):
    return (arc < value[:, None]).sum(1).clip(1, arc.shape[1] - 2)


def frame_at(points, i, center):
    row = np.arange(len(points))
    t = unit(points[row, np.minimum(i + 2, points.shape[1] - 1)] - points[row, i - 1])
    o = outside(points[row, i].copy(), center)
    o = unit(o - (o * t).sum(1, keepdims=True) * t)
    return t, o, np.cross(t, o)


def bends(n, rng, curly):
    """Signed curvature along a crescent, positive away from the head, and length.

    Some rise off the surface and sweep back down in an open arc, some turn
    outward toward their tip like a C, and a few end in the opposite turn.
    """
    u = np.linspace(0, 1, 40)[None]
    kind = rng.choice(3, n, p=(0.3, 0.52, 0.18) if curly else (0.4, 0.42, 0.18))
    if curly:
        size = np.where(kind == 1, rng.uniform(22, 40, n), rng.uniform(28, 50, n))
        rise, steep = rng.uniform(8, 13, n), rng.uniform(0.4, 0.85, n)
        turn, tight = rng.uniform(11, 23, n), rng.uniform(1.0, 2.4, n)
        first, last = rng.uniform(13, 28, n), rng.uniform(4.2, 8.5, n)
    else:
        size = np.where(kind == 1, rng.uniform(35, 65, n), rng.uniform(50, 95, n))
        rise, steep = rng.uniform(16, 26, n), rng.uniform(0.25, 0.55, n)
        turn, tight = rng.uniform(40, 90, n), rng.uniform(1.0, 2.2, n)
        first, last = rng.uniform(60, 140, n), rng.uniform(20, 45, n)
    size, rise, steep, turn, tight, first, last, kind = (
        a[:, None] for a in (size, rise, steep, turn, tight, first, last, kind)
    )
    at = u * size
    lift = np.exp(-(((at - 0.5 * rise) / (0.42 * rise)) ** 2))
    lift *= steep / (0.42 * rise * np.sqrt(np.pi))
    fall = ease((at - 0.8 * rise) / 7) * (1 + (tight - 1) * u**2) / turn
    out = 1 / first + (1 / last - 1 / first) * u**1.5
    flip = 1 - 2.4 * ease((u - 0.55) / 0.2)
    k = np.where(kind == 0, lift - fall, np.where(kind == 1, out, lift - fall * flip))
    # An open curl. A closed one looks like a wire hoop.
    total = abs(k.cumsum(1)).max(1, keepdims=True) * size / 39
    k = k * np.minimum(1, 3.3 / total)
    return u, k, size[:, 0]


def crescents(points, members, start, center, rng, *, curly):
    """Curl one lock's outer hairs around a shared center line into a point."""
    n, m, k, _ = points.shape
    lead = points[:, 0]
    arc = np.c_[np.zeros(n), distances(lead).cumsum(1)]
    i = station_at(arc, start)
    t, o, s = frame_at(lead, i, center)
    lean = rng.uniform(-0.8, 0.8, n)[:, None]
    d = unit(np.cos(lean) * o + np.sin(lean) * s)
    u, bend, size = bends(n, rng, curly)
    step = size[:, None] / 39
    angle = np.c_[np.zeros(n), ((bend[:, 1:] + bend[:, :-1]) / 2 * step).cumsum(1)]
    c, h = np.cos(angle), np.sin(angle)
    twist = (rng.uniform(-0.3, 0.3, (n, 1)) * u * size[:, None])[..., None]
    way = c[..., None] * t[:, None] + h[..., None] * d[:, None]
    line = np.zeros((n, 40, 3))
    line[:, 1:] = (0.5 * (way[:, 1:] + way[:, :-1]) * step[..., None]).cumsum(1)
    line += twist * np.cross(t, d)[:, None] * u[..., None] ** 1.5
    root = lead[np.arange(n), i]
    side = np.cross(unit(way), np.cross(t, d)[:, None])
    girth = rng.uniform(0.6, 1.15, n)
    out = np.empty((n, m, k, 3), "f4")
    # Tips meet at slightly different lengths, which is what makes them pointed.
    for j in range(m):
        q = points[:, j]
        a = np.c_[np.zeros(n), distances(q).cumsum(1)]
        gap = np.linalg.norm(q - root[:, None], axis=2)
        gap[:, :3] = np.inf
        at = gap.argmin(1).clip(3, k - 2)
        off = q[np.arange(n), at] - root
        off *= np.minimum(1, 1.8 / np.linalg.norm(off, axis=1).clip(1e-6))[:, None]
        # Hairs of one curl lie loosely side by side and close toward the tip.
        spin, wide = rng.uniform(0, 2 * np.pi, n), np.sqrt(rng.random(n)) * girth
        disk = (wide * np.cos(spin))[:, None, None] * side
        disk = disk + (wide * np.sin(spin))[:, None, None] * np.cross(t, d)[:, None]
        # Broad where it leaves the hair, then narrower all the way to the point.
        close = (1 - u**1.25)[..., None]
        near = ease(u * size[:, None] / 9)[..., None]
        join = ((1 - near) * off[:, None] + near * disk) * close
        end = rng.uniform(0.8, 1.0, n)
        for r in range(n):
            body = q[r, : at[r] + 1]
            tail = root[r] + line[r] + join[r]
            lag = q[r, at[r]] - tail[0]
            tail = tail + lag * (1 - ease(u[0] * size[r] / 16))[:, None]
            tail = tail[1 : max(6, round(end[r] * 40))]
            out[r, j] = respace(np.vstack((body, tail))[None], k)[0]
    flat = out.reshape(n * m, k, 3).astype(float)
    a = np.c_[np.zeros(len(flat)), distances(flat).cumsum(1)]
    joint = np.exp(-(((a - np.repeat(start, m)[:, None]) / 7) ** 2))[..., None]
    flat += joint * (smooth(flat, 3.0) - flat)
    return flat.astype("f4"), members.ravel()


def sweeps(points, start, turn, center, rng):
    """Let a few hairs leave the edge of a lock sideways and sweep past it.

    Some return to the lock in one wide arc, like a wisp across the ear. Others do
    not follow the lock around its turn, `turn` mm along, but run on and curl.
    """
    n, m, k, _ = points.shape
    lead = points[:, 0]
    arc = np.c_[np.zeros(n), distances(lead).cumsum(1)]
    i = station_at(arc, start)
    _, o, s = frame_at(lead, i, center)
    # A loose lock hangs a little lower than the hair it belongs to.
    s *= np.where(s[:, 1:2] < 0, -1, 1)
    lean = rng.uniform(0.5, 1.4, n)[:, None]
    d = unit(np.cos(lean) * o + np.sin(lean) * s)
    high = np.exp(rng.normal(np.log(9), 0.4, n)).clip(5, 18)
    # Without a turn ahead there is nothing to run past.
    bridge = (rng.random(n) < 0.6) | ~(turn > start)
    size = np.where(bridge, rng.uniform(50, 120, n), (turn - start - 4).clip(6))
    size = np.minimum(size, arc[:, -1] - start)
    high = np.where(bridge, high, 0.5 * high)
    more = np.where(bridge, 0, rng.uniform(20, 48, n))
    tight = rng.uniform(16, 42, n)
    blur = np.clip(7 * (k - 1) / np.median(arc[:, -1]), 1, 9)
    calm = np.stack(
        [gaussian_filter1d(lead[..., c], blur, axis=1) for c in range(3)], 2
    )
    end = rng.uniform(0.82, 1.0, (n, m))
    out = np.empty(points.shape, "f4")
    for r in range(n):
        stop = max(i[r] + 4, int((arc[r] <= start[r] + size[r]).sum()))
        base = calm[r, i[r] : stop]
        if more[r] > 0:
            # Continue in the last direction and fall in a wide curl.
            t = unit(base[-1] - base[-4])
            v = np.array([0, 1.0, 0]) + 0.6 * d[r]
            v = unit(v - (v @ t) * t)
            a = np.arange(1.0, more[r], 1.5)[:, None] / tight[r]
            base = np.vstack(
                (base, base[-1] + tight[r] * (np.sin(a) * t + (1 - np.cos(a)) * v))
            )
        q = np.r_[0, np.linalg.norm(np.diff(base, axis=0), axis=1).cumsum()]
        u = (q / q[-1])[:, None]
        lift = np.sin(np.pi * u) ** 1.3 if bridge[r] else u**1.7
        line = base + high[r] * lift * d[r]
        for j in range(m):
            own = points[r, j]
            at = min(i[r], k - 2)
            off = own[at] - lead[r, at]
            off = off * min(1, 2.0 / max(np.linalg.norm(off), 1e-6))
            tail = line + off * (1 - u**1.2)
            tail = tail + (own[at] - tail[0]) * (1 - ease(q / 18))[:, None]
            tail = tail[1 : max(5, round(end[r, j] * len(tail)))]
            out[r, j] = respace(np.vstack((own[: at + 1], tail))[None], k)[0]
    flat = out.reshape(n * m, k, 3).astype(float)
    a = np.c_[np.zeros(len(flat)), distances(flat).cumsum(1)]
    joint = np.exp(-(((a - np.repeat(start, m)[:, None]) / 8) ** 2))[..., None]
    flat += joint * (smooth(flat, 3.0) - flat)
    return flat.astype("f4")


def flyaways(points, start, center, rng, below):
    """Let single hairs rise off the surface in one long and even arc.

    `below` is how deep each one lies under the hair surface where it leaves.
    """
    n, k, _ = points.shape
    arc = np.c_[np.zeros(n), distances(points).cumsum(1)]
    i = station_at(arc, start)
    _, o, s = frame_at(points, i, center)
    size = np.minimum(rng.uniform(40, 125, n), 0.95 * (arc[:, -1] - start))
    lean = rng.uniform(-0.9, 0.9, n)[:, None]
    d = unit(np.cos(lean) * o + np.sin(lean) * s)
    high = below + np.exp(rng.normal(np.log(12), 0.4, n)).clip(6, 21)
    u = ((arc - start[:, None]) / size[:, None]).clip(0, 1)
    # Most rise and sink back a little, early or late. Others keep leaving.
    peak = rng.uniform(0.35, 0.95, (n, 1))
    arch = np.where(
        u < peak, np.sin(np.pi / 2 * u / peak), 1 - 0.55 * ((u - peak) / 0.65) ** 2
    )
    free = u**1.6
    kind = (rng.random(n) < 0.6)[:, None]
    lift = high[:, None] * np.where(kind, arch * ease(u / (0.6 * peak)), free)
    # Follow the general course of the lock without its waves. A wider filter
    # would cut the corner over the crown and pull the hair into the head.
    blur = np.clip(8 * (k - 1) / np.median(arc[:, -1]), 1, 11)
    calm = np.stack(
        [gaussian_filter1d(points[..., c], blur, axis=1) for c in range(3)], 2
    )
    path = points + (ease(u / 0.3) * (u > 0))[..., None] * (calm - points)
    path = path + lift[..., None] * d[:, None]
    out = np.empty_like(points)
    for r in range(n):
        end = max(8, int((arc[r] <= start[r] + size[r]).sum()))
        out[r] = respace(smooth(path[r : r + 1, :end].astype(float), 2.0), k)[0]
    out[:, 0] = points[:, 0]
    return out.astype("f4")


class Outline:
    """Dark hair against the backdrop in the photographs and in the groom."""

    def __init__(self, photo, share, depth, block):
        self.photo, self.share, self.depth = photo, share, depth
        self.block = block
        # A loose hair is never in the same place in two frames of a turntable,
        # so compare amounts within a few millimetres.
        self.wide = [gaussian_filter(s, 1.5) + 0.05 for s in share]
        self.goal = [
            gaussian_filter(p, 1.5) / w for p, w in zip(photo, self.wide, strict=True)
        ]
        self.before = self.covered()

    def covered(self):
        """Share of every neighborhood that hair hides."""
        return [
            gaussian_filter(s * (1 - np.exp(-t)), 1.5) / w
            for s, t, w in zip(self.share, self.depth, self.wide, strict=True)
        ]

    def missing(self):
        return float(
            np.mean(
                [
                    np.maximum(g - c, 0)[s > 0.5].sum()
                    for g, c, s in zip(
                        self.goal, self.covered(), self.share, strict=True
                    )
                ]
            )
        )

    def worth(self):
        """Gain per optical depth. Hair in front of solid hair changes nothing.

        The eye sees the few hairs far out as much as the many beside the outline,
        so compare relative amounts. Every loose hair has to cross the outline to
        get out, so only what this layer added beyond the photograph counts
        against it, and not fully.
        """
        out = []
        for g, c, b, t in zip(
            self.goal, self.covered(), self.before, self.depth, strict=True
        ):
            lack = np.where(g > c, g - c, -0.25 * np.minimum(c - g, c - b))
            out.append((lack / (g + 0.03) * np.exp(-t)).ravel())
        return np.concatenate(out)

    def add(self, amount):
        at = 0
        for t in self.depth:
            t += amount[at : at + t.size].reshape(t.shape)
            at += t.size


def choose(shadows, outline, *, rounds, each, least, group=None):
    """Take the hairs whose shadows fit the missing darkness best, in rounds."""
    chosen, taken = [], np.zeros(shadows.shape[1], bool)
    size = np.asarray(shadows.sum(0)).ravel()
    if not (size > 0).any():
        return np.empty(0, int)
    fair = np.sqrt(size + 0.4 * np.median(size[size > 0]))
    for _ in range(rounds):
        gain = (shadows.T @ outline.worth()) / fair
        gain[taken | (size == 0)] = -np.inf
        order = np.argsort(-gain)[:each]
        order = order[np.isfinite(gain[order])]
        if len(chosen) >= least:
            order = order[gain[order] > 0]
        if not len(order):
            break
        if group is not None:
            order = order[np.unique(group[order], return_index=True)[1]]
            taken |= np.isin(group, group[order])
        taken[order] = True
        chosen.extend(order.tolist())
        outline.add(np.asarray(shadows[:, order].sum(1)).ravel())
    return np.asarray(chosen, int)


def look(points, radii, center, views, pool, *, face=False):
    """Compare every view with the dense hair. Stations are paired for speed."""
    seen = list(pool.map(lambda v: dark_strands(v, center, face=face), views))
    block = [None] * len(views)
    if face:
        # The far side of the hair shows through beside the face, not behind it.
        for i, view in enumerate(views):
            d = np.asarray(view["depth"], "f4")
            h, w = (n // CELL for n in d.shape)
            d = d[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL)
            block[i] = d.max((1, 3))

    def depth(view, share, block):
        total = np.zeros(share.size)
        for rows in np.array_split(np.arange(len(points)), 1 + len(points) // 12000):
            _, cell, amount = cast_shadow(
                points[rows, ::2], radii[rows, ::2], view, share, block
            )
            total += np.bincount(cell, amount, minlength=share.size)
        return total.reshape(share.shape)

    share = [s for _, s, _ in seen]
    tau = list(pool.map(depth, views, share, block))
    return Outline([d for d, _, _ in seen], share, tau, block)


def shadow_matrix(points, radii, owner, count, views, outline, pool):
    parts = list(
        pool.map(
            lambda a: cast_shadow(points, radii, *a),
            zip(views, outline.share, outline.block, strict=True),
        )
    )
    first = np.r_[0, np.cumsum([s.size for s in outline.share])]
    cell = np.concatenate([c + a for (_, c, _), a in zip(parts, first, strict=False)])
    column = np.concatenate([owner[r] for r, _, _ in parts])
    amount = np.concatenate([v for _, _, v in parts])
    return sparse.csc_matrix((amount, (cell, column)), (first[-1], count))


def lend(groom, host, rows, path, thick, kind, *, near=8.0, deep=10.0):
    """Place loose hairs, taken from below where they would thin the outline.

    A few hundred hairs form the outline of combed hair, and a wisp often belongs
    to one of their locks. Then a hidden hair rooted within `near` mm becomes the
    wisp, and the lock keeps its own. Returns the number of lent hairs.
    """
    points, radii, airy = groom["points"], groom["radii"], groom["airy"]
    center = np.asarray(host.center, float)
    # Every hair starts near the outline at the top, so look below the crown.
    below = points[..., 1] > center[1] - 0.2 * host.width
    margin = np.where(below, inside_outline(points, center), np.inf).min(1)
    spare = ~(groom["wisp"] | groom["fine"] | groom["extended"])
    spare &= (airy == 0) & (margin > deep)
    spare[rows] = False
    spare = np.flatnonzero(spare)
    edge = np.flatnonzero(margin[rows] < 0.8 * deep)
    take = rows.copy()
    if len(spare) > 200:
        root = points[:, 0].astype(float)
        tree, many = cKDTree(root[spare]), min(64, len(spare))
        free, tried = np.ones(len(spare), bool), np.zeros((len(rows), len(spare)), bool)
        for _ in range(6):
            if not len(edge):
                break
            # Everybody asks the nearest free hair, and each one goes to one wisp.
            gap, close = tree.query(root[rows[edge]], many)
            fit = (gap < near) & free[close] & ~tried[edge[:, None], close]
            some, first = np.flatnonzero(fit.any(1)), fit.argmax(1)
            wish, one = np.unique(close[some, first[some]], return_index=True)
            i = edge[some[one]]
            if not len(i):
                break
            tried[i, wish] = True
            q, r = path[i].astype(float), spare[wish]
            arc = np.c_[np.zeros(len(q)), distances(q).cumsum(1)]
            q += (root[r] - q[:, 0])[:, None] * (1 - ease(arc / 30))[..., None]
            q = q.astype("f4")
            good = turns(q).max(1) < 14.9
            good[good] = ~host.bad(q[good], thick[i[good]], groom["host"][r[good]])
            take[i[good]], path[i[good]] = r[good], q[good]
            free[wish[good]] = False
            edge = np.setdiff1d(edge, i[good])
    points[take], radii[take], airy[take] = path, thick, kind
    return int((take != rows).sum())


def add_airy_layer(
    groom,
    host,
    views,
    rng,
    *,
    curly,
    crescent_range=None,
    flyaway_range=(1500, 2500),
    sweep_range=(40, 100),
):
    """Turn a few dense fibers into crescents and flyaways. Counts stay the same.

    Marks them in `groom["airy"]`: 0 dense, 1 crescent, 2 flyaway, 3 sweep. The
    ranges are amounts for a groom of 94,000 hairs. Only combed hair gets sweeps.
    """
    points, radii = groom["points"], groom["radii"]
    n, k = points.shape[:2]
    groom["airy"] = np.zeros(n, "u1")
    if n < 4000 or not len(views):
        return {"crescents": 0, "flyaways": 0}
    scale = n / 94000
    crescent_range = crescent_range or ((60, 100) if curly else (24, 60))
    center = np.asarray(host.center, float)
    length = distances(points).sum(1)
    surface = hair_surface(points[:, ::4].astype(float), center)
    level = np.divide(*surface(points[:, ::4].astype(float)))
    arcs = np.linspace(0, 1, level.shape[1])[None] * length[:, None]
    # A loose hair leaves where its lock lies at the surface.
    ready = (level > 0.93) & (arcs > 22) & (arcs < 0.72 * length[:, None])
    dense = ~(groom["wisp"] | groom["fine"] | groom["extended"])
    able = np.flatnonzero(dense & ready.any(1) & (length > 60))
    if len(able) < 200:
        return {"crescents": 0, "flyaways": 0}
    pick = np.where(ready[able], rng.random((len(able), level.shape[1])), -1)
    start = np.zeros(n)
    start[able] = arcs[able, pick.argmax(1)]
    parent = groom["parent"]
    along = np.linspace(0, 1, k)
    fade = ease((along - 0.72) / 0.28)

    with ThreadPoolExecutor(4) as pool:
        outline = look(points, radii, center, views, pool, face=not curly)
        before = outline.missing()

        order = able[np.argsort(parent[able], kind="stable")]
        begin = np.flatnonzero(np.r_[True, np.diff(parent[order]) > 0])
        size = np.diff(np.r_[begin, len(order)])

        def draw(groups, many):
            return np.stack(
                [
                    rng.permutation(order[begin[g] : begin[g] + size[g]])[:many]
                    for g in groups
                ]
            )

        trials, count = [], 0
        for many in (15, 13, 10, 7) if crescent_range[1] else ():
            groups = np.flatnonzero(size >= many)
            if not len(groups):
                continue
            tries = rng.choice(groups, min(len(groups), 900))
            sets = draw(tries, many)
            path, rows = crescents(
                points[sets].astype(float),
                sets,
                start[sets[:, 0]],
                center,
                rng,
                curly=curly,
            )
            # Full width almost to the end, or the point fades instead of closing.
            thick = radii[rows, k // 3, None] * (1 - 0.7 * ease((along - 0.86) / 0.14))
            thick = thick.astype("f4")
            # Only these free curls may turn tighter than the hair below them.
            ok = turns(path).max(1) < (24.9 if curly else 14.9)
            rise = np.subtract(*surface(path)).max(1)
            ok &= (rise > 4) & (rise < (19 if curly else 15))
            # A curl that ends straight away from the head looks like a spike.
            tip = unit(path[:, -1] - path[:, -8])
            ok &= (tip * outside(path[:, -1].copy(), center)).sum(1) < 0.6
            ok[ok] &= ~host.bad(path[ok], thick[ok], groom["host"][rows[ok]])
            owner = np.repeat(np.arange(len(sets)), many)
            whole = np.bincount(owner[ok], minlength=len(sets)) >= max(6, many - 2)
            keep = ok & whole[owner]
            trials.append(
                (rows[keep], path[keep], thick[keep], owner[keep] + count, tries)
            )
            count += len(sets)
        picked, lent = np.empty(0, int), 0
        if trials:
            rows, path, thick, owner, tries = (
                np.concatenate(a) for a in zip(*trials, strict=True)
            )
            low, high = (round(a * scale) for a in crescent_range)
            matrix = shadow_matrix(path, thick, owner, count, views, outline, pool)
            # A lock gives its hairs to one curl only.
            picked = choose(
                matrix, outline, rounds=high, each=1, least=low, group=tries
            )
            use = np.isin(owner, picked)
            if curly:
                points[rows[use]], radii[rows[use]] = path[use], thick[use]
                groom["airy"][rows[use]] = CRESCENT
            else:
                lent += lend(groom, host, rows[use], path[use], thick[use], CRESCENT)

        swept = np.empty(0, int)
        if not curly:
            # Wisps leave the locks that frame the face, ahead of a turn if any.
            some = points[:, ::4].astype(float)
            near = beside_face(host, some) & (arcs > 30) & (arcs < 0.93 * arcs[:, -1:])
            corner, angle, _ = sharp_turn(some, arcs, near)
            corner = np.where(angle > 30, arcs[np.arange(n), corner], 0)[:, None]
            here = beside_face(host, some, above=0.35) & (level > 0.88) & (arcs > 30)
            here &= (corner > 0) | near
            here &= (corner == 0) | ((arcs > corner - 60) & (arcs < corner - 8))
            open_ = (groom["airy"][order] == 0) & here[order].any(1)
            trials, count = [], 0
            for many in (14, 11, 8, 6):
                enough = np.add.reduceat(open_.astype(int), begin) >= many
                groups = np.flatnonzero(enough & (size >= many))
                if len(groups) < 20:
                    continue
                tries = rng.choice(groups, 1600)
                sets = draw(tries, many)
                chance = rng.random((len(sets), level.shape[1]))
                chance = np.where(here[sets[:, 0]], chance, -1)
                at = chance.argmax(1)
                good = (chance.max(1) > 0) & (groom["airy"][sets] == 0).all(1)
                sets, tries, at = sets[good], tries[good], at[good]
                path = sweeps(
                    points[sets].astype(float),
                    arcs[sets[:, 0], at],
                    corner[sets[:, 0], 0],
                    center,
                    rng,
                )
                rows = sets.ravel()
                thick = radii[rows, k // 3, None] * (
                    1 - 0.75 * ease((along - 0.8) / 0.2)
                )
                thick = thick.astype("f4")
                ok = turns(path).max(1) < 14.9
                # Under the outer hair nobody would see them.
                rise = np.subtract(*surface(path)).max(1)
                ok &= (rise > 2) & (rise < 19)
                tip = unit(path[:, -1] - path[:, -8])
                ok &= (tip * outside(path[:, -1].copy(), center)).sum(1) < 0.5
                ok[ok] &= ~host.bad(path[ok], thick[ok], groom["host"][rows[ok]])
                owner = np.repeat(np.arange(len(sets)), many)
                whole = np.bincount(owner[ok], minlength=len(sets)) >= many - 2
                keep = ok & whole[owner]
                trials.append(
                    (rows[keep], path[keep], thick[keep], owner[keep] + count, tries)
                )
                count += len(sets)
            if count:
                rows, path, thick, owner, tries = (
                    np.concatenate(a) for a in zip(*trials, strict=True)
                )
                low, high = (round(a * scale) for a in sweep_range)
                matrix = shadow_matrix(path, thick, owner, count, views, outline, pool)
                swept = choose(
                    matrix, outline, rounds=high, each=1, least=low, group=tries
                )
                use = np.isin(owner, swept)
                lent += lend(groom, host, rows[use], path[use], thick[use], SWEEP)

        rows = able[groom["airy"][able] == 0]
        rows = rng.choice(rows, min(len(rows), 9000), replace=False)
        begin = np.minimum(start[rows], 0.6 * length[rows])
        # The highest ones over the crown leave right beside the follicle.
        early = rng.random(len(rows)) < 0.4
        begin[early] = rng.uniform(6, 30, early.sum())
        cell = np.rint(begin / length[rows] * (k - 1)).astype(int)
        r, high = surface(points[rows, cell].astype(float))
        path = flyaways(
            points[rows],
            begin,
            center,
            rng,
            np.where(high < 1e6, high - r, 0).clip(0, 9),
        )
        thick = rng.uniform(0.016, 0.022, (len(rows), 1)) * (1 - 0.7 * fade)
        thick = thick.astype("f4")
        rise = np.subtract(*surface(path)).max(1)
        ok = (turns(path).max(1) < 14.9) & (rise > 3) & (rise < 22)
        ok[ok] &= ~host.bad(path[ok], thick[ok], groom["host"][rows[ok]])
        rows, path, thick = rows[ok], path[ok], thick[ok]
        low, high = (round(a * scale) for a in flyaway_range)
        matrix = shadow_matrix(
            path, thick, np.arange(len(rows)), len(rows), views, outline, pool
        )
        single = choose(matrix, outline, rounds=40, each=max(1, high // 40), least=low)
        rows, path, thick = rows[single], path[single], thick[single]
        if curly:
            points[rows], radii[rows], groom["airy"][rows] = path, thick, FLYAWAY
        else:
            lent += lend(groom, host, rows, path, thick, FLYAWAY)
    moved = groom["airy"] > 0
    if "pigment_mm" in groom:
        # A shorter hair keeps the color it had at the same distance from its root.
        groom["pigment_mm"][moved] = np.maximum(
            groom["pigment_mm"][moved], length[moved]
        )
    return {
        "crescents": len(picked),
        "crescent_fibers": int((groom["airy"] == CRESCENT).sum()),
        "flyaways": len(single),
        "sweeps": len(swept),
        "sweep_fibers": int((groom["airy"] == SWEEP).sum()),
        "lent": lent,
        "missing_before": before,
        "missing_after": outline.missing(),
    }


FIELDS = ("points", "radii", "airy", "pigment_mm")


def save_airy(path, groom):
    """Store the replaced hairs, so that a resampled groom gets the same ones."""
    rows = np.flatnonzero(groom["airy"])
    np.savez(path, rows=rows, **{k: groom[k][rows] for k in FIELDS})


def restore_airy(path, groom):
    """Put stored loose hairs back into a groom drawn from the same model."""
    n = len(groom["points"])
    groom["airy"] = np.zeros(n, "u1")
    with np.load(path) as archive:
        rows = archive["rows"]
        keep = rows < n
        for k in FIELDS:
            groom[k][rows[keep]] = archive[k][keep]
