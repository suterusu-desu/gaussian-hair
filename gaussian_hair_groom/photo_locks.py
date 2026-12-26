"""Trace single locks in the photographs and lift them into space.

A direction field averaged over many views and over a grid keeps the broad flow
of a hairstyle and loses the curls that differ from lock to lock. Each photograph
still shows them. Every trace follows the strands of one photograph and lies on
the surface that all photographs agreed on. Hairs that reach the surface then
grow along the traces.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from .face_frame import displace
from .optical_depth import ease, unit
from .rod_geometry import distances
from .view_sampling import representative_indices


@dataclass
class Field:
    """Strand direction of one photograph, its clarity and its fine contrast."""

    axis: np.ndarray
    clear: np.ndarray
    detail: np.ndarray
    matte: np.ndarray


def strand_field(view, *, fine=1.0, even=3.4, broad=7.0):
    matte = view["matte"].astype("f4")
    luma = np.log(20 + view["rgb"].astype("f4") @ np.float32([0.2126, 0.7152, 0.0722]))

    def blur(image, size):
        return cv2.GaussianBlur(image, (0, 0), size)

    base = blur(luma * matte, broad) / (blur(matte, broad) + 1e-3)
    detail = (luma - base) * matte
    smooth = blur(detail, fine)
    x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    a, b, c = (blur(v, even) for v in (x * x, x * y, y * y))
    angle = 0.5 * np.arctan2(2 * b, a - c) + np.pi / 2
    clear = np.hypot(a - c, 2 * b) / (a + c + 2e-4)
    size = np.sqrt(blur(detail**2, broad)) + 0.01
    return Field(
        np.stack((np.cos(angle), np.sin(angle)), 2), clear, smooth / size, matte
    )


def trace(field, *, shortest=28, longest=140, apart=4):
    """Streamlines through clear strands, clearest first, `apart` pixels from others."""
    axis, clear, matte = field.axis, field.clear, field.matte
    high, wide = matte.shape
    taken = np.zeros(matte.shape, "u1")
    ys, xs = np.nonzero((matte > 0.9) & (clear > 0.45))
    found = []
    for k in np.argsort(-clear[ys, xs]):
        if taken[ys[k], xs[k]]:
            continue
        halves = []
        for sign in (1.0, -1.0):
            x, y = xs[k] + 0.5, ys[k] + 0.5
            dx, dy = sign * axis[ys[k], xs[k]]
            half = []
            for _ in range(longest):
                i, j = int(y), int(x)
                if not (0 <= i < high and 0 <= j < wide):
                    break
                if matte[i, j] < 0.6 or clear[i, j] < 0.22:
                    break
                ax, ay = axis[i, j]
                dot = ax * dx + ay * dy
                if abs(dot) < 0.75:
                    break
                turn = 0.5 if dot > 0 else -0.5
                dx, dy = 0.5 * dx + turn * ax, 0.5 * dy + turn * ay
                size = (dx * dx + dy * dy) ** 0.5
                dx, dy = dx / size, dy / size
                half.append((x, y))
                x, y = x + dx, y + dy
            halves.append(half)
        path = halves[1][::-1] + halves[0][1:]
        for x, y in path[::2]:
            cv2.circle(taken, (int(x), int(y)), apart, 1, -1)
        if len(path) >= shortest:
            found.append(np.array(path))
    return found


def resample(path, count):
    arc = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, c) for c in path.T], 1)


def project(points, view):
    q = points @ view["W"][:3, :3].T.astype(float) + view["W"][:3, 3]
    q = q @ view["K"].T.astype(float)
    return q[..., :2] / q[..., 2:], q[..., 2]


def front_hair(points, view):
    """Depth and direction in space of the foremost hair in every pixel."""
    high, wide = view["matte"].shape
    middle = 0.5 * (points[:, 1:] + points[:, :-1])
    uv, z = project(middle.reshape(-1, 3), view)
    x, y = uv.astype(int).T
    ok = np.flatnonzero((x >= 0) & (y >= 0) & (x < wide) & (y < high) & (z > 0))
    ok = ok[z[ok] < view["depth"][y[ok], x[ok]] + 2]
    ok = ok[np.argsort(-z[ok], kind="stable")]
    depth = np.full((high, wide), np.nan, "f4")
    along = np.zeros((high, wide, 3), "f4")
    row = ok // middle.shape[1], ok % middle.shape[1]
    depth[y[ok], x[ok]] = z[ok]
    along[y[ok], x[ok]] = points[row[0], row[1] + 1] - points[row[0], row[1]]
    seen = np.isfinite(depth)

    def fill(image, size):
        weight = cv2.GaussianBlur(seen.astype("f4"), (0, 0), size)
        clean = np.where(seen if image.ndim == 2 else seen[..., None], image, 0)
        clean = cv2.GaussianBlur(clean.astype("f4"), (0, 0), size)
        scale = weight.clip(1e-6)
        return clean / (scale if image.ndim == 2 else scale[..., None]), weight

    even, weight = fill(depth, 2.5)
    even[weight < 0.05] = np.nan
    return even, fill(along, 2.5)[0]


def read(image, uv):
    return map_coordinates(
        image, [uv[..., 1] - 0.5, uv[..., 0] - 0.5], order=1, mode="constant"
    )


def spread_views(views, center, count):
    """Views from directions as different as possible, the clearest of them first."""
    way = np.array([unit(-v["W"][:3, :3].T @ v["W"][:3, 3] - center) for v in views])
    picked = [int(way[:, 2].argmin())]
    near = way @ way[picked[0]]
    while len(picked) < min(count, len(views)):
        picked.append(int(near.argmin()))
        near = np.maximum(near, way @ way[picked[-1]])
    return picked


def lay(view, points, center, *, spacing=1.0, facing=0.55, longest=80.0):
    """Traces of one photograph on the visible hair, directed from root to tip.

    Returns a list of (points in space, score, facing).
    """
    field = strand_field(view)
    depth, along = front_hair(points, view)
    W, K = view["W"].astype(float), view["K"].astype(float)
    eye = -W[:3, :3].T @ W[:3, 3]
    px = K[0, 0] / np.linalg.norm(eye - center)
    found = []
    for path in trace(field, shortest=round(14 * px), longest=round(longest * px)):
        path = gaussian_filter1d(path, 1.6, axis=0, mode="nearest")
        z = read(np.nan_to_num(depth), path)
        ok = np.isfinite(read(depth, path)) & (z > 0)
        # The longest part that lies on hair and does not jump to another layer.
        ok[1:] &= abs(np.diff(z)) < 1.2 / px * 2.5
        edge = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
        if not len(edge):
            continue
        k = np.diff(edge.reshape(-1, 2), axis=1)[:, 0].argmax()
        a, b = edge[2 * k : 2 * k + 2]
        if b - a < 14 * px:
            continue
        path, z = path[a:b], gaussian_filter1d(z[a:b], 3 * px, mode="nearest")
        ray = np.c_[path, np.ones(len(path))] @ np.linalg.inv(K).T
        q = (ray * z[:, None] - W[:3, 3]) @ W[:3, :3]
        see = (unit(q - center) * unit(eye - q)).sum(1)
        keep = np.flatnonzero(see > facing)
        if len(keep) < 12 * px:
            continue
        i, j = path[keep, 1].astype(int), path[keep, 0].astype(int)
        q = q[keep[0] : keep[-1] + 1]
        flow = along[path[keep, 1].astype(int), path[keep, 0].astype(int)]
        step = np.gradient(q, axis=0)[keep - keep[0]]
        if (flow * step).sum() < 0:
            q = q[::-1]
        length = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        turn = np.diff(np.unwrap(np.arctan2(*np.gradient(path, axis=0).T)))
        if abs(turn.sum()) > np.radians(230):
            continue
        q = resample(q, max(6, round(length / spacing) + 1))
        see = float(see[keep].mean())
        clear = float(field.clear[i, j].mean())
        found.append((q, length * clear * see**3, see))
    return found


@dataclass
class Traces:
    """Chosen locks as one list of points, about a millimetre apart."""

    points: np.ndarray
    tangent: np.ndarray
    owner: np.ndarray
    along: np.ndarray
    left: np.ndarray

    def __len__(self):
        return int(self.owner[-1]) + 1 if len(self.owner) else 0


def similar(features, count, rng, *, rounds=12):
    """Lloyd clustering in float32. Returns a label for every row."""
    x = features.astype("f4")
    middle = x[rng.choice(len(x), count, replace=False)]
    size = (x**2).sum(1)
    for _ in range(rounds):
        label = np.empty(len(x), int)
        for part in np.array_split(np.arange(len(x)), 1 + len(x) // 8192):
            far = (middle**2).sum(1)[None] - 2 * x[part] @ middle.T + size[part, None]
            label[part] = far.argmin(1)
        many = np.bincount(label, minlength=count)
        total = np.zeros_like(middle)
        np.add.at(total, label, x)
        full = many > 0
        middle[full] = total[full] / many[full, None]
        middle[~full] = x[rng.choice(len(x), int((~full).sum()))]
    return label


def course(points):
    """Where every hair runs, as one row. The root counts more than the tip."""
    k = points.shape[1]
    spots = points[
        :, np.round(np.float64([0, 0.2, 0.45, 0.7, 1]) * (k - 1)).astype(int)
    ]
    spots = spots * np.float64([1.2, 1, 0.8, 0.7, 0.6])[None, :, None]
    return spots.reshape(len(points), -1)


def choose(found, *, apart=2.2):
    """Best traces first. A later one may cover at most a third of taken ground."""
    kept, tree, cloud = [], None, []
    order = np.argsort([-score for _, score, _ in found])
    for part in np.array_split(order, max(1, len(order) // 24)):
        block = []
        for k in part:
            q = found[k][0]
            near = np.zeros(len(q), bool)
            if tree is not None:
                near = tree.query(q, distance_upper_bound=apart)[0] < apart
            for other in block:
                near |= cKDTree(other).query(q, distance_upper_bound=apart)[0] < apart
            if near.mean() < 0.34:
                kept.append(k)
                block.append(q)
        cloud += block
        if block:
            tree = cKDTree(np.concatenate(cloud))
    paths = [found[k][0] for k in kept]
    many = np.array([len(q) for q in paths])
    along = [np.r_[0, distances(q[None])[0].cumsum()] for q in paths]
    return Traces(
        np.concatenate(paths),
        np.concatenate([unit(np.gradient(q, axis=0)) for q in paths]),
        np.repeat(np.arange(len(paths)), many),
        np.concatenate(along),
        np.concatenate([a[-1] - a for a in along]),
    )


def spill(points, views, *, margin=1.2):
    """Share of every hair that photographs show as bare skin or backdrop."""
    n, k, _ = points.shape
    worst = np.zeros((len(views), n), "f4")
    for m, view in enumerate(views):
        uv, z = project(points.reshape(-1, 3).astype(float), view)
        high, wide = view["matte"].shape
        px = float(view["K"][0, 0]) / float(np.median(z))
        size = 2 * round(margin * px) + 1
        hair = cv2.dilate((view["matte"] > 0.25).astype("u1"), np.ones((size, size)))
        i = uv[:, 1].astype(int).clip(0, high - 1)
        j = uv[:, 0].astype(int).clip(0, wide - 1)
        out = (hair[i, j] == 0) & (z < view["depth"][i, j] + 1)
        worst[m] = out.reshape(n, k).mean(1)
    # One photograph alone may be out of step with the others.
    return np.sort(worst, axis=0)[-3]


def lead(
    paths,
    center,
    traces,
    rng,
    *,
    reach=5.0,
    wide_reach=9.0,
    deep=6.0,
    gather=0.8,
    pull=9.0,
    start=9.0,
    bend=8.0,
    even=1.0,
):
    """Lead every path that comes to the surface along the traces it meets.

    A path joins a trace that runs its way and leaves at the end, where the next
    trace may take over. Between traces it runs with the locks around it.
    Returning to its fitted course would make it cross them. It nears a trace
    within about `pull` mm and turns by at most `bend` degrees per station. Large
    waves need more room for both.
    """
    p = paths.astype(float)
    n, k, _ = p.shape
    seg = np.diff(p, axis=1)
    size = np.linalg.norm(seg, axis=2)
    arc = np.c_[np.zeros(n), size.cumsum(1)]
    count = len(traces)
    # Some locks lie above others.
    lift = rng.normal(-0.6, 1.2, count).clip(-3, 2)
    radial = unit(traces.points - center)
    radius = np.linalg.norm(traces.points - center, axis=1)
    tree = cKDTree(traces.points)
    member, place, since = np.full(n, -1), np.zeros(n), np.zeros(n)
    row = np.arange(n)
    x, d = p[:, 0].copy(), unit(seg[:, 0])
    out, held = p.copy(), np.zeros((n, k))
    for s in range(1, k):
        ds = size[:, s - 1]
        far, at = tree.query(x, 12, distance_upper_bound=wide_reach + deep, workers=-1)
        ok = np.isfinite(far)
        at = np.where(ok, at, 0)
        gap = traces.points[at] - x[:, None]
        up = radial[at]
        under = (gap * up).sum(2)
        side = np.sqrt(((gap - under[..., None] * up) ** 2).sum(2))
        same = (traces.tangent[at] * d[:, None]).sum(2)
        agree = ease((same - 0.35) / 0.35) * ok
        soft = np.exp(-((side / (0.5 * wide_reach)) ** 2)) * agree
        total = soft.sum(1)
        near = (soft * ease((deep - under) / 3.5)).sum(1) / total.clip(1e-6)
        ready = ease((arc[:, s] - start) / 14)
        near *= ease(total / 0.4) * ready
        # Direction of the locks around, and depth kept below them.
        crowd = unit((soft[..., None] * traces.tangent[at]).sum(1))
        r = unit(x - center)
        crowd -= (crowd * r).sum(1, keepdims=True) * r
        level = (soft * (radius[at] + lift[traces.owner[at]])).sum(1) / total.clip(1e-6)
        rise = (level - 0.8 - np.linalg.norm(x - center, axis=1)).clip(-4, 4)
        crowd = unit(crowd + (rise / pull)[:, None] * r)
        fitted = unit(seg[:, s - 1])
        base = unit((1 - near)[:, None] * fitted + near[:, None] * crowd)
        worth = np.exp(-((side / reach) ** 2)) * agree
        worth *= ease((deep - under) / 3.5) * ease((traces.left[at] + 1) / 6)
        worth *= np.where(traces.owner[at] == member[:, None], 3.0, 1.0)
        best = worth.argmax(1)
        g = worth[row, best].clip(0, 1) * ready
        i = at[row, best]
        o = traces.owner[i]
        t, r = traces.tangent[i], radial[i]
        b = unit(np.cross(t, r))
        # A path keeps its place across the lock, and the lock narrows.
        fresh = (o != member) & (g > 0.15)
        place = np.where(fresh, ((x - traces.points[i]) * b).sum(1), place)
        place = place.clip(-4.5, 4.5)
        since = np.where(fresh, 0, since + ds)
        member = np.where(g > 0.15, o, -1)
        across = place * (1 - (1 - gather) * ease(since / 18))
        aim = traces.points[i] + lift[o, None] * r - x + across[:, None] * b
        aim -= (aim * t).sum(1, keepdims=True) * t
        go = unit(t + aim.clip(-5, 5) / pull)
        new = unit((1 - g)[:, None] * base + g[:, None] * go)
        # A bend stays within what the hair can take.
        turn = np.arccos((new * d).sum(1).clip(-1, 1))
        most = np.radians(bend)
        f = np.where(turn > most, most / turn.clip(1e-6), 1.0)
        d = unit((1 - f)[:, None] * d + f[:, None] * new)
        x = x + ds[:, None] * d
        out[:, s] = x
        held[:, s] = g
    shift = gaussian_filter1d(out - p, even, axis=1, mode="nearest")
    return p + shift - shift[:, :1], held


def frames(paths, center):
    """Tangent, outward and sideways direction, carried along without spin."""
    t = unit(np.gradient(paths, axis=1))
    r = unit(paths - center)
    r = gaussian_filter1d(unit(r - (r * t).sum(2, keepdims=True) * t), 2.0, axis=1)
    r = unit(r - (r * t).sum(2, keepdims=True) * t)
    return t, r, np.cross(t, r)


def station(values, at):
    """Rows of `values` read at fractional stations."""
    i = at.astype(int).clip(0, values.shape[1] - 2)
    f = (at - i)[..., None]
    row = np.arange(len(values))[:, None]
    return values[row, i] * (1 - f) + values[row, i + 1] * f


def middles(points, lock):
    """The hair of every lock that runs closest to all others, and lock sizes."""
    rows = np.flatnonzero(lock >= 0)
    k = points.shape[1]
    spots = points[rows][:, np.linspace(0, k - 1, 5).round().astype(int)]
    spots = spots.reshape(len(rows), -1).astype(float)
    many = np.bincount(lock[rows], minlength=lock.max() + 1)
    mean = np.zeros((len(many), spots.shape[1]))
    np.add.at(mean, lock[rows], spots)
    off = ((spots - (mean / many[:, None].clip(1))[lock[rows]]) ** 2).sum(1)
    order = np.lexsort((off, lock[rows]))
    first = np.r_[0, many.cumsum()[:-1]].clip(max=len(rows) - 1)
    return rows[order[first]], many


def carry(points, old, new, center, along=None, *, tip=1.0):
    """Shift that moves hairs with a path, as one bundle.

    Every hair keeps its place in the cross-section, which turns with the path and
    narrows to the share `tip` as `along` goes from 0 to 1. Moved one by one, the
    hairs of a lock would fan out and its end would fray.
    """
    n, k, _ = points.shape
    size = distances(old).sum(1)
    arc = np.c_[np.zeros(n), distances(points).cumsum(1)]
    t, r, b = frames(old, center)
    ahead = ((points[:, 0] - old[:, 0]) * t[:, 0]).sum(1).clip(-6, 6)
    at = ((arc + ahead[:, None]) / size[:, None] * (k - 1)).clip(0, k - 1)
    gap = points - station(old, at)
    t1, r1, b1 = frames(new, center)
    goal, narrow = station(new, at), 1.0
    if along is not None:
        along = station(along[..., None], at)[..., 0]
        narrow = 1 - (1 - tip) * ease(along)
    for x, y, scale in ((r, r1, narrow), (b, b1, narrow), (t, t1, 1.0)):
        part = (gap * station(x, at)).sum(2) * scale
        goal = goal + part[..., None] * station(y, at)
    shift = goal - points
    return shift if along is None else np.where(along[..., None] > 0, shift, 0)


class Envelope:
    """Outer limit of the hair around the head and down its sides.

    Distances start at the center above it and at the vertical axis below it. The
    limit is where about `skip` hair segments of every `cell` mm patch lie further
    out, so single hairs do not count.
    """

    def __init__(self, points, center, *, radius=100.0, cell=4.0, skip=12):
        self.center, self.radius, self.cell = center, radius, cell
        place, far, _ = self.unroll(points.reshape(-1, 3))
        grid = np.floor(place / cell).astype(int)
        grid -= grid.min(0)
        grid = np.ravel_multi_index(grid.T, grid.max(0) + 1)
        _, at, count = np.unique(grid, return_inverse=True, return_counts=True)
        last = np.cumsum(count) - 1
        high = far[np.lexsort((far, at))][last - np.minimum(skip, count // 4)]
        place = np.column_stack([np.bincount(at, x) / count for x in place.T])
        self.place, self.high = place[count > 3], high[count > 3]
        self.tree = cKDTree(self.place)

    def unroll(self, p):
        """Place on the head and its sides, distance from there and way outward."""
        ray = np.asarray(p, float) - self.center
        drop = ray[..., 1].clip(0, None)
        ray[..., 1] -= drop
        far = np.linalg.norm(ray, axis=-1)
        way = ray / far[..., None].clip(1e-6)
        place = self.radius * way
        place[..., 1] += drop
        return place, far, way

    def spread(self, place, value, reach, count):
        """Values of the patches at other places, smooth over `reach` mm."""
        off, near = self.tree.query(place, count, workers=-1)
        share = np.exp(-0.5 * (off / reach) ** 2) + 1e-9
        return (share * value[near]).sum(-1) / share.sum(-1)

    def limit(self, place):
        return self.spread(place, self.high, self.cell, 6)


def beside_part(host, p):
    """How freely hair may follow the outline, from 0 at the part to 1 further out.

    Lifted or lowered alone, one bank of the part would leave a notch in the crown.
    """
    return ease((abs(host.side(p)) - 12) / 25)


def hold_inside(goal, label, before, *, margin=0.0, free=1.0):
    """Move every lock inward by what it lies beyond the outline at each station.

    Its outermost hairs may pass the outline by `margin` mm. `free` is the share of
    the way that every point may move.
    """
    place, far, way = before.unroll(goal)
    beyond = (far - before.limit(place) - margin).clip(0) * free
    excess = np.zeros((label.max() + 1, goal.shape[1]))
    np.maximum.at(excess, label, beyond)
    excess = gaussian_filter1d(excess, 2.0, axis=1, mode="nearest")
    return goal - excess[label][..., None] * way


def restore_outline(groom, host, rows, before, *, reach=10.0, most=4.0, times=3):
    """Bring the outline back to where it was before hairs gathered into locks.

    Gaps between slim locks thin the edge out and wide waves push it outward. Hair
    near the surface follows the difference, smooth over `reach` mm.
    """
    points, center = groom["points"], before.center
    k = points.shape[1]
    some = np.unique(np.r_[np.arange(0, k, 4), k - 1])
    error = []
    for turn in range(times + 1):
        p = points[rows].astype(float)
        now = Envelope(p, center)
        gap = (before.limit(now.place) - now.high).clip(-most, most)
        error.append(float(abs(gap).mean()))
        if turn == times:
            break
        q = p[:, some]
        place, far, way = now.unroll(q)
        size = now.spread(place, gap, reach, 16)
        size *= ease((far - now.limit(place) + 12) / 8)
        arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)][:, some]
        size *= ease((arc - 20) / 30) * beside_part(host, q)
        size = gaussian_filter1d(size, 1.0, axis=1, mode="nearest")
        shift = interp1d(some, size[..., None] * way, axis=1)(np.arange(k))
        r = np.flatnonzero(abs(size).max(1) > 0.1)
        displace(groom, host, rows[r], shift[r])
    return [error[0], error[-1]]


def bundle_along(
    groom,
    host,
    traces,
    views,
    rng,
    *,
    hairs=36,
    width=1.25,
    flat=0.45,
    onset=5.0,
    reach=24.0,
    under=0.28,
    sink=2.0,
    contain=None,
    **kw,
):
    """Make tapered locks and lead one hair of each along the photographed ones.

    Hairs that travel together attract each other, so a patch of roots narrows to
    a lock and gaps open between locks. One hair of every patch becomes the
    middle of its lock. A mean of the patch would lose the curls. All its hairs
    keep their roots, first millimetres and length. The share `under` stays on its
    fitted course, `sink` mm lower, so that a gap between locks shows hair and
    not skin. With `contain`, locks stay within that many mm of the outline the
    hair had before.
    """
    points, center = groom["points"], np.asarray(host.center, float)
    rows = np.flatnonzero(~groom["fine"])
    p = points[rows].astype(float)
    n, k, _ = p.shape
    size = np.linalg.norm(np.diff(p, axis=1), axis=2)
    arc = np.c_[np.zeros(n), size.cumsum(1)]
    spots = course(p)
    label = similar(spots, round(n / hairs), rng)
    used, label, many = np.unique(label, return_inverse=True, return_counts=True)
    mean = np.zeros((len(used), spots.shape[1]))
    np.add.at(mean, label, spots)
    off = ((spots - (mean / many[:, None])[label]) ** 2).sum(1)
    # Longer hairs reach the tip of the lock.
    off -= 0.5 * (arc[:, -1] - arc[:, -1].mean()) * arc[:, -1].std() * 0.05
    order = np.lexsort((off, label))
    middle = order[np.r_[0, many.cumsum()[:-1]]]
    guide, held = lead(p[middle], center, traces, rng, **kw)
    lost = spill(guide, views) > np.maximum(0.05, spill(p[middle], views) + 0.02)
    guide[lost] = p[middle][lost]
    t, r, b = frames(guide, center)
    g_arc = np.c_[
        np.zeros(len(guide)), np.linalg.norm(np.diff(guide, axis=1), axis=2).cumsum(1)
    ]
    # A root further along the lock starts further along the guide.
    ahead = ((p[:, 0] - guide[label, 0]) * t[label, 0]).sum(1).clip(-6, 6)
    whole = g_arc[label, -1]
    long = np.minimum(arc[:, -1], (whole - ahead) * rng.uniform(0.9, 1.0, n))
    at = arc * (long / arc[:, -1])[:, None] + ahead[:, None]
    at = at.clip(0) / whole[:, None] * (k - 1)
    path = station(guide[label], at)
    side = station(b[label], at)
    out = station(r[label], at)
    # Its place in the lock is the place it had beside the middle.
    here = np.argmin(abs(arc - 14), axis=1)
    apart = p[np.arange(n), here] - path[np.arange(n), here]
    spot = np.stack([(apart * v[np.arange(n), here]).sum(1) for v in (side, out)], 1)
    total = np.zeros((len(used), 2))
    np.add.at(total, label, spot**2)
    spot /= np.sqrt(total / many[:, None])[label].clip(0.05)
    spot = spot.clip(-2.2, 2.2)
    wide = width * np.exp(rng.normal(0, 0.4, len(used)))[label]
    wide *= (many / hairs).clip(0.3, 2)[label] ** 0.5
    wide[rng.random(n) < 0.04] *= 2.0
    share = arc / arc[:, -1:]
    end = rng.uniform(0.25, 0.7, len(used))[label, None]
    shape = 1.25 - 0.25 * ease(arc / 40) - (1 - end) * ease((share - 0.55) / 0.45)
    spin = rng.normal(0, 0.35, len(used))[label, None] * share
    c, s = np.cos(spin), np.sin(spin)
    u = (spot[:, :1] * c - spot[:, 1:] * s) * wide[:, None] * shape
    v = (spot[:, :1] * s + spot[:, 1:] * c) * wide[:, None] * shape * flat
    goal = path + u[..., None] * side + v[..., None] * out
    if contain is not None:
        before = Envelope(p, center)
        free = beside_part(host, p)
        goal = hold_inside(goal, label, before, margin=contain, free=free)
    shift = (goal - p) * ease((arc - onset) / reach)[..., None]
    low = rng.random(n) < under
    down = sink * ease((arc[low] - onset + 1) / (reach * 2 / 3))
    down *= rng.uniform(0.5, 1.3, int(low.sum()))[:, None]
    shift[low] = -down[..., None] * unit(p[low] - center)
    label[low] = -1
    shift -= shift[:, :1]
    moved = displace(groom, host, rows, shift)
    edge = [] if contain is None else restore_outline(groom, host, rows, before)
    done = np.linalg.norm(points[rows] - p, axis=2).max(1)
    locks = np.full(len(points), -1)
    locks[rows] = label
    return {
        "traces": len(traces),
        "locks": len(used),
        "back": int(lost.sum()),
        "hairs": len(rows),
        "moved": int(moved),
        "held": float(held.mean()),
        "moved_mm": np.percentile(done, [50, 95]).tolist(),
        "outline_mm": edge,
    }, locks


def stray(groom, host, rng, *, amount=0.15, wave=26.0, start=6.0, reach=22.0):
    """Let every hair stray a little from the course of its lock.

    Hairs of a lock that run perfectly parallel reflect like one plastic ribbon.
    In real hair neighbors cross at a few degrees. Two smooth waves of its own,
    about `amount` mm high and `wave` mm long, bring that back.
    """
    rows = np.flatnonzero(~groom["fine"])
    p = groom["points"][rows].astype(float)
    n = len(p)
    arc = np.c_[np.zeros(n), distances(p).cumsum(1)]
    _, out, side = frames(p, np.asarray(host.center, float))
    high = amount * rng.lognormal(-0.12, 0.5, n) / 1.13
    shift = 0
    for way, share in ((side, 1.0), (out, 0.6)):
        for part in (1.0, 1.9):
            long = wave / part * rng.uniform(0.75, 1.3, n)
            phase = 2 * np.pi * (arc / long[:, None] + rng.random(n)[:, None])
            size = (share * high / part)[:, None] * np.sin(phase)
            shift = shift + size[..., None] * way
    shift = shift * ease((arc - start) / reach)[..., None]
    return int(displace(groom, host, rows, shift))


def lobe_without(roughness, spread):
    """Cuticle roughness once `spread` degrees of its lobe are in the geometry.

    Strands that miss the curl of their lock scatter light around its direction,
    and the material had to stand in for that. Variances of the lobes subtract.
    The result stays within what clean hair shows.
    """
    grid = np.linspace(0.05, 1, 512)
    wide = 0.726 * grid + 0.812 * grid**2 + 3.7 * grid**20
    now = np.interp(roughness, grid, wide)
    left = np.sqrt((now**2 - np.radians(spread) ** 2).clip(1e-4))
    return np.maximum(np.interp(left, wide, grid), np.minimum(roughness, 0.3))


def follow_photographs(groom, host, views, rng, *, count=36, checks=30, **options):
    """Trace the locks of `count` photographs and lead the hair along them.

    Returns a report and the lock of every hair, -1 for hair that covers the skin
    below the locks.
    """
    center = np.asarray(host.center, float)
    points = groom["points"]
    picked = [views[i] for i in spread_views(views, center, count)]
    # Long hair has long waves. A trace should show more than one turn.
    longest = max(80.0, 0.5 * float(np.median(distances(points[::8]).sum(1))))
    with ThreadPoolExecutor(4) as pool:
        found = pool.map(
            lambda view: lay(view, points[::2], center, longest=longest), picked
        )
        found = [trace for traces in found for trace in traces]
    if not found:
        none = {"traces": 0, "locks": 0, "spread_deg": 0.0}
        return none, np.full(len(points), -1)
    traces = choose(found)
    spread = off_course(points[::2], traces)
    some = representative_indices(views, checks)
    seen = [views[i] for i in some]
    stats, locks = bundle_along(groom, host, traces, seen, rng, **options)
    return {**stats, "spread_deg": spread}, locks


def off_course(points, traces, *, near=2.5):
    """Median angle in degrees between fitted hair and the traces beside it."""
    middle = 0.5 * (points[:, 1:] + points[:, :-1])[:, ::4].reshape(-1, 3)
    way = unit(np.diff(points, axis=1)[:, ::4].reshape(-1, 3).astype(float))
    far, i = cKDTree(middle).query(traces.points, 12, distance_upper_bound=near)
    ok = np.isfinite(far)
    way = np.r_[way, np.zeros((1, 3))][np.where(ok, i, len(way))]
    dot = abs((way * traces.tangent[:, None]).sum(2)).clip(0, 1)[ok]
    return float(np.degrees(np.arccos(np.median(dot)))) if len(dot) else 0.0
