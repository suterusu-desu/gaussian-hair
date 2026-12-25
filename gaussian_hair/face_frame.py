"""Last corrections to long combed hair: at the ear, behind it and at the outline.

The photographs show the locks beside the face from few directions, and a fit
tends to keep them together as one thick slab. These steps move finished hair by
smooth displacements. Follicles, contacts and bends keep their limits.
"""

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    grey_opening,
    label,
    map_coordinates,
    maximum_filter,
    median_filter,
)
from scipy.spatial import cKDTree

from .fiber_families import hairpins
from .fiber_finish import relax_bends
from .optical_depth import ease, unit
from .raycast import cast
from .rod_geometry import distances, turns


def displace(groom, host, rows, shift):
    """Move hairs as far as contacts and bends allow. Returns how many moved."""
    points, moved = groom["points"], 0
    for part in np.array_split(np.arange(len(rows)), 1 + len(rows) // 4096):
        r, q0 = rows[part], points[rows[part]].astype("f4")
        move = relax_bends(q0, shift[part].astype("f4"))
        was = turns(q0).max(1)
        for scale in (1.0, 0.6, 0.3):
            q = q0 + scale * move
            q[:, 0] = q0[:, 0]
            good = (turns(q).max(1) < np.maximum(14.9, was)) & ~hairpins(q)
            i = np.flatnonzero(good)
            good[i] = ~host.bad(q[i], groom["radii"][r[i]], groom["host"][r[i]])
            points[r[good]] = q[good]
            moved += int(good.sum())
            r, q0, move, was = r[~good], q0[~good], move[~good], was[~good]
            if not len(r):
                break
    return moved


def sharp_turn(points, arc, near, reach=22.0):
    """Where each hair turns down most sharply among its `near` stations.

    Returns the station, the angle and the direction before the turn.
    """
    n, k, _ = points.shape
    row = np.arange(n)[:, None]
    m = np.round(reach * (k - 1) / arc[:, -1].clip(1e-6)).astype(int).clip(1)[:, None]
    i = np.arange(k)[None]
    before = unit(points - points[row, (i - m).clip(0)])
    after = unit(points[row, (i + m).clip(None, k - 1)] - points)
    angle = np.degrees(np.arccos((before * after).sum(2).clip(-1, 1)))
    drops = after[..., 1] > before[..., 1] + 0.15
    angle[(i < m) | (i > k - 1 - m) | ~near | ~drops] = 0
    at = angle.argmax(1)
    return at, angle[row[:, 0], at], before[row[:, 0], at]


def beside_face(host, points, *, above=0.08):
    """Stations close to the bare skin of cheek and ear, below the eyes."""
    skin = host.v[np.unique(host.t[host.cell < 0])]
    skin = skin[skin[:, 1] < host.center[1] + 0.3 * host.width]
    if not len(skin):
        return np.zeros(points.shape[:2], bool)
    every = max(1, points.shape[1] // 48)
    some = points[:, ::every].reshape(-1, 3)
    close = cKDTree(skin).query(some, workers=-1)[0] < 0.2 * host.width
    close = close.reshape(len(points), -1)
    close = np.repeat(close, every, axis=1)[:, : points.shape[1]]
    return close & (points[..., 1] > host.center[1] - above * host.width)


def inside_outline(points, center, bin_mm=4.0):
    """How far each station lies inside the outline of the hair seen from the front."""
    x, y = points[..., 0] - center[0], points[..., 1]
    low = y.min()
    row = ((y - low) / bin_mm).astype(int) * 2 + (x > 0)
    order = np.lexsort((abs(x).ravel(), row.ravel()))
    count = np.bincount(row.ravel(), minlength=row.max() + 1)
    last = (np.cumsum(count) - 1 - 0.01 * count).astype(int).clip(0)
    return abs(x).ravel()[order][last][row] - abs(x)


def stagger_turns(groom, host, rng, *, most=15.0):
    """Let locks that fold beside the face turn at different places.

    Hair combed past the cheek can drop behind the ear along one line, which looks
    like the edge of a board. A third of the locks keep that turn. The others turn
    up to `most` mm earlier, so the outer turn thins out and light gets through.
    Hair that forms the outline from the front stays where it is.
    Returns the number of moved hairs.
    """
    points = groom["points"]
    rows = np.flatnonzero(~(groom["wisp"] | groom["fine"] | groom["extended"]))
    p = points[rows].astype(float)
    arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)]
    near = beside_face(host, p) & (arc > 40) & (arc < arc[:, -1:] - 60)
    at, angle, along = sharp_turn(p, arc, near)
    fold = np.flatnonzero(angle > 30)
    if not len(fold):
        return 0
    lock, own = np.unique(groom["parent"][rows[fold]], return_inverse=True)
    early = most * rng.beta(1.2, 1.4, len(lock)) * (rng.random(len(lock)) > 0.35)
    size = early[own] * rng.uniform(0.7, 1.3, len(fold))
    margin = inside_outline(p, np.asarray(host.center, float))[fold]
    past = arc[fold] - arc[fold, at[fold], None]
    margin = np.where((past > -25) & (past < 70), margin, np.inf).min(1)
    size *= ease((margin - 1) / 8)
    fold, size = fold[size > 0.5], size[size > 0.5]
    arc, at, r = arc[fold], at[fold], rows[fold]
    # Return slowly below the turn, or the hair would curl back on itself.
    past = arc - arc[np.arange(len(r)), at, None]
    window = np.exp(-0.5 * (past / np.where(past < 0, 18, 45)) ** 2)
    window *= ease(arc / 25)
    shift = -(size * window.T).T[..., None] * along[fold][:, None]
    return displace(groom, host, r, shift)


class SideRelief:
    """How far the skin reaches out sideways, as a map over height and depth."""

    step = 3.0

    def __init__(self, host, side):
        self.side, self.center = side, np.asarray(host.center, float)
        half = 0.65 * host.width
        n = int(2 * half / self.step)
        self.low = -half
        at = self.low + (np.arange(n) + 0.5) * self.step
        y, z = (a.ravel() for a in np.meshgrid(at, at, indexing="ij"))
        eye = np.column_stack((np.full(len(y), 2.0 * host.width * side), y, z))
        ray = np.tile([-float(side), 0, 0], (len(y), 1))
        face, _, far = cast(host.scene, eye + self.center, ray)
        reach = 2.0 * host.width - np.asarray(far, float)
        hit = (np.asarray(face) < len(host.t)) & (reach > 0)
        self.skin = np.where(hit, reach, 0).reshape(n, n)

    def ear(self, least=5.0):
        """Middle of the part that stands out from the head by itself, or None."""
        n = self.skin.shape[0]
        # A disk fits on any round skull, but not on an ear.
        r = round(26 / self.step)
        a, b = np.ogrid[-r : r + 1, -r : r + 1]
        out = self.skin - grey_opening(self.skin, footprint=a * a + b * b <= r * r)
        at = self.low + (np.arange(n) + 0.5) * self.step
        # Look beside the head, not at the nose, the shoulders or the back.
        beside = (abs(at) < 0.4 * -self.low)[None] & (abs(at) < 0.6 * -self.low)[
            :, None
        ]
        part, count = label((out > least) & beside)
        if not count:
            return None
        size = np.bincount(part.ravel())[1:]
        y, z = np.nonzero(part == size.argmax() + 1)
        if len(y) * self.step**2 < 120:
            return None
        return float(at[y].mean()), float(at[z].mean())

    def surface(self, y, z):
        """A surface without steps or small folds that lies on or outside the skin."""
        top = gaussian_filter(maximum_filter(self.skin, 5), 1.6)
        at = np.stack([(a - self.low) / self.step - 0.5 for a in (y, z)])
        return map_coordinates(top, at, order=1, mode="nearest")


def plateau(x, low, high, before, after):
    """1 between `low` and `high`, fading to 0 within the given distances."""
    return ease((x - low) / before + 1) * ease((high - x) / after + 1)


def hug_ears(groom, host, *, share=0.5):
    """Lay the locks in front of the ear onto it.

    The fitted slab floats over the ear like a ledge with a dark hollow below.
    This takes away `share` of its distance to the skin, less toward the crown,
    the jaw and the back. A hair moves as a whole or, where it forms the outline
    from the front, stays as a whole. Held at one end only, it would be drawn out
    sideways into a flat sheet. Returns the number of moved hairs.
    """
    points, moved = groom["points"], 0
    rows = np.flatnonzero(~(groom["wisp"] | groom["fine"] | groom["extended"]))
    center = np.asarray(host.center, float)
    p = points[rows].astype(float)
    margin = inside_outline(p, center)
    p -= center
    for side in (1, -1):
        relief = SideRelief(host, side)
        ear = relief.ear()
        if ear is None:
            continue
        y, z = p[..., 1] - ear[0], p[..., 2] - ear[1]
        near = plateau(y, -14, 24, 34, 40) * plateau(z, -34, 2, 30, 30)
        near *= p[..., 0] * side > 0
        inner = np.where(near > 0.1, margin, np.inf).min(1)
        high = relief.surface(p[..., 1], p[..., 2]) + 1.0
        gap = (p[..., 0] * side - high).clip(0)
        move = -share * near * gap * ease((inner - 1) / 12)[:, None]
        r = np.flatnonzero(move.min(1) < -0.5)
        if len(r):
            shift = np.zeros((len(r), *p.shape[1:]))
            # The relief is a grid, so take out its steps along the hair.
            shift[..., 0] = side * gaussian_filter1d(move[r], 2.0, axis=1)
            moved += displace(groom, host, rows[r], shift)
    return moved


def gather_strays(groom, host, *, gap=10.0, company=24):
    """Give hairs that hang away from all others the path of a neighbor.

    A long fit leaves about one dense hair in a thousand alone in open air, where
    it reads as a wire. Loose hair is placed later, from the photographs. A hair
    counts as a stray when less than `company` stations of other hairs lie within
    `gap` mm of some place along it. Returns the number of changed hairs.
    """
    points = groom["points"]
    rows = np.flatnonzero(~(groom["wisp"] | groom["fine"] | groom["extended"]))
    if len(rows) < 20 * company:
        return 0
    some = points[rows][:, :: max(1, points.shape[1] // 48)].astype(float)
    n, k = some.shape[:2]
    # Of its own hair, a station has at most its nearest few within the gap.
    want = 2 * company
    far, hit = cKDTree(some.reshape(-1, 3)).query(some.reshape(-1, 3), want, workers=-1)
    other = hit.reshape(n, k, want) // k != np.arange(n)[:, None, None]
    around = (other & (far.reshape(n, k, want) < gap)).sum(2)
    lone = (around < company).any(1)
    seats = points[rows[~lone], 0].astype(float)
    if not lone.any() or len(seats) < 12:
        return 0
    changed = 0
    near = cKDTree(seats).query(points[rows[lone], 0].astype(float), 12)[1]
    for r, choice in zip(rows[lone], rows[~lone][near], strict=True):
        q = points[choice].astype(float)
        arc = np.c_[np.zeros(len(q)), distances(q).cumsum(1)]
        offset = points[r, 0] - q[:, 0]
        # Beyond the root it keeps a hair's breadth from its neighbor.
        apart = (
            offset
            * np.minimum(1, 1 / np.linalg.norm(offset, axis=1).clip(1e-6))[:, None]
        )
        fade = ease(arc / 40)[..., None]
        q += offset[:, None] * (1 - fade) + apart[:, None] * fade
        q = q.astype(points.dtype)
        q[:, 0] = points[r, 0]
        good = (turns(q).max(1) < 14.9) & ~hairpins(q)
        same = np.full(len(q), r)
        good &= ~host.bad(q, groom["radii"][same], groom["host"][same])
        if good.any():
            points[r] = q[good.argmax()]
            changed += 1
    return changed


def edge_radius(image, middle, way, reach, level):
    """Distance from `middle` to the outermost place above `level`, per direction."""
    level = np.broadcast_to(level, len(way))[:, None]
    steps = np.arange(0, reach, 0.5)
    at = middle[None, None] + steps[None, :, None] * way[:, None]
    value = map_coordinates(image, [at[..., 1], at[..., 0]], order=1)
    last = len(steps) - 1 - (value[:, ::-1] > level).argmax(1)
    return np.where((value > level).any(1), steps[last], np.nan)


def contrast(view):
    """How far each pixel is from the backdrop: 0 there, 1 in solid hair.

    A soft matte also covers the faint halo of loose hair around the outline.
    """
    rgb, solid = view["rgb"].astype(float), np.asarray(view["matte"]) > 0.95
    bare = np.median(rgb[:20, :20], axis=(0, 1))
    far = abs(rgb - bare).max(2)
    full = np.median(far[solid]) if solid.any() else 0.0
    # Only the edge of the hair counts, not that of the face.
    near = maximum_filter(np.asarray(view["matte"], "f4"), 5) > 0.1
    return (far / full).clip(0, 1) * near if full > 10 else np.zeros(far.shape)


def outline_gaps(start, end, radii, center, views, *, blur=1.8, most=8.0):
    """Where the hair ends in each view, and how far that is from the photograph.

    Returns places at the outline, the way outward to the photographed one in mm
    and how much each view faces the front.
    """
    turn = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    way = np.column_stack((np.cos(turn), np.sin(turn)))
    middle = 0.5 * (start + end)
    place, gap, front = [], [], []
    for v in views:
        W, K = v["W"].astype(float), v["K"].astype(float)
        eye = -W[:3, 3] @ W[:3, :3] - center
        facing = -eye[2] / np.linalg.norm(eye)
        if facing < 0.25:
            continue
        c, a, b = (x @ W[:3, :3].T + W[:3, 3] for x in (center[None], start, end))
        z = 0.5 * (a[:, 2] + b[:, 2])
        c, a, b = ((x @ K.T)[:, :2] / x[:, 2:] for x in (c, a, b))
        uv, shape = 0.5 * (a + b), v["matte"].shape
        x, y = uv.astype(int).T
        ok = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
        size = np.linalg.norm(b - a, axis=1) * 2 * radii * K[0, 0] / z
        depth = np.bincount(
            (y * shape[1] + x)[ok], size[ok], minlength=shape[0] * shape[1]
        )
        hair = gaussian_filter(1 - np.exp(-depth.reshape(shape)), blur)
        dark = contrast(v)
        photo = gaussian_filter(dark, blur)
        reach = float(np.hypot(*shape))
        real = edge_radius(photo, c[0], way, reach, 0.25)
        # How dark hair looks at its edge depends on the light. Where the photograph
        # shows it bright, it takes more hair to look a quarter dark.
        ring = np.nan_to_num(real)[:, None] - np.arange(3, 8)
        at = c[0] + ring[..., None] * way[:, None]
        inner = map_coordinates(dark, [at[..., 1], at[..., 0]], order=1)
        inner = median_filter(np.median(inner, axis=1), 15, mode="wrap")
        level = (0.36 / inner.clip(1e-3)).clip(0.3, 0.6)
        ours = edge_radius(hair, c[0], way, reach, level)
        off = median_filter(np.nan_to_num(real - ours, nan=1e3), 5, mode="wrap")
        good = np.flatnonzero((abs(off) < most) & np.isfinite(ours))
        at = c + (ours[good, None] - 1.5) * way[good]
        some = np.flatnonzero(ok)[::12]
        if len(some) < 200 or not len(good):
            continue
        far, near = cKDTree(uv[some]).query(at, 8)
        good, near = good[far[:, -1] < 6], near[far[:, -1] < 6]
        place.append(middle[some[near]].mean(1))
        gap.append(off[good] * z[some[near]].mean(1) / K[0, 0])
        front.append(np.full(len(good), facing**2))
    if not place:
        return np.empty((0, 3)), np.empty(0), np.empty(0)
    return tuple(np.concatenate(a) for a in (place, gap, front))


def match_outline(groom, host, views, *, most=1.2, reaches=(14, 14, 14, 7, 7)):
    """Bring the hair over the head onto the photographed outline.

    Finishing gathers hairs into locks and lifts them, so the outline drifts by a
    few millimetres either way. Every view gives that distance along its own
    outline. Between those places it varies smoothly over `reaches` mm, broad
    changes first, and hair deeper inside moves less. Views from behind show the
    same outline as those from the front, but frames of a turntable can disagree
    by millimetres, so the front decides.
    Returns the moved hairs and the mean distance before and after.
    """
    points = groom["points"]
    rows = np.flatnonzero(~(groom["wisp"] | groom["fine"] | groom["extended"]))
    center = np.asarray(host.center, float)
    # Below the ears hair hangs free, and its ends differ between frames.
    level = center[1] + 0.05 * host.width
    was, error = points[rows].copy(), []
    for reach in (*reaches, None):
        p = points[rows].astype(float)
        high = p[..., 1] < level
        i, k = np.nonzero(high[:, 1:] & high[:, :-1])
        place, gap, front = outline_gaps(
            p[i, k], p[i, k + 1], groom["radii"][rows[i], k], center, views
        )
        known = place[:, 1] < level
        place, gap, front = place[known], gap[known], front[known]
        error.append(float(abs(gap).mean()) if len(gap) else 0.0)
        if reach is None or len(gap) < 24:
            break
        q = p[high]
        far, near = cKDTree(place).query(q, 24, workers=-1)
        near_by = np.exp(-0.5 * (far / reach) ** 2) * front[near]
        total = near_by.sum(1)
        size = (near_by * gap[near]).sum(1) / (total + 0.3)
        ray = q - center
        away = np.linalg.norm(ray, axis=1)
        edge = np.linalg.norm(place - center, axis=1)[near]
        edge = (near_by * edge).sum(1) / total.clip(1e-9)
        size *= ease((away - edge + 14) / 10) * ease(
            (level - q[:, 1]) / (0.3 * host.width)
        )
        # Hair at the part cannot follow. Lifted alone, the hair on both sides of
        # it would leave a notch in the crown.
        size *= ease((abs(host.side(q)) - 12) / 25)
        full = np.zeros_like(p)
        full[high] = size.clip(-most, most)[:, None] * ray / away[:, None].clip(1e-6)
        full = gaussian_filter1d(full, 2.0, axis=1)
        # The root stays. A sudden start would bend the hair there to its limit.
        arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)]
        full *= ease(arc / 20)[..., None]
        r = np.flatnonzero(abs(full).max((1, 2)) > 0.1)
        displace(groom, host, rows[r], full[r])
    moved = (points[rows] != was).any((1, 2))
    return {"hairs": int(moved.sum()), "gap_mm": [error[0], error[-1]]}
