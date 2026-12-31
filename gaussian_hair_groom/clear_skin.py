"""Keep generated hair off skin that the photographs show to be bare.

Fringe, wisps and loose hairs are drawn, not measured. A sight line that ends on
plain skin in a photograph passes no hair on its way. A place that lies on such
lines in several photographs is therefore empty.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    maximum_filter,
    minimum_filter,
)
from scipy.spatial import cKDTree

from .airy_layer import light
from .fiber_families import hairpins
from .hair_groom import strand_shape
from .rod_geometry import bend_admissible, distances

CELL = 4
EDGE = 0.04  # Shortest edge between two stations, in millimeters.


def skin_cells(view, center, *, clear=0.03):
    """Per cell: 1 for plain skin, 2 for skin with dark lines, 0 for the rest.

    Also returns the distance to the skin. Hair behind it is not judged.
    """
    import cv2

    depth, matte = np.asarray(view["depth"], "f4"), np.asarray(view["matte"], "f4")
    z = (view["W"][:3, :3] @ center + view["W"][:3, 3])[2]
    px = float(view["K"][0, 0] / max(1.0, z))
    skin = (depth < 1e5) & (matte < 0.1)
    near = np.where(depth < 1e5, depth, 1e4)
    fold = maximum_filter(near, 3) - minimum_filter(near, 3) > 6 / px
    skin &= distance_transform_edt(~fold) > 2 * px
    lum = np.asarray(view["rgb"], "f4") / 255 @ np.array([0.299, 0.587, 0.114], "f4")
    # Skin is shaded. Only a line much narrower than a shadow can be hair.
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(1.6 * px) + 1,) * 2)
    beside = light(cv2.morphologyEx(lum, cv2.MORPH_CLOSE, disk))
    line = 1 - light(lum) / beside.clip(0.02)
    h, w = (n // CELL for n in depth.shape)

    def cells(a):
        return a[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL)

    whole = cells(skin).all((1, 3))
    share = gaussian_filter(whole.astype("f4"), 1.0)
    dark = gaussian_filter(np.where(whole, cells(line).mean((1, 3)), 0), 1.0)
    plain = dark / share.clip(1e-3)
    base = np.median(plain[whole]) if whole.any() else 0.0
    kind = np.where(whole, np.where(plain < base + clear, 1, 2), 0).astype("u1")
    return kind, cells(near).min((1, 3))


def votes(points, views, center, *, workers=4):
    """How many photographs show plain skin behind each point, and how many hair."""
    flat = np.asarray(points).reshape(-1, 3)

    def one(view):
        kind, skin = skin_cells(view, center)
        thick = np.asarray(view["matte"])[::CELL, ::CELL] > 0.5
        thick = thick[: kind.shape[0], : kind.shape[1]]
        size = np.array(kind.shape)[::-1]
        result = np.zeros((2, len(flat)), "u1")
        for at in range(0, len(flat), 1 << 20):
            part = slice(at, at + (1 << 20))
            q = flat[part] @ view["W"][:3, :3].T + view["W"][:3, 3]
            q = q @ view["K"].T
            z = q[:, 2]
            uv = np.floor(q[:, :2] / z[:, None].clip(1e-3) / CELL).astype(int)
            ok = np.flatnonzero((z > 0) & ((uv >= 0) & (uv < size)).all(1))
            u, v = uv[ok].T
            front = z[ok] < skin[v, u] + 0.5
            result[0, at + ok] = front & (kind[v, u] == 1)
            result[1, at + ok] = front & ((kind[v, u] == 2) | thick[v, u])
        return result

    with ThreadPoolExecutor(workers) as pool:
        total = np.zeros((2, len(flat)), "i4")
        for part in pool.map(one, views):
            total += part
    return total.reshape(2, *points.shape[:-1])


def empty(points, views, center, *, least=3, share=0.6):
    """Places that several photographs show to be free of hair."""
    clear, hair = votes(points, views, center)
    return (clear >= least) & (clear > share * (clear + hair))


def crossing(points, views, center, *, step=3, most=0.04):
    """Hairs that run through empty space, and the station where each enters it."""
    void = empty(points[:, ::step], views, center)
    return void.mean(1) > most, void.argmax(1) * step


def clear_skin(groom, views, center, *, rows=None):
    """End hairs where they would run onto bare skin. Follicles stay in place.

    Every shortened hair still passes the shape checks that later stages apply, so
    it can be seated again. A hair that starts on such skin is left as a stub and
    marked in ``groom["stub"]``. Returns the number of shortened hairs.
    """
    points = groom["points"]
    rows = np.arange(len(points)) if rows is None else np.asarray(rows)
    if not len(views) or not len(rows):
        return 0
    bad, enter = crossing(points[rows], views, center)
    rows, enter = rows[bad], enter[bad]
    if not len(rows):
        return 0
    p = points[rows].astype(float)
    arc = np.column_stack((np.zeros(len(p)), distances(p).cumsum(1)))
    loose = groom["curly_tip"][rows] if "curly_tip" in groom else np.zeros(len(p), bool)
    open_ = np.ones(len(p), bool)
    # Stop one sample early, or earlier still where that end makes a bad shape.
    for back in (3, 6, 10, 16, 24, 36, p.shape[1]):
        j = np.flatnonzero(open_)
        if not len(j):
            break
        cut = np.stack(
            [_shorten(p[k], arc[k], (enter[k] - back).clip(0)) for k in j]
        ).astype(points.dtype)
        ok = bend_admissible(cut, center, loose[j]) & ~hairpins(cut)
        ok &= ~strand_shape(cut)[1]
        points[rows[j[ok]]] = cut[ok]
        open_[j[ok]] = False
    if "stub" not in groom:
        groom["stub"] = np.zeros(len(points), bool)
    rows, arc = rows[~open_], arc[~open_]
    left = distances(points[rows].astype(float)).sum(1)
    groom["stub"][rows] = left < 1.1 * _least(p.shape[1])
    if "pigment_mm" in groom:
        # A shorter hair keeps the color it had at the same distance from its root.
        groom["pigment_mm"][rows] = np.maximum(groom["pigment_mm"][rows], arc[:, -1])
    return len(rows)


def stand_in(groom):
    """For every hair itself, or the nearest hair that is not a stub."""
    ids = np.arange(len(groom["points"]))
    stub = groom.get("stub")
    if stub is None or not stub.any() or stub.all():
        return ids
    roots = groom["points"][:, 0]
    ids[stub] = ids[~stub][cKDTree(roots[~stub]).query(roots[stub])[1]]
    return ids


def _least(count):
    return 1.2 * EDGE * count


def _shorten(p, arc, last):
    """The hair up to station ``last``, with its full number of stations.

    Stations are dense at the root and in curls. Follow their own order, so that
    no turn is drawn with fewer of them than before, and keep the seat, which is
    the first edge. No edge is shorter than ``EDGE``.
    """
    count = len(p)
    stop = min(max(arc[last], _least(count)), arc[-1])
    end = np.interp(stop, arc, np.arange(count))
    goal = np.interp(
        np.r_[0.0, np.linspace(1.0, end, count - 1)], np.arange(count), arc
    )
    step = np.maximum(np.diff(goal), EDGE)
    spare = step - EDGE
    step = EDGE + spare * max(stop - EDGE * len(step), 0.0) / max(spare.sum(), 1e-9)
    goal = np.r_[0.0, step.cumsum()].clip(max=arc[-1])
    return np.column_stack([np.interp(goal, arc, x) for x in p.T])
