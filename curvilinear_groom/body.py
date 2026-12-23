"""Lay a finished groom over a torso that its photographs do not show.

Hair captured on a cut-out head falls straight through the space a chest and
shoulders occupy. Growing it against that torso would fight the photographs, so
the groom grows on the visible head and is moved afterwards. The move is one
smooth field per side of the body, in depth only. Neighbouring strands travel
together and every wave keeps its outline as seen from the front.
"""

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

from .raycast import cast


def surfaces(scene, x, y, low, high):
    """First and last depth of the body behind each (x, y). NaN where it is absent."""
    result = []
    for start, sign in ((low, 1.0), (high, -1.0)):
        origin = np.column_stack([x, y, np.full(len(x), start)])
        ray = np.tile([0.0, 0.0, sign], (len(x), 1))
        face, _, depth = cast(scene, origin, ray)
        result.append(np.where(face >= 0, start + sign * depth, np.nan))
    return result


def spread(offset, arc, slope):
    """Bound how fast an offset may change along each strand, in both directions."""
    for j in range(1, offset.shape[1]):
        offset[:, j] = np.maximum(offset[:, j], offset[:, j - 1] - slope * arc[:, j])
    for j in range(offset.shape[1] - 2, -1, -1):
        offset[:, j] = np.maximum(
            offset[:, j], offset[:, j + 1] - slope * arc[:, j + 1]
        )
    return offset


def layer(x, y, depth, step):
    """Smoothed 5th and 95th percentile of depth on an (x, y) grid, as lookups."""
    origin = np.array([x.min(), y.min()]) - 2 * step
    shape = np.ceil((np.array([x.max(), y.max()]) - origin) / step).astype(int) + 3
    cell = np.column_stack([x, y]) - origin
    cell = np.floor(cell / step).astype(int)
    key = cell[:, 0] * shape[1] + cell[:, 1]
    order = np.lexsort([depth, key])
    ids, first, count = np.unique(key[order], return_index=True, return_counts=True)
    grids = []
    for q in (0.05, 0.95):
        value = np.full(shape.prod(), np.nan)
        value[ids] = depth[order][first + np.round(q * (count - 1)).astype(int)]
        value = value.reshape(shape)
        # Carry the nearest measured cell outwards before smoothing.
        near = distance_transform_edt(
            np.isnan(value), return_distances=False, return_indices=True
        )
        grids.append(gaussian_filter(value[tuple(near)], 2.5, mode="nearest"))

    def lookup(x, y):
        from scipy.ndimage import map_coordinates

        at = (np.stack([x, y]) - origin[:, None]) / step - 0.5
        return [map_coordinates(g, at, order=1, mode="nearest") for g in grids]

    return lookup


def lay_over(points, vertices, triangles, start, scale=1.0, margin=2.5, thickness=26.0):
    """Move strands off the body in place. Return a report.

    `start` is the height where the visible head ends. Strands go to the front or
    the back of the body as whole neighbourhoods, whichever they already favour.
    """
    scene = EmbreeScene()
    TriangleMesh(scene, vertices.astype("f4"), triangles.astype("i4"))
    margin, thickness = margin * scale, thickness * scale
    low = min(vertices[:, 2].min(), points[:, :, 2].min()) - 10 * scale
    high = max(vertices[:, 2].max(), points[:, :, 2].max()) + 10 * scale
    p = points.astype(float)
    below = p[:, :, 1] > start
    x, y, _ = p[below].T
    front, back = surfaces(scene, x, y, low, high)
    front_all, back_all = np.full((2, *below.shape), np.nan)
    front_all[below], back_all[below] = front, back
    inside = (p[:, :, 2] > front_all - margin) & (p[:, :, 2] < back_all + margin)
    rows = np.flatnonzero(inside.any(1))
    report = {"strands": len(p), "through_body": len(rows)}
    if not len(rows):
        return report
    # One choice of side per neighbourhood, from how the hair falls inside.
    middle = np.where(inside, p[:, :, 2] - 0.5 * (front_all + back_all), 0)[rows]
    lean = middle.sum(1) / inside[rows].sum(1)
    entry = p[rows, inside[rows].argmax(1)]
    reach = cKDTree(entry)
    near = reach.query(entry, k=min(48, len(rows)), workers=-1)[1]
    lean = lean[near.reshape(len(rows), -1)].mean(1)
    arc = np.zeros(below.shape)
    arc[:, 1:] = np.linalg.norm(np.diff(p, axis=1), axis=2)
    fade = np.clip((arc.cumsum(1) - 15 * scale) / (30 * scale), 0, 1)
    sigma = max(1.0, 12 * scale / np.median(arc[:, 1:]))
    moved = np.zeros(below.shape)
    for sign, surface, group in (
        (-1.0, front_all, rows[lean < 0]),
        (1.0, back_all, rows[lean >= 0]),
    ):
        if not len(group):
            continue
        wall = surface[group]
        hit = np.isfinite(wall)
        # Depth measured outwards from the surface on this side of the body.
        out = np.where(hit, sign * (p[group, :, 2] - wall), 0)
        qx, qy = p[group, :, 0][hit], p[group, :, 1][hit]
        bounds = layer(qx, qy, out[hit], 4 * scale)
        inner, outer = bounds(qx, qy)
        room = np.maximum(outer - inner, 1e-6)
        rank = np.clip((out[hit] - inner) / room, 0, 1.25)
        target = margin + rank * np.minimum(room, thickness)
        offset = np.zeros(hit.shape)
        offset[hit] = np.maximum(target - out[hit], 0)
        spread(offset, arc[group], 0.7)
        offset = gaussian_filter1d(offset, sigma, axis=1, mode="nearest")
        # Smoothing cuts corners at the collarbone. Restore clearance there.
        for _ in range(3):
            short = np.where(hit, margin - (out + offset), 0).clip(min=0)
            if short.max() < 0.05 * margin:
                break
            spread(short, arc[group], 0.9)
            offset += short
        moved[group] = sign * offset * fade[group]
    points[:, :, 2] += moved.astype(points.dtype)
    size = np.abs(moved).max(1)[rows]
    report.update(
        to_front=int((lean < 0).sum()),
        to_back=int((lean >= 0).sum()),
        moved_mm=np.percentile(size, [50, 95]).round(1).tolist(),
    )
    return report
