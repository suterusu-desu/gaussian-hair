"""Measure 3D strand directions by intersecting image tangents across calibrated views.

A strand seen in one image lies in the plane through the camera and its image
tangent. The axis closest to those planes over every view that sees the point is
the strand direction. Gaussian covariances only describe how mass was packed, so
their long axes are used for nothing here except an independent comparison.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .drift_flow import patch_max
from .raycast import EmbreeScene, TriangleMesh, cast
from .strand_binding import unit

ANGLES = np.arange(24) * np.pi / 24


def filters():
    """Zero-mean second-derivative line detectors for fine fibers and small locks."""
    y, x = np.mgrid[-9:10, -9:10].astype("f4")
    bank = []
    for width, length in ((1.15, 3.2), (1.9, 4.6)):
        for a in ANGLES:
            u = x * np.cos(a) + y * np.sin(a)
            v = -x * np.sin(a) + y * np.cos(a)
            k = (1 - (v / width) ** 2) * np.exp(
                -0.5 * (v / width) ** 2 - 0.5 * (u / length) ** 2
            )
            k -= k.mean()
            bank.append(k / abs(k).sum())
    return bank


BANK = filters()


def tangents(rgb, matte):
    """Double-angle image tangent with length in [0,1], and line contrast in [0,1]."""
    rows, cols = np.nonzero(matte > 0.02)
    axis = np.zeros((*matte.shape, 2), "f4")
    contrast = np.zeros(matte.shape, "f4")
    if not len(rows):
        return axis, contrast
    box = np.s_[
        max(rows.min() - 12, 0) : rows.max() + 13,
        max(cols.min() - 12, 0) : cols.max() + 13,
    ]
    axis[box], contrast[box] = _tangents(rgb[box], matte[box])
    return axis, contrast


def _tangents(rgb, matte):
    alpha = matte.astype("f4")
    light = np.log(rgb.astype("f4") @ np.float32([0.299, 0.587, 0.114]) / 255 + 0.03)
    # Fill the backdrop with the hair's own mean so the silhouette is not a line.
    light = light * alpha + (1 - alpha) * (light * alpha).sum() / max(alpha.sum(), 1)
    energy = np.stack([abs(cv2.filter2D(light, -1, k)) for k in BANK])
    energy = energy.reshape(2, len(ANGLES), *light.shape)
    energy = np.maximum(energy - energy.mean(1, keepdims=True), 0) ** 2
    energy = energy.sum(0)
    axis = np.stack(
        [np.tensordot(f(2 * ANGLES), energy, 1) for f in (np.cos, np.sin)], -1
    ).astype("f4")
    total = cv2.GaussianBlur(energy.sum(0), (0, 0), 1.6)
    axis = cv2.GaussianBlur(axis, (0, 0), 1.6) / (total[..., None] + 1e-9)
    root = np.sqrt(total)
    inside = cv2.erode((alpha > 0.8).astype("u1"), np.ones((7, 7), "u1"))
    return axis, root / (root + 0.012) * inside


class Sight:
    """Which points a camera sees, given the hair in front of them and the host.

    The front of the hair is where a third of the light is absorbed, not the nearest
    fiber, so a single flyaway cannot hide the layer behind it.
    """

    def __init__(self, mesh, splats, tolerance, cell=4):
        self.points = np.asarray(splats["x"], "f4")
        self.tolerance = tolerance
        self.cell = cell
        sigma = np.sqrt(np.maximum(np.linalg.eigvalsh(splats["cov"]), 0))
        self.mass = (
            -np.log1p(-np.clip(splats["opacity"].ravel(), 0, 0.9999))
            * 2
            * np.pi
            * sigma[:, 1]
            * sigma[:, 2]
        )
        v, t = mesh["vertices"], mesh["triangles"]
        self.scene = EmbreeScene()
        self.handle = TriangleMesh(
            self.scene, np.ascontiguousarray(v, "f4"), np.ascontiguousarray(t, "i4")
        )

    def __call__(self, W, K, shape):
        h, w = shape
        q = self.points @ W[:3, :3].T + W[:3, 3]
        uv = q @ K.T
        uv = np.divide(
            uv[:, :2],
            uv[:, 2:],
            out=np.full_like(uv[:, :2], np.inf),
            where=uv[:, 2:] != 0,
        )
        ids = np.flatnonzero(((uv >= 0) & (uv < [w - 1, h - 1])).all(1) & (q[:, 2] > 0))
        if not len(ids):
            return uv, q, np.zeros(len(q), bool)
        z = q[ids, 2]
        cols, rows = (uv[ids] // self.cell).astype(int).T
        bins = rows * (w // self.cell + 1) + cols
        order = np.lexsort((z, bins))
        bins, ids, z = bins[order], ids[order], z[order]
        depth = np.cumsum(self.mass[ids] * (K[0, 0] / (self.cell * z)) ** 2)
        first = np.r_[True, np.diff(bins) > 0]
        group = np.cumsum(first) - 1
        depth -= (np.r_[0, depth[:-1]][first])[group]
        front = np.full(group[-1] + 1, np.inf)
        reached = depth > 0.35
        np.minimum.at(front, group[reached], z[reached])
        near = z < front[group] + self.tolerance
        ids = ids[near]
        origin = -W[:3, 3] @ W[:3, :3]
        rays = self.points[ids] - origin
        _, _, hit = cast(self.scene, np.broadcast_to(origin, rays.shape), rays)
        # Distances are in units of the ray to the sample itself.
        visible = np.zeros(len(q), bool)
        visible[ids] = ~(hit < 1 - 1 / np.linalg.norm(rays, axis=1))
        return uv, q, visible


def spread(W, width=4.0):
    """Down-weight clusters of nearly identical cameras."""
    axis = unit(np.array([-w[:3, 3] @ w[:3, :3] for w in W]))
    angle = np.degrees(np.arccos(np.clip(axis @ axis.T, -1, 1)))
    weight = 1 / np.exp(-((angle / width) ** 2)).sum(1)
    return weight / weight.mean()


def pick(image, uv):
    """Bilinear lookup at pixel-centre coordinates inside the frame."""
    p = np.maximum(uv - 0.5, 0)
    u, v = p.astype(int).T
    u = np.minimum(u, image.shape[1] - 2)
    v = np.minimum(v, image.shape[0] - 2)
    a, b = (p[:, 0] - u), (p[:, 1] - v)
    if image.ndim == 3:
        a, b = a[:, None], b[:, None]
    top = image[v, u] * (1 - a) + image[v, u + 1] * a
    low = image[v + 1, u] * (1 - a) + image[v + 1, u + 1] * a
    return top * (1 - b) + low * b


def attached(points, reach):
    """Exclude brows, lashes and floating specks, which are not joined to the hair."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells, inverse = np.unique(
        np.floor(points / reach).astype(int), axis=0, return_inverse=True
    )
    pairs = cKDTree(cells).query_pairs(1.5, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(cells), len(cells)))
    group = connected_components(graph, directed=False)[1][inverse.ravel()]
    return np.bincount(group)[group] > 0.02 * len(points)


def patch_weight(axis, contrast, uv, sample):
    """Recover weak observations only when a nearby ridge agrees with their axis."""
    strength = np.linalg.norm(sample, axis=1)
    weight = pick(contrast, uv) * strength
    uncertain = np.flatnonzero((strength > 0.12) & (strength < 0.5) & (weight > 0))
    if len(uncertain):
        phase = 0.5 * np.arctan2(axis[..., 1], axis[..., 0])
        lines = np.stack([np.cos(phase), np.sin(phase)], -1)
        certainty = contrast * np.linalg.norm(axis, axis=2)
        for rows in np.array_split(uncertain, 1 + len(uncertain) // 8192):
            angle = 0.5 * np.arctan2(sample[rows, 1], sample[rows, 0])
            projected = np.stack([np.cos(angle), np.sin(angle)], -1)
            support = patch_max(lines, certainty, uv[rows] - 0.5, projected[:, None])
            weight[rows] += 0.25 * np.clip(
                support[:, 0] - weight[rows], 0, weight[rows]
            )
    return weight


def fuse_planes(measured, orbit, stills):
    """Blend depth-ordered evidence into the orbit tangent constraints.

    All three tensors use upper-triangle order xx,xy,xz,yy,yz,zz.
    Incongruent close-ups cannot rotate a well-constrained 3D curl into
    another lock. A broad or single-view orbit leaves room for a second
    calibrated interpretation plane.
    """

    def normalized(a):
        mass = a[:, 0] + a[:, 3] + a[:, 5]
        return a / np.maximum(mass[:, None], 1e-8), mass

    base, _ = normalized(measured)
    ordered, count = normalized(orbit)
    photo, strength = normalized(stills)
    blend = 0.30 * np.clip(count / 0.9, 0, 1)
    base = base + (ordered - base) * blend[:, None]
    if not np.any(strength):
        return base
    rows, cols = np.triu_indices(3)
    matrix = np.zeros((len(base), 3, 3), "f4")
    matrix[:, rows, cols] = matrix[:, cols, rows] = base
    values, vectors = np.linalg.eigh(matrix)
    tangent = vectors[:, :, 0]
    dyad = tangent[:, rows] * tangent[:, cols]
    residual = (photo * dyad * [1, 2, 2, 1, 2, 1]).sum(1)
    fixed = np.clip((values[:, 1] - values[:, 0]) / 0.075, 0, 1)
    agree = 1 - fixed * np.clip((residual - 0.06) / 0.23, 0, 1)
    gain = np.clip(0.48 * strength / (strength + 0.18), 0, 0.48) * agree
    return base + gain[:, None] * (photo - base)


def measure(capture, mesh, splats, ids, scale=1.0, workers=6):
    """Return strand axes, outward normals and confidence at visible hair points."""
    ids = list(ids)
    x = np.asarray(splats["x"], "f4")
    sight = Sight(mesh, splats, 3.0 * scale)
    extension = None
    if "dark_ridge" in splats:
        from .dark_ridges import ridge_rows

        extension = ridge_rows(splats)
        # A restored wisp is a new measurement. It must not change the
        # coarse optical front used to observe the existing locks.
        sight.mass[extension] = 0
    # The calibrated plan already chose distinct directions. A tangent plane
    # constrains an axis once, regardless of the photometric mass it represents.
    # Suppress nearly coincident rays even if they came from separate paths.
    weights = spread(capture.W[ids])

    def view(item):
        i, share = item
        W, K = capture.W[i], capture.K[i]
        _, hair, _ = capture.observation(i)
        axis, contrast = tangents(capture.frames[i], hair)
        uv, q, seen = sight(W, K, hair.shape)
        rows = np.flatnonzero(seen)
        uv = uv[rows]
        e = pick(axis, uv)
        angle = 0.5 * np.arctan2(e[:, 1], e[:, 0])
        inverse = np.linalg.inv(K).T
        a = np.column_stack([uv, np.ones(len(uv))]) @ inverse
        b = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(len(uv))])
        plane = unit(np.cross(a, b @ inverse)) @ W[:3, :3]
        w = share * patch_weight(axis, contrast, uv, e)
        return rows, plane, w, share * pick(hair, uv), share, unit(-q[rows]) @ W[:3, :3]

    n = len(x)
    tensor = np.zeros((n, 6))
    votes, matte, seen = np.zeros((3, n))
    normal = np.zeros((n, 3))
    pairs = list(zip(*np.triu_indices(3), strict=True))
    with ThreadPoolExecutor(workers) as pool:
        for rows, plane, w, hair, share, toward in pool.map(
            view, zip(ids, weights, strict=True)
        ):
            for c, (j, k) in enumerate(pairs):
                tensor[rows, c] += w * plane[:, j] * plane[:, k]
            votes[rows] += w
            matte[rows] += hair
            seen[rows] += share
            normal[rows] += share * toward
    keep = (seen > 0.02 * weights.sum()) & (matte > 0.5 * seen) & (votes > 0)
    if extension is not None:
        keep[extension] = False
        extra = np.flatnonzero(extension & (seen > 0.02 * weights.sum()))
        extra_normals = unit(normal[extra])
    keep[keep] = attached(x[keep], 4 * scale)
    if keep.sum() < 64:
        raise ValueError("Too few hair points are visible in the training views")
    x, normal, votes = x[keep], unit(normal[keep]), votes[keep]
    tensor = tensor[keep] / votes[:, None]
    if "orbit_planes" in splats:
        tensor = fuse_planes(
            tensor, splats["orbit_planes"][keep], splats["still_planes"][keep]
        )
    # Neighbours a few millimetres away on the same layer share the direction.
    reach = 2.6 * scale
    distance, near = cKDTree(x).query(x, k=min(32, len(x)), workers=workers)
    share = np.exp(-((distance / reach) ** 2)) * np.minimum(
        votes[near] / np.median(votes), 3
    )
    share /= share.sum(1, keepdims=True)
    tensor = np.einsum("nk,nkc->nc", share, tensor[near])
    full = np.empty((len(x), 3, 3))
    for c, (j, k) in enumerate(pairs):
        full[:, j, k] = full[:, k, j] = tensor[:, c]
    indices = np.flatnonzero(keep)
    if extension is not None and len(extra):
        # Each added direction already has intersecting planes and a
        # continuous 3D path to a retained lock. Keep these measurements
        # separate from the keyed neighborhood average.
        lines = splats["orbit_planes"][extra]
        traces = fuse_planes(lines, lines, splats["still_planes"][extra])
        extra_matrix = np.empty((len(extra), 3, 3))
        for c, (j, k) in enumerate(pairs):
            extra_matrix[:, j, k] = extra_matrix[:, k, j] = traces[:, c]
        full = np.concatenate([full, extra_matrix])
        x = np.concatenate([x, splats["x"][extra]])
        normal = np.concatenate([normal, extra_normals])
        indices = np.concatenate([indices, extra])
    values, axes = np.linalg.eigh(full)
    # One small eigenvalue: planes meet along a line. Two: seen from one side only.
    confidence = (values[:, 1] - values[:, 0]) / np.maximum(values.sum(1), 1e-9)
    return {
        "x": x,
        "direction": axes[:, :, 0].astype("f4"),
        "normal": normal.astype("f4"),
        "confidence": confidence.clip(0, 1).astype("f4"),
        "index": indices,
    }


def disagreement(capture, mesh, splats, field, ids, scale=1.0, workers=12):
    """Mean angle in degrees between projected axes and image tangents, per view."""
    sight = Sight(mesh, splats, 3.0 * scale)
    index = field["index"]

    def view(i):
        W, K = capture.W[i], capture.K[i]
        _, hair, _ = capture.observation(i)
        axis, contrast = tangents(capture.frames[i], hair)
        uv, q, seen = sight(W, K, hair.shape)
        uv, q, seen = uv[index], q[index], seen[index]
        ahead = (q[seen] + field["direction"][seen] @ W[:3, :3].T) @ K.T
        step = ahead[:, :2] / ahead[:, 2:] - uv[seen]
        e = pick(axis, uv[seen])
        w = pick(contrast, uv[seen]) * np.linalg.norm(e, axis=1)
        # Directions along the line of sight have no meaningful image angle.
        w = w * (np.linalg.norm(step, axis=1) > 0.35 * K[0, 0] / q[seen, 2])
        turn = 2 * np.arctan2(step[:, 1], step[:, 0]) - np.arctan2(e[:, 1], e[:, 0])
        off = abs(np.angle(np.exp(1j * turn))) / 2
        return float(np.degrees((off * w).sum() / max(w.sum(), 1e-9)))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(view, ids))
