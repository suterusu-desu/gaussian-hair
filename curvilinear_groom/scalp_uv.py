"""Scalp disk coordinates, material attachments and geodesic edge fade."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .strand_binding import unit


def sphere_dir_to_uv(direction):
    """Lambert azimuthal equal-area disk centered at the superior (-Y) pole.

    The inferior antipode is outside the scalp chart, mapped to a fixed rim
    point. UV increases toward +X and +Z. There is no seam through the crown.
    """
    d = unit(np.asarray(direction, float))
    if not np.isfinite(d).all() or np.any(np.linalg.norm(d, axis=-1) < 0.99):
        raise ValueError("Invalid scalp direction")
    axis = unit(d[..., [0, 2]])
    axis = np.where(np.linalg.norm(axis, axis=-1, keepdims=True) < 0.5, [1, 0], axis)
    return 0.5 + 0.5 * np.sqrt(np.clip((1 + d[..., 1:2]) / 2, 0, 1)) * axis


def darboux(normals, preferred):
    """Right-handed row frames (tangent, binormal, outward normal)."""
    n = unit(np.asarray(normals, float))
    if np.any(np.linalg.norm(n, axis=-1) < 0.99):
        raise ValueError("Degenerate normal")
    t = np.broadcast_to(preferred, n.shape)
    u = t - n * (n * t).sum(-1, keepdims=True)
    alt = np.eye(3)[np.argmin(abs(n), axis=-1)]
    u = np.where(np.linalg.norm(u, axis=-1, keepdims=True) < 1.0e-8, alt, u)
    b = unit(np.cross(n, u))
    return np.stack([np.cross(b, n), b, n], axis=-2)


def jacobian(vertices, triangles, uv):
    """Piecewise linear dX/dUV and surface area per unit chart area."""
    xyz = np.diff(vertices[triangles][:, [0, 1, 0, 2]], axis=1)[:, ::2]
    st = np.diff(uv[triangles][:, [0, 1, 0, 2]], axis=1)[:, ::2]
    if np.any(abs(np.linalg.det(st)) < 1.0e-14):
        raise ValueError("Degenerate chart face")
    j = np.linalg.solve(st, xyz)
    density = np.linalg.norm(np.cross(j[:, 0], j[:, 1]), axis=1)
    return j, density


@dataclass(frozen=True)
class Follicles:
    face: np.ndarray
    bary: np.ndarray

    def resolve(self, vertices, triangles):
        return np.einsum("ijk,ij->ik", vertices[triangles[self.face]], self.bary)


def follicles(vertices, triangles, uv, eligible, count, rng):
    """Sample chart triangles by physical area once, then persist face and bary."""
    ids = np.flatnonzero(eligible)
    tri = triangles[ids]
    _, density = jacobian(vertices, tri, uv)
    chart = uv[tri]
    weight = density * abs(np.linalg.det(chart[:, 1:] - chart[:, :1]))
    if not weight.sum() > 0:
        raise ValueError("No supported scalp area")
    face = rng.choice(ids, count, p=weight / weight.sum())
    return Follicles(face, rng.dirichlet(np.ones(3), count))


def root_cap(vertices, triangles, inside, fade_mm):
    """Shortest edge distance into the cap. Outside vertices have zero tint."""
    if fade_mm <= 0:
        raise ValueError("Fade must be positive")
    edge = np.unique(
        np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    a, b = edge.T
    length = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    graph = coo_matrix((length, (a, b)), shape=(len(vertices),) * 2).tocsr()
    edge_seeds = np.flatnonzero(~np.asarray(inside, bool))
    if not len(edge_seeds):
        return np.ones(len(vertices))
    dist = dijkstra(
        graph, directed=False, indices=edge_seeds, min_only=True, limit=fade_mm
    )
    u = (dist / fade_mm).clip(0, 1)
    return u * u * (3 - 2 * u)


def scalp_face_lift(triangles, signed_distance, clearance=0.0, depth=5):
    """Upper bound on each triangle's clearance deficit for a 1-Lipschitz SDF.

    Subdivide ambiguous faces only. A displacement still requires retesting
    on the deformed surface. Positive signed distance means exterior.
    """
    tri = np.asarray(triangles, float)
    ids = np.arange(len(tri))
    result = np.zeros(len(ids))
    if depth < 0:
        raise ValueError("Negative subdivision depth")
    for level in range(depth + 1):
        c = tri.mean(1)
        radius = np.linalg.norm(tri - c[:, None], axis=2).max(1)
        gap = clearance + radius - np.asarray(signed_distance(c))
        if not np.isfinite(gap).all():
            raise ValueError("Invalid distance")
        active = gap > 0
        if level == depth or not active.any():
            np.maximum.at(result, ids, gap)
            break
        a, b, c = tri[active].transpose(1, 0, 2)
        u, v, w = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = (
            np.stack([[a, u, w], [u, b, v], [w, v, c], [u, v, w]], axis=0)
            .transpose(0, 2, 1, 3)
            .reshape(-1, 3, 3)
        )
        ids = np.tile(ids[active], 4)
    return result
