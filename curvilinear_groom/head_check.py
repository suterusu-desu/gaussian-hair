"""Depth of a head mesh as seen by calibrated cameras."""

import numpy as np


def depths(vertices, triangles):
    """Function returning the depth image of a mesh for one camera."""
    from .raycast import EmbreeScene, TriangleMesh, cast

    host = EmbreeScene()
    handle = TriangleMesh(host, np.asarray(vertices, "f4"), np.asarray(triangles, "i4"))

    def image(W, K, shape, _keep=handle):
        h, w = shape
        u, r = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        ray = np.stack((u.ravel(), r.ravel(), np.ones(u.size)), 1)
        ray = (ray @ np.linalg.inv(K).T @ W[:3, :3]).astype("f4")
        eye = np.broadcast_to((-W[:3, 3] @ W[:3, :3]).astype("f4"), ray.shape)
        hit, _, z = cast(host, eye, ray)
        return np.where(hit >= 0, z, np.inf).reshape(h, w)

    return image
