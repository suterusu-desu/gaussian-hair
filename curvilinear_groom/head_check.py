"""Compare the supplied head with bare skin in the Gaussian capture.

Every root and every contact is measured against the head mesh. If that mesh
is shifted, scaled or has another face, the solver cannot notice: it would
grow hair from the wrong skin. Check the agreement before solving.
"""

import warnings

import numpy as np

LIMIT_MM = 2.0
SEVERE_MM = 3.0


class HeadMismatch(UserWarning):
    """The head mesh and the captured skin disagree."""


def skin_points(archive):
    """Confident non-hair Gaussian centers, or None without a skin label.

    Label Gaussians with a boolean `skin` array next to `x`. Hair-only fields
    cannot answer this question.
    """
    x = np.asarray(archive["x"], float)
    if "skin" in archive:
        keep = np.asarray(archive["skin"], bool)
        if keep.shape != (len(x),):
            raise ValueError("Expected one skin label for each Gaussian")
    else:
        return None
    if "opacity" in archive:
        keep = keep & (np.asarray(archive["opacity"]).ravel() > 0.5)
    return x[keep & np.isfinite(x).all(1)]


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


def exposed_skin(archive, capture, mesh, rows, *, near=6.0, views=3):
    """Skin centers of a whole-scene field, found with the training mattes.

    Keep opaque centers in front of the head that several cameras see outside
    the hair, around the face and ears. Clothing lies below that range. A
    hair-only field leaves just a few strays, which are no evidence: None.
    """
    import cv2

    from .config import domain

    x = np.asarray(archive["x"], float)
    keep = np.isfinite(x).all(1)
    if "opacity" in archive:
        keep &= np.asarray(archive["opacity"]).ravel() > 0.5
    v, t = mesh["vertices"], mesh["triangles"]
    allowed = domain(mesh)[1]
    top, bottom = v[t[allowed]][..., 1].min(), v[t[allowed]][..., 1].max()
    keep &= (x[:, 1] > top) & (x[:, 1] < bottom)
    index = np.flatnonzero(keep)
    p = x[index]
    clear, covered = np.zeros(len(p), int), np.zeros(len(p), int)
    depth = depths(v, t)
    for i in rows:
        h, w = capture.frames.shape[1:3]
        W, K = np.asarray(capture.W[i], float), np.asarray(capture.K[i], float)
        q = p @ W[:3, :3].T + W[:3, 3]
        uv = np.round((q @ K.T)[:, :2] / q[:, 2:].clip(1e-3)).astype(int)
        inside = ((uv >= 0) & (uv < [w, h])).all(1) & (q[:, 2] > 1)
        a, b = uv.clip(0, [w - 1, h - 1]).T
        wall = depth(W, K, (h, w))
        # The mesh may be wrong by a few mm, but it still hides the far side.
        front = inside & (q[:, 2] < np.minimum(wall[b, a], 1e5) + 4 * near)
        hair = np.asarray(capture.observation(i)[1], "f4")
        grown = cv2.dilate(hair, np.ones((9, 9), "u1"))[b, a]
        body = cv2.dilate((wall < 1e5).astype("u1"), np.ones((9, 9), "u1"))[b, a]
        clear += front & (grown < 0.02) & (body > 0)
        covered += front & (hair[b, a] > 0.5)
    skin = p[(clear >= views) & (covered == 0)]
    return skin if len(skin) >= max(300, 0.05 * len(p)) else None


def offsets(points, vertices, triangles, probe, reach):
    """Signed distance to the surface and the normal below each point.

    Points whose foot lies on an open border are left out, the captured skin
    may continue where the mesh ends.
    """
    from .strand_binding import triangle_feet

    v = np.asarray(vertices, float)
    t = np.asarray(triangles)
    face = probe.query(v * 0.001, t, points[None] * 0.001)[0]
    feet = triangle_feet(points, v[t[face]])[0]
    cross = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    normal = cross / np.linalg.norm(cross, axis=1, keepdims=True).clip(1e-12)
    gap = points - feet
    signed = (gap * normal[face]).sum(1)
    distance = np.linalg.norm(gap, axis=1)
    # Away from edges and borders the shortest path is along the normal.
    direct = abs(signed) > 0.8 * distance - 1e-6
    keep = direct & (distance < reach)
    return signed[keep], normal[face][keep]


def alignment(points, vertices, triangles, probe, *, reach=15.0, count=12000, seed=19):
    """Typical disagreement in mm and the rigid shift that would reduce it."""
    points = np.asarray(points, float)
    if len(points) > count:
        points = points[np.random.default_rng(seed).permutation(len(points))[:count]]
    if len(points) < 100:
        return None
    signed, normal = offsets(points, vertices, triangles, probe, reach)
    if len(signed) < 100:
        return {
            "points": len(signed),
            "median_mm": float("inf"),
            "p90_mm": float("inf"),
            "shift_mm": None,
        }
    # Robust least squares for one translation of the mesh.
    weight = np.ones(len(signed))
    shift = np.zeros(3)
    for _ in range(12):
        a = normal * weight[:, None]
        shift = np.linalg.solve(a.T @ normal + 1e-3 * np.eye(3), a.T @ signed)
        left = abs(signed - normal @ shift)
        weight = 1 / np.maximum(left, 0.3)
    return {
        "points": len(signed),
        "median_mm": float(np.median(abs(signed))),
        "p90_mm": float(np.percentile(abs(signed), 90)),
        "shift_mm": shift.tolist(),
        "after_shift_mm": float(np.median(left)),
    }


def check(points, vertices, triangles, probe, *, limit=LIMIT_MM):
    """Report the agreement and warn when it is worse than `limit` mm."""
    found = None
    if points is not None:
        found = alignment(points, vertices, triangles, probe)
    if found is None:
        return {"checked": False, "reason": "The Gaussian field holds no bare skin"}
    found |= {"checked": True, "limit_mm": limit, "agrees": found["median_mm"] <= limit}
    if not found["agrees"]:
        grade = "badly " if found["median_mm"] > max(limit, SEVERE_MM) else ""
        hint = ""
        if found["shift_mm"] is not None:
            x, y, z = found["shift_mm"]
            hint = (
                f" Moving the mesh by ({x:.1f}, {y:.1f}, {z:.1f}) mm"
                f" would leave {found['after_shift_mm']:.1f} mm."
            )
        warnings.warn(
            f"The head mesh {grade}disagrees with the captured skin by"
            f" {found['median_mm']:.1f} mm (limit {limit:g} mm). Hair roots follow"
            f" the mesh, so register it to the capture first.{hint}",
            HeadMismatch,
            stacklevel=2,
        )
    return found
