"""Attribute calibrated hair, skin and free-space rays to the contributing splats."""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .config import domain, ear_weights
from .fiber_sensor import background, exposure, still_hair, training_palette
from .raycast import EmbreeScene, TriangleMesh, cast
from .strand_binding import frame, triangle_feet


def brow_faces(mesh):
    """Optional eyebrow labels distinguish natural facial hair from scalp hair."""
    triangles = mesh["triangles"]
    brows = np.zeros(len(triangles), bool)
    if "group_names" in mesh:
        for name, weights in zip(mesh["group_names"], mesh["groups"], strict=True):
            if name in {
                "brows",
                "left_brow_region",
                "middle_brow_region",
                "right_brow_region",
            }:
                brows |= np.asarray(weights)[triangles].mean(1) > 0.1
    return brows


class HostDepth:
    """Pinna labels follow actual pixel hits, including curls far from the ear."""

    def __init__(self, mesh):
        triangles = np.asarray(mesh["triangles"], dtype=np.int32)
        self.scene = EmbreeScene()
        self.handle = TriangleMesh(
            self.scene,
            np.ascontiguousarray(mesh["vertices"], "f4"),
            np.ascontiguousarray(triangles),
        )
        self.ears = ear_weights(mesh)[triangles].mean(1)
        self.brows = brow_faces(mesh)

    def __call__(self, w, k, size, *, with_brows=False):
        h, b = size
        depth = np.full(size, np.inf, "f4")
        ears = np.zeros(size, "f4")
        brows = np.zeros(size, bool) if with_brows else None
        origin = -w[:3, 3] @ w[:3, :3]
        rays = (np.linalg.inv(k).T @ w[:3, :3]).astype("f4")
        for row in range(0, h, 128):
            end = min(row + 128, h)
            v, u = np.mgrid[row:end, :b]
            coords = np.column_stack(
                (u.ravel() + 0.5, v.ravel() + 0.5, np.ones(u.size))
            ).astype("f4")
            vectors = coords @ rays
            hit, _, z = cast(
                self.scene, np.broadcast_to(origin, vectors.shape), vectors
            )
            depth[row:end] = np.where(hit < 0, np.inf, z).reshape(end - row, b)
            ears[row:end] = np.where(hit < 0, 0, self.ears[hit]).reshape(end - row, b)
            if with_brows:
                brows[row:end] = ((hit >= 0) & self.brows[hit]).reshape(end - row, b)
        if with_brows:
            return depth, ears, brows
        return depth, ears


@njit(nogil=True)
def _integrate(
    order,
    camera,
    cov,
    opacity,
    k,
    basis,
    pixels,
    depth,
    pinna,
    mask_only=False,
):
    """Front-to-back adjoint of RGB compositing, evaluated in depth order.

    Return mass, hair coverage, visible background, ear overlap and the
    three weighted line tensor channels. The ellipse is visited scan line
    by scan line. Its minor footprint is filtered with pixel covariance.
    """
    height, width = depth.shape
    transmission = np.ones((height, width), np.float32)
    result = np.zeros((0 if mask_only else len(camera), 7), np.float32)
    dx = np.empty(3, np.float64)
    dy = np.empty(3, np.float64)
    for idx in order:
        z = camera[idx, 2]
        if z <= 0.01 or opacity[idx] <= 0:
            continue
        x = camera[idx, 0] / z
        y = camera[idx, 1] / z
        uq = k[0, 0] * x + k[0, 1] * y
        vq = k[1, 0] * x + k[1, 1] * y
        u = uq + k[0, 2] - 0.5
        v = vq + k[1, 2] - 0.5
        for j in range(3):
            dx[j] = (
                k[0, 0] * basis[0, j] + k[0, 1] * basis[1, j] - uq * basis[2, j]
            ) / z
            dy[j] = (
                k[1, 0] * basis[0, j] + k[1, 1] * basis[1, j] - vq * basis[2, j]
            ) / z
        a, b, c = 0.0, 0.0, 0.0
        for j in range(3):
            for l in range(3):
                a += dx[j] * cov[idx, j, l] * dx[l]
                b += dx[j] * cov[idx, j, l] * dy[l]
                c += dy[j] * cov[idx, j, l] * dy[l]
        det0 = a * c - b * b
        if det0 <= 0:
            continue
        a += 0.3
        c += 0.3
        det = a * c - b * b
        peak = opacity[idx] * math.sqrt(det0 / det)
        if peak <= 1e-5:
            continue
        # Bound optical tails and include very faint transmitted filaments.
        support = min(12.25, 2 * math.log(peak / 1e-5))
        extent = math.sqrt(c * support)
        begin = max(0, math.ceil(v - extent))
        end = min(height - 1, math.floor(v + extent))
        for row in range(begin, end + 1):
            off = row - v
            center = u + (b / c) * off
            row_cost = off * off / c
            radius = math.sqrt(max(0.0, (support - row_cost) * det / c))
            first = max(0, math.ceil(center - radius))
            last = min(width - 1, math.floor(center + radius))
            for col in range(first, last + 1):
                t = transmission[row, col]
                if t <= 1e-4 or z > depth[row, col] + 0.8:
                    continue
                cost = row_cost + (col - center) ** 2 * c / det
                weight = t * min(0.999, peak * math.exp(-0.5 * cost))
                transmission[row, col] -= weight
                if mask_only:
                    continue
                result[idx, 0] += weight
                result[idx, 1] += weight * pixels[row, col, 0]
                if math.isinf(depth[row, col]):
                    result[idx, 2] += weight * pixels[row, col, 1]
                result[idx, 3] += weight * pinna[row, col]
                for j in range(3):
                    result[idx, 4 + j] += weight * pixels[row, col, 2 + j]
    return transmission if mask_only else result


class HairSupport:
    """Keep skin features out of automatic rod mattes without clipping free wisps."""

    def __init__(self, splats, growth, brows=None):
        self.x = splats["x"]
        self.cov = splats["cov"]
        self.opacity = splats["opacity"]
        self.order = np.arange(len(self.x))
        self.growth = growth
        self.brows = brows
        self.ridges = None
        if "dark_ridge" in splats:
            from .dark_ridges import ridge_rows

            self.ridges = np.flatnonzero(ridge_rows(splats))

    def restore(self, w, k, depth, triangle, rgb, hair):
        """Return measured dark lines only where recovered strands cover skin."""
        if self.ridges is None or not len(self.ridges):
            return hair
        from .fiber_sensor import line_signal

        # A ridge can be pale relative to the automatic key. Its own
        # foreground must still be dark relative to both sides of the fiber.
        camera = self.x @ w[:3, :3].T + w[:3, 3]
        t = _integrate(
            self.ridges,
            camera,
            self.cov,
            self.opacity,
            k,
            w[:3, :3],
            np.empty((0, 0, 5), "f4"),
            depth,
            np.empty((0, 0), "f4"),
            True,
        )
        visible = (triangle >= 0) & (t < 1)
        if self.brows is not None:
            visible &= ~self.brows[triangle]
        if not visible.any():
            return hair
        _, _, ridge = line_signal(rgb, np.zeros_like(hair))
        return np.maximum(hair, visible * (1 - t) * ridge)

    def __call__(self, w, k, depth, triangle, hair):
        import cv2

        # A dark pupil, nostril or brow can pass a color key. Restrict that
        # key only *on skin outside the scalp*. Keep the free silhouette
        # and any area near a visible projected curl, including the ears.
        skin = (triangle >= 0) & ~self.growth[triangle] & (hair > 0)
        if not skin.any():
            return hair
        camera = self.x @ w[:3, :3].T + w[:3, 3]
        # Only total transmittance is required here, so no depth sort.
        t = _integrate(
            self.order,
            camera,
            self.cov,
            self.opacity,
            k,
            w[:3, :3],
            np.empty((0, 0, 5), "f4"),
            depth,
            np.empty((0, 0), "f4"),
            True,
        )
        distance = cv2.distanceTransform(np.uint8(t > 0.996), cv2.DIST_L2, 3)
        mm = distance[skin] * depth[skin] / np.sqrt(k[0, 0] * k[1, 1])
        cleaned = hair.copy()
        cleaned[skin] *= np.clip((4.5 - mm) / 2.5, 0, 1)
        if self.brows is not None:
            # The key is unreliable on actual eyebrow hair. Require a lock
            # with two optical depths of support in the vicinity. A fringe
            # can still hang in front of a brow, from either camera side.
            brow = skin & self.brows[triangle]
            if brow.any():
                core = cv2.distanceTransform(np.uint8(t > math.exp(-2)), cv2.DIST_L2, 3)
                distance_mm = core[brow] * depth[brow] / np.sqrt(k[0, 0] * k[1, 1])
                cleaned[brow] *= np.clip((3 - distance_mm) / 2, 0, 1)
        # A faint isolated shadow may still be close to a curl. Hysteresis
        # keeps the entire thin end if it touches a solid lock, the scalp,
        # a high-opacity fiber projection or the free silhouette.
        positive = cleaned > 0
        count, labels = cv2.connectedComponents(positive.astype("u1"))
        evidence = ~skin | (cleaned > 0.6) | (t < 0.10)
        supported = np.zeros(count, bool)
        supported[labels[evidence & positive]] = True
        cleaned[skin & ~supported[labels]] = 0
        return cleaned


def ordered_votes(splats, w, k, pixels, depth, ears):
    """Integrate projected anisotropic Gaussians through the entire cloud."""
    x, cov, a = (np.asarray(splats[key]) for key in ("x", "cov", "opacity"))
    if (
        x.shape != (len(x), 3)
        or cov.shape != (len(x), 3, 3)
        or a.shape != (len(x),)
        or depth.ndim != 2
        or depth.shape != ears.shape
        or pixels.shape != (*depth.shape, 5)
        or w.shape not in ((3, 4), (4, 4))
        or k.shape != (3, 3)
        or not (np.isfinite(x).all() and np.isfinite(cov).all())
        or not ((a >= 0) & (a <= 1)).all()
    ):
        raise ValueError(
            "Expected finite splats and an aligned calibrated depth sensor"
        )
    camera = x @ w[:3, :3].T + w[:3, 3]
    order = np.argsort(camera[:, 2], kind="stable")
    return _integrate(order, camera, cov, a, k, w[:3, :3], pixels, depth, ears)


def interpretation_planes(points, w, k, signal):
    """Lift an unoriented line distribution to world-space plane constraints."""
    # For a gradient n perpendicular to the fiber, n.T J t = 0, where
    # J is the pinhole Jacobian and t is the unknown world-space tangent.
    q = points @ w[:3, :3].T + w[:3, 3]
    uv = q[:, :2] / np.maximum(q[:, 2:], 0.01)
    j = np.broadcast_to(w[:2, :3], (len(points), 2, 3)) - uv[:, :, None] * w[2, :3]
    j = (k[:2, :2] / np.mean([k[0, 0], k[1, 1]])) @ j
    a, b, total = signal.T
    # Normal and tangent have opposite double angles. A crossing with
    # incoherent votes cannot contribute a single reliable plane.
    norm = np.hypot(a, b)
    reliability = np.clip(norm / np.maximum(total, 1e-8), 0, 1)
    tensor = np.stack((total - a, -b, -b, total + a), 1).reshape(-1, 2, 2)
    matrix = j.transpose(0, 2, 1) @ tensor @ j
    rows, cols = np.triu_indices(3)
    return 0.5 * reliability[:, None] * matrix[:, rows, cols]


def ownership(splats, support, near_skin, distance, swatch, *, dark):
    """Choose a hair-only optical field. The head and source field are immutable.

    Separate the swept-away ear close-up from the orbit. It can supply
    positive fiber directions, but cannot vote against a curl in the orbit.
    """
    mass, hair, wall, ear, views, line = support.T
    safe = np.maximum(mass, 1e-6)
    hair, wall, ear, line = hair / safe, wall / safe, ear / safe, line / safe
    rgb = np.clip(np.asarray(splats["rgb"], float), 0, 1)
    painted = np.max(abs(rgb - swatch), axis=1) < 0.12
    if dark:
        # Very light neutral DC is also suspect when saturation in the fit
        # has driven it beyond the measured studio color.
        painted |= (rgb.mean(1) > 0.58) & (np.ptp(rgb, axis=1) < 0.12)
    fringe = np.asarray(splats.get("fringe_fraction", np.zeros(len(rgb))))
    samples = np.asarray(splats.get("fringe_views", np.zeros(len(rgb))))
    if (
        fringe.shape != mass.shape
        or samples.shape != mass.shape
        or not ((fringe >= 0) & (fringe <= 1)).all()
        or not ((samples >= 0) & np.isfinite(samples)).all()
    ):
        raise ValueError("Invalid upstream fringe evidence")
    curl = (views >= 2) & (hair >= 0.55) & (line > 0.035)
    # Exterior support alone also describes a real flyaway. Require our
    # independent backdrop evidence before using an upstream estimate.
    corroborated = (samples >= 2) & (wall > 0.12) & ~curl
    wall = np.maximum(wall, np.where(corroborated, fringe, 0))
    contaminated = (wall > 0.55) | (painted & ((wall > 0.10) | (ear > 0.01)) & ~curl)
    if dark:
        contaminated |= painted & ((hair < 0.72) | (ear > 0.01))
    # Tissue in the close shell needs stronger support. Keep physically
    # separate dark strands in front of the pinna and near the hairline.
    threshold = 0.31 + 0.21 * near_skin + 0.10 * (ear > 0.08)
    visible = (mass > 0.002) & (views >= 1) & ((hair >= threshold) | curl)
    exterior = (distance > -1.5) & ~contaminated
    keep = visible & exterior
    core = np.zeros(len(mass), bool)
    # Only carry hidden density across small gaps inside an observed lock.
    # Never propagate background-colored slivers or buried second surfaces.
    if keep.any():
        candidate = exterior & ~keep & ~painted & (distance > 1.5) & (mass < 0.002)
        if dark:
            candidate &= rgb.mean(1) < 0.31
        if candidate.any():
            x = splats["x"]
            core[candidate] = cKDTree(x[keep]).query(x[candidate], workers=2)[0] < 3.0
    return keep | core, {
        "visible": int(keep.sum()),
        "occluded_core": int(core.sum()),
        "ear_overlaps": int((ear > 0.01).sum()),
        "ear_curls": int((keep & (ear > 0.01)).sum()),
        "pale_ear_rejected": int((painted & (ear > 0.01) & ~keep & ~core).sum()),
    }


def rooted_support(mesh, x, host_id, distance, keep):
    """Exclude isolated skin detail without trimming a connected falling lock."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    vertices, eligible = domain(mesh)
    skin = mesh["vertices"][vertices]
    scale = max(np.ptp(skin[:, 0]) / 146.0, 0.05)
    # Skin texture can be optically dark (nostrils, lip seam, pupils).
    # Require separation from that surface away from the growth band.
    rows = np.flatnonzero(keep)
    if not len(rows):
        return keep
    distance_to_root = cKDTree(skin).query(x[rows], workers=2)[0]
    close = distance_to_root < 9 * scale
    seated = eligible[host_id[rows]]
    allowed = seated | close | (distance[rows] > 1.15 * scale)
    rows, anchored = rows[allowed], (seated | close)[allowed]
    if not len(rows):
        return np.zeros(len(x), bool)
    # Cell adjacency bounds the memory cost on dense splat fields.
    cells, inverse = np.unique(
        np.floor(x[rows] / (2.8 * scale)).astype(int), axis=0, return_inverse=True
    )
    inverse = inverse.ravel()
    # Use observed centroids. A regularly spaced set of stations can
    # straddle a bin and otherwise disconnect at each skipped cell.
    centers = np.column_stack(
        [np.bincount(inverse, weights=coord) for coord in x[rows].T]
    )
    centers /= np.bincount(inverse)[:, None]
    pairs = cKDTree(centers).query_pairs(4.4 * scale, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(cells), len(cells)))
    label = connected_components(graph, directed=False)[1][inverse]
    rooted = np.zeros(len(x), bool)
    rooted[rows] = np.isin(label, np.unique(label[anchored]))
    return rooted


def separate(capture, mesh, splats, rows, probe, *, recover_dark_strands=False):
    """Measure the orbit first, then fuse native-resolution hair sensors."""
    from .flow import spread

    indices = np.asarray(rows, dtype=int)
    if not len(indices) or not set(indices).issubset(splats["train"]):
        raise ValueError("Hair separation needs training cameras")
    host = HostDepth(mesh)
    x = splats["x"]
    planes = np.zeros((len(x), 6), "f4")
    support = np.zeros((len(x), 6), "f4")
    ridges = None
    if recover_dark_strands:
        from .dark_ridges import DarkRidges

        if capture.mode != "dark" or len(indices) != len(np.unique(indices)):
            raise ValueError(
                "Dark strand recovery requires distinct dark-key training views"
            )
        ridges = DarkRidges(len(x))
    swatches = []
    stills = capture.stills
    palette = training_palette(capture, indices[:12]) if stills else None

    def sense(rgb, alpha, w, k, share, bg, *, still=False):
        pixels, stride = exposure(rgb, alpha, bg)
        key = np.asarray(k, "f4").copy()
        key[:2] /= stride
        w = np.asarray(w, "f4")
        z, ears = host(w, key, pixels.shape[:2])
        votes = ordered_votes(splats, w, key, pixels, z, ears)
        amount, hair, _wall, _ear, a, b, confidence = votes.T
        # Cap influence from a large footprint. Keep the integrated
        # transmittance weighting for small or partially occluded samples.
        weight = share / (1 + 0.49 * amount)
        if not still:
            support[:, :4] += votes[:, :4] * weight[:, None]
            support[:, 4] += (amount > 0.0004) & (hair > amount * 0.3)
            support[:, 5] += np.hypot(a, b) * weight
            if ridges is not None:
                ridges.observe(splats, w, key, rgb, alpha, bg, z, ears, weight)
        active = (confidence > 1e-5) & (amount > 0.0001)
        if active.any():
            local = interpretation_planes(x[active], w, key, votes[active, 4:])
            planes[active] += local * weight[active, None]
        return int(active.sum())

    for i, share in zip(indices, spread(capture.W[indices]), strict=True):
        rgb = capture.frames[i]
        alpha = capture.observation(i)[1]
        bg = background(rgb, capture.options.get("background"))
        swatches.append(bg)
        sense(rgb, alpha, capture.W[i], capture.K[i], share, bg)

    raw = np.asarray(splats["x"])
    v, t = mesh["vertices"], mesh["triangles"]
    host_id = probe.query(v * 0.001, t, raw[:, None] * 0.001)[:, 0]
    faces = v[t[host_id]]
    foot, _ = triangle_feet(raw, faces)
    delta = raw - foot
    distance = np.linalg.norm(delta, axis=1) * np.sign(
        np.sum(delta * frame(faces)[:, 2], 1)
    )
    skin = (abs(distance) < 2.5) & ~domain(mesh)[1][host_id]
    keep, stats = ownership(
        splats,
        support,
        skin,
        distance,
        np.median(swatches, axis=0) / 255,
        dark=capture.mode == "dark",
    )
    connected = rooted_support(mesh, x, host_id, distance, keep)
    stats["detached_or_tissue"] = int((keep & ~connected).sum())
    keep = connected
    if not keep.any():
        raise ValueError(
            "No exterior hair support. Check mesh alignment and hair masks."
        )
    if ridges is not None:
        added = ridges.extensions(
            mesh, host.brows, splats, support, host_id, distance, keep
        )
        planes[added] = ridges.planes[added]
        stats["dark_ridge_added"] = int(added.sum())
        keep |= added
    stats["ear_curls"] = int((keep & (support[:, 3] > 0.01 * support[:, 0])).sum())
    stats["stills"] = {}
    # Independent orientation votes. A photographic part may be exposed
    # in a macro while loose curls overlap that region in the orbit.
    orbit = planes[keep].copy()
    planes.fill(0)
    for still in stills:
        rgb, matte = still.read()
        alpha = still_hair(
            rgb,
            matte,
            still.tags,
            capture.mode,
            palette,
            capture.options.get("tolerance", 55),
        )
        n = sense(
            rgb, alpha, still.W, still.K, still.weight, background(rgb), still=True
        )
        stats["stills"][still.id] = n
    out = {key: splats[key][keep] for key in ("x", "cov", "opacity", "rgb")}
    out.update(
        train=splats["train"],
        raw_index=np.flatnonzero(keep),
        orbit_planes=orbit,
        still_planes=planes[keep],
    )
    if "source_index" in splats:
        out["source_index"] = splats["source_index"][keep]
    if ridges is not None:
        out["dark_ridge"] = added[keep]
    stats.update(input=len(x), retained=int(keep.sum()), cameras=indices.tolist())
    return out, stats
