"""Local baby hairs, interleaved part seats, and curved silhouette tips."""

import numpy as np
from scipy.spatial import cKDTree

from .optical_depth import ease, unit
from .raycast import cast
from .rod_geometry import respace, smooth, upsample


def tangent_plane(a, n):
    return a - np.sum(a * n, axis=-1, keepdims=True) * n


def fringe_geometry(host, chart, rng, count, stations, *, curly):
    """Area sample an eligible fringe. Trace a shallow arc over the curved host.

    The forehead and temples use the tangent of the local mask boundary. A
    short underlayer at the part closes gaps between observable outer curls.
    Length and lift vary independently, without changing the scalp shader.
    """
    x = host.centers
    side = abs(host.side(x))
    gap = chart.edge.query(x)[0]
    front = (x[:, 2] < host.center[2]) & (x[:, 1] < host.center[1] + 0.29 * host.width)
    rim = ease((8 - gap) / 6) * front
    proximity = ease((0.31 * host.width - side) / (0.23 * host.width))
    if curly:
        # The two shorter front fans and the temple down-sweep can
        # expose a small patch between their attachment footprints.
        weight = (
            rim * (0.35 + 1.6 * proximity)
            + 2.4 * ease((14 - side) / 9) * ease((41 - gap) / 15) * front
        )
        flank = (abs(x[:, 0] - host.center[0]) > 0.37 * host.width) & (
            x[:, 1] > host.center[1] - 0.08 * host.width
        )
        weight += 3.5 * (flank & front) * ease((12 - gap) / 8)
    else:
        weight = rim * (0.055 + proximity**2)
    weight *= host.area
    if not count or weight.sum() <= 0:
        return None
    i = rng.choice(len(x), count, p=weight / weight.sum())
    face = host.eligible[i]
    bary = rng.dirichlet(np.ones(3), count).astype("f")
    root = np.einsum("bi,bij->bj", bary, host.v[host.t[face]])
    n = host.normals(face)
    # A chord between opposite ends of the local boundary window avoids
    # inheriting facet noise and follows a receding hairline into a temple.
    near = chart.boundary[
        chart.edge.query(root, k=min(13, len(chart.boundary)))[1].reshape(count, -1)
    ]
    center = near.mean(1)
    q = near - center[:, None]
    along = np.linalg.eigh(q.transpose(0, 2, 1) @ q)[1][:, :, -1]
    sign = np.sign(host.side(root))
    toward_ear = np.column_stack((sign, np.full(count, 0.63), np.full(count, 0.5)))
    along = unit(tangent_plane(along, n))
    along *= np.where((along * toward_ear).sum(1) < 0, -1, 1)[:, None]
    inward = np.cross(n, along)
    inward *= np.where(((root - center) * inward).sum(1) < 0, -1, 1)[:, None]

    depth = np.linalg.norm(root - center, axis=1)
    temple = ease((abs(root[:, 0] - host.center[0]) / host.width - 0.32) / 0.15)
    under = depth > 7
    if curly:
        # A broken, curly part closes with short hairs below the top sheet. A
        # combed part stays open and each bank keeps its own undergrowth.
        across = under & (rng.random(count) < 0.72) & (abs(host.side(root)) < 14)
        along[across] *= -1
    low = rng.uniform(12, 26, count) + 9 * temple
    length = np.where(under, rng.uniform(18, 39, count), low)
    if curly:
        down = unit(tangent_plane(np.broadcast_to([0.0, 1.0, 0.0], root.shape), n))
        along = unit(along + (temple * 1.8)[:, None] * down)
    pitch = np.deg2rad(rng.uniform(20, 38, count))
    out = (rng.uniform(-0.58, 0.53, count) - 0.30 * temple) * ease((7 - depth) / 5)
    turn = rng.uniform(0.3, 1.32, count) - 0.65 * under
    if not curly:
        # Feather the front opening with a few flyaways curving out onto
        # the brow and away from the square growth boundary.
        veil = ease((8 - depth) / 6) * ease((26 - abs(host.side(root))) / 16)
        veil *= rng.random(count) < 0.78
        # Stagger the baby hairs so the opening thins out instead of ending.
        length += (rng.uniform(-6, 9, count) + 2) * veil
        out += rng.uniform(0.65, 1.25, count) * veil
        turn -= 0.78 * veil
    if curly:
        length += 9 * temple
        turn -= 0.67 * temple
        # At the anterior end of the ear the edge stops at the temple.
        # Release a graded fan into gravity here, in front of the pinna.
        low = (root[:, 1] - host.center[1]) / host.width
        sideburn = temple * ease((low + 0.17) / 0.12)
        sideburn *= ease(((host.center[2] - root[:, 2]) / host.width - 0.07) / 0.1)
        down = unit(tangent_plane(np.broadcast_to([0.0, 1.0, -0.08], n.shape), n))
        along = unit(along * (1 - sideburn[:, None]) + down * sideburn[:, None])
        length += sideburn * rng.uniform(11, 28, count)
        turn = (1 - sideburn) * turn + sideburn * rng.normal(0, 0.09, count)
        out *= 1 - 0.64 * sideburn
        # Vary curl as a function of the root row, adding a shallow
        # bend toward the cheek before a loose return toward the ear.
        anterior = unit(tangent_plane(np.broadcast_to([0.0, 0.0, -1.0], n.shape), n))
        along = unit(along - (0.24 * sideburn)[:, None] * anterior)
    t = np.linspace(0, 1, 17)[None]
    u = length[:, None] * t
    # Leave the edge, then turn back into the neighboring measured lock.
    a = u * (1 - 0.24 * t**2)
    b = u * (turn[:, None] * t - out[:, None] * (1 - 1.25 * t))
    surface = (
        root[:, None] + a[..., None] * along[:, None] + b[..., None] * inward[:, None]
    )
    if curly:
        ripple = 0.14 * rng.normal(size=(count, 1)) + 0.28
        hook = (u * sideburn[:, None]) * (ripple * t + 0.25 * ease((t - 0.4) / 0.5))
        surface += hook[..., None] * anterior[:, None]
    # Reproject a sparse path onto the skin and fair before adding the lift.
    ray = np.broadcast_to(n[:, None], surface.shape).reshape(-1, 3)
    tri, _, dist = cast(host.scene, surface.reshape(-1, 3) + 12 * ray, -ray)
    depth = np.where((tri >= 0) & (abs(dist - 12) < 11), 12 - dist, 0).reshape(u.shape)
    depth[:, 0] = 0
    surface += depth[..., None] * n[:, None]
    height = rng.uniform(1.35, 5.7, (count, 1)) + 1.25 * under[:, None]
    if curly:
        height += 2.8 * sideburn[:, None]
    lift = height * (1 - np.exp(-u * np.tan(pitch[:, None]) / height))
    lift *= 1 - 0.35 * ease((t - 0.55) / 0.45)
    p = smooth(surface + lift[..., None] * n[:, None], 1.04)
    p = respace(upsample(p, stations), stations).astype("f")
    p[:, 0] = root
    return face, bary, p


def seat_nearby(roots, guides, *, capacity=5):
    """Associate fine roots with nearby guide arclines at bounded multiplicity."""
    tree = cKDTree(guides)
    d, indices = tree.query(roots, k=list(range(1, min(48, len(guides)) + 1)))
    free = np.full(len(guides), capacity, int)
    owner = np.full(len(roots), -1, int)
    for i in np.argsort(d[:, 0]):
        ok = (free[indices[i]] > 0) & (d[i] < 22)
        if ok.any():
            owner[i] = indices[i, ok.argmax()]
            free[owner[i]] -= 1
    return owner


def curl_tips(host, chart, p, rng, *, views=None, copies=15, curly=True, details=False):
    """Find supported openings around the complete silhouette, including temples."""
    from .rod_halo import allocate

    plan = allocate(host, chart, p, rng, views=views, copies=copies, curly=curly)
    if details:
        return plan
    return plan.mode != 0, plan.points, plan.share


def gather_ends(points, rng):
    """Gather nearby like-directed free falls through their last turn.

    Resolve compatible neighbors by three trajectory samples. An elongated
    kernel along the final tangent retains separate terminal lengths.
    """
    tail = points[:, -1]
    phase = np.linspace(0, 1, points.shape[1])
    band = points[:, (phase > 0.61)]
    if len(points) < 5 or band.shape[1] < 6:
        return points
    v = unit(tail - band[:, -max(2, len(phase) // 16)])
    features = np.column_stack(
        (tail, 0.8 * band[:, len(phase) // 5], 0.45 * band[:, 0], 11 * v)
    )
    tree = cKDTree(features)
    # Nonmaximum suppression in the space of ending arcs. A strand keeps
    # its owner through the shaft, even as two different locks pass.
    ids = np.full(len(points), -1)
    for i in rng.permutation(len(ids)):
        if ids[i] >= 0:
            continue
        dist, near = tree.query(features[i], k=min(42, len(points)))
        selected = near[(ids[near] < 0) & (dist < rng.uniform(13, 22))]
        ids[selected] = i
        ids[i] = i
    centers = np.zeros_like(band)
    np.add.at(centers, ids, band)
    centers /= np.maximum(1, np.bincount(ids, minlength=len(ids)))[:, None, None]
    delta = centers[ids] - band
    tangent = unit(np.gradient(band, axis=1))
    offset = tangent_plane(delta, tangent)
    w = ease((phase[phase > 0.61] - 0.61) / 0.24)
    gain = (0.45 + 0.20 * ease((phase[phase > 0.61] - 0.83) / 0.17)) * w
    y = points.copy()
    y[:, -len(w) :] += offset * gain[None, :, None]
    return y
