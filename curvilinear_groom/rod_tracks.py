"""Medial paths through photographed exterior filaments in calibrated views."""

import numpy as np
from scipy.spatial import cKDTree

from .optical_depth import ease, unit
from .rod_geometry import distances
from .rod_support import halo_alpha


def bend_track(points, support, d, px):
    """Continue through an observed turn where distance alone peaks early.

    Search constant-curvature pieces in image space, stopping at gaps. A
    blind return to the body would hide the tip we are trying to expose.
    """
    length = len(points)
    span = max(1, round(3 * px))
    tangent = unit(points[-1] - points[max(0, length - 1 - span)])
    if not np.isfinite(tangent).all() or np.linalg.norm(tangent) < 0.5:
        return points
    ortho = np.array([-tangent[1], tangent[0]])
    headings = np.linspace(-0.55, 0.55, 5)
    curvature = np.linspace(-0.31, 0.31, 15)
    turn, offset = np.meshgrid(curvature, headings)
    t = np.arange(1, max(1, round(10.0 * px)) + 1)[None, :]
    a = offset.reshape(-1, 1) + turn.reshape(-1, 1) * (t - 0.5) / px
    probe = points[-1] + np.cumsum(
        np.cos(a)[..., None] * tangent + np.sin(a)[..., None] * ortho, axis=1
    )
    x, y = np.moveaxis(probe.astype("i4"), -1, 0)
    ok = (x >= 0) & (x < d.shape[1]) & (y >= 0) & (y < d.shape[0])
    x = x.clip(0, d.shape[1] - 1)
    y = y.clip(0, d.shape[0] - 1)
    gap = d[int(points[-1, 1]), int(points[-1, 0])]
    contrast = support[y, x]
    ok &= (d[y, x] > max(2.0, 0.44 * gap)) & (contrast > 0.033)
    legal = np.logical_and.accumulate(ok, axis=1)
    credit = np.cumsum(np.sqrt(contrast) - 0.15, axis=1)
    credit -= np.abs(turn.reshape(-1, 1)) * 0.19 * t + 0.34 * np.abs(
        offset.reshape(-1, 1)
    )
    credit[~legal] = -np.inf
    row, col = np.unravel_index(credit.argmax(), credit.shape)
    if col < 2.2 * px or credit[row, col] < 0.74 * px:
        return points
    return np.concatenate((points, probe[row, : col + 1]))


def edge_tracks(view, px):
    """Connect fine outside filaments back to the optical body by weighted geodesics."""
    import cv2
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    matte = view["matte"].astype("f")
    if not np.isfinite(px) or px <= 0 or px * 21 > min(matte.shape):
        return []

    def disk(r):
        w = 2 * round(px * r) + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w))

    core = cv2.morphologyEx((matte > 0.50).astype("u1"), cv2.MORPH_CLOSE, disk(1.75))
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, disk(10.5))
    if not core.any():
        return []
    d = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) / px
    signal = np.maximum(matte, halo_alpha(view))
    sig = cv2.GaussianBlur(signal, (0, 0), max(0.5, px * 0.32))
    usable = (d > 0) & (d < 25) & (view["depth"] > 1.0e5)
    thickness = cv2.distanceTransform((sig > 0.11).astype("u1"), cv2.DIST_L2, 3) / px
    high = (0.82 * signal + 0.18 * sig) * (1 + np.minimum(2, thickness) * 0.55)
    line = (signal > 0.042) | (sig > 0.035)
    y, x = np.nonzero(usable & line)
    root = np.flatnonzero(d[y, x] <= 1.45 / px)
    if not len(root):
        return []
    # Each traversable pixel is a node. Dark centers and continuous
    # translucent tails cost less per unit length than fuzzy boundaries.
    ix = np.full(core.shape, -1, "i4")
    ix[y, x] = np.arange(len(y))
    cost = 1 / (0.08 + high[y, x]) ** 0.68
    src = []
    dest = []
    price = []
    for dy, dx in [(0, 1), (1, -1), (1, 0), (1, 1)]:
        v = ((x + dx) >= 0) & (x + dx < d.shape[1]) & (y + dy < d.shape[0])
        i = np.flatnonzero(v)
        j = ix[y[i] + dy, x[i] + dx]
        i = i[j >= 0]
        j = j[j >= 0]
        src.append(i)
        dest.append(j)
        price.append((cost[i] + cost[j]) * np.hypot(dx, dy) / 2)
    adj = csr_matrix(
        (np.concatenate(price), (np.concatenate(src), np.concatenate(dest))),
        shape=(len(y), len(y)),
    )
    g, prev, _ = dijkstra(
        adj, directed=False, indices=root, min_only=True, return_predecessors=True
    )
    # Start at isolated local maxima of visible reach. Backtrack only
    # paths that return to the main silhouette in the available length.
    score = (
        d + np.minimum(5.0, cv2.GaussianBlur(signal, (0, 0), 0.65 * px) * 6)
    ) * ease((signal - 0.032) / 0.16)
    score[~(usable & line)] = 0
    peak = (score >= cv2.dilate(score, disk(3))) & (d >= 4.8)
    choices = np.flatnonzero(peak[y, x] & np.isfinite(g))
    boundary = sig * usable
    tracks = []
    for end in choices[np.argsort(-score[y[choices], x[choices]])[:48]]:
        seq = []
        i = end
        while i >= 0 and len(seq) < int(px * 42):
            seq.append(i)
            i = prev[i]
        if i >= 0 or len(seq) < px * 5:
            continue
        seq = np.asarray(seq[::-1])
        pts = np.stack((x[seq], y[seq]), axis=1) + 0.5
        if any(
            np.linalg.norm(pts[0] - p[0]) < 6 * px
            and np.linalg.norm(pts[-1] - p[-1]) < 10 * px
            for p, _ in tracks
        ):
            continue
        pts = bend_track(pts, boundary, d, px)
        t = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
        length = t[-1] / px
        if length > 42 or length < 6.5:
            continue
        q = np.linspace(0, t[-1], 24)
        curve = np.stack([np.interp(q, t, c) for c in pts.T], axis=1)
        visible = signal[y[seq], x[seq]].mean()
        weight = np.sqrt(visible) * (length + 0.85 * d[y[end], x[end]])
        tracks.append((curve, float(weight)))
    return tracks


def lift_profiles(host, chart, p, views):
    """Lift geodesic tracks through nearby glancing rods with matching tangents."""
    k = p.shape[1]
    sample = np.arange(max(3, k // 2), k, max(1, k // 24))
    points = p[:, sample]
    ok = (
        np.linalg.norm(points - host.center, axis=2) - chart.sample(points)[:, :, 0]
        > 4.0
    )
    ok &= distances(p).sum(1)[:, None] > 32
    parent, subset = np.nonzero(ok)
    start = points[parent, subset]
    index = sample[subset]
    tangent = unit(start - p[parent, index - 3])
    ray = unit(start - host.center)
    arc_ratio = np.linspace(0.0, 1.0, 24)[None, :, None]
    if not len(start):
        return None
    paths = []
    quality = []
    sources = []
    knots = []
    heights = []
    for view in views:
        W, K = view["W"], view["K"]
        R = W[:3, :3]
        z0 = float(W[2, :3] @ host.center + W[2, 3])
        if z0 <= 0:
            continue
        px = float(K[0, 0]) / z0
        tracks = edge_tracks(view, px)
        if not tracks:
            continue
        uv, confidence = zip(*tracks)
        uv = np.array(uv)
        confidence = np.array(confidence)
        camera = start @ R.T + W[:3, 3]
        local = tangent @ R.T
        inward = (ray * unit(camera @ R)).sum(1)
        hits = np.flatnonzero((np.abs(inward) < 0.50) & (camera[:, 2] > 0))
        if not len(hits):
            continue
        q = camera[hits] @ K.T
        img = q[:, :2] / q[:, 2:]
        dist, kn = cKDTree(img).query(
            uv[:, 0],
            k=list(range(1, min(240, len(hits)) + 1)),
            distance_upper_bound=11 * px,
        )
        row, col = np.nonzero(np.isfinite(dist))
        if not len(row):
            continue
        site = hits[kn[row, col]]
        depth = camera[site, 2:]
        initial = img[kn[row, col]]
        aim = unit(uv[row, 9] - initial)
        projection = local[site, :2] - (camera[site, :2] / depth) * local[site, 2:]
        dot = (aim * projection).sum(1)
        # A projected almost-end-on lock needs a longer transition.
        # Avoid implausible bridges from the far side of the head.
        shift = dist[row, col] / px
        prize = dot * 5 - shift - 5 * np.abs(inward[site])
        valid = (dot > -0.42) & (confidence[row] > 6)
        keep = []
        for i in np.unique(row[valid]):
            pool = np.flatnonzero(valid & (row == i))
            order = pool[np.argsort(-prize[pool])]
            _, ix = np.unique(parent[site[order]], return_index=True)
            keep.extend(order[np.sort(ix)[:4]])
        if not keep:
            continue
        idx = np.asarray(keep)
        site = site[idx]
        row = row[idx]
        trace = uv[row]
        length = np.linalg.norm(np.diff(trace, axis=1), axis=2).sum(1) / px
        gap = shift[idx].clip(0.45, 10)
        u = (gap[:, None, None] + arc_ratio * length[:, None, None]) / (gap + length)[
            :, None, None
        ]
        arm = (0.36 * length + 0.68 * gap).clip(3, 17)
        origin = start[site]
        elbow = origin + arm[:, None] * tangent[site]
        z = camera[site, None, 2:] + arm[:, None, None] * local[site, None, 2:] * (
            1 - (1 - u) ** 3
        )
        screen = np.concatenate([trace, np.ones((*trace.shape[:2], 1))], axis=2)
        lifted = (z * (screen @ np.linalg.inv(K).T) - W[:3, 3]) @ R
        tip = lifted[:, -1]
        reach = np.linalg.norm(lifted - lifted[:, :1], axis=2).max(1)
        # The cubic is fixed at both ends. Its first arm continues the
        # carrier tangent. Solve the single free control point by weighted
        # least squares with a soft prior on the terminal tangent.
        e = 3 * (1 - u) * u**2
        residual = (
            lifted
            - (1 - u) ** 3 * origin[:, None]
            - 3 * (1 - u) ** 2 * u * elbow[:, None]
            - u**3 * tip[:, None]
        )
        prior = tip - unit(tip - lifted[:, -6]) * arm[:, None]
        turn = ((residual * e).sum(1) + 0.9 * prior) / ((e * e).sum(1) + 0.9)
        control = np.stack([origin, elbow, turn, tip], axis=1)
        fit = np.linalg.norm(residual - e * turn[:, None], axis=2).mean(1)
        standoff = np.linalg.norm(tip - host.center, axis=1) - np.linalg.norm(
            origin - host.center, axis=1
        )
        span = np.linalg.norm(tip - origin, axis=1)
        ok = (
            (reach >= 8)
            & (reach <= 22)
            & (span > 5.8)
            & (span <= 28)
            & (standoff > 1.7)
            & (standoff <= 24)
            & (fit < 4.0)
        )
        paths.append(control[ok])
        quality.append(
            (np.log1p(confidence[row] / 9) - 0.14 * fit + 0.027 * prize[idx])[ok]
        )
        sources.append(parent[site[ok]])
        knots.append(index[site[ok]])
        heights.append(reach[ok])
    if not paths or not any(len(a) for a in paths):
        return None
    return tuple(np.concatenate(a) for a in (paths, quality, sources, knots, heights))
