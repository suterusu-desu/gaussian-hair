"""Physical release of independently fitted fibers and their bound siblings."""

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from .path_flux import arc, ease
from .raycast import cast
from .strand_binding import unit


def hairpins(p, limit=2.0):
    """Closed tip against the first half of the polyline, in millimeters."""
    half = (p.shape[1] - 1) // 2
    a = p[:, :half]
    v = p[:, 1 : half + 1] - a
    d = p[:, [-1]] - a
    t = ((v * d).sum(2) / (v * v).sum(2).clip(1.0e-12)).clip(0, 1)
    return ((d - v * t[..., None]) ** 2).sum(2).min(1) <= limit**2


def graph_curves(model, stations):
    """Sample only trained vertices, by physical arc, tapering optical tails."""
    from .strand_fit import opacity_surgery

    q = model["points"]
    parameter = model["arc"]
    edges = np.r_[0, np.cumsum(np.bincount(model["owner"]))]
    controls = expit(model["controls"])
    alpha = controls[..., 3]
    cut, gaps = opacity_surgery(alpha)
    knots = np.linspace(0, 1, alpha.shape[1])
    t = np.linspace(0.0, 1.0, stations)
    p = np.empty((len(alpha), stations, 3), "f4")
    optical = np.empty((len(alpha), stations), "f4")
    for j, (a, b) in enumerate(itertools.pairwise(edges)):
        s = parameter[a:b]
        s = s / max(float(s[-1]), 1.0e-6)
        end = min(1.0, cut[j] + 0.65 / (len(knots) - 1))
        u = t * end
        valid = np.interp(s, knots, gaps[j]) < 0.85
        valid[0] = valid[-1] = True
        # Do not shortcut an entire curl over a dim run of optical samples.
        # Bridge single, short dips only.
        skip = np.flatnonzero(~valid)
        if len(skip):
            distance = parameter[a:b]
            valid[skip] = distance[skip + 1] - distance[skip - 1] > 9
        for axis in range(3):
            p[j, :, axis] = np.interp(u, s[valid], q[a:b, axis][valid])
        optical[j] = np.interp(u, knots, alpha[j])
    return p, optical, controls


def subset(data, ids):
    return {k: a[ids] for k, a in data.items()}


def parents(data, model, host, *, long=False):
    """One attached centerline for each surviving trained polyline."""
    from .ribbons import launch

    ids = model["ids"]
    g = subset(data, ids)
    source = g["points"]
    if not np.array_equal(source[:, 0], model["seed"][:, 0]):
        raise ValueError("Direct root bindings disagree")
    p, alpha, controls = graph_curves(model, source.shape[1])
    # Smooth discretization kinks in arc space, retain the fitted tip and
    # the measured tangent at the original seated edge.
    q = gaussian_filter1d(p, 1.07 if long else 1.25, axis=1, mode="nearest")
    q[:, 0] = source[:, 0]
    q[:, -1] = p[:, -1]
    dist = arc(q[:, :8])
    root = source[:, 0]
    direction = unit(source[:, 1] - root)
    line = root[:, None] + dist[..., None] * direction[:, None]
    w = ease(1 - dist / (12 if long else 6))
    w[:, 1] = 1.0
    q[:, :8] += (line - q[:, :8]) * w[..., None]
    g["points"] = q
    g["radii"] *= 0.43 + 0.57 * np.sqrt((alpha / 0.55).clip(0, 1))
    diffuse = controls[:, :, :3].mean(1)
    variation = (diffuse / np.median(diffuse, axis=0).clip(0.015)).clip(0.4, 1.7)
    for k in ("colors", "root_colors", "tip_colors"):
        if k in g:
            g[k] *= variation**0.6
    g["parent"] = np.arange(len(ids), dtype=np.int32)
    g["optimized_id"] = ids.astype(np.int32)
    g["member"] = np.zeros(len(ids), np.int32)
    g["support"] = alpha.mean(1)
    if long:
        launch(host, g)
    bad = host.bad(q, g["radii"], g["host"])
    pins = hairpins(q)
    report = {
        "trained": len(ids),
        "invalid": int(bad.sum()),
        "hairpins": int(pins.sum()),
    }
    # Backtrack only against the same follicle's qualified seed. Prefer
    # restoring the proximal support alone over damping the full curve.
    failed = bad | pins
    for amount in (None, 0.78, 0.52, 0.28, 0.12):
        rows = np.flatnonzero(failed)
        if not len(rows):
            break
        base = source[rows]
        weight = amount if amount else ease((arc(base) - 2) / 18)[..., None]
        trial = base + (q[rows] - base) * weight
        trial = trial.astype(q.dtype)
        ok = ~host.bad(trial, g["radii"][rows], g["host"][rows]) & ~hairpins(trial)
        q[rows[ok]] = trial[ok]
        failed[rows[ok]] = False
    report["repaired"] = int((bad | pins).sum() - failed.sum())
    return subset(g, ~failed), report


def transport_offset(points, normal):
    """Rotation-minimizing normal-plane direction for parallel ribbons."""
    t = unit(np.gradient(points, axis=1))
    initial = np.cross(t[:, 0], normal)
    fallback = np.eye(3)[abs(t[:, 0]).argmin(1)]
    weak = np.linalg.norm(initial, axis=1) < 1.0e-5
    initial[weak] = np.cross(t[weak, 0], fallback[weak])
    v = np.empty_like(t)
    v[:, 0] = unit(initial)
    for j in range(1, points.shape[1]):
        # Reflection about the normalized tangent bisector acts as the
        # shortest rotation on the old tangent's normal plane.
        axis = unit(t[:, j - 1] + t[:, j])
        prev = v[:, j - 1]
        v[:, j] = unit(prev - 2 * (prev * axis).sum(1, keepdims=True) * axis)
    return v


def attached_siblings(host, scalp, g, parity, rng, *, compact=False):
    """Bind each neighboring follicle on a permitted triangle by ray projection."""
    p = g["points"]
    faces = g["host"]
    normal = host.normals(faces)
    axis = transport_offset(p, normal)
    radius = rng.uniform(0.25, 0.33 if compact else 0.55, len(p))
    if compact:
        # Bias the second projection away from skin on tightly turning locks.
        t = unit(np.gradient(p, axis=1))
        up = np.cross(axis, t)
        axis = unit(0.62 * axis + parity[:, None, None] * 0.78 * up)
    offset = axis * (parity * radius)[:, None, None]
    aim = p[:, 0] + offset[:, 0]
    ray = aim + normal * 1.5
    face, bary, depth = cast(host.scene, ray, -normal)
    roots = np.einsum("ij,ijk->ik", bary, host.v[host.t[face]])
    gap = np.linalg.norm(roots - p[:, 0], axis=1)
    valid = (
        (face >= 0)
        & (host.cell[face] >= 0)
        & (gap <= 0.55)
        & (gap >= 0.25)
        & (abs(depth - 1.5) < 0.15)
    )
    valid &= (bary >= 0).all(1)
    valid &= (normal * host.normals(face)).sum(1) > 0.92
    # Fall back inside the original triangle at domain edges. Distinct
    # barycentrics transition to the full offset after the seating zone.
    miss = ~valid
    if miss.any():
        face[miss] = faces[miss]
        b = g["bary"][miss]
        corners = host.v[host.t[face[miss]]] - p[miss, :1]
        ix = np.einsum("bij,bj->bi", corners, offset[miss, 0]).argmax(1)
        corner = np.eye(3)[ix]
        distance = np.linalg.norm(corners[np.arange(len(b)), ix], axis=1)
        fraction = np.minimum(0.68, radius[miss] / distance.clip(0.001))
        bary[miss] = b + (corner - b) * fraction[:, None]
        roots[miss] = np.einsum("ij,ijk->ik", bary[miss], host.v[host.t[face[miss]]])
    q = p + offset
    k = min(10, p.shape[1])
    blend = ease(arc(p[:, :k]) / 5)
    q[:, :k] += (roots - aim)[:, None] * (1 - blend)[..., None]
    # A curved launch can align the projected seat correction with the
    # transported offset. Enforce the outer radius also inside the blend.
    seated = q[:, 1:k] - p[:, 1:k]
    q[:, 1:k] = p[:, 1:k] + seated / np.maximum(
        1.0, np.linalg.norm(seated, axis=2, keepdims=True) / 0.54998
    )
    q[:, 0] = roots
    child = {k: a.copy() for k, a in g.items() if k != "points"}
    child.update(
        points=q.astype("f4"),
        host=face.astype(faces.dtype),
        bary=bary.astype(g["bary"].dtype),
        udim=scalp.udim[face],
        root_uv=np.einsum("bi,bij->bj", bary, scalp.uv[face]),
    )
    child["member"] = parity.astype(np.int32)
    child["radii"] *= rng.uniform(0.9, 1.04, (len(p), 1))
    tone = rng.uniform(0.89, 1.11, (len(p), 1))
    for key in ("colors", "root_colors", "tip_colors"):
        if key in child:
            child[key] *= tone
    return child


def combine(records):
    return {k: np.concatenate([item[k] for item in records]) for k in records[0]}


def families(host, scalp, centers, target, seed=632, *, banks=False):
    """Release two or three physical strands per graph, without unrelated filler."""
    rng = np.random.default_rng(seed)
    n = len(centers["points"])
    if n == 0:
        raise ValueError("No releasable paths")
    from .ribbons import outward

    def admissible(c, base):
        p = c["points"]
        ok = ~host.bad(p, c["radii"], c["host"]) & ~hairpins(p)
        ok &= np.linalg.norm(p[:, 0] - base[:, 0], axis=1) > 0.035
        if banks:
            ok &= outward(host, p)
        return ok

    sign = rng.choice([-1, 1], n)
    children = []
    valid = []
    for side in [sign, -sign]:
        chunks = []
        for j in range(0, n, 2048):
            block = slice(j, j + 2048)
            chunks.append(
                attached_siblings(host, scalp, subset(centers, block), side[block], rng)
            )
        c = combine(chunks)
        del chunks
        ok = admissible(c, centers["points"])
        children.append(c)
        valid.append(ok)
    a, b = valid
    for direction in (1, -1):
        retry = np.flatnonzero(~(a | b))
        if not len(retry):
            break
        c = attached_siblings(
            host,
            scalp,
            subset(centers, retry),
            direction * sign[retry],
            rng,
            compact=True,
        )
        ok = admissible(c, centers["points"][retry])
        for key, value in c.items():
            children[0][key][retry[ok]] = value[ok]
        a[retry[ok]] = True
    active = a | b
    if not active.any():
        raise ValueError("No clear sibling paths")
    both = np.flatnonzero(a & b)
    order = centers["support"][both] + rng.normal(0, 0.09, len(both))
    extra = both[np.argsort(-order)[: max(0, target - 2 * int(active.sum()))]]
    second = b & ~a
    second[extra] = True
    data = combine(
        [subset(centers, active), subset(children[0], a), subset(children[1], second)]
    )
    return data, {
        "centers": int(active.sum()),
        "pairs": int(active.sum()) - len(extra),
        "triples": len(extra),
        "strands": len(data["host"]),
        "target": target,
        "lost_centers": int((~active).sum()),
    }


def family_index(data):
    """Index a centerline for every physical member, even after reorder."""
    owner = data["parent"]
    is_center = data["member"] == 0
    keys, link, count = np.unique(owner, return_inverse=True, return_counts=True)
    if (
        (count < 2).any()
        or (count > 3).any()
        or not np.all(np.bincount(link[is_center], minlength=len(keys)) == 1)
    ):
        raise ValueError("Expected exactly one center per two or three fibers")
    center = np.empty(len(keys), int)
    center[link[is_center]] = np.flatnonzero(is_center)
    return center, link


def drape_family(data, centers, rows, link):
    """Extend a body's center motion to the transported normal-plane offsets."""
    before = data["points"][rows]
    after = centers["points"]
    for lo in range(0, len(link), 2048):
        sl = slice(lo, lo + 2048)
        # Use the same vertex displacements along all members, retaining
        # transverse spacing at every station, even on the shoulder.
        data["points"][sl] += after[link[sl]] - before[link[sl]]
    data["points"][rows] = after
