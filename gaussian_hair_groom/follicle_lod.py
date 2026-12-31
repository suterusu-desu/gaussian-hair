"""Progressive samples of a transported continuous mixture of follicle patches."""

import math

import numpy as np
import torch
from scipy.spatial import cKDTree

from .clear_skin import stand_in
from .fiber_families import hairpins, transport_offset
from .fiber_fit import apply_material
from .follicle_field import (
    departure,
    physical_radius,
    stencil,
    tangent_patch,
    transport,
)
from .optical_depth import ease, unit
from .raycast import cast
from .rod_geometry import bend_admissible, distances
from .scalp_uv import darboux, sphere_dir_to_uv


def design_count(guides):
    """Quadrature resolution is a function of the rod hierarchy only."""
    return min(94000, 10 * guides if guides <= 512 else 15 * guides + guides // 5)


def progressive(mass, order, budget, seed, groups=None):
    """Inverse-CDF sampling with stratified, bit-reversed prefixes.

    One randomized rotation inside each equal-mass interval avoids beating
    against ordered fiber families. Each point has its own continuous patch
    coordinate. Extra cycles are independent of the requested last sample.
    """
    if (
        type(budget) is not int
        or budget < 1
        or not len(mass)
        or mass.shape != order.shape
        or mass.ndim != 1
        or order.dtype.kind not in "iu"
        or not np.isfinite(mass).all()
        or np.any(mass <= 0)
        or not np.array_equal(np.sort(order), np.arange(len(mass)))
    ):
        raise ValueError("Invalid sample request, measure or permutation")
    n = len(mass)
    rev = np.array([0], np.int64)
    while len(rev) < n:
        rev = np.r_[2 * rev, 2 * rev + 1]
    rev = rev[rev < n]
    rng = np.random.default_rng(seed)
    phase = rng.random()
    cdf = np.cumsum(mass[order], dtype=np.float64)
    cdf /= cdf[-1]

    def draw(u):
        return order[np.searchsorted(cdf, u).clip(max=n - 1)]

    # Build one full quadrature independent of the requested prefix.
    # Advance one representative of each macro ribbon to the first block.
    first = draw((rev + phase) / n)
    if groups is not None:
        if groups.shape != (n,):
            raise ValueError("Expected one group per patch")
        labels = np.unique(groups, return_inverse=True)[1].reshape(n)
        selected = labels[first]
        counts = np.bincount(selected, minlength=labels.max() + 1)
        # A sub-stratum ribbon may be absent from an entire draw. Protect
        # it with a single seat, paid for by the most populous donor.
        for lost in np.flatnonzero(counts == 0):
            donor = counts.argmax()
            i = np.flatnonzero(selected == donor)[-1]
            picks = np.flatnonzero(labels == lost)
            first[i] = picks[np.argmax(mass[picks])]
            selected[i] = lost
            counts[donor] -= 1
            counts[lost] += 1
        lead = np.zeros(n, bool)
        lead[np.unique(selected, return_index=True)[1]] = True
        first = np.r_[first[lead], first[~lead]]
    parent = first[:budget]
    if budget > n:
        ids = np.arange(n, budget)
        u = (rev[ids % n] + (phase + ids // n * ((math.sqrt(5) - 1) / 2)) % 1) / n
        parent = np.r_[parent, draw(u)]
    return parent, rng.random((budget, 4))


def patch_size(points):
    """Disk kernel bandwidth from the local seat spacing in millimeters."""
    if len(points) < 6:
        return np.full(len(points), 0.2)
    distance = cKDTree(points).query(points, k=[6], workers=3)[0][:, 0]
    return (0.61 * distance).clip(0.12, 0.64)


def _disk(values):
    phase = values[:, 0] * 2 * math.pi
    return np.column_stack((np.cos(phase), np.sin(phase))) * np.sqrt(values[:, 1:])


def propose(source, host, ids, sample, scale, coefficients, center):
    """Sample the source patch first, then transport its continuous coordinates."""
    root = source["points"][ids, 0].astype(float)
    normal = host.normals(source["host"][ids])
    tangents = darboux(normal, [1, 0, 0])[:, :2]
    xy = _disk(sample[:, :2]) * scale[ids, None]
    jitter = np.einsum("ni,nij->nj", xy, tangents)
    uv = torch.from_numpy(sphere_dir_to_uv(root + jitter - center))
    field = transport(coefficients, stencil(uv, len(coefficients)))
    offset = tangent_patch(
        torch.from_numpy(root),
        torch.from_numpy(normal),
        torch.as_tensor(center),
        uv,
        field.offset,
    ).numpy()
    return normal, offset, field.radius.numpy(), field.launch.numpy()


def bind(host, old, origin, normal, offset):
    """Keep actual triangle identities and exact eligible barycentric seats."""
    faces, bary, d = cast(host.scene, origin + offset + 2 * normal, -normal)
    ok = (
        (faces >= 0)
        & (host.cell[faces] >= 0)
        & (bary >= 0).all(1)
        & (abs(d - 2) < 0.85)
        & ((normal * host.normals(faces)).sum(1) > 0.91)
    )
    faces = np.where(ok, faces, old)
    bary = np.where(ok[:, None], bary, 1 / 3)
    pos = np.einsum("ij,ijk->ik", bary, host.v[host.t[faces]])
    return ok, faces, bary, pos


def _qualified(host, q, r, faces, valid, loose):
    valid &= bend_admissible(q, getattr(host, "center", None), loose) & ~hairpins(q)
    valid[valid] &= ~host.bad(q[valid], r[valid], faces[valid])
    return valid


def veil_offset(host, root, normal, arc, samples):
    """Open a few short fans into the part-to-brow transition.

    The root and first derivative are unchanged. Bend gradually into the
    outward scalp tangent and then return a fraction of the way, so short
    fine strands end at different depths in front of the heavier curtain.
    """
    down = np.broadcast_to([0.0, 1.0, 0.0], normal.shape)
    tangent = unit(down - normal * normal[:, 1:2])
    front = ease((-normal[:, 2] - 0.27) / 0.30)
    depth = ease((host.part[0, 0] + 10 - root[:, 2]) / 6)
    near = ease((0.30 * host.width - abs(host.side(root))) / (0.14 * host.width))
    length = arc[:, -1:].clip(0.1)
    u = arc / length
    gain = (0.60 * samples[:, 0] + 0.4 * samples[:, 1]) ** 2
    outward = (gain[:, None] * np.minimum(0.49 * length, 11.5)) * (
        (front * depth * near)[:, None]
    )
    envelope = ease(u / 0.57) * (
        1 - (0.23 + 0.59 * samples[:, 2:3]) * ease((u - 0.57) / 0.43)
    )
    return (envelope * outward)[:, :, None] * tangent[:, None]


def materialize(data, host, scalp, indices, proposal, samples):
    """Line search in launch and transport space against the physical host."""
    normal, offset, gain, angles = proposal
    p = data["points"][indices].copy()
    r = data["radii"][indices].copy()
    old = data["host"][indices].copy()
    origins = p[:, 0].astype(float)
    fine = torch.from_numpy(data["fine"][indices])
    # A continuously sampled local plane also separates siblings that came
    # from the same patch. Rotation-minimizing frames preserve the curls.
    axis = transport_offset(p, normal)
    binormal = np.cross(unit(np.gradient(p, axis=1)), axis)
    xy = _disk(samples[:, 2:]).astype("f")
    tail = 0.17 * (xy[:, None, :1] * axis + xy[:, None, 1:] * binormal)
    arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)].astype("f")
    loose = (
        data["curly_tip"][indices]
        if "curly_tip" in data
        else np.zeros(len(indices), bool)
    )
    outer = data["outer"][indices] if "outer" in data else loose
    tail *= (
        ease(arc / 23)
        * (
            1
            - 0.72 * (~outer)[:, None] * ease((arc / arc[:, -1:].clip(1) - 0.69) / 0.29)
        )
    )[..., None]
    ids = np.flatnonzero(fine.numpy())
    if len(ids):
        tail[ids] += veil_offset(
            host, origins[ids], normal[ids], arc[ids], samples[ids]
        )
    fraction = np.zeros(len(indices), "f")
    pending = np.arange(len(indices))
    for step in (1.0, 0.48, 0.21, 0.08, 0.024, 0.006):
        if not len(pending):
            break
        j = pending
        ok, face, bary, root = bind(
            host, old[j], origins[j], normal[j], step * offset[j]
        )

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device="cpu")

        paths = departure(
            tensor(p[j]),
            tensor(normal[j]),
            tensor(arc[j]),
            tensor(root - origins[j]),
            tensor(step * angles[j]),
        ).numpy()
        paths += step * tail[j]
        paths[:, 0] = root
        radii = physical_radius(
            tensor(r[j]), tensor(1 + step * (gain[j] - 1)), fine[j]
        ).numpy()
        ok = _qualified(host, paths, radii, face, ok, loose[j])
        dest = indices[j[ok]]
        data["points"][dest] = paths[ok]
        data["radii"][dest] = radii[ok]
        data["host"][dest] = face[ok]
        data["bary"][dest] = bary[ok]
        data["udim"][dest] = scalp.udim[face[ok]]
        data["root_uv"][dest] = np.einsum("ni,nij->nj", bary[ok], scalp.uv[face[ok]])
        fraction[j[ok]] = step
        pending = j[~ok]
    # A chart edge can bisect an admissible triangle, and a shaft can pass within
    # microns of the skin. Keep the old certified triangle but give each rejected
    # patch a distinct seat, or two copies of one hair would share a root.
    for nudge in (2e-3, 5e-4, 1.2e-4):
        if not len(pending):
            break
        idx = indices[pending]
        b = data["bary"][idx].astype(float)
        x, y = samples[pending, :2].T
        g = np.stack((x, (1 - x) * y, (1 - x) * (1 - y)), axis=1)
        tri = host.v[host.t[data["host"][idx]]]
        delta = np.einsum("ij,ijk->ik", g - b, tri)
        mix = np.minimum(0.15, nudge / np.linalg.norm(delta, axis=1).clip(0.001))
        weights = b + mix[:, None] * (g - b)
        root = np.einsum("ij,ijk->ik", weights, tri)
        paths = p[pending].copy()
        paths += (1 - ease(arc[pending] / 8))[..., None] * (root - origins[pending])[
            :, None
        ]
        ok = _qualified(
            host,
            paths,
            r[pending],
            old[pending],
            np.ones(len(idx), bool),
            loose[pending],
        )
        dest = idx[ok]
        data["points"][dest] = paths[ok]
        data["bary"][dest] = weights[ok]
        data["root_uv"][dest] = np.einsum(
            "ni,nij->nj", weights[ok], scalp.uv[data["host"][dest]]
        )
        pending = pending[~ok]
    return fraction


def family_measure(source, mass):
    """Keep the optical thickness of small curls stable through transport.

    Partition each lock's mass into contiguous arc and sheet intervals.
    A complete stratified cycle then spends floor or ceil of each interval.
    Conserve the learned mass of every lock and the relative patch weights
    within each interval. A singleton should land once even in a dense zone.
    """
    fine, parent, macro = (source[key] for key in ("fine", "parent", "macro"))
    hook = source.get("extended")
    if hook is None or not np.any(hook):
        return mass, np.lexsort((fine, parent, macro))
    order = np.lexsort((fine, ~hook, parent, macro))
    group = np.unique(np.stack((macro, parent), axis=1), axis=0, return_inverse=True)[
        1
    ].reshape(-1)
    number = np.bincount(group, weights=hook)
    expected = mass * (len(mass) / mass.sum())
    released = np.bincount(group, weights=expected * hook)
    sheet = np.bincount(group, weights=expected * ~hook)
    total = released + sheet
    eligible = (released > 0) & (sheet > 0)
    # With scarce mass prefer one clear flyaway to a doublet. Do not
    # promote the arc at the expense of the last remaining core fiber.
    single = (number < 3) | (total < 4)
    goal = np.where(single, 1.0, np.clip(released, 3.0, 10.0))
    goal = np.minimum(goal, total - np.minimum(1.0, sheet))
    goal = np.where(eligible, goal, released)
    split = np.where(hook, released[group], sheet[group])
    adjusted = np.where(hook, goal[group], (total - goal)[group])
    return mass * (adjusted / split), order


@torch.no_grad()
def sample_distribution(source, model, optics, host, scalp, budget):
    """Generate a requested prefix without reading or optimizing another LOD."""
    n = len(source["host"])
    if (
        int(model["source_count"]) != n
        or type(budget) is not int
        or not 1 <= budget <= 2 * n
    ):
        raise ValueError("Unsupported budget or mismatched transport source")
    coeff = torch.as_tensor(model["coefficients"], device="cpu", dtype=torch.float64)
    center = model["center"]
    roots = source["points"][:, 0].astype(float)
    uv = torch.from_numpy(sphere_dir_to_uv(roots - center))
    field = transport(coeff, stencil(uv, len(coeff)))
    mass = field.mass.numpy()
    weights, order = family_measure(source, mass)
    ids, random = progressive(
        weights, order, budget, int(model["random_seed"]), source["macro"]
    )
    # A stub on bare skin grows nowhere. Draw its neighbor instead.
    ids = stand_in(source)[ids]
    size = patch_size(roots)
    data = {
        k: a[ids]
        for k, a in source.items()
        if k not in ("eumelanin", "pheomelanin", "roughness", "absorbers", "stub")
    }
    portion = []
    chunk = min(16384, max(1, 3200000 // source["points"].shape[1]))
    for start in range(0, budget, chunk):
        sl = slice(start, start + chunk)
        proposal = propose(source, host, ids[sl], random[sl], size, coeff, center)
        portion.append(
            materialize(
                data,
                host,
                scalp,
                np.arange(start, min(budget, start + chunk)),
                proposal,
                random[sl],
            )
        )
    fraction = np.concatenate(portion)
    # Two copies of one hair can still share a root: every small shift was refused,
    # or two of them round to the same number. The later copy is drawn once more.
    for attempt in range(16):
        first = np.unique(data["points"][:, 0], axis=0, return_index=True)[1]
        copy = np.setdiff1d(np.arange(budget), first)
        if not len(copy):
            break
        fresh = np.random.default_rng([int(model["random_seed"]), attempt])
        sample = fresh.random((len(copy), random.shape[1]))
        for k, value in data.items():
            value[copy] = source[k][ids[copy]]
        proposal = propose(source, host, ids[copy], sample, size, coeff, center)
        fraction[copy] = materialize(data, host, scalp, copy, proposal, sample)
    else:
        raise ValueError("Duplicate transported seats")
    data["sample_id"] = np.arange(budget, dtype="i4")
    data["patch"] = ids.astype("i4")
    # A whole advanced-indexed chart may be column-major, while its
    # prefix is strided. Canonicalize before either path writes an archive.
    data["scalp_uv"] = np.ascontiguousarray(
        sphere_dir_to_uv(data["points"][:, 0] - center), dtype="f"
    )
    data["density"] = (field.density.numpy()[ids] / mass.mean()).astype("f")
    data["step_fraction"] = fraction
    apply_material(data, optics)
    moved = np.linalg.norm(data["points"][:, 0] - roots[ids], axis=1)
    return data, {
        "strands": budget,
        "source": n,
        "groups": len(np.unique(data["macro"])),
        "patches": len(np.unique(ids)),
        "full_step": int((data["step_fraction"] == 1).sum()),
        "face_local": int((data["step_fraction"] == 0).sum()),
        "moved_mm": np.percentile(moved, [50, 95, 100]).tolist(),
        "mean_multiplicity": n / budget,
        "distinct": budget,
    }
