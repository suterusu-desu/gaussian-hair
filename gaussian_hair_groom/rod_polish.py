"""Break up synchronized rod bends while retaining the fitted scalp attachments."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .rod_geometry import distances, smooth, turns
from .strand_binding import unit


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _aligned(x, direction):
    """Require several nearby, parallel strands before adjusting a comb edge."""
    from scipy.spatial import cKDTree

    d, i = cKDTree(x).query(x, k=list(range(1, min(12, len(x)) + 1)))
    tangent = unit(direction)
    parallel = np.sum(tangent[i] * tangent[:, None], axis=2) > 0.88
    return _ease((((d < 6.0) & parallel).sum(1) - 1) / 3.0)


def _polish(p, normal, noise, siblings, roots, ends):
    """Work on physical arcs. No pixel positions or camera directions enter this fit."""
    step = distances(p)
    arc = np.column_stack((np.zeros(len(p)), step.cumsum(1)))
    length = arc[:, -1:].clip(1e-6)
    # Parallel departures from clustered follicles make a comb. Introduce
    # small tangential bowing only on straight emerging fibers. The first
    # edge and the entire original follicle seat are immutable.
    start = np.maximum(arc[:, 1:2], 0.5)
    along = arc - start
    reach = np.minimum(5.6, length * 0.22)
    end = np.argmax(arc >= reach, axis=1)
    direction = p[np.arange(len(p)), end] - p[:, 0]
    straight = np.linalg.norm(direction, axis=1) / arc[np.arange(len(p)), end].clip(
        1e-6
    )
    lateral = unit(np.cross(normal, direction))
    y = along / (reach * (0.86 + 0.28 * noise[:, 0:1])).clip(1e-6)
    emerge = _ease(y) * _ease((2.8 - y) / 1.8)
    amount = _ease((straight - 0.937) / 0.05)[:, None] * reach * 0.29
    bow = emerge * amount * roots[:, None] * (noise[:, 1:2] * 2 - 1)
    delta = bow[..., None] * lateral[:, None]

    # Locate returning locks by the turn between smoothed secants. Work
    # over a broad neighborhood of each bend to avoid new hinge points.
    count = p.shape[1]
    w = max(3, count // 16)
    line = smooth(p, 1.8)
    legs = unit(line[:, w:] - line[:, :-w])
    cosine = np.sum(legs[:, w:] * legs[:, :-w], axis=2)
    kink = np.pad(
        _ease(
            (np.cos(np.deg2rad(45)) - cosine)
            / (np.cos(np.deg2rad(45)) - np.cos(np.deg2rad(70)))
        ),
        ((0, 0), (w, w)),
        mode="edge",
    )
    weight = gaussian_filter1d(
        maximum_filter1d(kink, 2 * w + 1, axis=1), w * 0.56, axis=1
    )
    weight *= _ease((arc / length - 0.25) / 0.25) * _ease((along - 10) / 18)
    weight *= _ease((length - 38) / 32)

    center = smooth(p, w * 0.95)
    tangent = unit(np.gradient(center, axis=1))
    curvature = np.gradient(tangent, axis=1)
    binormal = unit(np.cross(tangent, curvature))
    inward = np.cross(binormal, tangent)
    # Twist each bend about its curvature normal. A moderate twist changes
    # the plane of a lock without flattening out the curl or cutting it.
    strength = kink * weight
    shift = (center - p) * (0.58 + 0.45 * noise[:, 5:6, None])
    rows = np.arange(len(p))
    for j in range(2):
        # A symmetric bend may have two equal maxima. Resolve ties in
        # strand order, independent of floating-point world transforms.
        peak_tol = 64 * np.finfo(strength.dtype).eps
        top = np.argmax(strength >= strength.max(1, keepdims=True) - peak_tol, axis=1)
        peak = strength[rows, top][:, None]
        at = arc[rows, top][:, None]
        local = (arc - at) / (14 + 0.08 * length)
        sign = np.where(noise[:, 2 + j : 3 + j] > 0.5, 1.0, -1.0)
        phi = (
            sign
            * (0.52 + noise[:, 4:5] * 0.50)
            * siblings[:, None]
            * peak
            * np.exp(-(local**2))
        )
        axis = inward[rows, top][:, None]
        rel = p - p[rows, top][:, None]
        arm = np.cross(axis, rel)
        shift += np.sin(phi)[..., None] * arm + (1 - np.cos(phi))[..., None] * np.cross(
            axis, arm
        )
        strength = strength * _ease((abs(local) - 0.5) * 1.3)
    delta += gaussian_filter1d(weight[..., None] * shift, w * 0.32, axis=1)
    # Where genuinely parallel ends exist, let a fraction of each tapered
    # arc finish earlier along its own tangent. The taper follows the arc.
    tail = p[:, -1] - p[:, -w - 1]
    straight_tip = np.linalg.norm(tail, axis=1) / step[:, -w:].sum(1).clip(1e-6)
    shorten = _ease((straight_tip - 0.96) / 0.037) * ends * noise[:, 6] ** 2
    room = np.minimum(20.0, length * 0.25)
    terminal = _ease(1 - (length - arc) / room.clip(1e-7))
    delta -= (terminal * room * 0.18 * shorten[:, None])[..., None] * unit(tail)[
        :, None
    ]
    delta *= _ease(along / 0.85)[..., None]
    delta *= np.minimum(1, 7 / np.linalg.norm(delta, axis=2).max(1).clip(1e-6))[
        :, None, None
    ]
    # Match the rod bend budget even for unevenly spaced source stations.
    # Limit length drift per hair. Only back off that hair when necessary.
    max_turn = np.maximum(14.90, turns(p))
    out = p.copy()
    ids = np.flatnonzero(np.linalg.norm(delta, axis=2).max(1) > 0.01)
    for _ in range(6):
        if not len(ids):
            break
        trial = p[ids] + delta[ids]
        # Diffuse excess bend to adjacent segments without changing the seat.
        for _ in range(4):
            row, edge = np.nonzero(turns(trial) > max_turn[ids])
            if len(row) == 0:
                break
            ii = edge + 1
            mask = ii > 1
            row, ii = row[mask], ii[mask]
            a, b, c = (trial[row, ii + k] for k in (-1, 0, 1))
            u, v = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)
            trial[row, ii] += 0.32 * (
                a + (c - a) * (u / (u + v).clip(1e-8))[:, None] - b
            )
        size = distances(trial)
        ok = (turns(trial) <= max_turn[ids]).all(1) & (size.min(1) > 1e-6)
        ok &= np.abs(size.sum(1) - length[ids, 0]) <= 0.065 * length[ids, 0]
        out[ids[ok]] = trial[ok]
        ids = ids[~ok]
        delta[ids] *= 0.64
    return out


def shape(points, normal, parent, *, seed=42):
    """Refine fitted centerlines in millimetres without resampling their material."""
    if points.ndim != 3 or points.shape[1] < 32 or points.shape[2] != 3:
        raise ValueError("Expected dense groom strands with at least 32 stations")
    if normal.shape != points[:, 0].shape or parent.shape != (len(points),):
        raise ValueError("Expected one normal and one parent per strand")
    if (
        not len(points)
        or points.dtype.kind != "f"
        or not np.isfinite(points).all()
        or not np.isfinite(normal).all()
    ):
        raise ValueError("Expected finite floating-point curves and normals")
    span = max(3, points.shape[1] // 16)
    roots = _aligned(points[:, 0], points[:, span] - points[:, 0])
    ends = _aligned(points[:, -1], points[:, -1] - points[:, -1 - span])
    _, labels, counts = np.unique(parent, return_inverse=True, return_counts=True)
    siblings = _ease((counts[labels] - 1) / 4)
    noise = np.random.default_rng(seed).random((len(points), 7))
    out = np.empty_like(points)
    for i in range(0, len(points), 2048):
        sl = slice(i, i + 2048)
        out[sl] = _polish(
            points[sl].astype(float),
            normal[sl],
            noise[sl],
            siblings[sl],
            roots[sl],
            ends[sl],
        )
    return out


def _copy_inputs(source, target):
    """Keep sibling-relative calibration paths and their existing manifest digest."""
    import json
    import shutil
    from pathlib import Path

    manifest = source / "capture.json"
    meta = json.loads(manifest.read_text(encoding="utf8"))
    names = {
        "capture.json",
        "split.json",
        "volume.npz",
        "flow.npz",
        "flow.json",
        "rods.json",
        "part.json",
        "hair-field.npz",
    }
    for key in ("training_frames", "scene_npz", "mesh", "masks", "body", "splats"):
        if key not in meta:
            continue
        path = Path(meta[key])
        if not path.is_absolute():
            original = (source / path).resolve()
            if original.is_relative_to(source):
                names.add(str(original.relative_to(source)))
            elif original != (target / path).resolve():
                raise ValueError(
                    "Calibration paths must resolve from the new sibling job"
                )
    if "splats" not in meta:
        names.add("splats.npz")
    for name in sorted(names):
        old = source / name
        if old.is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, target / name)


def _fit_candidate(job, mesh):
    from .hair_export import bound_curves
    from .registered_host import RegisteredHost
    from .strand_binding import frame

    path = job.root / "groom.npz"
    _, scalp = job.surface()
    if "body" in job.meta:
        scalp = job.standing(scalp)
    with np.load(path) as archive:
        data = dict(archive)
    p, _ = bound_curves(data, scalp.v, scalp.t)
    faces = data["host"]
    surfaces = [scalp]
    if mesh is not None:
        surfaces.append(
            RegisteredHost.load(
                mesh, path, scalp, faces, job.meta.get("mm_per_unit", 1)
            )
        )
    normal = frame(scalp.v[scalp.t[faces]])[:, 2]
    print(f"Relaxing {len(p)} strands", flush=True)
    q = shape(p, normal, data["parent"])
    if not np.array_equal(q[:, :2], p[:, :2]):
        raise ValueError("Changed follicle geometry")
    # Check every post-seat edge at its native radius. Keep the measured
    # strand intact whenever the proposed arc would enter either surface.
    probe = job._probe()
    radii = data["radii"].reshape(p.shape[:2])
    for surface in surfaces:
        hit = probe.query(
            surface.v * 0.001,
            surface.t,
            q[:, 1:] * 0.001,
            radii[:, 1:] * 0.001,
            seated=False,
        ).any(1)
        q[hit] = p[hit]
        print(
            f"Kept {hit.sum()} original strands near the collision surface", flush=True
        )
    if getattr(job, "capture", None) is not None:
        from .clear_skin import crossing
        from .direct_fit import observations

        views = observations(job.capture, scalp, job.views(48))
        center = scalp.v.mean(0)
        onto = crossing(q, views, center)[0] & ~crossing(p, views, center)[0]
        q[onto] = p[onto]
        print(f"Kept {onto.sum()} original strands beside bare skin", flush=True)
    if mesh is not None:
        surfaces[-1].confirm()
    data["points"] = q.reshape(-1, 3)
    np.savez(path, **data)
    print(f"Verifying {len(p)} original bindings and all new curves", flush=True)


def polish(source, output, *, mesh=None):
    """Create a new checked rod job. Never edit the original groom or its package."""
    import shutil
    import tempfile
    from pathlib import Path

    from .pipeline import Pipeline

    source, output = Path(source).resolve(), Path(output).resolve()
    if source.name != "capture.json" or source.parent.parent != output.parent:
        raise ValueError("Choose a new sibling folder for the checked groom")
    if output.exists():
        raise FileExistsError(output)
    if not (source.parent / "rods.json").is_file():
        raise ValueError("Polish requires a finished rod job")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".polish-") as temp:
        stage = Path(temp)
        _copy_inputs(source.parent, stage)
        shutil.copyfile(source.parent / "groom.npz", stage / "groom.npz")
        job = Pipeline(stage / "capture.json")
        _fit_candidate(job, mesh)
        job.check(mesh=mesh)
        del job
        stage.rename(output)
    return output / "capture.json"
