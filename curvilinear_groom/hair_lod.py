"""Build a bounded line derivative from a fixed-station actor-space hair release.

Start from exact source stations. Preserve the root, first departure
and tip, and optimize a worst-case centreline plus radius error in millimetres.
The full-resolution source and derived directories must be separate.
"""

import argparse
import hashlib
import json
import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .glb import _streams, read_glb
from .hair_export import line_data
from .strand_lss import MATERIAL, LineAsset, json_file


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _chords(points, radii, span, protect):
    """Bound both directions using a continuous monotone map to each chord.

    Clamp the projected station to the interval and its predecessor, then
    interpolate between mapped stations. Centre distance + radius deviation
    is convex on each original segment, so the endpoint maximum bounds the
    entire swept segment, even at hairpins. Reject tiny or protected shortcuts.
    """
    n, k = radii.shape
    cost = np.full((k, span, n), np.inf)
    for step in range(1, span + 1):
        p = points[:, :-step]
        d = points[:, step:] - p
        dd = np.einsum("ijk,ijk->ij", d, d)
        valid = dd >= 0.0101**2
        err = np.zeros_like(dd)
        u = np.zeros_like(dd)
        for j in range(1, step):
            valid &= ~protect[:, j : k - step + j]
            q = points[:, j : k - step + j] - p
            s = np.einsum("ijk,ijk->ij", q, d) / np.maximum(dd, 1e-18)
            u = np.minimum(1, np.maximum(u, s))
            delta = q - u[..., None] * d
            radius = radii[:, :-step] + u * (radii[:, step:] - radii[:, :-step])
            dr = abs(radii[:, j : k - step + j] - radius)
            # Keep the local taper within one micron even on a straight tip.
            valid &= dr <= 0.001
            e = np.linalg.norm(delta, axis=2) + dr
            err = np.maximum(err, e)
        cost[step:, step - 1] = np.where(valid, err, np.inf).T
    return cost


def _solve(points, radii, count, protect, span):
    """Minimax dynamic program over station count, endpoint and last chord."""
    n, k = radii.shape
    edges = _chords(points, radii, span, protect)
    came = np.zeros((count, k, n), dtype=np.int32)
    # Last span-1 entries are sentinels for negative predecessor indices.
    best = np.full((k + span, n), np.inf)
    best[0] = 0
    steps = np.arange(1, span + 1)
    for j in range(1, count):
        stop = min(k - count + j, j * span) + 1
        start = max(j, k - 1 - (count - 1 - j) * span)
        rows = np.arange(start, stop)
        trial = np.maximum(edges[rows], best[rows[:, None] - steps])
        best.fill(np.inf)
        best[rows] = trial.min(axis=1)
        came[j, rows] = trial.argmin(axis=1) + 1
    if not np.all(np.isfinite(best[k - 1])):
        raise ValueError(
            "No legal simplification with this point count and constraints"
        )
    ids = np.full((n, count), k - 1, dtype=np.int32)
    for j in range(count - 1, 0, -1):
        ids[:, j - 1] = ids[:, j] - came[j, ids[:, j], np.arange(n)]
    return ids


def simplify(points, radii, count, *, protect=None, span=7):
    """Select count source stations per strand, optionally pinning more."""
    points, radii = np.asarray(points), np.asarray(radii)
    n, k = radii.shape
    if (
        points.shape != (n, k, 3)
        or not n
        or not 3 <= count <= k
        or not 1 <= span
        or not np.isfinite(points).all()
        or not np.isfinite(radii).all()
        or np.any(radii <= 0)
        or np.any(np.diff(radii, axis=1) > 0)
    ):
        raise ValueError("Expected finite tapered strands in millimetres")
    locked = (
        np.zeros((n, k), bool)
        if protect is None
        else np.array(protect, bool, copy=True)
    )
    if locked.shape != (n, k):
        raise ValueError("Incorrect protection mask")
    locked[:, [0, 1, -1]] = True
    result = np.empty((n, count), np.int32)
    for i in range(0, n, 2048):
        rows = slice(i, i + 2048)
        result[rows] = _solve(
            points[rows].astype(float),
            radii[rows].astype(float),
            count,
            locked[rows],
            min(span, k - 1),
        )
    return result


def associations(points, candidates, count):
    """Farthest-first trajectory cover, then three nearby full-curve guides.

    Start from previously qualified guides. Select by worst displacement on
    nine stations including the root and tip. Re-rank the 16 nearest sampled
    trajectories on all original stations, independent of chord partition.
    """
    if (
        not 3 <= count <= len(candidates)
        or np.unique(candidates).size != len(candidates)
        or candidates.min() < 0
        or candidates.max() >= len(points)
    ):
        raise ValueError("Need distinct source guide candidates")
    features = np.ascontiguousarray(
        points[:, np.linspace(0, points.shape[1] - 1, 9, dtype=int)]
    )
    control = features[candidates]
    ids = np.empty(count, dtype=np.int32)
    chosen = int(np.argmax(np.linalg.norm(control[:, -1] - control[:, 0], axis=1)))
    nearest = np.full(len(candidates), np.inf)
    for j in range(count):
        ids[j] = candidates[chosen]
        off = control - control[chosen]
        nearest = np.minimum(nearest, np.einsum("ijk,ijk->ij", off, off).max(1))
        nearest[chosen] = -1
        chosen = int(nearest.argmax())
    tree = cKDTree(features[ids].reshape(count, -1))
    guides = np.empty((len(points), 3), np.uint32)
    weights = np.empty((len(points), 3), np.float32)
    upper = np.empty((len(points), 2))
    for i in range(0, len(points), 2048):
        rows = slice(i, i + 2048)
        f = features[rows]
        q = tree.query(f.reshape(len(f), -1), k=min(count, 16))[1]
        offset = points[ids[q]].astype(float) - points[rows, None]
        d2 = np.einsum("ijkl,ijkl->ijk", offset, offset).max(axis=2)
        rank = np.argsort(d2, axis=1, kind="stable")[:, :3]
        gid = np.take_along_axis(q, rank, axis=1)
        distance = np.take_along_axis(d2, rank, axis=1)
        w = 1 / np.maximum(distance, 1e-10)
        weights[rows] = w / w.sum(1, keepdims=True)
        guides[rows] = gid
        upper[rows, 0] = np.sqrt(distance[:, 0])
        avg = np.einsum("ij,ijkl->ikl", weights[rows], points[ids[gid]], dtype=float)
        upper[rows, 1] = np.linalg.norm(avg - points[rows], axis=2).max(1)
    return ids, guides, weights, upper


def _check_poses(points, radii, host, bary, v, t, folder, poses):
    from .strand_binding import transport
    from .strand_clearance import Probe, check

    probe = Probe(folder / "probe")
    bind = np.column_stack((bary[:, 1:], np.zeros(len(host)))).astype("f4")
    rest = v * 0.001
    for pose in (None, *poses):
        if pose is None:
            xyz, q = rest, points
        else:
            xyz = np.load(pose)["vertices"] * 0.001
            if xyz.shape != rest.shape or not np.isfinite(xyz).all():
                raise ValueError("Incompatible pose vertices")
            q = transport(points, host, bind, rest, xyz, t)
        bad, stats = check(probe, q, radii, host, xyz, t)
        yield bad, {**stats, "pose": pose.name if pose else "neutral"}


def _refine(points, radii, host, bary, ids, v, t, folder, poses):
    """Reinstate original spans on contact. Never slide or trim."""
    locked = np.zeros_like(radii, bool)
    rows = np.arange(len(ids))
    history = []
    while True:
        selected = (rows[:, None], ids[rows])
        p = points[selected] * 0.001
        r = radii[selected] * 0.001
        retry = np.zeros(len(rows), bool)
        before = locked.sum()
        for bad, stats in _check_poses(
            p, r, host[rows], bary[rows], v, t, folder, poses
        ):
            i, j = np.where(bad)
            history.append(
                {
                    **stats,
                    "rows": rows[np.unique(i)].tolist(),
                    "tested": len(rows),
                }
            )
            retry[i] = True
            for row, edge in zip(rows[i], j, strict=True):
                locked[row, ids[row, edge] : ids[row, edge + 1] + 1] = True
        if not retry.any():
            return history
        if locked.sum() == before:
            raise ValueError("Cannot recover clearance using original stations")
        rows = rows[retry]
        ids[rows] = simplify(
            points[rows], radii[rows], ids.shape[1], protect=locked[rows]
        )


def bounds(points, radii, ids, delivered, thickness):
    """Return per-strand bounds against actual retained or serialized data."""
    n, k = radii.shape
    errors = np.empty((n, 3))
    for start in range(0, n, 4096):
        batch = slice(start, start + 4096)
        p, r = points[batch].astype(float), radii[batch].astype(float)
        q, s = delivered[batch].astype(float), thickness[batch].astype(float)
        rows = np.arange(len(p))[:, None]
        tags = np.zeros((len(p), k), dtype=np.int32)
        tags[rows, ids[batch, 1:]] = 1
        a = np.minimum(tags.cumsum(axis=1), ids.shape[1] - 2)
        x = q[rows, a]
        d = q[rows, a + 1] - x
        u = np.einsum("ijk,ijk->ij", p - x, d) / np.einsum("ijk,ijk->ij", d, d)
        u[rows, ids[batch, :-1]] = 0
        u[:, -1] = 1
        u = np.maximum.accumulate(u.clip(0, 1) + a, axis=1) - a
        center = np.linalg.norm(p - (x + d * u[..., None]), axis=2)
        radius = abs(r - (s[rows, a] + u * (s[rows, a + 1] - s[rows, a])))
        errors[batch] = np.stack(
            (center.max(1), radius.max(1), (center + radius).max(1)), axis=1
        )
    return errors


def _arc(curves):
    return np.linalg.norm(np.diff(curves, axis=-2), axis=-1).sum(-1)


def _packed_mm(x):
    """Simulate the archive's conversion to float32 metres and back."""
    return (x.astype("f4") * np.float32(0.001)).astype(float) * 1000


def _measure(points, radii, ids, reduced, rad):
    metrics = np.empty((len(ids), 4))
    for start in range(0, len(ids), 4096):
        rows = slice(start, start + 4096)
        p = points[rows].astype(float)
        q = _packed_mm(reduced[rows])
        metrics[rows, :3] = bounds(p, radii[rows], ids[rows], q, _packed_mm(rad[rows]))
        metrics[rows, 3] = 1 - _arc(q) / _arc(p)
    if not np.isfinite(metrics).all():
        raise ValueError("Invalid reduced strand measurements")
    return metrics


def _correspondence(p, ids):
    """Freeze the monotone map of source points onto their retained chords."""
    a = np.minimum(
        np.searchsorted(ids, np.arange(len(p)), side="right") - 1, len(ids) - 2
    )
    q = p[ids]
    u = q[a]
    d = q[a + 1] - u
    t = ((p - u) * d).sum(1) / np.square(d).sum(1)
    t[ids[:-1]] = 0
    t[-1] = 1
    t = np.maximum.accumulate(t.clip(0, 1) + a) - a
    matrix = np.zeros((len(p), len(ids)))
    matrix[np.arange(len(p)), a] = 1 - t
    matrix[np.arange(len(p)), a + 1] = t
    return matrix


def _fit_curve(p, r, ids):
    """Fit inner vertices with a convex penalty and hard post-fit checks."""
    from scipy.optimize import minimize

    q = p[ids]
    a = _correspondence(p, ids)
    source = _arc(p)
    seg = np.diff(q, axis=0)
    unit = seg / np.linalg.norm(seg, axis=1)[:, None]
    length_gradient = np.vstack((-unit[0], np.diff(-unit, axis=0), unit[-1]))
    # Convex length lies above its tangent plane. Penalizing a deficit in
    # original tangent directions avoids gaining length by adding zigzags.
    gap = 0.953 * source - _arc(q)

    def loss(x):
        off = np.zeros_like(q)
        off[2:-1] = x.reshape(-1, 3)
        d = a @ (q + off) - p
        norm = np.linalg.norm(d, axis=1)
        overflow = np.maximum(norm - 0.974, 0)
        deficit = max(0.0, gap - np.sum(off * length_gradient))
        penalty = 1000.0
        cost = 0.5 * ((off * off).sum() + penalty * ((overflow**2).sum() + deficit**2))
        grad = off + penalty * (
            a.T @ (d * (overflow / np.maximum(norm, 1e-12))[:, None])
            - deficit * length_gradient
        )
        return cost, grad[2:-1].ravel()

    sol = minimize(
        loss,
        np.zeros(3 * (len(q) - 3)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 350, "gtol": 1e-9, "ftol": 1e-13},
    )
    x = q.copy()
    x[2:-1] += sol.x.reshape(-1, 3)
    result = x.astype("f4")
    packed = _packed_mm(result)
    projected_loss = 1 - (np.diff(packed, axis=0) * unit).sum() / source
    center = np.linalg.norm(a @ packed - p, axis=1).max()
    radius = abs(a @ _packed_mm(r[ids]) - r).max()
    if not (
        center < 1
        and radius <= 0.001
        and projected_loss < 0.05
        and np.linalg.norm(np.diff(packed, axis=0), axis=1).min() >= 0.01
    ):
        raise ValueError("Outlier fit cannot satisfy shape, taper and length bounds")
    return result


def fit_outliers(points, radii, ids):
    """Keep root, departure, tip and all radii. Fail if the budget is infeasible.

    Bounds are measured after float32 conversion both on the original
    correspondence and a fresh projection. Only outliers may be changed.
    """
    index = (np.arange(len(ids))[:, None], ids)
    reduced, rad = points[index], radii[index]
    before = _measure(points, radii, ids, reduced, rad)
    selected = np.flatnonzero((before[:, 0] >= 1) | (before[:, 3] >= 0.05))
    old = reduced[selected].copy()
    for row in selected:
        fit = _fit_curve(points[row].astype(float), radii[row].astype(float), ids[row])
        reduced[row, 2:-1] = fit[2:-1]
    after = before.copy()
    if len(selected):
        after[selected] = _measure(
            points[selected],
            radii[selected],
            ids[selected],
            reduced[selected],
            rad[selected],
        )
    if after[:, 0].max() >= 1 or after[:, 1].max() > 0.001 or after[:, 3].max() >= 0.05:
        raise ValueError("Reduced curves exceed packed geometric bounds")
    return reduced, {
        "adjusted_rows": selected.tolist(),
        "max_adjustment_mm": float(
            np.linalg.norm(reduced[selected] - old, axis=2).max(initial=0)
        ),
        "columns": [
            "center_mm",
            "radius_mm",
            "center_plus_radius_mm",
            "length_loss_fraction",
        ],
        "before_max": before.max(0).tolist(),
        "after_max": after.max(0).tolist(),
    }


def _numbers(a):
    return np.percentile(a, [50, 95, 99, 100], axis=0).tolist()


def write_lines(folder, surface, groom, controls):
    v, t = surface["vertices"], surface["triangles"]
    data = line_data(groom, "HairMain", v, t)
    data.update(line_data(controls, "Guides", v, t))
    asset = LineAsset(
        [
            (
                "Fibers",
                {**MATERIAL, "baseColor": np.mean(groom["colors"], axis=0).tolist()},
            )
        ]
    )
    asset.doc["asset"]["extras"] = {
        "trianglesSHA256": hashlib.sha256(t.astype("<u4").tobytes()).hexdigest(),
        "units": "metres",
        "axes": "right, up, front",
    }
    groups = {}
    for name in ("HairMain", "Guides"):
        n, k = data[name].shape[:2]
        groups[name] = {
            "role": "guides" if name == "Guides" else "strands",
            "firstStrand": 0,
            "pointsPerStrand": k,
            "strands": n,
            "segments": n * (k - 1),
        }
        asset.group(
            name,
            data,
            (groom["guide_ids"], groom["guide_weights"]),
            portable=False,
            first_strand=0,
            material_ids=np.zeros(n, "i4"),
        )
    asset.save(folder / "groom.glb")
    json_file(
        folder / "lines.json",
        {
            "groups": groups,
            "rigidToHost": False,
            "guideCount": n,
            "pointsPerGuide": k,
            "renderStrands": groups["HairMain"]["strands"],
            "renderSegments": groups["HairMain"]["segments"],
            "geometry": "groom.glb",
            "fallbackIncluded": False,
            "units": "metres",
            "axis": "right-handed Y-up",
            "hostTriangles": len(t),
            "geometrySHA256": _digest(folder / "groom.glb"),
            "trianglesSHA256": asset.doc["asset"]["extras"]["trianglesSHA256"],
        },
    )


def build(
    source, folder, neutral, stations=21, guide_count=3000, poses=(), *, fit=False
):
    """Reduce a released groom without modifying its parent archive."""
    if source.resolve() == folder.resolve():
        raise ValueError("Select a distinct output directory")
    folder.mkdir(exist_ok=True, parents=True)
    g = dict(np.load(source / "groom.npz"))
    candidates = np.load(source / "guides.npz")["fiber_index"]
    mesh = np.load(neutral)
    n = len(g["host"])
    if not 4 <= stations <= 32 or not np.array_equal(
        g["offsets"], np.arange(n + 1) * (len(g["points"]) // n)
    ):
        raise ValueError("Expected uniform source and 4..32 output stations")
    p = g["points"].reshape(n, -1, 3)
    r = g["radii"].reshape(n, -1)
    ids = simplify(p, r, stations)
    changes = _refine(
        p,
        r,
        g["host"],
        g["bary"],
        ids,
        mesh["vertices"],
        mesh["triangles"],
        folder,
        poses,
    )
    selected, links, w, upper = associations(p, candidates, guide_count)
    index = (np.arange(n)[:, None], ids)
    rad = r[index]
    fit_info = {}
    if fit:
        reduced, measurements = fit_outliers(p, r, ids)
        rows = measurements["adjusted_rows"]
        measurements["clearance"] = []
        if rows:
            for bad, stats in _check_poses(
                reduced[rows] * 0.001,
                rad[rows] * 0.001,
                g["host"][rows],
                g["bary"][rows],
                mesh["vertices"],
                mesh["triangles"],
                folder,
                poses,
            ):
                if bad.any():
                    raise ValueError(
                        f"Outlier adjustment failed clearance on {stats['pose']}"
                    )
                measurements["clearance"].append(stats)
        fit_info["outlier_fit"] = measurements
    else:
        reduced = p[index]
    g["points"], g["radii"] = reduced.reshape(-1, 3), rad.ravel()
    g["offsets"] = np.arange(n + 1, dtype=np.int32) * stations
    g["station_index"] = ids
    c = {
        key: val[selected]
        for key, val in g.items()
        if key not in ("points", "offsets", "radii", "parent", "original_parent")
    }
    c.update(
        points=reduced[selected].reshape(-1, 3),
        radii=rad[selected].ravel(),
        offsets=g["offsets"][: len(selected) + 1],
        fiber_index=selected,
    )
    g.update(
        source_parent=g["parent"], parent=links[:, 0], guide_ids=links, guide_weights=w
    )
    np.savez(folder / "guides.npz", **c)
    np.savez(folder / "groom.npz", **g)
    write_lines(folder, mesh, g, c)
    json_file(
        folder / "reduction.json",
        {
            "source": {f: _digest(source / f) for f in ("groom.npz", "guides.npz")},
            "neutral_sha256": _digest(neutral),
            "refinement": changes,
            **fit_info,
            "pose_sha256": [_digest(pose) for pose in poses],
            "center_radius_sum_mm_p50_p95_p99_max": _numbers(
                bounds(p, r, ids, reduced, rad)
            ),
            "source_points": p.shape[1],
            "source_guides": len(candidates),
            "retained_source_station_count": stations,
            "associations_mm_p50_p95_p99_max_primary_and_weighted": _numbers(upper),
            "output": {
                f: _digest(folder / f)
                for f in ("groom.npz", "guides.npz", "lines.json", "groom.glb")
            },
        },
    )


def pack(folder, validator, expected_sha256):
    """Use explicitly trusted local code to pack the two actual line streams.

    This checks line buffers only. No fallback card, paired deployment or
    consuming renderer is generated or certified. Never take the validator
    path or trusted fingerprint from an input asset.
    """
    digest = _digest(validator)
    if digest != expected_sha256.lower():
        raise ValueError("Unrecognized CPU validator")
    m = json.loads((folder / "lines.json").read_text())
    glb = folder / "groom.glb"
    if m["geometrySHA256"] != _digest(glb):
        raise ValueError("Line geometry digest mismatch")
    doc, blob = read_glb(glb)
    if doc["asset"]["extras"]["trianglesSHA256"] != m["trianglesSHA256"]:
        raise ValueError("Host topology mismatch")
    streams, mat = _streams(m, doc, blob)
    del blob
    if set(mat) != set(MATERIAL):
        raise ValueError("Expected dry hair material")
    api = runpy.run_path(str(validator))
    material = api["GroomMaterialParams"](
        base_color=tuple(mat["baseColor"]),
        melanin=mat["melanin"],
        melanin_redness=mat["melaninRedness"],
        longitudinal_roughness=mat["longitudinalRoughness"],
        azimuthal_roughness=mat["azimuthalRoughness"],
        diffuse_reflection_weight=mat["diffuseReflectionWeight"],
        diffuse_reflection_tint=tuple(mat["diffuseReflectionTint"]),
        ior=mat["ior"],
        cuticle_angle_deg=mat["cuticleAngle"],
    )
    results = {
        "validator_sha256": digest,
        "geometry_sha256": m["geometrySHA256"],
        "scope": "line buffers only",
        "material": asdict(material),
    }
    for role, payload in streams.items():
        asset = api["GroomStrandAsset"](
            **payload,
            material=material,
            num_guides=m["guideCount"] if role == "render" else 0,
            points_per_guide=m["pointsPerGuide"] if role == "render" else 0,
            host_head_triangle_count=m["hostTriangles"],
        )
        vertices, indices, receipt = api["pack_lss_buffers"](asset)
        for name, raw, sha in (
            ("vertices", vertices, receipt.vertex_radius_sha256),
            ("indices", indices, receipt.segment_index_sha256),
        ):
            path = folder / f"{role}-{name}.bin"
            path.write_bytes(raw)
            if _digest(path) != sha:
                raise ValueError("Packed buffer digest mismatch")
        results[role] = asdict(receipt)
    json_file(folder / "packed.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    build_command = sub.add_parser("build")
    for name in ("source", "folder", "neutral"):
        build_command.add_argument(name, type=Path)
    build_command.add_argument("--stations", type=int, default=21)
    build_command.add_argument("--guide-count", type=int, default=3000)
    build_command.add_argument(
        "--pose", dest="poses", action="append", type=Path, default=[]
    )
    build_command.add_argument(
        "--fit-outliers",
        dest="fit",
        action="store_true",
        help="Fit inner points to keep center error below 1 mm and arc length loss below 5%%",
    )
    build_command.set_defaults(action=build)
    pack_command = sub.add_parser(
        "pack", help="Pack with an explicitly trusted local CPU validator"
    )
    pack_command.add_argument("folder", type=Path)
    pack_command.add_argument("validator", type=Path)
    pack_command.add_argument(
        "expected_sha256", help="SHA256 of the trusted executable Python source"
    )
    pack_command.set_defaults(action=pack)
    args = vars(parser.parse_args())
    args.pop("action")(**args)


if __name__ == "__main__":
    main()
