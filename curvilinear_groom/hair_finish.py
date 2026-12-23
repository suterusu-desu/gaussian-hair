"""Distribute rendering follicles by scalp area, then requalify all saved poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .hair_fit import GroomConfig, Scalp
from .hair_groom import place_roots, scatter, verify
from .hair_volume import Volume
from .strand_binding import unit
from .strand_clearance import Probe, check


def seats(scalp, roots, rng, limit=3.5, occupied=None, priority=None):
    """Assign a separate area-budgeted slot, avoiding projection pileups.

    Randomized rounding preserves area in expectation on small faces. Each
    round matches the nearest unoccupied slot, breaking competing claims
    by distance. Limit how far a follicle can shift relative to its shaft.
    """
    faces = scalp.eligible
    area = scalp.area[faces]
    density = scalp.density[scalp.t[faces]].mean(1)
    # Feather the frontal boundary over several millimetres of scalp.
    _x, y, z = scalp.centers[faces].T
    cfg = getattr(scalp, "config", GroomConfig.classic())
    frontage = (z < cfg.front_z) & (y < cfg.frontage_y)
    edge = np.interp(z, *scalp.boundary.T) - y
    hairline = np.where(frontage, np.clip((edge + 0.2) / 10, 0, 1), 1)
    expected = limit * area * density * hairline
    if cfg.part_fraction:
        distance = np.abs(_x - np.interp(z, *scalp.part.T))
        close = (y < cfg.tuft_y) & (z >= scalp.part[0, 0]) & (z < scalp.part[-1, 0])
        expected *= 1 + cfg.part_fraction * 12 * close * np.exp(
            -((distance / (3 * scalp.part_width)) ** 2)
        )
    if getattr(scalp, "measured", False):
        # Projected roots cluster at the front banks. Allocate extra slots on
        # eligible neighbours only. Keep the feather and taper through the whorl.
        center = np.abs(_x - np.interp(z, *scalp.part.T))
        band = (y < cfg.tuft_y) & (z >= scalp.part[0, 0])
        proximity = np.exp(-((center / (6 * cfg.scale)) ** 2)) * band
        expected += 2.6 * area * proximity * hairline
        if priority is not None and priority.any():
            near = cKDTree(roots[priority]).query(scalp.centers[faces])[0]
            expected *= 1 + 0.42 * np.exp(-((near / (7 * cfg.scale)) ** 2))
    slots = np.floor(expected + rng.random(len(faces))).astype(int)
    if occupied is not None:
        used = np.bincount(occupied, minlength=len(scalp.t))
        slots = np.maximum(0, slots - used[faces])
    owner = np.repeat(faces, slots)
    bary = rng.dirichlet([1.45] * 3, len(owner))
    xyz = np.einsum("bi,bij->bj", bary, scalp.v[scalp.t[owner]])
    assigned = np.full(len(roots), -1, int)
    available = np.ones(len(owner), bool)
    while True:
        idx = np.flatnonzero(assigned < 0)
        if len(idx) == 0 or not available.any():
            break
        ids = np.flatnonzero(available)
        distance, nearest = cKDTree(xyz[ids]).query(
            roots[idx], distance_upper_bound=14.0
        )
        order = np.argsort(
            distance if priority is None else distance - priority[idx] * 14.0
        )
        order = order[np.isfinite(distance[order])]
        if not len(order):
            break
        _, which = np.unique(nearest[order], return_index=True)
        winner = order[which]
        slot = ids[nearest[winner]]
        assigned[idx[winner]] = slot
        available[slot] = False
    valid = assigned >= 0
    selected = assigned[valid]
    host = owner[selected]
    return valid, xyz[selected], host, bary[selected]


def style(scalp, archive, rng, sections=False, occupied=None):
    cfg = scalp.config
    original = archive["points"].reshape(len(archive["host"]), -1, 3)
    curtain = getattr(scalp, "curtain", None)
    priority = None
    if curtain is not None:
        from .supply import curtain_length

        front, size = curtain_length(original, curtain).T
        priority = front > size * curtain[-1]
    keep, root, host, bary = seats(
        scalp, original[:, 0], rng, occupied=occupied, priority=priority
    )
    if not len(host):
        raise ValueError("No available scalp area for new strands")
    p = original[keep].astype(float)
    n = len(p)
    shift = np.linalg.norm(root - p[:, 0], axis=1)
    x, y, z = root.T
    edge = np.interp(z, *scalp.boundary.T) - y
    hairline = np.where(
        (z < cfg.front_z) & (y < cfg.frontage_y), np.clip(1 - edge / 16, 0, 1), 0
    )
    seam = np.where(
        y < cfg.seam_y,
        np.clip(1 - np.abs(x - np.interp(root[:, 2], *scalp.part.T)) / 9, 0, 1),
        0,
    )
    softness = np.maximum(seam, hairline)
    # Preserve the photograph-derived distal arc, reconnecting it to the
    # follicle through the surface tangent plane instead of a straight spike.
    k = p.shape[1]
    t = np.linspace(0, 1, k)[None, :, None]
    normal = scalp.normal[host]
    axis = unit(p[:, 7] - root)
    tangent = unit(axis - normal * (axis * normal).sum(1, keepdims=True))
    if not cfg.legacy:
        center = x - np.interp(z, *scalp.part.T)
        band = np.exp(-((center / (28 * cfg.scale)) ** 2)) * (y < cfg.tuft_y)
        fringe = band * np.clip(
            (cfg.front_z + 20 * cfg.scale - z) / (28 * cfg.scale), 0, 1
        )
        outward = np.stack([np.sign(center), -0.85 * fringe, 0.18 * fringe], 1)
        outward = unit(outward - normal * (outward * normal).sum(1, keepdims=True))
        mix = np.maximum(0.48 * band, 0.85 * fringe)[:, None]
        measured = getattr(scalp, "measured", False)
        if measured:
            # Traced guides already leave the part the way the hair does.
            mix = 0.2 * mix
        tangent = unit((1 - mix) * tangent + mix * outward)
        softness = np.maximum(softness, fringe)
        # 20 to 35 degrees off the skin where the height above it was measured.
        lift = (0.36, 0.70) if measured else (0.11, 0.28)
        departure = unit(tangent + normal * rng.uniform(*lift, (n, 1)))
    else:
        departure = unit(tangent + normal * rng.uniform(0.28, 0.7, (n, 1)))
    target = p[:, 8]
    chord = np.linalg.norm(target - root, axis=1, keepdims=True).clip(6, 34)
    end = unit(p[:, 10] - p[:, 7])
    u = t[:, :9] * ((k - 1) / 8)
    curve = (1 - u) ** 3 * root[:, None] + 3 * (1 - u) ** 2 * u * (
        root + departure * chord * 0.4
    )[:, None]
    curve += (
        3 * (1 - u) * u**2 * (target - end * chord * 0.3)[:, None]
        + u**3 * target[:, None]
    )
    p[:, :9] = curve
    if sections and not cfg.cohesion:
        # Lean across the comb line in alternating tufts, away from the skin.
        # Roots stay fixed and the correction falls away before the distal arc.
        z = (z - cfg.center_z) / cfg.scale
        tuft = np.sin(0.25 * z) + 0.55 * np.sin(0.57 * z + 0.7)
        band = np.where(
            (y < cfg.tuft_y) & (root[:, 2] < scalp.part[-1, 0]),
            np.exp(-(((x - np.interp(root[:, 2], *scalp.part.T)) / 11) ** 2)),
            0,
        )
        u = t[0, :, 0]
        envelope = (u / 0.102) ** 2 * np.exp(2 - 2 * u / 0.102)
        p[:, :, 0] += (3.25 * band * tuft)[:, None] * envelope
        p[:, :, 1] -= (1.35 * band * np.abs(tuft))[:, None] * envelope
        p[:, :, 2] += (band * 1.6 * np.cos(0.3 * z))[:, None] * envelope
    # A small band of independent kinks catches light at different angles.
    v = rng.uniform(0.18, 0.73, (n, 1, 1))
    if sections:
        v *= 0.43
    v *= 1 - cfg.cohesion
    chunk = 2048 if cfg.cohesion else n
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        p[sl] += scatter(p[sl], rng, v[sl], 4.2)
        if not cfg.cohesion:
            p[sl] += scatter(p[sl], rng, 0.38 * v[sl], 9.5)
    p = place_roots(p, root, normal, 7.0)
    # New growth at the perimeter is finer. Taper both thickness and pigment
    # gradually while keeping the terminal taper of the original strand.
    fine = archive["wisp"][keep]
    radius = rng.lognormal(np.log(0.041), 0.215, n).clip(0.024, 0.056)
    if getattr(scalp, "measured", False):
        # Thin the perimeter without cutting another transparent trench at the part.
        softness = np.maximum(hairline, 0.15 * softness)
        # Isolated edge fibers lift from their existing lock. The ordinary
        # release and seated-edge gates test the resulting full path.
        ids = np.flatnonzero(rng.random(n) < 0.025 * hairline + 0.0015)
        if len(ids):
            extent = np.linalg.norm(np.diff(p[ids], axis=1), axis=2).sum(1)
            travel = np.minimum(t * (extent[:, None, None] / (78 * cfg.scale)), 1)
            bump = 16 * travel**2 * (1 - travel) ** 2
            p[ids] += (
                bump
                * normal[ids, None]
                * rng.uniform(1.5, 5.5, (len(ids), 1, 1))
                * cfg.scale
            )
            fine[ids] = True
    radius *= 1 - cfg.edge_thinning * softness
    radius[fine] *= 0.73
    radii = radius[:, None] * (1 - 0.9 * t[0, :, 0] ** 4)[None, :]
    if not cfg.legacy:
        # Keep bulk through the last bend. Taper by remaining distance
        # instead of thinning half the length of a long hanging lock.
        for start in range(0, n, 2048):
            sl = slice(start, start + 2048)
            lengths = np.linalg.norm(np.diff(p[sl], axis=1), axis=2)
            arc = np.column_stack([np.zeros(len(lengths)), lengths.cumsum(1)])
            span = np.minimum(23 * cfg.scale, 0.32 * arc[:, -1:]).clip(min=1e-6)
            fade = np.clip((arc[:, -1:] - arc) / span, 0, 1)
            taper = 0.13 + 0.87 * fade * (2 - fade)
            taper *= 1 - 0.55 * fringe[sl, None] * np.exp(-arc / (22 * cfg.scale))
            radii[sl] = radius[sl, None] * taper
    # Correlated color within clumps, with individually warmer and cooler
    # pigment variations. No camera-specific highlights or shadows.
    owner = archive["parent"][keep]
    value = rng.lognormal(0, 0.21, int(owner.max()) + 1)[owner] * rng.lognormal(
        0, 0.38, n
    )
    value **= cfg.pigment_variation
    value *= 1 + cfg.edge_brightening * softness
    warm = rng.normal(0, 0.12 * cfg.pigment_variation, n)
    colors = (
        value[:, None]
        * cfg.color
        * np.stack([np.exp(warm), np.ones(n), np.exp(-warm)], 1)
    )
    colors = colors.clip(0.003, 0.09) if cfg.legacy else colors.clip(0, 1)
    stats = {
        "requested": len(keep),
        "unseated": int((~keep).sum()),
        "shift_mm": np.percentile(shift, [50, 95, 100]).tolist(),
    }
    if priority is not None:
        stats["curtain"] = {
            "target": float(curtain[-1]),
            "requested": int(priority.sum()),
            "seated": int(priority[keep].sum()),
        }
    pigment = {}
    if cfg.root_color is not None:
        pigment["root_colors"] = np.clip(value[:, None] * cfg.root_color, 0, 1).astype(
            "f4"
        )
        pigment["root_fade"] = np.full(n, cfg.root_fade, "f4")
    return {
        **pigment,
        "points": p.astype("f4"),
        "host": host,
        "bary": bary,
        "radii": radii.astype("f4"),
        "colors": colors.astype("f4"),
        "wisp": fine,
        "parent": owner,
        "contour": archive["contour"][keep]
        if "contour" in archive
        else np.full(n, -1, dtype="i4"),
        "udim": scalp.udim[host],
        "root_uv": np.einsum("bi,bij->bj", bary, scalp.uv[host]),
    }, stats


def release(scalp, probe, candidate, poses, out, stats):
    """Require a rigid attachment domain before reusing stationary strands."""
    p = candidate["points"]
    host = candidate["host"]
    segments = np.diff(p, axis=1)
    size = np.linalg.norm(segments, axis=2)
    turn = (unit(segments[:, 1:]) * unit(segments[:, :-1])).sum(2)
    bad = (size.min(1) < 0.035) | (size.max(1) > 9) | (turn.min(1) < -0.15)
    stats["shape_rejected"] = int(bad.sum())
    stats["contacts"] = {}
    vertices = np.unique(scalp.t[host])
    for name, v in poses.items():
        if not np.array_equal(v[vertices], scalp.v[vertices] * 0.001):
            raise ValueError(f"Nonrigid attachment vertices at {name}")
        hits, report = check(
            probe, p * 0.001, candidate["radii"] * 0.001, host, v, scalp.t
        )
        bad |= hits.any(1)
        stats["contacts"][name] = report
        print(name, report, flush=True)
    good = ~bad
    data = {name: values[good] for name, values in candidate.items()}
    data["offsets"] = np.arange(good.sum() + 1, dtype="i4") * p.shape[1]
    data["points"] = data["points"].reshape(-1, 3)
    data["radii"] = data["radii"].ravel()
    np.savez(out / "groom.npz", **data)
    stats["retained"] = int(good.sum())
    stats["final"] = verify(out / "groom.npz", scalp, probe, poses)
    (out / "clearance.json").write_text(json.dumps(stats, indent=2))


def supplement(scalp, probe, base, fit, capture, views, count):
    """Grow short, concealed sections into unoccupied surface slots.

    Existing fibers remain unchanged. Reserve their follicles and allocate
    additional guides away from the exposed part. Reject unsupported shafts
    before combining them with the source groom.
    """
    from .hair_groom import (
        children,
        clearance_margin,
        photograph_support,
        primary_curves,
        undercoat,
    )

    rng = np.random.default_rng(924)
    primary = primary_curves(
        fit["curves"], scalp.centers[fit["host"]], base["points"].shape[1]
    )
    q, h, _, _ = undercoat(scalp, primary, rng, count, sections=True)
    x, y, z = q[:, 0].T
    seam = np.abs(x - np.interp(z, *scalp.part.T))
    good = (y > scalp.config.supplement_y) | (seam > 8) | (z > scalp.part[-1, 0])
    # From below the ear, prefer rooted growth along existing curls over
    # adding more near-horizontal tips in clear background.
    good &= y < scalp.config.supplement_limit
    q, h = q[good], h[good]
    q = clearance_margin(probe, scalp, q, scalp.normal[h], q[:, 0])
    p, _, _, owner = children(scalp, q, rng, 14, sections=True)
    archive = {
        "host": owner,
        "parent": owner + 1 + base["parent"].max(),
        "wisp": np.zeros(len(p), bool),
        "points": p,
    }
    extra, stats = style(scalp, archive, rng, sections=True, occupied=base["host"])
    supported = photograph_support(capture, scalp, extra["points"], views) < 3
    extra["contour"] = np.full(len(supported), -1, dtype="i4")
    stats["unsupported"] = int((~supported).sum())
    stats["base_count"] = len(base["host"])
    return {k: v[supported] for k, v in extra.items()}, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("surface", "volume", "annotations", "groom", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--tint",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 1.0),
        help="Per-channel reflectance multiplier",
    )
    parser.add_argument("--pose", type=Path, action="append", default=[])
    parser.add_argument(
        "--undercoat",
        type=int,
        default=0,
        help="Supplement an existing contoured groom with this many proposed undercoat groups",
    )
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument(
        "--sections",
        action="store_true",
        help="Stagger the part in tufts and reduce flyaway kinks",
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    bounds = json.loads(args.annotations.read_text())["cap"]
    scalp = Scalp(np.load(args.surface), Volume(**dict(np.load(args.volume))), bounds)
    probe = Probe(out / "cache")
    poses = {"neutral": scalp.v * 0.001}
    for path in args.pose:
        v = np.load(path)["vertices"] * 0.001
        if v.shape != scalp.v.shape or not np.isfinite(v).all() or path.stem in poses:
            raise ValueError("Duplicate or invalid pose")
        poses[path.stem] = v
    if args.undercoat:
        if args.undercoat < 0 or not args.fit or not args.capture:
            parser.error(
                "Supplementary undercoat needs a positive count, --fit and --capture"
            )
        from .hair_volume import Capture, validate_views

        base = dict(np.load(args.groom))
        n = len(base["host"])
        base["points"] = base["points"].reshape(n, -1, 3)
        base["radii"] = base["radii"].reshape(n, -1)
        capture = Capture(args.capture)
        annotations = json.loads(args.annotations.read_text())
        validate_views(
            len(capture.frames), annotations["train"], annotations["hold"], annotations
        )
        candidate, stats = supplement(
            scalp,
            probe,
            base,
            np.load(args.fit),
            capture,
            annotations["prune"],
            args.undercoat,
        )
    else:
        candidate, stats = style(
            scalp, np.load(args.groom), np.random.default_rng(716), args.sections
        )
    tint = np.asarray(args.tint, dtype="f4")
    if (
        not np.isfinite(tint).all()
        or (tint < 0).any()
        or (candidate["colors"] * tint > 1).any()
    ):
        raise ValueError("Expected linear RGB reflectance in [0,1]")
    candidate["colors"] *= tint
    if args.undercoat:
        candidate = {k: np.concatenate((base[k], v)) for k, v in candidate.items()}
    print(stats, flush=True)
    release(scalp, probe, candidate, poses, out, stats)


if __name__ == "__main__":
    main()
