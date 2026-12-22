"""Refine exposed bundles with calibrated contour observations and curl variation."""

import json

import numpy as np

from .hair_fit import resample
from .hair_groom import sample, scatter
from .hair_volume import project


def _trace_tail(points, W, K, path, start, rng, sections=False, cohesion=0):
    """Replace the projected tail. Preserve depth from the fitted 3D bundle.

    Occluded starts and depth retain the multi-view reconstruction. The
    reference silhouette controls only the exposed two image coordinates.
    """
    n, k = points.shape[:2]
    t = np.linspace(0, 1, k - start)[None, :, None]
    uv, depth = project(points[:, start:], W, K)
    trace = resample(np.asarray(path).reshape(-1, 2), k - start)
    z = depth.mean(0)[None, :] * 0.73 + depth * 0.27
    screen = trace[None] + (uv - uv.mean(0)) * 0.06
    rays = (
        np.concatenate([screen, np.ones((n, k - start, 1))], axis=2)
        @ np.linalg.inv(K).T
    )
    target = (rays * z[:, :, None] - W[:3, 3]) @ W[:3, :3]
    spread = rng.uniform(0.6, 3.7, (n, 1, 1)) * (1 - (0.65 if sections else 0.22) * t)
    target += scatter(target, rng, spread, 0.45 * (1 - cohesion))
    spread *= 1 - cohesion
    target += scatter(target, rng, spread * (0.21 if sections else 0.34), 2.45)
    limits = (0.83, 1.05) if sections else (0.68, 1.10)
    extent = rng.uniform(*limits, (n, 1))
    target = sample(target, t[:, :, 0] * (1 + (extent - 1) * (1 - cohesion)))
    alpha = np.minimum(t * 3.3, 1)
    alpha = alpha**2 * (3 - 2 * alpha)
    p = points.copy()
    p[:, start:] += alpha * (target - p[:, start:])
    return np.array([resample(a, k) for a in p])


def contour_pass(
    candidate, guides, capture, annotations, rng, sections=False, cohesion=0
):
    """Allocate existing fibers once across marked opening and silhouette arcs."""
    p = candidate["points"]
    n, k = p.shape[:2]
    owner = candidate["parent"]
    source = guides["parent"][owner]
    labels = np.full(n, -1, dtype="i4")
    index = 0
    for frame, traces in annotations.items():
        W, K = capture.W[int(frame)], capture.K[int(frame)]
        for group, budget, fraction, *path in traces:
            ids = np.flatnonzero((source == group) & (labels < 0))
            if not len(ids):
                index += 1
                continue
            start = max(3, int(fraction * k))
            uv, z = project(p[ids, start:], W, K)
            ref = resample(np.array(path).reshape(-1, 2), k - start)
            discrepancy = np.linalg.norm(uv - ref[None], axis=2)
            # Prefer the visible side, a matched entry and aligned continuation.
            score = (
                discrepancy.mean(1) + discrepancy[:, 0] + 0.55 * (z.mean(1) - W[2, 3])
            )
            take = ids[np.argsort(score)[: min(int(budget), len(ids))]]
            q = _trace_tail(p[take], W, K, path, start, rng, sections, cohesion)
            # Disallow implausible stretches or projective jumps.
            distance = np.linalg.norm(q - p[take], axis=2)
            good = np.all(distance < 52, axis=1)
            take = take[good]
            labels[take] = index
            p[take] = q[good]
            index += 1
    candidate["radii"][labels >= 0] *= 0.83
    candidate["contour"] = labels
    return labels


def breakup(
    candidate,
    guides,
    volume,
    capture,
    annotations,
    seed=317,
    sections=False,
    cohesion=0,
):
    """Apply coherent multi-scale twist and local flyaways on supported arcs."""
    rng = np.random.default_rng(seed)
    p = candidate["points"]
    labels = contour_pass(
        candidate, guides, capture, annotations, rng, sections, cohesion
    )
    guide = guides["points"].reshape(len(guides["host"]), -1, 3)
    owner = candidate["parent"]
    n, k = guide.shape[:2]
    t = np.linspace(0, 1, k)[None, :, None]
    density = volume.lookup(volume.density, guide)
    support = volume.lookup(volume.support, guide)
    observed = np.clip(np.mean(density * support, axis=1) * 9, 0, 1)[:, None, None]
    size = rng.uniform(0.8, 2.25 if sections else 4.4, (n, 1, 1)) * observed
    # Small coherent locks meander on different phases. A minority turn outward.
    wave = scatter(guide, rng, size, 1.7)
    wave += scatter(guide, rng, size * 0.52, 3.35)
    curl = rng.uniform(2.0, 6.8 if sections else 10.0, (n, 1, 1)) * (
        rng.random((n, 1, 1)) < (0.18 if sections else 0.31)
    )
    wave += scatter(guide, rng, curl, 1.12) * t**2
    wave *= np.minimum(1, t * 4) ** 2
    good = labels < 0
    p[good] += (1 - cohesion) * wave[owner[good]]
    # Finer loose ends around the broader curls. Do not shift the first stations.
    loose = (
        rng.random(len(p)) < (0.024 if sections else 0.095) * (1 - cohesion)
    ) & good
    p[loose] += (
        scatter(p[loose], rng, rng.uniform(0.7, 4.4, (loose.sum(), 1, 1)), 2.4) * t**2
    )
    return {
        "marked": sum(map(len, annotations.values())),
        "used": len(np.unique(labels[labels >= 0])),
        "assigned": int((labels >= 0).sum()),
    }


def main():
    import argparse
    from pathlib import Path

    from .hair_finish import release
    from .hair_fit import Scalp
    from .hair_volume import Capture, Volume
    from .strand_clearance import Probe

    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "surface",
        "volume",
        "annotations",
        "capture",
        "groom",
        "guides",
        "curls",
        "output",
    ):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pose", type=Path, action="append", default=[])
    parser.add_argument(
        "--sections",
        action="store_true",
        help="Tighten visible locks to traced curls with fewer loose ends",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    volume = Volume(**dict(np.load(args.volume)))
    scalp = Scalp(
        np.load(args.surface), volume, json.loads(args.annotations.read_text())["cap"]
    )
    candidate = dict(np.load(args.groom))
    n = len(candidate["host"])
    candidate["points"] = candidate["points"].reshape(n, -1, 3)
    candidate["radii"] = candidate["radii"].reshape(n, -1)
    original = candidate["points"].copy()
    del candidate["offsets"]
    stats = breakup(
        candidate,
        np.load(args.guides),
        volume,
        Capture(args.capture),
        json.loads(args.curls.read_text()),
        sections=args.sections,
    )
    print(stats, flush=True)
    # Keep already seated arcs when a secondary curl would touch the host.
    probe = Probe(args.output / "cache")
    from .strand_clearance import check

    p = candidate["points"]
    hits, report = check(
        probe,
        p * 0.001,
        candidate["radii"] * 0.001,
        candidate["host"],
        scalp.v * 0.001,
        scalp.t,
    )
    reject = hits.any(1)
    stats["neutral_curl_conflicts"] = report
    candidate["points"][reject] = original[reject]
    candidate["radii"][reject] = np.load(args.groom)["radii"].reshape(n, -1)[reject]
    candidate["contour"][reject] = -1
    poses = {"neutral": scalp.v * 0.001}
    for path in args.pose:
        v = np.load(path)["vertices"] * 0.001
        if v.shape != scalp.v.shape or not np.isfinite(v).all() or path.stem in poses:
            raise ValueError("Duplicate or invalid pose")
        poses[path.stem] = v
    release(scalp, probe, candidate, poses, args.output, stats)


if __name__ == "__main__":
    main()
