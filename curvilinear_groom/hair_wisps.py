"""Add stereo-traced loose locks and finer tips to a qualified bound groom."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .hair_fit import Scalp, resample
from .hair_groom import photograph_support, sample, scatter, strand_shape
from .hair_volume import Capture, Volume, project
from .strand_binding import triangle_feet, unit
from .strand_clearance import Probe, check


def triangulate(capture, first, second, matches, tolerance=6.0):
    """Triangulate paired image traces, rejecting poor calibration agreement."""
    pairs = np.asarray(matches, dtype=float)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 4
        or len(pairs) < 4
        or not np.isfinite(pairs).all()
        or first == second
    ):
        raise ValueError("Expected finite stereo correspondences")

    def camera(view):
        return np.asarray(capture.K[view], float) @ capture.W[view][:3]

    h = cv2.triangulatePoints(
        camera(first), camera(second), pairs[:, :2].T, pairs[:, 2:].T
    )
    if not np.isfinite(h).all() or (np.abs(h[3]) < 1e-10).any():
        raise ValueError("Invalid stereo depth")
    xyz = (h[:3] / h[3]).T
    residual = 0.0
    for view, xy in ((first, pairs[:, :2]), (second, pairs[:, 2:])):
        uv, z = project(xyz, capture.W[view], capture.K[view])
        residual = max(residual, float(np.linalg.norm(uv - xy, axis=1).max()))
        if (z <= 0).any() or residual > tolerance:
            raise ValueError(
                f"Stereo trace inconsistent with cameras ({residual:.2f} pixels)"
            )
    return xyz, residual


def near_skin(scalp, capture, view, marks, depths):
    """Infer depth only for tiny translucent details drawn over visible skin."""
    w, k = capture.W[view], capture.K[view]
    if view not in depths:
        depths[view] = scalp.zbuffer(w, k, capture.frames[view].shape[:2])
    uv = np.array(marks, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) < 4 or not np.isfinite(uv).all():
        raise ValueError("Expected finite fringe coordinates")
    x, y = np.rint(uv).astype(int).T
    h, width = depths[view].shape
    if ((x < 0) | (x >= width) | (y < 0) | (y >= h)).any():
        raise ValueError("Fringe outside image")
    z = depths[view][y, x]
    if not np.isfinite(z).all():
        raise ValueError("Fringe must lie over the observed host")
    z = z - np.linspace(5.8, 2.9, len(z))
    rays = np.column_stack((uv, np.ones(len(z)))) @ np.linalg.inv(k).T
    return (rays * z[:, None] - w[:3, 3]) @ w[:3, :3]


def connect(curves, target, width, rng):
    """Retain the follicle and initial segment, blend through the measured lock."""
    n, k = curves.shape[:2]
    start = 5
    trace = resample(target, k - start)
    t = np.linspace(0, 1, len(trace))[None, :, None]
    axis = np.broadcast_to(trace, (n, len(trace), 3))
    group = sample(axis, t[:, :, 0] * rng.uniform(0.855, 1.067, (n, 1)))
    spread = width * rng.uniform(0.35, 1.45, (n, 1, 1))
    group += scatter(group, rng, spread * (1 - 0.30 * t), 0.42)
    group += scatter(group, rng, spread * 0.28, 1.73)
    group += scatter(group, rng, spread * 0.12, 3.86)
    blend = np.clip(t * 3.4, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    p = curves.copy()
    p[:, start:] += blend * (group - p[:, start:])
    # Resample from the first station onward only, keeping the departure.
    for i in range(n):
        p[i, 1:] = resample(p[i, 1:], k - 1)
    return p


def supported_routes(
    scalp, probe, original, proposed, radii, host, capture, views, *, train
):
    """Accept whole lock edits only in the training views observing this layer.

    An isolated bust may expose background in front of a continuous back
    curtain. Supply the calibrated views of the edited surface explicitly.
    Preserve the seated segment, binding and radii. Run full release checks
    on the merged groom before export.
    """
    if not len(views) or not set(views).issubset(train) or min(views) < 0:
        raise ValueError("Expected training views of the edited layer")
    if (
        original.ndim != 3
        or original.shape[1] < 3
        or original.shape[2] != 3
        or original.shape != proposed.shape
        or radii.shape != original.shape[:2]
        or not np.array_equal(original[:, :2], proposed[:, :2])
        or not np.isfinite(proposed).all()
    ):
        raise ValueError("Expected finite curves with unchanged seated segments")
    _, bad = strand_shape(proposed)
    valid = ~bad
    hits, _ = check(
        probe, proposed * 0.001, radii * 0.001, host, scalp.v * 0.001, scalp.t
    )
    valid &= ~hits.any(1)
    valid &= photograph_support(capture, scalp, proposed, views) < 4
    return np.where(valid[:, None, None], proposed, original), valid


def host_margin(target, scalp, probe, margin):
    """Leave room for the bundle where triangulated marks would touch skin."""
    ids = probe.query(scalp.v * 0.001, scalp.t, target[None] * 0.001)[0]
    feet = triangle_feet(target, scalp.v[scalp.t[ids]])[0]
    normals = scalp.normal[ids]
    distance = ((target - feet) * normals).sum(1)
    # Never push a measured station arbitrarily far to resolve a conflict.
    # Remaining conflicts fail the independent segment test.
    shift = np.clip(margin - distance, 0, 3.0)
    return target + shift[:, None] * normals, float(shift.max())


def stereo_pairs(capture, strokes, requests, train):
    """Track annotations in both directions and require measured stereo parallax."""
    allowed = set(train)
    marks = {"pairs": [], "fringe": [], "coherent": True}
    report = []
    cache = {}

    def gray(i):
        if i not in cache:
            cache[i] = cv2.cvtColor(capture.frames[i], cv2.COLOR_RGB2GRAY)
        return cache[i]

    for a, number, others, count, width in requests:
        if a not in allowed or not set(others) <= allowed or a in others:
            raise ValueError("Stereo observations require distinct training cameras")
        line = strokes[str(a)][number]
        uv = resample(np.array(line[1:]).reshape(-1, 2), 48).astype("f4")
        best = None
        for b in others:
            opts = {"winSize": (19, 19), "maxLevel": 3}
            dst, ok, _ = cv2.calcOpticalFlowPyrLK(gray(a), gray(b), uv, None, **opts)
            back, valid, _ = cv2.calcOpticalFlowPyrLK(
                gray(b), gray(a), dst, None, **opts
            )
            err = np.linalg.norm(uv - back, axis=1)
            ids = np.flatnonzero(ok.ravel() & valid.ravel() & (err < 1.5))
            if len(ids) < 8:
                continue
            h = cv2.triangulatePoints(
                *[capture.K[i] @ capture.W[i, :3] for i in (a, b)],
                uv[ids].T,
                dst[ids].T,
            )
            xyz = (h[:3] / np.where(abs(h[3]) > 1e-8, h[3], 1e-8)).T
            keep = np.ones(len(ids), bool)
            rays = []
            for i, trace in [(a, uv), (b, dst)]:
                screen, z = project(xyz, capture.W[i], capture.K[i])
                keep &= (z > 0) & (np.linalg.norm(screen - trace[ids], axis=1) < 2.5)
                rays.append(unit(xyz + capture.W[i, :3, 3] @ capture.W[i, :3, :3]))
            keep &= np.linalg.norm(np.cross(*rays), axis=1) > 0.045
            ids = ids[keep]
            if len(ids) < 8 or np.ptp(ids) < 24:
                continue
            score = len(ids) + 0.5 * np.ptp(ids)
            if best is None or score > best[0]:
                best = (score, b, ids, np.column_stack([uv[ids], dst[ids]]))
        record = {"view": a, "stroke": number, "matched": 0}
        if best is not None:
            _, b, ids, pairs = best
            marks["pairs"].append([a, b, count, width, pairs])
            record.update(
                partner=b, matched=len(ids), span=[int(ids.min()), int(ids.max())]
            )
        report.append(record)
    return marks, report


def trace_locks(scalp, capture, marks, p, r, labels, rng, probe, margin):
    """Allocate a small number of existing follicles to each observation."""
    depths = {}
    report = []
    for kind in ("pairs", "fringe"):
        for number, record in enumerate(marks[kind]):
            shift = 0.0
            if kind == "pairs":
                a, b, count, width, pairs = record
                target, error = triangulate(capture, a, b, pairs)
                apply = marks.get("project_pairs")
                if margin > 0 and (apply is None or number in apply):
                    target, shift = host_margin(target, scalp, probe, margin)
            else:
                a, count, width, uv = record
                target = near_skin(scalp, capture, a, uv, depths)
                error = None
            if (
                not isinstance(count, int)
                or count < 1
                or not np.isfinite(width)
                or width <= 0
            ):
                raise ValueError("Expected positive fiber count and width")
            if marks.get("coherent"):
                from scipy.ndimage import gaussian_filter1d, median_filter

                from .hair_sculpt import sculpt_arc

                # Fit a robust centerline from the two independently observed images.
                # Narrow baselines amplify depth jitter. Filter depth along the
                # first camera's rays, retaining the measured image-plane wave.
                W, K = capture.W[a], capture.K[a]
                uv, depth = project(target, W, K)
                ref = median_filter(depth, 7, mode="nearest")
                depth = gaussian_filter1d(
                    ref + np.clip(depth - ref, -4, 4), 2.25, mode="nearest"
                )
                rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
                target = (rays * depth[:, None] - W[:3, 3]) @ W[:3, :3]
                # The very first visible sample can be far from the real root.
                # Start the handoff on the upper shaft instead of bridging to skin.
                target = target[max(1, len(target) // 6) :]
                take, q = sculpt_arc(
                    p,
                    labels < 0,
                    target,
                    count,
                    width,
                    rng,
                    tail=True,
                    scale=scalp.config.scale,
                )
                if len(take) < count // 2:
                    # A free tip can be hidden in one view. Lock the paired
                    # central span and leave both ends of the fiber untouched.
                    mid = target[2:-2]
                    if len(mid) >= 4:
                        more, interior = sculpt_arc(
                            p,
                            labels < 0,
                            mid,
                            count,
                            width,
                            rng,
                            tail=False,
                            scale=scalp.config.scale,
                        )
                        if len(more) > len(take):
                            take, q = more, interior
                p[take] = q
                labels[take] = len(report)
                report.append(
                    {
                        "kind": kind,
                        "requested": count,
                        "selected": len(take),
                        "max_reprojection_px": error,
                    }
                )
                continue
            axis = unit(target[1] - target[0])
            dist = np.linalg.norm(p[:, 5] - target[0], axis=1)
            rank = dist + 8 * (1 - unit(p[:, 9] - p[:, 3]) @ axis)
            mask = (labels < 0) & (dist < 19)
            take = np.flatnonzero(mask)
            take = take[np.argsort(rank[take])[:count]]
            if not len(take):
                raise ValueError("No available supporting follicles")
            p[take] = connect(p[take], target, width, rng)
            t = np.linspace(0, 1, p.shape[1])[None]
            size = (
                rng.uniform(0.024, 0.039, (len(take), 1))
                if kind == "pairs"
                else rng.uniform(0.017, 0.027, (len(take), 1))
            )
            r[take] = np.minimum(size, r[take, :1]) * (1 - 0.95 * t**3.15)
            labels[take] = len(report)
            report.append(
                {
                    "kind": kind,
                    "requested": count,
                    "selected": len(take),
                    "max_reprojection_px": error,
                    "max_host_adjustment_mm": shift,
                }
            )
    return report


def split_ends(p, r, labels, contour, rng, config=None):
    """Open selected distal clumps. Leave the root region unchanged."""
    from .config import GroomConfig

    cfg = config or GroomConfig.classic()
    tips = p[:, -1]
    x, y, z = tips.T
    long = np.linalg.norm(p[:, 0] - tips, axis=1) > 42 * cfg.scale
    nape = (y > cfg.nape_y) & (z > cfg.center_z)
    side = (
        (y > cfg.side_y) & (z < cfg.center_z) & (np.abs(x - cfg.center_x) > cfg.side_x)
    )
    edge = (contour >= 0) | nape | side
    chance = np.where(nape | side, 0.43, np.where(edge, 0.31, 0.12))
    if cfg.split_probability is not None:
        chance = cfg.split_probability
    selected = long & (rng.random(len(p)) < chance) & (labels < 0)
    ids = np.flatnonzero(selected)
    t = np.linspace(0, 1, p.shape[1])[None, :, None]
    for chunk in range(0, len(ids), 3072):
        rows = ids[chunk : chunk + 3072]
        n = len(rows)
        q = p[rows].astype(float)
        fade = np.clip((t - cfg.split_start) / (1 - cfg.split_start), 0, 1)
        weight = fade**2 * (3 - 2 * fade)
        extent = 1 + weight[:, :, 0] * rng.uniform(-0.092, 0.06, (n, 1))
        q = sample(q, t[:, :, 0] * (1 + (extent - 1) * (1 - cfg.cohesion * 0.8)))
        scale = rng.uniform(0.75, 3.6, (n, 1, 1)) * np.where(
            edge[rows, None, None], 1.34, 1
        )
        scale *= 1 - 0.75 * cfg.cohesion
        q += scatter(q, rng, scale, 0.98) * weight
        q += scatter(q, rng, 0.27 * scale, 3.1) * weight
        q += scatter(q, rng, 0.12 * scale, 6.8) * weight
        # Interpolation can perturb untouched samples even at integer stations.
        p[rows] = np.where(weight > 0, q, p[rows])
        r[rows] *= 1 - weight[:, :, 0] * rng.uniform(0.12, 0.51, (n, 1))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "surface",
        "volume",
        "annotations",
        "capture",
        "groom",
        "marks",
        "output",
    ):
        parser.add_argument(key, type=Path)
    parser.add_argument("--margin-mm", type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.margin_mm) or args.margin_mm < 0:
        parser.error("Invalid host margin")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    scalp = Scalp(
        np.load(args.surface),
        Volume(**dict(np.load(args.volume))),
        json.loads(args.annotations.read_text(encoding="utf-8-sig"))["cap"],
    )
    cap = Capture(args.capture)
    data = dict(np.load(args.groom))
    n = len(data["host"])
    if (
        not n
        or len(data["offsets"]) != n + 1
        or data["offsets"][0] != 0
        or data["offsets"][-1] != len(data["points"])
        or data["points"].shape != (len(data["radii"]), 3)
        or len(np.unique(np.diff(data["offsets"]))) != 1
        or data["offsets"][1] < 12
        or not np.isfinite(data["points"]).all()
        or not np.isfinite(data["radii"]).all()
        or (data["radii"] <= 0).any()
        or not np.isin(data["host"], scalp.eligible).all()
    ):
        raise ValueError("Expected a bound fixed-station archive")
    old = data["points"].reshape(n, -1, 3)
    old_r = data["radii"].reshape(n, -1)
    p = old.copy()
    r = old_r.copy()
    labels = np.full(n, -1, "i4")
    rng = np.random.default_rng(177)
    probe = Probe(out / "cache")
    report = trace_locks(
        scalp,
        cap,
        json.loads(args.marks.read_text(encoding="utf-8-sig")),
        p,
        r,
        labels,
        rng,
        probe,
        args.margin_mm,
    )
    split = split_ends(p, r, labels, data["contour"], rng, scalp.config)
    ids = np.flatnonzero(split | (labels >= 0))
    v = scalp.v * 0.001
    hits, stats = check(
        probe, p[ids] * 0.001, r[ids] * 0.001, data["host"][ids], v, scalp.t
    )
    segments = np.diff(p[ids], axis=1)
    lengths = np.linalg.norm(segments, axis=2)
    turn = (unit(segments[:, 1:]) * unit(segments[:, :-1])).sum(2)
    reject = (
        hits.any(1)
        | (lengths.min(1) < 0.035)
        | (lengths.max(1) > 9)
        | (turn.min(1) < -0.15)
    )
    bad = ids[reject]
    p[bad] = old[bad]
    r[bad] = old_r[bad]
    split[bad] = False
    labels[bad] = -1
    if not np.array_equal(p[:, :2], old[:, :2]):
        raise ValueError("A follicle or departure moved")
    for i, entry in enumerate(report):
        entry["kept"] = int((labels == i).sum())
    trace = labels >= 0
    data["wisp"][trace] = True
    data["contour"][trace] = labels[trace] + data["contour"].max() + 1
    data["points"] = p.reshape(-1, 3)
    data["radii"] = r.ravel()
    np.savez(out / "groom.npz", **data)
    receipt = {
        "locks": report,
        "opened_ends": int(split.sum()),
        "reverted": len(bad),
        "candidate_contacts": stats,
        "note": "New shapes tested in neutral only. Remap guides and verify all states before release.",
    }
    print(receipt, flush=True)
    (out / "proof.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
