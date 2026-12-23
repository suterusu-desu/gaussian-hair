"""Trace visible relief in cylindrical sections of a registered hair sculpt."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from .auto_seed import connect
from .config import domain, load_mesh
from .hair_volume import Volume


def ridges(xyz, center, count, scale):
    """Associate outward crests by depth continuity and turning rate."""
    if type(count) is not int or not 1 <= count <= 4096 or not np.isfinite(xyz).all():
        raise ValueError("Invalid shell samples or trace budget")
    x, y, z = (xyz - center).T
    top, bottom = np.percentile(y, [0.5, 99.5])
    if bottom - top < 20 * scale:
        raise ValueError("Insufficient vertical shell coverage")
    rows = 96
    bins = 240
    angles = np.arctan2(z, x)
    a = np.floor(angles * bins / (2 * np.pi)).astype(int) % bins
    b = np.floor((y - top) / (bottom - top) * rows).astype(int).clip(0, rows - 1)
    depth = np.zeros((rows, bins))
    np.maximum.at(depth, (b, a), np.hypot(x, z))
    # Sparse tessellations need local interpolation. Never continue a trace
    # through an unsupported hole in the depth map.
    blur = lambda d: gaussian_filter(d, (0.85, 1.4), mode=("nearest", "wrap"))
    support = blur((depth > 0).astype(float))
    field = blur(depth) / np.maximum(support, 1e-8)
    relief = field - gaussian_filter1d(field, 4, axis=1, mode="wrap")
    peak = relief >= maximum_filter1d(relief, 5, axis=1, mode="wrap")
    u = (np.arange(bins) + 0.5) * 2 * np.pi / bins
    height = top + (bottom - top) * (np.arange(rows) + 0.5) / rows
    grid = (
        np.stack(
            [
                field * np.cos(u),
                np.broadcast_to(height[:, None], field.shape),
                field * np.sin(u),
            ],
            2,
        )
        + center
    )
    middle = rows // 2
    candidates = np.flatnonzero(
        (support[middle] > 0.085) & (field[middle] > 15 * scale)
    )
    if not len(candidates):
        raise ValueError("No supported shell ridges")
    order = np.argsort(
        -peak[middle, candidates].astype(float) - 0.05 * relief[middle, candidates]
    )
    for j in range(count):
        start = candidates[order[j % len(order)]]
        halves = []
        for sign in (-1, 1):
            trace = []
            k = start
            prev = grid[middle, k]
            velocity = np.zeros(3)
            for row in range(middle + sign, rows if sign > 0 else -1, sign):
                idx = (k + np.arange(-8, 9)) % bins
                points = grid[row, idx]
                jump = np.linalg.norm(points - prev, axis=1)
                err = np.linalg.norm(points - prev - 0.55 * velocity, axis=1)
                score = (
                    err / scale
                    - 0.28 * np.clip(relief[row, idx], -4 * scale, 4 * scale) / scale
                    - 1.25 * peak[row, idx]
                )
                score[
                    (support[row, idx] < 0.05)
                    | (jump > max(18 * scale, 3 * (bottom - top) / rows))
                ] = np.inf
                if not np.isfinite(score).any():
                    break
                k = idx[np.argmin(score)]
                pos = grid[row, k]
                velocity = 0.35 * velocity + 0.65 * (pos - prev)
                trace.append(pos)
                prev = pos
            halves.append(trace)
        path = halves[0][::-1] + [grid[middle, start]] + halves[1]
        if len(path) > rows // 3:
            yield np.array(path)


def shell_volume(xyz, step):
    if not np.isfinite(step) or step <= 0 or not np.isfinite(xyz).all():
        raise ValueError("Invalid shell scale")
    origin = xyz.min(0) - 6 * step
    shape = np.ceil((xyz.max(0) - origin) / step + 7)
    if np.prod(shape) > 32_000_000:
        raise ValueError("Oversized shell")
    density = np.zeros(shape.astype(int), "f4")
    density[tuple(np.rint((xyz - origin) / step).astype(int).T)] = 1
    density = gaussian_filter(density, 1.5)
    return Volume(origin, step, density, np.ones_like(density))


def extract(job):
    cfg = job.meta["mesh_guides"]
    shell = load_mesh(job.root / cfg["shell"], scale=cfg.get("mm_per_unit", 1))
    host = job.mesh
    eligible, _ = domain(host)
    area = host["vertices"][eligible]
    center = (area.min(0) + area.max(0)) / 2
    scale = np.ptp(area[:, 0]) / 146
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid scalp scale")
    v = shell["vertices"]
    tri = shell["triangles"]
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "iu"
        or len(tri) < 1
        or tri.min() < 0
        or tri.max() >= len(v)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid shell triangles")
    if len(v) < 30000:
        v = np.vstack([v, v[tri].mean(1)])
    # A combined head and coiffure often contains a second face.
    # Keep exterior relief away from the exposed central face.
    x, y, z = (v - center).T
    mask = (
        (abs(x) > 0.32 * np.ptp(area[:, 0]))
        | (z > 0)
        | (y < -0.36 * np.ptp(area[:, 1]))
    )
    v = v[mask]
    if len(v) < 16:
        raise ValueError("Shell has no hair samples")
    volume = shell_volume(v, job.meta.get("voxel_mm", 2.5))
    volume.save(job.root / "volume.npz")
    (job.root / "split.json").write_text(
        json.dumps({"manifest": job.tag, "train": [], "hold": [], "source": "shell"})
    )
    _, s = job.surface()
    lines = list(ridges(v, center, cfg.get("count", 128), scale))
    curves, h = connect(s, lines)
    distance = cKDTree(v).query(curves[:, 4:])[0]
    initial = {
        "curves": curves,
        "host": h,
        "width": np.full(len(h), 4 * scale),
        "gray": np.full(len(h), 0.35),
        "confidence": np.exp(-np.median(distance, 1) / (5 * scale)),
        "view": np.full(len(h), -1),
    }
    job._initial(s, initial)
    np.savez(job.root / f"fit-{job.meta.get('steps', 100)}.npz", **initial)
