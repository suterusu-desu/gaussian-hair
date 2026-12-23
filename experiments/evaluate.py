"""Reproducible diagnostics for a body-registered measured-flow archive."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from curvilinear_groom.config import load_mesh
from curvilinear_groom.raycast import cast
from curvilinear_groom.refine import load_curves
from curvilinear_groom.strand_binding import contacts, unit
from curvilinear_groom.strand_clearance import Probe

from .flux import (
    Host,
    arc,
    arch,
    crossing,
    layers,
    rebind,
    redistribute,
    sectors,
    shell_flux,
)


def area_stats(count, area):
    """Relative density, area-weighted. Includes empty cells."""
    a = area / area.sum()
    actual = count / count.sum()
    return {
        "cv": float(np.sqrt(np.sum((actual - a) ** 2 / a))),
        "tv": float(abs(actual - a).sum() / 2),
        "peak": float((actual / a).max()),
        "empty": int((count == 0).sum()),
    }


def allocation(host, g, field):
    h, w = host.height, host.width
    counts = []
    for y in h + w * np.array([-0.12, 0, 0.12]):
        rows, q = crossing(g["points"], y)
        if not len(rows):
            continue
        where = sectors(q, host.center)
        actual = np.bincount(where, minlength=4)
        flux = shell_flux(field, host.center, y, 0.04 * w)
        if flux is None or not flux.sum():
            continue
        path = g["points"][rows, :, 1]
        j = ((path[:, :-1] < y) & (path[:, 1:] >= y)).argmax(1)
        a = np.arange(len(rows))
        t = (y - path[a, j]) / (path[a, j + 1] - path[a, j])
        r = g["radii"]
        local = r[rows, j] * (1 - t) + r[rows, j + 1] * t
        weight = local**2
        counts.append(
            {
                "height": float(y),
                "counts": actual.tolist(),
                "front": float(actual[:2].sum() / actual.sum()),
                "front_area": float(weight[where < 2].sum() / weight.sum()),
                "front_diameter": float(local[where < 2].sum() / local.sum()),
                "reference": (flux / flux.sum()).tolist(),
                "sector_tv": float(
                    abs(actual / actual.sum() - flux / flux.sum()).sum() * 0.5
                ),
                "scalp": area_stats(
                    np.bincount(
                        host.cell[g["host"][rows]], minlength=len(host.measure)
                    ),
                    host.measure,
                ),
            }
        )
    return counts


def cavities(host, g, field):
    """Free depth behind the neck in three horizontal slices, each eight columns."""
    w = host.width
    x0, _, z0 = host.center
    rows = []
    for y in host.bottom + w * np.array([0.28, 0.43, 0.58]):
        _, q = crossing(g["points"], y)
        x = x0 + w * 0.06 * (np.arange(8) - 3.5)
        origin = np.column_stack(
            [x, np.full(len(x), y), np.full(len(x), host.v[:, 2].max() + w)]
        )
        hit, _, dist = cast(host.scene, origin, np.tile([0, 0, -1.0], (len(x), 1)))
        skin = origin[:, 2] - dist
        f = field["x"]
        rear = f[(f[:, 2] > z0) & (abs(f[:, 1] - y) < 0.06 * w)]
        for col, xj in enumerate(x):
            support = rear[abs(rear[:, 0] - xj) < 0.04 * w, 2]
            if hit[col] < 0 or len(support) < 5:
                continue
            span = float(np.percentile(support, 90) - skin[col])
            if span < 0.12 * w:
                continue
            p = q[abs(q[:, 0] - xj) < 0.03 * w]
            u = (p[:, 2] - skin[col]) / span
            bins = np.histogram(u, np.linspace(0.0, 1.0, 11))[0]
            good = np.flatnonzero(bins >= 5)
            empty = np.diff(np.r_[-1, good, 10]) - 1
            rows.append(
                {
                    "y": float(y),
                    "x": float(xj),
                    "span": span,
                    "hist": bins.tolist(),
                    "void_mm": float(empty.max() * span / 10),
                    "filled": len(good),
                }
            )
    if not rows:
        return None
    return {
        "mean_void_mm": float(np.mean([r["void_mm"] for r in rows])),
        "worst_void_mm": float(max(r["void_mm"] for r in rows)),
        "occupied": float(np.mean([r["filled"] for r in rows]) / 10),
        "rays": rows,
    }


def seam_stats(host, g):
    p = g["points"]
    w = host.width
    root = p[:, 0]
    z = root[:, 2]
    eligible = (abs(host.side(root)) < 0.06 * w) & (root[:, 1] < host.center[1])
    eligible &= (z >= host.part[0, 0]) & (z <= host.part[-1, 0])
    rows = np.flatnonzero(eligible)
    along = arc(p[rows])
    rows = rows[along[:, -1] > 0.18 * w]
    if not len(rows):
        return None
    normal = host.normals(g["host"][rows])
    q = p[rows]
    u = arc(q)
    exit_deg = np.degrees(
        np.arcsin(np.clip((unit(q[:, 1] - q[:, 0]) * normal).sum(1), -1, 1))
    )
    height = []
    for station in (0.04, 0.08, 0.12, 0.16):
        a = np.arange(len(q))
        j = (u < station * w).sum(1)
        t = (station * w - u[a, j - 1]) / (u[a, j] - u[a, j - 1])
        sample = q[a, j - 1] + t[:, None] * (q[a, j] - q[a, j - 1])
        face, _, d = cast(host.scene, sample, -normal)
        height.append(np.where((face >= 0) & (d < 0.2 * w), d, np.nan))
    ramp = host.side(q) * np.sign(host.side(root[rows]))[:, None]
    return {
        "n": len(q),
        "angle_in_band": float(np.mean((exit_deg >= 20) & (exit_deg <= 35))),
        "exit_degrees": np.percentile(exit_deg, [10, 50, 90]).tolist(),
        "median_height_mm": np.nanmedian(height, axis=1).tolist(),
        "iqr_height_mm": np.diff(np.nanpercentile(height, [25, 75], axis=1), axis=0)[
            0
        ].tolist(),
        "valid": float(np.isfinite(height).mean()),
        "crossings": int(np.any((u <= 0.16 * w) & (ramp < 0), axis=1).sum()),
    }


def direction(host, g, field, paired=None):
    """Distance and unoriented angle on the same measured samples for every variant."""
    x = field["x"]
    p = g["points"]
    mid = (p[:, 1:] + p[:, :-1]) * 0.5
    tree = cKDTree(mid.reshape(-1, 3), leafsize=32)
    lengths = []
    errors = []
    for start in range(0, len(x), 8192):
        block = x[start : start + 8192]
        ids = tree.query(block, k=8, workers=2)[1]
        i, j = np.divmod(ids, p.shape[1] - 1)
        rel = block[:, None] - p[i, j]
        edge = p[i, j + 1] - p[i, j]
        t = np.clip(
            (rel * edge).sum(2) / np.maximum((edge * edge).sum(2), 1.0e-9), 0, 1
        )
        d = np.linalg.norm(rel - edge * t[:, :, None], axis=2)
        lengths.extend(d.min(1))
        match = unit(edge[np.arange(len(block)), d.argmin(1)])
        cos = np.abs((match * field["direction"][start : start + len(block)]).sum(1))
        errors.extend(np.degrees(np.arccos(np.minimum(1, cos))))
    w = field["confidence"].astype(float)
    distance = np.array(lengths)
    angle = np.array(errors)
    near = distance <= 0.04 * host.width
    weight = w * near
    if not weight.sum():
        return None
    overlap = {}
    if paired is not None:
        if not paired:
            paired.extend([near, angle])
        common = near & paired[0]
        if w[common].sum():
            overlap = {
                "paired_weight": float(w[common].sum() / w.sum()),
                "paired_delta": float(
                    np.average((angle - paired[1])[common], weights=w[common])
                ),
            }
    return {
        **overlap,
        "coverage": float(weight.sum() / w.sum()),
        "angle_near": float(np.average(angle, weights=weight)),
        "angle_all": float(np.average(angle, weights=w)),
        "angle_miss_90": float(np.average(np.where(near, angle, 90.0), weights=w)),
        "distance_p50_p90": np.percentile(distance, [50, 90]).tolist(),
    }


def measure(h, g, f, paired=None):
    return {
        "allocation": allocation(h, g, f),
        "cavity": cavities(h, g, f),
        "seam": seam_stats(h, g),
        "direction": direction(h, g, f, paired),
    }


def load(folder, cache):
    mesh = load_mesh(folder / "body.glb", scale=1000)
    mask = np.load(folder / "head-masks.npz")
    excluded = ~mask["scalp_faces"] | mask["exclude_faces"]
    triangles = mesh["triangles"]
    labels = np.load(folder / "eligibility.npz")["eligible"]
    if excluded[labels].any():
        raise ValueError("Excluded growth surface")
    part = np.array(json.loads((folder / "part.json").read_text()))
    probe = Probe(cache)
    if probe.exe is None:
        raise RuntimeError("Compile the CPU clearance probe for this benchmark")
    host = Host(
        mesh["vertices"],
        triangles,
        labels,
        triangles[: len(excluded)][excluded],
        part,
        probe,
    )
    field = dict(np.load(folder / "flow.npz"))
    groom = load_curves(folder / "groom.npz")
    # The positional experiment cannot relabel production materials or UVs.
    groom = {k: groom[k] for k in ("points", "radii", "host", "bary", "parent")}
    return host, groom, field


def verify(host, g):
    p = g["points"]
    roots = np.einsum("ijk,ij->ik", host.v[host.t[g["host"]]], g["bary"])
    residual = float(np.linalg.norm(roots - p[:, 0], axis=1).max())
    if residual > 1.0e-4 or (g["radii"] <= 0).any():
        raise ValueError("Broken attachment or radius")
    bad = host.bad(p, g["radii"], g["host"])
    center = contacts(p * 0.001, host.vm, host.t)
    return {
        "centerline": int(center.sum()),
        "max_root_mm": residual,
        "segments": len(p) * (p.shape[1] - 1),
        "bad": int(bad.sum()),
    }


def run(source, out, seed, save=False):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as cache:
        host, g, field = load(source, cache)
        hashes = {}
        for name in (
            "flow.npz",
            "groom.npz",
            "part.json",
            "body.glb",
            "head-masks.npz",
            "eligibility.npz",
        ):
            with (source / name).open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        data = {"inputs": hashes, "seed": seed, "width": float(host.width)}
        paired = []
        stages = [
            ("baseline", dict),
            ("transfer", lambda: redistribute(host, g, field, rng)),
            ("layers", lambda: layers(host, g, field, rng)),
            ("rebind", lambda: rebind(host, g, rng)),
            ("arch", lambda: arch(host, g, field)),
        ]
        if not len(crossing(g["points"], host.height)[0]):
            stages = stages[:1]
            data["abstained"] = "No chest crossing in existing stock"
        for name, solve in stages:
            t = time.perf_counter()
            result = solve()
            elapsed = time.perf_counter() - t
            row = {
                "seconds": elapsed,
                "solve": result,
                **measure(host, g, field, paired),
            }
            if name in ("baseline", "arch"):
                row["validation"] = verify(host, g)
            data[name] = row
            print(
                name,
                elapsed,
                result,
                row["direction"],
                row.get("validation"),
                flush=True,
            )
            (out / "benchmark.json").write_text(
                json.dumps(data, indent=2, allow_nan=False)
            )
        if any(
            data[k]["validation"][m]
            for k in ("baseline", "arch")
            if k in data
            for m in ("bad", "centerline")
        ):
            raise ValueError("Body clearance failed")
        if save:
            # Position-only experimental archive. Do not ship stale UVs or materials.
            np.savez(
                out / "geometry.npz",
                **{key: g[key] for key in ("points", "host", "bary", "radii")},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", action="store_true")
    options = parser.parse_args()
    run(options.inputs, options.output, options.seed, options.save)
