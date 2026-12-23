"""CPU ablations on frozen archives. No cameras, optimizer or rendering required."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from curvilinear_groom import interior_flow
from curvilinear_groom.eval_strands import evaluate
from curvilinear_groom.groom_qa import usability
from curvilinear_groom.raycast import cast

from .evaluate import load, measure, verify
from .flux import rebind


def rear_grid(host, field, seed):
    """Fitted posterior columns. No inferred constraints on the lower neck."""
    w = host.width
    origin = host.center + w * np.array([-0.50, 0, 0])
    step = w / 32
    shape = (33, int((host.height - origin[1]) / step) + 1, 48)
    grid = np.moveaxis(np.indices(shape), 0, -1) * step + origin
    xy = grid[:, :, 0, :2].reshape(-1, 2)
    ray = np.column_stack([xy, np.full(len(xy), host.v[:, 2].max() + w)])
    face, _, dist = cast(host.scene, ray, np.tile([0.0, 0.0, -1.0], (len(xy), 1)))
    z = ray[:, 2] - dist
    x = field["x"]
    candidates = np.flatnonzero(x[:, 2] > origin[2] + w * 0.25)
    neighborhoods = cKDTree(x[candidates, :2]).query_ball_point(xy, w * 0.055)
    upper = np.full(len(xy), -1.0)
    sample = np.zeros(len(xy), int)
    for i, ids in enumerate(neighborhoods):
        if len(ids) < 5 or face[i] < 0:
            continue
        idx = candidates[ids]
        upper[i] = np.percentile(x[idx, 2], 90)
        sample[i] = idx[
            np.argmin(np.linalg.norm(x[idx] - np.r_[xy[i], upper[i]], axis=1))
        ]
    depth = grid[..., 2].reshape(len(xy), -1)
    mask = (depth >= z[:, None]) & (depth <= upper[:, None])
    mask[mask.sum(1) < 3] = False
    mask = mask.reshape(shape)
    shell = mask & ~np.roll(mask, -1, axis=2)
    shell[:, :, -1] = mask[:, :, -1]
    inner = mask & ~np.roll(mask, 1, axis=2)
    inner[:, :, 0] = mask[:, :, 0]
    scalp = inner.copy()
    valid = np.zeros(len(face), bool)
    valid[face >= 0] = host.cell[face[face >= 0]] >= 0
    scalp &= valid.reshape(shape[:2])[..., None]
    axes = np.zeros_like(grid)
    normals = np.zeros_like(grid)
    idx = sample[shell.any(2).ravel()]
    shell_xyz = grid[shell]
    axes[shell] = interior_flow.sign_axes(
        shell_xyz, field["direction"][idx], seed=seed, max_distance=step * 3
    )
    normals[scalp] = host.normals(face[scalp.any(2).ravel()])
    solution = interior_flow.interior(mask, shell, axes, scalp, normals)
    residual = np.zeros_like(solution)
    for axis in range(3):
        for sign in (-1, 1):
            ok = mask & np.roll(mask, sign, axis)
            np.moveaxis(ok, axis, 0)[0 if sign == 1 else -1] = False
            residual[ok] += (np.roll(solution, sign, axis) - solution)[ok]
    free = mask & ~(shell | scalp)
    stats = {
        "voxels": int(mask.sum()),
        "shell": int(shell.sum()),
        "scalp": int(scalp.sum()),
        "max_residual": float(abs(residual[free]).max()),
        "trials": 100,
    }

    def sample_grid(points):
        coords = ((points - origin) / step).T
        v = np.column_stack(
            [
                map_coordinates(channel, coords, order=1)
                for channel in solution.transpose(3, 0, 1, 2)
            ]
        )
        stats.update(
            queries=len(v), supported=int((np.linalg.norm(v, axis=1) > 0.1).sum())
        )
        return v

    return sample_grid, stats


def cohort(g, ids, reference, host=None):
    p = g["points"][ids]
    checks = {}
    if host is not None:
        face = g["host"][ids]
        root = np.einsum("ijk,ij->ik", host.v[host.t[face]], g["bary"][ids])
        r = g["radii"][ids] * 0.001
        m = p * 0.001
        hits = host.probe.query(host.vm, host.t, m[:, 1:], r[:, 1:], seated=False).any(
            1
        )
        hits |= host.probe.seat_contacts(host.vm, host.t, m[:, :2], r[:, :2])[1]
        if len(host.excluded):
            hits |= host.probe.query(
                host.vm, host.excluded, m[:, :2], r[:, :2], seated=False
            ).any(1)
        checks = {
            "root_gap_mm": np.linalg.norm(p[:, 0] - root, axis=1),
            "penetrated": hits,
        }
    return {
        "qa": usability(p, **checks),
        "directed": evaluate(p, reference, bidirectional=False),
        "axial": evaluate(p, reference),
    }


def short_run(source, out, phase, seed):
    from .control import control

    row = control(source, phase, seed)
    (out / "short.json").write_text(json.dumps(row, indent=2, allow_nan=False))


def run(source, out, phase, seed):
    out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    data = {"seed": seed, "phase": phase, "hashes": {}}
    for file in sorted(source.iterdir()):
        if file.is_file():
            with file.open("rb") as f:
                data["hashes"][file.name] = hashlib.file_digest(f, "sha256").hexdigest()
    short_run(source, out, phase, seed)
    print("short", time.perf_counter() - t, flush=True)
    with tempfile.TemporaryDirectory() as cache:
        h, g, field = load(source, cache)
        rng = np.random.default_rng(seed)
        ids = np.random.default_rng(seed).choice(len(g["points"]), 512, replace=False)
        reference = g["points"][ids].copy()
        paired = []

        def record(key):
            row = measure(h, g, field, paired)
            row["validation"] = verify(h, g)
            row["cohort"] = cohort(g, ids, reference, h)
            if key == "scale":
                from curvilinear_groom.groom_qa import body_usability

                row["population"] = body_usability(
                    g["points"],
                    g["radii"],
                    g["host"],
                    h.v,
                    h.t,
                    h.probe,
                    scalp=h.t[h.eligible],
                    excluded=h.excluded,
                )
            data[key] = row
            data["seconds"] = time.perf_counter() - t
            (out / "benchmark.json").write_text(
                json.dumps(data, indent=2, allow_nan=False)
            )
            print(key, data["seconds"], row["validation"], flush=True)
            if row["validation"]["centerline"] or row["validation"]["bad"]:
                raise ValueError("Unsafe result")

        record("baseline")
        start = time.perf_counter()
        sample, stats = rear_grid(h, field, seed)
        data["grid"] = stats
        stats["seconds"] = time.perf_counter() - start
        print(stats, flush=True)
        data["transport"] = interior_flow.transport_interior(h, g, field, rng, sample)
        data["p0_seconds"] = time.perf_counter() - start
        print(data["transport"], stats, flush=True)
        if phase in ("p1", "scale"):
            from curvilinear_groom.root_throat import dimensional_arch, pair_crossings

            from .settling import trial

            start = time.perf_counter()
            data["seats"] = rebind(h, g, rng)
            data["crossings"] = pair_crossings(h, g)
            data["arch"] = dimensional_arch(h, g, field)
            selected = slice(None) if phase == "scale" else ids
            q, data["settle"] = trial(
                g["points"][selected], h, g["host"][selected], g["radii"][selected]
            )
            g["points"][selected] = q
            data["p1_seconds"] = time.perf_counter() - start
            print(data["arch"], data["settle"], flush=True)
        record(phase)
        np.savez(
            out / "geometry.npz",
            **{key: g[key] for key in ("points", "radii", "host", "bary")},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("phase", choices=("p0", "p1", "scale"))
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    run(args.inputs, args.output, args.phase, args.seed)
