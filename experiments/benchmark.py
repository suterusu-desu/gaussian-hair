"""CPU ablations on frozen archives. No cameras, optimizer or rendering required."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from curvilinear_groom import interior_flow
from curvilinear_groom.eval_strands import evaluate
from curvilinear_groom.groom_qa import usability
from curvilinear_groom.interior_flow import rear_grid

from .evaluate import load, measure, verify
from .flux import rebind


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
