"""Whole-population usability. Verify stored long geometry and replay short cohort."""

import argparse
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from curvilinear_groom.groom_qa import usability
from curvilinear_groom.refine import load_curves
from curvilinear_groom.strand_clearance import Probe, check

from .evaluate import load
from .settling import trial


def measure(h, g, short=False):
    p, r, f = g["points"], g["radii"], g["host"]
    root = np.einsum("ijk,ij->ik", h.v[h.t[f]], g["bary"])
    hit, _ = check(h.probe, p * 0.001, r * 0.001, f, h.vm, h.t)
    bad = hit.any(1)
    if not short:
        bad |= h.probe.seat_contacts(h.vm, h.t, p[:, :2] * 0.001, r[:, :2] * 0.001)[1]
        bad |= h.probe.query(
            h.vm, h.t, p[:, 1:] * 0.001, r[:, 1:] * 0.001, seated=False
        ).any(1)
        if len(h.excluded):
            bad |= h.probe.query(
                h.vm, h.excluded, p[:, :2] * 0.001, r[:, :2] * 0.001, seated=False
            ).any(1)
    return usability(
        p, penetrated=bad, root_gap_mm=np.linalg.norm(root - p[:, 0], axis=1)
    )


def run(inputs, p0, p1, output):
    start = time.perf_counter()
    out = {}

    def record(key, row):
        out[key] = row
        output.write_text(json.dumps(out, indent=2, allow_nan=False))
        print(key, time.perf_counter() - start, row, flush=True)

    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as cache:
        h, g, _ = load(inputs, cache)
        record("long_baseline", measure(h, g))
        del g
        for key, path in (("long_p0", p0), ("long_p1", p1)):
            with np.load(path / "geometry.npz") as data:
                record(key, measure(h, dict(data)))
        g = load_curves(inputs / "short.npz")
        with np.load(inputs / "short-body.npz") as mesh:
            h = SimpleNamespace(
                probe=Probe(cache), v=mesh["vertices"], t=mesh["triangles"]
            )
        h.vm = h.v * 0.001

        def bad(q, r, f):
            return check(h.probe, q * 0.001, r * 0.001, f, h.vm, h.t)[0].any(1)

        h.bad = bad
        record("short_baseline_and_p0", measure(h, g, True))
        seed = json.loads((p1 / "benchmark.json").read_text())["seed"]
        ids = np.random.default_rng(seed).choice(len(g["points"]), 512, replace=False)
        g["points"][ids], _ = trial(
            g["points"][ids], h, g["host"][ids], g["radii"][ids]
        )
        record("short_p1", measure(h, g, True))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "p0", "p1", "output"):
        args.add_argument(key, type=Path)
    run(**vars(args.parse_args()))
