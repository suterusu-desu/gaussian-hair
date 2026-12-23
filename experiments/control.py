"""Short control on a verified same-topology surface in millimetres."""

import tempfile
from types import SimpleNamespace

import numpy as np

from curvilinear_groom.eval_strands import evaluate
from curvilinear_groom.groom_qa import usability
from curvilinear_groom.path_flux import crossing
from curvilinear_groom.refine import load_curves
from curvilinear_groom.strand_clearance import Probe, check


def inspect(g, h, ids, reference):
    p = g["points"]
    x = np.einsum("ijk,ij->ik", h.v[h.t[g["host"]]], g["bary"])
    gap = np.linalg.norm(x - p[:, 0], axis=1)
    if gap.max() > 1.0e-4:
        raise ValueError("Mismatched surface")
    bad, stats = check(h.probe, p * 0.001, g["radii"] * 0.001, g["host"], h.vm, h.t)
    return {
        "validation": stats,
        "max_root_mm": float(gap.max()),
        "qa": usability(p[ids], penetrated=bad[ids].any(1), root_gap_mm=gap[ids]),
        "axial": evaluate(p[ids], reference),
        "directed": evaluate(p[ids], reference, bidirectional=False),
    }


def control(source, phase, seed):
    g = load_curves(source / "short.npz")
    p = g["points"]
    x = p[:, 0]
    section = float(x[:, 1].max() + 1.1 * np.ptp(x[:, 0]))
    ids = np.random.default_rng(seed).choice(len(p), 512, replace=False)
    reference = p[ids].copy()
    row = {
        "total": len(p),
        "segments": int(len(p) * (p.shape[1] - 1)),
        "section_mm": section,
        "crossings": len(crossing(p, section)[0]),
    }
    if row["crossings"]:
        raise ValueError("Expected a short negative control")
    with (
        np.load(source / "short-body.npz") as body,
        tempfile.TemporaryDirectory() as cache,
    ):
        h = SimpleNamespace(v=body["vertices"], t=body["triangles"], probe=Probe(cache))
        h.vm = h.v * 0.001
        if h.probe.exe is None:
            raise RuntimeError("Need native clearance probe")
        row["baseline"] = inspect(g, h, ids, reference)
        if phase in ("p1", "scale"):
            from .settling import trial

            def bad(q, r, f):
                return check(h.probe, q * 0.001, r * 0.001, f, h.vm, h.t)[0].any(1)

            h.bad = bad
            selected = slice(None) if phase == "scale" else ids
            q, metrics = trial(
                p[selected], h, g["host"][selected], g["radii"][selected]
            )
            p[selected] = q
            row.update(settle=metrics)
        row["retained"] = inspect(g, h, ids, reference)
        if phase == "scale":
            from curvilinear_groom.groom_qa import body_usability

            row["population"] = body_usability(
                p, g["radii"], g["host"], h.v, h.t, h.probe
            )
        if row["retained"]["validation"]["affected_strands"]:
            raise ValueError("Unsafe short control")
    return row
