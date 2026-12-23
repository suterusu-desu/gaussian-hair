"""Bounded guide and clearance trial shared by both frozen controls."""

import numpy as np

from curvilinear_groom.finish_fields import clamp_finish
from curvilinear_groom.macro_guides import build
from curvilinear_groom.precision_refine import sheet_comb
from curvilinear_groom.xpbd_settle import clear_rest, conformal_skin, settle


def trial(points, host, faces, radii):
    rest = np.asarray(points, float)
    comb = sheet_comb(rest)
    guides = build(comb, np.ptp(rest[:, 0, 0]) * 0.5)
    moved = settle(guides.curves)
    selected = guides.owner >= 0
    # Rotate in bounded batches so full populations do not materialize
    # twelve million simultaneous 3 by 3 per-station rotation matrices.
    move = np.empty_like(rest)
    for start in range(0, len(rest), 1024):
        sl = slice(start, start + 1024)
        keep = selected[sl]
        q = comb[sl].copy()
        if keep.any():
            j = guides.owner[sl][keep]
            q[keep] = conformal_skin(
                q[keep], guides.curves[j], moved[j], guides.bind_u[sl][keep]
            )
        move[sl] = clamp_finish(rest[sl], q - rest[sl], 2.0)
    move[:, :2] = 0
    del comb
    proposal, fallback = clear_rest(rest, rest + move, host, faces, radii)

    def edge(x):
        return np.linalg.norm(np.diff(x, axis=1), axis=2)

    # Quantize before checking the stored paths as well.
    stored = proposal.astype(points.dtype)
    reject = host.bad(stored, radii, faces)
    stored[reject] = points[reject]
    stats = {
        "strands": len(rest),
        "guides": len(moved),
        "bound": int(selected.sum()),
        "fallbacks": fallback,
        "rounding_reject": int(reject.sum()),
        "changed": int(np.any(stored != points, axis=(1, 2)).sum()),
        "max_length_error_mm": float(
            abs(edge(stored.astype(float)) - edge(rest)).max()
        ),
        "displacement_mm": np.percentile(
            np.linalg.norm(stored - rest, axis=2), [50, 90, 100]
        ).tolist(),
    }
    return stored, stats
