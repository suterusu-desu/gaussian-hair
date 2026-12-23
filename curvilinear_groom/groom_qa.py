"""Rooted usability metrics. Supply body tests separately from reference curves."""

import numpy as np
from scipy.spatial import cKDTree


def percentiles(x):
    return np.percentile(x, [50, 90]).tolist()


def usability(
    points, *, penetrated=None, root_gap_mm=None, hairpin_mm=2.0, neighbors=4
):
    """Dense equal-station curves. One boolean and one scalp gap per strand.

    A closed tip returns within hairpin_mm of a segment in the proximal half.
    Disorder is the median signed tangent angle to adjacent fibers at the
    same fractional station, followed by population percentiles.
    """
    p = np.asarray(points, float)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or p.shape[1] < 3
        or not len(p)
        or neighbors < 1
        or hairpin_mm < 0
    ):
        raise ValueError("Expected sampled 3D strands and valid thresholds")
    d = np.diff(p, axis=1)
    length = np.linalg.norm(d, axis=2, keepdims=True)
    if not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError("Invalid edge")
    t = d / length
    cos = (t[:, 1:] * t[:, :-1]).sum(2)
    half = d.shape[1] // 2
    offset = p[:, -1:] - p[:, :half]
    closest = ((offset * t[:, :half]).sum(2, keepdims=True)).clip(0, length[:, :half])
    distance = np.linalg.norm(offset - closest * t[:, :half], axis=2)
    angles = []
    k = min(len(p), neighbors + 1)
    if k > 1:
        for x, v in zip(p.transpose(1, 0, 2)[:-1], t.transpose(1, 0, 2), strict=True):
            ix = cKDTree(x).query(x, k=k)[1]
            dot = (v[:, None] * v[ix]).sum(2)
            # Coincident positions may omit self, so do not discard the first blindly.
            dot[ix == np.arange(len(p))[:, None]] = -2.0
            angles.append(
                np.median(np.arccos(np.sort(dot, axis=1)[:, 1:].clip(-1, 1)), axis=1)
            )
    result = {
        "strands": len(p),
        "hairpins": int((distance.min(1) <= hairpin_mm).sum()),
        "disorder_deg": percentiles(np.rad2deg(angles)) if angles else None,
        "penetration_pct": None,
        "root_gap_mm": None,
    }
    for angle in (120, 130):
        turns = cos <= np.cos(np.deg2rad(angle)) + 1.0e-12
        result[f"turns_{angle}"] = int(turns.sum())
        result[f"strands_{angle}"] = int(turns.any(1).sum())
    if penetrated is not None:
        mask = np.asarray(penetrated)
        if mask.dtype != bool or mask.shape != (len(p),):
            raise ValueError("Need a boolean per strand")
        result["penetration_pct"] = float(100 * mask.mean())
    if root_gap_mm is not None:
        gaps = np.asarray(root_gap_mm)
        if gaps.shape != (len(p),) or not np.isfinite(gaps).all() or min(gaps) < 0:
            raise ValueError("Invalid root gaps")
        result["root_gap_mm"] = percentiles(gaps)
    return result


def body_usability(
    points,
    radii,
    faces,
    vertices,
    triangles,
    probe,
    *,
    scalp=None,
    excluded=None,
    **options,
):
    """Measure physical breaches and closest scalp-triangle gaps in mm.

    scalp and excluded are triangle arrays indexing the same body vertices.
    Seated first edges allow only initial support on permitted tissue.
    """
    from .strand_binding import triangle_feet
    from .strand_clearance import check

    if probe.exe is None:
        raise RuntimeError("Native clearance probe required")
    p, r, v = points * 0.001, radii * 0.001, vertices * 0.001
    scalp = triangles if scalp is None else scalp
    if np.any(faces < 0) or np.any(faces >= len(triangles)) or not len(scalp):
        raise ValueError("Invalid attachment or empty scalp")
    bad, stats = check(probe, p, r, faces, v, triangles)
    breach = bad.any(1)
    breach |= probe.query(v, triangles, p[:, 1:], r[:, 1:], seated=False).any(1)
    breach |= probe.seat_contacts(v, triangles, p[:, :2], r[:, :2])[1]
    if excluded is not None and len(excluded):
        breach |= probe.query(v, excluded, p[:, :2], r[:, :2], seated=False).any(1)
    ids = probe.query(v, scalp, p[:, :1])[:, 0]
    if (ids < 0).any():
        raise ValueError("Missing scalp projection")
    foot, _ = triangle_feet(points[:, 0], vertices[scalp[ids]])
    gap = np.linalg.norm(points[:, 0] - foot, axis=1)
    return {
        **usability(points, penetrated=breach, root_gap_mm=gap, **options),
        "seated_check": stats,
    }
