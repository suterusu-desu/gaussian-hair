"""Continuous tapered-shaft clearance on the geometry an engine actually reads."""

from __future__ import annotations

import numpy as np

from .strand_binding import frame
from .strand_clearance import adjust, check


def sample_radii(points, radii, fractions):
    """Interpolate widths at the same physical arc lengths as the resampled shaft."""
    segment = np.linalg.norm(np.diff(points, axis=1), axis=2).clip(1e-7)
    arc = np.column_stack((np.zeros(len(points)), np.cumsum(segment, axis=1)))
    arc /= arc[:, -1:]
    return np.stack(
        [np.interp(fractions, u, r) for u, r in zip(arc, radii, strict=True)]
    )


class Sweep:
    """Analytic segment tests on the complete collision mesh, including pinnae."""

    def __init__(self, mesh, probe, *, body=None):
        self.mesh = mesh
        self.probe = probe
        self.body = body
        self.v = np.asarray(mesh["vertices"] if body is None else body.v, float)
        self.t = mesh["triangles"] if body is None else body.t
        self.metres = self.v * 0.001

    def failures(self, p, r, host):
        """Only continuous proximal support on allowed growth faces is exempt."""
        from .pipeline import excluded_seats

        if (
            p.ndim != 3
            or p.shape[2] != 3
            or p.shape[1] < 2
            or r.shape != p.shape[:2]
            or host.shape != (len(p),)
            or not np.isfinite(p).all()
            or not (np.isfinite(r) & (r > 0)).all()
            or host.dtype.kind not in "iu"
            or (host < 0).any()
            or (host >= len(self.t)).any()
        ):
            raise ValueError("Invalid packed fiber geometry or binding")
        xyz, width = p * 0.001, r * 0.001
        bad, stats = check(self.probe, xyz, width, host, self.metres, self.t)
        _, returns = self.probe.seat_contacts(
            self.metres, self.t, xyz[:, :2], width[:, :2]
        )
        excluded = excluded_seats(self.mesh, self.probe, p, r, body=self.body)
        bad[:, 0] |= returns | excluded
        # The analytic sweep permits the first half millimeter of arc. If
        # the first edge is shorter, the next edge must still be fully free.
        short = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) < 0.501
        if short.any() and p.shape[1] > 2:
            bad[short, 1:] |= self.probe.query(
                self.metres, self.t, xyz[short, 1:], width[short, 1:], seated=False
            )
        stats.update(
            strands=len(p),
            segments=bad.size,
            seat_returns=int(returns.sum()),
            excluded_seats=int(excluded.sum()),
            affected_strands=int(bad.any(1).sum()),
        )
        return bad, stats

    def verify(self, p, r, host):
        bad, stats = self.failures(p, r, host)
        if bad.any():
            raise ValueError(f"Packed fibers intersect host: {stats}")
        return stats

    def correct(self, points, radii, host, *, decode, limit=1.5):
        """Enforce clearance *after* resampling, storage rounding and decoding.

        Refit only colliding edges and their immediate neighbors. Each round
        starts with the last decoded polylines. Never shrink the radius,
        remove a strand or move the authored root to pass the test.
        """
        xyz = np.asarray(points, float).copy()
        pending = np.arange(len(xyz))
        adjusted = 0
        for iteration in range(8):
            q = decode(xyz[pending], pending)
            face = host[pending]
            width = radii[pending]
            bad, stats = self.failures(q, width, face)
            needs = bad.any(1)
            if not needs.any():
                return xyz, {
                    "corrected": adjusted,
                    "iterations": iteration,
                    "largest_correction_mm": float(
                        np.linalg.norm(xyz - points, axis=2).max()
                    ),
                }
            if iteration == 0:
                adjusted = int(needs.sum())
            pending = pending[needs]
            if iteration == 7:
                break
            old, hits = q[needs], bad[needs]
            moved = (
                adjust(
                    self.probe,
                    old * 0.001,
                    width[needs] * 0.001,
                    face[needs],
                    self.metres,
                    self.t,
                    hits,
                    0.00002 * 1.55**iteration,
                )
                * 1000
            )
            affected = np.zeros(old.shape[:2], bool)
            affected[:, :-1] |= hits
            affected[:, 1:] |= hits
            affected[:, 0] = False
            delta = np.where(affected[..., None], moved - old, 0.0)
            # Ease the correction into the adjacent chords, without
            # reducing a displacement required by the swept-radius test.
            halo = np.zeros_like(delta)
            halo[:, 1:] += 0.32 * delta[:, :-1]
            halo[:, :-1] += 0.32 * delta[:, 1:]
            delta += np.where(affected[..., None], 0.0, halo)
            delta[:, 0] = 0
            step = xyz[pending] + delta - points[pending]
            length = np.linalg.norm(step, axis=2, keepdims=True)
            xyz[pending] = points[pending] + step * np.minimum(
                1, limit / length.clip(1e-12)
            )
        raise ValueError(f"Cannot clear resampled strands within {limit} mm: {stats}")


class StrandGrid:
    """Fixed quantizer with room for small surface-normal corrections."""

    def __init__(self, points, normals, *, margin=1.5):
        self.low = points.min((0, 1)).astype(float) - margin
        self.scale = float((points.max((0, 1)) + margin - self.low).max() / 65535)
        self.normals = normals
        # Rounding a seated root inward introduces a false first crossing.
        # Select the nearest exterior grid corner of the containing cell.
        root = (points[:, 0] - self.low) / self.scale
        self.roots = np.empty_like(root)
        corner = np.floor(root)
        best = np.full(len(points), np.inf)
        for offset in np.ndindex((2, 2, 2)):
            sample = corner + offset
            delta = sample - root
            outward = (delta * normals).sum(1) >= 0
            score = (delta * delta).sum(1)
            better = outward & (score < best)
            best[better] = score[better]
            self.roots[better] = sample[better]
        if not np.isfinite(best).all():
            raise ValueError("No exterior representation in the strand grid")

    def constrain_seats(self, sweep, points, radius):
        """Round away from a growth boundary if the closest corner overlaps it."""
        from .pipeline import excluded_seats

        def overlaps(x, r):
            return excluded_seats(
                sweep.mesh,
                sweep.probe,
                np.repeat(x[:, None], 2, 1),
                np.repeat(r[:, None], 2, 1),
                body=sweep.body,
            )

        invalid = np.flatnonzero(overlaps(self.low + self.scale * self.roots, radius))
        if not len(invalid):
            return 0
        # Only a few boundary follicles can need constrained rounding.
        # Search one grid ring, maintaining the original barycentric seat.
        offsets = np.array(list(np.ndindex(4, 4, 4))) - 1
        for start in range(0, len(invalid), 1024):
            ids = invalid[start : start + 1024]
            true = (points[ids, 0] - self.low) / self.scale
            q = np.floor(true[:, None]) + offsets
            delta = q - true[:, None]
            score = (delta * delta).sum(2)
            outward = (delta * self.normals[ids, None]).sum(2) >= 0
            ok = outward & (score <= 4) & ((q >= 0) & (q <= 65535)).all(2)
            rows, cols = np.nonzero(ok)
            hits = overlaps(self.low + self.scale * q[rows, cols], radius[ids[rows]])
            ok[rows, cols] &= ~hits
            if not ok.any(1).all():
                raise ValueError(
                    "No exterior root within two grid steps at a growth boundary"
                )
            closest = np.argmin(np.where(ok, score, np.inf), axis=1)
            self.roots[ids] = q[np.arange(len(ids)), closest]
        return len(invalid)

    def encode(self, points, indices):
        q = np.rint((points - self.low) / self.scale)
        q[:, 0] = self.roots[indices]
        if not np.isfinite(q).all() or (q < 0).any() or (q > 65535).any():
            raise ValueError("Fiber outside the strand grid")
        return q.astype("u2")

    def decode(self, points, indices):
        return self.encode(points, indices) * self.scale + self.low


def pack_strands(sweep, points, radii, host):
    """Fit the engine polyline against decoded radii, never a thinner proxy."""
    grid = StrandGrid(points, frame(sweep.v[sweep.t[host]])[:, 2])
    radius_scale = float(radii.max() / 255)
    radius = np.rint(radii / radius_scale).clip(1, 255).astype("u1")
    constrained = grid.constrain_seats(sweep, points, radius[:, 0] * radius_scale)
    repaired, stats = sweep.correct(
        points, radius * radius_scale, host, decode=grid.decode
    )
    packed = grid.encode(repaired, np.arange(len(points)))
    info = {
        "point_low": grid.low.tolist(),
        "point_scale": grid.scale,
        "radius_scale": radius_scale,
    }
    arrays = {"strand_points": packed, "strand_radius": radius}
    stats["constrained_root_rounding"] = constrained
    stats["quantization"] = float(abs(packed * grid.scale + grid.low - repaired).max())
    return arrays, info, stats


def unpack_strands(arrays, info):
    """Decode the static strand centerlines and physical radii in millimeters."""
    low = np.asarray(info["point_low"], float)
    points = arrays["strand_points"] * float(info["point_scale"]) + low
    radius = arrays["strand_radius"] * float(info["radius_scale"])
    return points, radius
