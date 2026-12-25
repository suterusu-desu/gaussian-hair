"""Audit root-frame transport at two rates independently of shaft collision QA."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .hair_export import bound_curves
from .strand_binding import frame


def witness(guides, triangles, poses, hz, duration=0.25):
    """Track every guide root and tip under interpolated host-triangle motion.

    This is a kinematic witness. It measures attachment, drift and finite
    tip motion rather than simulating inertia or claiming continuous contact.
    """
    host = guides["host"]
    bary = guides["bary"]
    if (
        len(poses) < 2
        or not np.isfinite(duration * hz)
        or hz <= 0
        or round(duration * hz) < 1
    ):
        raise ValueError("Expected a sampled motion interval")
    if any(p.shape != poses[0].shape or not np.isfinite(p).all() for p in poses):
        raise ValueError("Invalid motion host")
    rest_points, neutral = bound_curves(guides, poses[0], triangles)
    initial_error = float(np.linalg.norm(rest_points[:, 0] - neutral, axis=1).max())
    path = [p[triangles[host]] for p in poses]
    local = (rest_points[:, [0, -1]] - rest_points[:, :1]) @ frame(path[0]).transpose(
        0, 2, 1
    )
    peak_displacement = 0.0
    peak_speed = 0.0
    peak_root_error = initial_error
    frames = 0
    last = None
    for a, b in itertools.pairwise(path):
        for u in np.linspace(0.0, 1.0, round(duration * hz) + 1):
            if u == 0 and frames:
                continue
            weight = u * u * (3 - 2 * u)
            # Static hosts should be exact fixed points of the interpolation.
            face = a + weight * (b - a)
            root = np.einsum("bi,bij->bj", bary, face)
            orientation = frame(face)
            if (np.linalg.det(orientation) < 0.9999).any():
                raise ValueError("Degenerate root frame")
            origin = (
                face[:, 0]
                + (face[:, 1] - face[:, 0]) * bary[:, 1:2]
                + (face[:, 2] - face[:, 0]) * bary[:, 2:]
            )
            moved = (local @ orientation + origin[:, None]).astype("f4")
            if not np.isfinite(moved).all():
                raise ValueError("Invalid motion")
            peak_displacement = max(
                peak_displacement,
                float(np.linalg.norm(root - neutral, axis=1).max()),
            )
            peak_root_error = max(
                peak_root_error, float(np.linalg.norm(moved[:, 0] - root, axis=1).max())
            )
            if last is not None:
                speed = np.linalg.norm(moved[:, 1] - last, axis=1) * hz
                peak_speed = max(peak_speed, float(speed.max()))
            last = moved[:, 1]
            frames += 1
    delta = np.linalg.norm(last - rest_points[:, -1], axis=1)
    return {
        "hz": hz,
        "frames": frames,
        "guides": len(host),
        "max_root_motion_mm": peak_displacement,
        "neutral_root_error_mm": initial_error,
        "max_root_error_mm": peak_root_error,
        "max_tip_speed_mm_s": peak_speed,
        "end_tip_displacement_mm": float(delta.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("surface", type=Path)
    parser.add_argument("poses", type=Path, nargs="+")
    args = parser.parse_args()
    guides = np.load(args.folder / "guides.npz")
    rest = np.load(args.surface)
    neutral = rest["vertices"]
    sequence = [neutral] + [np.load(p)["vertices"] for p in args.poses] + [neutral]
    report = {
        "poses": ["neutral"] + [p.stem for p in args.poses] + ["neutral"],
        "seconds_per_transition": 0.25,
        "mode": "kinematic transport",
        "rates": [
            witness(guides, rest["triangles"], sequence, hz) for hz in (120, 480)
        ],
    }
    (args.folder / "transport.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
