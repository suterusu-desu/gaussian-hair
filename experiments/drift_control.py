"""Synthetic pixel drift on real 3D directions. This is not a camera fit."""

import argparse
import json
from pathlib import Path

import numpy as np

from curvilinear_groom.drift_flow import fuse, spherical_medoid
from curvilinear_groom.refine import load_curves
from curvilinear_groom.strand_binding import unit


def stress(directions, seed=7, n=1024):
    """Project real axes to six synthetic views with known integer offsets."""
    rng = np.random.default_rng(seed)
    truth = unit(
        directions[rng.choice(len(directions), n, replace=False)].astype(float)
    )
    axes = unit(truth[:, None] + rng.normal(size=(n, 7, 3)) * 0.18)
    outliers = unit(rng.normal(size=(n, 5, 3)))
    candidates = np.concatenate([axes, outliers], axis=1)
    candidates *= rng.choice([-1, 1], size=(n, 12, 1))
    # Disjoint tiles keep observations independent.
    pixels = np.column_stack(
        [(np.arange(n) % 32) * 7 + 3, (np.arange(n) // 32) * 7 + 3]
    )
    size = ((n + 31) // 32 * 7, 32 * 7)
    center = np.zeros((n, 12))
    views = []
    for theta in np.arange(6) * np.pi / 6:
        projection = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0]])
        projected = unit(candidates @ projection.T)
        target = unit(truth @ projection.T + rng.normal(size=(n, 2)) * 0.04)
        image = np.zeros(size + (2,))
        confidence = np.zeros(size)
        x, y = pixels.T
        image[y, x] = unit(rng.normal(size=(n, 2)))
        confidence[y, x] = 0.5
        a, b = (pixels + rng.integers(-2, 3, (n, 2))).T
        image[b, a] = target
        confidence[b, a] = 1.0
        center += (
            abs((projected * image[y, x][:, None]).sum(2)) * confidence[y, x, None]
        )
        views.append((image, confidence, pixels, projected))

    def error(axis):
        d = np.rad2deg(np.arccos(np.clip(abs((axis * truth).sum(1)), 0, 1)))
        return np.percentile(d, [50, 90]).tolist()

    return {
        "samples": n,
        "center_medoid_deg": error(
            np.array(
                [
                    spherical_medoid(t, s, k=6)
                    for t, s in zip(candidates, center, strict=True)
                ]
            )
        ),
        "patch_medoid_deg": error(fuse(candidates, views, k=6)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    field = np.load(args.inputs / "flow.npz")["direction"]
    p = load_curves(args.inputs / "short.npz")["points"]
    result = {
        "field": stress(field),
        "short": stress(np.diff(p, axis=1).reshape(-1, 3)),
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
