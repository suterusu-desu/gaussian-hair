"""Optional silhouette and undercoat refinement in calibrated side bands."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .hair_finish import release
from .hair_fit import Scalp
from .hair_volume import Capture, Volume, observe, project
from .strand_clearance import Probe


def compact(curves, profile):
    """Softly compress the excess outer arc and retain the exact root path."""
    limits = np.asarray(profile["axis_limits_mm"], float)
    if (
        limits.ndim != 2
        or limits.shape[1] != 3
        or len(limits) < 2
        or not np.isfinite(limits).all()
        or (np.diff(limits[:, 0]) <= 0).any()
        or (limits[:, 1:] <= 0).any()
        or not np.isfinite(
            [profile["center_mm"], profile["nape_mm"], profile["crown_mm"]]
        ).all()
    ):
        raise ValueError("Invalid lateral silhouette limits")
    x, y, _ = curves.transpose(2, 0, 1)
    u = x - profile["center_mm"]
    left = np.interp(y, limits[:, 0], limits[:, 1])
    right = np.interp(y, limits[:, 0], limits[:, 2])
    extent = np.abs(u) - np.where(u < 0, left, right)
    # A soft knee avoids visible shelves at the measured contour.
    correction = np.zeros_like(curves)
    # Translate a whole terminal curl towards the supported envelope.
    # Moving only its outer stations would visibly flatten the loop.
    excess = maximum_filter1d(4 * np.logaddexp(0, extent / 4), size=15, axis=1)
    correction[:, :, 0] = -0.425 * np.sign(u) * excess
    lower = np.logaddexp(0, (y - profile["nape_mm"]) / 6)
    upper = np.logaddexp(0, (-y - profile["crown_mm"]) / 6)
    correction[:, :, 1] = 6 * (0.30 * upper - 0.28 * lower)
    correction = gaussian_filter1d(correction, 4, axis=1)
    # Expand only selected fringe locks in a bounded photo-marked region.
    # The wider spread leaves fine tips over sparse forehead coverage.
    rng = np.random.default_rng(442)
    for center, scale, spread in profile.get("fringe", []):
        if (
            np.shape(center) != (3,)
            or np.shape(scale) != (3,)
            or not np.isfinite([*center, *scale, spread]).all()
            or min(scale) <= 0
            or spread < 0
        ):
            raise ValueError("Invalid fringe region")
        region = np.exp(-np.sum(((curves - center) / scale) ** 2, axis=2))
        scatter = rng.normal(size=(len(curves), 1)).clip(-2, 2)
        scatter *= rng.random(size=(len(curves), 1)) < 0.55
        correction[:, :, 0] += spread * scatter * region
        correction[:, :, 1] += spread * scatter * region * 0.56
    transition = np.clip((np.arange(curves.shape[1]) - 2) / 10, 0, 1)
    correction *= (transition**2 * (3 - 2 * transition))[None, :, None]
    return curves + correction


def visible_fill(scalp, capture, points, start, views):
    """Keep short supplements visible in a sparsely covered dark region.

    Counts are sampled projected stations, before depth ordering among
    fibers. They serve as a coverage estimate, not a physical opacity.
    """
    retain = np.zeros(len(points) - start, bool)
    for view in views:
        W, K = capture.W[view], capture.K[view]
        frame = capture.frames[view]
        h, w = frame.shape[:2]
        z = scalp.zbuffer(W, K, (h, w))
        _, matte, _ = (
            capture.observation(view)
            if hasattr(capture, "observation")
            else observe(frame)
        )
        uv, depth = project(points[:, ::2], W, K)
        x, y = uv.astype("i4").transpose(2, 0, 1)
        visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        visible &= depth < z[y, x]
        idx = (y[:start] * w + x[:start])[visible[:start]]
        counts = np.bincount(idx, minlength=w * h).reshape(h, w).astype("f4")
        counts = cv2.GaussianBlur(counts, (0, 0), 1.4)
        x, y = x[start:], y[start:]
        open_pixel = visible[start:] & (matte[y, x] > 0.45) & (counts[y, x] < 2.6)
        retain |= np.any(
            open_pixel[:, 2:] & open_pixel[:, 1:-1] & open_pixel[:, :-2], axis=1
        )
    return np.r_[np.ones(start, bool), retain]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "surface",
        "volume",
        "annotations",
        "capture",
        "groom",
        "profile",
        "output",
    ):
        parser.add_argument(key, type=Path)
    parser.add_argument("--base-count", type=int, required=True)
    parser.add_argument("--pose", type=Path, action="append", default=[])
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    scalp = Scalp(
        np.load(args.surface),
        Volume(**dict(np.load(args.volume))),
        json.loads(args.annotations.read_text())["cap"],
    )
    profile = json.loads(args.profile.read_text())
    data = dict(np.load(args.groom))
    n = len(data["host"])
    if not 0 < args.base_count <= n:
        raise ValueError("Invalid undercoat start")
    del data["offsets"]
    original = data["points"].reshape(n, -1, 3)
    data["points"] = compact(original, profile)
    data["radii"] = data["radii"].reshape(n, -1)
    selected = visible_fill(
        scalp, Capture(args.capture), data["points"], args.base_count, profile["views"]
    )
    delta = np.linalg.norm(data["points"] - original, axis=2).max(1)
    stats = {
        "source": n,
        "base": args.base_count,
        "supplemental_retained": int(selected.sum() - args.base_count),
        "max_displacement_mm_p50_p95_p99_max": np.percentile(
            delta[selected], [50, 95, 99, 100]
        ).tolist(),
    }
    print(stats, flush=True)
    poses = {"neutral": scalp.v * 0.001}
    for path in args.pose:
        v = np.load(path)["vertices"] * 0.001
        if v.shape != scalp.v.shape or not np.isfinite(v).all() or path.stem in poses:
            raise ValueError("Duplicate or invalid pose")
        poses[path.stem] = v
    release(
        scalp,
        Probe(folder / "cache"),
        {key: values[selected] for key, values in data.items()},
        poses,
        folder,
        stats,
    )


if __name__ == "__main__":
    main()
