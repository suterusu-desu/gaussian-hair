# SPDX-License-Identifier: MIT
"""Calibrated training views for strand flow, photometric fitting and subsets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _rows(values, n):
    if isinstance(values, (list, tuple)) and any(
        isinstance(i, (bool, np.bool_)) for i in values
    ):
        raise ValueError("Expected distinct calibrated training rows")
    ids = np.asarray(values)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= n
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Expected distinct calibrated training rows")
    return ids.astype(np.int64, copy=False)


def _axes(cameras):
    forward = np.asarray(cameras, dtype=float)[:, 2, :3]
    length = np.linalg.norm(forward, axis=1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Invalid optical axis")
    return -forward / length[:, None]


def _identity(W, tags, up, train):
    """Only training calibration participates in the schedule or its identity."""
    content = hashlib.sha256()
    content.update(np.asarray(train, dtype="<i8").tobytes())
    content.update(np.asarray(W[train], dtype="<f8").tobytes())
    content.update(np.asarray(up, dtype="<f8").tobytes())
    content.update(json.dumps(np.asarray(tags)[train].tolist()).encode())
    return content.hexdigest()


def prepare_schedule(W, tags, up, train, crossing, elevation):
    """Compute probabilities once at conversion. Playback only needs NumPy."""
    try:
        from gaussian_capture import angular_weights
    except ImportError as exc:
        raise ImportError(
            "Install gaussian-capture with multi-path sampling to balance views"
        ) from exc
    train = _rows(train, len(W))
    weights = angular_weights(
        W, train, tags, crossing=crossing, elevation=elevation, up=up
    )
    return {
        "crossing": float(crossing),
        "elevation_weight": float(elevation),
        "training_mass": weights.tolist(),
        "calibration": _identity(W, tags, up, train),
    }


def _assign(axes, picked):
    """Nearest representatives with a guaranteed owner for each selected row."""
    best = np.full(len(axes), -np.inf)
    owner = np.zeros(len(axes), dtype=int)
    for i, axis in enumerate(axes[picked]):
        score = axes @ axis
        update = score > best
        owner[update] = i
        best[update] = score[update]
    owner[picked] = np.arange(len(picked))
    return owner, np.clip(best, -1.0, 1.0)


class ViewPlan:
    """A probability measure over the training cameras of a calibrated job.

    Distinct angular representatives approximate each path. A selected camera
    carries the mass of its nearest training directions from the same path.
    """

    def __init__(self, W, tags, train, weights):
        n = len(W)
        train = _rows(train, n)
        tags = np.asarray(tags)
        if tags.shape != (n,) or tags.dtype.kind not in "iuU":
            raise ValueError("Expected one path label per camera")
        p = np.asarray(weights, dtype=float)
        if (
            p.shape != train.shape
            or not np.all(np.isfinite(p) & (p > 0))
            or not np.isclose(p.sum(), 1.0)
        ):
            raise ValueError(
                "Expected positive normalized camera mass per training row"
            )
        self.train = train
        self.mass = np.zeros(n)
        self.mass[train] = p / p.sum()
        self.axes = np.zeros((n, 3))
        self.axes[train] = _axes(W[train])
        self.tags = tags

    @classmethod
    def from_scene(cls, archive, manifest):
        settings = manifest.get("view_sampling")
        if settings is None:
            return None
        W = archive["W"]
        tags, up = archive["take_ids"], archive["world_up"]
        train = _rows(manifest["train"], len(W))
        if np.intersect1d(train, manifest["hold"]).size:
            raise ValueError("Cannot sample evaluation cameras")
        if settings["calibration"] != _identity(W, tags, up, train):
            raise ValueError(
                "Rebuild the view schedule after changing training calibration"
            )
        return cls(W, tags, train, settings["training_mass"])

    def _groups(self, rows):
        ids = _rows(rows, len(self.mass))
        if np.any(self.mass[ids] == 0):
            raise ValueError("Only training rows have camera mass")
        groups = [
            np.flatnonzero(self.tags[ids] == key)
            for key in dict.fromkeys(self.tags[ids].tolist())
        ]
        return ids, groups

    def select(self, rows, count):
        """Represent every available path, then reduce weighted angular distortion."""
        ids, groups = self._groups(rows)
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 1
        ):
            raise ValueError("Expected a positive number of cameras")
        if count >= len(ids):
            return ids.tolist()
        axes, mass = self.axes[ids], self.mass[ids]
        if count < len(groups):
            groups = sorted(groups, key=lambda group: -mass[group].sum())[:count]
        selected = np.zeros(len(ids), bool)
        distance = np.zeros(len(ids))
        for group in groups:
            # A single representative is the nearest measured direction to
            # the path's weighted mean, never an interpolated camera.
            a = axes[group]
            center = group[np.argmax(a @ (mass[group] @ a))]
            selected[center] = True
            distance[group] = np.maximum(0.0, 1.0 - a @ axes[center])
        for _ in range(count - len(groups)):
            pick = np.argmax(np.where(selected, -np.inf, mass * distance))
            selected[pick] = True
            same = self.tags[ids] == self.tags[ids[pick]]
            gap = np.maximum(0.0, 1.0 - axes[same] @ axes[pick])
            distance[same] = np.minimum(distance[same], gap)
        # Recenter each cell on a member, keeping representatives distinct.
        # The weighted sum of squared chord errors cannot increase.
        for group in groups:
            a, p = axes[group], mass[group]
            picked = np.flatnonzero(selected[group])
            if len(picked) == len(group):
                continue
            for _ in range(8):
                owner, _ = _assign(a, picked)
                next_ids = []
                for i in range(len(picked)):
                    cells = np.flatnonzero(owner == i)
                    mean = p[cells] @ a[cells]
                    next_ids.append(cells[np.argmax(a[cells] @ mean)])
                new = np.asarray(next_ids)
                if np.array_equal(picked, new):
                    break
                picked = new
            selected[group] = False
            selected[group[picked]] = True
        return ids[selected].tolist()

    def shares(self, rows):
        """Mean-one importance factors in subset order, for the image terms only."""
        ids, groups = self._groups(rows)
        mass = np.zeros(len(ids))
        for group in groups:
            key = self.tags[ids[group[0]]]
            full = self.train[self.tags[self.train] == key]
            index = {row: i for i, row in enumerate(full)}
            picks = [index[row] for row in ids[group]]
            if len(full) == len(group):
                mass[group] = self.mass[ids[group]]
            else:
                owner, _ = _assign(self.axes[full], picks)
                mass[group] = np.bincount(
                    owner, weights=self.mass[full], minlength=len(group)
                )
        return mass / mass.mean()


def select_views(capture, rows, count):
    plan = getattr(capture, "view_plan", None)
    if plan is None:
        return np.asarray(rows)[
            np.linspace(0, len(rows) - 1, min(len(rows), count), dtype=int)
        ].tolist()
    return plan.select(rows, count)


def camera_shares(capture, rows):
    plan = getattr(capture, "view_plan", None)
    return np.ones(len(rows)) if plan is None else plan.shares(rows)


def weight_photographs(capture, rows, views):
    """Attach scalar image weights and local path IDs to training photographs."""
    plan = getattr(capture, "view_plan", None)
    if plan is not None:
        shares = plan.shares(rows)
        _, group = np.unique(plan.tags[np.asarray(rows)], return_inverse=True)
        for view, share, path in zip(views, shares, group, strict=True):
            view["camera_share"] = float(share)
            view["camera_path"] = int(path)
    return views


def representative_indices(views, count):
    """Select a smaller calibration set after discarding the source capture."""
    rows = np.arange(len(views))
    if not views or "camera_share" not in views[0]:
        return select_views(None, rows, count)
    mass = np.array([v["camera_share"] for v in views])
    tags = np.array([v["camera_path"] for v in views])
    cameras = np.asarray([v["W"] for v in views])
    return ViewPlan(cameras, tags, rows, mass / mass.sum()).select(rows, count)


def view_report(manifest, count):
    """Report the same selection as the fitter without loading pixels or host geometry."""
    path = Path(manifest)
    job = json.loads(path.read_text(encoding="utf8"))
    with np.load(path.parent / job["scene_npz"], allow_pickle=False) as z:
        plan = ViewPlan.from_scene(z, job)
        W, up = z["W"], np.asarray(z.get("world_up", [0.0, -1.0, 0.0]))
        tags = z.get("take_ids", np.zeros(len(W), dtype=int))
    train = _rows(job["train"], len(W))
    if np.intersect1d(train, job["hold"]).size:
        raise ValueError("Training cameras overlap evaluation")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Expected a positive number of cameras")
    if up.shape != (3,) or not 0 < np.linalg.norm(up) < np.inf:
        raise ValueError("Invalid camera world vertical")
    if plan is None:
        ids = np.asarray(select_views(None, train, count))
        shares = np.ones(len(ids))
    else:
        ids = np.asarray(plan.select(train, count))
        shares = plan.shares(ids)
    directions = _axes(W[train])
    _, fit = _assign(directions, np.flatnonzero(np.isin(train, ids)))
    errors = np.rad2deg(np.arccos(fit))
    elevations = np.rad2deg(
        np.arcsin(np.clip(_axes(W[ids]) @ (up / np.linalg.norm(up)), -1.0, 1.0))
    )
    return {
        "selection": "angular" if plan is not None else "index",
        "training_views": len(train),
        "rows": ids.tolist(),
        "camera_share": shares.tolist(),
        "elevation_deg": elevations.tolist(),
        "paths": [
            {
                "id": tag,
                "count": int((tags[ids] == tag).sum()),
                "mass": float(shares[tags[ids] == tag].sum() / len(ids)),
            }
            for tag in dict.fromkeys(tags[train].tolist())
        ],
        "nearest_view_deg": {
            "mean": float(errors.mean()),
            "p95": float(np.percentile(errors, 95)),
            "max": float(errors.max()),
        },
    }


def subset_photographs(capture, rows, views, count):
    """Select already loaded evidence by camera ID, retaining training order."""
    ids = select_views(capture, rows, count)
    by_row = dict(zip(rows, views, strict=True))
    if getattr(capture, "view_plan", None) is None:
        return [by_row[row] for row in ids]
    selected = [by_row[row].copy() for row in ids]
    return weight_photographs(capture, ids, selected)
