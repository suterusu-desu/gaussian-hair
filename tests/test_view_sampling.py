"""Calibrated selection and photometric quadrature, including sparse path labels."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.__main__ import main
from gaussian_hair_groom.bundle import manifest_from_bundle
from gaussian_hair_groom.view_sampling import (
    ViewPlan,
    camera_shares,
    prepare_schedule,
    representative_indices,
    select_views,
    subset_photographs,
    view_report,
    weight_photographs,
)


def cameras():
    """An uneven horizontal orbit, a brief high pass and a repeated direction."""
    yaw = np.radians(
        [0] * 29
        + [20, 40, 70, 110, 150, 190, 240, 280, 330]
        + [20, 90, 150, 230, 310]
        + [35, 35, 35, 0]
    )
    pitch = np.radians([0] * 38 + [30] * 5 + [-35] * 3 + [75])
    v = np.stack(
        (-np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)), 1
    )
    x = np.cross([0, 1, 0], v)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    W = np.tile(np.eye(4), (len(v), 1, 1))
    W[:, :3, :3] = np.stack((x, np.cross(v, x), v), 1)
    W[:, 2, 3] = 500
    tags = np.array(["level"] * 38 + ["high"] * 5 + ["low"] * 3 + ["validation"])
    train = np.arange(len(v) - 1)
    return W, tags, train


def test_aliases_keep_one_canonical_view_plan():
    import curvilinear_groom.view_sampling as curves
    import gaussian_hair.view_sampling as hair

    assert curves.ViewPlan is hair.ViewPlan is ViewPlan


def test_unique_ordered_representatives_preserve_each_path_mass():
    W, tags, train = cameras()
    weights = np.arange(1, len(train) + 1, dtype=float)
    weights /= weights.sum()
    plan = ViewPlan(W, tags, train, weights)
    for n in (3, 5, 9, len(train), len(train) + 4):
        rows = plan.select(train, n)
        assert len(rows) == len(set(rows)) == min(n, len(train))
        assert rows == sorted(rows)
        assert set(tags[rows]) == {"high", "level", "low"}
        assert plan.select(train, n) == rows
        shares = plan.shares(rows)
        assert shares.min() > 0 and shares.mean() == pytest.approx(1)
        for tag in set(tags[train]):
            assert shares[tags[rows] == tag].sum() / len(rows) == pytest.approx(
                weights[tags[train] == tag].sum()
            )
    np.testing.assert_allclose(plan.shares(train[::-1]), len(train) * weights[::-1])
    assert set(tags[plan.select(train, 2)]) == {"level", "high"}
    assert plan.select([43, 44, 45], 2) == [43, 44]
    assert plan.select([45, 44, 43], 2) == [45, 44]


def test_angular_sampling_avoids_dwell_and_keeps_sparse_cameras():
    W, labels, train = cameras()
    tags = np.array(
        [1001 if key == "high" else 40009 if key == "low" else 0 for key in labels]
    )
    plan = ViewPlan(W, tags, train, np.full(len(train), 1 / len(train)))
    rows = plan.select(train, 9)
    legacy = select_views(None, train, 9)

    def misses(ids):
        return np.max(1 - (W[train, 2, :3] @ W[ids, 2, :3].T).max(1))

    assert sum(i < 29 for i in rows) == 1
    assert misses(rows) < 0.5 * misses(legacy)
    assert set(tags[rows]) == {0, 1001, 40009}
    assert set(plan.select([17, 30, 34, 38, 40], 4)) <= {17, 30, 34, 38, 40}
    assert set(plan.select([17, 30, 34, 38, 40], 4)).isdisjoint({43, 44, 45})


def test_legacy_and_scheduled_photos_are_aligned_after_subselection():
    W, tags, train = cameras()
    prior = np.ones(len(train))
    prior[38:] *= 7.0
    cap = SimpleNamespace(view_plan=ViewPlan(W, tags, train, prior / prior.sum()))
    photos = [{"W": W[i], "source": int(i)} for i in train]
    assert weight_photographs(None, train, photos) is photos
    assert all("camera_share" not in view for view in photos)
    assert representative_indices(photos, 8) == select_views(None, train, 8)
    np.testing.assert_array_equal(camera_shares(None, train), np.ones(len(train)))
    weight_photographs(cap, train, photos)
    full = np.array([p["camera_share"] for p in photos])
    np.testing.assert_allclose(full, prior / prior.mean())
    ids = cap.view_plan.select(train, 8)
    assert representative_indices(photos, 8) == ids
    subset = subset_photographs(cap, train, photos, 8)
    assert [p["source"] for p in subset] == ids
    np.testing.assert_allclose(
        [p["camera_share"] for p in subset], cap.view_plan.shares(ids)
    )
    np.testing.assert_allclose([p["camera_share"] for p in photos], full)
    assert not np.allclose([p["camera_share"] for p in subset], full[ids])
    with pytest.raises(ValueError):
        subset_photographs(cap, train, photos[:-1], 8)


def test_no_reserved_or_invalid_rows_or_mass():
    W, tags, train = cameras()
    p = np.ones(len(train)) / len(train)
    plan = ViewPlan(W, tags, train, p)
    for bad in ([0, 0], [45, 46], [10, -1], [1.1, 2.0], [], [True, False]):
        with pytest.raises(ValueError):
            plan.shares(bad)
        with pytest.raises(ValueError):
            plan.select(bad, 2)
    for count in (False, 0, -1, 1.5):
        with pytest.raises(ValueError):
            plan.select(train, count)
    for value in (0, -0.001, np.nan, np.inf, 1.0):
        bad = p.copy()
        bad[-1] = value
        with pytest.raises(ValueError, match="mass"):
            ViewPlan(W, tags, train, bad)
    with pytest.raises(ValueError, match="label"):
        ViewPlan(W, tags[:-1], train, p)
    W[20, 2, :3] = 0
    with pytest.raises(ValueError, match="axis"):
        ViewPlan(W, tags, train, p)


def test_tip_hull_preserves_single_oblique_witness_after_photo_subsampling():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    pytest.importorskip("embreex")
    from gaussian_hair_groom.direct_fit import hull_for

    # Only this short oblique pass sees a proposed tip against the sky.
    # It falls between the legacy stride samples, even in an ordered set.
    witness = 73
    rows = np.arange(75)
    W = cameras()[0][np.where(rows == witness, 38, rows % 38)]
    tags = np.where(rows == witness, "tilt", "level")
    K = np.array([[8, 0, 4], [0, 8, 4], [0, 0, 1]])
    photos = [
        {
            "W": W[i],
            "K": K,
            "matte": np.full((8, 8), float(i != witness)),
            "depth": np.full((8, 8), 1000.0),
        }
        for i in rows
    ]
    tip = np.zeros((1, 3))
    legacy = hull_for(photos, None)
    assert len(legacy.views) == 25
    assert legacy.outside(tip)[0] == 0
    mass = np.where(rows == witness, 0.5, 0.5 / (len(rows) - 1))
    capture = SimpleNamespace(view_plan=ViewPlan(W, tags, rows, mass))
    weighted = hull_for(weight_photographs(capture, rows, photos), None)
    assert len(weighted.views) == 24
    # Each distinct camera casts one physical vote, regardless of photo mass.
    assert weighted.outside(tip)[0] == pytest.approx(1 / 24)


def calibrated_job(tmp_path):
    capture = pytest.importorskip("gaussian_capture")
    W, tags, train = cameras()
    K = np.tile([[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]], (len(W), 1, 1))
    bundle = capture.write_bundle(
        tmp_path / "bundle",
        W=W,
        K=K,
        resolution=(16, 16),
        splats={
            "x": np.zeros((3, 3)),
            "q": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
            "s": np.ones((3, 3)),
            "o": np.full(3, 0.5),
            "c": np.zeros((3, 3)),
        },
        splits={"train": train.tolist(), "val": [len(train)]},
        take_ids=tags,
        world_up=(0, -1, 0),
        metadata={"crossing": 0.08},
        elevation_weight=0.3,
    )
    mesh = tmp_path / "host.npz"
    np.savez(mesh, vertices=np.eye(3), triangles=[[0, 1, 2]])
    frames = tmp_path / "frames.npy"
    np.save(frames, np.zeros((len(W), 16, 16, 3), dtype=np.uint8))
    return bundle, mesh, frames


def test_cli_matches_weighted_capture_and_pipeline(tmp_path, monkeypatch, capsys):
    bundle, mesh, frames = calibrated_job(tmp_path)
    job = tmp_path / "job"
    main(
        [
            "from-bundle",
            str(bundle),
            "--mesh",
            str(mesh),
            "--out",
            str(job),
            "--frames",
            str(frames),
            "--balance-views",
            "--rods",
        ]
    )
    path = job / "capture.json"
    capsys.readouterr()
    manifest = json.loads(path.read_text())
    schedule = manifest["view_sampling"]
    assert schedule["crossing"] == pytest.approx(0.08)
    assert schedule["elevation_weight"] == pytest.approx(0.3)
    from gaussian_capture import bundle_weights, read_bundle

    np.testing.assert_allclose(
        schedule["training_mass"], bundle_weights(read_bundle(bundle))
    )
    monkeypatch.setitem(sys.modules, "gaussian_capture", None)
    out = tmp_path / "report.json"
    main(["views", str(path), "--view-count", "9", "--out", str(out)])
    receipt = json.loads(out.read_text())
    assert receipt == json.loads(capsys.readouterr().out)
    assert receipt["selection"] == "angular" and receipt["training_views"] == 46
    assert 46 not in receipt["rows"] and len(receipt["rows"]) == 9
    assert {item["id"] for item in receipt["paths"]} == {"high", "low", "level"}
    assert sum(item["mass"] for item in receipt["paths"]) == pytest.approx(1)
    assert max(receipt["elevation_deg"]) == pytest.approx(30)
    with pytest.raises(FileExistsError):
        main(["views", str(path), "--view-count", "9", "--out", str(out)])
    with pytest.raises(ImportError, match="multi-path"):
        prepare_schedule(*cameras()[:2], (0, -1, 0), [0, 1], 0.1, 0.1)
    pytest.importorskip("embreex")
    pytest.importorskip("cv2")
    from gaussian_hair_groom.pipeline import Pipeline

    pipeline = Pipeline(path)
    assert pipeline.views(9) == receipt["rows"]
    np.testing.assert_allclose(
        camera_shares(pipeline.capture, pipeline.views(9)), receipt["camera_share"]
    )


def test_training_only_identity_changes_and_legacy_opt_out(tmp_path, monkeypatch):
    bundle, mesh, _ = calibrated_job(tmp_path)
    path = manifest_from_bundle(
        bundle,
        mesh=mesh,
        out_dir=tmp_path / "balanced",
        crossing=0.0,
        elevation_weight=0.0,
    )
    report = view_report(path, 9)
    assert all(item["mass"] == pytest.approx(1 / 3) for item in report["paths"])
    file = path.parent / "scene.npz"
    with np.load(file) as archive:
        arrays = dict(archive)
    arrays["W"][-1, 2, 0] += 1
    np.savez(file, **arrays)
    assert view_report(path, 9) == report
    arrays["W"][0, 2, 0] += 1
    np.savez(file, **arrays)
    with pytest.raises(ValueError, match="calibration"):
        view_report(path, 9)
    monkeypatch.setitem(sys.modules, "gaussian_capture", None)
    default = manifest_from_bundle(bundle, mesh=mesh, out_dir=tmp_path / "legacy")
    meta = json.loads(default.read_text())
    assert "view_sampling" not in meta
    legacy = view_report(default, 9)
    assert legacy["selection"] == "index"
    assert legacy["rows"] == np.linspace(0, 45, 9, dtype=int).tolist()
    np.savez(default.parent / "scene.npz", W=arrays["W"], K=arrays["K"])
    assert view_report(default, 9)["rows"] == legacy["rows"]


def test_split_and_cli_misuse_fail_before_training(tmp_path):
    bundle, mesh, _ = calibrated_job(tmp_path)
    kwargs = {
        "bundle_dir": bundle,
        "mesh": mesh,
        "out_dir": tmp_path / "bad",
        "balance_views": True,
    }
    for options in (
        {"train": [0, 46]},
        {"train": [0, 1], "hold": [1]},
        {"extra": {"train": [0]}},
        {"crossing": 1.0},
        {"elevation_weight": -1.0},
    ):
        with pytest.raises(ValueError):
            manifest_from_bundle(**kwargs, **options)
    assert not (tmp_path / "bad" / "capture.json").exists()
    with pytest.raises(SystemExit):
        main(["views", "job.json", "--crossing", ".1"])
    with pytest.raises(SystemExit):
        main(["flow", "job.json", "--view-count", "1"])
