"""Preservation, simplification and serialization of synthetic guided curves."""

import json
from itertools import combinations

import numpy as np
import pytest

from gaussian_hair_groom import hair_lod
from gaussian_hair_groom.glb import _streams, read_glb


def _sample():
    p = np.zeros((1, 9, 3))
    p[0, :, 0] = np.arange(9)
    p[0, :, 1] = [0, 0.2, 0.5, 1, 0.9, 1.2, 0.3, 0, -0.1]
    return p, np.full((1, 9), 0.03)


def _bound(p, r, ids):
    return hair_lod.bounds(p, r, ids, p[:, ids[0]], r[:, ids[0]])[0]


def test_bounded_chords_match_brute_force_and_retain_departure():
    p, r = _sample()
    locked = np.zeros_like(r, bool)
    locked[0, 4] = True
    ids = hair_lod.simplify(p, r, 5, protect=locked)
    assert ids[0, :2].tolist() == [0, 1] and ids[0, -1] == 8 and 4 in ids
    all_paths = [
        np.array([[0, 1, i, j, 8]])
        for i, j in combinations(range(2, 8), 2)
        if 4 in (i, j)
    ]
    assert _bound(p, r, ids)[2] == pytest.approx(
        min(_bound(p, r, x)[2] for x in all_paths)
    )
    with pytest.raises(ValueError, match="No legal"):
        hair_lod.simplify(p, r, 4, protect=np.ones_like(r, bool))


def test_straight_taper_preserves_radius_kink_and_fails_closed():
    p, r = _sample()
    p[:, :, 1] = 0
    r[0, 4:] = np.linspace(0.03, 0.003, 5)
    ids = hair_lod.simplify(p, r, 4)
    assert ids.tolist() == [[0, 1, 4, 8]]
    np.testing.assert_allclose(_bound(p, r, ids), 0, atol=1e-14)
    with pytest.raises(ValueError, match="No legal"):
        hair_lod.simplify(p, r, 3)
    with pytest.raises(ValueError, match="tapered"):
        hair_lod.simplify(p, r[:, ::-1], 4)
    p[0, 1] = p[0, 0]
    with pytest.raises(ValueError, match="No legal"):
        hair_lod.simplify(p, r, 6)


def test_backtracking_map_does_not_skip_fold():
    p, r = _sample()
    p[:, :, 1] = 0
    p[0, 3, 0] = 6
    ids = np.array([[0, 1, 8]])
    assert _bound(p, r, ids)[0] == pytest.approx(2.0)


def test_real_guide_subset_and_glb_bindings(tmp_path):
    p = np.zeros((5, 4, 3), "f4")
    p[:, :, 2] = np.arange(4)
    p[:, :, 0] = np.arange(1, 6)[:, None]
    chosen, ids, weights, distances = hair_lod.associations(p, np.arange(5), 3)
    np.testing.assert_array_equal(ids[chosen, 0], np.arange(3))
    np.testing.assert_array_equal(distances[chosen, 0], 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert (np.diff(np.sort(ids, axis=1).astype(int), axis=1) > 0).all()
    mesh = {
        "vertices": np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]]),
        "triangles": np.array([[0, 1, 2]]),
    }

    def archive(rows):
        f = p[rows, 0, 0] / 10
        return {
            "offsets": np.arange(len(rows) + 1) * 4,
            "points": p[rows].reshape(-1, 3),
            "radii": np.full(4 * len(rows), 0.04),
            "host": np.zeros(len(rows), int),
            "bary": np.column_stack((1 - f, f, np.zeros(len(f)))),
            "root_uv": np.column_stack((f, f)),
        }

    groom = archive(np.arange(5))
    groom.update(guide_ids=ids, guide_weights=weights, colors=np.full((5, 3), 0.1))
    hair_lod.write_lines(tmp_path, mesh, groom, archive(chosen))
    info = json.loads((tmp_path / "lines.json").read_text())
    streams, _ = _streams(info, *read_glb(tmp_path / "groom.glb"))
    assert not info["fallbackIncluded"]
    np.testing.assert_array_equal(streams["render"]["guide_ids"], ids)
    np.testing.assert_array_equal(streams["render"]["guide_weights"], weights)
    np.testing.assert_array_equal(
        streams["guides"]["positions"].reshape(3, 4, 3),
        streams["render"]["positions"].reshape(5, 4, 3)[chosen],
    )


def test_rejects_in_place_and_unknown_validator(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        hair_lod.build(tmp_path, tmp_path, tmp_path)
    validator = tmp_path / "validator.py"
    validator.write_text("raise AssertionError('must not execute')")
    with pytest.raises(ValueError, match="Unrecognized"):
        hair_lod.pack(tmp_path, validator, "0" * 64)


def test_inner_fit_reduces_center_and_length_outliers_without_moving_roots():
    p = np.zeros((3, 9, 3), "f4")
    p[:, :, 0] = np.arange(9)
    p[0, :, 0] *= 2
    p[:2, 2:5, 1] = 1
    p[:2, 3, 1] = [2.1, 1.9]
    r = np.full((3, 9), 0.04, "f4")
    ids = np.array([[0, 1, 2, 4, 5, 6, 7, 8]] * 3)
    source = p.copy()
    fitted, report = hair_lod.fit_outliers(p, r, ids)
    assert report["adjusted_rows"] == [0, 1]
    assert report["before_max"][0] > 1 and report["before_max"][3] > 0.05
    assert report["after_max"][0] < 1 and report["after_max"][3] < 0.05
    assert report["after_max"][1] <= 0.001
    np.testing.assert_array_equal(p, source)
    np.testing.assert_array_equal(p[:, [0, 1, -1]], fitted[:, [0, 1, -1]])
    np.testing.assert_array_equal(fitted[2], p[2, ids[2]])

    # Test actual arc lengths independently of the tangent penalty.
    def length(q):
        return np.linalg.norm(np.diff(q, axis=1), axis=2).sum(1)

    assert np.all(length(fitted) > 0.95 * length(p))


def test_inner_fit_no_op_and_infeasible_length():
    p, r = _sample()
    p[:, :, 1] = 0
    ids = np.array([[0, 1, 2, 4, 5, 6, 7, 8]])
    fitted, report = hair_lod.fit_outliers(p, r, ids)
    assert report["adjusted_rows"] == [] and report["max_adjustment_mm"] == 0
    np.testing.assert_array_equal(fitted, p[:, ids[0]])
    # Retained chords are collinear. No interior motion can restore the
    # missing tangent-projected length without moving a protected endpoint.
    p[0, 3, 1] = 2
    with pytest.raises(ValueError, match="Outlier fit"):
        hair_lod.fit_outliers(p, r, ids)


def test_fit_switch_is_explicit(monkeypatch, tmp_path):
    calls = []

    def record_build(**kwargs):
        calls.append(kwargs["fit"])

    monkeypatch.setattr(hair_lod, "build", record_build)
    args = [
        "hair_lod",
        "build",
        str(tmp_path / "source"),
        str(tmp_path / "output"),
        str(tmp_path / "neutral.npz"),
    ]
    for flags in ([], ["--fit-outliers"]):
        monkeypatch.setattr("sys.argv", args + flags)
        hair_lod.main()
    assert calls == [False, True]
