"""Contracts for default reconstruction and additive edits."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.auto_seed import combine, local_bounds
from gaussian_hair_groom.finish_fields import pigment
from gaussian_hair_groom.pipeline import Pipeline
from gaussian_hair_groom.production import round_ends, spread_curtain
from gaussian_hair_groom.refine import settings


def test_artist_guide_numbers_and_automatic_coverage_coexist():
    inferred = {"view": np.array([-1, -1]), "host": np.array([4, 8])}
    manual = {"view": np.array([3]), "host": np.array([7])}
    result = combine(inferred, manual)
    np.testing.assert_array_equal(result["host"], [7, 4, 8])
    np.testing.assert_array_equal(result["view"], [3, -1, -1])
    knots = [[0, 1], [1, 2], [2, 3], [3, 2]]
    bounds = {"height_by_z": knots, "part_x_by_z": knots, "width": 2}
    edit = {"part_x_by_z": [[0.5, -1], [1.5, 0]]}
    result = local_bounds(bounds, edit)
    assert result["height_by_z"] == knots
    assert result["part_x_by_z"] == [knots[0], *edit["part_x_by_z"], *knots[2:]]
    assert bounds["part_x_by_z"] == knots
    with pytest.raises(ValueError):
        local_bounds(bounds, {"height_by_z": [[2, 3], [1, 2]]})


def test_default_screen_and_artist_screen_only_use_train(tmp_path):
    job = object.__new__(Pipeline)
    job.train = list(range(1, 43, 2))
    path = tmp_path / "local.json"
    path.write_text("{}")
    views = settings(job, path)["views"]
    assert len(set(views)) == 12 and set(views) <= set(job.train)
    path.write_text('{"views":[0]}')
    with pytest.raises(ValueError):
        settings(job, path)


def test_glare_does_not_light_roots_or_darken_tips():
    volume = SimpleNamespace(support=None, lookup=lambda field, x: np.ones(len(x)))
    x = np.zeros((120, 3))
    x[:, 1] = np.arange(len(x))
    rgb = np.repeat(
        [[1.0, 0.95, 0.86], [0.37, 0.16, 0.08], [0.04, 0.02, 0.01]], 40, axis=0
    )
    roots = np.array([[0.008, 0.004, 0.002]])
    g = {
        "points": x[None],
        "parent": np.zeros(1, int),
        "colors": roots * 4,
        "root_colors": roots.copy(),
    }
    pigment(g, volume, {"x": x, "rgb": rgb, "opacity": np.ones(len(x))})
    weights = np.array([0.2126, 0.7152, 0.0722])
    assert (g["root_colors"] @ weights) <= roots @ weights + 1e-8
    assert (g["tip_colors"] @ weights) + 1e-8 >= g["colors"] @ weights


def test_terminal_turn_preserves_length_variation_and_host_clearance():
    cfg = SimpleNamespace(scale=1, nape_y=85, center_z=0, center_x=0)
    surface = SimpleNamespace(config=cfg, v=np.array([[0, 220, 20]]))
    paths = np.zeros((8, 96, 3))
    paths[:, :, 0] = np.linspace(-80, 80, 8)[:, None]
    paths[:, :, 1] = np.linspace(265, 302, 8)[:, None] * np.linspace(0, 1, 96)
    paths[:, :, 2] = 105
    original = paths.copy()
    assert round_ends(surface, paths, original) == 8
    np.testing.assert_array_equal(
        paths[original[:, :, 1] <= 224], original[original[:, :, 1] <= 224]
    )
    assert np.ptp(paths[:, -1, 1]) > 20
    assert np.all(np.abs(paths[:, -1, 0]) < np.abs(original[:, -1, 0]))
    assert np.all(paths[:, -1, 1] > 224)


def test_curtain_moves_only_below_cut_with_supported_depth():
    field = np.ones((101, 81, 5), float)
    cfg = SimpleNamespace(scale=1, center_z=0, center_x=0)
    v = SimpleNamespace(
        origin=np.array([-50.0, 180.0, 100.0]),
        step=1.0,
        density=field,
        support=field.copy(),
    )
    surface = SimpleNamespace(config=cfg, volume=v, v=np.array([[0, 190, 20]]))
    p = np.zeros((240, 55, 3))
    p[:, :, 1] = np.arange(55) + 190.0
    p[:, :, 2] = 102.0
    p[:, :, 0] = np.linspace(-3, 3, len(p))[:, None]
    original = p.copy()
    v.support.fill(0)
    assert spread_curtain(surface, p) == 0
    np.testing.assert_array_equal(p, original)
    v.support.fill(1)
    assert spread_curtain(surface, p) > 0
    assert np.ptp(p[:, -1, 0]) > 10
    np.testing.assert_array_equal(p[:, :5], original[:, :5])
    np.testing.assert_array_equal(p[:, :, 1:], original[:, :, 1:])
