"""Synthetic controls for dark fiber evidence and its consumers."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from gaussian_hair_groom.dark_ridges import (
    DarkRidges,
    connected,
    coverage,
    covering_paths,
    keyed,
    ridge_rows,
    rooted_intervals,
    siblings,
)
from gaussian_hair_groom.fiber_evidence import HairSupport
from gaussian_hair_groom.fiber_sensor import exposure


def test_ridge_requires_two_sides_even_above_the_key():
    face = np.full((96, 128, 3), [200, 165, 153], np.uint8)
    face[:, 64] = [110, 92, 79]
    face[:, 100:] = 90
    alpha = np.zeros(face.shape[:2], "f4")
    bg = face[0, 0]
    keyed, _ = exposure(face, alpha, bg)
    lines, _ = exposure(face, alpha, bg, dark_ridges=True)
    tiled, _ = exposure(face, alpha, bg, dark_ridges=True, tile=32)
    assert not keyed[:, :, 4].any()
    assert lines[45, 64, 4] > 0.5
    assert not lines[:, 94:106, 4].any()
    np.testing.assert_allclose(lines, tiled, atol=1.0e-5)


def test_connections_require_more_than_proximity():
    x = np.array([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 2.0, 0.0], [40.0, 0.0, 0.0]])
    tangent = np.array([[1.0, 0, 0], [-1.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0]])
    anchors = np.zeros((1, 3))
    assert connected(x, tangent, anchors, 1.0).tolist() == [True, True, False, False]
    assert not connected(x, tangent, anchors[:0], 1.0).any()
    assert not connected(x, tangent, anchors, 0.6).any()


def test_require_several_consistent_views_clear_of_skin_and_backdrop():
    mesh = {
        "vertices": np.array(
            [[-73.0, 0.0, 0.0], [73.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, -100.0, 0.0]]
        ),
        "triangles": np.array([[0, 1, 2], [0, 3, 1]]),
        "scalp_faces": np.array([True, False]),
        "exclude_faces": np.array([False, True]),
    }
    n = 9
    x = np.c_[np.arange(n) * 2.0, np.zeros(n), np.full(n, -3.0)]
    field = {"x": x, "rgb": np.full((n, 3), 0.10), "opacity": np.full(n, 0.6)}
    keep = np.ones(n, bool)
    keep[1::2] = False
    support = np.zeros((n, 6))
    support[:, 0] = 1.0
    host = np.ones(n, int)
    distance = np.full(n, 3.0)
    test = DarkRidges(n)
    test.views[:] = 4
    test.strength[:] = 0.5
    test.planes[:] = [0.0, 0.0, 0.0, 0.25, 0.0, 0.75]

    def inspect(brow=False):
        return test.extensions(
            mesh, np.array([False, brow]), field, support, host, distance, keep
        )

    assert np.array_equal(inspect(), ~keep)
    assert not inspect(brow=True).any()
    test.views[1] = 1
    support[3, 2] = 0.45
    test.planes[5] = [0, 0, 0, 0, 0, 1]
    distance[7] = 0.1
    assert not inspect().any()
    np.testing.assert_array_equal(keep, np.arange(n) % 2 == 0)
    with pytest.raises(ValueError):
        ridge_rows(dict(field, dark_ridge=np.ones(n)))


def test_project_only_visible_ridges_on_the_correct_material():
    w = np.eye(4)
    w[2, 3] = 120
    k = np.array([[120.0, 0.0, 64.5], [0.0, 120.0, 48.5], [0.0, 0.0, 1.0]])
    rgb = np.full((96, 128, 3), 185, "u1")
    rgb[:, 64] = 110
    depth = np.full(rgb.shape[:2], 124.0, "f4")
    hit = np.zeros(depth.shape, int)
    key = np.zeros_like(depth)
    field = {
        "x": np.zeros((1, 3)),
        "opacity": np.array([0.88]),
        "cov": np.eye(3)[None],
        "dark_ridge": np.array([True]),
    }
    helper = HairSupport(field, np.array([True, False]), np.array([False, True]))

    def project():
        return helper.restore(w, k, depth, hit, rgb, key)

    assert project()[48, 64] > 0.4
    assert not project()[:, :52].any()
    hit[:] = 1
    assert not project().any()
    hit[:] = 0
    depth[:] = 115.0
    assert not project().any()
    assert not key.any()


def test_primary_seed_is_invariant_to_new_evidence_and_keeps_all_views():
    # Immune to coincident lengths of the camera and splat arrays.
    dark = np.array([False, True, False])
    a = {
        "x": np.arange(9).reshape(3, 3),
        "train": np.array([4, 5, 6]),
        "dark_ridge": dark,
    }
    flow = {"x": a["x"][[2, 0, 1]], "index": np.array([2, 0, 1])}
    base, primary = keyed(a, flow)
    np.testing.assert_array_equal(primary["index"], [1, 0])
    np.testing.assert_array_equal(base["train"], a["train"])
    np.testing.assert_array_equal(primary["x"], base["x"][primary["index"]])
    np.testing.assert_array_equal(flow["index"], [2, 0, 1])
    assert "dark_ridge" not in base


def test_trim_intervals_then_require_distinct_directional_support():
    points = np.c_[np.arange(24.0), np.zeros((24, 2))]
    samples = cKDTree(points[9:19])
    axes = np.tile([-1.0, 0, 0], (10, 1))
    scalp = SimpleNamespace(tree=cKDTree(points[[6]]))
    paths = [(points, points.copy()), (points[:6], points[:6])]
    [(curve, _)] = rooted_intervals(paths, scalp, samples, axes, 1.0)
    np.testing.assert_array_equal(curve, points[6:20])
    more = np.stack([curve, curve[::-1], curve + [0, 4, 0]])
    index, ok = coverage(more, samples, axes, 1.0)
    assert ok[:2].any() and not ok[2].any()
    assert covering_paths(index, ok, len(axes)).tolist() == [0]
    assert not rooted_intervals(paths, scalp, samples, np.roll(axes, 1, axis=1), 1.0)


def test_keep_every_prior_family_even_with_a_tiny_budget():
    owners = np.array([0, 1, 0, 2, 1, 3, 3, 3])
    paths = np.tile(np.arange(8.0)[:, None, None], (1, 2, 3))
    paths[4] = paths[1]
    slots = siblings(paths, owners)
    assert len(slots) == 3 and owners[slots[0]] == 1
    np.testing.assert_array_equal(np.unique(np.delete(owners, slots)), np.arange(4))
    assert not len(siblings(paths, np.arange(len(paths))))


@pytest.mark.parametrize(
    "opt, separate, mode, rods",
    [
        ("yes", True, "dark", {}),
        (True, False, "dark", {}),
        (True, True, "supplied", {}),
        (True, True, "dark", None),
    ],
)
def test_recovery_rejects_incompatible_recipes(
    tmp_path, monkeypatch, opt, separate, mode, rods
):
    from gaussian_hair_groom import pipeline

    recipe = tmp_path / "job.json"
    recipe.write_text(
        json.dumps(
            {"recover_dark_strands": opt, "separate_hair": separate, "rods": rods}
        )
    )
    monkeypatch.setattr(pipeline, "Capture", lambda _: SimpleNamespace(mode=mode))
    with pytest.raises(ValueError, match="recover_dark_strands"):
        pipeline.Pipeline(recipe)


def test_insert_before_reduction_keeps_old_families_and_checks_both_resolutions(
    monkeypatch,
):
    from gaussian_hair_groom import strand_clearance
    from gaussian_hair_groom.dark_ridges import insert_routes
    from gaussian_hair_groom.rod_geometry import reduce_guides

    scalp = SimpleNamespace(
        v=np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]]),
        t=np.array([[0, 1, 2], [0, 1, 2]]),
        centers=np.array([[-60.0, 0.0, 0.0], [60.0, 0.0, 0.0]]),
        eligible=np.array([0, 1]),
        center=np.zeros(3),
        width=120.0,
        normals=lambda ids: np.tile([0.0, 0.0, 1.0], (len(ids), 1)),
    )
    chart = SimpleNamespace(
        sample=lambda p: np.ones((*p.shape[:2], 4)),
        reference=1.0,
        feather=lambda p: np.ones(len(p)),
    )
    points = np.zeros((20, 32, 3), "f4")
    points[:, :, 0] = np.linspace(-0.8, 0.8, len(points))[:, None]
    points[:, :, 2] = np.arange(32)
    g = {
        "points": points,
        "host": np.zeros(20, int),
        "wisp": np.zeros(20, bool),
        "parent": np.arange(20) // 5,
        "bary": np.zeros((20, 3)),
        "colors": np.zeros((20, 3)),
    }
    before = reduce_guides(g, scalp, chart, [], count=12, stations=16)
    sizes = []

    def check(probe, p, *args):
        sizes.append(p.shape[1])
        bad = np.zeros(p.shape[:2], bool)
        if p.shape[1] == 16:
            bad[0, 3] = True
        return bad, {}

    monkeypatch.setattr(strand_clearance, "check", check)
    extra = {"curves": points[:2].copy(), "host": np.zeros(2, int)}
    insert_routes(scalp, None, extra, 4, g, {"count": 12, "stations": 16})
    after = reduce_guides(g, scalp, chart, [], count=12, stations=16)
    assert sizes == [32, 16]
    np.testing.assert_array_equal(after["ids"], before["ids"])
    np.testing.assert_array_equal(np.unique(g["parent"][after["ids"]]), [0, 1, 2, 3, 5])
    keep = ~g["ridge_replaced"]
    np.testing.assert_array_equal(after["rest"][keep], before["rest"][keep])
    with pytest.raises(ValueError, match="matching rod controls"):
        reduce_guides(g, scalp, chart, [], count=12, stations=17)
