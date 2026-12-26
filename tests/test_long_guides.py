from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from gaussian_hair_groom.config import GroomConfig, hairline
from gaussian_hair_groom.hair_fit import resample
from gaussian_hair_groom.hair_groom import clearance_margin, drape, primary_curves
from gaussian_hair_groom.hair_wisps import supported_routes
from gaussian_hair_groom.strand_clearance import Probe


def test_long_waves_keep_their_length_and_batch_layout():
    u = np.linspace(0, 1, 36)
    wave = np.column_stack((22 * np.sin(5 * np.pi * u), 530 * u, 30 * u))
    curves = np.stack((wave, wave * 0.3))
    roots = curves[:, 0] - [0, 3, 0]
    points = primary_curves(curves, roots)
    np.testing.assert_array_equal(points[:, 0], roots)
    assert points.shape[1] > 52
    lengths = np.linalg.norm(np.diff(points, axis=1), axis=2)
    assert lengths.max() < 9
    assert lengths[0].sum() > 530
    # A short supplementary undercoat must concatenate with the existing groom.
    coat = primary_curves(curves[1:], roots[1:], points.shape[1])
    np.testing.assert_allclose(coat, points[1:])


def test_short_guides_keep_original_sampling():
    curves = np.random.default_rng(1).normal(size=(5, 36, 3)).cumsum(axis=1)
    roots = curves[:, 0]
    expected = np.array(
        [resample(gaussian_filter1d(q, 1.05, axis=0), 52) for q in curves]
    )
    expected[:, 0] = roots
    np.testing.assert_array_equal(primary_curves(curves, roots), expected)


def test_hanging_underlayer_tracks_its_own_side_and_retains_attachment():
    v = np.array([[-51, -5, 20], [-50, 0, 25], [-49, -6, 24]], float)
    v = np.vstack([v, v * [-1, 1, 1]])
    t = np.arange(6).reshape(2, 3)
    centers = v[t].mean(1)
    norms = np.array([[-1, 0, 0], [1, 0, 0]])
    scalp = SimpleNamespace(
        config=GroomConfig.classic(),
        prob=np.array([0.5, 0.5]),
        centers=centers,
        tree=cKDTree(centers),
        eligible=np.arange(2),
        v=v,
        t=t,
        normal=norms,
        part=np.array([[-20, 0], [50, 0]]),
    )
    u = np.linspace(0, 1, 100)
    long = np.column_stack([70 + 9 * np.sin(12 * u), 350 * u, 40 + u])
    arcs = np.stack([long * [-1, 1, 1], long])
    curves, h, b, ids = drape(scalp, arcs, np.random.default_rng(1), 50)
    np.testing.assert_allclose(curves[:, 0], np.einsum("bi,bij->bj", b, v[t[h]]))
    np.testing.assert_array_equal(h, ids)
    assert np.isfinite(curves).all()
    assert np.all(curves[:, -1, 1] > 280)
    assert np.all(curves[:, 0, 0] * curves[:, -1, 0] > 0)
    with pytest.raises(ValueError, match="hanging locks"):
        drape(scalp, arcs[:, :20], np.random.default_rng(1), 5)


@pytest.mark.parametrize("key, value", [("support_depth_mm", 0), ("drape_fraction", 1)])
def test_invalid_layer_options_rejected(key, value):
    points = np.array([[-80, -100, -90], [80, 60, 90]], float)
    with pytest.raises(ValueError, match="Invalid style"):
        GroomConfig.derive(points, hairline(points), {key: value})


def test_distant_tail_is_not_projected_onto_neck_cut_plane():
    plane = SimpleNamespace(
        v=np.array([[0, 0, 0], [0, 0, 2], [2, 0, 0]], float),
        t=np.array([[0, 1, 2]]),
        normal=np.array([[0, 1, 0]], float),
    )
    probe = SimpleNamespace(query=lambda v, t, p: np.zeros(p.shape[:2], int))
    path = np.array(
        [
            [
                [0, 0, 0],
                [1, 0.2, 0],
                [2, 1, 0],
                [5, 2, 0],
                [10, 3, 0],
                [15, 2, 0],
                [20, 0, 0],
                [25, -2, 0],
                [30, -4, 0],
                [35, -6, 0],
                [40, -8, 0],
            ]
        ],
        float,
    )
    result = clearance_margin(probe, plane, path, plane.normal, path[:, 0])
    np.testing.assert_array_equal(result[:, 0], path[:, 0])
    assert result[0, 1, 1] > path[0, 1, 1]
    np.testing.assert_allclose(result[:, -3:], path[:, -3:])


@pytest.mark.parametrize("native", [False, True])
def test_clearance_batches_preserve_queries_and_late_hits(tmp_path, native):
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float)
    t = np.array([[0, 1, 2]])
    p = np.array([[[0.3, 0.2, z] for z in (0.0, 0.1, 0.2)]] * 5)
    p[-1, -1, 2] = -0.1
    r = np.full((5, 3), 0.001)
    probe = Probe(tmp_path, native=native)

    def queries():
        return [
            probe.query(v, t, p),
            probe.query(v, t, p, r),
            probe.query(v, t, p, r, seated=False),
            *probe.seat_contacts(v, t, p[:, :2], r[:, :2]),
        ]

    reference = queries()
    assert reference[1][-1, -1]
    probe.max_points = 6
    for before, after in zip(reference, queries(), strict=True):
        np.testing.assert_array_equal(before, after)
    probe.max_points = 2
    with pytest.raises(ValueError, match="single strand"):
        probe.query(v, t, p, r)


def test_layer_edits_restore_complete_strands_and_require_training_views(tmp_path):
    scalp = SimpleNamespace(
        v=np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0]], float),
        t=np.array([[0, 1, 2]]),
        zbuffer=lambda w, k, size: np.full(size, np.inf),
    )
    camera = np.eye(4)
    camera[2, 3] = 30
    capture = SimpleNamespace(
        W=[camera, camera],
        K=[np.diag([60, 60, 1])] * 2,
        frames=np.zeros((2, 32, 32, 3), dtype="u1"),
        observation=lambda i: (None, np.full((32, 32), i, dtype="f"), None),
    )
    p = np.array([[[4, 4, z] for z in range(10)]] * 3, float)
    proposal = p.copy()
    proposal[:, 2:, 0] += 0.2
    proposal[1, -1, 2] = 19
    proposal[2, 2:, 2] -= 2.5
    probe = Probe(tmp_path, native=False)

    def route(views, train=(1,)):
        return supported_routes(
            scalp,
            probe,
            p,
            proposal,
            np.full(p.shape[:2], 0.03),
            np.zeros(len(p), dtype=int),
            capture,
            views,
            train=train,
        )

    merged, keep = route([1])
    np.testing.assert_array_equal(keep, [True, False, False])
    np.testing.assert_array_equal(merged[0], proposal[0])
    np.testing.assert_array_equal(merged[1:], p[1:])
    np.testing.assert_array_equal(route([0, 1], train=(0, 1))[0], p)
    with pytest.raises(ValueError, match="training views"):
        route([0])
    proposal[0, 1, 2] += 0.2
    with pytest.raises(ValueError, match="seated"):
        route([1])
