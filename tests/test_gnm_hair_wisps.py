"""Stereo lock placement, taper and pinned growth on synthetic fibers."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.hair_volume import project
from gaussian_hair_groom.hair_wisps import connect, host_margin, split_ends, triangulate


def test_triangulation_requires_consistent_camera_evidence():
    w = np.stack([np.eye(4), np.eye(4)])
    w[1, 0, 3] = -12
    k = np.array([[600.0, 0, 160], [0, 600, 120], [0, 0, 1.0]])
    cap = SimpleNamespace(W=w, K=[k, k])
    path = np.array(
        [[0.0, 1.0, 65.0], [1.0, 2.0, 66.0], [1.0, 4.0, 66.5], [0.5, 6.0, 67.0]]
    )
    pairs = np.column_stack([project(path, c, k)[0] for c in w])
    result, error = triangulate(cap, 0, 1, pairs)
    np.testing.assert_allclose(result, path, atol=1e-9)
    assert error < 1e-8
    with pytest.raises(ValueError):
        triangulate(cap, 0, 0, pairs)
    pairs[2, 3] += 24
    with pytest.raises(ValueError, match="inconsistent"):
        triangulate(cap, 0, 1, pairs)


def test_new_lock_tracks_trace_without_moving_follicles():
    curves = np.zeros((16, 52, 3))
    curves[:, :, 2] = np.linspace(0, 84, 52)
    target = np.array(
        [[0.0, 0.0, 8.0], [1.0, 2.0, 30.0], [3.0, 7.0, 50.0], [10.0, 9.0, 84.0]]
    )
    q = connect(curves, target, 0.8, np.random.default_rng(31))
    np.testing.assert_array_equal(q[:, :2], curves[:, :2])
    assert q[:, -1, 0].mean() > 7
    assert np.isfinite(q).all()


def test_approach_guard_is_local_and_bounded():
    host = SimpleNamespace(
        v=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        t=np.array([[0, 1, 2]]),
        normal=np.array([[0.0, 0.0, 1.0]]),
    )
    probe = SimpleNamespace(query=lambda v, t, p: np.zeros(p.shape[:2], dtype=int))
    points = np.array([[0.2, 0.3, -0.6], [0.3, 0.5, 2.8], [0.7, 0.2, -5.0]])
    moved, shift = host_margin(points, host, probe, 1.7)
    np.testing.assert_allclose(moved[:, :2], points[:, :2])
    np.testing.assert_allclose(moved[:, 2], [1.7, 2.8, -2.0])
    assert shift == 3.0


def test_loosened_tips_preserve_anchors_and_get_thinner():
    p = np.zeros((200, 52, 3), np.float32)
    p[:, :, 1] = np.linspace(0, 81, 52)
    p[:, :, 2] = 12
    r = np.full(p.shape[:2], 0.025, np.float32)
    labels = np.full(len(p), -1, int)
    labels[:30] = 0
    original = p.copy()
    mask = split_ends(p, r, labels, labels, np.random.default_rng(15))
    assert 0 < mask.sum() < len(p)
    assert not mask[:30].any()
    np.testing.assert_array_equal(original[~mask], p[~mask])
    np.testing.assert_array_equal(original[:, :2], p[:, :2])
    assert np.all(r[mask, -1] < r[mask, 0])
    assert np.all(r > 0)
