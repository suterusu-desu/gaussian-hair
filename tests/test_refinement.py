from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.config import GroomConfig, hairline
from gaussian_hair_groom.hair_blender import configure_cycles, scalp_mask
from gaussian_hair_groom.hair_groom import follow_flow
from gaussian_hair_groom.hair_sculpt import (
    bridge,
    extend_underlayer,
    part_pairs,
    sculpt_arc,
)
from gaussian_hair_groom.hair_volume import Volume, observable
from gaussian_hair_groom.hair_wisps import split_ends, stereo_pairs
from gaussian_hair_groom.visibility import coverage, screen


def config(**overrides):
    p = np.array([[-65.0, -73, -72], [65, 63, 72]])
    return GroomConfig.derive(p, hairline(p), overrides)


@pytest.mark.parametrize(
    "key,value",
    [
        ("edge_thinning", 1),
        ("edge_brightening", -1),
        ("flow_strength", 1.01),
        ("cohesion", -1),
        ("root_color", [1, 2, 0]),
        ("root_fade", 0),
        ("tip_taper", -1),
        ("split_probability", 1.1),
        ("split_start", 1),
    ],
)
def test_invalid_style(key, value):
    with pytest.raises(ValueError):
        config(**{key: value})


def test_color_defaults_and_mask_are_local():
    assert config().edge_brightening == config().edge_thinning == 0
    assert GroomConfig.classic().edge_brightening == 0.85
    assert config(root_color=[0.006, 0.004, 0.003]).root_color == (0.006, 0.004, 0.003)
    mask = scalp_mask(np.array([[0, 1, 2], [1, 2, 3]]), [0], np.ones(4))
    np.testing.assert_array_equal(mask, [[1, 1, 1], [0, 0, 0]])
    s = SimpleNamespace(cycles=SimpleNamespace())
    configure_cycles(s)
    assert (s.cycles.max_bounces, s.cycles.transparent_max_bounces) == (7, 12)


def test_axial_consensus_and_isotropic_fallback(tmp_path):
    mask = np.ones((64, 64))
    W = np.eye(4)
    W[2, 3] = 45
    K = np.array([[30, 0, 32], [0, 30, 32], [0, 0, 1.0]])
    capture = SimpleNamespace(samples=lambda ids: [(W, K, (mask, mask, None))])

    def make(cov):
        return Volume.build(
            capture,
            {"x": np.zeros((1, 3)), "cov": cov[None], "opacity": np.array([0.8])},
            [0],
            1.0,
        )

    v = make(np.array([[5.0, 3, 0], [3, 5, 0], [0, 0, 1]]))
    v.save(tmp_path / "v.npz")
    v = Volume(**dict(np.load(tmp_path / "v.npz")))
    dp = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    correction = v.flow(np.zeros_like(dp), dp)
    assert correction[0, 1] > 0.1
    np.testing.assert_allclose(correction[0], -correction[1])
    np.testing.assert_allclose(make(np.eye(3)).flow(np.zeros_like(dp), dp), 0)
    q = np.zeros((1, 11, 3))
    q[0, :, 0] = np.arange(-5, 6)
    result = follow_flow(v, q, 1.0)
    np.testing.assert_array_equal(q[:, :2], result[:, :2])
    assert np.max(abs(q - result)) > 0.05


def test_hemisphere_and_depth_gate():
    W = np.eye(4)
    cut = np.array([1.0, 8.0])
    c = SimpleNamespace(bust=cut)
    q = np.array([[[0.0, 2, 10], [2.0, 2, 10]]], dtype="f4")
    r = np.full((1, 2), 0.1)
    K = np.array([[20.0, 0, 10], [0, 20, 10], [0, 0, 1]])
    depth = np.full((24, 24), np.inf)
    assert not observable(c, W, q).any()
    assert observable(c, -W, q).all()
    assert coverage(q, r, W, K, depth, True, cut).sum() == 0
    assert coverage(q, r, W, K, depth, False, cut).sum() == pytest.approx(1.6)
    assert coverage(q, r, W, K, np.zeros_like(depth), False, cut).sum() == 0


def test_whole_family_requires_both_support_and_no_extra_overdraw():
    field = np.array([0.0, 1.0])
    state = {0: (field, np.array([1.0, 0.0]), np.array([0.0, 1.0]))}
    edits = {
        k: {0: (np.arange(2), np.array(d))}
        for k, d in enumerate([[1, -1], [3, 0.25], [-0.5, -0.5]])
    }
    keep, gain = screen(state, edits)
    assert keep == [0]
    np.testing.assert_allclose(field, [1.0, 0.0])
    np.testing.assert_allclose(gain, 1 - np.exp(-1))


def test_part_pairing_and_bridge_preserve_seats_and_exchanged_endpoints():
    q = np.zeros((4, 64, 3))
    q[:, :, 2] = np.array([0, 11, 11, 0])[:, None]
    q[:, :, 0] = np.array([-1, 1, -1, 1])[:, None] * np.linspace(2, -28, 64) + 5
    q[:, :, 1] = np.arange(64) * -0.4
    pairs = part_pairs(q, np.full(4, 0.04), np.array([[-3, 5], [15, 5]]), 2, 1, 1)
    assert {tuple(a) for a in pairs} == {(0, 3), (2, 1)}
    src = q[pairs[:, 0]]
    dst = q[pairs[:, 1]]
    b = bridge(src, dst, 14)
    np.testing.assert_array_equal(b[:, :2], src[:, :2])
    np.testing.assert_allclose(b[:, 14:], dst[:, 14:])


def test_arc_selection_keeps_other_end_of_a_partial_lock():
    q = np.zeros((3, 64, 3))
    q[:, :, 0] = np.array([0, 50, 100])[:, None]
    q[:, :, 1] = np.arange(64) * 2
    arc = q[0, 11:49].copy()
    arc[4:-4, 0] = 6
    ids, new = sculpt_arc(
        q, np.ones(3, bool), arc, 3, 1, np.random.default_rng(13), tail=False
    )
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_array_equal(new[:, [0, 1, -1]], q[ids][:, [0, 1, -1]])
    assert new[0, 28, 0] > 3


def test_underlayer_respects_mask_and_local_root():
    cfg = config(scale=1, center_z=0, tuft_y=-20)
    q = np.zeros((6, 84, 3))
    q[:, :, 2] = np.linspace(10, 55, 84)
    guide = np.column_stack(
        [np.zeros(28), np.linspace(-30, 230, 28), np.linspace(10, 90, 28)]
    )
    selected = np.array([False, True, True, False, True, True])
    args = {"guides": [0], "count": 4, "width_mm": 3}
    [(family, idx, p)] = list(
        extend_underlayer(
            SimpleNamespace(config=cfg),
            q,
            selected,
            guide[None],
            args,
            np.random.default_rng(42),
        )
    )
    np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(selected))
    np.testing.assert_array_equal(p[:, :2], q[idx, :2])
    assert family == 0 and np.min(p[:, -1, 1]) > 180


def test_tip_and_stereo_guards():
    p = np.zeros((5, 100, 3))
    p[:, :, 1] = np.arange(100)
    r = np.full((5, 100), 0.04)
    old = p.copy()
    label = np.full(5, -1)
    assert not split_ends(
        p, r, label, label, np.random.default_rng(8), config(split_probability=0)
    ).any()
    assert split_ends(
        p,
        r,
        label,
        label,
        np.random.default_rng(8),
        config(split_probability=1, split_start=0.85),
    ).all()
    np.testing.assert_array_equal(old[:, :85], p[:, :85])
    with pytest.raises(ValueError, match="training"):
        stereo_pairs(None, {}, [[0, 0, [2], 3, 1.0]], [0, 1])
