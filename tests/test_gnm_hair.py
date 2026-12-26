"""Synthetic dark fibers, camera geometry, volumetric support and attachment."""

import numpy as np
import pytest

from gaussian_hair_groom.hair_fit import resample
from gaussian_hair_groom.hair_groom import place_roots, sample, scatter
from gaussian_hair_groom.hair_volume import Volume, observe, project, validate_views


def test_hair_holdout_has_no_index_aliases_or_overlap():
    marks = {"volume": [2, 3], "strokes": {"0": []}, "prune": [3]}
    validate_views(5, [1, 2], [4], marks)
    for bad in ([-1], [5], [2, 2], [True], [1.0], [], [4]):
        with pytest.raises(ValueError):
            validate_views(5, bad, [4], marks)
    for bad in (
        {"volume": [4]},
        {"strokes": {"4": []}},
        {"prune": [4]},
        {"strokes": {"01": []}},
    ):
        with pytest.raises(ValueError):
            validate_views(5, [1], [4], bad)


def test_dark_stroke_orientation():
    image = np.full((64, 64, 3), [50, 56, 60], dtype="u1")
    image[:, 31:35] = 8
    subject, hair, flow = observe(image)
    assert subject[30, 10] == 0
    assert hair[32, 33] > 0.95
    assert flow[32, 33, 0] < -0.9
    assert abs(flow[32, 33, 1]) < 0.01


def test_ray_termination_and_reprojection():
    density = np.zeros((9, 9, 14), "f4")
    density[4, 4, [3, 10]] = 9
    volume = Volume(np.array([-4, -4, 2]), 1, density, np.ones_like(density))
    K = np.array([[100.0, 0, 5.0], [0, 100.0, 5.0], [0, 0, 1.0]])
    uv = np.array([[5.0, 5.0]])
    o, r, d, w = volume.lift(uv, np.eye(4), K)
    z = d[w[0].argmax()]
    assert abs(z - 5) < 1
    p = o + r * z
    got, _ = project(p, np.eye(4), K)
    np.testing.assert_allclose(got, uv, atol=1e-8)
    assert w[0, d > 10].sum() < 1e-3


def test_mass_excludes_background():
    class Synthetic:
        def samples(self, ids):
            for _ in ids:
                yield np.eye(4), np.eye(3), (np.ones((8, 8)), np.zeros((8, 8)), None)

    points = {
        "x": np.array([[2.0, 2.0, 10.0]]),
        "cov": np.array([np.eye(3)]),
        "opacity": np.array([0.8]),
    }
    volume = Volume.build(Synthetic(), points, [0])
    assert volume.density.max() > 0
    assert volume.support.max() == 0
    points["cov"][0, 2, 2] = -1
    with pytest.raises(ValueError, match="Invalid hair splats"):
        Volume.build(Synthetic(), points, [0])


def test_rooted_straight_strand_and_subdivision():
    p = resample(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), 9)[None]
    sampled = sample(p, np.linspace(0, 1, 5)[None, :])
    np.testing.assert_allclose(sampled, p[:, ::2])
    children = p + scatter(p, np.random.default_rng(1), 0.2, 1.0)
    roots = np.array([[0.0, 2.0, 0.0]])
    placed = place_roots(children, roots, np.array([[0.0, 0.0, 1.0]]), 3.0)
    np.testing.assert_allclose(placed[:, 0], roots)
    assert placed[0, 1, 2] > 0


def test_kinematic_witness_and_lss_binding():
    from gaussian_hair_groom.hair_export import line_data
    from gaussian_hair_groom.hair_motion import witness

    v = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([[0, 1, 2]])
    points = np.array([[0.0, 0.25, 0.25], [1.0, 0.25, 0.25]])
    sample = {
        "host": np.array([0]),
        "points": points,
        "radii": np.array([0.05, 0.01]),
        "bary": np.array([[0.5, 0.25, 0.25]]),
        "root_uv": np.zeros((1, 2)),
        "offsets": np.array([0, 2]),
    }
    out = line_data(sample, "Guides", v, t)
    np.testing.assert_allclose(out["Guides"][0, 0], [0, 0.00025, -0.00025])
    np.testing.assert_allclose(out["Guides_bind"], [[0.25, 0.25, 0.0]])
    with pytest.raises(ValueError, match="neutral host"):
        line_data(sample, "Guides", v + 1, t)
    for hz in (120, 480):
        check = witness(sample, t, [v, v + [0.0, 2.0, 0.0], v], hz)
        assert check["frames"] == hz // 2 + 1
        assert check["max_root_motion_mm"] == 2.0
        assert check["max_root_error_mm"] < 1e-6
        assert check["end_tip_displacement_mm"] == 0.0
        assert check["max_tip_speed_mm_s"] > 0
    for bad in (
        {"points": points + [10, 0, 0]},
        {"host": np.array([-1])},
        {"offsets": np.array([1, 2])},
        {"bary": np.array([[1.5, -0.5, 0]])},
        {"bary": np.array([[0, 0.25, 0.25]])},
    ):
        with pytest.raises(ValueError):
            witness({**sample, **bad}, t, [v, v], 120)
    near = {**sample, "points": points + [0.00004, 0, 0]}
    check = witness(near, t, [v, v], 120)
    assert check["max_root_error_mm"] == pytest.approx(0.00004)
    assert check["max_root_motion_mm"] == 0


def test_area_budget_redirects_or_drops_excess_roots():
    from types import SimpleNamespace

    from gaussian_hair_groom.hair_finish import seats

    vertices = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]]
    )
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    scalp = SimpleNamespace(
        v=vertices,
        t=faces,
        eligible=np.arange(2),
        centers=vertices[faces].mean(1),
        area=np.ones(2),
        density=np.ones(4),
        boundary=np.array([[-5.0, 0.0], [5.0, 0.0]]),
    )
    ok, points, host, bary = seats(
        scalp, np.zeros((7, 3)), np.random.default_rng(4), limit=2
    )
    assert ok.sum() == 4
    assert np.bincount(host).tolist() == [2, 2]
    np.testing.assert_allclose(
        np.einsum("bi,bij->bj", bary, vertices[faces[host]]), points
    )
    assert len(np.unique(points, axis=0)) == 4
    keep, _, extra, _ = seats(
        scalp,
        np.zeros((7, 3)),
        np.random.default_rng(4),
        limit=2,
        occupied=np.array([0, 0, 1]),
    )
    assert keep.sum() == 1
    assert extra.tolist() == [1]


def test_control_cover_preserves_contours_and_distance():
    from gaussian_hair_groom.hair_export import select_guides

    p = np.array(
        [[[0.0, float(y), 0.0], [1.0, float(y), 0.0]] for y in (0, 1, 12, 13, 0)]
    )
    owner = np.zeros(5, int)
    contour = np.array([-1, -1, -1, -1, 0])
    selected, parent = select_guides(p, owner, contour, 2.0)
    assert len(selected) == 3
    assert parent[0] != parent[4]
    assert np.linalg.norm(p - p[selected[parent]], axis=2).max() <= 2.0
    with pytest.raises(ValueError):
        select_guides(p, owner, contour, -1.0)


def test_screen_tail_keeps_root_and_depth():
    from gaussian_hair_groom.hair_curls import _trace_tail

    t = np.linspace(0, 1, 52)
    p = np.array([np.stack((t * 2, t * 0, t * 0 + 10), axis=1)])
    K = np.diag([100.0, 100.0, 1.0])
    tail = _trace_tail(
        p, np.eye(4), K, [5, 0, 12, 12, 20, 8], 12, np.random.default_rng(90)
    )
    assert tail.shape == p.shape
    np.testing.assert_allclose(tail[:, 0], p[:, 0])
    assert np.isfinite(tail).all()
    assert tail[0, -1, 1] > 0


def test_scalp_texture_preserves_weight_and_pads_seam(tmp_path):
    from types import SimpleNamespace

    import cv2

    from gaussian_hair_groom.hair_fit import Scalp

    scalp = SimpleNamespace(
        eligible=np.array([0]),
        density=np.full(3, 0.5),
        udim=np.array([1001]),
        uv=np.array([[[0.25, 0.75], [0.75, 0.75], [0.25, 0.25]]]),
        t=np.array([[0, 1, 2]]),
    )
    Scalp.save(scalp, tmp_path, size=16)
    image = cv2.imread(str(tmp_path / "hairline.1001.png"), cv2.IMREAD_UNCHANGED)
    assert image.dtype == np.uint16
    assert image[4, 4] == image[3, 4] == 32768
    assert image[2, 4] == 0


def test_soft_envelope_preserves_root_and_terminal_turn():
    from gaussian_hair_groom.hair_profile import compact

    profile = {
        "center_mm": 0,
        "axis_limits_mm": [[-50, 10, 10], [50, 10, 10]],
        "crown_mm": 40,
        "nape_mm": 40,
    }
    t = np.linspace(0, 1, 52)
    p = np.stack([20 * np.sin(0.85 * np.pi * t), 20 * t, t * 0], axis=1)[None]
    q = compact(p, profile)
    np.testing.assert_array_equal(p[:, :3], q[:, :3])
    assert 10 < q[0, :, 0].max() < p[0, :, 0].max()
    assert q[0, -1, 0] < q[0, -2, 0]
    with pytest.raises(ValueError, match="silhouette"):
        compact(p, {**profile, "axis_limits_mm": [[0, 5, 5], [0, 6, 6]]})
    with pytest.raises(ValueError, match="fringe"):
        compact(p, {**profile, "fringe": [[[0, 0, 1], [1, 0, 1], 1.0]]})


def test_fill_needs_unoccluded_and_photographically_supported_growth():
    from types import SimpleNamespace

    from gaussian_hair_groom.hair_profile import visible_fill

    frame = np.full((64, 64, 3), [50, 56, 60], dtype="u1")
    frame[12:52, 12:52] = 8
    capture = SimpleNamespace(W=[np.eye(4)], K=[np.eye(3)], frames=[frame])
    scalp = SimpleNamespace(zbuffer=lambda _w, _k, shape: np.full(shape, 2.0))
    points = np.array(
        [[20, 20, 1], [32, 32, 1], [5, 5, 1], [90, 90, 3], [32, 32, 1]], float
    )
    points = np.repeat(points[:, None, :], 104, axis=1)
    points[4] = points[0]
    mask = visible_fill(scalp, capture, points, 1, [0])
    assert mask.tolist() == [True, True, False, False, False]


def test_sectioned_growth_tightens_children_without_changing_anchors():
    from types import SimpleNamespace

    from scipy.spatial import cKDTree

    from gaussian_hair_groom.hair_groom import children, part_axis

    scalp = SimpleNamespace(
        v=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]),
        normal=np.array([[0.0, 0.0, 1.0]]),
        eligible=np.array([0]),
        t=np.array([[0, 1, 2]]),
        tree=cKDTree(np.zeros((1, 3))),
        part=np.array([[-50.0, 0.0], [50.0, 0.0]]),
    )
    z = np.linspace(-50, 50, 52)
    np.testing.assert_array_equal(part_axis(scalp, z, False), np.zeros_like(z))
    staggered = part_axis(scalp, z, True)
    assert staggered.min() < -1 < 1 < staggered.max()
    path = np.zeros((1, 52, 3))
    path[0, :, 2] = z + 50
    reference, *binding = children(scalp, path, np.random.default_rng(5), 256)
    tight, *same = children(scalp, path, np.random.default_rng(5), 256, sections=True)
    for a, b in zip(binding, same, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(tight[:, 0], reference[:, 0])
    assert (
        np.linalg.norm(tight[:, -1, :2], axis=1).mean()
        < np.linalg.norm(reference[:, -1, :2], axis=1).mean()
    )
