"""Input-only rod bootstrapping and geometric detail invariants."""

from types import SimpleNamespace

import numpy as np
import pytest

from curvilinear_groom.pipeline import Pipeline
from curvilinear_groom.rod_fringe import comb_part, curl_tips, gather_ends, seat_nearby
from curvilinear_groom.rod_geometry import fill_core
from curvilinear_groom.rod_routes import measured_routes, reflectance
from curvilinear_groom.rod_support import marginal_support


def capture():
    class Frames:
        def __getitem__(self, row):
            assert row in (1, 4)
            image = np.full((30, 30, 3), [77, 39, 23], np.uint8)
            image[:6] = 240
            image[:, 0] = 230
            return image

    return SimpleNamespace(
        frames=Frames(), observation=lambda i: (None, np.ones((30, 30)))
    )


def test_quantile_anchors_ignore_highlights_and_nontraining_rows():
    rgb = reflectance(capture(), [1, 4])
    assert rgb["root_colors"].max() < rgb["colors"].max()
    assert np.all(rgb["tip_colors"] >= rgb["colors"])
    assert np.all(np.diff(rgb["colors"]) < 0)
    assert rgb["colors"].max() < 0.08
    override = reflectance(capture(), [1], style={"color": [0.2] * 3})
    for value in override.values():
        np.testing.assert_allclose(value, 0.2)
    with pytest.raises(ValueError, match="reflectance"):
        reflectance(capture(), [])
    with pytest.raises(ValueError, match="finite"):
        reflectance(capture(), [1], style={"color": [1, np.nan, 0.1]})


def test_measured_routes_include_bound_seats_and_camera_palette():
    job = SimpleNamespace(capture=capture(), meta={}, views=lambda n: [1, 4])
    ids = np.arange(5)
    g = measured_routes(job, np.zeros((5, 20, 3)), ids, np.eye(3)[ids % 3], ids)
    assert g["root_colors"].shape == (5, 3)
    np.testing.assert_array_equal(g["host"], ids)
    assert not g["wisp"].any()


def test_explicit_stage_bootstraps_without_seeds(tmp_path):
    p = Pipeline.__new__(Pipeline)
    p.root = tmp_path
    p.meta = {}
    p.run = lambda: p.meta.copy()
    assert p.rods() == {"rods": {}}
    p.meta = {"direct": {}}
    with pytest.raises(ValueError, match="one final fit"):
        p.rods()


def test_late_artist_edits_use_physical_seed(tmp_path):
    p = Pipeline.__new__(Pipeline)
    p.root = tmp_path
    p.meta = {"rods": {}, "bounds": [[2]], "strokes": {"2": [[1]]}}
    assert not p._route_seed()
    (tmp_path / "flow.npz").touch()
    assert p._route_seed()
    for edit in ("refine", "contours", "curls"):
        p.meta[edit] = [2]
        assert not p._route_seed()
        del p.meta[edit]


def test_mismatched_route_manifest_aborts_before_promotion(tmp_path):
    p = Pipeline.__new__(Pipeline)
    p.root = tmp_path
    p.meta = {"rods": {}}
    p.tag = "changed"
    np.savez(tmp_path / "routes.npz", route_manifest="prior")
    with pytest.raises(ValueError, match="manifest"):
        p.rods(fresh=True, routes=True)
    assert not (tmp_path / "groom.npz").exists()


def test_fringe_capacity_and_maximum_association_distance():
    g = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    roots = np.vstack([np.repeat(g[:1], 5, 0), [40, 0, 0]])
    owner = seat_nearby(roots, g, capacity=2)
    assert owner[-1] == -1
    np.testing.assert_array_equal(np.bincount(owner[owner >= 0]), [2, 2])


def test_end_grouping_preserves_earlier_waves_and_terminal_lengths():
    t = np.linspace(0, 1, 80)
    p = np.zeros((12, len(t), 3))
    p[:, :, 1] = 200 * t + np.arange(len(p))[:, None] * 0.2
    p[:, :, 0] = np.arange(len(p))[:, None] * 0.5
    p[6:, :, 0] += 40
    out = gather_ends(p, np.random.default_rng(4))
    np.testing.assert_array_equal(out[:, :40], p[:, :40])
    np.testing.assert_array_equal(out[:, :, 1], p[:, :, 1])
    assert np.ptp(out[:6, -1, 0]) < 1.5
    assert np.min(out[6:, -1, 0]) > 40


def test_marginal_support_distinguishes_missed_hair_and_background():
    p = np.zeros((3, 20, 3))
    p[:, :, 0] = np.array([15, 45, 55])[:, None]
    p[:, :, 1] = np.linspace(10, 45, 20)
    p[:, :, 2] = 100
    matte = (np.indices((64, 64))[1] < 30).astype(float)
    depth = np.where(np.indices((64, 64))[1] > 50, 50, 200)
    view = {"W": np.eye(4), "K": np.diag([100, 100, 1]), "matte": matte, "depth": depth}
    w = marginal_support(p, [view], 15)
    assert w[0] > w[2] == 1.0 > w[1]


def chart():
    def sample(q):
        return np.broadcast_to([90.0, 0.23, 21.0, 1.8], q.shape[:-1] + (4,))

    return SimpleNamespace(center=np.zeros(3), reference=1.0, sample=sample)


def test_part_and_fill_keep_original_endpoints_attached():
    p = np.zeros((8, 64, 3))
    p[:, :, 1] = -90 - np.linspace(0, 10, 64)
    p[:, :, 2] = np.linspace(-38, 30, 64)
    p[:, :, 0] = np.arange(8)[:, None] - 3.5
    host = SimpleNamespace(
        center=np.zeros(3),
        width=166,
        side=lambda p: p[..., 0],
        part=np.array([[-44, 0], [36, 0]]),
    )
    field = {"x": np.array([[0.0, -114.0, 0.0]]), "opacity": np.array([0.8])}
    y = comb_part(host, chart(), p, np.random.default_rng(23))
    z = fill_core(y, chart(), field)
    for q in (y, z):
        np.testing.assert_array_equal(q[:, 0], p[:, 0])
        assert np.isfinite(q).all() and not np.allclose(q, p)


def test_isolated_curl_continuations_do_not_replace_the_sheet():
    # Keep the glancing crests inside a single suppression neighborhood.
    t = np.r_[
        np.linspace(-0.70, -0.05, 48, endpoint=False), np.linspace(-0.05, 0.1, 48)
    ]
    p = np.tile(np.c_[110 * np.cos(t), 110 * np.sin(t), 0 * t], (25, 1, 1))
    host = SimpleNamespace(center=np.zeros(3), width=170)
    active, q, share = curl_tips(host, chart(), p, np.random.default_rng(5))
    assert active.sum() == 1
    assert np.all((share >= 0) & (share <= 1))
    np.testing.assert_array_equal(q[~active], p[~active])
    np.testing.assert_allclose(q[active, 0], p[active, 0])
    assert np.linalg.norm(q[active, -1], axis=-1).min() > 115


def test_part_spacing_preserves_orientation_and_bounded_reach():
    from curvilinear_groom.rod_fringe import part_spacing

    host = SimpleNamespace(
        part=np.array([[0.0, 1.0], [93.0, -2.0]]),
        center=np.zeros(3),
        side=lambda r: r[:, 0],
    )
    z = np.r_[np.linspace(6, 20, 60), np.linspace(22, 90, 20)]
    p = np.column_stack((np.ones(len(z)), np.full(len(z), -64.0), z))
    a = part_spacing(host, p)
    assert abs(a).max() <= 9 and np.median(a) > 1
    assert np.all(np.diff(z + a) >= 0)
    mirrored = p * [-1, 1, 1]
    other = np.vstack((p, mirrored[::-2], p * [10, 1, 1]))
    d = part_spacing(host, other)
    np.testing.assert_array_equal(a, d[: len(a)])
    assert not d[-len(a) :].any()


def test_tip_contributions_ignore_occluded_photograph_areas():
    from curvilinear_groom.rod_support import tip_margins

    mask = (np.indices((60, 60))[1] < 31).astype("f")
    visible = np.where(np.indices((60, 60))[1] > 48, 80, 125)
    v = {"matte": mask, "depth": visible, "W": np.eye(4), "K": np.diag([100, 100, 1])}
    q = np.zeros((4, 20, 3))
    q[:, :, 0] = np.array([15, 27, 42, 55])[:, None]
    q[:, :, 1] = np.linspace(10, 46, 20)
    q[:, :, 2] = 100
    pos, neg = tip_margins(q[:1], q, [v], copies=28)
    assert 0 < pos[0] < pos[1] and pos[1] > neg[1]
    assert neg[2] > pos[2]
    assert pos[3] == neg[3] == 0


def test_projection_support_can_reject_an_entire_region():
    from curvilinear_groom.rod_fringe import curl_tips

    t = np.linspace(-0.45, 0.35, 80)
    p = np.tile(np.c_[110 * np.cos(t), 110 * np.sin(t), 0 * t], (20, 1, 1))
    w = np.eye(4)
    w[:3, 3] = (0, 0, 220)
    camera = {
        "W": w,
        "K": np.array([[160, 0, 96], [0, 160, 96], [0, 0, 1.0]]),
        "matte": np.zeros((210, 210)),
        "depth": np.full((210, 210), 300.0),
    }
    host = SimpleNamespace(center=np.zeros(3), width=170)
    active, q, _ = curl_tips(host, chart(), p, np.random.default_rng(8), views=[camera])
    assert not active.any()
    np.testing.assert_array_equal(q, p)
