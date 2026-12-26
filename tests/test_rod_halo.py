"""Free ends cannot relax the dense hull, contact or crown constraints."""

from types import SimpleNamespace

import numpy as np

from gaussian_hair_groom.rod_geometry import bend_admissible, signed_mask, turns
from gaussian_hair_groom.rod_halo import Release, choose_singles, peel, release_families
from gaussian_hair_groom.rod_support import halo_alpha, tip_margins


def studio():
    rgb = np.full((96, 96, 3), 205, "u1")
    rgb[:, :26] = 28
    rgb[10:83, 32] = 176
    rgb[10:83, 36] = 167
    rgb[10:83, 44] = 185
    alpha = np.zeros((96, 96), "f")
    alpha[:, :26] = 1
    alpha[:, 32] = 0.15
    alpha[:, 57] = 0.02
    depth = np.full_like(alpha, 1.0e6)
    depth[:, 44] = 85
    return {
        "matte": alpha,
        "rgb": rgb,
        "depth": depth,
        "W": np.eye(4),
        "K": np.diag([100.0, 100.0, 1.0]),
    }


def test_two_zones_restore_translucent_lines_without_expanding_dense_hull():
    view = studio()
    core = signed_mask(view["matte"])
    alpha = halo_alpha(view)
    assert core[21, 32] > 0 and core[21, 36] > 0
    assert alpha[21, 32] >= 0.15 and alpha[21, 36] > 0.15
    assert alpha[21, 44] == alpha[21, 57] == alpha[21, 64] == 0
    np.testing.assert_array_equal(core, signed_mask(view["matte"]))
    assert view["matte"][21, 36] == 0
    assert not alpha[:, :26].any()


def test_featureless_shading_is_not_soft_support():
    view = studio()
    view["rgb"][:, 27:] = np.linspace(93, 220, 69, dtype="u1")[None, :, None]
    alpha = halo_alpha(view)
    assert not alpha[:, 35:75].any()
    view.pop("rgb")
    assert halo_alpha(view)[24, 32] == np.float32(0.15)


def test_halo_support_rewards_aligned_fiber_over_clear_or_occluded_ray():
    v = studio()
    p = np.zeros((5, 58, 3))
    p[:, :, 0] = np.array([14.5, 32.5, 36.5, 44.5, 64.5])[:, None]
    p[:, :, 1] = np.linspace(16, 74, 58)
    p[:, :, 2] = 100
    credit, cost, _, count, *_ = tip_margins(p[:1], p, [v, v], copies=18, details=True)
    assert min(credit[1:3]) > max(credit[3:]) and min(count[1:3]) == 2
    assert cost[4] > credit[4] and cost[3] == credit[3] == 0
    assert np.all(cost[1:3] < cost[4])


def kink(degree, at=14):
    a = np.deg2rad(degree)
    e = np.tile([1.0, 0.0, 0.0], (20, 1))
    e[at:] = [np.cos(a), 0, np.sin(a)]
    return np.r_[np.zeros((1, 3)), e.cumsum(0)] + [0, 2, 0]


def test_only_designated_curl_tips_below_crown_can_exceed_carrier_bend():
    p = np.stack(
        [
            kink(28),
            kink(28),
            kink(28, 11),
            kink(28, 12),
            kink(28),
            kink(36),
            kink(12, 3),
        ]
    )
    p[4, :, 1] *= -1
    free = np.array([True, False, True, True, True, True, False])
    np.testing.assert_array_equal(
        bend_admissible(p, np.zeros(3), free), [1, 0, 0, 1, 0, 0, 1]
    )
    p[0, 15:] = p[0, 14] + 3 * (p[0, 15:] - p[0, 14])
    assert not bend_admissible(p, np.zeros(3), free)[0]
    assert not bend_admissible(p[:1], np.zeros(3))[0]


def test_flyaway_peels_monotonically_without_a_terminal_anchor():
    p = np.zeros((2, 80, 3))
    p[:, :, 0] = 80
    p[:, :, 1] = np.linspace(0, 13, 80)
    t = np.linspace(0, 1, 80)[None]
    x = peel(p, np.zeros(3), t, np.array([5.0, 14.0]), np.array([-0.25, 0.72]))
    assert not x[:, 0].any()
    assert np.all(np.diff(x[:, :, 0], axis=1) > 0)
    np.testing.assert_allclose(x[:, -1, 0], [5, 14])
    assert np.all(np.diff(np.linalg.norm(x, axis=2), axis=1) > 0)


def test_releases_leave_exact_seats_and_reject_contacts_at_full_radius():
    stations = 64
    x = np.tile([80.0, -5.0, 0.0], (10, stations, 1)).astype("f")
    x[:, :, 1] += np.linspace(0, 79, stations)
    x[:, :, 2] = np.linspace(0, 0.3, 10)[:, None]
    p = x[:1].copy()
    data = {
        "points": x.copy(),
        "host": np.arange(10),
        "parent": np.zeros(10, int),
        "radii": np.broadcast_to(
            np.linspace(0.04, 0.004, stations, dtype="f"), (10, stations)
        ).copy(),
        "wisp": np.zeros(10, bool),
        "fine": np.zeros(10, bool),
    }

    def reject(q, r, f):
        assert r.min() >= 0.00399 and r[:, 0].max() >= 0.0399
        return f == 0

    host = SimpleNamespace(center=np.zeros(3), bad=reject)
    q = p.copy()
    q[0, :, 0] += 12 * np.linspace(0, 1, stations) ** 2
    plan = Release(np.array([2]), q, np.array([0.7]), np.array([12.0]), np.array([4]))
    release_families(data, host, p, plan, np.random.default_rng(10), curly=True)
    np.testing.assert_array_equal(data["points"][:, 0], x[:, 0])
    np.testing.assert_array_equal(data["points"][0], x[0])
    sel = data["extended"]
    assert not sel[0] and 3 <= sel.sum() <= 9
    assert np.all(data["curly_tip"] == sel) and np.all(data["halo_votes"][sel] == 4)
    assert turns(data["points"][sel]).max() < 15
    np.testing.assert_allclose(data["radii"][sel, -1], 0.004)
    np.testing.assert_array_equal(data["points"][~sel], x[~sel])


def test_single_trials_spend_the_budget_on_photographed_exits():
    view = studio()
    q = np.zeros((4, 50, 3))
    q[:, :, 0] = np.array([35.5, 15.5, 65.5, 88.5])[:, None]
    q[:, :, 1] = np.linspace(14, 72, 50)
    q[:, :, 2] = 100
    part = {"points": q, "wisp": np.array([True, False, True, True])}
    ids, votes = choose_singles(
        q[1:2], [part], [view, view], 15, 1, np.random.default_rng(9)
    )
    assert ids.tolist() == [0]
    assert votes.tolist() == [2, 0, 0, 0]


def test_bend_witness_requires_room_outside_cover_and_visible_turn():
    # Two identical photocoverage pockets, one straight and one curved.
    h = 128
    y, x = np.mgrid[:h, :h]
    m = np.zeros((h, h), "f")
    m[x <= 27] = 1
    curve = np.hypot(x - 31, y - 84)
    m[(abs(curve - 9) < 1.7) & (x >= 31)] = 0.37
    m[(abs(y - 23) < 2) & (x > 27) & (x < 55)] = 0.37
    view = {
        "matte": m,
        "W": np.eye(4),
        "K": np.diag([100.0, 100.0, 1.0]),
        "depth": np.full((h, h), 1e6),
    }
    t = np.linspace(-np.pi / 2, np.pi / 2, 24)
    p = np.zeros((3, len(t), 3))
    p[0, :, 0] = 25
    p[0, :, 1] = np.linspace(1, 125, len(t))
    p[1, :, 0] = np.linspace(28, 53, len(t))
    p[1, :, 1] = 23
    p[2, :, 0] = 31 + 9 * np.cos(t)
    p[2, :, 1] = 84 + 9 * np.sin(t)
    p[:, :, 2] = 100
    *_, bend = tip_margins(p[:1], p[1:], [view], copies=40, details=True)
    assert bend[0] < 0.02 and bend[1] > 0.4
    view["depth"][:] = 90
    report = tip_margins(p[:1], p[1:], [view], copies=40, details=True)
    assert all(np.count_nonzero(v) == 0 for v in report)


def test_temple_and_rear_curls_are_both_candidates_without_an_axial_cut():
    from gaussian_hair_groom.rod_fringe import curl_tips

    t = np.linspace(-0.55, 0.26, 72)
    p = np.stack(
        [
            np.column_stack((69 * np.cos(t), 110 * np.sin(t), sign * 88 * np.cos(t)))
            for sign in (-1, 1)
        ]
    )
    host = SimpleNamespace(center=np.zeros(3), width=138.0)
    chart = SimpleNamespace(
        sample=lambda q: np.broadcast_to([83.0, 0.3, 21.0, 1.8], q.shape[:-1] + (4,))
    )
    # Put each side in an independent one-region scene, so one result
    # cannot hide a direction-specific candidate rejection in the other.
    for path in p:
        selected, arcs, share = curl_tips(
            host, chart, path[None], np.random.default_rng(15)
        )
        assert selected[0] and share[0] > 0
        np.testing.assert_allclose(arcs[0, 0], path[0])
        assert np.linalg.norm(arcs[0, -1] - path[-1]) > 3


def test_fiber_budget_follows_measured_support_not_unseen_gloss():
    from gaussian_hair_groom.rod_support import compare_siblings

    v = studio()
    p = np.zeros((5, 50, 3), "f")
    p[:, :, 0] = np.array([13, 20, 36, 48, 72])[:, None]
    p[:, :, 1] = np.linspace(12, 78, 50)
    p[:, :, 2] = 100.0
    v["depth"][:, 47:50] = 85
    v["matte"][:, 36] = 0.78
    parts = [{"points": p, "radii": np.full(p.shape[:2], 0.031, "f")}]
    q = compare_siblings(parts, np.array([0, 1]), [v, v])
    assert q[0] > 0 and q[2] > 0 and q[-1] < 0 and q[3] == 0
    # If the view cannot see any strands it cannot assign a cost or credit.
    v["depth"][:] = 85
    assert not compare_siblings(parts, np.arange(len(p)), [v]).any()


def test_blank_outside_cannot_spend_a_singleton_quota():
    v = studio()
    p = np.zeros((3, 55, 3), "f")
    p[:, :, 0] = np.array([14.0, 68.0, 79.0])[:, None]
    p[:, :, 1] = np.linspace(15, 80, 55)
    p[:, :, 2] = 100.0
    part = {"points": p[1:], "wisp": np.ones(2, bool)}
    pick, votes = choose_singles(p[:1], [part], [v, v], 15, 2, np.random.default_rng(3))
    assert not len(pick) and not votes.any()


def test_released_companions_must_retain_their_own_image_witnesses():
    v = studio()
    n, k = 9, 64
    p = np.zeros((n, k, 3), "f")
    p[:, :, 0] = 63.0
    p[:, :, 1] = np.linspace(13, 83, k)
    p[:, :, 2] = 100.0
    # A supported guide alone is insufficient if its final companions
    # lost the photographic contour during transport and separation.
    data = {
        "points": p.copy(),
        "host": np.arange(n),
        "parent": np.zeros(n, int),
        "radii": np.full((n, k), 0.032, "f"),
        "fine": np.zeros(n, bool),
        "wisp": np.zeros(n, bool),
        "halo_votes": np.zeros(n, "i4"),
    }
    guide = p[:1].copy()
    q = guide.copy()
    q[:, :, 0] += 9 * np.linspace(0, 1, k) ** 2
    host = SimpleNamespace(
        center=np.zeros(3), bad=lambda q, r, i: np.zeros(len(i), bool)
    )
    plan = Release(np.array([2]), q, np.array([0.75]), np.array([9.0]), np.array([2]))
    report = release_families(
        data, host, guide, plan, np.random.default_rng(123), curly=True, views=[v, v]
    )
    assert report["outer"] == report["hook"] == 0
    np.testing.assert_array_equal(data["points"], p)


def test_core_pin_is_reversed_only_for_the_released_children():
    # A known transverse displacement would be suppressed by the dense
    # tip envelope. The same qualified source must keep its full width
    # when it is selected for the released family.
    n, k = 9, 64
    guide = np.zeros((1, k, 3), "f")
    u = np.linspace(0, 1, k)
    guide[0, :, 1] = 20 + 65 * u
    host = SimpleNamespace(
        center=np.zeros(3), bad=lambda q, r, i: np.zeros(len(i), bool)
    )
    plan = Release(
        np.array([1]), guide.copy(), np.array([0.67]), np.array([3.0]), np.array([2])
    )

    def trial(free):
        src = {
            "points": np.repeat(guide, n, axis=0),
            "host": np.arange(n),
            "parent": np.zeros(n, int),
            "radii": np.full((n, k), 0.032, "f"),
            "fine": np.zeros(n, bool),
            "wisp": np.zeros(n, bool),
        }
        if free:
            src["_open"] = np.zeros_like(src["points"])
            src["_open"][:, :, 0] = 0.65 * u**3
        release_families(src, host, guide, plan, np.random.default_rng(910), curly=True)
        assert "_open" not in src
        return src

    a, b = trial(True), trial(False)
    out = a["outer"]
    assert out.sum() == 6
    np.testing.assert_array_equal(out, b["outer"])
    np.testing.assert_allclose(
        a["points"][out, -1, 0] - b["points"][out, -1, 0], 0.65, atol=1.0e-6
    )
    np.testing.assert_array_equal(a["points"][~out], b["points"][~out])
    np.testing.assert_array_equal(a["points"][:, 0], b["points"][:, 0])
