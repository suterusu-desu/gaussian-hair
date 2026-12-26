"""Photographic thin paths must remain attached, visible and tangent-continuous."""

from types import SimpleNamespace

import numpy as np

from gaussian_hair_groom.rod_tracks import edge_tracks, lift_profiles


def curl_view():
    y, x = np.mgrid[:128, :128]
    m = np.zeros((128, 128), "f")
    m[:, :62] = 1
    # A solid outgoing centerline with a faint continuing bend.
    arc = np.hypot(x - 64, y - 63)
    m[(abs(arc - 14) < 2) & (x >= 61) & (y < 62)] = 0.9
    m[(abs(arc - 14) < 1.6) & (x >= 73) & (y >= 62)] = 0.18
    # An unrelated disconnected speck and a far outside bar.
    m[5:15, 70:77] = 0.28
    m[15:115, 97:100] = 0.25
    return {
        "matte": m,
        "depth": np.full_like(m, 1.0e6),
        "W": np.eye(4),
        "K": np.diag([100.0, 100.0, 1.0]),
    }


def test_track_joins_opaque_center_and_translucent_exit_only():
    v = curl_view()
    curves = edge_tracks(v, 1.0)
    assert curves
    p, weight = max(curves, key=lambda r: r[1])
    assert 60 <= p[0, 0] < 66 and abs(p[0, 1] - 49) < 2.5 and weight > 5
    assert p[-1, 0] >= 76 and p[-1, 1] > 58
    assert all(q[:, 1].min() > 43 and q[:, 0].max() < 89 for q, _ in curves)
    v["depth"][:, 62:] = 48.0
    assert not edge_tracks(v, 1.0)
    v["matte"][:] = 0
    assert not edge_tracks(v, 1.0)


def test_projected_launch_matches_site_and_terminal_ray():
    view = curl_view()
    t = np.linspace(0.0, 1.0, 72)
    p = np.stack((18 + 47 * t, 47 + 2 * t, np.full(len(t), 100.0)), axis=1)[None]
    chart = SimpleNamespace(sample=lambda q: np.zeros((*q.shape[:2], 4)))
    host = SimpleNamespace(center=np.array([3.0, 51.0, 100.0]))
    lift = lift_profiles(host, chart, p, [view])
    assert lift is not None
    control, confidence, guide, station, reach = lift
    assert len(guide) > 0 and (confidence > 0).all()
    np.testing.assert_allclose(control[:, 0], p[guide, station])
    tangent = p[guide, station] - p[guide, station - 3]
    np.testing.assert_allclose(
        np.cross(tangent, control[:, 1] - control[:, 0]), 0, atol=1.0e-6
    )
    assert np.all((reach >= 8) & (reach <= 22))
    assert np.all(control[:, 3, 0] > 74)
    np.testing.assert_allclose(control[:, :, 2], 100)


def test_line_follows_visible_turn_after_furthest_point_and_stops_at_gap():
    from gaussian_hair_groom.rod_tracks import bend_track

    y, x = np.mgrid[:96, :96]
    d = np.maximum(0, x - 30.0).astype("f")
    # Right-hand side of a C. The tangent at the farthest point is vertical.
    target = (abs(np.hypot(x - 37, y - 43) - 7) < 1.45) & (x >= 37)
    u = np.linspace(-np.pi / 2, 0, 14)
    points = np.c_[37.5 + 7 * np.cos(u), 43.5 + 7 * np.sin(u)]
    trace = bend_track(points, target.astype("f"), d, 1.0)
    assert len(trace) > len(points) and trace[-1, 0] < 42 and trace[-1, 1] > 48
    # No continuation through a blank gap, even when the far side is dark.
    target[44:48] = False
    np.testing.assert_array_equal(
        bend_track(points, target.astype("f"), d, 1.0), points
    )


def test_multiview_proposals_survive_only_if_better_than_existing_continuations():
    from gaussian_hair_groom.rod_halo import match_profiles

    v = curl_view()
    t = np.linspace(0.0, 1.0, 72)
    points = np.stack((18 + 47 * t, 47 + 2 * t, np.full(len(t), 100.0)), axis=1)[None]
    chart = SimpleNamespace(sample=lambda q: np.zeros((*q.shape[:2], 4)))
    host = SimpleNamespace(center=np.array([3.0, 51.0, 100.0]))
    traces = lift_profiles(host, chart, points, [v])
    assert traces is not None
    # A denser forelock fills the space below the projected arc.
    p = np.stack((np.full_like(t, 61), t * 127, np.full_like(t, 100)), axis=1)[None]
    clear = match_profiles(traces, p, [v, v], 72, np.full(1, -np.inf))
    assert len(clear[0]) == 1 and clear[-1][0] == 2
    strong = match_profiles(traces, p, [v, v], 72, np.full(1, np.inf))
    assert not len(strong[0])
    v["depth"][:] = 60
    hidden = match_profiles(traces, p, [v, v], 72, np.full(1, -np.inf))
    assert not len(hidden[0])


def test_one_visible_curl_does_not_use_up_another_disjoint_contour():
    from gaussian_hair_groom.rod_support import Contours

    v = curl_view()
    arc = np.linspace(-np.pi / 2, np.pi / 2, 24)
    p = np.zeros((4, len(arc), 3))
    p[:, :, 2] = 100.0
    p[0, :, 0] = 61.0
    p[0, :, 1] = np.linspace(1.0, 124.0, len(arc))
    p[1:, :, 0] = 64 + 14 * np.cos(arc)
    p[1:, :, 1] = 63 + 14 * np.sin(arc)
    p[3, :, 1] += 45
    c = Contours(p[:1], p[1:], [v, v], 62)
    original = c.priority()
    assert np.all(original > 0)
    c.occupy(0)
    assert c.priority()[1] < original[1] * 0.5
    assert c.priority()[2] > original[2] * 0.95
    # A hidden proposal cannot win or inhibit another proposal.
    v["depth"][:] = 1
    hidden = Contours(p[:1], p[1:], [v, v], 62)
    assert not hidden.priority().any()
