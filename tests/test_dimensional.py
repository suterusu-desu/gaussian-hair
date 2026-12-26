"""Geometry, boundary, turn, guide and XPBD invariants."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from gaussian_hair_groom import finish_fields as finish
from gaussian_hair_groom import macro_guides as macro
from gaussian_hair_groom import precision_refine as precision
from gaussian_hair_groom import root_throat as roots
from gaussian_hair_groom import scalp_uv as uv
from gaussian_hair_groom import xpbd_settle as xp


def paths():
    p = np.zeros((4, 9, 3))
    p[:, :, 0] = np.arange(4)[:, None] * 5
    p[:, :, 1] = np.arange(9)
    return p


def plane():
    return np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [1.0, 1, 0]]), np.array(
        [[0, 1, 2], [1, 3, 2]]
    )


def test_pole_and_darboux():
    n = np.array([[0, -1.0, 0], [0, 1.0, 0], [1, 0, 0]])
    tex = uv.sphere_dir_to_uv(n)
    assert np.allclose(tex[0], [0.5, 0.5]) and np.isfinite(tex).all()
    frame = uv.darboux(n, n)
    assert np.allclose(frame @ frame.transpose(0, 2, 1), np.eye(3))
    assert np.allclose(np.linalg.det(frame), 1)
    with pytest.raises(ValueError):
        uv.sphere_dir_to_uv([0, 0, 0])


def test_persistent_area_and_cap():
    v, t = plane()
    chart = v[:, :2].copy()
    chart[3, 1] = 0.5
    _, density = uv.jacobian(v, t, chart)
    assert np.allclose(density, [1, 2])
    pins = uv.follicles(v, t, chart, [True, True], 5000, np.random.default_rng(5))
    assert 0.47 < pins.face.mean() < 0.53
    assert np.allclose(pins.resolve(v + 4, t), pins.resolve(v, t) + 4)
    assert np.allclose(uv.root_cap(v, t, [0, 1, 1, 1], 2), [0, 0.5, 0.5, 1])


def test_face_catches_convex_interior_not_seen_at_vertices():
    v, t = plane()
    center = np.array([0.25, 0.25, 0])

    def sdf(x):
        return np.linalg.norm(x - center, axis=1) - 0.22

    assert min(sdf(v)) > 0
    lift = uv.scalp_face_lift(v[t], sdf)
    assert 0.22 <= lift[0] < 0.26 and lift[1] == 0


def test_potential_and_swirl():
    v, t = plane()
    basin = roots.FlowBasin(v, t, v[:, 0], drift=(0, 0, 0))
    assert np.allclose(basin.direction(1, [0.2, 0.3, 0.5]), [1, 0, 0])
    assert np.allclose(
        roots.whorl(v[1:], np.array([[0.0, 0, 1]] * 3), v[0], 0)[0], [1, 0, 0]
    )


def test_opposed_seats_and_no_feasible_relocation():
    x = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    n = np.array([[0.0, 0, 1]] * 2)
    d = np.array([[1.0, 0, 0.2], [-1.0, 0, 0.2]])
    targets = x + 10 * d
    assert roots.settle_launches(x, n, d, targets, lambda *args: None)[2].all()
    q, _, bad = roots.settle_launches(x, n, d, targets, lambda i, p: (p, n[i], d[i]))
    assert not bad.any() and np.linalg.norm(q[0] - q[1]) > 1.65


def test_quintic_jets_and_returning_stub():
    a, b, v, w, k, h = 1.0, 4.0, 0.5, 0.25, 2.0, -3.0

    def q(u):
        return roots.quintic(a, b, v, w, k, h, u)

    e = 0.0001
    for t, x, y, z in ((0, a, v, k), (1, b, w, h)):
        assert q(t) == pytest.approx(x)
        assert (q(t + e) - q(t - e)) / (2 * e) == pytest.approx(y, abs=1.0e-6)
        assert (q(t + e) + q(t - e) - 2 * q(t)) / e**2 == pytest.approx(z, abs=1.0e-5)
    path = paths()[0]
    path[1, 1] = -1
    rolled = roots.roll_part_launch(path, [0, 0, 1], [0.0, 1, 0], span_mm=6)
    assert rolled[1, 1] > 0 and rolled[1, 2] > 0
    assert np.allclose(rolled[[0, -1]], path[[0, -1]])


def test_pentadiagonal_and_segment_fillet():
    p = np.random.default_rng(0).normal(size=(9, 3))
    d = np.diff(np.eye(len(p)), n=2, axis=0)
    assert np.allclose(
        precision.elastic(p), np.linalg.solve(np.eye(9) + 0.39 * d.T @ d, p)
    )
    arc = precision.fillet([-2, 0, 0], [0, 0, 0], [0, 2, 0], 1)
    assert np.allclose(np.linalg.norm(arc - [-1, 1, 0], axis=1), 1)
    q = precision.remove_kinks([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    a, b = np.diff(q, axis=0)
    assert (
        a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        >= np.cos(np.deg2rad(58)) - 1.0e-6
    )


def test_sheet_respects_crossing_modes():
    p = paths()[:2]
    p[1, :, 0] = 1
    p = np.concatenate([p, p[:1, :, [1, 0, 2]], p[:1, ::-1]])
    q = precision.sheet_comb(p, cell_mm=20)
    assert q[0, -1, 0] > 0 and q[1, -1, 0] < 1
    assert np.allclose(q[2:], p[2:])
    assert np.array_equal(q[:, :2], p[:, :2])


def test_turn_ball_is_simultaneous_and_freezes_existing_kinks():
    p = paths()
    d = finish.clamp_finish(p, np.random.default_rng(1).normal(size=p.shape) * 100, 1.0)
    v = np.diff(p + d, axis=1)
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    assert (v[:, :-1] * v[:, 1:]).sum(2).min() >= np.cos(np.deg2rad(58))
    p[0, 3, 1] = 1.0
    assert np.all(finish.turn_allowance(p)[0, 1:4] == 0)
    assert np.allclose(
        finish.clump_offset(np.ones(3), np.array([1.0, 0, 0])), [0.35, 1, 1]
    )


def test_ribbon_clump_has_no_slip_and_respects_thickness():
    result = finish.clump_offset(
        [2.0, 3.0, 0.0], [0, 0, 1], tangent=[1, 0, 0], spread=0.5
    )
    assert np.allclose(result, [0, 0.23, 0])


def test_laplacian_preserves_translations_and_inverts():
    p = paths()
    a = finish.laplacian_map(p)
    assert np.allclose((a - a.T).toarray(), 0)
    assert np.allclose(a @ np.ones(a.shape[0]), 1)
    assert np.allclose(spsolve(a.tocsc(), a @ p.reshape(-1, 3)), p.reshape(-1, 3))


def test_macro_lazy_winner_and_contact():
    s = np.array([[1.0, 0.8, 0], [0, 0.8, 1]])
    assert macro.facility(s, 2, lambda i, j: True).tolist() == [1]
    p = paths()
    assert np.allclose(macro.frechet(np.stack([p[0], p[1, ::-1]])), p[0])
    p[1, :, 0] = np.linspace(4, -4, 9)
    graph = macro.ConflictGraph(p, 10)
    assert graph.conflict(0, 1)
    assert not graph.conflict(2, 3)
    p[3] = p[3, ::-1]
    assert macro.ConflictGraph(p, 10).conflict(2, 3)
    result = macro.build(paths(), 20, 2)
    assert len(result.curves) == 2 and np.all(np.diff(result.bind_u, axis=1) > 0)


def test_skew_chord_minimum_and_monotone_binding():
    a, b, c, d = np.array([[0.0, 0, 0], [1, 0, 0], [0.75, -1, 2], [0.75, 3, 2]])[
        :, None
    ]
    assert macro._distance2(a, b, c, d)[0] == pytest.approx(4)
    p = paths()[0]
    u = macro.xpbd_bind_u(p[[0, 4, 3, 8]], p)
    assert u[0] == 0 and u[-1] == 1 and np.all(np.diff(u) > 0)


def test_conformal_rigid_and_partial_gravity():
    p = paths()
    b = np.broadcast_to(np.linspace(0, 1, 9), p.shape[:2])
    pose = p[:, :, [1, 0, 2]]
    q = xp.conformal_skin(p, p, pose, b)
    assert np.allclose(q[:, 0], p[:, 0])
    assert np.allclose(np.diff(q, axis=1), [1.0, 0, 0])
    assert np.allclose(xp.settle(p, cancel=1.0), p)
    posed = xp.settle(pose)
    assert np.allclose(posed[:, :2], pose[:, :2])
    assert np.all(posed[:, -1, 1] > pose[:, -1, 1])
    pairs = xp.reciprocal_pairs(p)
    assert len(np.unique(pairs)) == pairs.size
    assert np.allclose(
        np.linalg.norm(np.diff(xp.restore_lengths(p, posed), axis=1), axis=2), 1
    )


def test_clearance_backtrack_and_fail_closed():
    p = paths()
    q = p.copy()
    q[:, :, 2] = np.arange(9)
    host = SimpleNamespace(bad=lambda p, r, f: p[:, -1, 2] > 3)
    args = host, np.arange(4), np.ones(p.shape[:2])
    out, n = xp.clear_rest(p, q, *args)
    assert not n and 0 < out[0, -1, 2] < 3
    host.bad = lambda p, r, f: np.ones(len(p), bool)
    with pytest.raises(ValueError):
        xp.clear_rest(p, q, *args)


def test_opposite_routes_accept_or_reject_both():
    p = np.zeros((2, 16, 3))
    sign = np.array([-1.0, 1.0])
    p[:, :, 0] = sign[:, None] * (1 - np.arange(16))
    p[:, :, 1] = -5
    orig = p.copy()
    g = {"points": p, "host": np.arange(2), "radii": np.full((2, 16), 0.05)}
    host = SimpleNamespace(
        width=20.0,
        part=np.array([[-1.0, 0], [1.0, 0]]),
        center=np.zeros(3),
        side=lambda q: q[..., 0],
        normals=lambda _: np.tile([0.0, -1, 0], (2, 1)),
        bad=lambda *args: np.array([False, True]),
    )
    assert roots.pair_crossings(host, g)["accepted"] == 0
    assert np.array_equal(p, orig)
    host.bad = lambda *args: np.array([False, False])
    assert roots.pair_crossings(host, g)["accepted"] == 1
    assert np.array_equal(p[:, 0], orig[:, 0])
    assert np.array_equal(p[:, -1], orig[::-1, -1])
