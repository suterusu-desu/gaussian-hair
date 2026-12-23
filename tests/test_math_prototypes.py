"""Algebraic and failure controls for the isolated CPU experiments."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.flux import (
    crossing,
    fair_delta,
    hermite,
    lift_axis,
    quota,
    redistribute,
    shell_flux,
    stagger,
    transport,
)


def test_network_matches_exhaustive_elastic_minimum():
    a, b = np.array([2, 3]), np.array([4, 1])
    lo = np.array([[0, 1], [1, 0]])
    hi = np.array([[1, 3], [2, 2]])
    cost = np.array([[0.15, 0.0], [0.0, 0.4]])
    for cap in (np.array([2, 3]), np.array([4, 4])):

        def value(q):
            return (
                (cost * q).sum()
                + np.abs(q.sum(1) - a).sum()
                + 2 * np.abs(q.sum(0) - b).sum()
            )

        plans = []
        for entries in product(
            *(range(x, y + 1) for x, y in zip(lo.ravel(), hi.ravel(), strict=True))
        ):
            q = np.array(entries).reshape(2, 2)
            if q.sum() == 5 and (q.sum(1) <= cap).all():
                plans.append(value(q))
        plan = transport(a, b, lo, hi, cost, stock_limit=cap)
        assert plan.dtype.kind == "i"
        assert value(plan) == pytest.approx(min(plans))
        # An unserved sector must leave a deficit rather than create paths.
        assert plan.sum() == 5 and plan[:, 0].sum() < b[0]


def test_network_rejects_silent_mass_changes():
    z = np.zeros((2, 2))
    with pytest.raises(ValueError):
        transport([1, 2], [2, 2], z, z + 2, z)
    with pytest.raises(ValueError):
        transport([1, 2], [2, 1], z, z + 0.7, z)
    np.testing.assert_array_equal(quota([0.21, 0.44, 0.35], 13), [3, 6, 4])


def test_one_crossing_and_short_hair_noop():
    p = np.zeros((2, 5, 3))
    p[0, :, 1] = [-1, 1, 2, -1, 1]
    p[0, :, 0] = np.arange(5)
    p[1, :, 1] = -2
    rows, q = crossing(p, 0)
    np.testing.assert_array_equal(rows, [0])
    np.testing.assert_allclose(q, [[0.5, 0, 0]])
    g = {"points": p.copy()}
    host = SimpleNamespace(height=20.0, center=np.zeros(3), width=50.0)
    f = {"x": np.array([[0, 20.0, 0]]), "direction": np.array([[0.0, 1, 0]])}
    assert (
        redistribute(host, g, f, np.random.default_rng(3))["status"]
        == "no transverse support"
    )
    np.testing.assert_array_equal(p, g["points"])


def test_flux_sign_and_duplicate_invariance():
    q = np.array([[-1.0, 0, -1], [1, 0, 1]])
    d = np.array([[0.0, 1, 0], [0.8, 0.6, 0]])

    def count(x, t):
        return shell_flux({"x": x, "direction": t}, np.zeros(3), 0.0, 0.25)

    np.testing.assert_allclose(count(q, d), [1.0, 0.0, 0.0, 0.6])
    np.testing.assert_allclose(
        count(q, d), count(q[[0, 0, 1]], d[[0, 0, 1]] * np.array([[-1], [1], [-1]]))
    )


def test_discrete_bending_stationarity_and_affine_nullspace():
    raw = np.random.default_rng(20).normal(size=(4, 24, 3))
    sol = fair_delta(raw, 2.1)
    D = np.diff(np.eye(24), n=2, axis=0)
    np.testing.assert_allclose((np.eye(24) + 2.1**4 * D.T @ D) @ sol, raw, atol=2.0e-11)
    line = np.arange(24.0)[None, :, None] * np.array([1.0, -2, 3])
    np.testing.assert_allclose(fair_delta(line, 2.1), line, atol=2.0e-11)


def test_clamped_arch_and_minimum_bending():
    start, end, da, db = np.random.default_rng(2).normal(size=(4, 3))
    t = np.linspace(0, 1, 10001)[:, None]
    curve = hermite(start, end, da, db, t)
    np.testing.assert_allclose(curve[[0, -1]], [start, end])
    np.testing.assert_allclose(
        np.gradient(curve, 1.0e-4, axis=0, edge_order=2)[[0, -1]], [da, db], atol=2.0e-6
    )
    bump = t**2 * (1 - t) ** 2
    energy = lambda c: np.sum(np.diff(c, n=2, axis=0) ** 2)
    for scale in (-4, 4):
        assert energy(curve + scale * bump) > energy(curve)


def test_gap_centers_are_separated_and_maximal_on_input():
    points = np.array([4, 0, 1, 2, 9, 9, 3, 8, 4.5, 4.1, 22.0])
    indices = stagger(points, 2.0)
    assert np.diff(points[indices]).min() >= 2.0
    assert abs(points[:, None] - points[indices]).min(1).max() < 2.0
    assert len(stagger(np.empty(0), 1.0)) == 0


def test_bank_tensor_ignores_sign_flips():
    root = np.array([[2.0, -10, 0]])
    h = SimpleNamespace(width=100, center=np.zeros(3), side=lambda a: a[:, 0])
    f = {
        "x": np.tile([6.0, -10, 0], (16, 1)),
        "direction": np.tile([0.8, 0.0, 0.6], (16, 1)),
        "confidence": np.ones(16),
    }

    def solve():
        return lift_axis(
            h, f, root, np.array([[0.0, -1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]])
        )

    out = solve()
    f["direction"][::2] *= -1
    assert out[0, 2] > 0.2
    np.testing.assert_allclose(out, solve())


def test_hard_cap_below_area_quota():
    old = np.array([[1], [1]])
    x = transport(
        np.array([2, 0]),
        np.array([2]),
        np.zeros_like(old),
        old * 2,
        np.zeros_like(old),
        stock_limit=np.array([1, 2]),
    )
    assert np.array_equal(x, old)
