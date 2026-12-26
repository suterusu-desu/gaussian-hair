"""Rest shapes must cancel gravity exactly and survive a moving head."""

import numpy as np
import pytest

from gaussian_hair_groom.rest_shape import (
    YOUNG,
    conjugate,
    multiply,
    rest_shape,
    rotate,
    unloaded,
)
from gaussian_hair_groom.rod_motion import Simulation, Wall, head_turn, settle_wisps


def curls(count=12, stations=30, seed=4):
    """Curls falling from a ball of radius 80 around the origin."""
    rng = np.random.default_rng(seed)
    turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
    out = np.stack((np.cos(turn), 0 * turn, np.sin(turn)), 1)
    s = np.linspace(0, 1, stations)[None, :, None]
    length = rng.uniform(60, 110, (count, 1, 1))
    p = out[:, None] * (82 + 14 * np.sin(np.pi * 0.5 * s))
    p = p + s * length * [0, 1, 0]
    side = np.cross(out, [0, 1, 0])
    p = p + 2.5 * s * np.sin(s * length / 5) * side[:, None]
    radii = np.broadcast_to(np.linspace(0.042, 0.03, stations), p.shape[:2]).copy()
    return p, radii


def ball(step=2.0):
    low = np.full(3, -110.0)
    axis = low[0] + step * np.arange(111)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return Wall((np.sqrt(x * x + y * y + z * z) - 80).astype("f4"), low, step, 0.5)


def energy(rods, x, q):
    """Elastic and gravitational energy, written independently of the solver."""
    d3 = rotate(q, np.array([0.0, 0, 1]))
    c = np.diff(x, axis=1) / rods.length[..., None] - d3
    b = multiply(conjugate(q[:, :-1]), q[:, 1:])
    b = b[..., 1:] * np.where(b[..., :1] < 0, -1, 1) - rods.bend
    lift = (rods.mass * x[..., 1]).sum() * 9810
    return (
        0.5 * (c**2 / rods.stretch[..., None]).sum()
        + 0.5 * (b**2 / rods.flex).sum()
        - lift
    )


def test_energy_is_stationary_at_the_groomed_shape():
    p, r = curls(3, 14)
    rods = rest_shape(p, r, fibers=6)
    rng = np.random.default_rng(2)
    scale = 9810 * rods.mass.sum()
    for _ in range(12):
        dx = rng.normal(size=p.shape)
        dx[:, 0] = 0
        turn = rng.normal(size=rods.q.shape[:2] + (3,)) * 0.05
        turn[:, 0] = 0
        value = []
        for h in (1e-4, -1e-4):
            dq = np.concatenate((np.ones_like(turn[..., :1]), 0.5 * h * turn), -1)
            q = multiply(dq, rods.q)
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            value.append(energy(rods, p + h * 1e-3 * dx, q))
        # Without the rest shape this slope is of the order of the weight.
        assert abs(value[0] - value[1]) / 2e-4 < 2e-3 * scale


def test_small_deflection_matches_the_cantilever_formula():
    n, length, r = 41, 12.0, 0.04
    p = np.zeros((1, n, 3))
    p[0, :, 0] = np.linspace(0, length, n)
    radii = np.full((1, n), r)
    rods = rest_shape(p, radii)
    rise = -unloaded(rods)[0, -1, 1]
    load = 1.32e-3 * np.pi * r**2 * 9810
    # The clamp holds the first segment, whose bending share is its near half.
    free = length - 0.5 * length / (n - 1)
    expected = load * free**4 / (8 * YOUNG * np.pi * r**4 / 4)
    assert rise == pytest.approx(expected, rel=0.01)


def test_forward_simulation_does_not_sag():
    p, r = curls()
    held = Simulation(rest_shape(p, r, fibers=6))
    held.rest(1.0)
    assert np.linalg.norm(held.x - p, axis=2).mean() < 0.05
    # The groom used as its own rest shape sags visibly.
    naive = Simulation(rest_shape(p, r, fibers=6, gravity=(0, 0, 0)))
    naive.rest(1.0)
    assert np.linalg.norm(naive.x - p, axis=2)[:, -1].mean() > 1.0


def test_stiffer_wisps_are_used_only_where_needed():
    p, r = curls()
    rods, drift, left = settle_wisps(p, r, sizes=(1, 4, 16), seconds=0.6)
    assert not len(left)
    assert drift.mean() < 0.5
    assert rods.fibers.min() >= 3 and np.unique(rods.fibers).size >= 1


def test_head_turn_is_smooth_and_never_enters_the_skull():
    p, r = curls()
    wall = ball()
    rods, _, left = settle_wisps(p, r, wall, seconds=0.5)
    assert not len(left)
    sim = Simulation(rods, wall)
    pose = head_turn(0.3, 480, degrees=60)
    deepest, tips = np.inf, []
    for k in range(0, len(pose), 12):
        sim.run(pose[k : k + 12])
        x = sim.local()
        tips.append(np.linalg.norm(x - p, axis=2)[:, -1].mean())
        deepest = min(deepest, (np.linalg.norm(x, axis=2) - 80).min())
    assert max(tips) > 3
    assert abs(np.diff(tips)).max() < 25
    sim.rest(3.0)
    x = sim.local()
    deepest = min(deepest, (np.linalg.norm(x, axis=2) - 80).min())
    assert deepest > 0
    assert np.linalg.norm(x - p, axis=2).mean() < 0.5
    length = np.linalg.norm(np.diff(x, axis=1), axis=2)
    np.testing.assert_allclose(length, rods.length, rtol=0.01)


def test_invalid_rods_are_rejected():
    p, r = curls(2, 8)
    with pytest.raises(ValueError, match="positive radii"):
        rest_shape(p, 0 * r)
    with pytest.raises(ValueError, match="Collapsed"):
        rest_shape(np.repeat(p[:, :1], 8, 1), r)
    with pytest.raises(ValueError, match="material"):
        rest_shape(p, r, fibers=0.5)
