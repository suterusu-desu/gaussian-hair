"""Combed hair lies on the ear, and no dense hair hangs alone in the air."""

from types import SimpleNamespace

import numpy as np

from gaussian_hair_groom.face_frame import (
    SideRelief,
    gather_strays,
    hug_ears,
    match_outline,
)
from gaussian_hair_groom.rod_geometry import turns


def sphere(center, size, n=40):
    a, b = np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n)
    a, b = (x.ravel() for x in np.meshgrid(a, b, indexing="ij"))
    v = np.column_stack((np.sin(a) * np.cos(b), -np.cos(a), np.sin(a) * np.sin(b)))
    m = 2 * n
    i = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    t = np.vstack(
        (np.column_stack((i, i + m, i + 1)), np.column_stack((i + 1, i + m, i + m + 1)))
    )
    return v * size + center, t


def head(ears=True):
    """A round head with an ear on each side at height 20, 14 mm wide."""
    from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh

    parts = [sphere([0, 0, 0], [72, 95, 90])]
    if ears:
        parts += [sphere([s * 68, 20, 5], [18, 26, 13]) for s in (-1, 1)]
    v, t, n = [], [], 0
    for a, b in parts:
        v.append(a)
        t.append(b + n)
        n += len(a)
    v, t = np.vstack(v), np.vstack(t)
    scene = EmbreeScene()
    keep = TriangleMesh(scene, v.astype("f4"), t.astype("i4"))

    def bad(points, radii, faces):
        q = points[:, 6:] / [72, 95, 90]
        return (np.linalg.norm(q, axis=2) < 1).any(1)

    return SimpleNamespace(
        v=v, t=t, scene=scene, keep=keep, center=np.zeros(3), width=150.0, bad=bad
    )


def hairs(corners, n, rng, k=96, spread=(2.0, 0.0, 8.0)):
    """Smooth hairs along a line of corners, side by side."""
    line = np.array(corners, float)
    step = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    s = np.linspace(0, step[-1], k)
    p = np.stack([np.interp(s, step, line[:, c]) for c in range(3)], 1)
    for _ in range(40):
        p[1:-1] = 0.5 * p[1:-1] + 0.25 * (p[2:] + p[:-2])
    return p[None] + rng.uniform(-1, 1, (n, 1, 3)) * spread


def groom_of(points):
    n = len(points)
    return {
        "points": points.astype("f4"),
        "radii": np.full(points.shape[:2], 0.035, "f4"),
        "host": np.zeros(n, int),
        "parent": np.arange(n) // 10,
        **{k: np.zeros(n, bool) for k in ("wisp", "fine", "extended")},
    }


def test_ears_are_found_on_a_head_that_has_them():
    for side in (-1, 1):
        y, z = SideRelief(head(), side).ear()
        assert abs(y - 20) < 6 and abs(z - 5) < 6
        assert SideRelief(head(ears=False), side).ear() is None


def test_locks_come_closer_to_the_ear_and_the_outline_stays():
    rng = np.random.default_rng(2)
    n = 300
    # Layers of hair, 12 mm deep, over the same place.
    path = [[50, -88, -20], [112, 0, -20], [112, 45, -14], [96, 150, 0]]
    front = hairs(path, n, rng, spread=(6, 0, 1))
    # This hair passes over the ear too, but it is the widest from the front.
    path = [[50, -88, 0], [128, 0, 0], [128, 60, 0], [118, 150, 0]]
    outer = hairs(path, n, rng, spread=(0.2, 0, 8))
    p = np.concatenate((front, outer))
    groom, host = groom_of(p), head()
    p = groom["points"].copy()
    assert not host.bad(p, None, None).any()
    moved = hug_ears(groom, host)
    q = groom["points"]
    assert 0.9 * n < moved <= n
    at = abs(p[:n, :, 1] - 20).argmin(1)
    a, b = p[np.arange(n), at, 0], q[np.arange(n), at, 0]
    assert np.median(a - b) > 6 and (b > 86).all()
    # Hair that lay on top still does.
    assert np.corrcoef(a, b)[0, 1] > 0.9
    np.testing.assert_array_equal(q[:, 0], p[:, 0])
    assert turns(q).max() < 14.9 and not host.bad(q, None, None).any()
    np.testing.assert_array_equal(q[n:], p[n:])


def test_hair_stays_on_a_head_without_ears():
    p = hairs(
        [[50, -88, -20], [112, 0, -20], [96, 150, 0]], 50, np.random.default_rng(2)
    )
    groom = groom_of(p)
    assert hug_ears(groom, head(ears=False)) == 0
    np.testing.assert_array_equal(groom["points"], p.astype("f4"))


def test_a_lone_hair_joins_its_neighbors():
    rng = np.random.default_rng(5)
    host = SimpleNamespace(bad=lambda p, r, f: np.zeros(len(p), bool))
    p = hairs([[0, 0, 0], [90, 0, 0], [100, 120, 0]], 600, rng, spread=(1, 1, 6))
    lone = p[7].copy()
    lone += np.linspace(0, 1, 96)[:, None] ** 2 * [0, 0, 60]
    p[7] = lone
    groom = groom_of(p)
    p = groom["points"].copy()
    assert gather_strays(groom, host) == 1
    q = groom["points"]
    others = np.arange(600) != 7
    np.testing.assert_array_equal(q[others], p[others])
    np.testing.assert_array_equal(q[7, 0], p[7, 0])
    gap = np.linalg.norm(q[others] - q[7], axis=2).min(0)
    assert gap.max() < 2 and gap[60:].min() > 0.01
    assert gather_strays(groom, host) == 0


def dome(radius, n=2500, k=64):
    """Thick hairs that cover a round head evenly, `radius` away from its middle."""
    turn = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    a = np.linspace(0.05, 1.6, k)[None]
    r = radius(np.sin(a) * np.cos(turn))
    p = np.stack(
        (r * np.sin(a) * np.cos(turn), -r * np.cos(a), r * np.sin(a) * np.sin(turn)), 2
    )
    groom = groom_of(p)
    groom["radii"][:] = 0.4
    return groom


def portrait(turn, size=200, focal=400.0, far=400.0, edge=80.0):
    """Dark hair with a round outline, seen from the front or behind."""
    c, s = np.cos(turn), np.sin(turn)
    W = np.eye(4)
    W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    W[2, 3] = far
    r = np.hypot(*(np.indices((size, size)) + 0.5 - size / 2))
    return {
        "W": W,
        "K": np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]]),
        "matte": (r < edge).astype("f2"),
        "rgb": np.where(r[..., None] < edge, 40, 205).repeat(3, 2).astype("u1"),
    }


def parted(side=lambda p: np.full(p.shape[:-1], 99.0)):
    """A head nothing touches. Its part is far away unless `side` places it."""
    return SimpleNamespace(
        center=np.zeros(3),
        width=150.0,
        side=side,
        bad=lambda p, r, f: np.zeros(len(p), bool),
    )


def outline_error(groom, edge=80.0):
    p = groom["points"].astype(float)
    # What a camera in front sees at its left and right border and on top.
    side = (p[..., 1] < -25) & (abs(p[..., 2]) < 14)
    r = np.linalg.norm(p[..., :2], axis=2)
    at = np.arctan2(p[..., 0], -p[..., 1])
    bins = np.arange(-1.1, 1.11, 0.2)
    slot = np.digitize(at, bins)
    return np.array(
        [r[side & (slot == b)].max() - edge for b in range(1, len(bins))], float
    )


def test_the_outline_moves_to_the_photographed_one_from_both_sides():
    host = parted()
    # Three millimetres too wide on the right and as much too narrow on the left.
    groom = dome(lambda x: 79.6 + 3 * np.tanh(3 * x))
    was = groom["points"].copy()
    front = [portrait(a) for a in np.radians((-20, -10, 0, 10, 20))]
    before = outline_error(groom)
    found = match_outline(groom, host, front)
    after = outline_error(groom)
    assert abs(before).max() > 2.2 and found["hairs"] > 1000
    assert abs(after).mean() < 0.6 * abs(before).mean()
    # Both sides agree. Hair that also moves next to its fixed root would stall
    # after the first step and stay lopsided.
    lean = [abs(e[:4].mean() - e[-4:].mean()) for e in (before, after)]
    assert lean[0] > 5 and lean[1] < 0.1 * lean[0]
    assert found["gap_mm"][1] < 0.3 * found["gap_mm"][0]
    np.testing.assert_array_equal(groom["points"][:, 0], was[:, 0])
    assert turns(groom["points"]).max() < 14.9
    assert np.linalg.norm(groom["points"] - was, axis=2).max() < 6.1


def test_hair_beside_the_part_stays_down_when_the_outline_is_lifted():
    groom = dome(lambda x: np.full_like(x, 76.0))
    was = groom["points"].astype(float).copy()
    match_outline(groom, parted(lambda p: p[..., 0]), [portrait(0.0)])
    moved = np.linalg.norm(groom["points"] - was, axis=2)
    high = was[..., 1] < -30
    assert moved[high & (abs(was[..., 0]) < 10)].max() < 0.2
    assert moved[high & (abs(was[..., 0]) > 45)].max() > 1


def test_views_from_behind_do_not_move_the_outline():
    host = parted()
    groom = dome(lambda x: np.full_like(x, 76.0))
    was = groom["points"].copy()
    behind = [portrait(np.pi + a) for a in np.radians((-10, 0, 10))]
    found = match_outline(groom, host, behind)
    assert found == {"hairs": 0, "gap_mm": [0.0, 0.0]}
    np.testing.assert_array_equal(groom["points"], was)
