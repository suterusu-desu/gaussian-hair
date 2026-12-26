"""An open part: nothing measured on one side may be rooted on the other."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.part_banks import (
    clear_part,
    cover_bare,
    crossings,
    crown_dip,
    even_banks,
    feather_front,
    hold_banks,
    layer_roots,
    on_outline,
    on_part,
    open_part,
    root_locks,
    strays,
    zigzag,
)


def dome(bend=0.0, apex=None):
    """A patch of scalp at y = -100 with its part along z, flat or arched."""
    x, z = np.meshgrid(np.arange(-40, 41, 4.0), np.arange(-60, 61, 4.0))
    v = np.column_stack((x.ravel(), -100.0 + bend * x.ravel() ** 2, z.ravel()))
    if apex is not None:
        v[:, 1] += 0.004 * (v[:, 2] - apex) ** 2
    n = x.shape[1]
    i = (np.arange(x.shape[0] - 1)[:, None] * n + np.arange(n - 1)).ravel()
    t = np.vstack(
        (np.column_stack((i, i + n, i + 1)), np.column_stack((i + 1, i + n, i + n + 1)))
    )
    from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh

    scene = EmbreeScene()
    keep = TriangleMesh(scene, v.astype("f4"), t.astype("i4"))
    return SimpleNamespace(
        v=v,
        t=t,
        scene=scene,
        keep=keep,
        cell=np.zeros(len(t), int),
        center=np.zeros(3),
        width=150.0,
        part=np.array([[-50.0, 0.0], [50.0, 0.0]]),
        side=lambda p: p[..., 0],
    )


def routes(host, start, count=40, stations=32):
    """Strands that leave `start` mm from the part and fall to the right."""
    s = np.linspace(0, 1, stations)
    p = np.zeros((count, stations, 3))
    p[..., 0] = start + 70 * s
    p[..., 1] = -100 - 30 * s * (1 - s) + 60 * s**2
    p[..., 2] = np.linspace(-40, 40, count)[:, None]
    return {
        "points": p,
        "host": np.zeros(count, int),
        "bary": np.tile([1.0, 0, 0], (count, 1)),
        "extra": np.arange(count),
    }


def test_crossing_routes_are_rooted_where_they_meet_the_part():
    host = dome()
    g = routes(host, -14.0)
    assert (crossings(host, g["points"]) >= 0).all()
    out, changed = open_part(host, g, np.random.default_rng(4))
    p = out["points"]
    assert changed == len(p)
    root = p[:, 0]
    np.testing.assert_allclose(root[:, 1], -100, atol=1e-6)
    assert (root[:, 0] > 0.5).all() and (root[:, 0] < 5.1).all()
    seat = (host.v[host.t[out["host"]]] * out["bary"][..., None]).sum(1)
    np.testing.assert_allclose(seat, root, atol=1e-6)
    # The measured shaft keeps its place and no route passes over the line.
    np.testing.assert_allclose(p[:, -1], g["points"][:, -1])
    assert (host.side(p) > 0).all()
    np.testing.assert_array_equal(out["extra"], g["extra"])
    assert (g["points"][:, 0, 0] == -14).all()


def test_routes_on_their_own_side_are_untouched():
    host = dome()
    g = routes(host, 3.0)
    out, changed = open_part(host, g, np.random.default_rng(4))
    assert changed == 0
    assert out is g


def test_banks_push_drifting_shafts_back_without_moving_roots():
    host = dome()
    p = routes(host, 2.0)["points"]
    arc = np.linspace(0, 1, p.shape[1])
    p[..., 0] -= 9 * np.exp(-(((arc - 0.1) / 0.05) ** 2))
    q = hold_banks(host, p)
    np.testing.assert_array_equal(q[:, 0], p[:, 0])
    np.testing.assert_array_equal(q[..., 2], p[..., 2])
    # On a flat top there is no height to follow.
    np.testing.assert_allclose(q[..., 1], p[..., 1], atol=1e-9)
    assert (q[..., 0] < 0).mean() < 0.3 * (p[..., 0] < 0).mean()
    # The detour fades steadily and the far shaft stays where it was measured.
    push = np.linalg.norm(q - p, axis=2)
    last = push.argmax(1).max() + 3
    assert (np.diff(push[:, last:], axis=1) <= 1e-9).all()
    span = np.linalg.norm(np.diff(p, axis=1), axis=2)[:, last:].sum(1)
    assert (push[:, -1] < 1.2 * push.max(1) * np.exp(-span / 42)).all()


def test_detour_near_the_root_does_not_decide_the_bank():
    host = dome()
    s = np.linspace(0, 1, 80)
    p = np.zeros((12, 80, 3))
    # Rooted on the right, a short swing to the left, then away to the right.
    p[..., 0] = 4 - 9 * np.sin(np.pi * (s / 0.3).clip(0, 1)) + 45 * s**2
    p[..., 1] = -100
    p[..., 2] = np.linspace(-40, -20, 12)[:, None] + 100 * s
    assert p[..., 0].min() < -1
    q = hold_banks(host, p)
    # Only the launch may graze the line, the shaft never returns over it.
    before, after = ((a[:, 12:, 0] < 0).sum() for a in (p, q))
    assert before > 60 and after == 0


def test_shifted_shafts_keep_their_height_over_a_curved_scalp():
    host = dome(bend=1 / 150)
    s = np.linspace(0, 1, 60)
    p = np.zeros((9, 60, 3))
    p[..., 0], p[..., 1] = -6 * np.sin(np.pi * s), -100 - 8 * np.sin(np.pi * s)
    p[..., 0] += 9 * (s - 0.7).clip(0)
    p[..., 1] += p[..., 0] ** 2 / 150
    p[..., 2] = np.linspace(-45, -30, 9)[:, None] + 60 * s
    q = hold_banks(host, p)
    assert abs(q[..., 0] - p[..., 0]).max() > 2
    height = [a[..., 1] - (-100 + a[..., 0] ** 2 / 150) for a in (p, q)]
    np.testing.assert_allclose(height[1], height[0], atol=0.6)


def test_banks_stay_narrow_and_end_before_the_whorl():
    host = dome(apex=20.0)
    s = np.linspace(0, 1, 60)
    p = np.zeros((40, 60, 3))
    # Shafts that run back along the line, the last ones behind the top.
    p[..., 0] = 0.5
    p[..., 2] = np.linspace(-45, 45, 40)[:, None] + 8 * s
    p[..., 1] = -100 + 0.004 * (p[..., 2] - 20) ** 2 - 6 * np.sin(np.pi * s)
    q = hold_banks(host, p)
    push = abs(q - p)[..., 0]
    assert 0.5 < push[p[..., 2] < -20].max() and push.max() < 5
    # Hair behind the part closes over the middle of the head.
    assert push[p[:, 0, 2] > 27].max() < 0.05


def arched(host, notch=0.0, count=4000):
    """Hair over the whole crown, with an optional valley beside the middle."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-60, 60, (count, 30))
    y = -120 + 0.006 * x**2 + rng.uniform(0, 12, x.shape)
    y += notch * np.exp(-((x / 7) ** 2))
    return np.stack((x, y, rng.uniform(-40, 40, x.shape)), 2)


def test_crown_dip_measures_a_valley_and_ignores_a_convex_dome():
    host = dome()
    assert crown_dip(host, arched(host)) < 0.7
    assert 5 < crown_dip(host, arched(host, notch=8.0)) < 9
    # A few flyaways over the valley do not hide it.
    over = arched(host, notch=8.0)
    over[:2, :, 0], over[:2, :, 1] = np.linspace(-9, 9, 30), -124
    assert crown_dip(host, over) > 5


def test_shafts_slide_along_the_part_into_bare_streaks():
    host = dome()
    s = np.linspace(0, 1, 60)
    z = np.r_[np.linspace(-45, -12, 200), np.linspace(-4, 45, 200)]
    p = np.zeros((400, 60, 3))
    p[..., 0], p[..., 2] = 2 + 60 * s, z[:, None]
    p[..., 1] = -104 - 10 * np.sin(np.pi * s)
    q = even_banks(host, p)
    np.testing.assert_array_equal(q[:, 0], p[:, 0])
    np.testing.assert_array_equal(q[..., :2], p[..., :2])
    gap = [np.diff(np.sort(a[:, 25, 2])).max() for a in (p, q)]
    assert gap[0] > 7.9 and gap[1] < 0.75 * gap[0]


def falling(n, rng, x, reach=36):
    """Straight hair that rises from both sides of the line and falls outward."""
    s = np.linspace(0, 1, 60)
    side = np.where(np.arange(n) % 2, 1.0, -1.0)
    p = np.zeros((n, 60, 3))
    p[..., 0] = side[:, None] * (x[:, None] + reach * s)
    p[..., 1] = -100 - rng.uniform(1, 9, (n, 1)) * np.sin(np.pi * s.clip(0, 0.5))
    p[..., 2] = rng.uniform(-45, 45, (n, 1))
    p[:, 0, 1] = -100
    return p


def test_roots_beside_the_part_spread_to_a_natural_density():
    host = dome()
    rng = np.random.default_rng(6)
    p = falling(2400, rng, rng.uniform(0.3, 3, 2400), reach=80)
    q, rows, faces = layer_roots(host, p, rng, copies=5)
    root = q[:, 0]
    assert len(rows) == len(faces) > 1200
    # All roots started within 3 mm of the line, a strip as dense as felt.
    was = 5 * (abs(p[:, 0, 0]) < 6).sum() / (12 * 90)
    now = 5 * (abs(root[:, 0]) < 6).sum() / (12 * 90)
    assert was > 11 and now < 0.5 * was
    # They stay on their side and on the skin, and the shafts do not move.
    assert (root[:, 0] * p[:, -1, 0] > 0).all()
    np.testing.assert_allclose(root[:, 1], -100, atol=1e-4)
    np.testing.assert_allclose(q[:, -1], p[:, -1], atol=1e-6)
    # The highest shafts are the ones that grow beside the line.
    high = p[..., 1].min(1)
    near = abs(root[:, 0]) < 4
    assert high[near].mean() < high[~near].mean() - 1


def test_roots_beside_the_part_leave_in_separate_raised_locks():
    host = dome()
    host.bad = lambda points, radii, faces: np.zeros(len(points), bool)
    host.normals = lambda f: np.tile([0.0, -1, 0], (len(f), 1))
    rng = np.random.default_rng(6)
    n = 24000
    p = falling(n, rng, rng.uniform(0.3, 13, n)).astype("f4")
    none = np.zeros(n, bool)
    groom = {
        "points": p.copy(),
        "radii": np.full(p.shape[:2], 0.04, "f4"),
        "host": np.zeros(n, int),
        **{c: none for c in ("wisp", "fine", "extended")},
    }
    moved = root_locks(host, groom, np.random.default_rng(2))
    q = groom["points"]
    assert moved > 0.6 * n
    np.testing.assert_array_equal(q[:, 0], p[:, 0])
    # The change fades out along the shaft.
    far = np.linalg.norm(q - p, axis=2)
    assert far[:, -1].max() < 0.5 * far.max()
    # Side by side, thick and thin places alternate where there was an even sheet.
    one = q[:, -1, 0] > 0
    spread = [np.histogram(a[one, 22, 2], np.arange(-40, 40, 0.8))[0] for a in (p, q)]
    uneven = [c.std() / c.mean() for c in spread]
    assert uneven[1] > 2 * uneven[0]
    assert np.percentile((p - q)[:, 22, 1], 90) > 0.5


def test_seam_wander_is_narrow_and_alternates():
    host = dome()
    z = np.linspace(-50, 50, 400)
    x = zigzag(host, z, np.random.default_rng(8))
    assert 0.4 < abs(x).max() <= 0.75
    assert (np.diff(np.sign(x)) != 0).sum() > 8
    assert abs(np.diff(x) / np.diff(z)).max() < 0.4


def test_front_of_the_part_is_feathered_with_short_hairs():
    host = dome(bend=0.004)
    rng = np.random.default_rng(6)
    n, k = 9000, 48
    x, z = rng.uniform(-30, 30, n), rng.uniform(-49, 20, n)
    p = np.zeros((n, k, 3), "f")
    u = np.linspace(0, 1, k)
    p[..., 0] = x[:, None] + np.sign(x)[:, None] * 60 * u
    p[..., 1] = -100 + 0.004 * x[:, None] ** 2 - 3 * np.sin(np.pi * u) + 30 * u**2
    p[..., 2] = z[:, None]
    from gaussian_hair_groom.part_banks import seat

    ok, face, bary, root = seat(host, x, z)
    assert ok.all()
    p[:, 0] = root
    host.normals = lambda f: np.tile([0.0, -1, 0], (len(f), 1))
    host.bad = lambda p, r, f: np.zeros(len(p), bool)
    groom = {
        "points": p.copy(),
        "radii": np.full((n, k), 0.035, "f"),
        "host": face,
        "bary": bary,
        **{c: np.zeros(n, bool) for c in ("wisp", "fine", "extended")},
        "outer": np.ones(n, bool),
    }
    made = feather_front(host, groom, rng)
    new = groom["fine"]
    np.testing.assert_array_equal(groom["outer"], ~new)
    assert made == new.sum() > 90
    q = groom["points"][new]
    size = np.linalg.norm(np.diff(q, axis=1), axis=2).sum(1)
    assert 4 < size.min() and size.max() < 34 and np.std(size) > 2.5
    np.testing.assert_allclose(q[:, 0], p[new, 0])
    # They start in the first rows, reach forward and stay close to the skin.
    assert np.percentile(q[:, 0, 2], 95) < -42
    assert np.median(q[:, :, 2].min(1) - q[:, 0, 2]) < -4
    skin = -100 + 0.004 * q[..., 0] ** 2
    over = (abs(q[..., 0]) < 38) & (q[..., 2] > -58)
    assert (skin - q[..., 1])[over].max() < 3
    assert (groom["radii"][new, -1] < 0.01).all()
    np.testing.assert_array_equal(groom["points"][~new], p[~new])


@pytest.mark.parametrize("way", (1, -1))
def test_routes_that_run_along_the_part_start_where_they_leave_it(way):
    host = dome()
    g = routes(host, 2.0)
    s = np.linspace(0, 1, g["points"].shape[1])
    aside = g["points"].copy()
    # Half of the routes follow the line backward before they fall.
    g["points"][::2, :, 0] = 3 + 22 * s**2
    g["points"][::2, :, 1] = -100 - 14 * s * (1 - s) + 50 * s**4
    g["points"][::2, :, 2] = way * (np.linspace(-40, 20, 20)[:, None] + 110 * s)
    was = g["points"].copy()
    assert (strays(host, was, way)[::2] >= 0).all()
    assert (strays(host, was, way)[1::2] < 0).all()
    assert (strays(host, was, -way) < 0).all()
    out, count = open_part(host, g, np.random.default_rng(2))
    assert count == 20
    np.testing.assert_array_equal(out["points"][1::2], aside[1::2])
    q = out["points"][::2]
    z = way * q[:, 0, 2]
    assert z.min() > 26 and z.max() < 47
    np.testing.assert_allclose(q[:, 0, 1], -100, atol=1e-4)
    # The visible lower half stays where it was measured.
    np.testing.assert_allclose(q[:, -1], was[::2, -1], atol=1e-6)


def with_a_hole():
    """A head whose hair opens a hole beside the part, and its groom."""
    host = dome(1 / 150)
    rng = np.random.default_rng(21)
    n = 26000
    root = np.c_[rng.uniform(0.5, 3, n), np.zeros(n), rng.uniform(-60, 58, n)]
    # A hole 6 mm wide opens 8 mm from the line and stays open.
    s = np.linspace(0, 1, 40)
    p = np.repeat(root[:, None], 40, 1)
    p[..., 0] += 60 * s
    gap = p[..., 2] - 2
    push = np.sign(gap) * (3 - abs(gap)).clip(0) * np.clip((p[..., 0] - 5) / 6, 0, 1)
    p[..., 2] += push
    p[..., 1] = -100 + p[..., 0] ** 2 / 150 - 5 * np.sin(np.pi * s) - 0.1
    p[:, 0, 1] = -100 + p[:, 0, 0] ** 2 / 150
    p[::2, :, 0] *= -1
    host.normals = lambda face: np.tile([0.0, -1.0, 0.0], (len(face), 1))
    host.bad = lambda q, r, face: (
        q[:, 1:, 1] > -100 + q[:, 1:, 0] ** 2 / 150 + 0.2
    ).any(1)
    groom = {
        "points": p.astype("f4"),
        "radii": np.full((n, 40), 0.045, "f4"),
        "host": np.zeros(n, int),
        **{k: np.zeros(n, bool) for k in ("wisp", "fine", "extended")},
    }
    return host, groom


def test_thin_places_beside_the_part_are_covered_from_every_side():
    host, groom = with_a_hole()
    before, n = groom["points"].copy(), len(groom["points"])
    stats = cover_bare(host, groom, np.random.default_rng(2))
    q = groom["points"]
    np.testing.assert_array_equal(q[:, 0], before[:, 0])
    assert stats["thin_mm2"][0] > 60
    assert stats["thin_mm2"][1] < 0.6 * stats["thin_mm2"][0]
    moved = np.linalg.norm(q - before, axis=2).max(1)
    assert 20 < (moved > 0.1).sum() < 0.2 * n and moved.max() < 10
    assert not host.bad(q, groom["radii"], groom["host"]).any()


def test_hair_from_dense_places_becomes_second_hair_beside_a_hole():
    host, groom = with_a_hole()
    before, n = groom["points"].copy(), len(groom["points"])
    given = np.arange(40)
    groom["absorbers"] = np.broadcast_to(np.eye(2, 3), (n, 2, 3))
    stats = cover_bare(
        host, groom, np.random.default_rng(2), lend=1500, before=given, rounds=6
    )
    q = groom["points"]
    assert len(q) == n and 40 < stats["hairs"] <= 1500
    assert stats["thin_mm2"][1] < 0.6 * stats["thin_mm2"][0]
    changed = np.flatnonzero((q != before).any((1, 2)))
    # Only lent hairs change, those named first are used first. The outline stays.
    outer = on_outline(host, before.astype(float))
    assert len(changed) <= stats["hairs"] and 0 < outer.sum() < n
    assert np.isin(given[~outer[given]], changed).all() and not outer[changed].any()
    # Each one leaves from a follicle that already had a hair.
    old = {tuple(r) for r in before[:, 0]}
    assert all(tuple(r) in old for r in q[changed, 0])
    assert not host.bad(q, groom["radii"], groom["host"]).any()
    # Hair beside the hole is needed there and stays.
    beside = (abs(before[..., 0]) > 8) & (abs(before[..., 0]) < 14)
    beside &= abs(before[..., 2] - 2) < 4.5
    free = np.setdiff1d(changed, given)
    assert len(free) > 100 and not beside[free].any()
    # The part keeps its width.
    assert not on_part(host, q[changed]).any()


def test_shafts_leave_the_line_of_the_part_and_keep_their_roots():
    host = dome()
    rng = np.random.default_rng(4)
    p = falling(3000, rng, rng.uniform(0.2, 2, 3000))
    # Every fifth hair wanders over the line before it falls to its side.
    side = np.where(np.arange(0, 3000, 5) % 2, 1.0, -1.0)[:, None]
    over = np.sin(np.pi * np.linspace(0, 1, 60).clip(0, 0.4) / 0.4)
    p[::5, :, 0] -= 7 * side * over
    host.bad = lambda q, r, face: np.zeros(len(q), bool)
    groom = {
        "points": p.astype("f4"),
        "radii": np.full((3000, 60), 0.04, "f4"),
        "host": np.zeros(3000, int),
        **{k: np.zeros(3000, bool) for k in ("wisp", "fine", "extended")},
    }

    def lying(points):
        inner = points[:, 4:30]
        return (abs(inner[..., 0]) < 0.6).any(1).sum()

    before = groom["points"].copy()
    moved, left = clear_part(host, groom)
    q = groom["points"]
    np.testing.assert_array_equal(q[:, 0], before[:, 0])
    assert moved > 100 and lying(q) < 0.35 * lying(before)
    # The rows named as left do lie beside the line.
    assert len(left) and abs(q[left][..., 0]).min(1).max() < 2.5
