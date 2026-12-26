"""Loose hair is placed where the photographs show dark strands outside the matte."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.airy_layer import (
    CRESCENT,
    FLYAWAY,
    SWEEP,
    add_airy_layer,
    bends,
    crescents,
    dark_strands,
    flyaways,
    hair_surface,
    lend,
    restore_airy,
    save_airy,
    sweeps,
)
from gaussian_hair_groom.face_frame import sharp_turn, stagger_turns
from gaussian_hair_groom.rod_geometry import turns

SIZE, FOCAL, FAR = 256, 420.0, 520.0


def camera(angle):
    """Look at the origin from the front, turned about the vertical axis."""
    c, s = np.cos(angle), np.sin(angle)
    W = np.eye(4, dtype="f4")
    W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    W[2, 3] = FAR
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]], "f4")
    return W, K


def photograph(angle, tufts=(), solid=62.0):
    """A dark ball of hair, thin dark arcs around it and a plain backdrop."""
    import cv2

    W, K = camera(angle)
    y, x = np.indices((SIZE, SIZE)) + 0.5 - SIZE / 2
    r = np.hypot(x, y) * FAR / FOCAL
    rgb = np.full((SIZE, SIZE, 3), 205, "u1")
    rgb[r < solid] = 22
    for radius in tufts:
        cv2.circle(
            rgb,
            (SIZE // 2,) * 2,
            round(radius * FOCAL / FAR),
            (90, 90, 90),
            1,
            cv2.LINE_AA,
        )
    depth = np.where(r < 45, FAR, 1e6).astype("f4")
    return {
        "W": W,
        "K": K,
        "rgb": rgb,
        "matte": (r < solid).astype("f2"),
        "depth": depth,
    }


def ball(n=6000, k=48, radius=60.0, rng=None):
    """Locks of fifteen hairs that fall from the top over a round head."""
    rng = rng or np.random.default_rng(1)
    lock = np.repeat(np.arange(n // 15), 15)
    turn = rng.uniform(0, 2 * np.pi, n // 15)[lock] + rng.normal(0, 0.02, n)
    a = np.linspace(0.15, 2.0, k)[None] + rng.normal(0, 0.01, (n, 1))
    r = radius - rng.uniform(0, 3, (n, 1)) * np.linspace(0, 1, k)
    p = np.stack(
        (
            r * np.sin(a) * np.cos(turn)[:, None],
            -r * np.cos(a),
            r * np.sin(a) * np.sin(turn)[:, None],
        ),
        2,
    )
    none = np.zeros(n, bool)
    return {
        "points": p.astype("f4"),
        "radii": np.full((n, k), 0.035, "f4"),
        "host": np.zeros(n, int),
        "parent": lock,
        "pigment_mm": np.zeros(n, "f4"),
        **{c: none.copy() for c in ("wisp", "fine", "extended")},
    }


def skull(radius=50.0):
    def bad(points, radii, faces):
        return (np.linalg.norm(points[:, 3:], axis=2) < radius).any(1)

    # Two triangles of bare skin, a face at the front of the ball.
    face = np.array([[-20, 0, -45], [20, 0, -45], [-20, 30, -40], [20, 30, -40]], float)
    return SimpleNamespace(
        center=np.zeros(3),
        bad=bad,
        width=120.0,
        v=face,
        t=np.array([[0, 1, 2], [1, 3, 2]]),
        cell=np.full(2, -1),
    )


def views(**kw):
    return [photograph(a, **kw) for a in np.linspace(0, np.pi, 6, endpoint=False)]


def test_a_faint_strand_counts_although_the_backdrop_shades():
    clean, strand = photograph(0.0), photograph(0.0, tufts=(78,))
    ramp = np.linspace(-12, 12, SIZE)[None, :, None]
    for v in (clean, strand):
        v["rgb"] = (v["rgb"] + ramp).clip(0, 255).astype("u1")
    ring = np.hypot(*(np.indices((SIZE // 4,) * 2) * 4 + 2 - SIZE / 2)) * FAR / FOCAL
    near = abs(ring - 78) < 3
    a, b = (dark_strands(v, np.zeros(3))[0] for v in (clean, strand))
    assert b[near].mean() > 0.05
    assert b[near].mean() > 4 * a[near].mean() + 0.02


@pytest.mark.parametrize("curly", (True, False))
def test_crescents_close_to_one_smooth_point(curly):
    rng = np.random.default_rng(4)
    p = ball(rng=rng)["points"].reshape(400, 15, 48, 3).astype(float)
    sets = np.arange(6000).reshape(400, 15)
    path, rows = crescents(p, sets, np.full(400, 45.0), np.zeros(3), rng, curly=curly)
    np.testing.assert_array_equal(rows, sets.ravel())
    q = path.reshape(400, 15, 48, 3)
    np.testing.assert_allclose(q[:, :, 0], p[:, :, 0], atol=1e-4)
    # Pointed, unlike the splayed end of a brush: hairs of different length end
    # on the longest one.
    size = np.linalg.norm(np.diff(q, axis=2), axis=3).sum(2)
    lead = q[np.arange(400), size.argmax(1)]
    off = [
        np.linalg.norm(q[:, :, i, None] - lead[:, None], axis=3).min(2).mean(1)
        for i in (-14, -1)
    ]
    assert np.median(off[1]) < 0.75 and np.median(off[1]) < 0.85 * np.median(off[0])
    assert np.median(size.std(1)) > 1
    assert np.percentile(turns(path).max(1), 90) < 25


def test_curl_turns_are_open_arcs():
    u, bend, size = bends(4000, np.random.default_rng(2), True)
    total = np.degrees(abs(np.trapezoid(bend, u * size[:, None], axis=1)))
    assert np.percentile(total, 99) < 250
    assert 18 < size.min() and size.max() < 60


def test_flyaways_rise_in_a_long_even_arc():
    rng = np.random.default_rng(4)
    p = ball(rng=rng)["points"].astype(float)
    q = flyaways(p, np.full(len(p), 25.0), np.zeros(3), rng, np.zeros(len(p)))
    np.testing.assert_allclose(q[:, 0], p[:, 0], atol=1e-4)
    top = np.linalg.norm(q, axis=2).max(1) - 60
    assert 5 < np.median(top) < 16 and np.percentile(top, 99) < 26
    # No folded hair: the turn between neighboring stations stays small.
    assert np.percentile(turns(q).max(1), 95) < 14


def test_surface_is_measured_by_direction():
    p = ball()["points"].astype(float)
    r, high = hair_surface(p, np.zeros(3))(p[:50])
    assert abs(high - 60).max() < 3 and (r <= high + 3).all()


def test_loose_hair_follows_the_photograph_and_keeps_the_count():
    groom = ball()
    was = {k: v.copy() for k, v in groom.items()}
    # Only this photograph set shows strands far outside the solid hair.
    seen = views(tufts=(68, 74, 80))
    stats = add_airy_layer(groom, skull(), seen, np.random.default_rng(3), curly=True)
    kind = groom["airy"]
    assert len(groom["points"]) == len(was["points"])
    assert stats["crescents"] >= round(60 * 6000 / 94000)
    assert stats["flyaways"] == (kind == FLYAWAY).sum() > 90
    assert stats["crescent_fibers"] == (kind == CRESCENT).sum()
    assert stats["missing_after"] < stats["missing_before"]
    np.testing.assert_array_equal(groom["points"][kind == 0], was["points"][kind == 0])
    np.testing.assert_array_equal(groom["points"][:, 0], was["points"][:, 0])
    single = groom["radii"][kind == FLYAWAY, 0]
    assert 0.0159 < single.min() and single.max() < 0.0221
    curl = groom["points"][kind == CRESCENT]
    out = np.linalg.norm(curl, axis=2).max(1) - 60
    assert out.min() > 3 and out.max() < 21
    # Its color must not move toward the tip color because the hair is shorter.
    assert (groom["pigment_mm"][kind > 0] > 80).all()
    # Nothing outside the hair in the photographs, so only the least amount.
    other = ball()
    bare = views(solid=56.0)
    few = add_airy_layer(other, skull(), bare, np.random.default_rng(3), curly=True)
    assert few["flyaways"] < 0.9 * stats["flyaways"]


def test_stored_loose_hair_returns_to_every_smaller_groom(tmp_path):
    groom = ball()
    base = {k: v.copy() for k, v in groom.items()}
    add_airy_layer(
        groom, skull(), views(tufts=(74,)), np.random.default_rng(3), curly=False
    )
    save_airy(tmp_path / "airy.npz", groom)
    for n in (6000, 2500):
        part = {k: v[:n].copy() for k, v in base.items()}
        restore_airy(tmp_path / "airy.npz", part)
        for k in ("points", "radii", "airy", "pigment_mm"):
            np.testing.assert_array_equal(part[k], groom[k][:n])


def test_small_grooms_are_left_alone():
    groom = ball(600)
    was = groom["points"].copy()
    stats = add_airy_layer(
        groom, skull(), views(), np.random.default_rng(3), curly=True
    )
    assert stats == {"crescents": 0, "flyaways": 0}
    np.testing.assert_array_equal(groom["points"], was)
    assert not groom["airy"].any()


def fold(n=400, k=96, corner=120.0, leg=170.0):
    """Hair combed along x that drops down a line at x = `corner`, 5 mm deep."""
    rng = np.random.default_rng(8)
    z = rng.uniform(-6, 6, n)
    line = np.array([[0, 0, 0], [corner - 6, 0, 0], [corner, 6, 0], [corner, leg, 0]])
    step = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    s = np.linspace(0, step[-1], k)
    p = np.stack([np.interp(s, step, line[:, c]) for c in range(3)], 1)
    for _ in range(25):
        p[1:-1] = 0.5 * p[1:-1] + 0.25 * (p[2:] + p[:-2])
    p = np.repeat(p[None], n, 0)
    p[..., 2] += z[:, None]
    return p


def cheek():
    """Bare skin below the combed hair, in front of the place where it drops."""
    v = np.array([[60, 15, -30], [115, 15, -30], [60, 15, 30], [115, 15, 30]], float)
    return SimpleNamespace(
        v=v,
        t=np.array([[0, 1, 2], [1, 3, 2]]),
        cell=np.full(2, -1),
        center=np.array([60.0, 0.0, 0.0]),
        width=150.0,
        bad=lambda p, r, f: np.zeros(len(p), bool),
    )


def test_the_drop_behind_the_ear_is_found():
    p = fold(20)
    arc = np.c_[np.zeros(20), np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1)]
    at, angle, along = sharp_turn(p, arc, np.ones(p.shape[:2], bool))
    assert (angle > 50).all()
    np.testing.assert_allclose(p[np.arange(20), at, 0], 112, atol=8)
    assert (along[:, 0] > 0.9).all()
    assert (sharp_turn(p, arc, arc < 60)[1] < 10).all()


def test_locks_turn_at_different_places_beside_the_face():
    n = 400
    outer = fold(200, corner=150.0)
    p = np.concatenate((fold(n), outer)).astype("f4")
    groom = {
        "points": p.copy(),
        "radii": np.full(p.shape[:2], 0.035, "f4"),
        "host": np.zeros(len(p), int),
        "parent": np.arange(len(p)) // 10,
        **{k: np.zeros(len(p), bool) for k in ("wisp", "fine", "extended")},
    }
    moved = stagger_turns(groom, cheek(), np.random.default_rng(3))
    # The outline seen from the front stays.
    np.testing.assert_array_equal(groom["points"][n:], p[n:])
    p, q = p[:n], groom["points"][:n]

    def corner(a):
        return np.where(a[..., 1] < 12, a[..., 0], 0).max(1)

    edge = corner(q)
    assert 0.4 * n < moved < 0.85 * n
    # Some locks keep the old turn, others turn well before it.
    assert (edge > corner(p) - 0.1).mean() > 0.2
    lock = edge.reshape(-1, 10)
    assert np.ptp(lock.mean(1)) > 5 and lock.std(1).mean() < 0.5 * lock.mean(1).std()
    np.testing.assert_array_equal(q[:, 0], p[:, 0])
    np.testing.assert_allclose(q[:, -1], p[:, -1], atol=0.5)
    assert turns(q).max() < 14.9


def test_hair_away_from_the_face_keeps_its_turn():
    p = fold(50).astype("f4")
    host = cheek()
    host.v = host.v + [0, 0, 400]
    groom = {
        "points": p.copy(),
        "parent": np.arange(50),
        **{k: np.zeros(50, bool) for k in ("wisp", "fine", "extended")},
    }
    assert stagger_turns(groom, host, np.random.default_rng(3)) == 0
    np.testing.assert_array_equal(groom["points"], p)


def test_sweeps_run_past_the_turn_or_return_to_their_lock():
    n, m = 200, 4
    p = np.repeat(fold(n)[:, None], m, 1)
    start = np.full(n, 85.0)
    q = sweeps(
        p, start, np.full(n, 108.0), np.array([60.0, 60, 0]), np.random.default_rng(5)
    )
    q = q.reshape(n, m, -1, 3)
    np.testing.assert_allclose(q[:, :, 0], p[:, :, 0], atol=1e-4)
    lock = p[:, 0][:, None]
    away = np.linalg.norm(q[:, 0, :, None] - lock, axis=-1).min(2)
    assert (away.max(1) > 3.5).mean() > 0.9
    # Many end back on their lock, the others end free of it.
    assert 0.4 < (away[:, -1] < 3).mean() < 0.9
    assert (away[:, -1] > 5).mean() > 0.1
    # One wisp stays one wisp.
    assert np.median(np.linalg.norm(q[:, 1:, -1] - q[:, :1, -1], axis=2)) < 18


def test_wisps_over_bare_skin_count_and_hair_behind_the_head_does_not():
    views_ = views()
    center = np.zeros(3)
    for v in views_:
        v["matte"][150:] = 0
        v["rgb"][150:] = np.where(v["depth"][150:, :, None] < 1e5, 170, 205)
        line = slice(155, 156), slice(112, 144)
        v["rgb"][line] = 60
    plain, share, _ = dark_strands(views_[0], center)
    face, more, _ = dark_strands(views_[0], center, face=True)
    row, column = 155 // 4, slice(116 // 4, 140 // 4)
    assert plain[row, column].max() < 0.01 and share[row, column].max() < 0.01
    assert face[row, column].min() > 0.05 and more[row, column].min() > 0.9
    # A strand behind the head darkens nothing.
    from gaussian_hair_groom.airy_layer import cast_shadow

    v = views_[0]
    s = np.linspace(-10, 10, 24)
    strand = np.stack([s, np.full(24, 40.0), np.zeros(24)], 1)[None]
    block = np.full(more.shape, FAR, "f4")
    for depth, seen in ((-20.0, True), (20.0, False)):
        world = (strand + [0, 0, depth]) @ v["W"][:3, :3]
        amount = cast_shadow(world, np.full((1, 24), 0.05), v, more, block)[2]
        assert bool(amount.sum() > 0) == seen


def test_a_wisp_at_the_outline_is_made_from_a_hidden_hair():
    k, y = 64, np.linspace(-90, 120, 64)
    rng = np.random.default_rng(4)
    p = np.zeros((400, k, 3))
    p[..., 1] = y
    # Twenty hairs hang outside, the others under them from neighboring roots.
    out = np.where(np.arange(400) < 20, 40.0, 15.0)[:, None]
    s = np.linspace(0, 3, k).clip(0, 1)
    p[..., 0] = 60 + out * s * s * (3 - 2 * s)
    p[..., 2] = rng.uniform(-3, 3, (400, 1))
    p[..., 0] += rng.uniform(-1, 1, (400, 1))
    groom = {
        "points": p.astype("f4"),
        "radii": np.full((400, k), 0.035, "f4"),
        "host": np.zeros(400, int),
        "airy": np.zeros(400, "u1"),
        **{c: np.zeros(400, bool) for c in ("wisp", "fine", "extended")},
    }
    was = {k: v.copy() for k, v in groom.items()}
    host = SimpleNamespace(
        center=np.zeros(3), width=150.0, bad=lambda p, r, f: np.zeros(len(p), bool)
    )
    rows = np.arange(10)
    path = groom["points"][rows] + np.linspace(0, 1, k)[:, None] * np.float32([8, 0, 0])
    thin = np.full((10, k), 0.02, "f4")
    assert lend(groom, host, rows, path, thin, SWEEP) == 10
    made = groom["airy"] == SWEEP
    assert made.sum() == 10 and not made[:20].any()
    np.testing.assert_array_equal(groom["points"][~made], was["points"][~made])
    np.testing.assert_array_equal(groom["points"][made, 0], was["points"][made, 0])
    np.testing.assert_allclose(groom["radii"][made], 0.02)
    ends = groom["points"][made, -1]
    np.testing.assert_allclose(np.sort(ends[:, 0]), np.sort(path[:, -1, 0]), atol=1e-3)


def test_combed_hair_gets_wisps_beside_the_face():
    # Tighter locks and finer steps than the ball for curls, as in combed hair.
    def combed():
        return ball(k=128)

    groom, was = combed(), combed()
    seen = views(tufts=(66, 70))
    stats = add_airy_layer(groom, skull(), seen, np.random.default_rng(3), curly=False)
    kind = groom["airy"] == SWEEP
    assert stats["sweep_fibers"] == kind.sum() > 0
    assert stats["sweeps"] >= 1
    np.testing.assert_array_equal(groom["points"][kind, 0], was["points"][kind, 0])
    assert not skull().bad(groom["points"][kind], None, None).any()
    assert turns(groom["points"][kind]).max() < 14.95
    curls = add_airy_layer(ball(), skull(), seen, np.random.default_rng(3), curly=True)
    assert curls["sweeps"] == 0
