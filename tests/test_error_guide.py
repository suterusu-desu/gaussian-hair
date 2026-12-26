# SPDX-License-Identifier: MIT
"""Errors of all photographs meet in space, and hair moves to where they do."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gaussian_hair_groom import error_guide
from gaussian_hair_groom.error_guide import (
    Balance,
    Findings,
    Room,
    curls,
    end_on_skin,
    find_errors,
    raise_curls,
    relocate_hairs,
    sculpt,
)
from gaussian_hair_groom.error_volume import Ellipsoids
from gaussian_hair_groom.rod_geometry import distances, turns

CENTER = np.zeros(3)


def ball(locks=60, hairs=20, k=48, seed=1, last=1.9):
    """Locks that fall from the top over a round head of 60 mm."""
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(locks), hairs)
    n = len(label)
    turn = np.linspace(0, 2 * np.pi, locks, endpoint=False)[label]
    turn = turn + rng.normal(0, 0.012, n)
    a = np.linspace(0.2, last, k)[None] + rng.normal(0, 0.005, (n, 1))
    r = 60 - rng.uniform(0, 1.5, (n, 1)) * np.linspace(0, 1, k)
    way = np.stack((np.sin(a) * np.cos(turn)[:, None], -np.cos(a)), 2)
    p = np.stack((way[..., 0], way[..., 1], np.sin(a) * np.sin(turn)[:, None]), 2)
    none = np.zeros(n, bool)
    groom = {
        "points": (p * r[..., None]).astype("f4"),
        "radii": np.full((n, k), 0.25, "f4"),
        "host": np.zeros(n, int),
        "eumelanin": np.full((n, k), 6.0, "f4"),
        "pheomelanin": np.full((n, k), 0.05, "f4"),
        "roughness": np.full((n, k), 0.3, "f4"),
        "tag": np.arange(n),
        **{c: none.copy() for c in ("wisp", "fine", "extended")},
    }
    return groom, label


def skull(radius=52.0):
    def bad(points, radii, faces):
        return (np.linalg.norm(points[:, 3:], axis=2) < radius).any(1)

    return SimpleNamespace(center=CENTER, bad=bad)


def volume(at, size=4.0, density=0.2):
    n = len(at)
    body = Ellipsoids(
        torch.tensor(at, dtype=torch.float32),
        torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
        torch.full((n, 3), np.log(size)),
        torch.full((n,), np.log(density)),
    )
    return SimpleNamespace(body=body)


def test_rays_end_on_skin_and_pass_beside_the_head():
    moments = torch.tensor([[100.0, 4.0, 0.5], [100.0, 4.0, 0.5]])
    ends = end_on_skin(moments, torch.tensor([110.0, 1e6]))
    assert ends[0, 2] == 0 and 100 < ends[0, 0] < 110 and ends[0, 1] > 4
    torch.testing.assert_close(ends[1], moments[1])


def test_room_holds_the_missing_area_until_it_is_filled():
    cloud = 70 * np.random.default_rng(0).normal(size=(500, 3)).clip(-1, 1)
    room = Room(volume([[0.0, -75, 0]]), cloud)
    want = 0.2 * 4**3 * (2 * np.pi) ** 1.5
    assert room.total() == pytest.approx(want, rel=0.05)
    peak = np.unravel_index(room.density().argmax(), room.shape)
    at = (np.array(peak) + 0.5) * room.cell + room.low
    assert np.linalg.norm(at - [0, -75, 0]) < 3
    spots = np.random.default_rng(1).normal([0, -75, 0], 3, (200, 3))
    room.take(spots, 0.2)
    assert room.total() == pytest.approx(want - 40, rel=0.05)
    # What is filled twice does not count against other places.
    room.take(spots, 50.0)
    assert 0 <= room.total() < 0.5 * want


def test_a_curl_starts_softly_and_only_moves_the_end():
    groom, _ = ball(locks=40, hairs=1)
    p = groom["points"].astype(float)
    offset, along = curls(p, CENTER, np.random.default_rng(3), most=12.0)
    size = np.linalg.norm(offset, axis=2)
    assert size[:, :5].max() < 0.05 and 1 < np.median(size.max(1)) < 14
    assert (along[:, 0] == 0).all() and np.allclose(along[:, -1], 1)


def test_locks_rise_as_a_whole_where_hair_is_missing():
    groom, lock = ball()
    before = groom["points"].copy()
    spots = [[70.0, 12, 0], [68, 18, 12], [69, 8, -10]]
    room = Room(volume(spots), before)
    lack, moved = room.total(), np.zeros(60, bool)
    stats = raise_curls(
        groom, skull(), lock, room, np.random.default_rng(7), moved=moved
    )
    q = groom["points"]
    assert stats["curls"] >= 2 and moved.sum() == stats["curls"]
    assert room.total() < 0.85 * lack
    np.testing.assert_array_equal(q[:, 0], before[:, 0])
    changed = np.linalg.norm(q - before, axis=2).max(1) > 0.5
    # The locks that moved are those beside the gap, and all their hairs went.
    assert (before[changed, -1, 0] > 0).mean() > 0.9
    share = np.bincount(lock[changed], minlength=60)[moved] / 20
    assert share.min() > 0.8
    assert turns(q).max() < 15
    assert not skull().bad(q, groom["radii"], groom["host"]).any()
    # Nothing left to fill, nothing moves.
    empty = SimpleNamespace(density=lambda: np.zeros((2, 2, 2)))
    assert raise_curls(groom, skull(), lock, empty, None) == {"curls": 0}


def test_a_lock_pays_for_backdrop_that_it_covers():
    """Hair that a quarter of the photographs lack is no reason to cover the rest."""
    z, size = 260.0, 150
    K = torch.tensor([[190.0, 0, 75], [0, 190.0, 75], [0, 0, 1]])
    cloud = torch.tensor([[x, y, 0.0] for x in (-40.0, 40.0) for y in (-40.0, 40.0)])
    views = []
    for turn in range(4):
        a = np.pi / 2 * turn
        W = torch.eye(4)
        W[:3, :3] = torch.tensor(
            [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        )
        W[2, 3] = z
        photo = torch.zeros(size, size)
        # Dense hair on the right of the first picture, wisps on its left.
        photo[:, 95:] = float(turn == 0)
        photo[:, :55] = 0.3 * (turn == 0)
        wall = torch.full((size, size), 1e6)
        views.append({"W": W, "K": K, "seen": photo, "matte": 0 * photo, "depth": wall})
    spots = np.array([[40.0, 0, 0], [-40.0, 0, 0]])
    alone, all_round = Balance(cloud), Balance(cloud)
    alone.add(torch.zeros(size, size), views[0])
    for view in views:
        all_round.add(torch.zeros(size, size), view)
    dense, wisps = alone.along(spots)
    np.testing.assert_allclose([dense, wisps], [0.7, -0.1], atol=0.02)
    np.testing.assert_allclose(
        all_round.along(spots)[0], (0.7 - 3 * 0.7) / 4, atol=0.02
    )
    # Hair that is there already hides one more lock, and skin hides what is behind.
    full = Balance(cloud)
    full.add(torch.ones(size, size), views[0])
    assert abs(full.along(spots)).max() < 1e-6
    hidden = Balance(cloud)
    hidden.add(torch.zeros(size, size), views[0] | {"depth": wall * 0 + 100})
    assert abs(hidden.along(spots)).max() < 1e-6


def test_locks_stay_where_the_photographs_show_backdrop():
    groom, lock = ball()
    spots = [[0.0, -75, 0], [75.0, 0, 0]]
    room = Room(volume(spots), groom["points"].copy())
    never = SimpleNamespace(along=lambda p: np.full(p.shape[:-1], -0.1))
    stats = raise_curls(
        groom, skull(), lock, room, np.random.default_rng(3), balance=never, most=22.0
    )
    assert stats["curls"] == 0


def test_hidden_hairs_join_the_locks_with_the_largest_errors():
    groom, lock = ball()
    n = len(lock)
    fixed = np.arange(n)
    fixed.flags.writeable = False
    groom["shared"] = fixed
    impact, score, pull = np.full(n, 0.5), np.zeros(n), np.zeros(n)
    impact[:100] = 0.0
    score[lock == 30] = pull[lock == 30] = 1.0
    found = Findings(None, None, score, impact, pull, {})
    before = groom["points"].copy()
    count = relocate_hairs(groom, skull(), found, lock, 100, np.random.default_rng(4))
    assert 80 < count <= 100 and len(groom["points"]) == n
    np.testing.assert_array_equal(groom["points"][100:], before[100:])
    new = np.flatnonzero(groom["tag"] != np.arange(n))
    assert len(new) == count and new.max() < 100
    # One lock in sixty, but most errors.
    assert (lock[new] == 30).mean() > 10 / 60
    # The copy shares the follicle of its source and runs beside it.
    source = before[groom["tag"][new]]
    np.testing.assert_allclose(groom["points"][new, 0], source[:, 0], atol=1e-5)
    gap = np.linalg.norm(groom["points"][new] - source, axis=2)[:, -1]
    assert 0.1 < np.median(gap) < 2


def camera(angle, size=150, focal=190.0, far=260.0):
    c, s = np.cos(angle), np.sin(angle)
    W = np.eye(4)
    W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    W[2, 3] = far
    return W, np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1.0]])


def photograph(angle, tuft, size=150):
    """The dark ball of hair, with a tuft that the groom lacks."""
    W, K = camera(angle, size)
    y, x = np.indices((size, size)) + 0.5

    def disc(center, radius):
        q = W[:3, :3] @ center + W[:3, 3]
        u, v = (K @ q)[:2] / q[2]
        return np.hypot(x - u, y - v) < radius * K[0, 0] / q[2]

    solid = disc(np.zeros(3), 60)
    hair = solid | disc(np.asarray(tuft, float), 9)
    rgb = np.where(hair[..., None], 24, 205).astype("u1").repeat(3, 2)
    depth = np.where(disc(np.zeros(3), 50), W[2, 3] - 30, 1e6)
    return {"W": W, "K": K, "rgb": rgb, "matte": solid.astype("f4"), "depth": depth}


@pytest.fixture(scope="module")
def scene():
    groom, lock = ball(locks=60, hairs=6, k=24, last=2.95)
    groom["radii"][:] = 1.8
    tuft = [74.0, 10, 0]
    views = [photograph(a, tuft) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    optics = {"sh": np.eye(9, 3) * 0.5, "basis": np.eye(3)[:2]}
    return groom, lock, views, optics, np.array(tuft)


def test_only_the_missing_tuft_counts_as_missing(scene, monkeypatch):
    groom, _, views, optics, tuft = scene
    seen, compare = [], error_guide.compare_view

    def record(image, moments, cam):
        result = compare(image, moments, cam)
        seen.append((result[1], cam["W"], cam["K"]))
        return result

    monkeypatch.setattr(error_guide, "compare_view", record)
    found = find_errors(
        groom, optics, views, CENTER, device="cpu", rounds=1, stations=12, count=1500
    )
    n = len(groom["points"])
    assert found.score.shape == found.impact.shape == found.gradient.shape == (n,)
    assert np.isfinite(found.score).all() and 0 < found.impact.max() <= 1
    shown = 0
    for lack, W, K in seen:
        u, v, z = K.numpy() @ (W[:3, :3].numpy() @ tuft + W[:3, 3].numpy())
        y, x = np.indices(lack.shape) + 0.5
        near = np.hypot(x - u / z, y - v / z) < 9
        total = float(lack.sum())
        if total > 1:
            shown += 1
            assert float(lack.numpy()[near].sum()) > 0.85 * total
    # From the front and from behind the head hides it or lies beneath it.
    assert shown == 4


def test_the_loop_reports_every_turn_and_keeps_the_groom_valid(scene):
    groom, lock, views, optics, _ = scene
    groom = {k: v.copy() for k, v in groom.items()}
    before = groom["points"].copy()
    log = sculpt(
        groom,
        skull(40.0),
        optics,
        views,
        lock.copy(),
        np.random.default_rng(1),
        times=1,
        device="cpu",
    )
    assert len(log) == 1 and log[0]["views"] == 8
    q = groom["points"]
    assert q.shape == before.shape and np.isfinite(q).all()
    np.testing.assert_allclose(
        distances(q).sum(1).mean(), distances(before).sum(1).mean(), rtol=0.1
    )
