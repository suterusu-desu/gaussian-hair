# SPDX-License-Identifier: MIT
"""Locks follow the strands of single photographs and close to a tapered tip."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from gaussian_hair_groom.photo_locks import (
    Envelope,
    Traces,
    bundle_along,
    carry,
    choose,
    frames,
    hold_inside,
    lobe_without,
    middles,
    off_course,
    restore_outline,
    strand_field,
    stray,
    trace,
)
from gaussian_hair_groom.rod_geometry import distances, turns

CENTER = np.zeros(3)


def wall(n=2400, k=64, rng=None):
    """Straight hair that hangs in a sheet, 100 mm before the center."""
    rng = rng or np.random.default_rng(5)
    p = np.zeros((n, k, 3))
    p[..., 0] = rng.uniform(-30, 30, (n, 1))
    p[..., 1] = -40 + 80 * np.linspace(0, 1, k)
    p[..., 2] = -100 - rng.uniform(0, 3, (n, 1))
    none = np.zeros(n, bool)
    return {
        "points": p.astype("f4"),
        "radii": np.full((n, k), 0.035, "f4"),
        "host": np.zeros(n, int),
        **{c: none.copy() for c in ("wisp", "fine", "extended")},
    }


def head(limit=-90.0):
    """Nothing may come closer to the middle than `limit`."""
    return SimpleNamespace(
        center=CENTER, bad=lambda q, r, face: (q[..., 2] > limit).any(1)
    )


def waves(count=9, size=5.0, period=45.0):
    """Photographed locks side by side that all swing the same way."""
    y = np.arange(-38, 40, 1.0)
    paths = []
    for x in np.linspace(-28, 28, count):
        q = np.stack(
            (x + size * np.sin(2 * np.pi * (y + 38) / period), y, 0 * y - 103), 1
        )
        paths.append((q, 1.0, 1.0))
    return choose(paths)


def test_traces_follow_drawn_strands():
    y, x = np.indices((160, 160)).astype(float)
    bent = x + 14 * np.sin(y / 26)
    luma = 60 + 45 * np.sin(2 * np.pi * bent / 9)
    view = {
        "rgb": np.repeat(luma[..., None], 3, 2).astype("u1"),
        "matte": np.ones((160, 160), "f4"),
    }
    found = trace(strand_field(view), shortest=40)
    assert len(found) > 12
    off = []
    for path in found:
        inner = path[(path.min(1) > 12) & (path.max(1) < 148)]
        level = inner[:, 0] - 0.5 + 14 * np.sin((inner[:, 1] - 0.5) / 26)
        if len(level) > 20:
            off.append(np.ptp(level) / 9)
    # A trace stays on its strand and does not slide over to the next one.
    assert np.median(off) < 0.5


def test_a_later_trace_may_not_repeat_an_earlier_one():
    y = np.arange(0, 60, 1.0)
    line = [np.stack((x + 0 * y, y, 0 * y), 1) for x in (0, 0.8, 9)]
    kept = choose([(line[0], 3.0, 1), (line[1], 2.0, 1), (line[2], 1.0, 1)])
    assert len(kept) == 2
    assert set(np.round(kept.points[:, 0])) == {0, 9}


def test_frames_do_not_spin_and_stay_square():
    p = wall(3)["points"].astype(float)
    p[..., 0] += 6 * np.sin(np.linspace(0, 6, 64))
    t, r, b = frames(p, CENTER)
    for x, y in ((t, r), (t, b), (r, b)):
        assert abs((x * y).sum(2)).max() < 1e-6
    assert (r[:, 1:] * r[:, :-1]).sum(2).min() > 0.99


def test_a_bundle_keeps_its_section_and_narrows_where_asked():
    p = wall(30)["points"].astype(float)
    p[..., 0] = p[..., 0] * 0.05
    old = np.repeat(p.mean(0, keepdims=True), 30, 0)
    new = old.copy()
    swing = np.linspace(0, 1, 64) ** 2
    new[..., 0] += 20 * swing
    whole = p + carry(p, old, new, CENTER)
    width = [np.ptp(q[:, -1] @ [1.0, 0, 0]) for q in (p, whole)]
    assert width[1] == pytest.approx(width[0], rel=0.15)
    np.testing.assert_allclose(whole.mean(0)[-1], new[0, -1], atol=0.3)
    along = np.repeat(np.linspace(-1, 1, 64).clip(0)[None], 30, 0)
    closed = p + carry(p, old, new, CENTER, along, tip=0.3)
    assert np.ptp(closed[:, -1, 0]) < 0.45 * width[0]
    np.testing.assert_array_equal(closed[:, :30], p[:, :30])


def test_locks_take_the_photographed_course_and_keep_their_hairs():
    groom, host, traces = wall(), head(), waves()
    before = groom["points"].copy()
    assert off_course(before, traces) > 15
    stats, locks = bundle(groom, host, traces)
    q = groom["points"]
    np.testing.assert_array_equal(q[:, 0], before[:, 0])
    length = distances(q).sum(1) / distances(before).sum(1)
    assert 0.85 < length.min() and length.max() < 1.05 and np.median(length) > 0.95
    assert turns(q).max() < 15 and not host.bad(q, None, None).any()
    assert off_course(q[locks >= 0], traces) < 0.6 * off_course(before, traces)
    # Covering hairs belong to no lock.
    assert 0.2 < (locks < 0).mean() < 0.36
    assert stats["locks"] == locks.max() + 1

    # A lock closes toward its tip.
    who, many = middles(q, locks)
    width = []
    for i in np.flatnonzero(many > 12):
        tree = cKDTree(q[who[i]])
        far = tree.query(q[locks == i][:, [34, -1]])[0]
        width.append(np.median(far, axis=0))
    middle, tip = np.median(width, axis=0)
    assert tip < 0.9 * middle


def bundle(groom, host, traces, **options):
    views = [
        {
            "W": np.eye(4)
            + np.array([[0, 0, 0, 0]] * 2 + [[0, 0, 0, 400]] + [[0] * 4]),
            "K": np.array([[300.0, 0, 100], [0, 300, 100], [0, 0, 1]]),
            "matte": np.ones((200, 200), "f4"),
            "depth": np.full((200, 200), 1e6, "f4"),
        }
    ] * 3
    return bundle_along(groom, host, traces, views, np.random.default_rng(2), **options)


def test_the_middle_of_a_lock_is_one_of_its_hairs():
    rng = np.random.default_rng(8)
    points = wall(720, rng=rng)["points"]
    locks = np.repeat(np.arange(20), 36)
    points[..., 0] = (10.0 * locks + rng.normal(0, 1, 720))[:, None]
    locks[:5] = -1
    who, many = middles(points, locks)
    assert many.sum() == 715
    np.testing.assert_array_equal(locks[who], np.arange(20))
    assert abs(points[who, 0, 0] - 10.0 * np.arange(20)).max() < 0.8


def test_long_waves_bend_gently_and_the_crown_stays():
    traces, bends = waves(size=9.0, period=70.0), {}
    before = wall()["points"]
    gentle = {"bend": 3.0, "even": 3.0, "pull": 20.0}
    for name, options in (("curls", {}), ("waves", gentle)):
        groom = wall()
        bundle(groom, head(), traces, onset=30.0, start=30.0, **options)
        still = np.linalg.norm(groom["points"] - before, axis=2)
        assert still[:, : int(30 / 80 * 63)].max() < 0.5
        assert still[:, -1].mean() > 3
        bends[name] = np.percentile(turns(groom["points"]), 99)
    assert bends["waves"] < 0.75 * bends["curls"]


def test_contained_locks_keep_the_outline_and_their_shape():
    rng = np.random.default_rng(3)
    # Hair falls straight down all around, in locks of ten.
    turn = np.repeat(np.linspace(0, 2 * np.pi, 400, endpoint=False), 10)
    far = 100 - rng.uniform(0, 4, 4000)
    label = np.repeat(np.arange(400), 10)
    y = np.linspace(5, 125, 60)

    def around(far):
        x, z = far * np.sin(turn)[:, None], far * np.cos(turn)[:, None]
        return np.stack((x, np.broadcast_to(y, x.shape), z), 2)

    before = around(np.repeat(far[:, None], 60, 1))
    was = Envelope(before, CENTER, skip=1)
    place, out, _ = was.unroll(before)
    np.testing.assert_allclose(out, np.linalg.norm(before[..., ::2], axis=2))
    assert abs(was.limit(place) - 100).max() < 1.5
    # Every lock swings 8 mm in and out along its way.
    wave = 8 * np.sin(2 * np.pi * y / 60 + 0.7 * label[:, None])
    goal = around(far[:, None] + wave)
    held = hold_inside(goal, label, was)
    reach = np.linalg.norm(held[..., ::2], axis=2)
    assert np.linalg.norm(goal[..., ::2], axis=2).max() > 107
    assert reach.max() < 101.5
    # The lock moves as one, and inward swings stay.
    apart = reach[::10] - reach[1::10]
    np.testing.assert_allclose(apart, (far[::10] - far[1::10])[:, None] + 0 * apart)
    np.testing.assert_allclose(reach.min(), (far[:, None] + wave).min(), atol=0.5)


def test_a_thinned_or_swollen_outline_returns():
    rng = np.random.default_rng(6)
    n, k = 9000, 64
    turn, far = rng.uniform(0, 2 * np.pi, n), 100 - rng.uniform(0, 12, n)
    y = np.linspace(-10, 110, k)
    out = np.stack((np.sin(turn), 0 * turn, np.cos(turn)), 1)[:, None]
    p = far[:, None, None] * out + y[:, None] * np.array([0, 1.0, 0])
    was = Envelope(p, CENTER)
    # The outer hairs of one side sink 3 mm, those of the other rise.
    change = np.where(np.sin(turn) > 0, 3.0, -3.0) * (far > 94)
    grow = np.clip(y + 10, 0, 40) / 40
    q = p + (change[:, None] * grow)[..., None] * out
    none = np.zeros(n, bool)
    groom = {
        "points": q.astype("f4"),
        "radii": np.full((n, k), 0.035, "f4"),
        "host": np.zeros(n, int),
        **{c: none.copy() for c in ("wisp", "fine", "extended")},
    }
    free = SimpleNamespace(
        center=CENTER,
        bad=lambda q, r, face: np.zeros(len(q), bool),
        side=lambda p: np.where(p[..., 2] > 50, 5.0, 60.0),
    )
    first, last = restore_outline(groom, free, np.arange(n), was)
    assert first > 1.5 and last < 0.6 * first
    # Beside the part nothing follows.
    near = q[..., 2].min(1) > 50
    np.testing.assert_allclose(groom["points"][near], q[near], atol=1e-4)
    np.testing.assert_allclose(groom["points"][:, 0], q[:, 0], atol=1e-4)
    assert turns(groom["points"]).max() < 15


def test_hairs_stray_a_little_and_neighbors_cross():
    groom = wall()
    before = groom["points"].astype(float)
    moved = stray(groom, head(), np.random.default_rng(2), amount=0.3)
    after = groom["points"].astype(float)
    assert moved > 0.95 * len(before)
    gap = np.linalg.norm(after - before, axis=2)
    assert gap[:, : int(6 / 80 * 63)].max() < 1e-4
    assert 0.1 < np.median(gap[:, 30:]) < 0.5 and turns(after).max() < 15
    t = np.diff(after, axis=1)[:, 30]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    near = cKDTree(after[:, 30]).query(after[:, 30], 2)[1][:, 1]
    cross = np.degrees(np.arccos((t * t[near]).sum(1).clip(-1, 1)))
    assert 2 < np.median(cross) < 10


def test_the_lobe_loses_only_what_the_geometry_shows():
    rough = np.array([0.2, 0.4, 0.6])
    np.testing.assert_allclose(lobe_without(rough, 0.0), rough, atol=2e-3)
    less = lobe_without(rough, 15.0)
    assert (less <= rough + 1e-6).all() and less[2] < 0.58
    # Never smoother than clean hair, unless it was fitted so.
    np.testing.assert_allclose(lobe_without(rough, 80.0), [0.2, 0.3, 0.3], atol=1e-6)


def test_without_traces_nothing_has_a_course():
    empty = Traces(*(np.zeros(s) for s in ((0, 3), (0, 3), 0, 0, 0)))
    assert len(empty) == 0
