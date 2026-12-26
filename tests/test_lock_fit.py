# SPDX-License-Identifier: MIT
"""Whole locks move onto the photographed ones and stay together."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gaussian_hair_groom.fiber_finish import camera, decode, prepare, render
from gaussian_hair_groom.fiber_fit import display
from gaussian_hair_groom.lock_fit import Bundles, fit_locks, outline, pattern
from gaussian_hair_groom.rod_geometry import distances

CENTER = np.zeros(3)
OPTICS = {"sh": np.eye(9, 3, dtype="f4") * 0.6, "basis": np.eye(3, dtype="f4")[:2]}


def ball(locks=40, hairs=8, k=32, swing=0.0, seed=1):
    """Locks fall from the top over a head of 60 mm and swing to one side."""
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(locks), hairs)
    n = len(label)
    a = np.linspace(0.25, 2.3, k)[None] + rng.normal(0, 0.005, (n, 1))
    turn = np.linspace(0, 2 * np.pi, locks, endpoint=False)[label]
    turn = (turn + rng.normal(0, 0.02, n))[:, None] + swing * (a - 0.25) ** 2 / 4
    r = 60 - rng.uniform(0, 1.0, (n, 1)) * np.linspace(0, 1, k)
    p = np.stack((np.sin(a) * np.cos(turn), -np.cos(a), np.sin(a) * np.sin(turn)), 2)
    # Every lock has its own shade, so that pictures tell them apart.
    shade = np.exp(np.random.default_rng(3).uniform(-3, 1, (locks, 1))).astype("f4")
    none = np.zeros(n, bool)
    groom = {
        "points": (p * r[..., None]).astype("f4"),
        "radii": np.full((n, k), 0.8, "f4"),
        "host": np.zeros(n, int),
        "eumelanin": shade[label].repeat(k, 1),
        "pheomelanin": np.full((n, k), 0.05, "f4"),
        "roughness": np.full((n, k), 0.3, "f4"),
        **{c: none.copy() for c in ("wisp", "fine", "extended")},
    }
    return groom, label


def send(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def photographs(groom, count=8, size=84, focal=142.0, far=260.0):
    points, edges, radii, optical = prepare(groom, 24, "cpu")
    views = []
    for angle in np.linspace(0, 2 * np.pi, count, endpoint=False):
        c, s = np.cos(angle), np.sin(angle)
        W = np.eye(4)
        W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        W[2, 3] = far
        view = {
            "W": W,
            "K": np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1.0]]),
            "rgb": np.zeros((size, size, 3), "u1"),
            "matte": (np.hypot(*(np.indices((size, size)) - size / 2)) < 30) * 1.0,
            "depth": np.full((size, size), 1e6, "f4"),
        }
        image = render(
            send(points).flatten(0, 1),
            edges,
            radii,
            optical(points),
            camera(view, send, CENTER),
            send(OPTICS["sh"]),
            send(OPTICS["basis"]),
        )
        behind = decode(torch.full((3,), 0.8))
        rgb = display(image[..., 1:4] + (1 - image[..., :1]) * behind)
        view["rgb"] = (rgb.clamp(0, 1) * 255 + 0.5).numpy().astype("u1")
        view["matte"] = image[..., 0].numpy()
        views.append(view)
    return views


def head(radius=40.0):
    def bad(points, radii, faces):
        return (np.linalg.norm(points[:, 3:], axis=2) < radius).any(1)

    return SimpleNamespace(center=CENTER, bad=bad)


def test_a_lock_moves_as_one_bundle_from_fixed_roots():
    groom, lock = ball()
    p = groom["points"]
    lock = lock.copy()
    lock[-8:] = -1
    bundles = Bundles(p, lock, p.shape[1], "cpu")
    assert float(bundles.shift().detach().abs().max()) == 0
    with torch.no_grad():
        bundles.knots[3, :, 1] = 4.0
    shift = bundles.shift().detach().numpy()
    mine = lock == 3
    assert abs(shift[~mine]).max() == 0
    assert abs(shift[:, 0]).max() == 0
    # Equal distance from the root, equal push.
    assert np.ptp(shift[mine], axis=0).max() < 0.35 and shift[mine, -1, 1].min() > 3
    # A tighter lock keeps its middle.
    with torch.no_grad():
        bundles.knots.zero_()
        bundles.pinch[3] = -1.0
    q = p + bundles.shift().detach().numpy()
    wide = [x[mine, -1].std(0).sum() for x in (p, q)]
    assert wide[1] < 0.7 * wide[0]
    np.testing.assert_allclose(q[bundles.who[3]], p[bundles.who[3]], atol=0.1)


def test_locks_swing_to_where_the_photographs_show_them():
    truth, lock = ball(locks=20, hairs=12, swing=0.15)
    groom, _ = ball(locks=20, hairs=12)
    before = groom["points"].copy()
    report = fit_locks(
        groom,
        lock,
        head(),
        OPTICS,
        photographs(truth),
        steps=20,
        stations=24,
        lr=0.5,
        device="cpu",
    )
    assert report["locks"] == 20 and report["moved"] > 0.9 * len(lock)
    for term in ("strands", "pattern", "outline"):
        assert report["final"][term] < 0.9 * report["initial"][term]
    after = groom["points"]
    np.testing.assert_allclose(after[:, 0], before[:, 0], atol=1e-5)
    length = [distances(p).sum(1).mean() for p in (after, before)]
    np.testing.assert_allclose(*length, rtol=0.05)
    gap = [
        np.linalg.norm(p - truth["points"], axis=2)[:, 16:].mean()
        for p in (before, after)
    ]
    assert gap[0] > 4 and gap[1] < 0.7 * gap[0]


def test_pictures_of_the_same_locks_agree():
    groom, _ = ball(swing=0.5)
    other, _ = ball(swing=-0.5)
    view = photographs(groom, count=1)[0]
    cam = camera(view, send, CENTER)
    from gaussian_hair_groom import eye_scores as eye
    from gaussian_hair_groom.lock_fit import ridges

    logs = eye.log_luminance(cam["rgb"].float())
    cam["ridges"] = ridges(logs, cam["inside"].float(), cam["px"])
    score = []
    for g in (groom, other):
        points, edges, radii, optical = prepare(g, 24, "cpu")
        image = render(
            send(points).flatten(0, 1),
            edges,
            radii,
            optical(points),
            cam,
            send(OPTICS["sh"]),
            send(OPTICS["basis"]),
        )
        score.append((float(pattern(image, cam)), float(outline(image, cam))))
    assert score[0][0] < 0.35 < score[1][0]
    assert score[0][1] < score[1][1]


def test_without_locks_nothing_happens():
    groom, lock = ball()
    before = groom["points"].copy()
    assert fit_locks(groom, 0 * lock - 1, head(), OPTICS, [])["locks"] == 0
    np.testing.assert_array_equal(groom["points"], before)
