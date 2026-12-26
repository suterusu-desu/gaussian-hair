"""The strand comparison must reward the right hair and nothing else."""

import numpy as np
import pytest

from gaussian_hair_groom.known_hair import curl, recovery, segments, wavy_sphere


def test_identical_grooms_score_one_and_format_does_not_matter():
    truth = wavy_sphere(300)
    n, k = truth["points"].shape[:2]
    packed = {
        "points": truth["points"].reshape(-1, 3),
        "radii": truth["radii"].ravel(),
        "offsets": np.arange(n + 1) * k,
    }
    for row in recovery(packed, truth).values():
        assert row["f"] == pytest.approx(1, abs=1e-6)


def test_wrong_place_and_wrong_direction_both_lose():
    truth = wavy_sphere(600)
    away = dict(truth, points=truth["points"] * 1.08)
    score = recovery(away, truth)
    assert score["2mm_20deg"]["f"] < 0.1
    # Same places, but short pieces turned across the flow.
    p, t = segments(truth, spacing=3)
    side = np.cross(t, p / np.linalg.norm(p, axis=1, keepdims=True))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    turned = {"points": np.stack((p - 0.5 * side, p + 0.5 * side), 1).astype("f4")}
    assert recovery(turned, truth)["2mm_20deg"]["precision"] < 0.1


def test_missing_half_costs_recall_not_precision():
    truth = wavy_sphere(1200)
    left = truth["points"][:, 0, 0] < 0
    half = {k: v[left] for k, v in truth.items()}
    row = recovery(half, truth)["2mm_20deg"]
    assert row["precision"] > 0.95
    assert 0.4 < row["recall"] < 0.72


def test_wave_size_separates_curls_from_straight_hair():
    s = np.linspace(0, 120, 121)
    straight = np.zeros((20, 121, 3), "f4")
    straight[..., 1] = s
    wavy = straight.copy()
    wavy[..., 0] = 2 * np.sin(2 * np.pi * s / 25)
    assert curl({"points": straight}) < 1e-3
    assert 1.0 < curl({"points": wavy}) < 1.8
