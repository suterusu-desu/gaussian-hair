"""Texture scores must follow what the eye calls combed, soft and airy."""

import numpy as np
import pytest
import torch

from gaussian_hair_groom import eye_scores as eye


def strands(spread, size=200, count=900, seed=2):
    """Dark strands on gray with a controlled disagreement in direction."""
    import cv2

    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 40, "u1")
    for x, y, a, shade in zip(
        rng.uniform(0, size, count),
        rng.uniform(0, size, count),
        rng.normal(np.pi / 2, spread, count),
        rng.integers(25, 120, count),
        strict=True,
    ):
        d = 16 * np.array([np.cos(a), np.sin(a)])
        cv2.line(
            image,
            (int(x - d[0]), int(y - d[1])),
            (int(x + d[0]), int(y + d[1])),
            (int(shade),) * 3,
            1,
            cv2.LINE_AA,
        )
    return image.astype("f4") / 255


def disk(radius, size=240):
    y, x = np.mgrid[:size, :size] - size / 2
    return np.hypot(x, y), np.arctan2(y, x), (np.hypot(x, y) < radius).astype("f4")


def test_variety_rises_with_disagreement_and_contrast_falls_with_blur():
    import cv2

    mask = np.ones((200, 200), "f4")
    scores = [eye.measure(strands(s), mask, 2.0)["variety"] for s in (0.02, 0.3, 0.9)]
    assert scores[0] < 0.08 and scores[0] < scores[1] < scores[2]
    sharp = strands(0.2)
    soft = cv2.GaussianBlur(sharp, (0, 0), 1.2)
    a, b = (eye.measure(i, mask, 2.0) for i in (sharp, soft))
    assert b["contrast_0.7"] < 0.7 * a["contrast_0.7"]
    assert eye.distance_to(a, a) == 0 < eye.distance_to(b, a)


def test_scores_ignore_overall_exposure():
    mask = np.ones((200, 200), "f4")
    image = 0.3 + strands(0.4)
    a, b = (eye.measure(s * image, mask, 2.0) for s in (1.0, 0.7))
    assert b["variety"] == pytest.approx(a["variety"], rel=0.03)
    assert b["contrast_1.4"] == pytest.approx(a["contrast_1.4"], rel=0.12)


def test_halo_counts_only_loose_hair_at_its_distance():
    r, angle, body = disk(60)
    px = 2.0
    wisps = ((abs(np.sin(24 * angle)) > 0.985) & (r < 60 + 9 * px)).astype("f4")
    alpha = torch.tensor(np.maximum(body, 0.5 * wisps))
    near, soft, far = eye.halo(alpha, px).tolist()
    assert near > 0 and soft > 0 and far == pytest.approx(0, abs=0.5)
    blocked = eye.halo(alpha, px, torch.zeros_like(alpha))
    assert blocked.sum() == 0


def test_thin_hair_on_the_head_is_not_loose_hair():
    r, angle, _ = disk(60)
    head, bulk = r < 60, (r < 45).astype("f4")
    wisps = (abs(np.sin(6 * angle)) > 0.98) & (r > 60) & (r < 72)

    def loose(image, **more):
        sky = torch.tensor(~head)
        score = eye.measure(image, bulk, 2.0, allowed=sky, **more)
        return sum(v for k, v in score.items() if k.startswith("halo"))

    for hair in (0.06, 0.3):
        image = np.full((*r.shape, 3), 0.8, "f4")
        light = [float(eye.linear(torch.tensor(v))) for v in (0.8, hair)]
        half = 1.055 * (sum(light) / 2) ** (1 / 2.4) - 0.055
        image[(r > 45) & (r < 63)] = half
        image[bulk > 0] = hair
        assert loose(image) > 20
        assert loose(image, body=head) == 0
        image[wisps] = hair
        assert loose(image, body=head) > 5


def test_profile_looseness_separates_a_helmet_from_curls():
    r, angle, body = disk(60)
    center, sector = (120.0, 120.0), (-np.pi, 0.0)
    smooth = eye.looseness(torch.tensor(body), center, 1.0, sector)
    bumps = (r < 60 + 3.5 * np.sin(14 * angle)).astype("f4")
    rough = eye.looseness(torch.tensor(bumps), center, 1.0, sector)
    assert smooth[1] < 0.6 < rough[1]


def test_statistics_carry_gradients():
    image = torch.tensor(strands(0.3), requires_grad=True)
    mask = torch.ones(200, 200)
    logs = eye.log_luminance(image)
    loss = (
        eye.contrast(logs, mask).sum()
        + eye.variety(eye.orientation(logs, mask), mask).mean()
    )
    loss.backward()
    assert torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0


def test_bad_images_are_rejected():
    with pytest.raises(ValueError, match="matching"):
        eye.measure(np.zeros((20, 20, 3)), np.ones((10, 20)), 1.0)
    with pytest.raises(ValueError, match="little hair"):
        eye.measure(np.zeros((60, 60, 3)), np.zeros((60, 60)), 1.0)
