# SPDX-License-Identifier: MIT
"""The error density is projected exactly, and finds errors in space."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gaussian_hair_groom import error_volume as ev
from gaussian_hair_groom.hair_splat import Probe, rasterize

KINDS = ("gaussian", "epanechnikov")


def camera(angle=0.0, size=24, focal=40.0, distance=60.0, dtype=torch.float64):
    c, s = math.cos(angle), math.sin(angle)
    W = torch.tensor(
        [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, distance], [0, 0, 0, 1]], dtype=dtype
    )
    K = torch.tensor(
        [[focal, 0.4, size / 2], [0, 1.1 * focal, size / 2], [0, 0, 1]], dtype=dtype
    )
    return W, K


def scene(count=5, seed=3):
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    return ev.Ellipsoids(
        3 * draw(count, 3),
        draw(count, 4),
        0.3 * draw(count, 3) + 0.4,
        0.3 * draw(count) - 1,
    )


def surface(size=24):
    mean = torch.linspace(57, 63, size * size, dtype=torch.float64).view(size, size)
    clear = torch.linspace(0, 1, size, dtype=torch.float64).expand(size, size)
    return torch.stack((mean, 0.5 + 0 * mean, clear), -1)


@pytest.mark.parametrize("kind", KINDS)
def test_line_integrals_match_quadrature(kind):
    c = ev.CUTOFF[kind]
    s = torch.linspace(-4, 4, 400001, dtype=torch.float64)
    for r2 in (0.0, 0.7, 3.1, 6.5):
        x = r2 + s.square()
        inside = x < c
        fall = (-0.5 * x).exp() if kind == "gaussian" else 1 - x / c
        want = torch.trapezoid(torch.where(inside, fall, 0.0), s)
        got = ev.line_integral(torch.tensor(r2, dtype=torch.float64), kind)
        assert abs(got - want) < 2e-5 * max(1, float(want))


@pytest.mark.parametrize("kind", KINDS)
def test_projection_integrates_the_density_along_rays(kind):
    volume, (W, K) = scene(3), camera(0.4)
    image = ev.project(volume, W, K, (24, 24), kind=kind)
    blob, _ = volume.in_camera(W, K)
    ray = torch.linalg.inv(K) @ torch.tensor([12.5, 11.5, 1.0], dtype=torch.float64)
    z = torch.linspace(40, 80, 200001, dtype=torch.float64)
    total = 0
    for m, g, rho in zip(blob[:, :3], blob[:, 3:9], blob[:, 9], strict=True):
        G = g[[0, 1, 2, 1, 3, 4, 2, 4, 5]].view(3, 3)
        x = z[:, None] * ray - m
        r2 = ((x @ G) * x).sum(1)
        c = ev.CUTOFF[kind]
        fall = (-0.5 * r2).exp() if kind == "gaussian" else 1 - r2 / c
        fall = torch.where(r2 < c, fall, 0.0)
        total = total + rho * torch.trapezoid(fall, z) * ray.norm()
    assert float(total) > 0.01
    torch.testing.assert_close(image[11, 12], total, rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_gradients_of_the_reference_projector(kind, weighted):
    volume, (W, K) = scene(3), camera(0.3, size=12, focal=20.0)
    moments = surface(12) if weighted else None
    weight = torch.linspace(0.5, 1.5, 144, dtype=torch.float64).view(12, 12)

    def value(*p):
        image = ev.project(ev.Ellipsoids(*p), W, K, (12, 12), moments, kind=kind)
        return (image * weight).sum()

    leaves = [p.clone().requires_grad_() for p in volume.parameters()]
    # The truncated falloff has a small step at its rim, so compare in the mean.
    slack = {"atol": 2e-3, "rtol": 3e-2} if kind == "gaussian" else {"atol": 1e-4}
    assert torch.autograd.gradcheck(value, leaves, eps=1e-6, **slack)


def test_silhouette_box_holds_every_pixel_and_no_more():
    volume, (W, K) = scene(6), camera(0.2, size=64, focal=70.0)
    blob, covariance = volume.in_camera(W, K)
    box = ev.outline(blob, covariance, K, (64, 64), ev.CUTOFF["gaussian"])
    for i in range(6):
        one = ev.Ellipsoids(*(p[i : i + 1] for p in volume.parameters()))
        full = torch.tensor([[0, 0, 64, 64]], dtype=torch.int32)
        b, _ = one.in_camera(W, K)
        image = ev._reference(
            b, full, torch.linalg.inv(K), (64, 64), None, None, "gaussian", 0
        )
        y, x = image.nonzero().unbind(1)
        x0, y0, x1, y1 = box[i].tolist()
        assert x0 <= x.min() <= x0 + 2 and x1 - 2 <= x.max() + 1 <= x1
        assert y0 <= y.min() <= y0 + 2 and y1 - 2 <= y.max() + 1 <= y1


def test_surface_weight_holds_errors_at_an_opaque_surface_only():
    z = torch.tensor([50.0, 60.0, 70.0])
    opaque = torch.tensor([60.0, 0.2, 0.0]).expand(3, 3)
    w = ev.surface_weight(z, torch.tensor(0.5), opaque)
    assert w[1] > 0.7 and w[0] < 1e-6 and w[2] < 1e-6
    open_air = torch.tensor([60.0, 0.2, 1.0]).expand(3, 3)
    torch.testing.assert_close(
        ev.surface_weight(z, torch.tensor(0.5), open_air), torch.ones(3)
    )


def test_nothing_behind_the_skin_explains_an_error():
    volume, (W, K) = scene(4), camera()
    free = ev.project(volume, W, K, (24, 24))
    wall = torch.full((24, 24), 20.0, dtype=torch.float64)
    assert free.sum() > 0
    assert ev.project(volume, W, K, (24, 24), None, wall).sum() == 0


def test_views_fix_the_place_of_a_missing_strand():
    # A blob of error floats in open air. Every view alone leaves its depth open.
    truth = ev.Ellipsoids.at(torch.tensor([[4.0, -2.0, 5.0]]), 1.2, 0.3)
    cams = [camera(a, 32, 60.0, dtype=torch.float32) for a in np.linspace(-1.2, 1.2, 9)]
    images = [ev.project(truth, *c, (32, 32)) for c in cams]
    rng = torch.Generator().manual_seed(0)
    cloud = 16 * torch.rand(400, 3, generator=rng) - 8
    volume = ev.ErrorVolume(ev.Ellipsoids.at(cloud, 1.5, 5e-3), 0.8, 2.0)
    for step in range(360):
        i = step % len(cams)
        volume.update(cams[i], images[i])
        if step % 45 == 44 and step < 300:
            volume.relocate(0.1)
    mass = (volume.body.log_density + volume.body.log_scale.sum(1)).exp().detach()
    top = volume.density(volume.body.mean.detach()).argmax()
    assert (volume.body.mean[top] - truth.mean[0]).norm() < 1.5
    near = (volume.body.mean - truth.mean[0]).norm(dim=1) < 4
    assert mass[near].sum() > 0.7 * mass.sum()
    assert np.mean(volume.log[-9:]) < 0.2 * np.mean(volume.log[:9])


def test_relocation_keeps_the_count_and_the_projection():
    volume = ev.ErrorVolume(scene(20), 0.5, 4.0)
    volume.explained += torch.arange(20.0, dtype=torch.float64)
    volume.pull += torch.arange(20.0, dtype=torch.float64)
    volume.seen += 1
    before = volume.body.log_density.detach().exp().clone()
    volume.relocate(0.1)
    after = volume.body.log_density.detach().exp()
    assert len(volume.body) == 20
    torch.testing.assert_close(after[[0, 1]].sum(), before[[18, 19]].sum() / 2)
    torch.testing.assert_close(after[2:18], before[2:18])


def test_relocation_does_not_depend_on_global_random_numbers():
    def places(state):
        torch.manual_seed(state)
        volume = ev.ErrorVolume(scene(20), 0.5, 4.0)
        volume.pull += torch.arange(20.0, dtype=torch.float64)
        volume.seen += 1
        volume.relocate(0.2)
        first = volume.body.mean.detach().clone()
        volume.relocate(0.2)
        return first, volume.body.mean.detach()

    one, two = places(1), places(2)
    assert torch.equal(one[0], two[0]) and torch.equal(one[1], two[1])
    assert not torch.equal(*one)


def test_error_image_shows_where_pictures_differ():
    a = torch.rand(16, 16, 3)
    assert ev.error_image(a, a).abs().max() < 1e-5
    b = a.clone()
    b[4:8, 4:8] = 1 - b[4:8, 4:8]
    e = ev.error_image(a, b)
    assert e[5, 5] > 10 * e[14, 14].clamp_min(1e-6)
    halo = torch.zeros(2, 16, 16)
    halo[1, 2, 2] = 1
    assert ev.error_image(a, a, halo=halo)[2, 2] == pytest.approx(0.5, abs=1e-4)


def test_sources_follow_gradient_first_and_errors_later():
    rng = np.random.default_rng(5)
    gradient, score = np.arange(100.0), np.arange(100.0)[::-1].copy()
    early = ev.sources(gradient, score, 5000, 0.0, rng)
    late = ev.sources(gradient, score, 5000, 1.0, rng)
    assert len(early) == len(late) == 5000
    # The last fifth always follows the score.
    assert early[:4000].mean() > 60 and early[4000:].mean() < 40
    assert late[:4000].mean() < early[:4000].mean() - 8
    only = np.arange(100) < 10
    assert ev.sources(gradient, score, 50, 1.0, rng, allowed=only).max() < 10


def segments(dtype=torch.float32, device="cpu"):
    rng = torch.Generator().manual_seed(8)
    a = 40 * torch.rand(60, 2, generator=rng)
    b = a + 8 * torch.randn(60, 2, generator=rng)
    z = 900 + 20 * torch.rand(60, generator=rng)
    return [x.to(device, dtype) for x in (a, b, z)]


def draw(a, b, z, probe, backend, **kw):
    n = len(a)
    K = torch.tensor([[900.0, 0, 20], [0, 900, 20], [0, 0, 1]]).to(a)
    width = a.new_full((n,), 0.9)
    lengths = (b - a).norm(dim=1).detach()
    return rasterize(
        (a, b),
        (z, z),
        None,
        lengths,
        K,
        (40, 40),
        width,
        a.new_full((n,), 0.9),
        torch.linspace(0, 1, n).to(a),
        "beta",
        depth_mode="midpoint",
        backend=backend,
        probe=probe,
        **kw,
    )


def test_probe_reads_depth_and_scores_without_changing_the_picture():
    a, b, z = segments(torch.float64)
    probe = Probe()
    probe.error = torch.ones(40, 40, dtype=torch.float64)
    image = draw(a, b, z, probe, "torch")
    torch.testing.assert_close(image, draw(a, b, z, None, "torch"))
    mean, spread, clear = probe.moments.unbind(-1)
    torch.testing.assert_close(1 - clear, image[..., 0])
    solid = image[..., 0] > 0.5
    assert mean[solid].min() > 899 and mean[solid].max() < 921
    assert spread.min() >= 0 and spread.max() < 101
    score, most = probe.per_curve(60)
    # With an error of one everywhere the scores add up to the opacity.
    torch.testing.assert_close(score.sum(), image[..., 0].sum())
    assert (most <= 1).all() and (score >= most - 1e-9).all()
