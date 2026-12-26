"""Synthetic checks for projected polyline reconstruction with optional PyTorch."""

import pytest


@pytest.fixture
def splats():
    torch = pytest.importorskip("torch")
    from gaussian_hair_groom import hair_splat

    return torch, hair_splat


@pytest.mark.parametrize("kernel", ["gaussian", "beta"])
def test_segment_convolution_matches_numerical_integral(splats, kernel):
    torch, module = splats
    a = torch.tensor([[0.1, -0.2]], dtype=torch.double)
    b = torch.tensor([[1.0, 1.8]], dtype=torch.double)
    pixel = torch.tensor(
        [[1.1, 0.6], [0.0, 0.0], [0.9, 1.9], [7.0, -1.0]], dtype=torch.double
    )
    radius = torch.full((4,), 0.87, dtype=torch.double)
    t = (torch.arange(8000, dtype=torch.double) + 0.5) / 8000
    q = pixel[:, None, :] - (a + (b - a) * t[:, None])
    d2 = q.square().sum(-1) / radius[:, None].square()
    values = torch.exp(-d2 / 2) if kernel == "gaussian" else (1 - d2).clamp_min(0) ** 4
    got = module.convolution(pixel, a, b, radius, kernel)
    torch.testing.assert_close(got, values.mean(1), rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("kernel", ["gaussian", "beta"])
def test_unequal_split_is_joint_safe(splats, kernel):
    torch, module = splats
    W = torch.eye(4, dtype=torch.double)
    K = torch.eye(3, dtype=torch.double) * 10
    K[2, 2] = 1
    optical = torch.tensor([1.0], dtype=torch.double)

    def draw(xs):
        points = torch.tensor(
            [[[x, 4.5, 10.0] for x in xs]], dtype=torch.double, requires_grad=True
        )
        image = module.render(
            points, W, K, (9, 20), optical, optical, optical * 0.5, kernel
        )
        image.sum().backward()
        assert torch.isfinite(points.grad).all()
        assert points.grad.abs().sum() > 0
        return image

    single = draw([1.0, 18.0])
    split = draw([1.0, 2.5, 12.0, 18.0])
    torch.testing.assert_close(split, single, atol=1e-7, rtol=1e-7)
    assert 0.5 < float(split[4, 8, 0].detach()) < 0.7


def test_depth_order_and_optical_transmission(splats):
    torch, module = splats
    pixel = torch.tensor([2, 2, 0])
    depth = torch.tensor([2.0, 1.0, 5.0])
    tau = torch.tensor([0.5, 0.5, 0.5]).log().neg()
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    got = module.composite(pixel, depth, tau, features, 4)
    torch.testing.assert_close(
        got, torch.tensor([[0.5, 0.5], [0.0, 0.0], [0.25, 0.5], [0.0, 0.0]])
    )


@pytest.mark.parametrize("kernel", ["gaussian", "beta"])
def test_segment_crosses_occluder_in_both_directions(splats, kernel):
    torch, module = splats
    p = torch.tensor([[[-4.0, 0, 7], [4.0, 0, 13]]], requires_grad=True)
    width = torch.tensor([0.25], requires_grad=True)
    k = torch.tensor([[16.0, 0, 16], [0, 16, 16], [0, 0, 1]])
    plane = torch.full((32, 32), 9.9)

    def draw(points, **options):
        return module.render(
            points,
            torch.eye(4),
            k,
            (32, 32),
            width,
            torch.tensor([2.0]),
            torch.tensor([0.5]),
            kernel,
            plane,
            **options,
        )

    visible = draw(p)
    # The shaft obeys Z = 10 + 0.75 X. At pixel center u = 15.5 its
    # depth is 9.77, whereas linearly interpolating screen Z gives 10.69.
    assert visible[16, 10, 0] > 0.5 and visible[16, 15, 0] > 0.5
    assert not visible[:, 16:].any()
    torch.testing.assert_close(draw(p.flip(1)), visible, atol=2e-6, rtol=1e-5)
    assert not draw(p, depth_mode="midpoint").any()
    with pytest.raises(ValueError, match="depth mode"):
        draw(p, depth_mode="unknown")
    visible[..., 0].sum().backward()
    for grad in (p.grad, width.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("kernel", ["gaussian", "beta"])
def test_end_on_depth_uses_segment_midpoint(splats, kernel):
    torch, module = splats
    p = torch.tensor([[[0.0, 0, 3], [0.0, 0, 5]]], requires_grad=True)
    width = torch.tensor([0.3], requires_grad=True)
    k = torch.tensor([[8.0, 0, 2], [0, 8, 2], [0, 0, 1]])
    plane = torch.full((4, 4), 4.0)
    plane[:, :2] = 3.99
    image = module.render(
        p, torch.eye(4), k, (4, 4), width, torch.ones(1), torch.ones(1), kernel, plane
    )
    assert not image[:, :2].any() and image[1, 2, 0] > 0
    image[..., 0].sum().backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(width.grad).all()


@pytest.mark.parametrize("kernel", ["gaussian", "beta"])
def test_view_aligned_shaft_has_finite_gradient(splats, kernel):
    torch, module = splats
    a = torch.tensor([[0.5, 0.1]], requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    value = module.convolution(torch.zeros_like(a), a, b, torch.ones(1), kernel)
    value.sum().backward()
    assert 0 < value.item() < 1
    torch.testing.assert_close(a.grad, b.grad)
    assert torch.isfinite(a.grad).all()


def test_endpoint_attraction_and_weld(splats):
    torch, module = splats
    root = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], requires_grad=True)
    tail = torch.tensor([[[1.2, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    loss = module.attraction(root[:, -1], tail[:, 0], torch.ones(1), torch.ones(1))
    loss.backward()
    assert root.grad[0, -1, 0] < 0
    with pytest.raises(ValueError, match="Unresolved"):
        module.merge(root, tail, 0.1)
    merged = module.merge(root, tail, 0.25)
    torch.testing.assert_close(
        merged, torch.tensor([[[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    )


def test_rejects_negative_optical_mass_or_behind_camera(splats):
    torch, module = splats
    p = torch.tensor([[[1.0, 1.0, 2.0], [2.0, 2.0, 2.0]]])
    W = torch.eye(4)
    K = torch.eye(3)
    width = torch.ones(1)
    with pytest.raises(ValueError, match="strength"):
        module.render(p, W, K, (3, 3), width, -width, width)
    with pytest.raises(ValueError, match="camera"):
        module.render(-p, W, K, (3, 3), width, width, width)
