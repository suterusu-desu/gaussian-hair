# SPDX-License-Identifier: MIT
"""CPU-only tests of the optional gsplat camera interface."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")

from gaussian_hair_groom.hair_splat import projected_nodes, render


def test_projection_matches_pinhole_and_jacobian():
    points = torch.tensor([[[0.0, 0.0, 5.0], [0.5, 0.0, 5.0]]], dtype=torch.float64)
    k = torch.tensor(
        [[40.0, 0.0, 12.0], [0.0, 50.0, 10.0], [0.0, 0.0, 1.0]], dtype=points.dtype
    )
    width = torch.tensor([0.125], dtype=points.dtype)
    uv, cov = projected_nodes(points, k, (20, 24), width, "gsplat")
    ref, _ = projected_nodes(points, k, (20, 24), width, "pinhole")
    torch.testing.assert_close(uv, ref)
    torch.testing.assert_close(
        cov[0, 0], torch.diag(torch.tensor([1.0, 1.5625], dtype=points.dtype))
    )
    assert cov[0, 1, 0, 0] > cov[0, 0, 0, 0]


@pytest.mark.parametrize("kernel", ["beta", "gaussian"])
def test_gsplat_subdivision_and_width_gradient(kernel):
    points = torch.tensor(
        [[[-0.5, 0.0, 5.0], [0.5, 0.0, 5.0]]], dtype=torch.float64, requires_grad=True
    )
    width = torch.tensor([0.115], dtype=points.dtype, requires_grad=True)
    k = torch.tensor(
        [[40.0, 0.0, 12.0], [0.0, 40.0, 10.0], [0.0, 0.0, 1.0]], dtype=points.dtype
    )

    def splat(p):
        return render(
            p,
            torch.eye(4, dtype=p.dtype),
            k,
            (20, 24),
            width,
            torch.ones_like(width),
            torch.full_like(width, 0.5),
            kernel,
            projection="gsplat",
        )

    short = splat(points)
    middle = points.mean(1, keepdim=True)
    divided = splat(torch.cat([points[:, :1], middle, points[:, 1:]], dim=1))
    torch.testing.assert_close(short, divided, atol=1e-7, rtol=1e-5)
    short[:, :, 0].sum().backward()
    assert torch.isfinite(points.grad).all() and width.grad > 0


@pytest.mark.parametrize("kernel", ["gaussian", "beta"])
def test_gsplat_depth_order_switches_across_same_two_segments(kernel):
    # A white segment crosses behind a black one, both projected on one row.
    points = torch.tensor(
        [[[-4.0, 0, 7], [4.0, 0, 13]], [[-6.0, 0, 10.5], [4.0, 0, 10.5]]],
        requires_grad=True,
    )
    width = torch.full((2,), 0.25, requires_grad=True)
    k = torch.tensor([[16.0, 0, 16], [0, 16, 16], [0, 0, 1]])

    def draw(**options):
        return render(
            points,
            torch.eye(4),
            k,
            (32, 32),
            width,
            torch.full((2,), 2.0),
            torch.tensor([1.0, 0]),
            kernel,
            projection="gsplat",
            **options,
        )

    current = draw()
    old = draw(depth_mode="midpoint")
    torch.testing.assert_close(current[..., 0], old[..., 0])
    torch.testing.assert_close(current[16, 15, 1], old[16, 15, 1])
    assert current[16, 19, 1] < old[16, 19, 1] * 0.5
    clipped = draw(zbuffer=torch.full((32, 32), 9.9))
    assert clipped[16, 15, 0] > 0.5 and not clipped[:, 16:].any()
    current[..., 1].sum().backward()
    for grad in (points.grad, width.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
