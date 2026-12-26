"""Continuous chart transport, density and first-edge steering."""

import numpy as np
import pytest
import torch

from gaussian_hair_groom.follicle_field import (
    departure,
    direction,
    physical_radius,
    stencil,
    tangent_patch,
    transport,
)
from gaussian_hair_groom.scalp_uv import sphere_dir_to_uv


def test_equal_area_roundtrip_and_neutral_motion():
    x = torch.tensor([[0.0, -80, 0], [51, -35, 17], [-4, -61, -53]], dtype=torch.double)
    uv = torch.from_numpy(sphere_dir_to_uv(x.numpy()))
    n = torch.nn.functional.normalize(x)
    torch.testing.assert_close(direction(uv), n)
    field = transport(x.new_zeros((9, 9, 5)), stencil(uv, 9))
    assert torch.equal(field.density, x.new_ones(3))
    assert torch.equal(field.radius, x.new_ones(3))
    shifted = tangent_patch(x, n, x.new_zeros(3), uv, field.offset)
    assert shifted.abs().max() < 1.0e-11


def test_gradient_jacobian_and_bounds_across_cells():
    rng = torch.Generator().manual_seed(914)
    coeff = 50 * torch.randn((11, 11, 5), dtype=torch.double, generator=rng)
    x = torch.cat(
        [
            torch.rand((200, 2), generator=rng, dtype=torch.double),
            torch.full((1, 2), 0.5, dtype=torch.double),
        ]
    ).requires_grad_()
    field = transport(coeff, stencil(x, 11))
    jac = torch.stack(
        [
            torch.autograd.grad(out.sum(), x, retain_graph=True)[0]
            for out in (x + field.offset).unbind(1)
        ],
        1,
    )
    torch.testing.assert_close(jac, jac.mT)
    assert torch.linalg.eigvalsh(jac).min() >= 0.375 - 1.0e-12
    torch.testing.assert_close(torch.linalg.det(jac), field.determinant)
    torch.testing.assert_close(field.density * field.determinant, field.mass)


def test_full_transport_gradcheck():
    xy = torch.tensor(
        [[0.319, 0.449], [0.614, 0.527]], dtype=torch.double, requires_grad=True
    )
    params = torch.randn(
        (5, 5, 5), dtype=torch.double, generator=torch.Generator().manual_seed(5)
    ).requires_grad_()

    def evaluate(k, u):
        f = transport(k, stencil(u, 5))
        return f.offset, f.density, f.radius, f.launch

    assert torch.autograd.gradcheck(evaluate, (params, xy), fast_mode=True)


def test_root_advance_is_tangent_and_continuous_at_rejoin():
    x = torch.tensor([[0.0, -60, 0]], dtype=torch.double)
    n = x / 60
    v = x.new_full((1, 2), 0.5)
    shift = tangent_patch(x, n, x.new_zeros(3), v, v * 0.003)
    assert (shift * n).sum().abs() < 1.0e-12 and shift.norm() > 0.1
    arc = x.new_tensor([[0.0, 0.001, 1.0, 25.99, 26.0, 26.01, 80.0]])
    q = x[:, None] + arc[..., None] * x.new_tensor([1, 0, 0])
    a = x.new_tensor([[0.09, -0.05]])
    p = departure(q, n, arc, shift, a)
    torch.testing.assert_close(p[:, 0], x + shift)
    torch.testing.assert_close(p[:, 4:], q[:, 4:], rtol=0, atol=0)
    assert (p[:, 3] - q[:, 3]).norm() < 1.0e-7
    slope = ((p[:, 1] - p[:, 0]) / 0.001 * n).sum()
    assert abs(float(slope) - 0.09) < 1.0e-7


def test_radius_bound_applies_only_to_root_and_preserves_terminal_taper():
    raw = torch.tensor(
        [[0.023, 0.017, 0.004], [0.019, 0.012, 0.004], [0.041, 0.024, 0.004]]
    )
    out = physical_radius(
        raw, torch.tensor([3.0, 0.01, 1.5]), torch.tensor([True, True, False])
    )
    np.testing.assert_allclose(out[:, 0], [0.024, 0.018, 0.052], rtol=1.0e-6)
    assert torch.equal(out[:, -1], raw[:, -1])
    with pytest.raises(ValueError):
        stencil(raw, 8)
    with pytest.raises(ValueError):
        transport(raw, stencil(raw[:, :2], 8))
