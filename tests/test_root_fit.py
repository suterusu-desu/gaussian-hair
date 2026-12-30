"""Differentiation through two optical exposures and foreground witnesses."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from gaussian_hair_groom.follicle_field import (
    departure,
    physical_radius,
    stencil,
    tangent_patch,
    transport,
)
from gaussian_hair_groom.root_fit import (
    allocation_loss,
    fit_distribution,
    line_measure,
    observation,
    partial_transmission,
    render_allocation,
)
from gaussian_hair_groom.scalp_uv import sphere_dir_to_uv


def projected_field(params):
    q = params.new_tensor(
        [
            [
                [-1.11, -0.431, 5.16],
                [-0.28, -0.62, 5.22],
                [0.77, -0.5, 5.78],
                [1.14, 0.24, 6.19],
            ],
            [
                [-1.23, 0.28, 5.63],
                [-0.54, 0.17, 6.1],
                [0.34, 0.55, 5.70],
                [1.26, 0.72, 5.47],
            ],
        ]
    )
    v = {
        "K": q.new_tensor([[31, 0, 12], [0, 31, 11], [0, 0, 1]]),
        "W": torch.eye(4, device=q.device, dtype=q.dtype),
        "depth": q.new_full((22, 24), 7.0),
    }
    uv = params.new_tensor(sphere_dir_to_uv(q[:, 0].cpu().numpy()))
    n = torch.nn.functional.normalize(q[:, 0])
    arc = torch.nn.functional.pad(q.diff(dim=1).norm(dim=2).cumsum(1), (1, 0))
    f = transport(params, stencil(uv, len(params)))
    d = tangent_patch(q[:, 0], n, q.new_zeros(3), uv, f.offset)
    p = departure(q, n, arc, d, f.launch)
    r = physical_radius(
        q.new_full(arc.shape, 0.033),
        f.radius,
        torch.zeros(2, device=q.device, dtype=torch.bool),
    )
    edges = torch.tensor([0, 1, 2, 4, 5, 6], device=q.device)
    m = f.mass / f.mass.mean()
    return render_allocation(p, r, m, arc, v, edges)


def test_gradcheck_through_screen_coverage_and_root_steering():
    param = (
        0.05
        * torch.randn(
            (6, 6, 5), dtype=torch.double, generator=torch.Generator().manual_seed(63)
        )
    ).requires_grad_()

    def stat(x):
        im = projected_field(x)
        return im.square().sum((0, 1))

    assert torch.autograd.gradcheck(stat, (param,), fast_mode=True, atol=3.0e-5)
    grad = torch.autograd.grad(stat(param).sum(), param)[0]
    assert (grad.abs().sum((0, 1)) > 1.0e-7).all()


def test_bracketed_opacity_target_and_occluded_witnesses():
    evidence = torch.ones((16, 20, 3))
    evidence[..., 0] = 0.81
    view = {
        "axis": torch.zeros((16, 20, 2)),
        "weight": torch.ones((16, 20)),
        "evidence": evidence,
    }
    ref = torch.zeros((16, 20, 4))
    ref[..., 0] = 0.81
    assert allocation_loss(ref, view)[:3].abs().max() == 0
    ref[..., 0] = 1 - (1 - 0.81) ** 0.22
    assert partial_transmission(ref, view, 0.22) < 1.0e-12
    ref[..., 0] = 1
    assert partial_transmission(ref, view, 0.22) > 0.1
    v = {
        "W": np.eye(4),
        "K": np.eye(3),
        "depth": np.ones((16, 20)),
        "rgb": np.full((16, 20, 3), 148, "u1"),
        "matte": np.ones((16, 20)),
    }
    points = np.array([[10.0, 10.0, 9.0]])
    opacity, mask, seam = observation(v, (points, points), np.array([0, 0, 3]))
    assert mask.max() == seam.max() == 0 and opacity.min() == 1


def test_seam_marginal_limits_local_holes_but_keeps_gradients():
    host = SimpleNamespace(
        part=np.array([[0, 0], [80, 0]]), center=np.zeros(3), side=lambda x: x[:, 0]
    )
    x = np.column_stack((np.tile([-1, 1], 70), -np.ones(140), np.linspace(0, 80, 140)))
    q = torch.tensor(x[:, None], requires_grad=True)
    r = q.new_full((140, 1), 0.037)
    m = q.new_ones(140)
    fn = line_measure(host, q, r, x, torch.as_tensor)
    sparse = m.clone()
    sparse[46:66] = 0.3
    rms = fn(q, r, sparse)
    assert rms > fn(q, r, m)
    assert torch.autograd.grad(rms, q)[0].norm() > 0


def test_cpu_transport_visits_every_training_camera_and_moves():
    n = 19
    x = np.linspace(-1, 1, n)
    y = np.linspace(0, 0.43, 10)
    p = np.empty((n, 10, 3), "f")
    p[:, :, 0] = x[:, None] + y
    p[:, :, 1] = -0.3 - y
    p[:, :, 2] = 5.0 + 0.5 * y
    g = {
        "points": p,
        "host": np.arange(n),
        "radii": np.full((n, 10), 0.03),
        "fine": np.zeros(n, bool),
    }
    host = SimpleNamespace(
        part=np.array([[1, 0], [10, 0]]),
        center=np.array([0.0, 0.0, 5.4]),
        width=3.0,
        side=lambda x: x[:, 0],
        normals=lambda ids: np.broadcast_to([0.0, 0.0, 1.0], (len(ids), 3)).copy(),
    )
    chart = SimpleNamespace(center=np.zeros(3), edge=cKDTree(p[:, 0]))
    mat = np.zeros((16, 18), "f")
    mat[:6] = 1
    v = {
        "W": np.eye(4),
        "K": np.array([[22.0, 0, 9], [0, 22.0, 8], [0, 0, 1]]),
        "depth": mat + 7,
        "rgb": np.full((16, 18, 3), 120, "u1"),
        "matte": mat,
        "weight": 0.7 * mat,
        "axis": np.stack([mat, mat * 0], -1),
    }
    state, summary = fit_distribution(
        g, host, chart, [v] * 9, device="cpu", resolution=8, steps=2
    )
    assert summary["cameras"] == 9 and state["visits"].sum() == 16
    assert np.all(np.abs(state["coefficients"]).max((0, 1)) > 0)
    assert summary["min_jacobian"] > 0.14
    # The same orbit visits with a calibrated close-up must change the
    # learned physical distribution, without adding a new orbit row.
    macros = [dict(v, matte=1 - mat, sensor="nape", camera_share=1.0, origin=(31, 9))]
    fitted, stats = fit_distribution(
        g, host, chart, [v] * 9, device="cpu", resolution=8, steps=2, details=macros
    )
    np.testing.assert_array_equal(fitted["visits"], state["visits"])
    assert stats["stills"] == [{"sensor": "nape", "origin": [31, 9], "visits": 2}]
    assert np.abs(fitted["coefficients"] - state["coefficients"]).max() > 1e-5
    fitted, _ = fit_distribution(
        g, host, chart, [v] * 9, device="cpu", resolution=8, steps=2, details=macros * 2
    )
    np.testing.assert_array_equal(fitted["visits"], state["visits"])
    for cfg in (
        {"steps": 0},
        {"resolution": 4},
        {"random_seed": -1},
        {"samples": -3},
        {"batch": 1},
    ):
        with pytest.raises(ValueError):
            fit_distribution(g, host, chart, [v] * 9, device="cpu", **cfg)
