"""Photometric polarity, phase continuity and differentiable three-level motion."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gaussian_hair_groom.ridge_maps import (
    hessian,
    hessian_kernel,
    observations,
    ridge_loss,
    steer,
)
from gaussian_hair_groom.rod_clusters import (
    classify,
    nearest_phase,
    ribbons,
    sheet_graph,
)
from gaussian_hair_groom.rod_hierarchy import (
    fit_hierarchy,
    hierarchy_motion,
    render_relief,
)


def stripes():
    x = torch.linspace(-1, 1, 67, dtype=torch.float64)
    y = torch.linspace(-1, 1, 61, dtype=x.dtype)
    z = 0.37 + 0.2 * (6 * torch.pi * (x[None] + 0.05 * y[:, None])).cos()
    return z


def test_signed_zero_dc_and_steering():
    value = stripes()
    kernel = hessian_kernel(value)
    assert hessian(torch.ones_like(value), kernel, 3).abs().max() < 1e-14
    xx = hessian(value, kernel, 1)
    dyad, positive, support = steer(xx)
    assert positive[30, 33] > 0 and positive[30, 39] < 0
    assert support[30, 33] > 0.9 and dyad[0, 30, 33] > 0.96
    negative = steer(-xx)
    torch.testing.assert_close(positive, -negative[1])
    torch.testing.assert_close(dyad, negative[0])
    rotated = steer(hessian(value.T, kernel, 1))
    torch.testing.assert_close(rotated[1], positive.T)
    torch.testing.assert_close(rotated[0][2], dyad[0].T)


def test_ridge_gradient_and_visibility():
    v = stripes()
    scales = (1, 2, 5)
    k = hessian_kernel(v)
    target = observations(v[..., None].expand(-1, -1, 3), torch.ones_like(v), k, scales)

    def cost(x):
        return ridge_loss(x, target, k, scales)

    lum = (v + 0.045).log()
    assert cost(lum).max() < 1e-16
    assert cost(-lum).mean() > 0.1
    assert torch.autograd.gradcheck(
        cost, (lum.roll(1, 1).requires_grad_(),), fast_mode=True
    )
    target = observations(
        v[..., None].expand(-1, -1, 3), torch.zeros_like(v), k, scales
    )
    assert cost(-lum).sum() == 0


def arcs():
    y = np.linspace(0, 64, 29, dtype="f")
    x = np.array([-5, -1, 0, 1, 3, 6], dtype="f")
    points = np.zeros((len(x), len(y), 3), "f")
    points[..., 0] = x[:, None]
    points[..., 1] = y
    points[..., 2] = 30
    return points


def test_turning_lock_identity_and_section():
    p = arcs()
    p[3:, :, 1] *= -1
    index, best = classify(p, 2)
    assert index[0] == index[2] != index[3] == index[5]
    np.testing.assert_array_equal(index[best], np.arange(2))
    other, wt = sheet_graph(p)
    assert not wt[index[other] != index[:, None]].any()
    np.testing.assert_allclose(wt.sum(1), 1, atol=1e-6)
    p = arcs()
    u, x = ribbons(
        p, np.zeros(3), np.zeros(6, int), np.array([2]), np.array([10], "f"), True
    )
    assert (np.diff(u, axis=1) >= 0).all()
    assert (x[0, :, 0] > 0).all() and (x[-1, :, 0] < 0).all()
    assert np.all(x[2, :, 2] > x[0, :, 2])
    assert (np.diff(nearest_phase(p, np.flip(p, 1)), axis=1) >= 0).all()
    assert len(classify(p[:1].repeat(5, axis=0), 4)[1]) == 1
    with pytest.raises(ValueError):
        classify(p, 0)


def test_hierarchy_gradients_and_root_clamp():
    rng = torch.Generator().manual_seed(73)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    index = torch.tensor([0, 0, 1])
    phase = torch.tensor([0, 0.4, 2, 2.6, 4], dtype=torch.float64).expand(3, 5)
    sheet = (
        torch.tensor([[0, 1], [1, 0], [2, 2]]),
        torch.full((3, 2), 0.5, dtype=torch.float64),
    )
    release = (phase / 4)[..., None]
    params = (rand(5, 4), index, phase, sheet, release, rand(3, 5, 3), 0.7, release)
    args = [p.requires_grad_() for p in (rand(2, 4, 3), rand(3, 4, 3), rand(2, 4, 1))]

    def displacement(*t):
        return hierarchy_motion(params, *t)

    out = displacement(*args)
    assert out[:, 0].abs().max() == 0
    assert torch.autograd.gradcheck(displacement, tuple(args), fast_mode=True)
    out.sum().backward()
    assert all(p.grad.norm() > 0 for p in args)


def test_projected_relief_backpropagates_to_both_endpoints():
    q = torch.tensor(
        [[-0.3, -0.47, 4], [0.7, 0.4, 4.2]], dtype=torch.float64, requires_grad=True
    )
    v = {
        "K": q.new_tensor([[15, 0, 8], [0, 15, 8], [0, 0, 1]]),
        "W": torch.eye(4, dtype=q.dtype),
        "depth": q.new_full((16, 16), 9),
    }

    def cost(p):
        img, out = render_relief(
            p,
            torch.tensor([0]),
            v,
            q.new_tensor([0, 0, 4]),
            q.new_tensor([0.3]),
            q.new_tensor([2]),
            q.new_tensor([0.1]),
        )
        return (out * img[..., 0]).sum()

    assert torch.autograd.gradcheck(cost, (q,), fast_mode=True)
    cost(q).backward()
    assert (q.grad.norm(dim=1) > 0).all()


def test_training_pool_and_unmoved_seats():
    p = arcs()[:3, :15].copy()
    p[:, :, 1] -= 16
    v = np.ones((40, 40), "f")
    cameras = [
        {
            "K": np.array([[27, 0, 20], [0, 27, 20], [0, 0, 1]], "f"),
            "W": np.eye(4, dtype="f"),
            "matte": np.pad(v[4:-4, 4:-4], 4),
            "depth": v * 50,
            "rgb": np.stack([v * 80] * 3, axis=-1).astype("u1"),
            "weight": v,
            "axis": np.dstack((-v, v * 0)),
        }
        for _ in range(9)
    ]

    class Empty:
        def to(self, device):
            return self

        def __call__(self, x):
            return x.new_ones(len(x)), torch.zeros_like(x)

    seed = {"feather": np.ones(3)}
    arg = p, seed, cameras, Empty(), np.array([0, 0, 25])
    y, state, report = fit_hierarchy(*arg, long=False, steps=2, count=2, device="cpu")
    assert min(report["visits"]) == 1 and sum(report["visits"]) == 16
    np.testing.assert_array_equal(y[:, 0], p[:, 0])
    assert np.isfinite(y).all() and state["micro"].any()
    assert 10 <= min(state["width"]) <= max(state["width"]) <= 18
    with pytest.raises(ValueError):
        fit_hierarchy(*arg, long=False, steps=0, device="cpu")


def test_surface_cues_cannot_pass_through_hair_or_body():
    from gaussian_hair_groom.ridge_relief import project_valleys

    pts = torch.tensor([[[0.0, 0.0, 7.0], [0.0, 0.0, 65.0]]])
    a = torch.ones(24, 24)
    t = torch.stack([a, a * 0, a * 0, a * 0.07, a])
    view = {
        "W": torch.eye(4),
        "K": torch.tensor([[45.0, 0.0, 12.0], [0.0, 45.0, 12.0], [0.0, 0.0, 1.0]]),
        "depth": a * 90,
        "matte": a,
        "target": [t] * 3,
        "scales": [1, 2, 4],
    }
    meas = project_valleys(pts, [view], 8)
    assert meas[0, 0, 2] < -0.05
    assert meas[0, 1].abs().max() < 1e-10
    view["depth"] = a * 3
    assert project_valleys(pts, [view], 8).abs().max() == 0


def test_release_cannot_turn_a_crown_into_a_curtain():
    from gaussian_hair_groom.ridge_relief import preserve_support, sculpt

    x = arcs()
    x[..., 0] += 100
    x[:, :, 1] *= 4
    d = preserve_support(x, np.ones_like(x), np.zeros(3), long=True)
    assert d[0, 0, 0] < 0.11 and d[0, -1, 0] > 0.99
    cues = np.ones((*x.shape[:2], 6), dtype="f")
    move = sculpt(x, cues, 1, long=True)
    assert np.allclose(move[:, 0], 0)
    assert abs(move[:, :, 1]).max() < 1e-4
    assert move[0, -1, 0] > 0


def test_outer_guard_respects_central_opening_and_releases_tips():
    from gaussian_hair_groom.ridge_relief import contour_guard

    mask = np.zeros((100, 100), "f")
    mask[:, 10:90] = 1
    mask[25:75, 40:60] = 0
    k = np.array([[100.0, 0, 50], [0.0, 100, 50], [0, 0, 1]])
    front = {"matte": mask, "W": np.eye(4), "K": k}
    q = np.zeros((3, 8, 3), "f")
    q[:, :, 2] = 100
    q[0, :, 0] = -38
    q[2, :, 1] = 175
    guard = contour_guard(q, np.zeros(3), [front])
    assert guard[0].max() == 0
    assert guard[1].min() == 1 and guard[2].min() == 1
    assert np.allclose(contour_guard(q, np.zeros(3), []), 1)


def test_volume_redistributes_root_sheet_without_pushing_up_a_loop():
    from gaussian_hair_groom.ridge_relief import support_sheet

    class Chart:
        center = np.zeros(3)
        reference = 1.0

        def sample(self, x):
            return np.broadcast_to([80.0, 1.0, 13.0, 1.0], (*x.shape[:-1], 4))

    p = arcs()[:2]
    p[:, :, 0] = p[:, :, 1] - 32
    p[:, :, 1] = -88
    p[:, :, 2] = 0
    p[0, :, 1] -= 12
    field = {
        "x": np.array([[0, -106.0, 0], [0, -108.0, 0]]),
        "opacity": np.array([0.8, 0.85]),
    }
    a = support_sheet(p, Chart(), field)
    np.testing.assert_array_equal(a[:, 0], p[:, 0])
    assert a[0, 14, 1] > p[0, 14, 1] + 1
    assert a[1, 14, 1] < p[1, 14, 1] - 1


def test_full_bundles_remain_available_for_failed_wisp_trials():
    from gaussian_hair_groom.rod_skin import trial_fibers

    rng = np.random.default_rng(53)
    want = np.zeros(48, int)
    occupied = np.zeros(48, bool)
    occupied[[0, 9]] = True
    owner, wisp = trial_fibers(want, occupied, np.ones(48), 8, 2, rng)
    assert wisp.all() and len(owner) >= 6 and len(owner) == len(np.unique(owner))
    assert not occupied[owner].any()
    assert not want.any()
    occupied[owner] = True
    owner, wisp = trial_fibers(want, occupied, np.ones(48), 8, 3, rng)
    assert not len(owner) and not len(wisp)
