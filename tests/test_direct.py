"""Synthetic numerical and topology checks. No downloaded scenes or data."""

import numpy as np
import pytest

t = pytest.importorskip("torch")
pytest.importorskip("gsplat")
pytest.importorskip("embreex")

from gaussian_hair_groom.direct_fit import (
    direction_field,
    field_loss,
    optimize,
    project_solid,
    recover,
)
from gaussian_hair_groom.gaussians import densify, effective_rank
from gaussian_hair_groom.hair_splat import mip_filter, rasterize
from gaussian_hair_groom.strand_fit import (
    Solid,
    Strands,
    angular_loss,
    opacity_surgery,
    photometric,
    routed_backward,
)


@pytest.mark.parametrize("kernel", ["beta", "gaussian"])
def test_rgb_full_gradient(kernel):
    dtype = t.double
    z = t.tensor([4.0, 5.0], dtype=dtype)
    K = t.diag(t.tensor([5.0, 5.0, 1.0], dtype=dtype))
    a = t.tensor([[1.33, 1.45], [2.13, 1.25]], dtype=dtype)
    b = t.tensor([[4.88, 3.12], [1.73, 3.63]], dtype=dtype)

    def paint(a, b, s, rho, rgb):
        return rasterize(
            (a, b),
            (z, z),
            None,
            z,
            K,
            (6, 7),
            s,
            rho,
            rgb,
            kernel,
            depth_mode="midpoint",
            mip_variance=z * 0.005,
            backend="torch",
        )

    fixture = (a, b, z * 0.092, z * 0.09, t.full((2, 3), 0.38, dtype=dtype))
    assert t.autograd.gradcheck(
        paint, tuple(x.requires_grad_() for x in fixture), fast_mode=True
    )


def test_frustum_both_ends_invisible():
    a = t.tensor([[-12.0, 2.0, 2.0], [-3.0, 2.0, 2.0], [2.0, 2.0, 4.0]])
    b = t.tensor([[10.0, 2.0, 2.0], [-1.0, 2.0, 2.0], [2.0, 2.0, 3.0]])
    K = t.diag(t.tensor([2.0, 2.0, 1.0]))
    out = mip_filter(a, b, [(t.eye(4), K)], (4, 4))
    t.testing.assert_close(out, t.tensor([0.2, 0.0, 0.45]))


def test_gradient_routing():
    hair = t.full((1, 2, 3), 0.1, requires_grad=True)
    proxy = t.full_like(hair, 0.7, requires_grad=True)
    alpha = t.full((1, 2), 0.25, requires_grad=True)
    out = routed_backward(hair, alpha, proxy, t.tensor([[0.0, 1.0]]))
    t.testing.assert_close(out, hair + 0.75 * proxy)
    out.sum().backward()
    assert hair.grad[0, 0].count_nonzero() == 0 and hair.grad[0, 1].sum() == 3
    assert proxy.grad[0, 1].count_nonzero() == 0 and proxy.grad[0, 0].sum() == 2.25
    t.testing.assert_close(alpha.grad, t.tensor([[0.0, -2.1]]))


def test_ssim_and_angles():
    frame = t.rand(9, 9, 3)
    assert abs(photometric(frame, frame)) < 1.0e-6
    assert photometric(frame, frame * 0.2) > 0
    image = t.tensor([[[0.6, 0.0, 0.0, 0.0, 0.3, 0.0]]])
    angle = angular_loss(image, t.tensor([[[0.0, 1.0]]]), t.ones(1, 1))
    t.testing.assert_close(angle, t.tensor(np.pi / 4))


def test_other_owner_axes():
    x = t.tensor([[j, i * 0.1, 0.0] for i in range(10) for j in range(4)])
    s = Strands(x, t.arange(10).repeat_interleave(4))
    axes = direction_field(x, s, t.ones(len(x)))
    assert axes[:, 0].abs().sum() > 10
    assert field_loss(x[s.edge + 1] - x[s.edge], axes) < 1.0e-6
    one = Strands(x, t.zeros(len(x), dtype=t.long))
    assert not direction_field(x, one, t.ones(len(x))).any()


def test_opacity_interior_and_end():
    a = np.array([[0.5, 0.01, 0.7, 0.1], [0.3, 0.4, 0.01, 0.01]])
    length, gap = opacity_surgery(a)
    np.testing.assert_allclose(length, [1, 1 / 3])
    np.testing.assert_array_equal(np.where(gap), [[0], [1]])


def test_rank_and_live_adam_state():
    sizes = t.tensor([[1.0, 1.0, 1.0], [4.0, 0.01, 0.01]])
    rank = effective_rank(sizes)
    assert abs(rank[0] - 3) < 1.0e-5 and rank[1] < 1.01
    t.testing.assert_close(rank, effective_rank(50 * sizes))
    leaves = [
        t.zeros(3, 3),
        t.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
        t.tensor([[1.0, 0.0, 0.0], [-1.0, -1.0, -1.0], [0.0, 0.0, 0.0]]),
        t.tensor([0.0, 0.0, -10.0]),
        t.zeros(3, 3),
    ]
    opt = t.optim.Adam([{"params": [v.requires_grad_()]} for v in leaves])
    sum(v.square().sum() for v in leaves).backward()
    opt.step()
    m, event = densify(opt, t.ones(3), t.ones(3), 4, fraction=1)
    assert event == {"count": 4, "pruned": 1, "split": 1, "cloned": 1}
    t.testing.assert_close((1 - m[3].sigmoid()) ** 2, t.full((4,), 0.5))
    sum(v.square().sum() for v in m).backward()
    opt.step()
    assert all(opt.state[v]["exp_avg"].shape == v.shape for v in m)


def plane():
    solid = Solid.__new__(Solid)
    solid.grid = np.broadcast_to(
        np.arange(9, dtype="f4")[:, None, None] - 4, (9, 9, 9)
    ).copy()
    solid.step = 1.0
    solid.low = np.array([-4.0, -4.0, 0.0])
    solid.floor = None
    return solid.to("cpu")


def test_projection_keeps_roots():
    points = t.tensor([[0.0, 0.0, 1.0], [-0.2, 0.0, 1.0]])
    _, _, failed = project_solid(
        points, plane(), t.full((2,), 0.27), t.tensor([True, False])
    )
    assert not failed.any()
    t.testing.assert_close(points[:, 0], t.tensor([0.0, 0.27]))


def test_connected_direct_step_and_topology(tmp_path):
    class Volume:
        density = support = None

        def lookup(self, f, p):
            return np.ones(len(p))

    p = np.array(
        [[[x, y, 4.0] for y in np.linspace(-1, 1, 7)] for x in (1.0, 2.0, 2.5)], "f4"
    )
    data = {
        "points": p,
        "radii": np.full((3, 7), 0.04),
        "colors": np.full((3, 3), 0.028),
        "parent": np.arange(3),
    }
    mask = np.ones((14, 14), "f4")
    view = {
        "K": np.array([[6.0, 0, 7], [0, 6, 7], [0, 0, 1]], "f4"),
        "W": np.eye(4, dtype="f4"),
        "matte": mask,
        "depth": mask * 9,
        "rgb": np.full((14, 14, 3), 55, "u1"),
        "away": mask * 0,
        "weight": mask * 0.5,
        "axis": np.dstack([mask, mask * 0]),
        "cell": np.zeros_like(mask, dtype="i4"),
    }
    out = tmp_path / "graph.npz"
    r = optimize(
        data,
        [view],
        Volume(),
        plane(),
        1,
        out,
        device="cpu",
        count=3,
        steps=3,
        interval=2,
        stations=7,
        knots=3,
    )
    assert len(r["events"]) == 1 and len(r["history"]) >= 2
    with np.load(out) as model:
        starts = np.r_[True, np.diff(model["owner"]) != 0]
        np.testing.assert_array_equal(model["points"][starts], p[model["ids"], 0])
        delta, _, _, _ = recover(model, 7)
        assert np.isfinite(delta).all() and np.abs(delta).max() > 0
        warm = dict(model)
    opts = {
        "device": "cpu",
        "count": 3,
        "steps": 2,
        "interval": 2,
        "stations": 7,
        "knots": 3,
        "warm": warm,
    }
    receipt = optimize(data, [view], Volume(), plane(), 1, out, **opts)
    assert receipt["visits"] == [2] and not receipt["events"]
    with np.load(out) as trained:
        np.testing.assert_array_equal(trained["owner"], warm["owner"])
        np.testing.assert_array_equal(trained["points"][starts], warm["points"][starts])
    from gaussian_hair_groom.direct_fit import fit_schedule

    budget = {
        "device": "cpu",
        "count": 3,
        "steps": 4,
        "freeze_steps": 2,
        "interval": 2,
        "stations": 7,
        "knots": 3,
    }
    schedule = fit_schedule(data, [view], Volume(), plane(), 1, out, **budget)
    assert schedule["visits"] == [4]
    assert not schedule["fixed"]["events"]
    warm["points"][0, 0] += 1
    with pytest.raises(ValueError, match="roots"):
        optimize(data, [view], Volume(), plane(), 1, out, **opts)


def test_continuous_first_edge_contact_is_not_a_seating_exception():
    from types import SimpleNamespace

    from gaussian_hair_groom.path_flux import Host

    # The first edge never leaves the skin within the permitted distance.
    # The return test alone sees no second hit.
    def query(v, t, p, r, seated=True):
        return np.full((len(p), p.shape[1] - 1), seated, dtype=bool)

    host = SimpleNamespace(
        vm=None,
        t=None,
        cell=np.array([0]),
        excluded=[],
        normals=lambda faces: np.array([[0.0, 1.0, 0.0]]),
        probe=SimpleNamespace(
            query=query, seat_contacts=lambda *args: (None, np.array([False]))
        ),
    )
    p = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]])
    assert Host.bad(host, p, np.full((1, 3), 0.04), np.array([0])).all()


def test_ribbon_edits_keep_attachment_and_rejections():
    from types import SimpleNamespace

    from gaussian_hair_groom.ribbons import separate

    host = SimpleNamespace(
        width=100.0,
        part=np.array([[0.0, 0.0], [10.0, 0.0]]),
        centers=np.zeros((1, 3)),
        side=lambda p: p[..., 0],
        bad=lambda p, r, f: f == 1,
    )
    seed = np.zeros((3, 21, 3), dtype="f4")
    seed[:, :, 0] = np.arange(21)
    g = {
        "points": seed.copy(),
        "parent": np.arange(3),
        "radii": np.full((3, 21), 0.04),
        "host": np.arange(3),
    }
    report = separate(host, g)
    assert report["accepted"] == 2 and not report["bank_sweep"]
    assert (g["radii"] > 0).all()
    np.testing.assert_array_equal(g["points"][:, 0], seed[:, 0])
    np.testing.assert_array_equal(g["points"][1], seed[1])
    assert not np.array_equal(g["points"][2], seed[2])
