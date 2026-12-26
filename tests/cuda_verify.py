"""Compare CUDA to the differentiable reference across partial tiles and buckets."""

import torch as t

from gaussian_hair_groom import error_volume as ev
from gaussian_hair_groom.hair_splat import Probe, rasterize


def verify_tiles():
    D = "cuda"
    print(t.cuda.get_device_name())
    t.manual_seed(479)
    N = 185
    a = 3 + 23 * t.rand(N, 2, device=D)
    b = a + 7 * t.randn_like(a)
    b[0] = a[0]
    z = 85 + 15 * t.rand(N, device=D)
    w = 0.12 + 0.42 * t.rand_like(z)
    rho = t.rand_like(z) * 0.37
    rgb = t.rand(N, 3, device=D)
    K = t.diag(t.tensor([120.0, 120.0, 1.0], device=D))
    theta = t.cat([a, b, w[:, None], rho[:, None], rgb], 1).requires_grad_()
    wall = t.full((33, 37), 115.0, device=D)
    wall[:14, :12] = 90

    def project(p, k, backend):
        return rasterize(
            (p[:, :2], p[:, 2:4]),
            (z, z),
            None,
            t.ones_like(z) * 3,
            K,
            wall.shape,
            p[:, 4],
            p[:, 5],
            p[:, 6:],
            k,
            wall,
            depth_mode="midpoint",
            softening=0.22,
            backend=backend,
        )

    out = {}
    for k in ("beta", "gaussian"):
        weight = t.randn(33, 37, 6, device=D)
        ys = []
        gs = []
        for method in ["torch", "tiles"]:
            y = project(theta, k, method)
            ys.append(y)
            gs.append(t.autograd.grad((y * weight).sum(), theta)[0])
        print(
            k,
            "fwd",
            float((ys[0] - ys[1]).abs().max().detach()),
            "bwd",
            (gs[0] - gs[1]).abs().amax(0).tolist(),
            "rel",
            float((gs[0] - gs[1]).norm() / gs[0].norm()),
        )
        diff = t.randn_like(theta)
        diff[0, :4] = 0
        diff /= diff.norm()
        eps = 0.003
        finite = (
            (
                project(theta.detach() + diff * eps, k, "tiles")
                - project(theta.detach() - diff * eps, k, "tiles")
            )
            * weight
        ).sum() / (2 * eps)
        actual = (gs[1] * diff).sum()
        print("finite", float(finite), float(actual))
        out[k] = {
            "max_forward": float((ys[0] - ys[1]).abs().max().detach()),
            "max_grad": float((gs[0] - gs[1]).abs().max()),
            "relative": float((gs[0] - gs[1]).norm() / gs[0].norm()),
            "finite": float(finite),
            "analytic": float(actual),
        }
        t.testing.assert_close(ys[0], ys[1], atol=2e-5, rtol=1e-4)
        t.testing.assert_close(gs[0], gs[1], atol=4e-4, rtol=2e-3)
        t.testing.assert_close(finite, actual, atol=0.01, rtol=0.02)
    return out


def verify_probe():
    """Depth moments, error sums and largest weights against the reference."""
    t.manual_seed(77)
    n, shape = 400, (52, 61)
    a = 60 * t.rand(n, 2, device="cuda")
    b = a + 9 * t.randn_like(a)
    z = 900 + 25 * t.rand(n, device="cuda")
    wall = t.full(shape, 960.0, device="cuda")
    wall[:20, :17] = 910
    K = t.diag(t.tensor([900.0, 900.0, 1.0], device="cuda"))
    error = t.rand(shape, device="cuda")
    found = []
    for backend in ("torch", "tiles"):
        probe = Probe()
        if backend == "torch":
            probe.error = error
        ends = a.clone().requires_grad_()
        image = rasterize(
            (ends, b),
            (z, z),
            None,
            t.full_like(z, 6.0),
            K,
            shape,
            t.full_like(z, 0.7),
            t.linspace(0.05, 0.9, n, device="cuda"),
            t.rand(n, device="cuda"),
            "beta",
            wall,
            depth_mode="midpoint",
            backend=backend,
            probe=probe,
        )
        probe.error = error
        image.sum().backward()
        found.append((probe.moments, probe.score))
    (m0, s0), (m1, s1) = found
    some = m0[..., 2] < 0.999
    out = {
        "depth": float((m0 - m1)[some][:, 0].abs().max()),
        "variance": float((m0 - m1)[some][:, 1].abs().max()),
        "transmittance": float((m0 - m1)[..., 2].abs().max()),
        "error_sum": float((s0 - s1)[:, 0].abs().max()),
        "largest": float((s0 - s1)[:, 1].abs().max()),
    }
    print(out)
    assert out["depth"] < 5e-3 and out["variance"] < 2e-2
    assert max(out["transmittance"], out["largest"]) < 1e-4
    assert out["error_sum"] < 2e-3
    return out


def verify_errors():
    """Native projection of the error density and its analytic gradients."""
    t.manual_seed(5)
    n, shape = 60, (70, 83)
    parts = [
        9 * t.randn(n, 3),
        t.randn(n, 4),
        0.4 * t.randn(n, 3) + 0.6,
        0.5 * t.randn(n) - 2,
    ]
    W = t.eye(4)
    W[2, 3] = 700.0
    K = t.tensor([[900.0, 0.0, 41.0], [0.0, 910.0, 36.0], [0.0, 0.0, 1.0]])
    moments = t.stack(
        (
            700 + 6 * t.rand(shape),
            2 * t.rand(shape),
            t.linspace(0, 1, shape[1]).expand(shape),
        ),
        -1,
    )
    wall = t.full(shape, 712.0)
    weight, out = t.randn(shape), {}
    for kind in ("gaussian", "epanechnikov"):
        result = []
        for device, dtype in (("cpu", t.float64), ("cuda", t.float32)):
            send = lambda x, d=device, f=dtype: x.to(d, f)
            leaves = [send(p).requires_grad_() for p in parts]
            image = ev.project(
                ev.Ellipsoids(*leaves),
                send(W),
                send(K),
                shape,
                send(moments),
                send(wall),
                kind=kind,
            )
            grads = t.autograd.grad((image * send(weight)).sum(), leaves)
            result.append((image.detach().cpu(), [g.cpu().double() for g in grads]))
        (i0, g0), (i1, g1) = result
        out[kind] = {
            "image": float((i0 - i1).abs().max() / i0.max()),
            "gradients": [
                float((x - y).norm() / x.norm()) for x, y in zip(g0, g1, strict=True)
            ],
        }
        print(kind, out[kind])
        assert out[kind]["image"] < 1e-3 and max(out[kind]["gradients"]) < 1e-2
    return out


if __name__ == "__main__":
    print(verify_tiles())
    print(verify_probe())
    print(verify_errors())
