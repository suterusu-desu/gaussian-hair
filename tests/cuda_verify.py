"""Compare CUDA to the differentiable reference across partial tiles and buckets."""

import torch as t

from curvilinear_groom.hair_splat import rasterize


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


if __name__ == "__main__":
    print(verify_tiles())
