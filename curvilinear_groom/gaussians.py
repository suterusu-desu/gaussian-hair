"""Small CPU-capable anisotropic 3DGS fit from calibrated RGB and hair alpha.

Initialize by carving a volume around the supplied mesh. Optimize positions,
Cholesky factors, opacity and view-independent RGB by sparse alpha compositing.
"""

import cv2
import numpy as np
import torch
from gsplat.cuda._torch_impl import _persp_proj

from .hair_fit import Scalp
from .hair_splat import _footprint, composite
from .hair_volume import project
from .raycast import EmbreeScene, TriangleMesh


class Depth:
    zbuffer = Scalp.zbuffer

    def __init__(self, mesh):
        self.scene = EmbreeScene()
        self.handle = TriangleMesh(
            self.scene,
            np.ascontiguousarray(mesh["vertices"], "f4"),
            np.ascontiguousarray(mesh["triangles"], "i4"),
        )


def seed(capture, train, mesh, size, count, device):
    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    depth = Depth(mesh)
    v = mesh["vertices"]
    span = np.ptp(v, axis=0)
    center = (v.min(0) + v.max(0)) / 2
    half = np.maximum(span * 0.5, span.max() * 0.3) + span.max() * 0.18
    rng = np.random.default_rng(49)
    x = center + rng.uniform(-1, 1, (400000, 3)) * half
    good = np.zeros(len(x), int)
    miss = np.zeros(len(x), int)
    samples = []
    for i in train:
        W = capture.W[i]
        K = capture.K[i].astype(float)
        frame = capture.frames[i]
        K[:2] *= (size / np.array(frame.shape[1::-1]))[:, None]
        alpha = capture.observation(i)[1]
        target = np.dstack([alpha, frame.astype("f4") / 255 * alpha[..., None]])
        target = cv2.resize(target, (size, size), interpolation=cv2.INTER_AREA)
        z = depth.zbuffer(W, K, (size, size))
        uv, d = project(x, W, K)
        u, v = np.floor(uv).astype(int).T
        inside = (d > 0) & (u >= 0) & (v >= 0) & (u < size) & (v < size)
        u, v = u.clip(0, size - 1), v.clip(0, size - 1)
        visible = inside & (d < z[v, u] + 0.5)
        a = target[v, u, 0]
        good += visible & (a > 0.28)
        miss += visible & (a < 0.055)
        samples.append((tensor(W), tensor(K), tensor(z), tensor(target)))
    ids = np.where((miss == 0) & (good >= max(2, len(train) // 5)))[0]
    if len(ids) < 200:
        raise ValueError("Insufficient visual hull, check calibration and alpha")
    ids = rng.choice(ids, min(len(ids), count), replace=False)
    return tensor(x[ids]), samples


def render_field(x, cov, opacity, rgb, view):
    W, K, z, target = view
    size = len(z)
    R = W[:3, :3]
    camera = x @ R.T + W[:3, 3]
    uv, c = _persp_proj(camera[None], (R @ cov @ R.T)[None], K[None], size, size)
    uv = uv[0]
    c = c[0] + 0.13 * torch.eye(2, device=x.device)
    radius = 3 * torch.sqrt(c.diagonal(dim1=-1, dim2=-2).sum(-1))
    ids, idx, px = _footprint(uv, uv, radius, size, size)
    delta = px - uv[ids]
    a, b, d = c[:, 0, 0], c[:, 0, 1], c[:, 1, 1]
    dx, dy = delta.unbind(1)
    r2 = (d[ids] * dx**2 - 2 * b[ids] * dx * dy + a[ids] * dy**2) / (a * d - b * b)[ids]
    depth = camera[ids, 2]
    keep = (r2 < 9) & (depth > 0) & (depth < z.ravel()[idx])
    tau = -torch.log1p(-opacity[ids[keep]] * torch.exp(-0.5 * r2[keep]))
    color = torch.cat([torch.ones_like(rgb[:, :1]), rgb], 1)
    return composite(
        idx[keep], depth[keep], tau, color[ids[keep]], size * size
    ).reshape_as(target)


def fit_field(
    capture, train, mesh, path, steps=180, size=112, count=12500, device="cpu"
):
    x0, views = seed(capture, train, mesh, size, count, device)
    n = len(x0)
    x = x0.clone().requires_grad_()
    shape = x.new_zeros(n, 3, 3, requires_grad=True)
    alpha = x.new_full((n,), -1.25, requires_grad=True)
    shade = x.new_zeros(n, 3, requires_grad=True)
    solver = torch.optim.Adam(
        [
            {"params": [x], "lr": 0.22},
            {"params": [alpha, shade], "lr": 0.08},
            {"params": [shape], "lr": 0.044},
        ]
    )
    rng = np.random.default_rng(317)
    queue = []
    history = []
    for step in range(steps + 1):
        L = torch.eye(3, device=device) * 2.4 + 1.35 * shape.tanh().tril()
        cov = L @ L.transpose(1, 2)
        if not queue:
            queue = rng.permutation(len(views)).tolist()
        view = views[queue.pop()]
        pred = render_field(x, cov, alpha.sigmoid(), shade.sigmoid(), view)
        delta = (pred - view[-1]).abs()
        loss = (
            delta[..., 0].mean()
            + delta[..., 1:].mean()
            + 0.0003 * shape.square().mean()
            + 0.0001 * (x - x0).square().mean()
        )
        if not torch.isfinite(loss):
            raise ValueError("Unstable Gaussian fit")
        history.append(loss.item())
        if step % len(train) == 0:
            print("train", step, n, np.mean(history[-len(train) :]), flush=True)
        if step == steps:
            break
        solver.zero_grad()
        loss.backward()
        solver.step()

    def array(t):
        return t.detach().cpu().numpy()

    np.savez(
        path,
        x=array(x),
        cov=array(cov),
        opacity=array(alpha.sigmoid()),
        rgb=array(shade.sigmoid()),
        train=train,
        history=history,
    )
