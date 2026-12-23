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


def effective_rank(scales):
    """Effective covariance dimension, invariant to units and rotation."""
    probability = scales.square().clamp_min(1.0e-16)
    probability = probability / probability.sum(-1, keepdim=True)
    return (-(probability * probability.log()).sum(-1)).exp()


def rotation(q):
    """World columns of a scalar-first unit quaternion."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).view(-1, 3, 3)


@torch.no_grad()
def densify(optimizer, grad, seen, budget, *, fraction=0.2, prune=0.015, split_mm=0.8):
    """Clone compact high-gradient primitives, bisect broad ones, retire weak ones."""
    groups = optimizer.param_groups
    x, q, logsize, logit, color = [group["params"][0] for group in groups]
    alpha = logit.sigmoid()
    live = alpha >= prune
    if not live.any():
        live[alpha.argmax()] = True
    ids = torch.where(live)[0]
    if len(ids) > budget:
        raise ValueError("Population exceeds dense budget")
    value = grad / seen.clamp_min(1)
    candidates = torch.where(live & (seen > 0) & (value > 0))[0]
    number = min(budget - len(ids), int(len(ids) * fraction), len(candidates))
    chosen = candidates[value[candidates].topk(number).indices]
    old = torch.cat((ids, chosen))
    new = [v[old].clone() for v in (x, q, logsize, logit, color)]
    parent = torch.searchsorted(ids, chosen)
    child = torch.arange(len(ids), len(old), device=x.device)
    axis = logsize[chosen].argmax(-1)
    row = torch.arange(number, device=x.device)
    size = logsize[chosen][row, axis].exp()
    broad = size >= split_mm
    # Break symmetry even for compact clones. Preserve marginal variance
    # along the split direction by reducing the daughters' standard deviation.
    offset = torch.where(broad, 0.65, 0.12)
    displacement = rotation(q[chosen])[row, :, axis] * (size * offset)[:, None]
    new[0][parent] -= displacement
    new[0][child] += displacement
    for k in (parent, child):
        new[2][k, axis] += 0.5 * torch.log1p(-offset.square())
        new[3][k] = torch.logit(
            (1 - (1 - alpha[chosen]).sqrt()).clamp(1.0e-6, 1 - 1.0e-6)
        )
    for group, v in zip(groups, new, strict=True):
        prev = group["params"][0]
        state = optimizer.state.pop(prev, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in state:
                state[key] = state[key][old]
                state[key][child] = 0
                state[key][parent] = 0
        group["params"] = [v.requires_grad_()]
        optimizer.state[v] = state
    return new, {
        "count": len(old),
        "pruned": len(x) - len(ids),
        "split": int(broad.sum()),
        "cloned": int((~broad).sum()),
    }


def fit_dense(
    capture,
    train,
    mesh,
    path,
    *,
    steps=3000,
    count=24000,
    budget=250000,
    interval=150,
    erank=0.003,
    device="cuda",
):
    """Native-resolution hair-field fit through the public gsplat rasterizer.

    The rank prior is appropriate for hair-only captures. Fitting a mixed
    skin/hair field requires a class gate or setting erank to zero.
    """
    from gsplat import rasterization

    from .strand_fit import photometric

    if (
        steps < 1
        or not train
        or count < 1
        or budget < count
        or interval < 1
        or erank < 0
    ):
        raise ValueError("Invalid dense field configuration")
    if torch.device(device).type != "cuda":
        raise ValueError("The dense gsplat fit requires CUDA")
    subset = np.asarray(train)[
        np.linspace(0, len(train) - 1, min(len(train), 32), dtype=int)
    ]
    x, _ = seed(capture, subset, mesh, 128, count, device)
    n = len(x)
    rng = np.random.default_rng(887)

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    q = tensor(rng.normal(size=(n, 4)))
    logsize = tensor(np.broadcast_to(np.log([1.4, 0.7, 0.7]), (n, 3)).copy())
    model = [x, q, logsize, x.new_full((n,), -1.8), x.new_full((n, 3), -1.5)]
    opt = torch.optim.Adam(
        [
            {"params": [v.requires_grad_()], "lr": r}
            for v, r in zip(model, (0.036, 0.009, 0.017, 0.044, 0.032), strict=True)
        ],
        eps=1.0e-12,
    )
    depth = Depth(mesh)
    walls = {}
    history = []
    events = []
    queue = []
    for step in range(steps):
        if step % interval == 0:
            magnitude, seen = x.new_zeros((2, len(model[0])))
        if not queue:
            queue = rng.permutation(train).tolist()
        i = queue.pop()
        frame = capture.frames[i]
        h, w = frame.shape[:2]
        target = tensor(frame.astype("f4") / 255)
        matte = tensor(capture.observation(i)[1])
        W, K = tensor(capture.W[i]), tensor(capture.K[i])
        if len(W) == 3:
            W = torch.cat((W, tensor([[0, 0, 0, 1]])))
        if i not in walls:
            walls[i] = depth.zbuffer(capture.W[i], capture.K[i], (h, w)).astype("f4")
        wall = tensor(walls[i])
        x, q, logsize, logit, color = model
        with torch.no_grad():
            camera = x @ W[:3, :3].T + W[:3, 3]
            uv = camera @ K.T
            u, v = (uv[:, :2] / uv[:, 2:].clamp_min(0.001)).long().T
            visible = camera[:, 2] < wall[v.clamp(0, h - 1), u.clamp(0, w - 1)] + 0.5
        opt.zero_grad(set_to_none=True)
        scales = logsize.exp()
        eps = 0.14 - 0.07 * step / max(steps - 1, 1)
        rgb, alpha, info = rasterization(
            x,
            q,
            scales,
            logit.sigmoid() * visible,
            color.sigmoid(),
            W[None],
            K[None],
            w,
            h,
            packed=False,
            eps2d=eps,
        )
        info["means2d"].retain_grad()
        loss = (
            photometric(rgb[0], target * matte[..., None])
            + (alpha[0, ..., 0] - matte).abs().mean()
        )
        loss = loss + erank * (effective_rank(scales) - 1.35).clamp_min(0).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite dense fit")
        loss.backward()
        opt.step()
        with torch.no_grad():
            logsize.clamp_(-4, 2.3)
            q.copy_(torch.nn.functional.normalize(q, dim=-1))
            radii = info["radii"][0].reshape(len(x), -1)
            hit = (radii > 0).all(1) & visible
            magnitude += info["means2d"].grad[0].norm(dim=-1) * hit
            seen += hit
            history.append(float(loss))
            if (step + 1) % interval == 0 and step + 1 < 0.85 * steps:
                model, event = densify(opt, magnitude, seen, budget)
                events.append([step + 1, *event.values()])
    with torch.no_grad():
        basis = rotation(q) * logsize.exp()[:, None, :]
        cov = basis @ basis.transpose(1, 2)
        np.savez(
            path,
            x=x.detach().cpu().numpy(),
            cov=cov.cpu().numpy(),
            opacity=logit.sigmoid().cpu().numpy(),
            rgb=color.sigmoid().cpu().numpy(),
            train=train,
            history=history,
            events=events,
        )
