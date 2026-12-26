"""Fit whole locks to the photographs.

A photograph shows where each lock runs, but one view cannot say how deep, and a
fit of single hairs averages the locks of all views into a smooth cap. Here every
lock keeps its hairs together and moves as one bundle. All training views pull on
its course at once: on the direction of its strands, on the pattern of lit ridges
and dark gaps between locks, and on the outline.
"""

import time

import numpy as np
import torch

from . import eye_scores as eye
from .face_frame import displace
from .fiber_finish import (
    camera,
    compare,
    decode,
    follow,
    point_spread,
    prepare,
    render,
)
from .fiber_fit import display
from .photo_locks import middles
from .rod_fit import camera_batches
from .rod_geometry import distances, spline_basis
from .view_sampling import representative_indices

TERMS = ("strands", "pattern", "direction", "contrast", "outline")
KNOTS = 10
REACH = 14.0


def ridges(logs, inside, px, *, fine=0.6, broad=3.0):
    """Lit ridges and dark gaps of locks, without strands and without shading.

    `fine` and `broad` are in mm. Local contrast is divided out, since the light
    of the photographs is only known roughly.
    """
    x = eye.fill(logs, inside)
    band = eye.blur(x, fine * px) - eye.blur(x, broad * px)
    size = eye.local_mean(band.square(), inside, 2 * broad * px)
    return band / (size + 1e-4).sqrt()


def pattern(image, cam, *, spread=0.0):
    """One minus the correlation of both pictures at the scale of locks."""
    alpha, matte = image[..., 0], cam["matte"].float()
    photo = cam["rgb"].float()
    behind = torch.lerp(cam["backdrop"].expand_as(photo), photo, 1 - matte[..., None])
    rgb = display(image[..., 1:4] + (1 - alpha[..., None]) * decode(behind))
    if spread:
        rgb = eye.blur(rgb.permute(2, 0, 1), spread).permute(1, 2, 0)
    inside = cam["inside"].float() * (alpha.detach() > 0.6)
    mine = ridges(eye.log_luminance(rgb.clamp(0, 1.5)), inside, cam["px"])
    alike = mine * cam["ridges"].float() * inside
    return 1 - alike.sum() / inside.sum().clamp_min(1)


def outline(image, cam):
    """Wrong amount of hair before backdrop and skin, sharp and at curl scale.

    A matte loses fine ends. Darkness before the backdrop still shows them.
    """
    goal = torch.maximum(cam["alpha"].float(), cam["matte"].float())
    miss = image[..., 0] - goal
    near = [eye.blur(miss, s * cam["px"]).abs().sum() for s in (0.4, 1.6)]
    return sum(near) / (cam["matte"].float().sum().clamp_min(1))


class Bundles:
    """Differentiable course of every lock and the place of each hair along it."""

    def __init__(self, points, lock, stations, device, *, hold=(4.0, 14.0)):
        n, k, _ = points.shape
        self.who, self.many = middles(points, lock)
        guide = points[self.who].astype(float)
        size = distances(guide).sum(1)
        at = np.linspace(0, k - 1, min(stations, k)).round().astype(int)
        arc = np.c_[np.zeros(n), distances(points.astype(float)).cumsum(1)][:, at]
        m = len(at)
        # Hairs of one lock feel the same push at the same distance from the root.
        place = arc / size[lock.clip(0), None].clip(1e-3) * (m - 1)
        place = place.clip(0, m - 1 - 1e-4)
        low = place.astype(int)

        def send(x, kind=torch.float32):
            return torch.as_tensor(x, dtype=kind, device=device)

        self.low, self.part = send(low, torch.int64), send(place - low)[..., None]
        self.lock = send(lock.clip(0), torch.int64)
        t = ((arc - hold[0]) / hold[1]).clip(0, 1)
        self.free = send(t * t * (3 - 2 * t) * (lock >= 0)[:, None])[..., None]
        self.basis = send(spline_basis(m, KNOTS))
        self.knots = send(np.zeros((len(self.who), KNOTS, 3))).requires_grad_()
        # Locks may close and open around their middle.
        self.pinch = send(np.zeros((len(self.who), KNOTS, 1))).requires_grad_()
        middle = send(guide[:, at])
        base = send(points[:, at].astype("f4"))
        self.beside = base - self.read(middle)

    def bent(self):
        size = self.knots.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        return self.knots * (REACH * torch.tanh(size / REACH) / size)

    def read(self, course):
        """Values of the lock at the place of every station of every hair."""
        a = course[self.lock[:, None], self.low]
        b = course[self.lock[:, None], self.low + 1]
        return torch.lerp(a, b, self.part)

    def shift(self):
        """Displacement of every station of every hair in mm."""
        values = torch.cat((self.bent(), 0.8 * torch.tanh(self.pinch)), 2)
        course = self.read(torch.einsum("sk,lkc->lsc", self.basis, values))
        return (course[..., :3] + course[..., 3:].expm1() * self.beside) * self.free


def fit_locks(
    groom,
    lock,
    host,
    optics,
    views,
    *,
    steps=160,
    batch=8,
    stations=44,
    weights=(30.0, 6.0, 3.0, 1.5, 12.0),
    lr=0.35,
    random_seed=733,
    device="cuda",
):
    """Move locks onto the photographed ones. Changes `groom`, returns a report."""
    start = time.monotonic()
    points, center = groom["points"], np.asarray(host.center, float)
    if lock.max() < 0:
        return {"locks": 0}

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    rng = np.random.default_rng(random_seed)
    base_np, edges, radii, optical_of = prepare(groom, stations, device)
    base, optical = send(base_np), optical_of(base_np)
    light, basis, scale = send(optics["sh"]), send(optics["basis"]), send(weights)
    bundles = Bundles(points, lock, stations, device)
    # Evidence of hundreds of views fills a graphics card. It waits in main memory.
    photos = []
    for view in views:
        cam = camera(view, send, center)
        inside = cam["inside"].float()
        logs = eye.log_luminance(cam["rgb"].float())
        cam["ridges"] = ridges(logs, inside, cam["px"]).half()
        photos.append({k: a.cpu() if torch.is_tensor(a) else a for k, a in cam.items()})
    pick = representative_indices(views, 24)
    spread = point_spread([views[j] for j in pick])
    solver = torch.optim.Adam(
        [{"params": [bundles.knots]}, {"params": [bundles.pinch]}], lr=lr, eps=1e-9
    )
    history = []
    for step, chosen in enumerate(camera_batches(len(views), batch, steps, rng)):
        solver.zero_grad(set_to_none=True)
        moved = bundles.shift()
        p = base + moved
        if step and step % 24 == 0:
            optical = optical_of(p.detach().cpu().numpy())
        leaf = p.detach().flatten(0, 1).requires_grad_()
        row = 0
        for j in chosen:
            cam = {
                k: a.to(device) if torch.is_tensor(a) else a
                for k, a in photos[j].items()
            }
            image = render(leaf, edges, radii, optical, cam, light, basis)
            every = compare(image, cam, spread=spread)
            terms = torch.stack(
                (
                    follow(leaf, edges, cam),
                    pattern(image, cam, spread=spread),
                    every[2],
                    every[0],
                    outline(image, cam),
                )
            )
            ((terms @ scale) * views[j].get("camera_share", 1.0) / batch).backward()
            row = row + terms.detach() / batch
        # The least change that explains the photographs, and no new wiggles.
        reg = 1.5e-4 * bundles.knots.square().sum(2).mean()
        reg = reg + 6e-4 * bundles.knots.diff(n=2, dim=1).square().sum(2).mean()
        reg = reg + 2e-3 * bundles.pinch.square().mean()
        torch.autograd.backward((p, reg), (leaf.grad.view_as(p), torch.ones_like(reg)))
        if step == 0:
            # Hidden locks have almost no gradient and must not random-walk.
            for group in solver.param_groups:
                size = float(group["params"][0].grad.square().mean().sqrt())
                group["eps"] = 0.25 * size
        t = step / steps
        rate = lr * min(1.0, 8 * t + 0.2) * (1 - 0.85 * t**2)
        for group, share in zip(solver.param_groups, (1.0, 0.25), strict=True):
            group["lr"] = share * rate
        solver.step()
        history.append(row.cpu().numpy())
        if step == 0 or (step + 1) % 32 == 0:
            now = np.mean(history[-16:], axis=0)
            print(
                "Locks",
                step + 1,
                dict(zip(TERMS, now.round(4).tolist(), strict=True)),
                f"{time.monotonic() - start:.0f}s",
                flush=True,
            )
    history = np.stack(history)
    if not np.isfinite(history).all():
        raise FloatingPointError("Unstable lock fit")
    # The same motion at every station of the saved hair.
    whole = Bundles(points, lock, points.shape[1], "cpu")
    with torch.no_grad():
        whole.knots.copy_(bundles.knots.cpu())
        whole.pinch.copy_(bundles.pinch.cpu())
        shift = whole.shift().numpy()
    rows = np.flatnonzero(lock >= 0)
    done = displace(groom, host, rows, shift[rows])
    ends = max(1, min(16, steps // 4))
    size = np.linalg.norm(shift[whole.who], axis=2).max(1)
    tight = (0.8 * torch.tanh(bundles.pinch.detach())).exp().cpu().numpy()
    return {
        "steps": steps,
        "locks": len(whole.who),
        "moved": int(done),
        "initial": dict(zip(TERMS, history[:ends].mean(0).tolist(), strict=True)),
        "final": dict(zip(TERMS, history[-ends:].mean(0).tolist(), strict=True)),
        "moved_mm": np.percentile(size, [50, 95]).tolist(),
        "width": np.percentile(tight, [5, 50, 95]).tolist(),
        "seconds": time.monotonic() - start,
    }
