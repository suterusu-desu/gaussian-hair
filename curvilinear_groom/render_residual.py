"""Measure how the fast rasterizer differs from a path tracer on one groom.

Render the same strands under the same fitted light from a few cameras in both.
Fine contrast and brightness differ by a small, stable amount, because the
rasterizer has no real shadows between single fibers. Fitting then compares
photographs with the rasterizer plus this correction. The same few pictures show
how far the pigment is off once light really scatters. No network is involved.
"""

import shutil

import numpy as np
import torch

from . import eye_scores as eye
from .fiber_finish import decode, prepare, render
from .fiber_light import light_basis
from .known_hair import render_views


def equirectangular(sh, height=128):
    """Fitted log-radiance harmonics as a sky image, bottom row first."""
    v = (np.arange(height) + 0.5) / height
    u = (np.arange(2 * height) + 0.5) / (2 * height)
    turn, rise = -2 * np.pi * (u[None] - 0.5), np.pi * (v[:, None] - 0.5)
    x = np.cos(turn) * np.cos(rise)
    y = np.sin(turn) * np.cos(rise)
    z = np.sin(rise) * np.ones_like(turn)
    # Renderer axes are right, back and up. Captures use right, down and back.
    rays = torch.tensor(np.stack((x, -z, y), -1).reshape(-1, 3), dtype=torch.float64)
    basis = light_basis(rays, torch.zeros(len(rays), dtype=torch.float64))
    light = (basis @ torch.tensor(np.asarray(sh), dtype=torch.float64)).clamp(-11, 7)
    return light.exp().numpy().reshape(height, 2 * height, 3).astype("f4")


def difference(a, b, mask):
    """Log ratio of fine contrast per band, of level, and the variety offset."""
    rows = []
    for rgb in (a, b):
        logs = eye.log_luminance(rgb)
        inside = mask.float()
        total = inside.sum()
        detail = (eye.contrast(logs, inside) + 1e-5).log()
        spread = eye.variety(eye.orientation(logs, inside), inside)
        rows.append(
            torch.cat(
                (
                    (detail * inside).sum((1, 2)) / total,
                    ((logs * inside).sum() / total)[None],
                    ((spread * inside).sum() / total)[None],
                )
            )
        )
    return (rows[0] - rows[1]).cpu().numpy()


KNOTS = 5


def hats(s, knots=KNOTS):
    """Piecewise linear weights of a root-to-tip position, spaced like the field."""
    at = s.clamp(0, 1).sqrt() * (knots - 1)
    return (1 - (at[..., None] - torch.arange(knots, device=s.device)).abs()).clamp_min(
        0
    )


def tone(rgb, mask, sigma=9.0, stride=9):
    """Local mean of linear color in log units, on a coarse grid."""
    m = mask.float()
    total = eye.blur(m, sigma)
    mean = eye.blur(decode(rgb).permute(2, 0, 1) * m, sigma) / total.clamp_min(1e-3)
    return (mean + 0.002).log()[:, ::stride, ::stride]


def solve_tone(slope, miss, *, ridge=1e-3, smooth=4e-3, limit=0.2, rounds=6):
    """Robust log change of each pigment knot that explains the color error.

    `slope` holds samples x channels x controls, `miss` samples x channels.
    One free exposure takes the common error, because the brightness of skin is
    only known to about a third. Returns the changes and that exposure.
    """
    n = slope.shape[2]
    a, b = slope.reshape(-1, n).double(), miss.reshape(-1).double()
    half = torch.eye(n // 2, dtype=a.dtype, device=a.device).diff(dim=0)
    zero = torch.zeros_like(half)
    bend = torch.cat((torch.cat((half, zero), 1), torch.cat((zero, half), 1)))
    prior = ridge * torch.eye(n + 1, dtype=a.dtype, device=a.device)
    prior[:n, :n] += smooth * bend.T @ bend
    prior[n, n] = 0.01 * ridge
    a = torch.cat((a, torch.ones_like(a[:, :1])), 1)
    x = torch.zeros(n + 1, dtype=a.dtype, device=a.device)
    for _ in range(rounds):
        r = (b - a @ x).abs()
        w = 1 / (r + 0.08)
        w = w / w.sum()
        x = torch.linalg.solve(a.T @ (w[:, None] * a) + prior, a.T @ (w * b))
    return x[:n].clamp(-limit, limit), float(x[n])


def shift_pigment(optics, change):
    """Apply a root-to-tip log change of both pigments to the fitted field."""
    lattice = np.array(optics["lattice"], copy=True)
    at = np.linspace(0, 1, len(lattice))
    for c, row in enumerate(np.asarray(change)):
        gain = np.exp(np.interp(at, np.linspace(0, 1, len(row)), row))
        lattice[..., c] *= gain[:, None, None].astype(lattice.dtype)
    return {**optics, "lattice": lattice}


@torch.no_grad()
def residual(
    job,
    blender,
    groom=None,
    optics=None,
    *,
    views=12,
    samples=256,
    stations=56,
    gray=0.62,
):
    """Path tracer minus rasterizer, averaged over sparse training cameras.

    Without a groom and its optics, use the saved result of the job.
    """
    from .config import load_mesh
    from .head_check import depths
    from .refine import load_curves, save_curves

    if not 4 <= views <= 32:
        raise ValueError("Use between 4 and 32 calibration cameras")
    rows = job.views(views)
    if groom is None:
        groom = load_curves(job.root / "groom.npz")
        with np.load(job.root / "rods" / "optics.npz") as a:
            optics = dict(a)
    sh, basis = optics["sh"], optics["basis"]
    h, w = job.capture.frames.shape[1:3]
    folder = job.root / "render-check"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    save_curves(folder / "groom.npz", groom)
    render_views(
        folder,
        job.root,
        job.meta,
        folder / "groom.npz",
        blender,
        (h, w),
        rows,
        samples=samples,
        gray=gray,
        mattes=True,
        environment=equirectangular(sh),
    )
    traced, mattes = (np.load(folder / f"{k}.npy") for k in ("rgb", "mattes"))
    shutil.rmtree(folder)
    shown = load_mesh(
        job.root / job.meta.get("body", job.meta["mesh"]),
        None,
        job.meta.get("mm_per_unit", 1),
    )
    depth = depths(shown["vertices"], shown["triangles"])

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=job.device)

    from .fiber_fit import display

    p, edges, radii, optical = prepare(groom, stations, job.device)
    points, optical = send(p).flatten(0, 1), optical(p)
    arc = np.pad(np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1), ((0, 0), (1, 0)))
    middle = (arc[:, 1:] + arc[:, :-1]) / (2 * arc[:, -1:]).clip(1e-6)
    share = hats(send(middle).flatten())
    found, slopes, misses = [], [], []
    for j, i in enumerate(rows):
        W, K = job.capture.W[i], job.capture.K[i]
        cam = {
            "W": send(W),
            "K": send(K),
            "depth": send(np.minimum(depth(W, K, (h, w)), 1e6)) + 0.45,
        }
        image = render(points, edges, radii, optical, cam, send(sh), send(basis))
        alpha = image[..., :1]
        rgb = display(image[..., 1:4]) + (1 - alpha) * gray
        solid = send(mattes[j]) / 255
        inside = -torch.nn.functional.max_pool2d(-solid[None, None], 7, 1, 3)[0, 0]
        mask = (inside > 0.9) & (alpha[..., 0] > 0.9)
        if mask.sum() < 8e-4 * h * w:
            continue
        found.append(difference(send(traced[j]) / 255, rgb, mask))
        # Color of the photograph against the path tracer, and how each knot of
        # the pigment moves it.
        matte = send(job.capture.observation(i)[1])
        both = mask & (matte > 0.9)
        if both.sum() < 8e-4 * h * w:
            continue
        keep = (eye.blur(both.float(), 9.0)[::9, ::9] > 0.6).flatten()
        photo = tone(send(job.capture.frames[i]) / 255, both)
        error = photo - tone(send(traced[j]) / 255, both)
        start, moved = tone(rgb, both), []
        for c in range(2):
            for k in range(KNOTS):
                changed = optical.clone()
                changed[:, c] *= (0.25 * share[:, k]).exp()
                other = render(
                    points, edges, radii, changed, cam, send(sh), send(basis)
                )
                other = display(other[..., 1:4]) + (1 - other[..., :1]) * gray
                moved.append((tone(other, both) - start) / 0.25)
        slopes.append(torch.stack(moved, -1).flatten(1, 2)[:, keep].transpose(0, 1))
        misses.append(error.flatten(1)[:, keep].T)
    if len(found) < 4:
        raise ValueError("Too little visible hair for calibration")
    found = np.stack(found)
    middle = np.median(found, axis=0)
    spread = np.median(abs(found - middle), axis=0)
    change, before, exposure = np.zeros((2, KNOTS)), None, 0.0
    if misses:
        slope, miss = torch.cat(slopes), torch.cat(misses)
        x, exposure = solve_tone(slope, miss)
        change = x.reshape(2, KNOTS).cpu().numpy()
        before = miss.median(0).values.tolist()
    return {
        "pigment": change.tolist(),
        "color_error": before,
        "exposure": exposure,
        "views": rows,
        "bias": middle[:-2].tolist(),
        "level": float(middle[-2]),
        "variety": float(middle[-1]),
        "spread": spread.tolist(),
    }
