"""Use bare skin as a light meter for the studio.

Hair alone cannot tell dark pigment from dim light. The head mesh gives the
shape under every bare skin pixel and skin reflectance varies little, so the
shading of the face fixes both the level and the direction of the light. Each
surface point is read from many cameras and only the median is kept, which
tolerates generated footage whose shading drifts from view to view.
"""

import numpy as np
import torch

from .fiber_light import light_basis

# Linear diffuse reflectance of light to medium skin.
SKIN = (0.50, 0.33, 0.25)


def linear(rgb):
    x = np.asarray(rgb, dtype=float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def sphere(count=512):
    """Even directions from a golden spiral."""
    i = np.arange(count) + 0.5
    y = 1 - 2 * i / count
    turn = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - y * y)
    return np.stack((r * np.cos(turn), y, r * np.sin(turn)), 1)


def readings(views, vertices, triangles, *, count=4000, least=4, seed=77):
    """Median linear color and spread of visible bare surface points."""
    import cv2

    tri = vertices[triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(
        len(tri), min(count, len(tri)), replace=False, p=size / size.sum()
    )
    x, normal = tri[pick].mean(1), cross[pick] / size[pick, None].clip(1e-9)
    found = np.full((len(views), len(pick), 3), np.nan)
    for row, v in enumerate(views):
        w, k = v["W"], v["K"]
        q = x @ w[:3, :3].T + w[:3, 3]
        p = q @ k.T
        u = np.floor(p[:, :2] / p[:, 2:].clip(1e-3)).astype(int)
        h, b = v["depth"].shape
        hair = cv2.dilate((v["matte"] > 0.01).astype("u1"), np.ones((15, 15), "u1"))
        eye = -w[:3, :3].T @ w[:3, 3]
        ray = eye - x
        facing = (normal * ray).sum(1) / np.linalg.norm(ray, axis=1)
        ok = (q[:, 2] > 0) & (u >= 2).all(1) & (u[:, 0] < b - 2) & (u[:, 1] < h - 2)
        ok &= facing > 0.45
        i = np.flatnonzero(ok)
        c, r = u[i].T
        i = i[(hair[r, c] == 0) & (abs(v["depth"][r, c] - q[i, 2]) < 2.5)]
        c, r = u[i].T
        patch = v["rgb"][
            r[:, None, None] + np.arange(-1, 2)[:, None],
            c[:, None, None] + np.arange(-1, 2),
        ]
        found[row, i] = np.median(linear(patch).reshape(len(i), 9, 3), axis=1)
    seen = np.isfinite(found[:, :, 0]).sum(0)
    good = seen >= min(least, len(views))
    if not good.any():
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    color = np.nanmedian(found[:, good], axis=0)
    spread = np.nanmedian(abs(found[:, good] - color), axis=0).mean(1)
    # Eyes, brows and lips are not skin. Keep the common hue and brightness.
    log = np.log(color.clip(1e-4))
    chroma = log - log.mean(1, keepdims=True)
    off = np.linalg.norm(chroma - np.median(chroma, axis=0), axis=1)
    keep = (off < 0.32) & (color.max(1) < 0.97) & (color.min(1) > 0.004)
    return normal[good][keep], color[keep], spread[keep]


def backdrop(views, *, tint=0.18):
    """Hue of the studio light from a gray backdrop, or None if it is colored.

    Returns the log color of plain backdrop pixels with their mean removed.
    Skin differs in hue from person to person. A gray wall does not.
    """
    found = []
    for v in views:
        plain = (v["depth"] > 1e5) & (v["matte"] < 0.01)
        h, w = plain.shape
        plain[h // 3 :] = False
        if plain.sum() > 0.01 * h * w:
            found.append(np.median(linear(v["rgb"][plain]), axis=0))
    if not found:
        return None
    log = np.log(np.median(found, axis=0).clip(1e-3))
    hue = log - log.mean()
    return hue if np.ptp(hue) < tint else None


def meter(views, vertices, triangles, *, skin=SKIN, steps=260, count=4000):
    """Log-radiance harmonics of the studio, or None without enough skin.

    Returns 9 by 3 coefficients in the basis of the hair shader, plus the
    remaining relative error, which says how much to trust the reading.
    """
    normal, color, spread = readings(views, vertices, triangles, count=count)
    if len(normal) < 60:
        return None
    rays = sphere()
    basis = light_basis(torch.tensor(rays), torch.zeros(len(rays), dtype=torch.float64))
    cosine = torch.tensor((normal @ rays.T).clip(0) * 4 * np.pi / len(rays) / np.pi)
    target = torch.tensor(np.log(color.clip(1e-4)))
    trust = torch.tensor(1 / (0.05 + spread / color.mean(1).clip(1e-3)))
    trust = trust / trust.mean()
    log_skin = torch.tensor(np.log(skin))
    # Level first, then shape. Hair-side and back light are poorly seen.
    sh = torch.zeros((9, 3), dtype=torch.float64)
    sh[0] = (target - log_skin).median(0).values
    sh.requires_grad_()
    solver = torch.optim.Adam([sh], lr=0.05)
    for step in range(steps):
        solver.zero_grad()
        shade = (cosine @ (basis @ sh).clamp(-9, 6).exp()).clamp_min(1e-5).log()
        miss = shade + log_skin - target
        robust = (miss.square() + 0.0025).sqrt() - 0.05
        colored = sh - sh.mean(1, keepdim=True)
        loss = (robust * trust[:, None]).mean() + 0.02 * sh[1:4].square().mean()
        loss = loss + 0.09 * sh[4:].square().mean()
        (loss + 0.05 * colored[1:].square().mean()).backward()
        solver.param_groups[0]["lr"] = 0.05 * (1 - 0.8 * step / steps)
        solver.step()
    error = float(miss.detach().abs().median())
    sh = sh.detach().numpy()
    hue = backdrop(views)
    if hue is not None:
        own = np.log(exposure(sh))
        sh[0] += (hue - own + own.mean()) / float(basis[0, 0])
    return sh.astype("f"), error


def exposure(sh, count=512):
    """Mean radiance over the sphere, per channel."""
    rays = sphere(count)
    basis = light_basis(torch.tensor(rays), torch.zeros(count, dtype=torch.float64))
    light = (basis @ torch.as_tensor(np.asarray(sh), dtype=torch.float64)).exp()
    return light.mean(0).numpy()
