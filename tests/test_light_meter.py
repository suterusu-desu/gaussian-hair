"""Bare skin must recover the level and direction of a known light."""

import numpy as np
import torch

from gaussian_hair_groom.fiber_light import light_basis
from gaussian_hair_groom.light_meter import SKIN, backdrop, exposure, meter, sphere


def shaded_ball(sh, drift, size=120):
    """Photographs of a diffuse ball under log-radiance harmonics."""
    import trimesh

    mesh = trimesh.creation.icosphere(4, 80)
    v, t = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    rays = sphere(800)
    basis = light_basis(torch.tensor(rays), torch.zeros(800, dtype=torch.float64))
    radiance = (basis @ torch.tensor(sh, dtype=torch.float64)).exp().numpy()
    yy, xx = np.mgrid[:size, :size]
    K = np.array([[420.0, 0, size / 2], [0, 420.0, size / 2], [0, 0, 1]])
    views = []
    for k, a in enumerate(np.linspace(0, 2 * np.pi, 17)[:-1]):
        c, s = np.cos(a), np.sin(a)
        W = np.eye(4)
        W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        W[2, 3] = 700
        d = np.stack(
            (
                (xx + 0.5 - size / 2) / 420,
                (yy + 0.5 - size / 2) / 420,
                np.ones((size, size)),
            ),
            -1,
        )
        b = -d[..., 2] * 700
        q = (d**2).sum(-1)
        root = b**2 - q * (700**2 - 80**2)
        hit = root > 0
        z = np.where(hit, (-b - np.sqrt(root.clip(0))) / q, 1e6)
        normal = (d * z[..., None] - [0, 0, 700]) / 80 @ W[:3, :3]
        shade = (normal @ rays.T).clip(0) @ radiance * 4 / len(rays)
        linear = np.where(hit[..., None], shade * SKIN * drift[k], 0.6).clip(0, 1)
        srgb = np.where(
            linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
        )
        views.append(
            {
                "W": W,
                "K": K,
                "rgb": (srgb * 255 + 0.5).astype("u1"),
                "depth": np.where(hit, z, 1e6),
                "matte": np.zeros((size, size)),
            }
        )
    return views, v, t


def test_meter_reads_a_known_studio_despite_one_faulty_camera():
    sh = np.zeros((9, 3))
    sh[0] = -0.4
    sh[1] = 0.5
    drift = np.ones(16)
    drift[3] = 2.0
    views, v, t = shaded_ball(sh, drift)
    found, error = meter(views, v, t)
    assert error < 0.05
    ratio = exposure(found) / exposure(sh)
    assert (abs(np.log(ratio)) < 0.12).all()
    assert found[1].mean() > 0.3
    assert abs(found[2:4].mean()) < 0.12


def test_hidden_skin_gives_no_reading():
    views, v, t = shaded_ball(np.zeros((9, 3)), np.ones(16))
    for view in views:
        view["matte"][:] = 1
    assert meter(views, v, t) is None


def test_gray_backdrop_sets_the_hue_of_the_light():
    def view(color):
        rgb = np.zeros((60, 60, 3), "u1") + np.uint8(color)
        rgb[25:] = [180, 90, 60]
        depth = np.full((60, 60), 1e6)
        depth[25:] = 300.0
        return {"rgb": rgb, "depth": depth, "matte": np.zeros((60, 60))}

    np.testing.assert_allclose(backdrop([view([200, 200, 200])]), 0, atol=1e-9)
    warm = backdrop([view([206, 200, 196])] * 3)
    assert warm[0] > 0.02 > -0.02 > warm[2] and abs(warm.sum()) < 1e-9
    assert backdrop([view([60, 200, 80])]) is None
    hidden = view([200, 200, 200])
    hidden["depth"][:] = 300.0
    assert backdrop([hidden]) is None
