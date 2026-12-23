"""Generate a procedural copper bob, cameras and sparse 2D training annotations."""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from curvilinear_groom.hair_groom import scatter
from curvilinear_groom.hair_volume import project


def head(folder):
    meshes = []

    def ellipsoid(pos, scale, sub=3):
        m = trimesh.creation.icosphere(subdivisions=sub)
        m.vertices = m.vertices * scale + pos
        meshes.append(m)
        return m

    m = ellipsoid([0, 0, 0], [73, 106, 90], 5)
    x, y, z = m.vertices.T
    # Gently taper the jaw and model brow, sockets, bridge, lip and chin relief.
    x *= 1 - 0.18 * np.clip(y / 96, 0, 1) ** 1.5

    def bump(cx, cy, w, h):
        return np.exp(-(((abs(x) - cx) / w) ** 2) - ((y - cy) / h) ** 2)

    z -= (z < 0) * (
        6 * bump(30, -12, 24, 9)
        - 8 * bump(30, 1, 17, 9)
        + 11 * bump(0, 12, 9, 25)
        + 15 * bump(0, 27, 11, 8)
        + 6 * bump(0, 54, 21, 6)
        - 3 * bump(0, 55, 22, 1.8)
        + 16 * bump(0, 82, 25, 16)
    )
    mask = y < np.interp(z, [-90, -55, -16, 28, 90], [-64, -47, -29, -17, 36])
    for side in [-1, 1]:
        ear = ellipsoid([side * 71, 14, 2], [10, 28, 15])
        ear.vertices[:, 0] -= (
            side
            * 6
            * np.exp(
                -(((ear.vertices[:, 1] - 11) / 19) ** 2)
                - (ear.vertices[:, 2] / 10) ** 2
            )
        )
    ellipsoid([0, 129, 29], [43, 96, 46])
    ellipsoid([0, 217, 28], [184, 52, 85])
    surface = trimesh.util.concatenate(meshes)
    n = len(surface.vertices)
    np.savez(
        folder / "head.npz",
        vertices=np.asarray(surface.vertices),
        triangles=surface.faces,
        scalp=np.pad(mask, (0, n - len(mask))),
        exclude=np.arange(n) >= len(mask),
    )


def locks(theta, layer, t, phase):
    # Great-circle sweeps from an off-centre part into asymmetric shoulder waves.
    a = abs(theta)
    sign = np.sign(theta)
    s = (a - 0.83) / (np.pi - 0.83)
    x = -18 + sign * (2 + layer * 29) + 6 * s
    z = -64 + 125 * s
    root = np.stack([x / 73, -np.sqrt(1 - (x / 73) ** 2 - (z / 90) ** 2), z / 90], -1)
    end = np.stack([np.sin(theta), 0 * theta, -np.cos(theta)], -1)
    angle = np.arccos((root * end).sum(-1))
    upper = angle * 97
    drop = 120 + 21 * np.sin(np.pi * s) + 16 * layer + 6 * sign + 6 * np.sin(phase)
    length = (upper + drop) * t
    u = np.minimum(1, length / upper)
    v = np.maximum(0, length - upper)
    arc = (
        root * np.sin((1 - u) * angle)[..., None] + end * np.sin(u * angle)[..., None]
    ) / np.sin(angle)[..., None]
    spread = (1 - np.exp(-length / 23)) * (17 - 10 * layer + 4 * np.cos(phase) + 6 * u)
    p = arc * (np.array([73, 106, 90]) + spread[..., None])
    p[:, :, 1] += v
    bend = 0.5 - 0.5 * np.cos(np.pi * np.minimum(v / 44, 1))
    wave = (7 * np.sin(v / 18 + phase) + 0.058 * v - 12 * (v / drop) ** 6) * bend
    p += end * wave[..., None]
    p[:, :, 0] += sign * (5 * np.sin(0.060 * v + phase) + 6 * np.sin(3 * s)) * bend
    p[:, :, 2] += 5 * np.cos(0.059 * v + phase) * bend
    return p


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    head(folder)
    rng = np.random.default_rng(197)
    n, k = 24576, 64
    theta = rng.uniform(0.83, np.pi, (n, 1)) * rng.choice([-1, 1], (n, 1))
    layer = rng.uniform(0, 1, (n, 1))
    phase = theta * 6 + layer * 1.5 + rng.normal(0, 0.15, (n, 1))
    t = np.linspace(0, 1, k)[None, :]
    p = locks(theta, layer, t * rng.normal(1, 0.021, (n, 1)), phase)
    p += scatter(p, rng, rng.uniform(0.35, 1.6, (n, 1, 1)), 1.6) + scatter(
        p, rng, 0.28, 6
    )
    c = np.array([0.31, 0.078, 0.023]) * rng.lognormal(0, 0.34, (n, 1))
    r = rng.uniform(0.038, 0.055, (n, 1)) * (1 - 0.89 * t**5)
    np.savez(
        folder / "reference.npz",
        points=p.reshape(-1, 3).astype("f4"),
        colors=c.astype("f4"),
        radii=r.ravel().astype("f4"),
        offsets=np.arange(n + 1) * k,
    )
    train = [(j * 30, 7) for j in range(12)] + [(15 + j * 60, 46) for j in range(6)]
    hold = [(9, 12), (-62, 18), (156, 27), (39, 56)]
    W = []
    for az, el in train + hold:
        a, e = np.deg2rad([az, el])
        f = np.array([-np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        right = np.array([np.cos(a), 0, np.sin(a)])
        R = np.stack([right, np.cross(f, right), f])
        w = np.eye(4)
        w[:3, :3] = R
        w[:3, 3] = [0, 0, 920] - R @ np.array([0, 21, 0])
        W.append(w)
    K = np.tile(
        np.array([[1080.0, 0, 224], [0, 1080.0, 224], [0, 0, 1]]), (len(W), 1, 1)
    )
    np.savez(folder / "cameras.npz", W=W, K=K)
    # Simulate sparse manual marks. Only noisy integer image coordinates
    # from training cameras leave the annotation step, never depth.
    traces = {}
    for side in [-1, 1]:
        for a in np.linspace(0.85, 3.115, 47):
            i = round(side * a * 6 / np.pi) % 12
            for layer in [0.06, 0.47]:
                q = locks(
                    np.array([[side * a]]),
                    np.array([[layer]]),
                    np.linspace(0.095, 1, 15)[None],
                    np.array([[side * a * 6 + layer * 1.5]]),
                )[0]
                uv, _ = project(q, W[i], K[i])
                traces.setdefault(str(i), []).append(
                    [
                        2.35,
                        *np.rint(uv + rng.normal(0, 0.65, uv.shape))
                        .astype(int)
                        .ravel()
                        .tolist(),
                    ]
                )
    config = {
        "mesh": "head.npz",
        "training_frames": "rgb.npy",
        "mattes": "matte.npy",
        "matte_mode": "supplied",
        "scene_npz": "cameras.npz",
        "train": list(range(len(train))),
        "hold": list(range(len(train), len(W))),
        "bounds": {
            "height_by_z": [[-90, -60], [-55, -43], [-16, -25], [28, -12], [90, 40]],
            "part_x_by_z": [[-65, -18], [0, -15], [62, -12]],
            "width": 4.5,
        },
        "style": {"part_fraction": 0.33, "color": [0.31, 0.078, 0.023]},
        "strokes": traces,
        "steps": 110,
        "size": 128,
        "bundles": 4700,
        "copies": 10,
    }
    (folder / "capture.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
