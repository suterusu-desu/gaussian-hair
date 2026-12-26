import numpy as np
import torch

from gaussian_hair_groom.loose_locks import (
    displacements,
    grow,
    hook,
    propose,
    pursue,
)
from gaussian_hair_groom.rod_geometry import distances

CENTER = np.zeros(3)


def ball(count=160, stations=64, radius=60.0):
    """Locks that run from the crown over a ball to its lower half."""
    around = np.linspace(0, 2 * np.pi, count, endpoint=False)
    down = np.linspace(0.35, 1.9, stations)
    x = np.sin(down)[None] * np.cos(around)[:, None]
    z = np.sin(down)[None] * np.sin(around)[:, None]
    y = np.broadcast_to(-np.cos(down)[None], x.shape)
    return radius * np.stack((x, y, z), -1)


def orbit(count=24, size=200):
    K = np.array([[1.1 * size, 0, size / 2], [0, 1.1 * size, size / 2], [0, 0, 1]])
    cams = []
    for a in np.linspace(0, 2 * np.pi, count, endpoint=False):
        W = np.eye(4)
        W[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        W[2, 3] = 260
        cams.append(tuple(torch.tensor(m, dtype=torch.float32) for m in (W, K)))
    return cams, 1.1 * size / 260


def picture(p, cam, size=200, width=3.0):
    p = torch.tensor(p.reshape(-1, 3), dtype=torch.float32)
    c = p @ cam[0][:3, :3].T + cam[0][:3, 3]
    uv = ((c @ cam[1].T)[:, :2] / c[:, 2:]).round().long()
    ok = ((uv >= 0) & (uv < size)).all(1)
    out = torch.zeros(size, size)
    out[uv[ok, 1], uv[ok, 0]] = 1
    return grow(out, width)


def test_a_hook_keeps_length_root_and_direction_at_its_start():
    path = ball(8)
    n = len(path)
    q = hook(path, np.full(n, 40.0), np.full(n, 9.0), np.tile([0.0, 1, 0], (n, 1)))
    np.testing.assert_allclose(distances(q), distances(path), rtol=1e-9)
    arc = np.c_[np.zeros(n), distances(path).cumsum(1)]
    early = arc < 39
    np.testing.assert_allclose(q[early], path[early], atol=0.05)
    assert np.linalg.norm(q[:, -1] - path[:, -1], axis=1).min() > 5


def test_hooks_are_found_where_the_pictures_show_them():
    path = ball()
    found = propose(path, CENTER, np.random.default_rng(3), np.full(8, 60.0))
    ends = np.linalg.norm(found.points[:, :, -1], axis=2)
    true = np.arange(6, 160, 26)
    pick = ends[true].argmax(1)
    cams, px = orbit()
    own = [picture(path, c) for c in cams]
    extra = [
        torch.maximum(a, picture(found.points[true, pick], c))
        for a, c in zip(own, cams, strict=True)
    ]
    sky = [torch.ones(200, 200)] * len(cams)
    scale = [px] * len(cams)
    chosen = pursue(found, cams, extra, own, sky, scale)
    rows = np.flatnonzero(chosen >= 0)
    assert len(true) <= len(rows) < 0.3 * len(path)
    # Almost everything that was hidden from the render is now explained, and
    # nothing covers backdrop that the pictures show empty.
    move, part = displacements(path.astype("f"), found, chosen)
    after = [picture(path + move, c) for c in cams]
    before = np.mean(
        [float((e - o).clamp_min(0).sum()) for e, o in zip(extra, own, strict=True)]
    )
    left = np.mean(
        [float((e - a).clamp_min(0).sum()) for e, a in zip(extra, after, strict=True)]
    )
    wrong = np.mean(
        [
            float((a - grow(e, 3)).clamp_min(0).sum())
            for e, a in zip(extra, after, strict=True)
        ]
    )
    assert left < 0.35 * before
    assert wrong < 0.15 * before
    assert (part[rows, -1] > 0.5).all() and (part[:, 0] == 0).all()
    assert not move[chosen < 0].any()


def test_no_hooks_without_evidence():
    path = ball()
    found = propose(path, CENTER, np.random.default_rng(3), np.full(8, 60.0))
    cams, px = orbit()
    own = [picture(path, c) for c in cams]
    sky = [torch.ones(200, 200)] * len(cams)
    assert (pursue(found, cams, own, own, sky, [px] * len(cams)) < 0).all()
    # Hair in a single picture is a passing flyaway or drift.
    stray = [o.clone() for o in own]
    stray[0] = torch.maximum(stray[0], picture(found.points[::9, 0], cams[0]))
    chosen = pursue(found, cams, stray, own, sky, [px] * len(cams))
    assert (chosen >= 0).mean() < 0.02


def test_a_hook_over_other_hair_follows_its_strands():
    path = ball()
    found = propose(path, CENTER, np.random.default_rng(3), np.full(8, 60.0))
    ends = np.linalg.norm(found.points[:, :, -1], axis=2)
    true = np.arange(6, 160, 26)
    pick = ends[true].argmax(1)
    cams, px = orbit()
    own = [picture(path, c) for c in cams]
    extra = [
        torch.maximum(a, picture(found.points[true, pick], c))
        for a, c in zip(own, cams, strict=True)
    ]
    sky, scale = [torch.ones(200, 200)] * len(cams), [px] * len(cams)
    front = [torch.full((200, 200), 1e6)] * len(cams)

    def count(axis):
        flow = torch.tensor(axis)[:, None, None].expand(2, 200, 200)
        chosen = pursue(
            found,
            cams,
            extra,
            own,
            sky,
            scale,
            strands=[flow] * len(cams),
            front=front,
            aim=0.5,
        )
        return (chosen >= 0).sum()

    # Hooks bend sideways, which falling hair rules out and a blank one does not.
    free, falling = count([0.0, 0.0]), count([-1.0, 0.0])
    assert free >= len(true) and falling < 0.5 * free
    # Behind the outer layer, a hook is not in the picture.
    front = [torch.zeros(200, 200)] * len(cams)
    assert abs(count([-1.0, 0.0]) - free) <= 2
