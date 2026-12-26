"""Finishing may change texture, never roots, sides of the part or safety."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_hair_groom.fiber_finish import (
    HIGH,
    LOW,
    PATTERNS,
    REST,
    Patterns,
    apply_finish,
    carrier_wave,
    carry,
    compare,
    deflect,
    displacement,
    fit_finish,
    follow,
    gains,
    helices,
    lock_centers,
    loose_hair,
    neighbors,
    offsets,
    point_spread,
    relax_bends,
    wavelength,
)
from gaussian_hair_groom.rod_geometry import turns

CENTER = np.zeros(3)


def small(guides=48, copies=6, stations=25, seed=8):
    """Guides falling over a ball of radius 80, parted at x = 0."""
    rng = np.random.default_rng(seed)
    side = np.where(np.arange(guides) % 2, 1, -1)
    x = side * rng.uniform(2, 30, guides)
    z = rng.uniform(-40, -20, guides)
    y = -np.sqrt(80**2 - x**2 - z**2)
    s = np.linspace(0, 1, stations)
    root = np.stack((x, y, z), 1)
    out = root / 80
    g = root[:, None] + 9 * np.sin(np.pi * s / 2)[None, :, None] * out[:, None]
    g = (
        g
        + 60
        * (s**1.3)[None, :, None]
        * np.column_stack((0.7 * side, 0.5 + 0 * x, -0.4 + 0 * x))[:, None]
    )
    parent = np.repeat(np.arange(guides), copies)
    n = len(parent)
    shift = rng.normal(0, 0.4, (n, 3))
    shift -= (shift * out[parent]).sum(1, keepdims=True) * out[parent]
    p = g[parent] + shift[:, None]
    p[:, :1] *= 80 / np.linalg.norm(p[:, :1], axis=2, keepdims=True)
    groom = {
        "points": p.astype("f4"),
        "radii": np.full((n, stations), 0.06, "f4"),
        "parent": parent,
        "host": np.zeros(n, int),
        "wisp": np.zeros(n, bool),
        "fine": np.zeros(n, bool),
        "extended": np.zeros(n, bool),
        "eumelanin": np.full((n, stations), 1.3, "f2"),
        "pheomelanin": np.full((n, stations), 0.2, "f2"),
        "roughness": np.full((n, stations), 0.35, "f2"),
    }
    return groom, g, out, side.astype(float)


def patterns(groom, g, normal, side):
    return Patterns.build(groom, g, normal, CENTER, side)


def test_gains_start_at_rest_and_stay_bounded():
    zero = gains(torch.zeros(1, len(PATTERNS)))[0].numpy()
    inner = REST > LOW + 0.01 * (HIGH - LOW)
    np.testing.assert_allclose(zero[inner], REST[inner], rtol=1e-4, atol=1e-6)
    for value, bound in ((-60, LOW), (60, HIGH)):
        g = gains(torch.full((1, len(PATTERNS)), float(value)))[0].numpy()
        np.testing.assert_allclose(g, bound, atol=1e-5)


def test_controls_have_exact_gradients():

    rng = np.random.default_rng(2)

    def random(*shape):
        return torch.tensor(rng.normal(size=shape), requires_grad=True)

    count, fibers, stations = len(PATTERNS), 3, 5
    field, paths = random(4, 3, 3, count), random(2, 3, 3)
    shapes = random(fibers, stations, 3, count).detach()
    coord = torch.tensor(rng.uniform(0.1, 0.8, (fibers, stations, 3)))
    ribs = torch.tensor(rng.random((stations, 3)))
    lock, ease = torch.tensor([0, 1, 1]), torch.ones(1, stations, 1).double()

    def move(field, paths):
        shift, _ = offsets(field, coord, shapes)
        return shift + carry(paths, ribs, lock, ease)

    assert torch.autograd.gradcheck(move, (field, paths))


def test_blending_neighbors_never_cross_the_part():
    groom, g, _, side = small()
    index, weight = neighbors(g, groom["points"][:, 0], groom["parent"], side)
    np.testing.assert_allclose(weight.sum(1), 1, rtol=1e-5)
    used = np.where(weight > 0, side[index[groom["parent"]]], 0)
    own = side[groom["parent"]][:, None]
    assert (used * own >= 0).all()
    assert (np.count_nonzero(weight > 1e-3, axis=1) > 1).any()


def test_every_pattern_leaves_the_root_and_can_be_resampled():
    groom, g, normal, side = small()
    P = patterns(groom, g, normal, side)
    # Let every small lock hook as if a fit had chosen it.
    path = P.tuft_path
    size = np.square(np.linspace(0, 1, path.shape[1]))[None]
    out = path[:, -1:] - CENTER
    move = (0.1 * size[..., None] * out).astype("f")
    P = P.with_hooks({"hook": move, "hook_part": np.tile(size, (len(path), 1))})
    rows = np.arange(0, len(groom["points"]), 5)
    full = P.evaluate(groom["points"][rows], rows)
    assert full.shape == (len(rows), 25, 3, len(PATTERNS))
    assert full[:, 0].abs().max() == 0
    assert (full.abs().amax((0, 1, 2)) > 0.05).all()
    half = P.evaluate(groom["points"][rows][:, ::2], rows)
    # Waves are functions of arc, so fewer stations see the same shape.
    difference = (half - full[:, ::2]).abs().mean((0, 1, 2))
    assert (difference < 0.12 * full.abs().mean((0, 1, 2)) + 0.02).all()


def test_baby_hairs_are_not_stretched_along_their_long_guide():
    groom, g, normal, side = small()
    p, short = groom["points"], np.arange(0, len(groom["points"]), 6)
    s = np.linspace(0, 1, p.shape[1])[None, :, None]
    p[short] = p[short, :1] + 0.1 * s * (p[short, -1:] - p[short, :1])
    groom["fine"][short] = True
    P = patterns(groom, g, normal, side)
    moved = P.evaluate(p[short], short)[..., PATTERNS.index("width")]
    assert (
        np.linalg.norm(p[short, -1] - g[groom["parent"][short], -1], axis=1).min() > 30
    )
    assert moved.norm(dim=2).max() < 9.01
    # Siblings within the bundle keep their full spread.
    rows = np.setdiff1d(np.arange(len(p)), short)
    apart = p[rows] - g[groom["parent"][rows]]
    moved = P.evaluate(p[rows], rows)[..., PATTERNS.index("width")].numpy()
    scale = np.minimum(P.scale[rows], 1)[:, None]
    np.testing.assert_allclose(moved[:, -1], apart[:, -1] * scale, atol=2e-3)


def cameras(groom, count=8, size=72, focal=130.0):
    """Photographs of a frizzier version of the same hair."""
    views = []
    rng = np.random.default_rng(3)
    for a in np.linspace(-0.9, 0.9, count):
        c, s = np.cos(a), np.sin(a)
        W = np.eye(4)
        W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        W[2, 3] = 420
        K = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
        q = groom["points"].reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        uv = (q[:, :2] / q[:, 2:] * focal + size / 2).astype(int).clip(0, size - 1)
        import cv2

        hit = np.zeros((size, size), "u1")
        hit[uv[:, 1], uv[:, 0]] = 1
        matte = cv2.dilate(hit, np.ones((5, 5), "u1")).astype("f4")
        shade = 60 + 50 * rng.random((size, size, 1))
        rgb = np.where(matte[..., None] > 0, shade * [1, 0.7, 0.5], 160)
        views.append(
            {
                "W": W,
                "K": K,
                "rgb": rgb.astype("u1"),
                "matte": matte,
                "depth": np.full((size, size), 1e6, "f4"),
            }
        )
    return views


def photographs(groom, P, optics, wanted):
    """Pictures of the same hair, finished with known gains."""
    from gaussian_hair_groom.fiber_finish import camera, prepare, render
    from gaussian_hair_groom.fiber_fit import display

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32)

    points, edges, radii, optical = prepare(groom, 25, "cpu")
    shapes = P.evaluate(points, np.arange(len(points)))
    points = send(points) + (shapes * send(wanted)).sum(-1)
    material = optical(points.numpy())
    views = cameras(groom, size=96, focal=250.0)
    for view in views:
        cam = camera(view, send, CENTER)
        image = render(
            points.flatten(0, 1),
            edges,
            radii,
            material,
            cam,
            send(optics["sh"]),
            send(optics["basis"]),
        )
        rgb = display(image[..., 1:4]) + (1 - image[..., :1]) * 0.63
        view["rgb"] = (rgb.clamp(0, 1) * 255 + 0.5).numpy().astype("u1")
        view["matte"] = image[..., 0].numpy()
    return views


def test_fit_recovers_a_known_finish_from_pictures():
    groom, g, normal, side = small(guides=60, copies=5)
    groom["radii"][:] = 0.7
    P = patterns(groom, g, normal, side)
    # Loose fibers and the amount of loose hair have tests of their own. The
    # filters that read strand directions expect hairs thinner than a pixel.
    P.lift[:] = 0
    weights = (1.0, 3.2, 2.6, 7.0, 0.0, 0.8, 0.0)
    from gaussian_hair_groom.pigment import EU, PHEO

    optics = {"sh": np.zeros((9, 3), "f4"), "basis": np.float32([EU, PHEO])}
    wanted = REST.copy()
    wanted[PATTERNS.index("curl")] = 6.0
    before = groom["points"].copy()
    state, report = fit_finish(
        groom,
        P,
        optics,
        photographs(groom, P, optics, wanted),
        CENTER,
        device="cpu",
        steps=16,
        resolution=4,
        knots=3,
        lr=0.25,
        lock_lr=0.2,
        weights=weights,
    )
    np.testing.assert_array_equal(groom["points"], before)
    assert np.isfinite(state["finish"]).all()
    assert report["cameras"] == 8 and set(report["gains"]) == set(PATTERNS)
    score = state["history"] @ np.array(weights)
    assert score[-3:].mean() < 0.9 * score[:2].mean()
    # The learned shape must approach the true strands, not only their picture.
    rows = np.arange(len(before))
    truth = P.evaluate(before, rows).numpy() @ wanted
    rest = P.evaluate(before, rows).numpy() @ REST
    found = displacement(before, rows, P, state)
    error, start = (np.linalg.norm(a - truth, axis=2)[:, 8:] for a in (found, rest))
    print("error", error.mean(), start.mean())
    assert error.mean() < 0.85 * start.mean()


def test_lock_groups_stay_on_one_side_and_hold_their_guides():
    _, g, _, side = small(guides=120)
    label, path = lock_centers(g, side, np.random.default_rng(2))
    assert path.shape == (label.max() + 1, *g.shape[1:])
    for k in range(len(path)):
        assert len(np.unique(side[label == k])) == 1
        np.testing.assert_allclose(path[k], g[label == k].mean(0), atol=1e-9)
    assert 120 / 22 < len(path) <= 120 / 5


def test_loose_hair_is_measured_from_the_picture_itself():
    y, x = torch.meshgrid(torch.arange(160.0), torch.arange(160.0), indexing="ij")
    far = ((x - 80) ** 2 + (y - 80) ** 2).sqrt()
    alpha = (far < 40).float()
    sky, px = torch.ones(160, 160), 2.0
    assert loose_hair(alpha, sky, px).sum() == 0
    # A wider solid shape is not loose hair. A thin arc beside it is.
    wide = (far < 47).float()
    assert loose_hair(wide, sky, px).sum() == 0
    # Neither is a layer of hair that is thin where the head shows behind it.
    head = (far < 34).float()
    assert loose_hair(alpha * (1 - head), 1 - head, px).sum() == 0
    arc = alpha.clone()
    arc[66:94, 128:130] = 0.5
    arc.requires_grad_()
    found = loose_hair(arc, sky, px).sum((1, 2))
    np.testing.assert_allclose(found.detach(), [28, 0, 0], atol=1)
    found.sum().backward()
    assert arc.grad[66:94, 128:130].min() > 0


def test_few_fibers_carry_the_loose_hair():
    groom, g, normal, side = small(guides=400, copies=10)
    P = patterns(groom, g, normal, side)
    assert 0.1 < (P.lift > 0.2).mean() < 0.18
    rows = np.flatnonzero(P.lift > 0.5)
    a = P.evaluate(groom["points"][rows], rows).numpy()[..., PATTERNS.index("lift")]
    ray = groom["points"][rows] - CENTER
    ray[..., 1] = ray[..., 1].clip(max=0)
    out = (a[:, -1] * ray[:, -1]).sum(1) / np.linalg.norm(ray[:, -1], axis=1)
    assert np.median(out) > 0.4 and abs(a[:, :5]).max() < 0.05


def test_curls_are_spirals_of_the_wavelength_that_was_seen():
    s = np.linspace(0, 240, 121)
    line = np.column_stack((0 * s, s, 0 * s))
    wave = 3.0 * np.sin(2 * np.pi * s / 52)
    path = np.stack((line + np.column_stack((wave, 0 * s, 0 * s)),) * 40)
    frame = np.zeros((40, 2, 121, 3))
    frame[:, 0, :, 0] = frame[:, 1, :, 2] = 1
    seen = wavelength(path, frame)
    np.testing.assert_allclose(seen, 52, rtol=0.1)
    q, phase, size = helices(np.random.default_rng(1), seen)
    turn = q[:, :, 0, None] * s + phase[:, :, 0, None]
    x, y = np.moveaxis(size[:, :, 0, None] * np.sin(turn), 1, 0)
    # A quarter turn apart, both ways round, near the wavelength of the pictures.
    np.testing.assert_allclose(np.median(2 * np.pi / q[:, :, 0]), 47, rtol=0.12)
    spin = np.sign(x[:, :-1] * np.diff(y, axis=1) - y[:, :-1] * np.diff(x, axis=1))
    assert (abs(spin.mean(1)) > 0.98).all() and len(np.unique(spin[:, 0])) == 2


def test_carried_wave_is_the_wave_of_the_guide():
    s = np.linspace(0, 240, 121)
    line = np.column_stack((0 * s, s, 0 * s))
    wave = 2.0 * np.sin(2 * np.pi * s / 48)
    g = np.stack((line, line + np.column_stack((wave, 0 * s, 0 * s))))
    found = carrier_wave(g)
    assert abs(found[0]).max() < 1e-6
    middle = slice(25, -25)
    np.testing.assert_allclose(found[1, middle, 0], wave[middle], atol=0.25)
    assert abs(found[1, middle, 1:]).max() < 0.25


def test_sharp_bends_fade_locally_and_inward_motion_turns_outward():
    s = np.linspace(0, 120, 61)
    p = np.column_stack((100 + 0 * s, s, 0 * s))[None].repeat(2, 0)
    shift = np.zeros_like(p)
    shift[:, 40, 2] = 4
    shift[0, 5:15, 2] = 1.5 * np.hanning(10)
    fixed = relax_bends(p, shift)
    assert turns(p + shift).max() > 40
    assert turns(p + fixed).max() < 15
    assert abs(fixed[0, 9, 2]) > 0.5 * abs(shift[0, 9, 2])
    inward = np.zeros_like(p)
    inward[..., 0] = -3
    free = deflect(p, inward, CENTER)
    assert (free[..., 0] > 0).all() and abs(free).max() < 1


def test_unsafe_fibers_keep_their_certified_shape():
    groom, g, normal, side = small()
    P = patterns(groom, g, normal, side)
    before = groom["points"].copy()
    field = np.zeros((3, 4, 4, len(PATTERNS)), "f4")
    field[..., 4:] = 2.5
    blocked = np.arange(len(before)) % 3 == 0

    def bad(points, radii, faces):
        return faces == 1

    groom["host"] = blocked.astype(int)
    report = apply_finish(
        groom,
        P,
        {"finish": field, "center": CENTER, "locks": np.ones((P.lock.max() + 1, 9, 3))},
        SimpleNamespace(bad=bad),
    )
    after = groom["points"]
    np.testing.assert_array_equal(after[:, 0], before[:, 0])
    np.testing.assert_array_equal(after[blocked], before[blocked])
    moved = np.linalg.norm(after - before, axis=2).max(1)
    assert (moved[~blocked] > 0.05).mean() > 0.8
    assert report["kept"] >= blocked.mean() - 1e-9


def test_hairs_themselves_must_follow_the_photographed_strands():
    size, k = 96, 30
    W, K = torch.eye(4), torch.tensor([[200.0, 0, 48], [0, 200, 48], [0, 0, 1]])
    W[2, 3] = 200
    ones = torch.ones(size, size)
    goal = torch.stack((-ones, 0 * ones))
    cam = {"W": W, "K": K, "matte": ones, "flow": goal}
    cam["depth"] = 1e5 * ones
    x = torch.linspace(-40, 40, 160)[:, None].expand(160, k)
    y = torch.linspace(-40, 40, k)[None].expand(160, k)
    edges = (torch.arange(160)[:, None] * k + torch.arange(k - 1)).flatten()

    def hair(tilt, level=0.0):
        p = torch.stack((x + tilt * y, y, 0 * x + level), 2)
        return p.reshape(-1, 3)

    tilt = torch.tensor(0.3, requires_grad=True)
    slanted = follow(hair(tilt), edges, cam)
    slanted.backward()
    wanted = np.arctan(0.3)
    assert float(slanted.detach()) == pytest.approx(wanted, abs=0.02)
    assert tilt.grad > 0
    assert follow(hair(0.0), edges, cam) < 1e-4
    # Level hair hidden behind the outer layer is not in the picture.
    behind = hair(0.0, 20.0)[:, [1, 0, 2]]
    both = torch.cat((hair(0.0), behind))
    far = torch.cat((edges, edges + 160 * k))
    assert follow(both, far, cam) < 0.1
    behind[:, 2] = -20
    assert follow(torch.cat((hair(0.0), behind)), far, cam) > 0.5


def test_comparison_prefers_matching_texture():
    size = 96
    rng = np.random.default_rng(4)
    import cv2

    noise = cv2.GaussianBlur(rng.random((size, size)).astype("f4"), (0, 0), 0.8)
    picture = np.repeat(
        (0.2 + 0.5 * (noise - noise.min()) / np.ptp(noise))[..., None], 3, 2
    )
    from gaussian_hair_groom.fiber_finish import camera, decode

    view = {
        "W": np.eye(4),
        "K": np.diag([100.0, 100, 1]),
        "rgb": (picture * 255 + 0.5).astype("u1"),
        "matte": np.pad(np.ones((size - 16, size - 16), "f4"), 8),
        "depth": np.full((size, size), 1e6, "f4"),
    }

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32)

    cam = camera(view, send, np.array([0, 0, 100.0]))

    def loss(img):
        rgb = decode(torch.tensor(img, dtype=torch.float32))
        return compare(torch.cat((torch.ones(size, size, 1), rgb), -1), cam)

    same = loss(picture)
    flat = loss(
        np.repeat(cv2.GaussianBlur(picture[..., 0], (0, 0), 3)[..., None], 3, 2)
    )
    assert same[0] < 0.05 < 0.5 * flat[0]
    assert same[2] < 0.01


def test_solid_hair_may_not_grow_beyond_the_outline():
    from gaussian_hair_groom.fiber_finish import camera, widening

    size = 96
    matte = np.zeros((size, size), "f4")
    matte[:, 28:68] = 1
    view = {
        "W": np.eye(4),
        "K": np.diag([100.0, 100, 1]),
        "rgb": np.repeat((200 - 150 * matte)[..., None], 3, 2).astype("u1"),
        "matte": matte,
        "depth": np.full((size, size), 1e6, "f4"),
    }
    cam = camera(
        view,
        lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32),
        np.array([0, 0, 100.0]),
    )

    def wide(left, right, density=1.0):
        alpha = torch.zeros(size, size, 4)
        alpha[:, left:right, 0] = density
        alpha[:, max(left, 28) : 68, 0] = 1
        return float(widening(alpha, cam))

    assert wide(28, 68) == wide(34, 68) == 0
    assert wide(22, 68) > 0.02
    # Sparse hair of the same area beyond the outline is free to stay.
    assert wide(4, 68, 0.2) == 0


@pytest.mark.parametrize("sigma", [0.5, 1.0])
def test_photo_blur_is_read_from_hard_edges(sigma):
    import cv2

    size = 160
    y, x = np.mgrid[:size, :size]
    big = np.where(np.hypot(x - 80, y - 80) < 50, 60.0, 200.0).astype("f4")
    # A box pixel already spreads an edge by 1 / sqrt(12).
    soft = cv2.GaussianBlur(big, (0, 0), sigma)
    view = {
        "rgb": np.repeat(soft[..., None], 3, 2).astype("u1"),
        "matte": np.zeros((size, size), "f4"),
        "depth": np.where(big < 100, 500.0, 1e6),
    }
    assert point_spread([view, view]) == pytest.approx(sigma, abs=0.35)
