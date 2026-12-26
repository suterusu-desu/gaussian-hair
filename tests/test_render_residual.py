"""The path tracer correction must be zero for equal pictures and measure detail."""

from types import SimpleNamespace

import numpy as np
import torch
from test_fiber_finish import cameras, small

from gaussian_hair_groom import render_residual as R
from gaussian_hair_groom.eye_scores import BANDS
from gaussian_hair_groom.fiber_finish import prepare, render
from gaussian_hair_groom.fiber_fit import display
from gaussian_hair_groom.pigment import EU, PHEO


def test_sky_keeps_level_and_direction_of_the_fitted_light():
    sh = np.zeros((9, 3))
    sh[0] = [0.2, 0.0, -0.3]
    flat = R.equirectangular(sh, 16)
    np.testing.assert_allclose(flat, np.tile(np.exp(sh[0]), (16, 32, 1)), rtol=1e-5)
    # Captures point down with positive y. The first row of the sky is the floor.
    sh[2] = -0.8
    level = R.equirectangular(sh, 32).mean((1, 2))
    assert (np.diff(level) > 0).all()


def test_difference_reads_extra_contrast():
    rng = np.random.default_rng(3)
    soft = torch.tensor(rng.normal(size=(80, 80)), dtype=torch.float32)
    mask = torch.zeros(80, 80)
    mask[12:-12, 12:-12] = 1

    def picture(gain):
        return (
            ((-1.2 + gain * soft).exp() - 0.03)
            .clamp_min(0)[..., None]
            .expand(-1, -1, 3)
        )

    found = R.difference(picture(0.4), picture(0.2), mask)
    assert found.shape == (len(BANDS) + 2,)
    np.testing.assert_allclose(found[0], np.log(4), atol=0.25)
    np.testing.assert_allclose(R.difference(picture(0.2), picture(0.2), mask), 0)


def test_pigment_shift_is_applied_from_root_to_tip():
    lattice = np.ones((9, 4, 4, 3), "f4")
    change = [[0.4, 0, 0, 0, -0.2], [0, 0, 0, 0, 0]]
    found = R.shift_pigment({"lattice": lattice, "other": 3}, change)
    assert found["other"] == 3 and (lattice == 1).all()
    np.testing.assert_allclose(found["lattice"][0, ..., 0], np.exp(0.4), rtol=1e-6)
    np.testing.assert_allclose(found["lattice"][-1, ..., 0], np.exp(-0.2), rtol=1e-6)
    np.testing.assert_allclose(found["lattice"][..., 1:], 1)
    weights = R.hats(torch.linspace(0, 1, 50))
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)


def scene(tmp_path, monkeypatch):
    """A job whose path tracer is the rasterizer itself."""
    groom, *_ = small(guides=150, copies=4)
    groom["radii"][:] = 0.7
    groom["eumelanin"][:], groom["pheomelanin"][:] = 0.6, 0.15
    optics = {"sh": np.zeros((9, 3), "f4"), "basis": np.float32([EU, PHEO])}
    views = cameras(groom, size=128, focal=420.0)
    far = np.array([[0, 0, 9e4], [1, 0, 9e4], [0, 1, 9e4]], "f8")
    np.savez(tmp_path / "head.npz", vertices=far, triangles=np.array([[0, 1, 2]]))

    def picture(strands, i, gray):
        points, edges, radii, optical = prepare(strands, 25, "cpu")
        cam = {k: torch.tensor(views[i][k]).float() for k in ("W", "K")}
        cam["depth"] = torch.full((128, 128), 1e6)
        image = render(
            torch.tensor(points).flatten(0, 1),
            edges,
            radii,
            optical(points),
            cam,
            torch.tensor(optics["sh"]),
            torch.tensor(optics["basis"]),
        )
        alpha = image[..., :1]
        rgb = display(image[..., 1:4]) + (1 - alpha) * gray
        return (rgb.clamp(0, 1) * 255 + 0.5).numpy().astype("u1"), alpha[..., 0]

    capture = SimpleNamespace(
        frames=np.zeros((8, 128, 128, 3), "u1"),
        W=np.stack([v["W"] for v in views]),
        K=np.stack([v["K"] for v in views]),
    )
    found = [picture(groom, i, 0.62) for i in range(4)]
    for i, (rgb, _) in enumerate(found):
        capture.frames[i] = rgb
    capture.observation = lambda i: (None, found[i][1].numpy())
    job = SimpleNamespace(
        root=tmp_path,
        meta={"mesh": "head.npz"},
        device="cpu",
        capture=capture,
        views=lambda n: list(range(n)),
    )

    def fake(folder, root, meta, path, blender, size, rows, *, gray, **options):
        assert path.is_file() and options["environment"].shape == (128, 256, 3)
        shot = [picture(job.strands, i, gray) for i in rows]
        np.save(folder / "rgb.npy", np.stack([a for a, _ in shot]))
        np.save(
            folder / "mattes.npy",
            np.stack([(b * 255).numpy().astype("u1") for _, b in shot]),
        )

    monkeypatch.setattr(R, "render_views", fake)
    job.strands = groom
    return job, groom, optics


def test_same_pictures_need_no_correction(tmp_path, monkeypatch):
    job, groom, optics = scene(tmp_path, monkeypatch)
    found = R.residual(job, "blender", groom, optics, views=4, stations=25)
    assert len(found["bias"]) == len(BANDS)
    np.testing.assert_allclose(found["bias"], 0, atol=0.12)
    assert abs(found["level"]) < 0.02 and abs(found["variety"]) < 0.03
    np.testing.assert_allclose(found["pigment"], 0, atol=0.05)
    assert not (tmp_path / "render-check").exists()


def test_wrong_pigment_is_corrected_and_wrong_exposure_is_not():
    rng = np.random.default_rng(5)
    # Pigment darkens blue most and acts only where its knot is visible.
    color = torch.tensor([[-0.3, -0.5, -0.8], [-0.1, -0.3, -0.7]]).double()
    share = torch.tensor(rng.dirichlet(np.ones(R.KNOTS) * 0.4, 900)).double()
    slope = torch.einsum("sk,pc->scpk", share, color).flatten(2)
    truth = torch.tensor([0.3, 0.25, 0.1, 0.0, -0.1] + [0.0] * 5).double()
    miss = slope @ truth + 0.02 * torch.tensor(rng.normal(size=(900, 3)))
    miss[:60] += 1.5
    free = {"ridge": 1e-6, "smooth": 1e-6, "limit": 1.0}
    dim, exposure = R.solve_tone(slope, miss - 0.4, **free)
    np.testing.assert_allclose(dim[:5], truth[:5], atol=0.05)
    assert abs(R.solve_tone(slope, 9 * miss)[0]).max() <= 0.2
    np.testing.assert_allclose(exposure, -0.4, atol=0.04)


def test_pigment_that_scatters_too_light_is_darkened(tmp_path, monkeypatch):
    job, groom, optics = scene(tmp_path, monkeypatch)
    light = {k: v.copy() for k, v in groom.items()}
    # Only the outer half of every strand comes out lighter in the trace.
    light["eumelanin"][:, groom["eumelanin"].shape[1] // 2 :] /= 1.35
    job.strands = light
    found = R.residual(job, "blender", light, optics, views=4, stations=25)
    eu, pheo = np.asarray(found["pigment"])
    assert eu[-1] - eu[0] > 0.12 and eu[-1] > 0.1
    assert abs(pheo).max() < 0.25
    assert min(found["color_error"]) < 0
