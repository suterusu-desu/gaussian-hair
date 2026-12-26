import numpy as np
import pytest
import torch

from gaussian_hair_groom.fiber_fit import (
    apply_material,
    calibrate,
    concentration,
    fit_material,
    sample_lattice,
    spectral_basis,
)
from gaussian_hair_groom.pigment import (
    ATTRIBUTES,
    absorption_basis,
    has_optics,
    station_attributes,
)
from gaussian_hair_groom.refine import load_curves, save_curves


def bundle(n=18):
    q = np.zeros((n, 9, 3), "f")
    q[:, :, 0] = np.linspace(-1, 1, 9)
    q[:, :, 1] = np.linspace(-1, 1, n)[:, None]
    q[:, :, 2] = 4.0 + 0.1 * q[:, :, 1]
    c = np.broadcast_to(np.float32([0.08, 0.045, 0.024]), (n, 3))
    return {
        "points": q,
        "radii": np.full(q.shape[:2], 0.045),
        "host": np.arange(n),
        "colors": c,
        "root_colors": c * 0.31,
        "tip_colors": c * 1.16,
    }


def test_gradient_through_spatial_longitudinal_lattice():
    prior = torch.tensor(calibrate(bundle(), 4), dtype=torch.double)[:, None, None]
    shift = torch.zeros((4, 5, 6, 3), dtype=torch.double, requires_grad=True)
    coords = shift.new_tensor(
        [[[0.39, 0.23, 0.82], [0.61, 0.52, 0.09]]], requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda d, c: sample_lattice(concentration(prior, d), c),
        (shift, coords),
        fast_mode=True,
    )
    values = sample_lattice(concentration(prior, shift), coords)
    assert values[0, 1, 0] > values[0, 0, 0] and (values > 0).all()


def test_calibration_resampling_and_view_independence(tmp_path):
    g = bundle()
    prior = calibrate(g, 5)
    state = {
        "center": np.array([0, 0, 5]),
        "basis": spectral_basis(g, prior),
        "lattice": prior[:, None, None],
    }
    apply_material(g, state)
    state["sh"] = np.full((9, 3), np.nan)
    state["loss"] = np.full(5, np.nan)
    a = tmp_path / "sample.npz"
    save_curves(a, g)
    other = load_curves(a)
    apply_material(other, state)
    with np.load(a) as archive:
        assert has_optics(archive)
        np.testing.assert_array_equal(absorption_basis(archive), state["basis"])
        for k, flat in station_attributes(archive):
            np.testing.assert_array_equal(flat, other[k].ravel())
            assert g[k].shape == g["radii"].shape
        assert not {"sh", "loss", "depth", "illumination"}.intersection(archive)
    assert (other["eumelanin"][:, 0] > other["eumelanin"][:, -1]).all()


def test_fit_visits_training_cameras_and_optimizes_both_fields():
    g = bundle()
    views = [
        {
            "W": np.eye(4),
            "K": np.array([[50, 0, 16], [0, 50, 16], [0, 0, 1]]),
            "depth": np.full((32, 32), 10.0),
            "matte": np.ones((32, 32)),
            "rgb": np.full((32, 32, 3), 50 + k, "u1"),
        }
        for k in range(8)
    ]
    state, report = fit_material(
        g,
        g["points"],
        np.ones(len(g["points"])),
        np.array([0, 0, 5]),
        views,
        device="cpu",
        steps=6,
        resolution=5,
        knots=4,
    )
    assert np.all(state["observations"] == 6) and report["cameras"] == 8
    assert np.count_nonzero(state["sh"]) > 6
    delta = state["lattice"] - state["prior"][:, None, None]
    assert (np.ptp(delta, axis=(1, 2)).max(0) > 1e-6).all()
    assert (np.ptp(delta, axis=0).max((0, 1)) > 1e-6).all()
    assert np.isfinite(state["loss"]).all()


def test_incomplete_material_is_rejected():
    assert not has_optics({})
    with pytest.raises(ValueError):
        has_optics({"roughness": None})
    d = {k: np.ones((2, 3)) for k in ATTRIBUTES}
    d["offsets"] = np.array([0, 3, 6])
    d["roughness"][1, 0] = np.nan
    with pytest.raises(ValueError):
        list(station_attributes(d))
    d["absorbers"] = np.zeros((2, 2, 3))
    with pytest.raises(ValueError):
        absorption_basis(d)
    with pytest.raises(ValueError):
        fit_material({}, None, None, None, [], steps=0)


def test_slope_correction_needs_consistent_backdrops(monkeypatch):
    from types import SimpleNamespace

    from gaussian_hair_groom.rod_geometry import crown_contrast

    p = np.zeros((2, 16, 3))
    p[:, :, 0] = np.array([[-15], [15]])
    p[:, :, 1] = -36
    p[:, :, 2] = np.linspace(-16, 16, 16)
    chart = SimpleNamespace(
        stats=np.full((4, 4), 20),
        center=np.zeros(3),
        sample=lambda a: np.full((*a.shape[:2], 4), 20),
    )
    w = np.eye(4)
    w[2, 3] = 100
    k = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    image = np.zeros((100, 100, 3), "u1")
    image[10:, 40:60] = 220
    v = {"W": w, "K": k, "rgb": image, "depth": np.ones((100, 100)) * 200}
    dense = np.zeros((100, 100), "f")
    dense[10:, 31:69] = 10
    monkeypatch.setattr("gaussian_hair_groom.visibility.coverage", lambda *args: dense)
    np.testing.assert_array_equal(crown_contrast(p, chart, [v] * 2, copies=10), p)
    proposed = crown_contrast(p, chart, [v] * 4, copies=10)
    np.testing.assert_array_equal(proposed[:, 0], p[:, 0])
    np.testing.assert_array_equal(proposed[:, :, 1:], p[:, :, 1:])
    assert 0 < abs(p - proposed).max() <= 0.38 + 1e-6
    assert (abs(proposed[:, -4, 0]) < abs(p[:, -4, 0])).all()
    v["rgb"] = np.random.default_rng(9).integers(0, 256, (100, 100, 3), dtype="u1")
    np.testing.assert_array_equal(crown_contrast(p, chart, [v] * 4, copies=10), p)


def test_baby_hair_keeps_its_color_in_every_level_of_detail():
    from gaussian_hair_groom.fiber_fit import pigment_reach

    rng = np.random.default_rng(6)
    n, k = 60, 12
    root = rng.normal(size=(n, 3)) * (1, 0.3, 1) - (0, 4, 0)
    root *= 90 / np.linalg.norm(root, axis=1, keepdims=True)
    fine = np.arange(n) % 6 == 0
    length = np.where(fine, 20, rng.uniform(100, 300, n))
    groom = {
        "points": root[:, None]
        + np.linspace(0, 1, k)[None, :, None] * length[:, None, None] * (0, 1, 0),
        "parent": np.arange(n) % 5,
        "fine": fine,
        "radii": np.full((n, k), 0.04, "f"),
    }
    groom["pigment_mm"] = pigment_reach(groom)
    assert (groom["pigment_mm"][~fine] == 0).all()
    assert groom["pigment_mm"][fine].min() > 100
    lattice = np.zeros((9, 4, 4, 3), "f")
    lattice[..., 0] = np.linspace(8, 1, 9)[:, None, None]
    model = {"lattice": lattice, "center": np.zeros(3), "basis": np.eye(2, 3)}
    part = {a: v[:23].copy() for a, v in groom.items()}
    apply_material(groom, model)
    apply_material(part, model)
    np.testing.assert_array_equal(part["eumelanin"], groom["eumelanin"][:23])
    # Dark to its tip, where a long hair has long faded.
    assert groom["eumelanin"][fine, -1].min() > groom["eumelanin"][~fine, -1].max() + 2


def test_every_cuticle_keeps_its_own_sheen():
    groom = bundle(400)
    rng = np.random.default_rng(4)
    groom["points"] = (groom["points"] + rng.uniform(-9, 9, (400, 1, 3))).astype("f4")
    lattice = np.zeros((4, 4, 5, 3), "f4") + np.float32([2.0, 0.1, 0.4])
    model = {"center": np.zeros(3), "lattice": lattice, "basis": np.eye(3)[:2]}
    apply_material(groom, model)
    np.testing.assert_allclose(groom["roughness"], 0.4, atol=1e-3)
    apply_material(groom, {**model, "sheen": 0.2})
    rough = groom["roughness"].astype(float)
    assert np.ptp(rough, axis=1).max() < 1e-3
    assert 0.319 < rough.min() < 0.34 and 0.46 < rough.max() < 0.481
    np.testing.assert_allclose(np.median(rough), 0.4, atol=0.02)
    # A subset in another order keeps the value of every hair.
    some = rng.permutation(400)[:50]
    part = {**groom, "points": groom["points"][some]}
    apply_material(part, {**model, "sheen": 0.2})
    np.testing.assert_allclose(part["roughness"], rough[some], atol=1e-3)
