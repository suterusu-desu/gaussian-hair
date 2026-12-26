"""Nested samples from the measure, including seats on a real triangle."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom import follicle_lod
from gaussian_hair_groom.follicle_lod import (
    design_count,
    progressive,
    sample_distribution,
)
from gaussian_hair_groom.mcp_server import dispatch, schema
from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh
from gaussian_hair_groom.rods import budgets_for, regenerate


def test_order_is_budget_independent_and_preserves_tiny_ribbons():
    n = 153
    group = np.arange(n) % 6
    group[-1] = 7
    mass = np.ones(n)
    mass[-1] = 0.0001
    order = np.argsort(group)
    a, x = progressive(mass, order, 2 * n, 39, group)
    assert len(np.unique(a[:7])) == 7 and set(group[a[:7]]) == set(group)
    for k in (1, 9, 48, n - 1, n, n + 1):
        b, y = progressive(mass, order, k, 39, group)
        np.testing.assert_array_equal(b, a[:k])
        np.testing.assert_array_equal(x[:k], y)
    assert not np.array_equal(x[:n], x[n:])


def test_mass_allocates_once_and_catches_invalid_cdf():
    mass = np.repeat([0.5, 1.5], 500)
    order = np.arange(1000)
    ids, _ = progressive(mass, order, 1000, 45)
    assert (ids < 500).sum() == 250
    for m, o in [
        (mass * 0, order),
        (mass, np.roll(order, 1) * 0),
        (mass[:-1], order),
        (mass * np.nan, order),
    ]:
        with pytest.raises(ValueError):
            progressive(m, o, 20, 5)


def plane(count=27):
    scene = EmbreeScene()
    tri = np.array([[-24.0, 0.0, -23], [24.0, 0.0, -23], [0.0, 0.0, 24]])
    faces = np.array([[0, 1, 2]])
    mesh = TriangleMesh(scene, tri.astype("f"), faces.astype("i"))
    host = SimpleNamespace(
        v=tri,
        t=faces,
        scene=scene,
        mesh=mesh,
        cell=np.zeros(1, int),
        normals=lambda idx: np.tile([0.0, -1.0, 0.0], (len(idx), 1)),
        bad=lambda q, r, f: (q[:, 1:, 1] >= -r[:, 1:]).any(1),
    )
    bary = np.full((count, 3), 1.0 / 3)
    bary[:, 0] += np.linspace(-0.16, 0.16, count)
    bary[:, 1] -= np.linspace(-0.16, 0.16, count)
    root = bary @ tri
    p = (
        root[:, None]
        + np.linspace(0, 1, 32)[None, :, None] * np.array([8.0, -15.0, -3.0])
    ).astype("f")
    uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    scalp = SimpleNamespace(udim=np.array([1001]), uv=uv)
    data = {
        "host": np.zeros(count, "i"),
        "bary": bary,
        "points": p,
        "radii": np.full((count, 32), 0.034, "f"),
        "parent": np.arange(count),
        "macro": np.arange(count) % 4,
        "fine": np.zeros(count, bool),
        "udim": np.full(count, 1001),
        "root_uv": bary @ uv[0],
    }
    ctr = np.array([0.0, 70.0, 0.0])
    model = {
        "coefficients": np.random.default_rng(551).normal(0, 0.1, (9, 9, 5)),
        "center": ctr,
        "random_seed": 3,
        "source_count": count,
    }
    optics = {
        "center": ctr,
        "lattice": np.ones((3, 5, 5, 3)) * 0.23,
        "basis": np.ones((2, 3)),
    }
    return data, model, optics, host, scalp


def test_multiple_draws_have_identical_seats_morphology_and_intrinsics():
    args = plane()
    full, details = sample_distribution(*args, 54)
    assert details["groups"] == 4 and details["distinct"] == 54
    assert np.all(full["step_fraction"] > 0)
    assert len(np.unique(full["root_uv"], axis=0)) == 54
    np.testing.assert_allclose(
        full["bary"] @ args[3].v, full["points"][:, 0], atol=1.0e-5
    )
    np.testing.assert_allclose(full["bary"] @ args[4].uv[0], full["root_uv"])
    for count in (5, 19, 27):
        subset, _ = sample_distribution(*args, count)
        assert "roughness" in subset and "eumelanin" in subset
        for key in full:
            np.testing.assert_array_equal(full[key][:count], subset[key], err_msg=key)


def test_hair_that_can_hardly_move_still_gets_seats_of_its_own():
    """A shaft within a micron of the skin once put two copies on one root."""
    args = plane()
    data, host = args[0], args[3]
    source = data["points"][:, 0].astype(float)
    still = np.linalg.norm(source - source[13], axis=1) == 0

    def bad(q, r, f):
        gap = np.linalg.norm(q[:, 0, None] - source[None], axis=2)
        near = gap.argmin(1)
        return still[near] & (gap.min(1) > 1e-3)

    host.bad = bad
    full, _ = sample_distribution(*args, 54)
    copies = np.flatnonzero(full["patch"] == 13)
    assert len(copies) == 2 and (full["step_fraction"][copies] == 0).all()
    moved = np.linalg.norm(full["points"][copies, 0] - source[13], axis=1)
    assert (moved > 0).all() and moved.max() < 1e-3
    assert len(np.unique(full["points"][:, 0], axis=0)) == 54


def test_a_copy_that_lands_on_a_taken_seat_is_drawn_again(monkeypatch):
    args = plane()
    clean, _ = sample_distribution(*args, 54)
    place, calls = follicle_lod.materialize, []

    def clash(data, host, scalp, indices, proposal, samples):
        fraction = place(data, host, scalp, indices, proposal, samples)
        calls.append(indices.tolist())
        if len(calls) == 1:
            pair = np.flatnonzero(data["patch"] == 13)
            data["points"][pair[1], 0] = data["points"][pair[0], 0]
        return fraction

    args[0]["patch"] = np.arange(27)
    monkeypatch.setattr(follicle_lod, "materialize", clash)
    full, report = sample_distribution(*args, 54)
    late = np.flatnonzero(full["patch"] == 13)[1]
    assert calls[1:] == [[late]] and report["distinct"] == 54
    assert len(np.unique(full["points"][:, 0], axis=0)) == 54
    # Nothing else changes, and the new seat lies in the patch of its hair.
    rest = np.arange(54) != late
    for key in ("points", "host", "bary", "step_fraction"):
        np.testing.assert_array_equal(full[key][rest], clean[key][rest], err_msg=key)
    source = args[0]["points"][13, 0]
    assert 0 < np.linalg.norm(full["points"][late, 0] - source) < 1


def test_yield_and_capacity_are_separate_controls():
    assert design_count(6200) == 94000
    assert budgets_for(94000, None) == [5000, 25000]
    assert budgets_for(690, None) == [37, 184]
    for bad in ([0], [1, 1], [94001], [False], [], 100, [[4]]):
        with pytest.raises(ValueError):
            budgets_for(94000, bad)
    for bad in (0, False, 55):
        with pytest.raises(ValueError):
            sample_distribution(*plane(), bad)


def test_replay_fails_closed_on_inconsistent_sources(tmp_path):
    folder = tmp_path / "rods"
    folder.mkdir()
    np.savez(
        folder / "transport.npz", manifest="job", capacity=54, quadrature_sha256="old"
    )
    (folder / "quadrature.npz").write_bytes(b"changed")
    job = SimpleNamespace(root=tmp_path, tag="another")
    with pytest.raises(ValueError, match="manifest"):
        regenerate(job)
    job.tag = "job"
    with pytest.raises(ValueError, match="Inconsistent"):
        regenerate(job)


def test_lod_is_one_run_stage_with_optional_budgets(tmp_path):
    tool = schema("run_stage")
    assert "lod" in tool["properties"]["stage"]["enum"]
    assert "budgets" not in tool["required"]
    with pytest.raises(ValueError, match="Invalid tool request"):
        dispatch(
            tmp_path, "run_stage", {"stage": "rods", "job": "any", "budgets": [25]}
        )


def test_fringe_veil_fades_outside_frontal_domain_and_stays_tangent():
    from gaussian_hair_groom.follicle_lod import veil_offset

    h = SimpleNamespace(
        width=160, part=np.array([[-60, 0], [80, 0]]), side=lambda xyz: xyz[:, 0]
    )
    root = np.array(
        [[0.0, -80, -60], [59.0, -82, -60], [12.0, -80, -20], [0.0, -80, -60]]
    )
    n = np.tile([0.0, -0.6, -0.8], (4, 1))
    n[-1] = [0.0, -1.0, 0.0]
    arc = np.tile(np.linspace(0, 26, 64), (4, 1))
    d = veil_offset(h, root, n, arc, np.full((4, 4), 0.92))
    assert np.max(abs(d[:, 0])) == 0 and np.max(abs(d[1:])) == 0
    assert d[0, :, 1].max() > 4 and d[0, :, 1].max() > d[0, -1, 1]
    np.testing.assert_allclose((d * n[:, None]).sum(2), 0, atol=1.0e-8)


def test_separate_draw_has_identical_archive_layout(tmp_path):
    from gaussian_hair_groom.refine import save_curves

    args = plane(39)
    hero, _ = sample_distribution(*args, 65)
    direct, _ = sample_distribution(*args, 13)
    prefix = {k: v[:13] for k, v in hero.items()}
    assert direct["scalp_uv"].flags.c_contiguous
    save_curves(tmp_path / "direct.npz", direct)
    save_curves(tmp_path / "prefix.npz", prefix)
    assert (tmp_path / "prefix.npz").read_bytes() == (
        tmp_path / "direct.npz"
    ).read_bytes()


def test_transport_preserves_lock_mass_and_caps_shared_free_curls():
    from gaussian_hair_groom.follicle_lod import family_measure

    rng = np.random.default_rng(57)
    parent = np.repeat(np.arange(5), 20)
    extended = (np.arange(100) % 20) < np.repeat([9, 1, 4, 0, 8], 20)
    source = {
        "parent": parent,
        "macro": parent // 2,
        "fine": rng.random(100) < 0.1,
        "extended": extended,
    }
    mass = rng.uniform(0.8, 1.2, len(parent))
    mass[extended & (parent == 0)] *= 4
    mass[extended & (parent == 2)] *= 0.18
    weight, order = family_measure(source, mass)
    np.testing.assert_allclose(
        np.bincount(parent, weights=mass), np.bincount(parent, weights=weight)
    )
    assert np.all(weight > 0)
    for seed in range(15):
        ids = progressive(weight, order, len(weight), seed, source["macro"])[0]
        np.testing.assert_array_equal(
            progressive(weight, order, 17, seed, source["macro"])[0], ids[:17]
        )
        count = np.bincount(parent[ids][extended[ids]], minlength=5)
        assert count.tolist()[:4] == [10, 1, 3, 0] and 3 <= count[4] <= 10
