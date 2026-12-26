"""Analytic half-ray, physical, multiview and appearance regression cases."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

t = pytest.importorskip("torch")
pytest.importorskip("gsplat")
pytest.importorskip("embreex")

from gaussian_hair_groom.hair_blender import reviewed_material
from gaussian_hair_groom.mcp_server import schema
from gaussian_hair_groom.optical_depth import optical_integrals
from gaussian_hair_groom.rod_fit import camera_batches, optimize_rods, rod_energy
from gaussian_hair_groom.rod_geometry import signed_mask, spline_basis, turns
from gaussian_hair_groom.rod_packing import pressure_step, settle_rods
from gaussian_hair_groom.rod_skin import fair, palette
from gaussian_hair_groom.strand_fit import Solid


def test_calibrated_half_ray():
    field = {"x": [[0, 0, 10]], "cov": [np.diag([1, 1, 4])], "opacity": [0.75]}
    r, tau, h, rank = optical_integrals(
        np.zeros(3),
        np.array([[0.0, 0.0, 10.0]]),
        field,
        reach=20,
        footprint=0,
        quantile=0.5,
    )[0]
    assert r == 10 and rank == 1
    assert tau == pytest.approx(np.log(4) * 0.5)
    assert h == pytest.approx(1.34898, abs=0.01)


def test_sparse_shell_and_orthogonal_directors():
    field = {
        "x": np.array([[0, 0, 11], [0, 0, 11], [0, 0, 38]]),
        "cov": np.array([np.diag(d) for d in [[4.0, 1, 1], [1.0, 4, 1], [1.0, 1, 1]]]),
        "opacity": [0.61, 0.61, 0.005],
    }
    ray = np.array([[0.0, 0.0, 5.0]])
    _, _, h, rank = optical_integrals(np.zeros(3), ray, field, reach=48, footprint=0)[0]
    assert h < 8 and rank == pytest.approx(2)
    field["opacity"] = [0.0, 0.0, 0.0]
    assert tuple(optical_integrals(np.zeros(3), ray, field, reach=48)[0, 1:]) == (
        0.0,
        0.0,
        1.0,
    )


def test_single_image_and_accidental_camera_reuse():
    rng = np.random.default_rng(5)
    for n, b in [(8, 8), (17, 16), (27, 9), (253, 8)]:
        ids = np.array(list(camera_batches(n, b, 93, rng)))
        assert all(len(set(row)) == b for row in ids)
        assert np.ptp(np.bincount(ids.ravel(), minlength=n)) <= 1
    with pytest.raises(ValueError):
        list(camera_batches(20, 1, 5, rng))


def test_signed_and_clamped():
    mask = np.zeros((20, 20))
    mask[6:12, 4:16] = 1
    d = signed_mask(mask)
    assert d[8, 8] < 0 and d[0, 0] > 0
    b = spline_basis(31, 7)
    assert np.allclose(b.sum(1), 1) and b[0, 0] == 1 and b[-1, -1] == 1
    with pytest.raises(ValueError):
        spline_basis(31, 3)


def plane():
    solid = Solid.__new__(Solid)
    solid.floor = None
    solid.low = np.array([-4.0, -4.0, 0.0])
    solid.step = 1.0
    solid.grid = np.broadcast_to(
        np.arange(9, dtype="f4")[:, None, None] - 4, (9, 9, 9)
    ).copy()
    return solid.to("cpu")


def test_density_conservation_and_unilateral_contact():
    x = t.tensor([[[0.1, 0.31, 1.0], [0.2, 0.26, 2.0], [0.4, 0.4, 3.0]]])
    v = t.tensor([[0.2, 0.1, 0.1]])
    push, rho = pressure_step(x, v, cell=0.8, limit=1)
    t.testing.assert_close(rho.sum() * 0.8**3, v.sum())
    assert push.abs().max() == 0
    p = plane()
    e = rod_energy(x, x, t.zeros(1, 3), p)
    assert not t.any(e)
    moving = x.clone().requires_grad_()
    result = rod_energy(moving - 0.28, x, t.tensor([[0.0, 0.3, 0.6]]), p)
    assert result[-1] > 0 and result[2] > 0
    result[-1].backward()
    assert moving.grad[0, 1, 0] < 0 and moving.grad[0, 2, 0] < 0


def test_actual_accumulated_fit_and_packing():
    p = np.array(
        [[[x, y, 4.0] for y in np.linspace(-1, 1, 9)] for x in (0.4, 1.2, 2.5)], "f"
    )
    seed = {"rest": p, "feather": np.ones(3), "normal": np.tile([1.0, 0, 0], (3, 1))}
    a = np.ones((14, 14), "f")
    views = [
        {
            "K": np.array([[6.0, 0, 7], [0, 6, 7], [0, 0, 1]], "f"),
            "W": np.eye(4, dtype="f"),
            "matte": np.pad(a[3:-3, 3:-3], 3),
            "depth": 9 * a,
            "rgb": np.full((14, 14, 3), 55 + i, "u1"),
            "weight": a * 0.5,
            "axis": np.dstack((a, a * 0)),
        }
        for i in range(8)
    ]
    model, report = optimize_rods(seed, views, plane(), device="cpu", steps=2, modes=4)
    assert report["visits"] == [2] * 8
    assert model["coeff"].shape == (3, 4, 4) and np.any(model["coeff"] != 0)
    np.testing.assert_array_equal(model["points"][:, 0], p[:, 0])
    settled, _ = settle_rods(model, seed, plane(), stations=16, device="cpu", steps=2)
    np.testing.assert_array_equal(settled[:, 0], p[:, 0])
    assert np.isfinite(settled).all()


def test_camera_mass_changes_fit_without_moving_roots_or_repeating_cameras():
    p = np.array(
        [[[x, y, 4.0] for y in np.linspace(-1, 1, 9)] for x in (0.4, 1.2, 2.5)], "f"
    )
    seed = {"rest": p, "feather": np.ones(3), "normal": np.tile([1.0, 0, 0], (3, 1))}
    a = np.ones((14, 14), "f")

    def fit(sign):
        photos = []
        for side in (-1, 1):
            for _ in range(4):
                mask = np.roll(np.pad(a[3:-3, 3:-3], 3), 3 * side, axis=1)
                photos.append(
                    {
                        "camera_share": 1 + sign * side * 0.95,
                        "K": np.array([[6.0, 0, 7], [0, 6, 7], [0, 0, 1]], "f"),
                        "W": np.eye(4, dtype="f"),
                        "matte": mask,
                        "depth": 9 * a,
                        "rgb": np.full((14, 14, 3), 55, "u1"),
                        "weight": a * 0.5,
                        "axis": np.dstack((a, a * 0)),
                    }
                )
        model, stats = optimize_rods(
            seed, photos, plane(), device="cpu", steps=2, modes=4
        )
        assert stats["visits"] == [2] * len(photos)
        np.testing.assert_array_equal(model["points"][:, 0], p[:, 0])
        return model["points"]

    left = fit(-1)
    right = fit(1)
    assert np.mean(right[:, -1, 0]) > np.mean(left[:, -1, 0])


def test_fair_corner_and_optical_taper():
    p = np.zeros((2, 40, 3))
    p[:, :, 0] = np.arange(40)
    p[:, 20:, 1] = np.arange(20)
    q = fair(p, ceiling=8)
    assert turns(q).max() < 15
    np.testing.assert_allclose(q[:, 0], p[:, 0], atol=1e-8)
    rng = np.random.default_rng(0)
    ids = np.arange(3)
    out = palette(
        {"colors": np.full((3, 3), 0.03)},
        {"color": np.ones((3, 4, 3))},
        ids,
        ids,
        rng,
        np.array([0.0, 1.0, 1.0]),
        np.array([False, False, True]),
        48,
    )
    a, b, c = out["radii"][:, 0]
    assert 0.02 <= a <= 0.026 and 0.028 <= b <= 0.052 and 0.018 <= c <= 0.026
    assert np.allclose(out["radii"][:, -1], 0.004)


@pytest.mark.parametrize(
    "gradient,tips", [(False, False), (True, False), (True, True), (False, True)]
)
def test_pigment_does_not_alter_scattering(monkeypatch, gradient, tips):
    from collections import defaultdict

    class Nodes(list):
        def new(self, kind):
            node = SimpleNamespace(
                bl_idname=kind,
                inputs=defaultdict(SimpleNamespace),
                outputs=defaultdict(SimpleNamespace),
            )
            self.append(node)
            return node

    links = []
    tree = SimpleNamespace(
        nodes=Nodes(), links=SimpleNamespace(new=lambda a, b: links.append((a, b)))
    )
    materials = SimpleNamespace(new=lambda name: SimpleNamespace(node_tree=tree))
    monkeypatch.setitem(
        sys.modules, "bpy", SimpleNamespace(data=SimpleNamespace(materials=materials))
    )
    reviewed_material(gradient, tips)
    shader = next(
        n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfHairPrincipled"
    )
    assert [
        shader.inputs[k].default_value
        for k in ("IOR", "Roughness", "Radial Roughness", "Random Roughness")
    ] == [1.55, 0.25, 0.315, 0.19]
    assert all(dst is not shader.inputs["Roughness"] for _, dst in links)


def test_stage():
    assert "rods" in schema("run_stage")["properties"]["stage"]["enum"]


def test_rod_pipeline_has_no_free_vertex_warmup(tmp_path):
    from gaussian_hair_groom.pipeline import Pipeline

    job = Pipeline.__new__(Pipeline)
    job.root = tmp_path
    job.meta = {"rods": {}}
    job.surface = lambda: (None, SimpleNamespace(config=SimpleNamespace(scale=1.0)))
    p = np.zeros((2, 10, 3))
    p[:, :, 1] = np.arange(10)
    p[1, :, 0] = 4
    np.savez(tmp_path / "initial.npz", curves=p, host=[2, 5], width=np.ones(2))
    job.optimize()
    bound = np.load(job.fitted())
    assert np.array_equal(bound["host"], [2, 5])
    np.testing.assert_allclose(bound["curves"][:, 0], p[:, 0])


def test_rod_failure_preserves_source_and_reuses_seed(tmp_path, monkeypatch):
    from gaussian_hair_groom import rods
    from gaussian_hair_groom.pipeline import Pipeline

    job = Pipeline.__new__(Pipeline)
    job.root = tmp_path
    job.meta = {}
    job.tag = "initial"
    current = job.root / "groom.npz"
    current.write_bytes(b"seed")

    def build(job, source, stage):
        assert source.read_bytes() == b"seed"
        (stage / "groom.npz").write_bytes(b"new")
        return {"ok": True}

    def reject(stage, standing=False):
        assert standing
        raise ValueError("contact")

    monkeypatch.setattr(rods, "reconstruct", build)
    job.check = reject
    with pytest.raises(ValueError, match="contact"):
        job.rods()
    assert current.read_bytes() == b"seed"
    job.check = lambda folder, standing=False: (folder / "check.json").write_text("{}")
    job.rods()
    assert current.read_bytes() == b"new"
    job.rods()
    job.tag = "changed"
    with pytest.raises(ValueError, match="Rebuild"):
        job.rods()


def test_curtain_prior_uses_depth_and_respects_budget():
    from gaussian_hair_groom.rod_geometry import curtain_budget

    h = SimpleNamespace(center=np.zeros(3), width=10.0)
    p = np.array([[-2, 15, -1], [2, 15, -1], [2, 15, 3], [-2, 15, 3]] * 10, float)
    order = np.argsort(-p[:, 2])
    field = {"x": p, "opacity": np.tile([0.8, 0.7, 0.2, 0.1], 10)}
    chosen = curtain_budget(h, {"points": p[:, None]}, order, field, 12)
    assert len(np.unique(chosen)) == 12
    assert (p[chosen, 2] < 0).sum() > 6
    assert np.any(p[chosen, 2] > 0)


def test_optical_correction_respects_roots_and_faint_outliers():
    from gaussian_hair_groom.rod_geometry import shell_deficit

    chart = SimpleNamespace(
        center=np.zeros(3), sample=lambda x: np.tile([9.0, 1.0, 5.0, 2.0], (len(x), 1))
    )
    f = {
        "x": np.array([[0.0, -18, 0], [0, -18, 0], [0, -50, 0]]),
        "opacity": np.array([0.8, 0.8, 0.001]),
    }
    h = np.array([[0.0, 6.0, 6.0, 6.0]])
    p = np.zeros((1, 4, 3))
    p[:, :, 1] = -9 - h
    delta = shell_deficit(chart, f, h, p)
    assert delta[0, 0] == 0
    assert np.allclose(delta[0, 1:], 3.0)


def test_unsupported_budget_fails_before_setup():
    from gaussian_hair_groom.rods import reconstruct

    job = SimpleNamespace(train=list(range(20)), device="cpu")
    for invalid in (
        {"batch": 1},
        {"target": 201, "count": 10},
        {"modes": 2},
        {"steps": 0},
    ):
        with pytest.raises(ValueError):
            reconstruct(job, None, None, **invalid)


def test_compact_bundle_curve_qualification():
    from gaussian_hair_groom.rod_skin import skin

    rng = np.random.default_rng(52)
    n = 6
    count = 96
    tri = np.array([[-10.0, 0, -10], [0.0, 0.0, 10], [10.0, 0.0, -10]])
    from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh

    scene = EmbreeScene()
    mesh = TriangleMesh(scene, tri.astype("f"), np.array([[0, 1, 2]], "i"))
    host = SimpleNamespace(
        v=tri,
        t=np.array([[0, 1, 2]]),
        cell=np.array([0]),
        scene=scene,
        mesh=mesh,
        part=np.array([[-8.0, 0.0], [8.0, 0.0]]),
        center=np.array([0.0, 10.0, 0.0]),
        side=lambda x: x[..., 0],
        normals=lambda i: np.tile([0.0, 1.0, 0.0], (len(i), 1)),
        bad=lambda p, r, f: np.zeros(len(p), bool),
    )
    chart = SimpleNamespace(feather=lambda r: np.ones(len(r)))
    scalp = SimpleNamespace(udim=np.array([1001]), uv=np.zeros((1, 3, 2)))
    arc = np.tile(np.linspace(0, 54, count, dtype="f"), (n, 1))
    p = np.stack([arc * 0.92, arc * 0.39, arc * 0], axis=-1)
    g = {"points": p, "host": np.zeros(n, int), "colors": np.full((n, 3), 0.025)}
    seed = {"ids": np.arange(n), "feather": np.ones(n)}
    frame = {
        "p": p,
        "arc": arc,
        "d": p[:, :, 1],
        "n": np.tile([0.0, 1.0, 0.0], (n, count, 1)),
        "axis": np.tile([0.0, 0.0, 1.0], (n, count, 1)),
        "up": np.tile([-0.39, 0.92, 0.0], (n, count, 1)),
        "spread": arc * 0 + 0.04,
        "curly": False,
    }
    model = {"color": np.ones((n, 7, 3))}
    output, ok = skin(
        host, scalp, chart, g, seed, model, frame, np.arange(n), np.zeros(n, bool), rng
    )
    assert ok.any()
    np.testing.assert_allclose(output["points"][:, 0], output["bary"] @ tri, atol=1e-5)
    assert turns(output["points"]).max() < 15
