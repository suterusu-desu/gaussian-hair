"""Invariants of the image-driven path. Synthetic fixtures only."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_hair_groom import body, flow, flow_guides, strand_fit, supply
from gaussian_hair_groom.interior_flow import interpolate
from gaussian_hair_groom.mcp_server import STAGES, TOOLS, schema
from gaussian_hair_groom.pipeline import Pipeline


def box():
    v = np.array(
        [[x, y, z] for z in (-10, 10) for y in (50, 150) for x in (-20, 20)], float
    )
    t = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])
    return v, t


def test_image_axis_contrast_and_patch_rescue():
    _, x = np.indices((64, 64))
    im = np.repeat((100 + 80 * np.cos(x * 1.2))[..., None], 3, axis=2).astype("u1")
    m = np.ones(x.shape)
    a, c = flow.tangents(im, m)
    assert a[12:-12, 12:-12, 0].mean() < -0.6
    assert c.mean() > 0.4
    assert not any(v.any() for v in flow.tangents(im, m * 0))
    uv = np.array([[15.5, 20.5]])
    weak = np.array([[-0.22, 0.0]])
    weight = flow.patch_weight(a, c, uv, weak)
    assert c[20, 15] * 0.22 < weight[0] <= c[20, 15] * 0.276
    assert flow.patch_weight(a, c, uv, -weak)[0] == pytest.approx(c[20, 15] * 0.22)


def test_sight_disjoint_view_and_depth_cutoff():
    v, t = box()
    field = {
        "x": np.array([[0.0, 0, 20], [0, 0, 45], [0, 0, -12]]),
        "cov": np.repeat(np.eye(3)[None], 3, axis=0),
        "opacity": np.ones((3, 1)) * 0.9,
    }
    sight = flow.Sight({"vertices": v, "triangles": t}, field, 1.0)
    cam = np.eye(4)
    k = np.array([[80, 0, 12], [0, 80, 12], [0, 0, 1.0]])
    assert sight(cam, k, (24, 24))[2].tolist() == [True, False, False]
    cam[0, 3] = 1000
    assert not sight(cam, k, (24, 24))[2].any()


def test_duplicate_sight_lines_share_weight():
    cameras = np.repeat(np.eye(4)[None], 3, axis=0)
    cameras[:2, 2, 3] = cameras[2, 0, 3] = 1
    w = flow.spread(cameras)
    assert w[0] == pytest.approx(w[1])
    assert w[:2].sum() == pytest.approx(w[2])
    assert w.mean() == pytest.approx(1)


def test_ridge_resists_outlier_and_tapers_before_isolated_rear_glare():
    cue = np.zeros((32, 13))
    cue[:, 4] = 1
    cue[13, 10] = 3
    assert np.all(flow_guides.ridge(cue, 0.2) == 4)
    lit = np.zeros(32, bool)
    lit[4:21] = True
    lit[12] = False
    lit[30] = True
    assert flow_guides.seam_extent(lit) == 20
    assert flow_guides.seam_extent(~np.ones(32, bool)) == 31


def test_leave_one_out_is_not_self_interpolation():
    roots = np.zeros((5, 3))
    roots[:, 0] = [0, 0, 2, 3, 4]
    paths = roots[:, None] + np.array([[0, 0, 0], [0, 4, 0]])[None]
    paths[0, 1, 2] = 10
    fresh = interpolate(roots, paths, roots, leave_out=True)
    np.testing.assert_allclose(fresh[:, 0], roots)
    np.testing.assert_allclose(fresh[0, 1], [0, 4, 0])
    with pytest.raises(ValueError, match="aligned"):
        interpolate(roots, paths, roots[::-1], leave_out=True)


def test_elastic_prepare_keeps_endpoints_and_ignores_degenerate_guides():
    x = np.arange(12)
    p = np.stack([x, x % 2, np.zeros(12)], -1).astype(float)
    sharp = strand_fit.prepare_guides(p[None], 1.0)
    np.testing.assert_array_equal(sharp[0], p)  # already beyond the turn budget
    p[:, 1] *= 0.14
    batch = np.stack([p, p + 1, p + 2, p + 3, p + 4])
    batch[3, 2] = batch[3, 1]
    q = strand_fit.prepare_guides(batch, 1.0)
    np.testing.assert_array_equal(q[:, [0, 1, -1]], batch[:, [0, 1, -1]])
    np.testing.assert_array_equal(q[3], batch[3])
    assert np.linalg.norm(np.diff(q[0], n=2, axis=0)) < np.linalg.norm(
        np.diff(p, n=2, axis=0)
    )
    sampled = strand_fit.respace(p, 2.0)
    np.testing.assert_allclose(sampled[[0, -1]], p[[0, -1]])
    assert np.linalg.norm(np.diff(sampled, axis=0), axis=-1).max() <= 2.001


def test_free_vertex_joints_do_not_span_roots():
    p = torch.tensor(
        [[0.0, 0, 0], [0, 1, 0], [0, 2, 0], [8, 1, 0], [9, 1, 0], [10, 1, 0]],
        requires_grad=True,
    )
    group = strand_fit.Strands(p, torch.tensor([0, 0, 0, 1, 1, 1]))
    assert group.joint.tolist() == [1, 4]
    assert group.edge.tolist() == [0, 1, 3, 4]
    cost = strand_fit.turning(p, group, 1.0)
    cost.backward()
    assert torch.isfinite(p.grad).all() and cost.item() < 1e-9
    one = torch.ones((1, 1))
    assert strand_fit.coverage(one * 0, one) == 2 * strand_fit.coverage(one, one * 0)
    pixel = torch.tensor([[[1.0, 0, 1, 0]]])
    axis = torch.tensor([[[-1.0, 0]]])
    assert strand_fit.direction(pixel, axis, one).item() == pytest.approx(np.pi / 2)
    assert strand_fit.direction(pixel, axis, one * 0).item() == 0


def test_demand_and_covered_mass():
    density = np.zeros((7, 9, 3))
    density[1, :, 1] = 1
    density[5, :, 1] = 3
    vol = SimpleNamespace(
        origin=np.zeros(3), density=density, support=np.ones_like(density), step=1.0
    )
    curves = np.array([[[x, y, 1.0] for y in range(9)] for x in (1, 5)])
    share = supply.demand(curves, vol, cell=1)
    np.testing.assert_allclose(share, [0.25, 0.75])
    backed = supply.demand(curves, vol, cell=1, under=(curves[1:], 0.5))
    assert backed[0] > share[0]
    _, weights = supply.corners(curves[:, 0] + 0.35, np.zeros(3), 1.0, density.shape)
    np.testing.assert_allclose(weights.sum(1), 1.0)


def test_flux_conserves_budget_without_replacing_a_scarce_curtain():
    lines = np.array([[[0, y, z] for y in range(0, 241, 20)] for z in (-60, 80)], float)
    options = SimpleNamespace(scale=1.0, temple_stop_y=60.0, center_z=0.0)
    field = {
        "x": lines.reshape(-1, 3),
        "cov": np.tile(np.eye(3), (26, 1, 1)),
        "opacity": np.ones(26),
    }
    target = supply.curtain_target(options, field)
    assert target is not None and 0 < target[-1] < 0.5
    front, size = supply.curtain_length(lines, target).T
    assert 0 < front[0] < size[0] and front[1] == 0
    idx = supply.allocate(
        lines,
        np.array([0.2, 0.8]),
        (0, 60, 200, 0, 0.21),
        100,
        np.random.default_rng(2),
    )
    assert len(idx) == 100 and (idx == 0).sum() == 30
    field["x"][:, 1] *= 0.1
    assert supply.curtain_target(options, field) is None


def test_body_spread_is_bidirectional_and_motion_preserves_screen_outline():
    values = body.spread(np.array([[0.0, 0, 3, 0, 0]]), np.ones((1, 5)), 1.0)
    np.testing.assert_array_equal(values, [[1, 2, 3, 2, 1]])
    v, t = box()
    p = np.array(
        [[[x, y, z] for y in range(0, 151, 5)] for x, z in ((-2, -6), (40, 0))], float
    )
    q = p.copy()
    stats = body.lay_over(q, v, t, 48.0)
    assert stats["through_body"] == 1 and stats["to_front"] == 1
    np.testing.assert_array_equal(q[:, :, :2], p[:, :, :2])
    np.testing.assert_array_equal(q[:, 0], p[:, 0])
    np.testing.assert_array_equal(q[1], p[1])
    assert np.all(q[0, 11:, 2] < -12.0)


def test_measured_job_runs_in_dependency_order(tmp_path):
    seen = []
    job = SimpleNamespace(meta={"splats": "existing.npz"}, root=tmp_path)
    for stage in STAGES:
        setattr(job, stage, lambda st=stage: seen.append(st))
    Pipeline.run(job)
    assert seen == ["head", "flow", "volume", "fit", "optimize", "groom", "finish"]
    assert set(schema("run_stage")["properties"]["stage"]["enum"]) == set(STAGES)
    assert all(callable(getattr(Pipeline, stage)) for stage in STAGES)
    assert all(schema(name)["additionalProperties"] is False for name in TOOLS)


def test_projected_bank_depth_integrates_diameter_and_protects_central_line():
    from gaussian_hair_groom.banks import bank_depth

    host = SimpleNamespace(
        width=100.0,
        center=np.zeros(3),
        part=np.array([[0.0, 0.0], [20.0, 0.0]]),
        side=lambda p: p[..., 0],
    )
    p = np.array([[[-7.0, -10, 5], [-1.0, -10, 5]], [[-8.0, -10, 11], [-2.0, -10, 11]]])
    g = {"points": p, "radii": np.full((2, 2), 0.04)}
    edges, tau = bank_depth(host, g, np.array([0.0, 0, 1.0]))
    assert not tau[1].any()
    np.testing.assert_allclose(np.sum(tau[0] * np.diff(edges) * 8.5), 2 * 6 * 0.08)


def test_body_only_seat_faces_are_never_exempt():
    from gaussian_hair_groom.pipeline import excluded_seats

    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2]])
    tris = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3]])
    mesh = {
        "vertices": v,
        "triangles": tris[:2],
        "scalp_faces": [1, 1],
        "exclude_faces": [0, 0],
    }
    body = SimpleNamespace(v=v, t=tris[[0, 2, 1]])

    def query(vertices, faces, p, r, seated):
        assert seated is False
        np.testing.assert_array_equal(faces, body.t[1:])
        np.testing.assert_allclose(r, 0.04 * 0.001)
        return np.array([[True], [False]])

    p = np.zeros((2, 3, 3))
    bad = excluded_seats(
        mesh, SimpleNamespace(query=query), p, np.full((2, 3), 0.04), body=body
    )
    assert bad.tolist() == [True, False]


def test_no_rear_field_on_missing_rays_even_in_negative_world_coordinates(monkeypatch):
    from gaussian_hair_groom import interior_flow

    host = SimpleNamespace(
        width=10.0,
        height=20.0,
        center=np.array([0.0, 0.0, -90.0]),
        scene=None,
        v=np.eye(3),
        cell=np.array([0]),
    )

    def miss(scene, origins, directions):
        return np.full(len(origins), -1), None, np.full(len(origins), 1.0e8)

    monkeypatch.setattr(interior_flow, "cast", miss)
    sample, stats = interior_flow.rear_grid(host, {"x": np.zeros((8, 3))}, 17)
    assert sample is None and stats["voxels"] == 0


def test_signless_tracing_and_insufficient_support():
    d = np.tile(np.array([0.0, 1.0, 0.0]), (24, 1))
    d[::2] *= -1
    x = np.zeros_like(d)
    x[:, 1] = np.linspace(-2, 2, len(x))
    normal = np.tile(np.array([0.0, 0.0, -1.0]), (len(d), 1))
    field = {"x": x, "direction": d, "normal": normal, "confidence": np.ones(len(x))}
    tracer = flow_guides.Tracer(field, 1.0, x)
    axis, _, _, live = tracer(np.zeros((1, 3)), d[1:2], normal[:1])
    assert live[0]
    np.testing.assert_allclose(axis, d[1:2])
    with pytest.raises(ValueError, match="support"):
        flow_guides.Tracer(field, 1.0, x[:2])


def test_interior_path_transfer_requires_measured_front_deficit():
    from gaussian_hair_groom.path_flux import redistribute

    p = np.array(
        [
            [[x, y, z] for y in range(0, 101, 10)]
            for x, z in [(4, -15), (-4, -10), (-12, 10)]
        ],
        float,
    )
    host = SimpleNamespace(height=90.0, width=100.0, center=np.zeros(3))
    field = {"x": p[:, -2], "direction": np.tile([0.0, 1.0, 0.0], (len(p), 1))}
    g = {"points": p.copy()}
    result = redistribute(
        host, g, field, np.random.default_rng(6), curtain=(0, 10, 100, 0, 0.2)
    )
    assert result["status"] == "no supported mass deficit"
    np.testing.assert_array_equal(g["points"], p)
