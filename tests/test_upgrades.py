import asyncio
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from curvilinear_groom.auto_seed import boundary, streamlines, weighted_cloud
from curvilinear_groom.drape import forward_wave
from curvilinear_groom.finish_fields import pigment, settle, spacing
from curvilinear_groom.hair_blender import boundary_fade
from curvilinear_groom.hair_optimize import optimize, spline_basis
from curvilinear_groom.hair_volume import Volume
from curvilinear_groom.mcp_server import dispatch, manifest, schema
from curvilinear_groom.mesh_guides import ridges, shell_volume
from curvilinear_groom.pipeline import Pipeline
from curvilinear_groom.raycast import EmbreeScene, TriangleMesh
from curvilinear_groom.strand_clearance import Probe


def field():
    a = np.ones((32, 100, 32), "f4")
    v = Volume(np.zeros(3), 1, a.copy(), a.copy())
    v.orientation = np.zeros((6, *a.shape), "f4")
    v.orientation[3] = 1
    return v


def test_zero_stroke_tracing_and_missing_support():
    v = field()
    y = np.arange(1, 98, dtype=float)
    xyz = np.vstack(
        [
            np.column_stack([16 + 6 * np.cos(y / 13), y, np.full_like(y, z)])
            for z in [8, 24]
        ]
    )
    cloud = {"x": xyz, "opacity": np.ones(len(xyz))}
    x, w = weighted_cloud(v, cloud)
    traces = list(streamlines(v, x, w, 2))
    assert len(traces) == 2 and all(
        np.ptp(p[:, 0]) > 8 and np.ptp(p[:, 1]) > 85 for p in traces
    )
    mesh = trimesh.creation.icosphere(radius=10)
    host = {
        "vertices": mesh.vertices + 16,
        "triangles": mesh.faces,
        "scalp": np.ones(len(mesh.vertices)),
        "exclude": np.zeros(len(mesh.vertices)),
    }
    bounds = boundary(host, v)
    assert len(bounds["part_x_by_z"]) > 1
    v.support.fill(0)
    with pytest.raises(ValueError):
        weighted_cloud(v, cloud)
    with pytest.raises(ValueError):
        boundary(host, v)
    with pytest.raises(ValueError):
        list(streamlines(v, x, w, 0))


def test_cubic_reproduces_linear_arc_and_scales():
    p = np.zeros((2, 36, 3))
    p[:, :, 1] = np.linspace(0, 1, 36) * np.array([[80], [450]])
    basis, n = spline_basis(p, 18)
    assert list(n) == [11, 26]
    for path, matrix, k in zip(p, basis, n, strict=True):
        np.testing.assert_allclose(
            matrix[:, :k] @ np.linspace(0, path[-1, 1], k), path[:, 1], atol=1e-4
        )
        assert not matrix[:, k:].any()
    with pytest.raises(ValueError):
        spline_basis(p, 0)
    with pytest.raises(ValueError):
        spline_basis(p * 0, 18)


@pytest.mark.parametrize(
    "opts", [{"batch": 0}, {"batch": True}, {"fine": 15}, {"batch": 9}]
)
def test_bad_optimizer_rejected_before_loading_views(opts):
    with pytest.raises(ValueError, match="resolution or batch"):
        optimize(
            SimpleNamespace(frames=[1, 2]),
            None,
            None,
            None,
            "cpu",
            32,
            10,
            "beta",
            [0],
            [1],
            options=opts,
        )


def test_pigment_preserves_neutral_and_shares_lock_gain():
    v = field()
    x = np.column_stack([np.full(90, 10.0), np.arange(90), np.full(90, 10.0)])
    a = {
        "points": np.tile(x, (2, 1, 1)),
        "colors": np.full((2, 3), 0.03),
        "parent": np.array([6, 6]),
    }
    cloud = {"x": x, "rgb": np.full_like(x, 0.35), "opacity": np.ones(len(x))}
    pigment(a, v, cloud)
    np.testing.assert_allclose(a["tip_colors"], 0.03, atol=1e-6)
    cloud["rgb"][:25] *= 0.5
    pigment(a, v, cloud)
    assert np.all(a["root_colors"] < a["colors"])
    np.testing.assert_array_equal(a["root_colors"][0], a["root_colors"][1])
    cloud["rgb"][2, 1] = np.nan
    with pytest.raises(ValueError):
        pigment(a, v, cloud)


def test_radius_spacing_soft_envelope_and_pins():
    v = field()
    v.density[12:] = 0
    p = np.zeros((2, 30, 3))
    p[:, :, 0] = 18
    p[:, :, 1] = np.arange(30)
    p[1, :, 2] = 0.1
    before = p.copy()
    settle(p, v, margin_mm=1)
    np.testing.assert_array_equal(p[:, :2], before[:, :2])
    assert np.max(p[:, -1, 0]) < 16
    near = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    d = spacing(near, 0.6)
    np.testing.assert_allclose(d.sum(0), 0)
    assert np.linalg.norm(np.diff(near + d, axis=0)) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        settle(p, v, spacing_mm=-1)
    v.support.fill(0)
    with pytest.raises(ValueError):
        settle(p, v)


def test_mask_fade_matches_binary_edge():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    t = np.array([[0, 1, 2], [1, 2, 3]])
    a = boundary_fade(v, t, [0], 2)
    np.testing.assert_allclose(a[:3], [0.5, 0, 0])
    with pytest.raises(ValueError):
        boundary_fade(v, t, [0], 0)


@pytest.mark.parametrize("ext", ["glb", "obj"])
def test_direct_shell(tmp_path, ext):
    host = trimesh.creation.icosphere(radius=60, subdivisions=3)
    np.savez(
        tmp_path / "host.npz",
        vertices=host.vertices,
        triangles=host.faces,
        scalp=host.vertices[:, 1] < 0,
        exclude=host.vertices[:, 1] >= 0,
    )
    u = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    heights = np.linspace(-71, 110, 110)
    radius = np.minimum(
        1, np.sqrt(np.maximum(0, 1 - (np.minimum(heights, 0) / 73) ** 2))
    )[:, None] * (74 + 3 * np.cos(10 * u))
    xyz = np.stack(
        [
            radius * np.cos(u),
            np.broadcast_to(heights[:, None], radius.shape),
            radius * np.sin(u),
        ],
        2,
    ).reshape(-1, 3)
    t = np.arange(len(xyz) - 128)
    shell = trimesh.Trimesh(xyz, np.column_stack([t, t + 1, t + 128]), process=False)
    name = "hair." + ext
    shell.export(tmp_path / name)
    path = tmp_path / "capture.json"
    doc = {"mesh": "host.npz", "mesh_guides": {"shell": name, "count": 12}}
    path.write_text(json.dumps(doc))
    job = Pipeline(path)
    job.mesh_guides()
    a = np.load(tmp_path / "initial.npz")
    assert len(a["host"]) >= 2 and (a["view"] == -1).all()
    _, s = job.surface()
    np.testing.assert_allclose(a["curves"][:, 0], s.centers[a["host"]], atol=1e-5)
    path.write_text(json.dumps(dict(doc, train=[0])))
    with pytest.raises(ValueError):
        Pipeline(path)
    with pytest.raises(ValueError):
        list(ridges(xyz * 0, np.zeros(3), 3, 1))
    with pytest.raises(ValueError):
        shell_volume(xyz, 0)


def test_front_wave_is_seated_and_clears_block(tmp_path):
    m = trimesh.creation.box(extents=[70, 40, 20])
    scene = EmbreeScene()
    handle = TriangleMesh(scene, m.vertices.astype("f"), m.faces.astype("i"))
    s = SimpleNamespace(v=m.vertices, t=m.faces, scene=scene, handle=handle)
    p = np.zeros((1, 101, 3))
    p[0, :, 1] = np.linspace(-110, 80, 101)
    p[0, :, 2] = 18
    before = p.copy()
    fit = p.copy()
    fit[:, :, 2] = 0
    options = {
        "guides": [0],
        "anchor_mm": -60,
        "region_mm": [-5, 5, 20],
        "blend_mm": [-95, -45],
        "shoulder_mm": -30,
        "margin_mm": 5,
        "min_length_mm": 70,
    }
    data = {
        "points": p,
        "radii": np.full((1, 101), 0.04),
        "host": np.array([0]),
        "parent": np.array([0]),
    }
    probe = Probe(tmp_path)
    result = forward_wave(s, probe, data, fit, **options)
    assert result["changed"] == 1 and np.all(p[0, abs(p[0, :, 1]) < 20, 2] < -10)
    np.testing.assert_array_equal(p[:, :2], before[:, :2])
    with pytest.raises(ValueError):
        forward_wave(s, probe, data, fit, **dict(options, guides=[-1]))


def test_mcp_local_schema_and_path_fences(tmp_path):
    folder = tmp_path / "demo"
    folder.mkdir()
    path = folder / "capture.json"
    host = folder / "base.npz"
    np.savez(
        host,
        vertices=np.eye(3),
        triangles=np.array([[0, 1, 2]]),
        scalp_faces=[1],
        exclude_faces=[0],
    )
    m = {"mesh": "base.npz", "mesh_guides": {"shell": "base.npz"}}
    path.write_text(json.dumps(m))
    assert dispatch(tmp_path, "inspect_capture", {"job": "demo"})["eligible_faces"] == 1
    assert not schema("run_stage")["additionalProperties"]
    for args in [
        {"job": "demo", "stage": "__dict__"},
        {"job": "demo", "stage": "fit"},
        {"job": "demo", "stage": "finish", "output": "extra"},
    ]:
        with pytest.raises(ValueError):
            dispatch(tmp_path, "run_stage", args)
    for key in ["../demo", "demo/sub", "x:y", "demo & echo", "CON", None]:
        with pytest.raises(ValueError):
            manifest(tmp_path, key)
    for key in ["../base.npz", "file:stream", "x.obj", "a\\b.npz"]:
        path.write_text(json.dumps(dict(m, mesh=key)))
        with pytest.raises(ValueError):
            manifest(tmp_path, "demo")
    path.write_text(json.dumps(m))
    shell = folder / "foreign.obj"
    shell.write_text("mtllib outside.mtl\n")
    path.write_text(json.dumps(dict(m, mesh_guides={"shell": shell.name})))
    with pytest.raises(ValueError):
        manifest(tmp_path, "demo")
    path.write_text(json.dumps(m))
    os.link(host, folder / "groom.npz")
    with pytest.raises(ValueError):
        manifest(tmp_path, "demo")


def test_optional_stdio_client(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from curvilinear_groom.mcp_server import TOOLS

    folder = tmp_path / "demo"
    folder.mkdir()
    np.savez(
        folder / "base.npz",
        vertices=np.eye(3),
        triangles=np.array([[0, 1, 2]]),
        scalp_faces=[1],
        exclude_faces=[0],
    )
    doc = {"mesh": "base.npz", "mesh_guides": {"shell": "base.npz"}}
    (folder / "capture.json").write_text(json.dumps(doc))

    async def exercise():
        cfg = StdioServerParameters(
            command=sys.executable,
            args=["-B", "-m", "curvilinear_groom.mcp_server", "--root", str(tmp_path)],
        )
        async with (
            stdio_client(cfg) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            tools = await client.list_tools()
            assert {t.name for t in tools.tools} == set(TOOLS)
            response = await client.call_tool("inspect_capture", {"job": "demo"})
            assert (
                not response.isError
                and json.loads(response.content[0].text)["eligible_faces"] == 1
            )
            invalid = await client.call_tool(
                "run_stage", {"job": "demo", "stage": "check", "extra": "arbitrary"}
            )
            assert invalid.isError

    asyncio.run(exercise())
