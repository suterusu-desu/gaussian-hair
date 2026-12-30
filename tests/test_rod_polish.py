"""Geometric checks on curvature, planar folded locks and untouched seats."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.__main__ import main
from gaussian_hair_groom.rod_geometry import distances, turns
from gaussian_hair_groom.rod_polish import polish, shape
from gaussian_hair_groom.strand_clearance import Probe


def fibers(*, folded=False, count=24):
    # Nearly coincident locks on a flat scalp, with a gradual rise away
    # from the host. Looking down the bend plane gives an apparent cut
    # even though every strand extends well beyond the turnaround.
    u = np.arange(128, dtype=float)
    theta = np.clip((u - 71) / 16, 0, 1) * np.pi if folded else np.zeros_like(u)
    x = np.cumsum(np.cos(theta))
    y = np.cumsum(np.sin(theta))
    path = np.stack((x - 31, y - 47, 0.12 * u), axis=-1)
    p = np.broadcast_to(path, (count, len(path), 3)).copy()
    p[:, :, 1] += np.linspace(-0.6, 0.6, count)[:, None]
    return p, np.tile([0.0, 0.0, 1.0], (count, 1)), np.zeros(count, int)


def test_turnaround_loses_common_bend_plane_without_clipping_shafts():
    p, normals, parent = fibers(folded=True)
    before = p.copy()
    q = shape(p, normals, parent)
    np.testing.assert_array_equal(p, before)
    np.testing.assert_array_equal(p[:, :2], q[:, :2])
    np.testing.assert_array_equal(q, shape(p, normals, parent))
    assert np.std(q[:, 68:94, 2] - p[:, 68:94, 2], axis=0).max() > 0.65
    assert np.all(q[:, -1, 0] < q[:, 81, 0] - 30)
    assert np.abs(distances(q).sum(1) / distances(p).sum(1) - 1).max() <= 0.065
    assert np.linalg.norm(q - p, axis=2).max() <= 7.0001
    assert turns(q).max() < 14.94
    # No camera-facing assumptions: transform the entire physical input.
    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    shift = np.array([7.0, -10.0, 9.0])
    rotated = shape(p @ rotation + shift, normals @ rotation, parent)
    np.testing.assert_allclose(rotated, q @ rotation + shift, atol=1e-6)


def test_parallel_departures_and_ends_vary_but_isolated_shaft_does_not():
    p, normals, parent = fibers()
    q = shape(p, normals, parent)
    np.testing.assert_array_equal(p[:, :2], q[:, :2])
    assert np.std(q[:, 7, 1] - p[:, 7, 1]) > 0.25
    assert np.ptp(q[:, -1, 0]) > 1.0
    np.testing.assert_array_equal(p[:, 30:90], q[:, 30:90])
    np.testing.assert_array_equal(p[:1], shape(p[:1], normals[:1], parent[:1]))
    with pytest.raises(ValueError, match="32 stations"):
        shape(p[:, :20], normals, parent)


def test_polish_sibling_keeps_optics_and_rejects_colliding_changes(
    tmp_path, monkeypatch
):
    from gaussian_hair_groom import pipeline

    p, normals, parent = fibers()
    prior = shape(p, normals, parent)
    # A triangle tangent to a displaced hair but clear of all source
    # centerlines forces restoration of just that measured strand.
    sample = np.argmax(prior[:, 7, 1])
    contact = prior[sample, 7]
    assert contact[1] > p[:, 7, 1].max() + 0.1
    vertices = np.vstack(
        (
            [[-160, -160, 0], [160, -160, 0], [-160, 160, 0], [160, 160, 0]],
            [[130.0, 0.0, 12.0], [130.0, 1.0, 12.0], [130.0, 0.0, 13.0]],
        )
    )
    triangles = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    render = vertices.copy()
    render[4:] = contact + np.array(
        [[0.0, -0.04, -0.05], [0.0, 0.04, -0.05], [0.0, 0, 0.05]]
    )
    mesh = tmp_path / "render.npz"
    np.savez(mesh, vertices=render, triangles=triangles)
    src = tmp_path / "fit"
    src.mkdir()
    camera = src / "capture.json"
    camera.write_text(json.dumps({"scene_npz": "scene.npz", "mesh": "../render.npz"}))
    (src / "scene.npz").write_bytes(b"scene")
    (src / "rods.json").write_text("{}")
    b = (p[:, 0, :2] + 160) / 320
    radii = np.broadcast_to(np.linspace(0.04, 0.005, p.shape[1]), p.shape[:2])
    data = {
        "points": p.reshape(-1, 3),
        "parent": parent,
        "host": np.zeros(len(p), int),
        "bary": np.column_stack((1 - b.sum(1), b)),
        "offsets": np.arange(len(p) + 1) * p.shape[1],
        "radii": radii.ravel(),
        "roughness": np.full(p.shape[:2], 0.34),
        "sample_id": np.arange(len(p)),
    }
    np.savez(src / "groom.npz", **data)
    archive = (src / "groom.npz").read_bytes()
    original = pipeline.Pipeline

    def stub(manifest):
        job = object.__new__(original)
        job.root, job.meta, job.tag = manifest.parent, {}, "synthetic"
        job.mesh = {
            "vertices": vertices,
            "triangles": triangles,
            "scalp_faces": np.array([1, 1, 0]),
            "exclude_faces": np.array([0, 0, 1]),
        }
        scalp = SimpleNamespace(v=vertices, t=triangles, eligible=np.array([0, 1]))
        job.surface = lambda: (None, scalp)
        job._probe = lambda: Probe(job.root, native=False)
        return job

    monkeypatch.setattr(pipeline, "Pipeline", stub)
    out = tmp_path / "candidate"
    main(["polish", str(camera), "--mesh", str(mesh), "--out", str(out)])
    assert (src / "groom.npz").read_bytes() == archive
    assert (out / "capture.json").read_bytes() == camera.read_bytes()
    assert (out / "scene.npz").read_bytes() == b"scene"
    assert not (src / "check-mesh.json").exists()
    checks = json.loads((out / "check-mesh.json").read_text())
    for key in ("fit", "render"):
        assert checks[key]["strands"] == len(p)
        assert checks[key]["neutral"]["affected_strands"] == 0
    with np.load(out / "groom.npz") as disk:
        for k, value in data.items():
            if k != "points":
                np.testing.assert_array_equal(disk[k], value)
        q = disk["points"].reshape(p.shape)
        np.testing.assert_array_equal(q[sample], p[sample])
        assert np.any(q != p)
    with pytest.raises(FileExistsError):
        polish(camera, out, mesh=mesh)
    with pytest.raises(ValueError, match="sibling"):
        polish(camera, src / "new", mesh=mesh)
    # No partial publication when the registered host moves a root.
    render[0, 0] += 0.2
    np.savez(mesh, vertices=render, triangles=triangles)
    with pytest.raises(ValueError, match="bound root"):
        polish(camera, tmp_path / "bad", mesh=mesh)
    assert not (tmp_path / "bad").exists()
