"""A render host can change unbound anatomy, never a binding or a shaft."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.__main__ import main
from gaussian_hair_groom.pipeline import Pipeline
from gaussian_hair_groom.strand_clearance import Probe


def scene(root):
    vertices = np.array(
        [
            [-20, -20, 0],
            [20, -20, 0],
            [-20, 20, 0],
            [20, 20, 0],
            [0, -7, 0.8],
            [0, -5, 0.8],
            [0, -6, 1.5],
        ],
        float,
    )
    triangles = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    scalp = SimpleNamespace(v=vertices, t=triangles, eligible=np.array([0]))
    (root / "capture.json").write_text("{}")
    job = object.__new__(Pipeline)
    job.root = root
    job.meta = {}
    job.tag = hashlib.sha256(b"{}").hexdigest()
    job.mesh = dict(
        vertices=vertices,
        triangles=triangles,
        scalp_faces=np.array([1, 0, 0]),
        exclude_faces=np.array([0, 1, 1]),
    )
    job.surface = lambda: (None, scalp)
    job._probe = lambda: Probe(root, native=False)
    np.savez(
        root / "groom.npz",
        host=np.array([0]),
        bary=np.array([[0.30, 0.35, 0.35]]),
        points=np.array([[-6.0, -6.0, z] for z in [0, 0.45, 1.6, 2.0]]),
        offsets=np.array([0, 4]),
        radii=np.full(4, 0.04),
    )
    return job, vertices.copy(), triangles.copy()


def test_checkout_checks_native_radii_on_both_surfaces_and_preserves_capture(tmp_path):
    job, v, t = scene(tmp_path)
    target = tmp_path / "render.npz"
    v[4:, 0] = -5.94
    np.savez(target, vertices=v, triangles=t)
    job.check()
    original = (tmp_path / "check.json").read_bytes()
    groom = (tmp_path / "groom.npz").read_bytes()
    host, record = job.check(mesh=target)
    assert record["fit"] == record["render"] == json.loads(original)
    assert record["registered_host"]["changed_vertices"] == 3
    assert record["registered_host"]["root_triangles"] == 1
    assert (
        record["registered_host"]["mesh_sha256"]
        == hashlib.sha256(target.read_bytes()).hexdigest()
    )
    assert (
        record["registered_host"]["groom_sha256"] == hashlib.sha256(groom).hexdigest()
    )
    assert (tmp_path / "capture.json").read_bytes() == b"{}"
    assert (tmp_path / "check.json").read_bytes() == original
    assert (tmp_path / "groom.npz").read_bytes() == groom
    assert job.mesh["vertices"][4, 0] == 0
    # Stop 30 microns from the centerline of a 40-micron radius shaft.
    # The ray never hits the moved patch. The tapered sweep must hit it.
    v[4:, 0] = -5.97
    np.savez(target, vertices=v, triangles=t)
    with pytest.raises(ValueError, match="changed during"):
        host.confirm()
    with pytest.raises(ValueError, match="radius_contacts_beyond_follicle"):
        job.check(mesh=target)
    with pytest.raises(ValueError, match="radius_contacts_beyond_follicle"):
        job.package(mesh=target)
    assert not (tmp_path / "package").exists()
    # The reverse also fails. A clear new surface cannot rescue a bad fit.
    job.mesh["vertices"][4:, 0] = -5.97
    v[4:, 0] = -5.94
    np.savez(target, vertices=v, triangles=t)
    with pytest.raises(ValueError, match="radius_contacts_beyond_follicle"):
        job.check(mesh=target)


def test_checkout_requires_ordered_topology_and_fixed_binding_frames(tmp_path):
    job, v, t = scene(tmp_path)
    target = tmp_path / "render.npz"
    for invalid in [t[:-1], t[::-1], t[:, ::-1], t.astype(float)]:
        np.savez(target, vertices=v, triangles=invalid)
        with pytest.raises(ValueError, match="topology"):
            job.check(mesh=target)
    # Equal and opposite motions preserve the barycentric position but
    # still rotate the local attachment frame.
    v[1, 2] += 0.25
    v[2, 2] -= 0.25
    np.savez(target, vertices=v, triangles=t)
    with pytest.raises(ValueError, match="bound root"):
        job.check(mesh=target)


def test_cli_only_routes_render_mesh_to_check_and_package(monkeypatch, tmp_path):
    from gaussian_hair_groom import pipeline

    calls = []
    job = SimpleNamespace(
        root=tmp_path,
        check=lambda folder, *, mesh: calls.append(("check", folder, mesh)),
        package=lambda *, mesh: calls.append(("package", mesh)),
    )
    monkeypatch.setattr(pipeline, "Pipeline", lambda *args, **kwargs: job)
    for stage in ("check", "package"):
        main([stage, "capture.json", "--mesh", "render.npz"])
    assert calls == [("check", tmp_path, "render.npz"), ("package", "render.npz")]
    with pytest.raises(SystemExit):
        main(["run", "capture.json", "--mesh", "render.npz"])
