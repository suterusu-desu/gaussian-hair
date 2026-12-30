"""Clearance of decoded, tapered engine fibers and the physical guide set."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_hair_groom.game_export import package, read_pack, write_pack
from gaussian_hair_groom.pack_clearance import (
    Sweep,
    pack_strands,
    sample_radii,
    unpack_strands,
)
from gaussian_hair_groom.strand_clearance import Probe


def plate():
    return {
        "vertices": np.array(
            [[-36, -36, 0], [36, -36, 0], [-36, 36, 0], [36, 36, 0]], float
        ),
        "triangles": np.array([[0, 1, 2], [1, 3, 2]]),
        "scalp_faces": np.array([True, True]),
        "exclude_faces": np.array([False, False]),
    }


def test_width_resampling_follows_true_arc_lengths():
    p = np.array([[[0.0, 0, 0], [0, 1, 0], [0, 10, 0]]])
    r = np.array([[0.1, 0.07, 0.01]])
    np.testing.assert_allclose(
        sample_radii(p, r, [0, 0.1, 0.55, 1]), [[0.1, 0.07, 0.04, 0.01]]
    )


def test_binary_grid_avoids_inward_rounding_and_repairs_chords(tmp_path):
    mesh = plate()
    sweep = Sweep(mesh, Probe(tmp_path, native=False))
    # A clear high-resolution strand could lose an arch when resampled.
    points = np.array(
        [
            [[-9, -8, 0], [-9, -7, 0.23], [-9, -6, 0.015], [-9, -5, 0.25]],
            [[-1, -2, 0], [-1, -1, 1.0], [-1, 0, 2.0], [-1, 1, 3.0]],
        ]
    )
    r = np.tile([0.04, 0.04, 0.04, 0.012], (2, 1))
    host = np.array([0, 0])
    assert sweep.failures(points, r, host)[0].any(axis=1).tolist() == [True, False]
    arrays, info, stats = pack_strands(sweep, points, r, host)
    assert stats["corrected"] == 1 and stats["largest_correction_mm"] > 0
    assert arrays["strand_radius"][:, 2].min() == 255
    path = tmp_path / "groom.cgb"
    write_pack(path, arrays, info)
    p, width = unpack_strands(*read_pack(path))
    assert np.all(p[:, 0, 2] >= 0)
    assert (
        np.linalg.norm(p[:, 0] - points[:, 0], axis=1).max() <= 2 * info["point_scale"]
    )
    assert sweep.verify(p, width, host)["affected_strands"] == 0
    p[0, 2, 2] = -0.025
    with pytest.raises(ValueError, match="intersect"):
        sweep.verify(p, width, host)


def test_excluded_root_and_short_second_chord_are_never_exempt(tmp_path):
    mesh = plate()
    mesh["exclude_faces"][1] = True
    sweep = Sweep(mesh, Probe(tmp_path, native=False))
    p = np.array(
        [
            [[-0.01, -0.01, 0], [-0.01, -0.01, 0.32], [-0.01, -0.01, 0.6]],
            [[-2, -2, 0], [-2, -2, 0.08], [-2, -1.9, 0.02]],
        ]
    )
    r = np.full((2, 3), 0.04)
    bad, stats = sweep.failures(p, r, np.array([0, 0]))
    assert stats["excluded_seats"] == 1
    assert bad[0, 0] and bad[1, 1]


def test_rounding_near_excluded_face_preserves_the_boundary_and_full_width(tmp_path):
    mesh = plate()
    mesh["exclude_faces"][1] = True
    sweep = Sweep(mesh, Probe(tmp_path, native=False))
    # The root is 0.040037 mm from the excluded triangle. The nearest
    # exterior corner alone would put it 0.039548 mm from the boundary.
    p = np.array(
        [
            [[-0.02831, -0.02831, z] for z in [0, 0.35, 1]],
            [[-25, -25, z] for z in [0, 1, 70]],
        ]
    )
    r, host = np.full((2, 3), 0.04), np.zeros(2, dtype=int)
    assert sweep.verify(p, r, host)["affected_strands"] == 0
    arrays, grid, changes = pack_strands(sweep, p, r, host)
    assert changes["constrained_root_rounding"] == 1
    decoded, radius = unpack_strands(arrays, grid)
    assert np.linalg.norm(decoded[0, 0] - p[0, 0]) <= 2 * grid["point_scale"]
    np.testing.assert_allclose(radius, r)
    assert sweep.verify(decoded, radius, host)["excluded_seats"] == 0


@pytest.mark.parametrize("alternate", [False, True])
def test_package_reopens_guide_radii_and_all_exported_strands(
    tmp_path, monkeypatch, alternate
):
    from gaussian_hair_groom import strand_fit
    from gaussian_hair_groom.pipeline import Pipeline

    mesh = plate()
    host = SimpleNamespace(
        v=mesh["vertices"], t=mesh["triangles"], eligible=np.array([0, 1])
    )
    # A flat signed-distance field is exact on this synthetic open sheet.
    grid = np.broadcast_to(
        np.arange(-36, 37, dtype="f4")[None, None], (73, 73, 73)
    ).copy()
    solid = SimpleNamespace(grid=grid, low=np.full(3, -36.0), step=1.0)
    render = mesh["vertices"].copy()
    if alternate:
        # An unbound corner moves within the plane. The synthetic signed
        # distance field is still exact everywhere near the test strands.
        render[-1, 0] += 1.0

    def solver_surface(v, t, *args, **kwargs):
        np.testing.assert_array_equal(v, render)
        return solid

    monkeypatch.setattr(strand_fit, "Solid", solver_surface)
    probe = Probe(tmp_path / "probe")
    n, count = 24, 24
    x = np.linspace(-13, -3, n)[:, None]
    arc = np.linspace(0, 1, count)[None, :]
    p = np.stack(
        np.broadcast_arrays(
            x + 0.15 * np.sin(arc * 6),
            -7 + 11 * arc + 0.01 * x,
            4 * arc + 0.01 * arc * x,
        ),
        axis=-1,
    )
    r = 0.04 * (1 - 0.55 * arc) * np.ones((n, 1))
    face = np.zeros(n, int)
    b = (p[:, 0, :2] + 36) / 72.0
    bary = np.column_stack((1 - b.sum(1), b))
    np.savez(
        tmp_path / "groom.npz",
        host=face,
        bary=bary,
        parent=np.zeros(n, int),
        points=p.reshape(-1, 3),
        offsets=np.arange(n + 1) * count,
        radii=r.ravel(),
    )
    sweep = Sweep(mesh, probe)
    job = object.__new__(Pipeline)
    job.mesh, job.root, job.tag, job.meta = mesh, tmp_path, "synthetic", {}
    job.surface = lambda: (None, host)
    job._probe = lambda: probe
    target = tmp_path / "render.npz"
    np.savez(target, vertices=render, triangles=mesh["triangles"])
    report = package(
        job,
        mesh=target if alternate else None,
        cards=3,
        rod_stations=10,
        strand_stations=12,
        curve_stations=16,
        atlas=256,
        resolution=12,
    )
    found, info = read_pack(tmp_path / "package" / "groom.cgb")
    if alternate:
        checkout = report["host_checkout"]
        assert info["registered_host"] == checkout["registered_host"]
        assert info["registered_host"]["changed_vertices"] == 1
        assert checkout["manifest"] == info["manifest"] == "synthetic"
        assert checkout["fit"]["strands"] == checkout["render"]["strands"] == n
        assert (tmp_path / "check-mesh.json").exists()
    else:
        assert "registered_host" not in info and "host_checkout" not in report
        assert (tmp_path / "check.json").exists()
    assert found["rod_radius"].shape == (3, 10)
    assert (found["strand_rod_weights"].sum(1) == 255).all()
    assert report["head_turn"]["strands_through_skin"] == 0
    assert report["clearance"]["packed_strands"]["segments"] == n * 11
    assert report["clearance"]["alembic_strands"]["segments"] == n * 15
    assert report["clearance"]["alembic_guides"]["segments"] == 3 * 9
    assert all(item["affected_strands"] == 0 for item in report["clearance"].values())
    assert sweep.verify(*unpack_strands(found, info), face)["affected_strands"] == 0
    # An open NumPy archive can keep the job locked on Windows.
    (tmp_path / "groom.npz").rename(tmp_path / "checked.npz")
