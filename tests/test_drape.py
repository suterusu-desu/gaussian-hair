from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from gaussian_hair_groom.drape import fair_part, shoulder_route
from gaussian_hair_groom.hair_blender import scalp_fade, scalp_mask
from gaussian_hair_groom.hair_sculpt import dress_part
from gaussian_hair_groom.pipeline import excluded_seats
from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh
from gaussian_hair_groom.strand_clearance import Probe


def test_first_half_mm_cannot_touch_excluded_face(tmp_path):
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]], float)
    t = np.array([[0, 1, 2], [1, 3, 2]])
    mesh = {
        "vertices": v,
        "triangles": t,
        "scalp_faces": [1, 1],
        "exclude_faces": [0, 1],
    }
    p = np.array([[[0.99, 0.99, 0], [0.99, 0.99, 1]], [[0.5, 0.5, 0], [0.5, 0.5, 1]]])
    r = np.full((2, 2), 0.04)
    probe = Probe(tmp_path)
    assert not probe.query(v * 0.001, t, p * 0.001, r * 0.001).any()
    assert excluded_seats(mesh, probe, p, r).tolist() == [True, False]
    mesh["exclude_faces"] = [0, 0]
    assert not excluded_seats(mesh, probe, p, r).any()


def test_shoulder_paths_preserve_side_and_attachment():
    block = trimesh.creation.box(extents=[80, 40, 20])
    scene = EmbreeScene()
    handle = TriangleMesh(scene, block.vertices.astype("f"), block.faces.astype("i"))
    assert handle is not None
    p = np.zeros((3, 101, 3))
    p[:, :, 1] = np.linspace(-100, 65, 101)
    p[2, :, 0] = 55
    p[:, :, 2] = np.array([-4, 3, 2])[:, None]
    before = p.copy()
    shoulder_route(scene, block.vertices, p, -21, 4)
    inside = abs(p[0, :, 1]) < 20
    assert (p[0, inside, 2] < -10).all() and (p[1, inside, 2] > 10).all()
    np.testing.assert_array_equal(p[:, :2], before[:, :2])
    np.testing.assert_array_equal(p[2], before[2])
    np.testing.assert_array_equal(p[:, :, :2], before[:, :, :2])
    assert abs(np.diff(p[:, :, 2])).max() < 1.2
    with pytest.raises(ValueError):
        shoulder_route(scene, block.vertices, p, -21, -1)


def test_part_fairing_stays_local_and_preserves_seed():
    p = np.zeros((2, 40, 3))
    p[:, :, 2] = np.linspace(-20, 20, 40)
    p[:, 12:23, 1] = -20
    p[1, :, 0] = 45
    before = p.copy()
    part = np.array([[-30, 0], [30, 0]])
    fair_part(p, part, [[-30, -12], [30, -12]], 8)
    assert -14 < p[0, 17, 1] < -10
    np.testing.assert_array_equal(p[:, :2], before[:, :2])
    np.testing.assert_array_equal(p[1], before[1])
    with pytest.raises(ValueError):
        fair_part(p, part, [[0, 0], [0, 0]], 1)


def test_scalp_fade_spans_sparse_observations_only_inside_domain():
    v = np.array([[7, -15, 0], [7, -3, 0], [7, 1, 0], [0, -15, 0]], float)
    bounds = {"height_by_z": [[-5, 0], [5, 0]], "part_x_by_z": [[-5, 0], [5, 0]]}
    density = scalp_fade(v, np.zeros(4), bounds, 10, 2)
    assert density[0] > density[3] > density[1] > density[2] == 0
    mask = scalp_mask(np.array([[0, 1, 3], [0, 1, 2]]), [0], density)
    assert not mask[1].any()
    with pytest.raises(ValueError):
        scalp_fade(v, np.ones(4), bounds, 0, 1)


def test_dress_crossing_retains_same_side_and_incoming_edge(monkeypatch):
    block = trimesh.creation.box(extents=[80, 40, 60])
    scene = EmbreeScene()
    s = SimpleNamespace(
        scene=scene,
        handle=TriangleMesh(scene, block.vertices.astype("f"), block.faces.astype("i")),
        v=block.vertices,
        config=SimpleNamespace(tuft_y=-15, front_z=-18, frontage_y=0),
        boundary=np.array([[-40, -20], [40, -20]]),
        part=np.array([[-30, 0], [30, 0]]),
        part_width=1,
    )
    paths = np.zeros((3, 40, 3))
    paths[0, :, 0] = np.linspace(-11, 11, 40)
    paths[1, :, 0] = np.linspace(-11, -2, 40)
    paths[:, :, 1] = -31
    paths[2, :, 2] = -22
    paths[2, :, 1] = -21
    before = paths.copy()
    data = {"points": paths, "radii": np.full((3, 40), 0.04)}
    monkeypatch.setattr(
        "gaussian_hair_groom.hair_sculpt.qualified",
        lambda s, probe, data, indices, trial: np.ones(len(indices), bool),
    )
    report = dress_part(
        s,
        None,
        data,
        {
            "width_mm": 20,
            "lift_mm": 4,
            "depth_range_mm": [-15, 15],
            "feather_mm": 8,
            "opening_mm": 12,
        },
    )
    assert report["feathered"] == 1
    np.testing.assert_array_equal(paths[:, :2], before[:, :2])
    np.testing.assert_array_equal(paths[1], before[1])
    assert data["radii"][2, 0] < 0.04 and data["radii"][1, 0] == 0.04
    assert paths[0, 19, 1] == pytest.approx(-24)
    assert paths[2, 20, 1] < before[2, 20, 1]
