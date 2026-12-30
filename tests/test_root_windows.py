"""Native-pixel guidance on the physically visible growth boundary."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from gaussian_hair_groom.fiber_evidence import HostDepth
from gaussian_hair_groom.hair_stills import HairStill
from gaussian_hair_groom.hair_volume import project
from gaussian_hair_groom.root_fit import observation
from gaussian_hair_groom.root_windows import (
    front_facing,
    native_windows,
    part_contrast,
    sensor_bands,
)


def plate():
    return {
        "vertices": np.array(
            [[-50, -50, 0], [50, -50, 0], [-50, 50, 0], [50, 50, 0]], float
        ),
        "triangles": np.array([[0, 2, 1], [1, 2, 3]]),
    }


def sensor(tmp_path, tags):
    w = np.eye(4)
    w[2, 3] = 100
    k = np.array([[300, 0, 200], [0, 300, 140], [0, 0, 1]], float)
    image = np.full((280, 400, 3), 36, "u1")
    image[:, 196:204] = 174
    image[:, 15:75] = 201
    file = tmp_path / "part.png"
    Image.fromarray(image).save(file)
    return HairStill("part", file, None, (400, 280), w, k, frozenset(tags), 1)


def geometry():
    root = np.array([[0, -8, 0], [2, -8, 0], [33, -11, 0], [34, 0, -8], [4, 20, 28]])
    host = SimpleNamespace(
        center=np.zeros(3),
        width=100,
        part=np.array([[-20.0, 0], [20, 0]]),
        side=lambda p: p[:, 0],
    )
    chart = SimpleNamespace(edge=cKDTree(root))
    return root, host, chart


def test_macro_roles_include_posterior_and_lateral_boundaries_only_where_visible():
    root, host, chart = geometry()
    rim, seam = sensor_bands(root, chart, host, {"macro", "nape"})
    np.testing.assert_array_equal(rim, root[[4]])
    assert len(seam) == 0
    rim, seam = sensor_bands(root, chart, host, {"macro", "ear-left"})
    np.testing.assert_array_equal(rim, root[[2, 3]])
    assert len(seam) == 0
    rim, seam = sensor_bands(root, chart, host, {"macro", "hairline"})
    np.testing.assert_array_equal(seam, root[[0, 1]])


def test_part_requires_two_banks_and_visible_depth(tmp_path):
    camera = sensor(tmp_path, {"macro", "part"})
    scene = HostDepth(plate())
    points = np.array([[0.0, 0, 0], [0, 0, 12], [7, 0, 0], [0, 0, -8]])
    vis = front_facing(points, camera.W, scene.scene)
    assert vis.tolist() == [True, False, True, False]
    signal, weight = part_contrast([camera], scene.scene, points, np.ones(4, bool), 1)
    assert signal[0] > 0.8 and signal[1] == signal[2] == 0 and weight[1] == 0
    signal, weight = part_contrast([camera], scene.scene, points, np.zeros(4, bool), 1)
    assert not (signal.any() or weight.any())


def test_crop_pinhole_preserves_native_sampling_and_ear_occlusion(tmp_path):
    camera = sensor(tmp_path, {"macro", "part"})
    root, host, chart = geometry()
    mesh = plate() | {"ears": np.ones(4)}
    cap = SimpleNamespace(stills=(camera,), mode="dark", options={})
    job = SimpleNamespace(capture=cap, mesh=mesh, views=lambda count: [0])
    found = native_windows(job, root[:, None], chart, host, side=64)
    assert len(found) == 1
    v = found[0]
    assert v["rgb"].shape == (64, 64, 3)
    assert v["K"][0, 0] == camera.K[0, 0]
    projected, _ = project(root, v["W"], v["K"])
    physical, _ = project(root, camera.W, camera.K)
    np.testing.assert_allclose(projected + v["origin"], physical)
    _, roi, seam = observation(v, v["root_bands"], host.center)
    assert v["reliability"].min() == 0 and v["reliability"].max() == 1
    assert roi.max() > 0 and not roi[v["matte"] == 0].any()
    assert not seam[v["matte"] == 0].any()
    cap.stills = (replace(camera, weight=0.12),)
    weighted = native_windows(job, root[:, None], chart, host, side=64)
    assert weighted[0]["camera_share"] == 0.12
