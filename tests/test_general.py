import json

import numpy as np
import pytest

from gaussian_hair_groom.config import GroomConfig, domain, hairline, load_mesh
from gaussian_hair_groom.hair_volume import Capture, observe
from gaussian_hair_groom.pipeline import Pipeline
from gaussian_hair_groom.strand_clearance import Probe


@pytest.mark.parametrize(
    "hair", [(237, 204, 135), (152, 58, 26), (171, 126, 89), (175, 175, 175)]
)
def test_matte_sources(hair):
    frame = np.full((50, 50, 3), 34, np.uint8)
    frame[25:] = hair
    mask = observe(frame, "chroma", palette=[hair])[1]
    assert not mask[:24].any() and mask[26:].min() == 1
    alpha = np.full((50, 50), 127, np.uint8)
    np.testing.assert_allclose(observe(frame, "supplied", alpha)[1], 127 / 255)
    with pytest.raises(ValueError):
        observe(frame, "supplied", alpha[1:])
    with pytest.raises(ValueError):
        observe(frame, "supplied", alpha.astype(float))


def test_derived_frame_translates_and_scales():
    v = np.array([[-70, -90, -80], [70, 40, 100]], float)
    config = GroomConfig.derive(v, hairline(v))
    shifted = v * 1.3 + [45, 90, 10]
    q = GroomConfig.derive(shifted, hairline(shifted))
    for k in vars(q):
        if k.endswith(("_x", "_y", "_z")):
            delta = 0 if k == "side_x" else {"x": 45, "y": 90, "z": 10}[k[-1]]
            assert getattr(q, k) == pytest.approx(getattr(config, k) * 1.3 + delta)
    assert GroomConfig.classic().top_y == -45
    assert GroomConfig.classic().back_stop_y == 99
    assert GroomConfig.classic().legacy
    with pytest.raises(ValueError):
        GroomConfig.derive(v, hairline(v), {"part_fraction": 1})


@pytest.mark.parametrize("suffix", [".obj", ".glb", ".npz"])
def test_face_mask_beats_coverage(tmp_path, suffix):
    import trimesh

    m = trimesh.creation.box()
    file = tmp_path / ("mesh" + suffix)
    if suffix == ".npz":
        np.savez(file, vertices=m.vertices, triangles=m.faces)
    else:
        m.export(file)
    labels = tmp_path / "labels.npz"
    np.savez(labels, scalp_faces=np.ones(12), exclude_faces=np.arange(12) < 4)
    a = load_mesh(file, labels, 1000)
    assert np.ptp(a["vertices"], axis=0).max() == pytest.approx(1000)
    assert domain(a)[1].tolist() == [False] * 4 + [True] * 8
    a["exclude_faces"] = np.ones(12)
    with pytest.raises(ValueError):
        domain(a)


def test_capture_provenance(tmp_path):
    np.save(tmp_path / "frames.npy", np.zeros((4, 24, 24, 3), "u1"))
    np.save(tmp_path / "m.npy", np.full((4, 24, 24), 255, "u1"))
    np.savez(
        tmp_path / "c.npz",
        W=np.tile(np.eye(4), (4, 1, 1)),
        K=np.tile(np.eye(3), (4, 1, 1)),
    )
    np.savez(
        tmp_path / "head.npz",
        vertices=np.eye(3),
        triangles=[[0, 1, 2]],
        scalp=[1] * 3,
        exclude=[0] * 3,
    )
    m = {
        "training_frames": "frames.npy",
        "mattes": "m.npy",
        "scene_npz": "c.npz",
        "mesh": "head.npz",
        "train": [0, 1],
        "hold": [3],
    }
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(m))
    c = Capture(path)
    assert c.observation(1)[1].min() == 1 and c.gray_scale == 255
    np.savez(tmp_path / "splats.npz", train=[0, 3])
    with pytest.raises(ValueError, match="disjoint"):
        Pipeline(path).volume()
    for key, value in [
        ("prune", [2]),
        ("volume", [3]),
        ("contours", {"3": []}),
        ("strokes", {"3": []}),
    ]:
        path.write_text(json.dumps({**m, key: value}))
        with pytest.raises(ValueError):
            Pipeline(path)


def test_sweep_backends(tmp_path):
    v = np.array(
        [
            [-1, -1, 0],
            [1, -1, 0],
            [0, 1, 0],
            [-1, -1, 0.003],
            [1, -1, 0.003],
            [0, 1, 0.003],
        ]
    )
    t = np.arange(6).reshape(-1, 3)
    paths = np.array(
        [
            [[0, 0, 0], [0, 0, 0.004]],
            [[0, 0, 0], [0, 0, 0.002]],
            [[0, 0, 0.001], [0, 0, 0.002]],
            [[0, 0, 0.002], [0, 0, 0.004]],
        ]
    )
    r = np.broadcast_to([0.00005, 0.00001], paths.shape[:2])
    for native in (False, True):
        p = Probe(tmp_path, native=native)
        np.testing.assert_array_equal(
            p.query(v, t, paths, r).ravel(), [True, False, False, True]
        )
        np.testing.assert_array_equal(
            p.query(v, t, paths, r, seated=False).ravel(), [True, True, False, True]
        )
        hit, again, gap = p.seat_contacts(v, t, paths, r, intervals=True)
        assert hit.tolist() == [True, True, False, True]
        assert again.tolist() == [True, False, False, True]
        assert 0 < gap[0, 0] < gap[0, 1] < 1
        np.testing.assert_array_equal(p.query(v, t, paths)[0], [0, 1])
