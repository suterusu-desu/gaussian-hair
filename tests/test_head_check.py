"""A misplaced head must be reported before any hair is solved on it."""

import warnings

import numpy as np
import pytest
import trimesh

from gaussian_hair_groom.head_check import HeadMismatch, check, skin_points
from gaussian_hair_groom.strand_clearance import Probe


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    return Probe(tmp_path_factory.mktemp("probe"))


def scene(noise=0.4, seed=3):
    mesh = trimesh.creation.icosphere(4, 80)
    v, t = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(5000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # Skin is visible on the front half only.
    d = d[d[:, 2] < 0.3]
    return v, t, d * (80 + rng.normal(0, noise, (len(d), 1)))


def test_registered_head_passes_quietly(probe):
    v, t, x = scene()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = check(x, v, t, probe)
    assert found["agrees"] and found["median_mm"] < 0.6


def test_shifted_head_warns_with_the_correction(probe):
    v, t, x = scene()
    move = np.array([0.0, 4.0, -5.0])
    with pytest.warns(HeadMismatch, match="badly disagrees"):
        found = check(x + move, v, t, probe)
    np.testing.assert_allclose(found["shift_mm"], move, atol=0.4)
    assert found["after_shift_mm"] < 0.6 < found["median_mm"]


def test_wrong_size_warns_and_stray_floaters_do_not(probe):
    v, t, x = scene()
    with pytest.warns(HeadMismatch):
        check(x * 1.04, v, t, probe)
    floaters = x[:300] * 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check(np.vstack((x, floaters)), v, t, probe)["agrees"]


def test_hair_only_fields_are_reported_as_unchecked(probe):
    v, t, x = scene()
    assert skin_points({"x": x}) is None
    assert check(None, v, t, probe)["checked"] is False
    skin = skin_points(
        {"x": x, "skin": np.arange(len(x)) % 2 == 0, "opacity": np.full(len(x), 0.9)}
    )
    assert len(skin) == (len(x) + 1) // 2
    with pytest.raises(ValueError, match="label"):
        skin_points({"x": x, "skin": np.ones(3, bool)})


def ball_job(folder, shift=0.0):
    """A shaded ball with dark hair on its upper half and a whole-scene field."""
    import json

    from gaussian_hair_groom.head_check import depths

    mesh = trimesh.creation.icosphere(4, 80)
    v, t = np.asarray(mesh.vertices, "f4"), np.asarray(mesh.faces, "i4")
    cap = v[:, 1] < 50
    np.savez(folder / "head.npz", vertices=v, triangles=t, scalp=cap, exclude=~cap)
    size, rng = 160, np.random.default_rng(1)
    look = depths(v, t)
    W, frames, mattes = [], [], []
    K = np.array([[500.0, 0, 80], [0, 500, 80], [0, 0, 1]])
    y, x = np.mgrid[:size, :size] + 0.5
    for a in np.linspace(-0.8, 0.8, 5):
        c, s = np.cos(a), np.sin(a)
        M = np.eye(4)
        M[:3, :3], M[2, 3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]], 600
        z = look(M, K, (size, size))
        # Hair covers the upper half of the ball and stands 6 mm proud of it.
        q = np.hypot(x - 80, y - 80) < 500 / 600 * 87
        hair = q & (y < 76)
        noise = rng.uniform(0.05, 0.3, (size, size, 1))
        image = np.where(np.isfinite(z)[..., None], [0.8, 0.6, 0.5], [0.82] * 3)
        image = np.where(hair[..., None], noise * [1, 0.9, 0.8], image)
        W.append(M)
        frames.append((image * 255).astype("u1"))
        mattes.append(hair.astype("f4"))
    np.save(folder / "frames.npy", np.stack(frames))
    np.save(folder / "mattes.npy", np.stack(mattes))
    np.savez(folder / "scene.npz", W=np.stack(W), K=np.stack([K] * 5))
    d = rng.normal(size=(9000, 3))
    d *= 80 / np.linalg.norm(d, axis=1, keepdims=True)
    np.savez(
        folder / "field.npz",
        x=(d + [0, 0, shift]).astype("f4"),
        opacity=np.full(len(d), 0.9, "f4"),
    )
    doc = {
        "mesh": "head.npz",
        "training_frames": "frames.npy",
        "mattes": "mattes.npy",
        "matte_mode": "supplied",
        "scene_npz": "scene.npz",
        "splats": "field.npz",
        "train": [0, 1, 3, 4],
        "hold": [2],
    }
    (folder / "capture.json").write_text(json.dumps(doc))
    return frames


def test_tools_find_skin_in_a_whole_scene_field(tmp_path):
    from gaussian_hair_groom.mcp_server import dispatch

    (tmp_path / "good").mkdir()
    (tmp_path / "bad").mkdir()
    ball_job(tmp_path / "good")
    ball_job(tmp_path / "bad", shift=-5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HeadMismatch)
        good = dispatch(tmp_path, "check_head", {"job": "good"})
    assert good["checked"] and good["agrees"] and good["points"] > 500
    with pytest.warns(HeadMismatch):
        bad = dispatch(tmp_path, "check_head", {"job": "bad"})
    assert not bad["agrees"]
    assert bad["shift_mm"][2] == pytest.approx(-5, abs=0.5)
    assert (tmp_path / "bad" / "head-check.json").is_file()


def test_tools_score_plates_against_held_out_photographs(tmp_path):
    import cv2

    from gaussian_hair_groom.mcp_server import dispatch

    folder = tmp_path / "demo"
    (folder / "same").mkdir(parents=True)
    (folder / "soft").mkdir()
    photo = ball_job(folder)[2]
    cv2.imwrite(str(folder / "same" / "002.png"), photo[..., ::-1])
    soft = cv2.GaussianBlur(photo, (0, 0), 1.5)
    cv2.imwrite(str(folder / "soft" / "002.png"), soft[..., ::-1])
    same = dispatch(tmp_path, "score_plates", {"job": "demo", "plates": "same"})
    assert same["cameras"] == [2] and same["distance"] < 1e-6
    soft = dispatch(tmp_path, "score_plates", {"job": "demo", "plates": "soft"})
    assert soft["distance"] > 0.2
    for wrong in ("../demo", "missing", "a/b"):
        with pytest.raises(ValueError):
            dispatch(tmp_path, "score_plates", {"job": "demo", "plates": wrong})
