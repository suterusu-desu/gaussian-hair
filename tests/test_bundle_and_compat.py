"""Verify gaussian-hair package exports, curvilinear_groom alias, and splat-bundle loading."""

from __future__ import annotations

import importlib
import json

import numpy as np

from gaussian_hair_groom.bundle import (
    is_splat_bundle,
    load_splat_bundle,
    manifest_from_bundle,
)


def test_curvilinear_groom_compatibility_alias():
    import curvilinear_groom.strand_binding as cg_sb

    import curvilinear_groom
    import gaussian_hair_groom.strand_binding as gh_sb

    assert cg_sb.Surface is gh_sb.Surface
    assert cg_sb.frame is gh_sb.frame
    assert gh_sb.__spec__.parent == "gaussian_hair_groom"
    cg_hg = importlib.import_module("curvilinear_groom.hair_groom")
    gh_hg = importlib.import_module("gaussian_hair_groom.hair_groom")
    assert cg_hg.bundles is gh_hg.bundles
    assert gh_hg.__spec__.parent == "gaussian_hair_groom"
    assert hasattr(curvilinear_groom, "__getattr__")


def test_splat_bundle_adapter(tmp_path):
    from gaussian_capture import write_bundle

    W = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
    W[:, 2, 3] = 800.0
    K = np.zeros((4, 3, 3), dtype=np.float32)
    K[:, 0, 0] = K[:, 1, 1] = 600.0
    K[:, 0, 2] = K[:, 1, 2] = 128.0
    K[:, 2, 2] = 1.0
    cloud = {
        "x": np.random.default_rng(0).normal(0, 40, (16, 3)).astype(np.float32),
        "q": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (16, 1)),
        "s": np.full((16, 3), 1.5, np.float32),
        "o": np.full(16, 0.7, np.float32),
        "c": np.full((16, 3), 0.2, np.float32),
    }
    bdir = write_bundle(
        tmp_path / "bundle",
        W=W,
        K=K,
        resolution=(256, 256),
        splats=cloud,
        splits={"train": [0, 1, 2], "val": [3]},
    )
    assert is_splat_bundle(bdir)
    loaded = load_splat_bundle(bdir)
    assert loaded["W"].shape == (4, 4, 4)
    assert loaded["splats"]["x"].shape == (16, 3)

    dummy_mesh = tmp_path / "head.glb"
    dummy_mesh.write_bytes(b"glTF")
    manifest_path = manifest_from_bundle(
        bdir,
        mesh=dummy_mesh,
        out_dir=tmp_path / "job",
    )
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert meta["train"] == [0, 1, 2]
    assert meta["hold"] == [3]
    assert (tmp_path / "job/scene.npz").is_file()
    assert (tmp_path / "job/splats.npz").is_file()
    with np.load(tmp_path / "job/splats.npz") as sp:
        assert "rgb" in sp
        assert sp["cov"].dtype == np.float32
        assert sp["opacity"].dtype == np.float32
        assert np.allclose(sp["cov"], 1.5**2 * np.eye(3), atol=1e-5)
        assert sp["train"].tolist() == [0, 1, 2]
        assert sp["x"].shape == (16, 3)


def test_hair_field_rotated_anisotropic_covariance():
    from gaussian_hair_groom.bundle import hair_field

    # 90 deg rotation around Z swaps X and Y principal axes.
    angle = np.pi / 2
    q = np.array([[np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]], dtype=np.float32)
    s = np.array([[3.0, 1.0, 0.5]], dtype=np.float32)
    out = hair_field(
        {
            "x": np.zeros((1, 3), dtype=np.float32),
            "q": q,
            "s": s,
            "o": np.array([0.8], dtype=np.float32),
            "c": np.array([[0.2, 0.1, 0.05]], dtype=np.float32),
        },
        train=[0, 2],
    )
    expected = np.diag([1.0**2, 3.0**2, 0.5**2]).astype(np.float32)
    assert out["cov"].dtype == np.float32
    assert np.allclose(out["cov"][0], expected, atol=1e-5)
    assert out["train"].tolist() == [0, 2]


def test_from_bundle_cli_packs_frames_and_mattes(tmp_path):
    from gaussian_capture import write_bundle
    from PIL import Image

    from gaussian_hair_groom.__main__ import main as cli_main
    from gaussian_hair_groom.hair_volume import Capture

    n_views, size = 4, 24
    frame_dir = tmp_path / "src_frames"
    matte_dir = tmp_path / "src_mattes"
    frame_dir.mkdir()
    matte_dir.mkdir()
    frame_paths, matte_paths = [], []
    for i in range(n_views):
        fp = frame_dir / f"{i:04d}.png"
        mp = matte_dir / f"{i:04d}.png"
        Image.fromarray(np.full((size, size, 3), 40 * i, dtype=np.uint8)).save(fp)
        Image.fromarray(np.full((size, size), 200, dtype=np.uint8)).save(mp)
        frame_paths.append(fp)
        matte_paths.append(mp)

    W = np.repeat(np.eye(4, dtype=np.float32)[None], n_views, axis=0)
    W[:, 2, 3] = 800.0
    K = np.zeros((n_views, 3, 3), dtype=np.float32)
    K[:, 0, 0] = K[:, 1, 1] = 600.0
    K[:, 0, 2] = K[:, 1, 2] = size * 0.5
    K[:, 2, 2] = 1.0
    cloud = {
        "x": np.random.default_rng(1).normal(0, 30, (12, 3)).astype(np.float32),
        "q": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (12, 1)),
        "s": np.full((12, 3), 1.2, np.float32),
        "o": np.full(12, 0.75, np.float32),
        "c": np.full((12, 3), 0.25, np.float32),
    }
    bdir = write_bundle(
        tmp_path / "bundle",
        W=W,
        K=K,
        resolution=(size, size),
        splats=cloud,
        frame_paths=frame_paths,
        matte_paths=matte_paths,
        splits={"train": [0, 1, 2], "val": [3]},
    )

    dummy_mesh = tmp_path / "head.glb"
    dummy_mesh.write_bytes(b"glTF")
    job_dir = tmp_path / "job_cli"
    cli_main(
        [
            "from-bundle",
            str(bdir),
            "--mesh",
            str(dummy_mesh),
            "--out",
            str(job_dir),
            "--matte-mode",
            "supplied",
            "--rods",
        ]
    )

    manifest_path = job_dir / "capture.json"
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert meta["training_frames"] == "training_frames.npy"
    assert meta["mattes"] == "mattes.npy"
    assert meta["matte_mode"] == "supplied"
    assert meta["rods"] == {}

    cap = Capture(manifest_path)
    assert cap.frames.shape == (n_views, size, size, 3)
    assert cap.W.shape == (n_views, 4, 4)
    assert int(cap.frames[2, 0, 0, 0]) == 80


