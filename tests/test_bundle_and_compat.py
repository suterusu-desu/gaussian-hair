"""Verify gaussian-hair package exports, curvilinear_groom alias, and splat-bundle loading."""

from __future__ import annotations

import importlib
import json
import numpy as np

from gaussian_hair.bundle import is_splat_bundle, load_splat_bundle, manifest_from_bundle


def test_curvilinear_groom_compatibility_alias():
    import curvilinear_groom
    import gaussian_hair.strand_binding as gh_sb
    import curvilinear_groom.strand_binding as cg_sb

    assert cg_sb.Surface is gh_sb.Surface
    assert cg_sb.frame is gh_sb.frame
    assert gh_sb.__spec__.parent == "gaussian_hair"
    cg_hg = importlib.import_module("curvilinear_groom.hair_groom")
    gh_hg = importlib.import_module("gaussian_hair.hair_groom")
    assert cg_hg.bundles is gh_hg.bundles
    assert gh_hg.__spec__.parent == "gaussian_hair"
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
        assert sp["x"].shape == (16, 3)
