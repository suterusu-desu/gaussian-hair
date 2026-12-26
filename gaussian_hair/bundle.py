"""Consume `gaussian-capture` splat-bundle directories natively in `gaussian-hair`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_SCHEMA = "gaussian-capture.bundle/1"


def is_splat_bundle(path: str | Path) -> bool:
    """Return True if `path` points to a `gaussian-capture.bundle/1` directory or manifest."""
    p = Path(path)
    manifest = p / "manifest.json" if p.is_dir() else p
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, dict) and data.get("schema") == BUNDLE_SCHEMA


def load_splat_bundle(path: str | Path) -> dict[str, Any]:
    """Load cameras and free-space splats from a `gaussian-capture` splat-bundle.

    Uses `gaussian_capture.read_bundle` when installed, with a zero-dependency NumPy
    reader fallback so lightweight installs can still inspect bundles.
    """
    p = Path(path)
    root = p.parent if p.is_file() else p
    try:
        from gaussian_capture import read_bundle

        b = read_bundle(root)
        return {
            "root": b.root,
            "manifest": b.manifest,
            "W": b.W,
            "K": b.K,
            "resolution": b.resolution,
            "splats": b.splats,
            "splits": b.splits,
            "frames": list(b.frame_paths),
            "mattes": list(b.matte_paths),
        }
    except ImportError:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != BUNDLE_SCHEMA:
            raise ValueError(f"Unsupported bundle schema: {manifest.get('schema')!r}")
        files = manifest["files"]
        with np.load(root / files["cameras"]) as cam:
            W = cam["W"].copy()
            K = cam["K"].copy()
            res = (int(cam["resolution"][0]), int(cam["resolution"][1]))
        with np.load(root / files["splat_npz"]) as sp:
            splats = {k: sp[k].copy() for k in sp.files}
        return {
            "root": root,
            "manifest": manifest,
            "W": W,
            "K": K,
            "resolution": res,
            "splats": splats,
            "splits": dict(manifest.get("splits", {})),
            "frames": [root / f for f in manifest.get("frames", [])],
            "mattes": [root / f for f in manifest.get("mattes", [])],
        }


def hair_field(splats: dict[str, Any], train: list[int]) -> dict[str, Any]:
    """Add the covariance, opacity and training rows that the hair stages read.

    Bundles store each splat as a w-first quaternion `q`, axis scales `s` and
    opacity `o`.
    """
    out = dict(splats)
    if "rgb" not in out and "c" in out:
        out["rgb"] = out["c"]
    if "cov" not in out:
        q = np.asarray(out["q"], np.float64)
        norms = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        w, x, y, z = (q / norms).T
        R = np.stack(
            [
                np.stack(
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    -1,
                ),
                np.stack(
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    -1,
                ),
                np.stack(
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                    -1,
                ),
            ],
            axis=1,
        )
        axes = R * np.asarray(out["s"], np.float64)[:, None]
        out["cov"] = (axes @ axes.transpose(0, 2, 1)).astype(np.float32)
    if "opacity" not in out:
        out["opacity"] = np.asarray(out["o"], np.float32).reshape(-1).clip(0.0, 1.0)
    out["train"] = np.asarray(train, np.int64)
    return out


def manifest_from_bundle(
    bundle_dir: str | Path,
    *,
    mesh: str | Path,
    out_dir: str | Path,
    training_frames: str | Path | None = None,
    mattes: str | Path | None = None,
    masks: str | Path | None = None,
    train: list[int] | None = None,
    hold: list[int] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Create a `gaussian-hair` job manifest backed by a `gaussian-capture` splat-bundle.

    Copies the cameras into `scene.npz` and the splats into `splats.npz` inside `out_dir`,
    with the fields that the hair stages need. A bundle that does not say which views its
    splats were fitted to is assumed to have used `train`.
    """
    data = load_splat_bundle(bundle_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.savez(out / "scene.npz", W=data["W"], K=data["K"])
    splits = data.get("splits", {})
    n_views = int(len(data["W"]))
    if train is None:
        train = list(splits.get("train", range(max(1, n_views - 1))))
    if hold is None:
        hold = list(splits.get("val", splits.get("hold", [n_views - 1])))
    np.savez(
        out / "splats.npz", **hair_field(data["splats"], splits.get("train", train))
    )

    def _rel(p: str | Path) -> str:
        pp = Path(p)
        try:
            return pp.resolve().relative_to(out.resolve()).as_posix()
        except Exception:
            return pp.resolve().as_posix()

    manifest: dict[str, Any] = {
        "splat_bundle": str(Path(bundle_dir).resolve().as_posix()),
        "scene_npz": "scene.npz",
        "splats": "splats.npz",
        "mesh": _rel(mesh),
        "train": [int(i) for i in train],
        "hold": [int(i) for i in hold],
    }
    if training_frames is not None:
        manifest["training_frames"] = _rel(training_frames)
    if mattes is not None:
        manifest["mattes"] = _rel(mattes)
    if masks is not None:
        manifest["masks"] = _rel(masks)
    if extra:
        manifest.update(extra)

    target = out / "capture.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target
