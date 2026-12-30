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
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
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


def _pack_image_paths(paths: list[Path], dst: Path, *, as_rgb: bool) -> str:
    """Pack a sequence of bundle image files into a single contiguous uint8 `.npy` array."""
    if not paths:
        raise ValueError("Cannot pack an empty image list")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundle image files: {missing[0]}")
    try:
        from PIL import Image

        arrays = []
        for p in paths:
            with Image.open(p) as im:
                if as_rgb:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                else:
                    raw = np.asarray(im, dtype=np.uint8)
                    if raw.ndim == 3 and raw.shape[2] == 4:
                        arr = raw[:, :, 3]
                    elif raw.ndim == 3:
                        arr = np.asarray(im.convert("L"), dtype=np.uint8)
                    else:
                        arr = raw
            arrays.append(arr)
    except ImportError:
        import cv2

        arrays = []
        for p in paths:
            flag = cv2.IMREAD_COLOR if as_rgb else cv2.IMREAD_UNCHANGED
            raw = cv2.imread(str(p), flag)
            if raw is None:
                raise OSError(f"Failed to read bundle image: {p}")
            if as_rgb:
                arr = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            elif raw.ndim == 3 and raw.shape[2] == 4:
                arr = raw[:, :, 3]
            elif raw.ndim == 3:
                arr = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            else:
                arr = raw
            arrays.append(arr.astype(np.uint8, copy=False))
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent bundle image shapes: {sorted(shapes)}")
    stacked = np.stack(arrays, axis=0)
    np.save(dst, stacked)
    return dst.name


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
    balance_views: bool = False,
    crossing: float | None = None,
    elevation_weight: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Create a `gaussian-hair` job manifest backed by a `gaussian-capture` splat-bundle.

    Copies the cameras into `scene.npz` and the splats into `splats.npz` inside `out_dir`,
    with the fields that the hair stages need. If `training_frames` (or `mattes`) is omitted
    and the bundle carries per-view image files, they are packed into `training_frames.npy`
    (and `mattes.npy`) automatically. A bundle that does not say which views its splats were
    fitted to is assumed to have used `train`. Set `balance_views` or either
    weight to schedule calibrated training directions. The schedule is stored
    in the job so the fitting stages do not need the capture package.
    """
    data = load_splat_bundle(bundle_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = data.get("splits", {})
    n_views = len(data["W"])
    if train is None:
        train = list(splits.get("train", range(max(1, n_views - 1))))
    if hold is None:
        hold = list(splits.get("val", splits.get("hold", [n_views - 1])))
    metadata = data["manifest"].get("metadata", {})
    take_ids = np.asarray(metadata.get("take_ids", np.zeros(n_views, dtype=int)))
    up = np.asarray(metadata.get("world_up", [0.0, -1.0, 0.0]), dtype=float)
    if take_ids.shape != (n_views,) or take_ids.dtype.kind not in "iuU":
        raise ValueError("Expected one path label per camera")
    if up.shape != (3,) or not 0 < np.linalg.norm(up) < np.inf:
        raise ValueError("Invalid camera world vertical")
    schedule = None
    rods = extra is not None and extra.get("rods") is not None
    if rods or balance_views or crossing is not None or elevation_weight is not None:
        if not set(train) <= set(splits.get("train", train)) or set(train).intersection(
            hold
        ):
            raise ValueError(
                "Fitting requires training cameras outside the evaluation split"
            )
        if any(
            set(train).intersection(rows)
            for key, rows in splits.items()
            if key != "train"
        ):
            raise ValueError("Reserved views are not training cameras")
        if extra and set(extra).intersection(
            {"train", "hold", "view_sampling", "scene_npz", "hair_stills"}
        ):
            raise ValueError("Extra settings cannot replace the scheduled camera split")
    if balance_views or crossing is not None or elevation_weight is not None:
        from .view_sampling import prepare_schedule

        schedule = prepare_schedule(
            data["W"],
            take_ids,
            up,
            train,
            crossing=(metadata.get("crossing") or 0.0)
            if crossing is None
            else crossing,
            elevation=metadata.get("elevation_weight", 0.0)
            if elevation_weight is None
            else elevation_weight,
        )
    np.savez(
        out / "scene.npz", W=data["W"], K=data["K"], take_ids=take_ids, world_up=up
    )
    np.savez(
        out / "splats.npz", **hair_field(data["splats"], splits.get("train", train))
    )

    def _rel(p: str | Path) -> str:
        pp = Path(p)
        try:
            return pp.resolve().relative_to(out.resolve()).as_posix()
        except ValueError:
            return pp.resolve().as_posix()

    manifest: dict[str, Any] = {
        "splat_bundle": str(Path(bundle_dir).resolve().as_posix()),
        "scene_npz": "scene.npz",
        "splats": "splats.npz",
        "mesh": _rel(mesh),
        "train": [int(i) for i in train],
        "hold": [int(i) for i in hold],
    }
    if schedule is not None:
        manifest["view_sampling"] = schedule
    if rods:
        from .hair_stills import select_stills

        if data["manifest"].get("units", "millimeters") != "millimeters":
            raise ValueError(
                "Convert cameras and splat positions/scales to millimeters"
            )
        stills = select_stills(
            data["manifest"].get("stills", []),
            data["root"],
            reserved=data.get("frames", []),
        )
        manifest["hair_stills"] = [s.record(_rel) for s in stills]
        # Includes ordinary head-only captures without auxiliary exposures.
        manifest["separate_hair"] = True
    if training_frames is not None:
        manifest["training_frames"] = _rel(training_frames)
    elif data.get("frames"):
        manifest["training_frames"] = _pack_image_paths(
            list(data["frames"]), out / "training_frames.npy", as_rgb=True
        )
    if mattes is not None:
        manifest["mattes"] = _rel(mattes)
    elif data.get("mattes"):
        manifest["mattes"] = _pack_image_paths(
            list(data["mattes"]), out / "mattes.npy", as_rgb=False
        )
    if masks is not None:
        manifest["masks"] = _rel(masks)
    if extra:
        manifest.update(extra)

    target = out / "capture.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target
