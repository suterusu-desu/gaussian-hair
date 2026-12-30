"""Calibrated auxiliary cameras for the groom, kept separate from orbit rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HairStill:
    id: str
    image: Path
    matte: Path | None
    resolution: tuple[int, int]
    W: np.ndarray
    K: np.ndarray
    tags: frozenset[str]
    weight: float

    @property
    def macro(self):
        return "macro" in self.tags

    def record(self, relative):
        return {
            "id": self.id,
            "image": relative(self.image),
            "matte": relative(self.matte) if self.matte else None,
            "resolution": list(self.resolution),
            "W": self.W.tolist(),
            "K": self.K.tolist(),
            "tags": sorted(self.tags),
            "weight": self.weight,
        }

    def read(self):
        """Decode one sensor at a time. A foreground matte is not a hair mask."""
        import cv2

        def decode(path, flag):
            a = cv2.imdecode(np.fromfile(path, np.uint8), flag)
            if a is None or a.shape[:2] != self.resolution[::-1]:
                raise ValueError(f"Calibration and image disagree for still {self.id}")
            if a.dtype != np.uint8:
                raise ValueError(f"Expected 8-bit still {self.id}")
            return a

        image = decode(self.image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        matte = None
        if self.matte:
            matte = decode(self.matte, cv2.IMREAD_UNCHANGED)
            if matte.ndim != 2:
                raise ValueError(f"Expected single-channel matte for still {self.id}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), matte


def select_stills(records, root, *, reserved=()):
    """Select explicit hair exposures in the primary world frame.

    Absolute paths and paths relative to the bundle/job root share one
    identity. Never address a still through an orbit index.
    """
    if not isinstance(records, list):
        raise ValueError("Expected a list of calibrated stills")
    selected = []
    names = set()
    paths = {Path(p).resolve() for p in reserved}
    held = set()
    regions = {
        "hairline",
        "part",
        "parting",
        "nape",
        "ear-left",
        "ear-right",
        "sideburn",
        "sideburn-left",
        "sideburn-right",
    }
    for item in records:
        if not isinstance(item, dict) or not isinstance(item.get("tags", []), list):
            raise ValueError("Expected tagged calibrated stills")
        if not all(isinstance(t, str) and t.strip() for t in item.get("tags", [])):
            raise ValueError("Invalid still tags")
        tags = frozenset(t.strip().lower() for t in item.get("tags", []))
        if tags & {
            "clean",
            "hold",
            "heldout",
            "holdout",
            "val",
            "test",
            "validation",
            "evaluation",
        }:
            if isinstance(item.get("image"), str):
                held.add((Path(root) / item["image"]).resolve())
            continue
        if "macro" in tags:
            if not tags.intersection(regions):
                continue
        elif "haired" not in tags:
            continue
        name = item.get("id")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Expected unique, nonempty hair still IDs")
        names.add(name)
        resolution = item.get("resolution")
        if (
            not isinstance(resolution, list)
            or len(resolution) != 2
            or not all(type(n) is int and n >= 2 for n in resolution)
        ):
            raise ValueError(f"Invalid still resolution for {name}")
        w, k = (np.asarray(item.get(key)) for key in ("W", "K"))
        if w.dtype.kind not in "iuf" or k.dtype.kind not in "iuf":
            raise ValueError(f"Expected numeric camera matrices for still {name}")
        w, k = w.astype(float), k.astype(float)
        weight = item.get("weight", 1.0)
        if (
            w.shape != (4, 4)
            or not np.isfinite(w).all()
            or not np.allclose(w[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(w[:3, :3] @ w[:3, :3].T, np.eye(3), atol=1e-4)
            or np.linalg.det(w[:3, :3]) <= 0
            or k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1], atol=1e-6)
            or abs(k[1, 0]) > 1e-6
            or type(weight) not in (int, float)
            or not 0 < weight < np.inf
        ):
            raise ValueError(f"Invalid calibration or weight for still {name}")

        def source(key):
            path = item.get(key)
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"Expected {key} for still {name}")
            return (Path(root) / path).resolve()

        image = source("image")
        matte = source("matte") if item.get("matte") is not None else None
        if image in paths:
            raise ValueError(f"Duplicate or reserved exposure for still {name}")
        if "hair-matte" in tags and matte is None:
            raise ValueError(f"Missing hair matte for still {name}")
        paths.add(image)
        selected.append(
            HairStill(name, image, matte, tuple(resolution), w, k, tags, float(weight))
        )
    if any(still.image in held for still in selected):
        raise ValueError("Hair exposure aliases a reserved still")
    return tuple(selected)
