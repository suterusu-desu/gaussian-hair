"""Read-only collision checkout against a revised, registered render surface."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import load_mesh


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _geometry(vertices, triangles):
    """Identify the physical collision geometry independently of the container."""
    digest = hashlib.sha256()
    for array, dtype in ((vertices, "<f8"), (triangles, "<u8")):
        digest.update(np.asarray(array.shape, "<u8").tobytes())
        digest.update(np.ascontiguousarray(array, dtype).view("u1"))
    return digest.hexdigest()


@dataclass(frozen=True)
class RegisteredHost:
    v: np.ndarray
    t: np.ndarray
    eligible: np.ndarray
    path: Path
    archive: Path
    provenance: dict

    @classmethod
    def load(cls, path, archive, original, host, scale=1.0):
        """Keep original face IDs, corner order, binding frames and growth policy."""
        path, archive = Path(path).resolve(), Path(archive).resolve()
        mesh_sha256 = _digest(path)
        mesh = load_mesh(path, scale=scale)
        v, t = mesh["vertices"], mesh["triangles"]
        if (
            v.shape != original.v.shape
            or not np.isfinite(v).all()
            or t.dtype.kind not in "iu"
            or not np.array_equal(t, original.t)
        ):
            raise ValueError(
                "Render mesh must preserve topology and ordered triangle IDs"
            )
        host = np.asarray(host)
        if (
            host.ndim != 1
            or not host.size
            or host.dtype.kind not in "iu"
            or host.min() < 0
            or host.max() >= len(t)
        ):
            raise ValueError("Invalid strand root face IDs")
        rooted = np.unique(host)
        changed = (v != original.v).any(1)
        moved = changed[t[rooted]].any(1)
        if moved.any():
            raise ValueError(
                f"Render mesh moved {int(moved.sum())} bound root triangles"
            )
        provenance = {
            "mesh_sha256": mesh_sha256,
            "groom_sha256": _digest(archive),
            "source_geometry_sha256": _geometry(original.v, original.t),
            "render_geometry_sha256": _geometry(v, t),
            "changed_vertices": int(changed.sum()),
            "root_triangles": int(rooted.size),
            "triangles": len(t),
            "mm_per_unit": float(scale),
        }
        return cls(v, t, original.eligible, path, archive, provenance)

    def confirm(self):
        """Do not publish a package if an input changed during verification."""
        if (
            _digest(self.path) != self.provenance["mesh_sha256"]
            or _digest(self.archive) != self.provenance["groom_sha256"]
        ):
            raise ValueError("Render mesh or groom changed during collision checkout")
