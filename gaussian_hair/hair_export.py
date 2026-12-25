"""Export fitted hair to native GLB line primitives, retaining root bindings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .strand_lss import MATERIAL, LineAsset


def bound_curves(data, vertices, triangles):
    """Check neutral positions before constructing attachment-local coordinates."""
    offsets, points = data["offsets"], data["points"]
    host, bary = data["host"], data["bary"]
    n = host.size
    if (
        n == 0
        or host.ndim != 1
        or host.dtype.kind not in "iu"
        or offsets.shape != (n + 1,)
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or offsets[-1] != len(points)
        or points.ndim != 2
        or points.shape[1] != 3
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or triangles.dtype.kind not in "iu"
        or host.min() < 0
        or host.max() >= len(triangles)
        or triangles[host].min() < 0
        or triangles[host].max() >= len(vertices)
        or bary.shape != (n, 3)
        or not np.allclose(bary.sum(1), 1, rtol=0, atol=1e-6)
        or (bary < 0).any()
        or (bary > 1).any()
    ):
        raise ValueError("Expected valid strand offsets and triangle binding")
    size = np.diff(offsets.astype("i8"))
    if size[0] < 2 or (size != size[0]).any():
        raise ValueError("Expected uniformly sampled, bound curves")
    points = points.reshape(n, -1, 3)
    roots = np.einsum("bi,bij->bj", bary, vertices[triangles[host]])
    error = np.linalg.norm(roots - points[:, 0], axis=1)
    if (
        not np.isfinite(points).all()
        or not np.isfinite(error).all()
        or error.max() > 0.0001
    ):
        raise ValueError("Curves disagree with neutral host")
    return points, roots


def line_data(data, name, vertices, triangles):
    """Convert actor mm (right, down, back) to metres (right, back, up)."""
    points, _ = bound_curves(data, vertices, triangles)
    host, bary = data["host"], data["bary"]
    n = len(host)
    radii = data["radii"].reshape(points.shape[:2])
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("Expected finite, positive radii")
    return {
        name: points[:, :, [0, 2, 1]] * np.array([0.001, 0.001, -0.001], "f4"),
        name + "_uv": data["root_uv"],
        name + "_radius": radii * 0.001,
        name + "_host": host,
        name + "_bind": np.column_stack((bary[:, 1:], np.zeros(n))),
    }


def select_guides(points, owner, contour, limit_mm):
    """Split families until every child stays near a representative control.

    Compare corresponding stations in mm. This bounds the distance on
    each linear sub-interval too, by convexity of the Euclidean norm.
    """
    if not np.isfinite(limit_mm) or limit_mm <= 0 or not np.isfinite(points).all():
        raise ValueError("Invalid control selection input")
    key = owner.astype("i8").copy()
    marked = contour >= 0
    key[marked] = contour[marked].astype("i8") + key.max() + 1
    order = np.argsort(key, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
    selected = []
    parent = np.full(len(points), -1, dtype="i4")
    for ids in groups:
        q = points[ids]
        which = np.linalg.norm(q - q.mean(0), axis=2).max(1).argmin()
        residual = np.full(len(ids), np.inf)
        while True:
            distance = np.linalg.norm(q - q[which], axis=2).max(1)
            parent[ids[distance < residual]] = len(selected)
            selected.append(ids[which])
            residual = np.minimum(residual, distance)
            which = residual.argmax()
            if residual[which] <= limit_mm:
                break
    return np.asarray(selected), parent


def controls(archive, folder, limit_mm):
    """Use qualified fibers as controls, carrying their exact surface bindings."""
    folder.mkdir(exist_ok=True, parents=True)
    data = dict(np.load(archive))
    n = len(data["parent"])
    p = data["points"].reshape(n, -1, 3)
    k = p.shape[1]
    contour = data.get("contour", np.full(n, -1))
    indices, parent = select_guides(p, data["parent"], contour, limit_mm)
    guide = {
        key: values[indices]
        for key, values in data.items()
        if key not in ("points", "offsets", "radii", "parent")
    }
    guide["points"] = p[indices].reshape(-1, 3)
    guide["radii"] = data["radii"].reshape(n, k)[indices].ravel()
    guide["offsets"] = np.arange(len(indices) + 1, dtype="i4") * k
    guide["fiber_index"] = indices
    data["original_parent"] = data["parent"]
    data["parent"] = parent
    np.savez(folder / "guides.npz", **guide)
    np.savez(folder / "groom.npz", **data)
    error = np.linalg.norm(p - p[indices[parent]], axis=2).max(1)
    if error.max() > limit_mm:
        raise ValueError("Control assignment exceeded requested distance")
    report = {
        "control_count": len(indices),
        "strands": n,
        "limit_mm": limit_mm,
        "station_distance_mm_p50_p95_max": np.percentile(error, [50, 95, 100]).tolist(),
    }
    (folder / "controls.json").write_text(json.dumps(report, indent=2))


def write_lss(folder, surface):
    """Carry the generating guide as a one-hot association in the LSS triplet."""
    guides = np.load(folder / "guides.npz")
    fibers = np.load(folder / "groom.npz")
    v, t = surface["vertices"], surface["triangles"]
    data = line_data(fibers, "HairMain", v, t)
    data.update(line_data(guides, "Guides", v, t))
    parents = fibers["parent"]
    if parents.min() < 0 or parents.max() >= len(data["Guides"]):
        raise ValueError("Missing generating guide")
    ids = np.repeat(parents.astype("u4")[:, None], 3, axis=1)
    weights = np.zeros_like(ids, dtype="f4")
    weights[:, 0] = 1
    pigment = np.mean(fibers["colors"], axis=0).tolist()
    asset = LineAsset([("Fibers", {**MATERIAL, "baseColor": pigment})])
    asset.doc["asset"]["extras"] = {
        "trianglesSHA256": hashlib.sha256(t.astype("<u4").tobytes()).hexdigest(),
        "units": "metres",
        "axes": "right, up, front",
    }
    for name in ("HairMain", "Guides"):
        asset.group(
            name,
            data,
            (ids, weights),
            portable=False,
            first_strand=0,
            material_ids=np.zeros(len(data[name]), "i4"),
        )
    asset.save(folder / "groom.glb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("surface", type=Path)
    parser.add_argument("--select-from", type=Path)
    parser.add_argument("--limit-mm", type=float, default=10.0)
    args = parser.parse_args()
    if args.select_from:
        controls(args.select_from, args.folder, args.limit_mm)
    write_lss(args.folder, np.load(args.surface))


if __name__ == "__main__":
    main()
