"""The working frame is right, down, back in millimetres."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GroomConfig:
    top_y: float
    temple_y: float
    front_z: float
    crown_z: float
    back_stop_y: float
    temple_stop_y: float
    seam_y: float
    tuft_y: float
    frontage_y: float
    center_z: float
    center_x: float
    part_y: float
    nape_y: float
    side_y: float
    side_x: float
    scale: float
    color: tuple[float, float, float]
    supplement_y: float
    supplement_limit: float
    part_fraction: float = 0.0
    legacy: bool = False
    support_depth_mm: float = 30.0
    drape_fraction: float = 0.0
    edge_brightening: float = 0.0
    edge_thinning: float = 0.0
    root_color: tuple[float, float, float] | None = None
    root_fade: float = 0.36
    pigment_variation: float = 1.0
    cohesion: float = 0.0
    flow_strength: float = 0.0
    tip_taper: float = 0.63
    split_probability: float | None = None
    split_start: float = 0.36

    @classmethod
    def classic(cls):
        return cls(
            -45,
            -24,
            -42,
            35,
            99,
            36,
            -65,
            -57,
            -18,
            0,
            0,
            0,
            62,
            5,
            45,
            1,
            (0.018, 0.014, 0.013),
            -58,
            43,
            0,
            True,
            edge_brightening=0.85,
            edge_thinning=0.36,
        )

    @classmethod
    def derive(cls, points, bounds, style=None):
        style = dict(style or {})
        preset = style.pop("preset", "relative")
        if preset not in ("relative", "classic"):
            raise ValueError("Unknown preset")
        if preset == "classic":
            if style:
                raise ValueError("Classic preset is fixed")
            return cls.classic()
        lo, hi = points.min(0), points.max(0)
        x, y, z = (lo + hi) / 2
        scale = (hi[0] - lo[0]) / 146
        if scale <= 0:
            raise ValueError("Scalp has no width")
        front, back = np.array(bounds["part_x_by_z"])[[0, -1], 0]
        edge = np.interp(front, *np.array(bounds["height_by_z"]).T)
        top = lo[1]
        line = max(top + 25 * scale, edge)
        data = {
            "top_y": line + 12 * scale,
            "temple_y": line + 33 * scale,
            "front_z": front + 0.18 * (back - front),
            "crown_z": front + 0.8 * (back - front),
            "back_stop_y": hi[1] + 66 * scale,
            "temple_stop_y": line + 93 * scale,
            "seam_y": top + 0.82 * (line - top),
            "tuft_y": line,
            "frontage_y": line + 39 * scale,
            "center_z": z,
            "center_x": x,
            "part_y": y + 38 * scale,
            "nape_y": hi[1] + 30 * scale,
            "side_y": line + 62 * scale,
            "side_x": 45 * scale,
            "scale": scale,
            "supplement_y": line - scale,
            "supplement_limit": hi[1] + 10 * scale,
            "part_fraction": 0.0,
            "support_depth_mm": 30.0,
            "drape_fraction": 0.0,
            "edge_brightening": 0.0,
            "edge_thinning": 0.0,
            "root_color": None,
            "root_fade": 0.36,
            "pigment_variation": 1.0,
            "cohesion": 0.0,
            "flow_strength": 0.0,
            "tip_taper": 0.63,
            "split_probability": None,
            "split_start": 0.36,
            "color": (0.12, 0.07, 0.04),
        }
        if set(style) - set(data):
            raise ValueError("Unknown style parameter")
        data.update(style)
        root = data.pop("root_color")
        if root is not None:
            root = np.asarray(root, float)
            if root.shape != (3,) or not ((root >= 0) & (root <= 1)).all():
                raise ValueError("Expected linear root reflectance RGB")
            root = tuple(root)
        split = data.pop("split_probability")
        if split is not None and not (
            isinstance(split, (int, float)) and 0 <= split <= 1
        ):
            raise ValueError("Invalid split probability")
        rgb = np.asarray(data.pop("color"), float)
        if (
            rgb.shape != (3,)
            or not np.isfinite(rgb).all()
            or rgb.min() < 0
            or rgb.max() > 1
        ):
            raise ValueError("Expected linear reflectance RGB")
        if (
            not all(np.isscalar(v) and np.isfinite(v) for v in data.values())
            or data["scale"] <= 0
            or not 0 <= data["part_fraction"] <= 0.5
            or not 2 <= data["support_depth_mm"] <= 250
            or not 0 <= data["drape_fraction"] <= 0.9
            or not 0 < data["root_fade"] <= 1
            or not 0 <= data["split_start"] < 1
            or not 0 <= data["edge_thinning"] < 1
            or any(
                not 0 <= data[k] <= 1
                for k in (
                    "edge_brightening",
                    "flow_strength",
                    "tip_taper",
                    "cohesion",
                    "pigment_variation",
                )
            )
        ):
            raise ValueError("Invalid style parameter")
        return cls(**data, color=tuple(rgb), root_color=root, split_probability=split)


def load_mesh(path, masks=None, scale=1.0):
    """Use a mesh with explicit vertex or face labels. Preserve index order."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as a:
            data = dict(a)
    elif path.suffix.lower() in (".obj", ".glb"):
        import trimesh

        mesh = trimesh.load(path, force="mesh", process=False, maintain_order=True)
        data = {"vertices": mesh.vertices, "triangles": mesh.faces}
        uv = getattr(mesh.visual, "uv", None)
        if uv is not None:
            data["triangle_uvs"] = uv[mesh.faces]
    else:
        raise ValueError("Expected NPZ, OBJ or GLB")
    if masks:
        with np.load(masks) as labels:
            if set(labels.files) - {
                "scalp",
                "exclude",
                "scalp_faces",
                "exclude_faces",
                "ears",
            }:
                raise ValueError("Unexpected mask key")
            data.update(labels)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid millimetre conversion")
    data["vertices"] = np.asarray(data["vertices"], float) * scale
    return data


def ear_weights(mesh):
    """Optional pinna labels. The rest of the head remains a depth occluder."""
    labels = mesh.get("ears")
    if labels is None and "group_names" in mesh:
        groups = dict(zip(mesh["group_names"], mesh["groups"], strict=True))
        labels = groups.get("ears")
    if labels is None:
        return np.zeros(len(mesh["vertices"]), "f4")
    ear = np.asarray(labels, "f4")
    if ear.shape != (len(mesh["vertices"]),) or not ((ear >= 0) & (ear <= 1)).all():
        raise ValueError("Expected per-vertex ear weights between zero and one")
    return ear


def scalp_masks(mesh):
    """Derive a conservative growth envelope from labelled skin and both ears.

    All dimensions are relative to ear spacing in the upright mesh frame.
    This limits where photographs can *place roots*. Shafts remain free to
    pass over ears, cheeks, shoulders and the back of the neck.
    """
    v = np.asarray(mesh["vertices"], float)
    if "group_names" not in mesh or "skin_exterior" not in mesh["group_names"]:
        raise ValueError(
            "Supply scalp/exclude masks or label exterior skin and both ears"
        )
    groups = dict(zip(mesh["group_names"], mesh["groups"], strict=True))
    ear = ear_weights(mesh)
    skin = np.asarray(groups["skin_exterior"]) > 0.9
    pinna = v[ear > 0.25]
    if len(pinna) < 4 or not np.isfinite(pinna).all() or np.ptp(pinna[:, 0]) == 0:
        raise ValueError("Supply scalp/exclude masks or label both ears")
    axis = 0.5 * (np.min(pinna[:, 0]) + np.max(pinna[:, 0]))
    left = np.median(pinna[pinna[:, 0] < axis], axis=0)
    right = np.median(pinna[pinna[:, 0] >= axis], axis=0)
    width = right[0] - left[0]
    if not np.isfinite(width) or width <= 0 or np.ptp(pinna[:, 1]) > width:
        raise ValueError("Supply scalp/exclude masks or label both ears")
    x, y, z = ((v - (left + right) * 0.5) / width).T
    # Forehead above the brow, a narrow temple corridor and posterior
    # scalp down to the nape. Use smooth depth transitions on each flank.
    crown = y < -0.36
    temple = (abs(x) > 0.34) & (y < np.interp(z, [-0.42, -0.18], [-0.33, 0.10]))
    rear = y < np.interp(z, [-0.30, 0.0, 0.20, 0.40], [-0.36, -0.18, 0.27, 0.41])
    scalp = skin & (ear < 0.01) & (crown | temple | rear)
    for name in ("left_brow_region", "middle_brow_region", "right_brow_region"):
        if name in groups:
            scalp &= groups[name] < 0.05
    if "exclude" in mesh:
        scalp &= ~np.asarray(mesh["exclude"], bool)
    if not scalp[mesh["triangles"]].all(1).any():
        raise ValueError("No growth faces inside the ear-relative scalp envelope")
    return {"scalp": scalp, "exclude": ~scalp}


def domain(mesh):
    v, t = mesh["vertices"], mesh["triangles"]

    def mask(name, n):
        a = np.asarray(mesh[name])
        if a.shape != (n,) or not np.isin(a, [0, 1]).all():
            raise ValueError("Expected binary mask " + name)
        return a.astype(bool)

    if "scalp" in mesh or "scalp_faces" in mesh:
        if "exclude" not in mesh and "exclude_faces" not in mesh:
            raise ValueError("Supply an explicit exclusion mask")
        faces = np.ones(len(t), bool)
        if "scalp" in mesh:
            faces &= mask("scalp", len(v))[t].all(1)
        if "scalp_faces" in mesh:
            faces &= mask("scalp_faces", len(t))
        if "exclude" in mesh:
            faces &= ~mask("exclude", len(v))[t].any(1)
        if "exclude_faces" in mesh:
            faces &= ~mask("exclude_faces", len(t))
        vertices = np.zeros(len(v), bool)
        vertices[t[faces]] = True
    elif "group_names" in mesh:
        groups = dict(zip(mesh["group_names"], mesh["groups"], strict=True))
        vertices = (groups["skin_exterior"] > 0.9) & (groups["ears"] < 0.01)
        faces = vertices[t].all(1)
    else:
        raise ValueError("Missing scalp masks")
    if not faces.any():
        raise ValueError("No eligible faces")
    return vertices, faces


def hairline(points, supplied=None):
    lo, hi = points.min(0), points.max(0)
    x, _, z = (hi + lo) / 2
    depth = hi[2] - lo[2]
    width = max(0.5, (hi[0] - lo[0]) * 0.03)
    bounds = {
        "height_by_z": [[lo[2], hi[1] + width], [hi[2], hi[1] + width]],
        "part_x_by_z": [[lo[2], x], [z + 0.25 * depth, x]],
        "width": width,
    }
    bounds.update(supplied or {})
    for key in ["part_x_by_z", "height_by_z"]:
        a = np.asarray(bounds[key], float)
        if (
            a.ndim != 2
            or a.shape[1] != 2
            or len(a) < 2
            or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0)
        ):
            raise ValueError("Expected increasing z in " + key)
    if not np.isfinite(bounds["width"]) or bounds["width"] <= 0:
        raise ValueError("Invalid part width")
    return bounds
