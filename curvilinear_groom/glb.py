"""Read back the line streams produced by this package."""

import json
import struct
from pathlib import Path

import numpy as np


def read_glb(path):
    """Read the two standard chunks produced by the Blender GLB exporter."""
    with Path(path).open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("Incomplete GLB header")
        magic, version, total, length, kind = struct.unpack("<4sIIII", header)
        if (magic, version, kind) != (b"glTF", 2, 0x4E4F534A) or total != Path(
            path
        ).stat().st_size:
            raise ValueError("Invalid GLB 2 container")
        doc = json.loads(stream.read(length))
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("Missing binary chunk")
        size, kind = struct.unpack("<II", header)
        payload = stream.read()
        if kind != 0x004E4942 or size != len(payload):
            raise ValueError("Invalid binary chunk")
    return doc, memoryview(payload)


def accessor(doc, blob, i):
    a = doc["accessors"][i]
    view = doc["bufferViews"][a["bufferView"]]
    if view["buffer"] != 0:
        raise ValueError("Unexpected external buffer")
    name = a["type"]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[name]
    dtype = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
    begin = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    count = a["count"]
    if (
        count <= 0
        or begin % 4
        or begin + count * width * 4 > view.get("byteOffset", 0) + view["byteLength"]
        or begin + count * width * 4 > len(blob)
    ):
        raise ValueError("Accessor lies outside its declared buffer")
    out = np.frombuffer(blob, dtype=dtype, count=count * width, offset=begin).reshape(
        count, width
    )
    return out[:, 0] if width == 1 else out


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def _lines(doc, blob, pr, group):
    """Read only LineAsset's tightly packed streams. Verify both endpoints before dropping the second."""

    def read(index, width, dtype):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        require(
            index >= 0
            and acc["bufferView"] >= 0
            and not acc.get("normalized")
            and "sparse" not in acc
            and "byteStride" not in view,
            "Expected dense LineAsset accessor",
        )
        data = accessor(doc, blob, index)
        shape = (len(data),) if width == 1 else (len(data), width)
        require(
            data.shape == shape and data.dtype == dtype,
            "Invalid LineAsset attribute type",
        )
        return data

    require(pr["mode"] == 1, "Expected indexed LINES")
    attrs = pr["attributes"]
    p = read(attrs["POSITION"], 3, "<f4")
    r = read(attrs["_RADIUS"], 1, "<f4")
    k = group["pointsPerStrand"]
    require(k >= 2 and len(p) % k == 0 and len(p) == len(r), "Invalid strand stations")
    edges = read(pr["indices"], 1, "<u4").reshape(-1, 2)
    starts = edges[:, 0]
    require(
        np.array_equal(
            starts, np.arange(len(p), dtype="u4").reshape(-1, k)[:, :-1].ravel()
        )
        and np.array_equal(edges[:, 1], starts + 1),
        "Missing or bridging line",
    )

    fields = {
        "_STRAND": (1, "<u4"),
        "_HOST": (1, "<u4"),
        "_BIND": (3, "<f4"),
        "TEXCOORD_0": (2, "<f4"),
    }
    if group["role"] == "strands":
        fields.update(_GUIDES=(3, "<u4"), _GUIDE_WEIGHTS=(3, "<f4"))
    else:
        require(
            not {"_GUIDES", "_GUIDE_WEIGHTS"}.intersection(attrs),
            "Unexpected guide parent",
        )
    roots = {}
    for key, spec in fields.items():
        x = read(attrs[key], *spec)
        require(
            len(x) == len(p) and np.all(x.reshape(-1, k, *x.shape[1:]) == x[::k, None]),
            f"Changing per-strand {key}",
        )
        roots[key] = x[::k]
    return p, r, starts, roots


def _streams(m, doc, blob):
    meshes = {mesh["name"]: mesh["primitives"] for mesh in doc["meshes"]}
    groups = m["groups"]
    require(
        len(meshes) == len(doc["meshes"]) and groups.keys() == meshes.keys(),
        "Line group mismatch",
    )
    require(not m["rigidToHost"], "Rigid facial streams require separate validation")
    # LineAsset writes identity-space nodes and isolates Guides from the active scene.
    visible = doc["scenes"][doc["scene"]]["nodes"]
    require(
        len(doc["nodes"]) == len(groups)
        and len(set(visible)) == len(visible) == len(groups) - 1,
        "Invalid render scene",
    )
    for i, node in enumerate(doc["nodes"]):
        require(
            node["mesh"] == i
            and node["name"] == doc["meshes"][i]["name"]
            and (i in visible) == (node["name"] != "Guides")
            and not {
                "matrix",
                "scale",
                "rotation",
                "translation",
                "children",
                "skin",
            }.intersection(node),
            "Expected untransformed render groups with hidden Guides",
        )
    materials = {pr["material"] for primitives in meshes.values() for pr in primitives}
    require(
        "Guides" in groups and len(groups) > 1 and len(materials) == 1,
        "One guided dry material required",
    )
    (material,) = materials
    require(material >= 0, "Invalid material")
    chunks = {"render": [], "guides": []}
    for name, g in sorted(groups.items(), key=lambda item: item[1]["firstStrand"]):
        guides = name == "Guides"
        require(
            g["role"] == ("guides" if guides else "strands"), "Unsupported line role"
        )
        parts = [_lines(doc, blob, pr, g) for pr in meshes[name]]
        require(parts, "Empty line group")
        ids = np.concatenate([q[3]["_STRAND"] for q in parts])
        k = g["pointsPerStrand"]
        require(
            g["strands"] == len(ids)
            and g["segments"] == len(ids) * (k - 1)
            and np.array_equal(ids, g["firstStrand"] + np.arange(len(ids))),
            "Invalid group counts or strand IDs",
        )
        if guides:
            require(
                g["firstStrand"] == 0
                and len(ids) == m["guideCount"]
                and k == m["pointsPerGuide"],
                "Guide table mismatch",
            )
        chunks["guides" if guides else "render"].extend(parts)
    streams = {}
    for role, records in chunks.items():
        p, r, starts, rows = zip(*records, strict=True)
        base = np.cumsum([0] + [len(a) for a in p[:-1]], dtype="u4")
        roots = {name: np.concatenate([row[name] for row in rows]) for name in rows[0]}
        ids = roots["_STRAND"]
        require(
            np.array_equal(ids, np.arange(len(ids))),
            "Overlapping or missing strand IDs",
        )
        lengths = np.concatenate(
            [
                np.full(len(row["_STRAND"]), len(x) // len(row["_STRAND"]), dtype="u4")
                for row, x in zip(rows, p, strict=True)
            ]
        )
        streams[role] = {
            "positions": np.concatenate(p),
            "radii": np.concatenate(r),
            "strand_offsets": np.cumsum(np.r_[0, lengths], dtype="u4"),
            "segment_indices": np.concatenate(
                [start + offset for start, offset in zip(starts, base, strict=True)]
            ),
            "uvs": roots["TEXCOORD_0"],
            "host_triangles": roots["_HOST"],
            "bind_coords": roots["_BIND"],
            "guide_ids": roots.get("_GUIDES"),
            "guide_weights": roots.get("_GUIDE_WEIGHTS"),
        }
    render = streams["render"]
    require(
        len(render["uvs"]) == m["renderStrands"]
        and len(render["segment_indices"]) == m["renderSegments"],
        "Render count mismatch",
    )
    return streams, doc["materials"][material]["extensions"]["NV_materials_hair"]
