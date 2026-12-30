"""Write grooms as standard Alembic curves without a DCC application.

An Ogawa container holds nested groups and data blocks. Alembic stores objects,
compound properties and samples in that tree. Only what static curves need is
written here: one sample per property and no time sampling beyond the default.

Positions are in centimeters, right, up and front.
"""

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

POD = {
    "uint8": (1, "uint8_t"),
    "int16": (4, "int16_t"),
    "int32": (6, "int32_t"),
    "float32": (10, "float32_t"),
    "float64": (11, "float64_t"),
    "str": (12, "string"),
}
CURVE = "schema=AbcGeom_Curve_v2"
EMPTY_DATA = 1 << 63


class Stream:
    """Children are written before their parent, which stores their offsets."""

    def __init__(self, file):
        self.file = file
        file.write(b"Ogawa" + b"\x00" + struct.pack(">H", 1) + bytes(8))

    def data(self, *parts):
        size = sum(len(p) for p in parts)
        if not size:
            return EMPTY_DATA
        at = self.file.tell()
        self.file.write(struct.pack("<Q", size))
        for p in parts:
            self.file.write(p)
        return at | EMPTY_DATA

    def group(self, children):
        if not children:
            return 0
        at = self.file.tell()
        self.file.write(struct.pack(f"<{len(children) + 1}Q", len(children), *children))
        return at

    def close(self, root):
        # The flag byte marks a complete file.
        self.file.seek(5)
        self.file.write(b"\xff")
        self.file.seek(8)
        self.file.write(struct.pack("<Q", root))


@dataclass
class Property:
    """An array or scalar with one sample, or a compound with children."""

    name: str
    value: object = None
    meta: str = ""
    scalar: bool = False
    children: list = field(default_factory=list)


@dataclass
class Node:
    name: str
    meta: str = ""
    properties: list = field(default_factory=list)
    children: list = field(default_factory=list)


class Metadata:
    """Short metadata strings are shared through a table of 254 entries."""

    def __init__(self):
        self.rows = {"": 0}

    def index(self, text):
        if text in self.rows:
            return self.rows[text]
        if len(text) > 255 or len(self.rows) > 254:
            return 255
        return self.rows.setdefault(text, len(self.rows))

    def table(self):
        return b"".join(bytes([len(t)]) + t.encode() for t in list(self.rows)[1:])


def _sample(stream, value):
    """Digest and payload, then dimensions where the size does not imply them."""
    if isinstance(value, list):
        raw = b"".join(v.encode() + b"\0" for v in value)
        key = hashlib.md5(b"str" + raw).digest()
        return [stream.data(key, raw), stream.data(struct.pack("<Q", len(value)))]
    raw = np.ascontiguousarray(value).data.cast("B") if value.size else b""
    digest = hashlib.md5(f"{value.dtype.name}{value.shape[1:]}".encode())
    digest.update(raw)
    return [stream.data(digest.digest(), raw), stream.data()]


def _property(stream, metadata, p):
    """Return the group of a property and its header entry."""
    index = metadata.index(p.meta)
    longest = max(len(p.name), len(p.meta), 1)
    hint, code = (0, "<B") if longest < 256 else (1, "<H")
    info = hint << 2 | index << 20
    head = b""
    if p.value is None:
        group = _compound(stream, metadata, p.children)
    else:
        value = p.value
        name = "str" if isinstance(value, list) else value.dtype.name
        extent = 1 if name == "str" or value.ndim == 1 else value.shape[1]
        if p.scalar:
            extent = value.size
            block, _ = _sample(stream, value.reshape(1, -1))
            group = stream.group([block])
        else:
            group = stream.group(_sample(stream, value))
        single = p.scalar or len(value) == 1
        kind = 1 if p.scalar else 3 if single else 2
        # Constant over time, one sample, default time sampling.
        info |= kind | POD[name][0] << 4 | 0x400 | 0x800 | extent << 12
        head = struct.pack(code, 1)
    head = struct.pack("<I", info) + head
    head += struct.pack(code, len(p.name)) + p.name.encode()
    if index == 255:
        head += struct.pack(code, len(p.meta)) + p.meta.encode()
    return group, head


def _compound(stream, metadata, properties):
    rows = [_property(stream, metadata, p) for p in properties]
    if not rows:
        return 0
    heads = b"".join(h for _, h in rows)
    return stream.group([g for g, _ in rows] + [stream.data(heads)])


def _object(stream, metadata, node):
    parts = [_compound(stream, metadata, node.properties)]
    heads = b""
    for child in node.children:
        parts.append(_object(stream, metadata, child))
        index = metadata.index(child.meta)
        heads += struct.pack("<I", len(child.name)) + child.name.encode()
        heads += bytes([index])
        if index == 255:
            heads += struct.pack("<I", len(child.meta)) + child.meta.encode()
    # Hashes of the properties and children let hosts detect changes.
    digest = hashlib.md5(heads + repr(parts).encode()).digest()
    parts.append(stream.data(heads, digest, hashlib.md5(digest).digest()))
    return stream.group(parts)


def write_archive(path, children, *, application="gaussian-hair"):
    path = Path(path)
    with path.open("wb") as file:
        stream = Stream(file)
        metadata = Metadata()
        top = _object(stream, metadata, Node("ABC", children=children))
        about = f"_ai_Application={application};_ai_AlembicVersion=Alembic 1.8.0"
        times = struct.pack("<IdId", 1, 1.0, 1, 0.0)
        root = [
            stream.data(struct.pack("<i", 0)),
            stream.data(struct.pack("<i", 10800)),
            top,
            stream.data(about.encode()),
            stream.data(times),
            stream.data(metadata.table()),
        ]
        stream.close(stream.group(root))
    return path


def parameter(name, value, scope):
    """A geometry parameter: con, uni per curve, or vtx per point."""
    if isinstance(value, list):
        kind, extent, view = "string", 1, ""
    else:
        kind = POD[value.dtype.name][1]
        extent = 1 if value.ndim == 1 else value.shape[1]
        view = "interpretation=vector;" if extent in (2, 3) else ""
    meta = f"geoScope={scope};{view}isGeomParam=true;podExtent={extent};podName={kind}"
    return Property(name, value, meta)


def curves(name, points, counts, width, *, uv=None, attributes=()):
    """One linear curve object with widths and named attributes."""
    points = np.asarray(points, "f4").reshape(-1, 3)
    counts = np.asarray(counts, "i4")
    width = np.asarray(width, "f4").ravel()
    if (
        not len(points)
        or counts.min() < 2
        or counts.sum() != len(points)
        or width.shape != (len(points),)
        or not np.isfinite(points).all()
        or not (width > 0).all()
    ):
        raise ValueError("Expected finite curves with positive widths")
    geometry = [
        Property(
            ".selfBnds",
            np.concatenate((points.min(0), points.max(0))).astype("f8"),
            "interpretation=box",
            scalar=True,
        ),
        Property("P", points, "geoScope=vtx;interpretation=point"),
        Property("nVertices", counts),
        # Linear, open, without a basis.
        Property("curveBasisAndType", np.array([1, 0, 0, 0], "u1"), scalar=True),
        parameter("width", width, "vtx"),
    ]
    if uv is not None:
        geometry.append(parameter("uv", np.asarray(uv, "f4"), "uni"))
    extra = []
    for key, value, scope in attributes:
        rows = {"con": 1, "uni": len(counts), "vtx": len(points)}[scope]
        if len(value) != rows:
            raise ValueError("Attribute does not match its scope: " + key)
        extra.append(parameter(key, value, scope))
    if extra:
        geometry.append(Property(".arbGeomParams", children=extra))
    schema = CURVE + ";schemaBaseType=AbcGeom_GeomBase_v1"
    return Node(
        name,
        CURVE + ";schemaObjTitle=AbcGeom_Curve_v2:.geom",
        [Property(".geom", meta=schema, children=geometry)],
    )


def to_scene(points):
    """Capture axes (right, down, back) in mm to right, up, front in cm."""
    return (np.asarray(points, float) * [0.1, -0.1, -0.1]).astype("f4")


def read_archive(path):
    """Read back objects as {path: {property: array}}. Used by the self check."""
    raw = np.memmap(path, mode="r")

    def u64(at, n=1):
        return np.frombuffer(raw[at : at + 8 * n], "<u8")

    if bytes(raw[:6]) != b"Ogawa\xff" or bytes(raw[6:8]) != b"\x00\x01":
        raise ValueError("Not a complete Ogawa archive")

    def group(at):
        at = int(at)
        return [] if not at else [int(x) for x in u64(at + 8, int(u64(at)[0]))]

    def data(at):
        at = int(at)
        if at == EMPTY_DATA:
            return b""
        if not at & EMPTY_DATA:
            raise ValueError("Expected data, found a group")
        at &= EMPTY_DATA - 1
        return raw[at + 8 : at + 8 + int(u64(at)[0])]

    root = group(u64(8)[0])
    if len(root) != 6:
        raise ValueError("Unexpected archive layout")
    codes = {v[0]: k for k, v in POD.items()}
    found = {}

    def properties(at, prefix, out):
        children = group(at)
        if not children:
            return
        head = bytes(data(children[-1]))
        pos = 0
        for child in children[:-1]:
            info = struct.unpack_from("<I", head, pos)[0]
            pos += 4
            size = (1, 2, 4)[info >> 2 & 3]

            def number(size=size):
                nonlocal pos
                value = int.from_bytes(head[pos : pos + size], "little")
                pos += size
                return value

            kind = info & 3
            if kind and number() != 1:
                raise ValueError("Expected static samples")
            length = number()
            name = head[pos : pos + length].decode()
            pos += length
            if info >> 20 & 255 == 255:
                skip = number()
                pos += skip
            if not kind:
                properties(child, prefix + name + "/", out)
                continue
            payload = data(group(child)[0])[16:]
            pod, extent = codes[info >> 4 & 15], info >> 12 & 255
            if pod == "str":
                out[prefix + name] = bytes(payload).decode().split("\0")[:-1]
            else:
                a = np.frombuffer(payload, pod)
                out[prefix + name] = a if extent == 1 else a.reshape(-1, extent)
        if pos != len(head):
            raise ValueError("Unparsed property headers")

    def walk(at, path):
        children = group(at)
        out = {}
        properties(children[0], "", out)
        found[path or "/"] = out
        head, pos = bytes(data(children[-1]))[:-32], 0
        for child in children[1:-1]:
            size = struct.unpack_from("<I", head, pos)[0]
            name = head[pos + 4 : pos + 4 + size].decode()
            pos += 5 + size
            if head[pos - 1] == 255:
                pos += 4 + struct.unpack_from("<I", head, pos)[0]
            walk(child, path + "/" + name)

    try:
        walk(root[2], "")
    finally:
        # Break the recursive closures. Otherwise the file stays mapped
        # until cyclic GC and can block a checked package rename on Windows.
        walk = properties = None
    return found
