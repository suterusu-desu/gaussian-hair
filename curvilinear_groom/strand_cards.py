"""Hair cards built from finished strands, with the strands drawn into them.

Start from the large ribbons of the groom and split them into flat clusters.
Each cluster becomes one curved strip that follows its own strands, and those
strands are rasterized into the strip's private tile of a shared atlas. Every
texel therefore shows hair that really exists at that place.
"""

import heapq
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from .optical_depth import unit
from .rod_geometry import distances, respace


@dataclass
class Cards:
    vertices: np.ndarray  # card, row, column, xyz in mm
    normals: np.ndarray
    uv: np.ndarray
    owner: np.ndarray  # card of each strand
    length: np.ndarray
    width: np.ndarray  # half width of each row, mm
    shape: np.ndarray  # opacity, direction u and v, depth
    detail: np.ndarray  # root to tip, strand id, visibility, thickness

    def triangles(self):
        n, rows, columns = self.vertices.shape[:3]
        i = np.arange(n * rows * columns).reshape(n, rows, columns)
        a, b = i[:, :-1, :-1].ravel(), i[:, :-1, 1:].ravel()
        c, d = i[:, 1:, :-1].ravel(), i[:, 1:, 1:].ravel()
        return np.concatenate((np.stack((a, c, b), 1), np.stack((b, c, d), 1)))


def cluster(points, groups, center, count, *, flat=2.6, stations=7):
    """Split groups at their widest direction until `count` clusters exist.

    Distance along the head normal weighs more, which favors wide thin
    clusters that a strip can represent.
    """
    q = respace(points, stations)
    out = unit(q - center)
    base = q.mean(0)
    rise = ((q - base) * out).sum(2, keepdims=True)
    feature = (q + (flat - 1) * rise * out).reshape(len(q), -1)
    owner = np.unique(groups, return_inverse=True)[1]
    if owner.max() + 1 > count:
        raise ValueError("More groups than cards")
    heap, members = [], {}

    def push(key, ids):
        members[key] = ids
        x = feature[ids]
        spread = float(np.square(x - x.mean(0)).sum()) if len(ids) >= 8 else 0.0
        heapq.heappush(heap, (-spread, key))

    for key in range(owner.max() + 1):
        push(key, np.flatnonzero(owner == key))
    while len(members) < count:
        spread, key = heapq.heappop(heap)
        if spread == 0:
            break
        ids = members[key]
        x = feature[ids] - feature[ids].mean(0)
        axis = np.linalg.eigh(x.T @ x)[1][:, -1]
        side = x @ axis
        cut = side > np.median(side)
        if not 3 < cut.sum() < len(ids) - 3:
            push(len(members), ids[cut]) if cut.any() and not cut.all() else None
            if cut.all() or not cut.any():
                continue
            push(key, ids[~cut])
            continue
        push(len(members), ids[cut])
        push(key, ids[~cut])
    label = np.empty(len(points), int)
    for new, ids in enumerate(members.values()):
        label[ids] = new
    return label


def _smooth(x, passes):
    for _ in range(passes):
        x = np.concatenate(
            (x[:1], 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:], x[-1:])
        )
    return x


def strip(points, center, rows, dense=96):
    """Center line, width axis, normal and half width of one cluster."""
    length = distances(points).sum(1)
    reach = float(np.percentile(length, 92))
    at = np.linspace(0, reach, dense)
    arc = np.concatenate((np.zeros((len(points), 1)), distances(points).cumsum(1)), 1)
    track = np.stack(
        [
            np.stack([np.interp(at, s, p[:, a]) for a in range(3)], 1)
            for s, p in zip(arc, points, strict=True)
        ]
    )
    alive = (at[None] <= length[:, None] + 1e-6).astype(float)
    weight = np.maximum(alive, 1e-6)
    middle = (track * weight[..., None]).sum(0) / weight.sum(0)[:, None]
    # Strands that end early make the mean jump. Follow mean directions and
    # let the line drift slowly towards the middle of those still there.
    step = np.diff(track, axis=1) * weight[:, 1:, None]
    step = step.sum(0) / weight[:, 1:].sum(0)[:, None]
    line = middle.copy()
    for i in range(1, dense):
        ahead = line[i - 1] + step[i - 1]
        line[i] = ahead + 0.07 * (middle[i] - ahead)
    line = _smooth(line, 6)
    tangent = unit(np.gradient(line, axis=0))
    # Lie flat on the head where the direction allows it, else carry the frame
    # along. A strand that points straight out has no flat side of its own.
    flat = np.cross(unit(line - center), tangent)
    side = np.empty_like(flat)
    start = int(np.linalg.norm(flat[: dense // 3], axis=1).argmax())
    side[start] = unit(flat[start])
    for steps in (range(start + 1, dense), range(start - 1, -1, -1)):
        for i in steps:
            last = side[i - 1] if i > start else side[i + 1]
            carried = unit(last - (last @ tangent[i]) * tangent[i])
            wish = flat[i] * np.sign(flat[i] @ carried)
            side[i] = unit(carried + 0.12 * wish * np.linalg.norm(wish))
    up = np.cross(tangent, side)
    offset = track - line
    a, b = (offset * side).sum(2), (offset * up).sum(2)
    aa, bb, ab = ((x * weight).sum(0) / weight.sum(0) for x in (a * a, b * b, a * b))
    # Turn towards the widest direction where the cluster is clearly flat.
    turn = 0.5 * np.arctan2(2 * ab, aa - bb)
    trust = np.sqrt((aa - bb) ** 2 + 4 * ab**2) / (aa + bb + 1e-6)
    turn = _smooth(turn.clip(-0.9, 0.9) * trust, 20)
    axis = side * np.cos(turn)[:, None] + up * np.sin(turn)[:, None]
    normal = np.cross(tangent, axis)
    a, b = (offset * axis).sum(2), (offset * normal).sum(2)
    half = np.sqrt((a * a * weight).sum(0) / weight.sum(0))
    half = _smooth(2.05 * half + 0.35, 10)
    # Bend across the strip: depth as a parabola of the lateral position.
    s = a / half
    s2 = (s * s - (s * s * weight).sum(0) / weight.sum(0)) * weight
    bow = (s2 * b).sum(0) / ((s2 * s2).sum(0) + 4)
    bow = _smooth(bow.clip(-0.5 * half, 0.5 * half), 12)
    pick = np.linspace(0, dense - 1, rows)
    frame = [
        np.stack([np.interp(pick, np.arange(dense), v[:, c]) for c in range(3)], 1)
        for v in (line, axis, normal)
    ]
    plane = [np.interp(pick, np.arange(dense), v) for v in (half, bow)]
    detail = {
        "arc": at,
        "lateral": s,
        "depth": b - bow * s * s,
        "alive": alive > 0.5,
        "length": length,
        "half": half,
        "bow": bow,
    }
    return (*frame, *plane, reach, detail)


@njit(fastmath=True)
def _draw(lateral, depth, radius, tip, tag, seen, order, half, dy, tile):
    """Composite strands front to back into one tile, row by row."""
    rows, columns = tile.shape[:2]
    for y in range(rows):
        scale = 0.5 * columns / half[y]
        for i in order:
            if tip[i, y] > 1 or tip[i, y] < 0:
                continue
            x = (lateral[i, y] + 1) * 0.5 * columns
            j = min(y + 1, rows - 1)
            k = max(y - 1, 0)
            slope = (lateral[i, j] * half[j] - lateral[i, k] * half[k]) / max(
                (j - k) * dy, 1e-6
            )
            run = np.sqrt(1 + slope * slope)
            # Horizontal extent of the strand inside this row of texels.
            wide = 2 * radius[i, y] * run * scale + abs(slope) * dy * scale
            solid = min(1.0, 2 * radius[i, y] * run * scale / max(wide, 1e-9))
            lo, hi = x - 0.5 * wide, x + 0.5 * wide
            for c in range(
                max(0, int(np.floor(lo))), min(columns, int(np.floor(hi)) + 1)
            ):
                cover = solid * max(0.0, min(hi, c + 1.0) - max(lo, float(c)))
                if cover <= 0:
                    continue
                t = tile[y, c]
                share = (1 - t[0]) * min(cover, 1.0)
                t[0] += share
                t[1] += share * slope / run
                t[2] += share / run
                t[3] += share * depth[i, y]
                t[4] += share * tip[i, y]
                t[5] += share * tag[i]
                t[6] += share * seen[i, y]
                t[7] += cover


def _bleed(image, alpha, rounds=6):
    """Extend values into empty texels so filtering does not darken edges."""
    known = alpha > 1e-3
    for _ in range(rounds):
        total = np.zeros(image.shape)
        weight = np.zeros(alpha.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            k = np.roll(known, (dy, dx), (0, 1))
            total += np.roll(image, (dy, dx), (0, 1)) * k[..., None]
            weight += k
        new = ~known & (weight > 0)
        image[new] = total[new] / weight[new][:, None]
        known |= new
    return image


def build(
    groom,
    center,
    field=None,
    *,
    cards=960,
    rows=14,
    columns=3,
    atlas=4096,
    tile=(256, 64),
):
    """Cards and atlas from a rectangular groom with ribbon labels."""
    p = np.asarray(groom["points"], float)
    r = np.asarray(groom["radii"], float)
    if (
        p.ndim != 3
        or r.shape != p.shape[:2]
        or rows < 3
        or columns < 3
        or columns % 2 == 0
    ):
        raise ValueError("Expected rectangular strands and an odd number of columns")
    high, wide = tile
    across, down = atlas // wide, atlas // high
    if cards > across * down:
        raise ValueError("Atlas has too few tiles")
    groups = np.asarray(groom.get("macro", np.zeros(len(p), int)))
    owner = cluster(p, groups, center, cards)
    n = owner.max() + 1
    shape = np.zeros((atlas, atlas, 4), "u1")
    detail = np.zeros((atlas, atlas, 4), "u1")
    shape[..., 1:] = 128
    vertices = np.empty((n, rows, columns, 3), "f4")
    normals = np.empty_like(vertices)
    uv = np.empty((n, rows, columns, 2), "f4")
    lengths, widths = np.empty(n, "f4"), np.empty((n, rows), "f4")
    rng = np.random.default_rng(31)
    tag = rng.random(len(p))
    s = np.linspace(-1, 1, columns)
    order = np.argsort(owner, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(owner[order])) + 1)
    pad = 2
    for card, ids in enumerate(parts):
        line, axis, normal, half, bow, reach, d = strip(p[ids], center, rows)
        lengths[card], widths[card] = reach, half
        offset = s[None, :, None] * half[:, None, None] * axis[:, None]
        rise = (bow[:, None] * s**2)[..., None] * normal[:, None]
        vertices[card] = line[:, None] + offset + rise
        lean = (2 * bow[:, None] * s / half[:, None])[..., None] * axis[:, None]
        normals[card] = unit(normal[:, None] - lean)
        # Draw at tile resolution, inside a border that stops tile mixing.
        inner = (high - 2 * pad, wide - 2 * pad)
        y = (np.arange(inner[0]) + 0.5) / inner[0] * reach
        put = np.stack([np.interp(y, d["arc"], v) for v in d["lateral"]])
        deep = np.stack([np.interp(y, d["arc"], v) for v in d["depth"]])
        tip = y[None] / d["length"][:, None]
        u = np.linspace(0, 1, r.shape[1])
        thick = np.stack(
            [np.interp(t.clip(0, 1), u, v) for t, v in zip(tip, r[ids], strict=True)]
        )
        if field is None:
            seen = np.ones_like(tip)
        else:
            sub = p[ids][:, :: max(1, p.shape[1] // 32)]
            values = field.sample(sub)[..., 4]
            w = np.linspace(0, 1, sub.shape[1])
            seen = np.stack(
                [
                    np.interp(t.clip(0, 1), w, v)
                    for t, v in zip(tip, values, strict=True)
                ]
            )
        canvas = np.zeros((*inner, 8))
        near = np.argsort(-deep.mean(1))
        _draw(
            put,
            deep,
            thick,
            tip,
            tag[ids],
            seen,
            near,
            np.interp(y, d["arc"], d["half"]),
            reach / inner[0],
            canvas,
        )
        alpha = canvas[..., 0]
        value = canvas[..., 1:7] / alpha.clip(1e-6)[..., None]
        value = _bleed(value, alpha)
        full = np.zeros((high, wide, 8))
        full[pad:-pad, pad:-pad, 0] = alpha
        full[pad:-pad, pad:-pad, 1:7] = value
        full[pad:-pad, pad:-pad, 7] = canvas[..., 7]
        full[..., 1:7] = np.pad(value, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        i, j = divmod(card, across)
        at = np.s_[i * high : (i + 1) * high, j * wide : (j + 1) * wide]
        a = [
            full[..., 0],
            full[..., 1] * 0.5 + 0.5,
            full[..., 2] * 0.5 + 0.5,
            full[..., 3] / 16 + 0.5,
        ]
        b = [full[..., 4], full[..., 5], full[..., 6], 1 - np.exp(-full[..., 7])]
        shape[at] = (np.stack(a, -1).clip(0, 1) * 255 + 0.5).astype("u1")
        detail[at] = (np.stack(b, -1).clip(0, 1) * 255 + 0.5).astype("u1")
        across_u = (j * wide + pad + (s * 0.5 + 0.5) * inner[1]) / atlas
        down_v = (i * high + pad + np.linspace(0, 1, rows) * inner[0]) / atlas
        uv[card, ..., 0] = across_u
        uv[card, ..., 1] = down_v[:, None]
    return Cards(vertices, normals, uv, owner, lengths, widths, shape, detail)


def silhouette(cards, W, K, size, threshold=0.33):
    """Opacity of the textured cards from one camera, for checking the shape."""
    v = cards.vertices.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
    uv = v @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    image = np.zeros(size, "f4")
    _paint(
        uv,
        cards.uv.reshape(-1, 2) * cards.shape.shape[0],
        cards.triangles(),
        cards.shape[..., 0],
        image,
    )
    return image


@njit
def _paint(p, uv, triangles, alpha, image):
    h, w = image.shape
    for t in triangles:
        a, b, c = p[t[0]], p[t[1]], p[t[2]]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-9:
            continue
        x0 = max(0, int(np.floor(min(a[0], b[0], c[0]))))
        x1 = min(w - 1, int(np.ceil(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.floor(min(a[1], b[1], c[1]))))
        y1 = min(h - 1, int(np.ceil(max(a[1], b[1], c[1]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5, y + 0.5
                u = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area
                v = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area
                q = 1 - u - v
                if u < 0 or v < 0 or q < 0:
                    continue
                s = u * uv[t[0], 0] + v * uv[t[1], 0] + q * uv[t[2], 0]
                r = u * uv[t[0], 1] + v * uv[t[1], 1] + q * uv[t[2], 1]
                i = min(alpha.shape[0] - 1, max(0, int(r)))
                j = min(alpha.shape[1] - 1, max(0, int(s)))
                image[y, x] += (1 - image[y, x]) * alpha[i, j] / 255


def write_glb(path, cards, color=(0.12, 0.07, 0.05)):
    """Cards in meters, right, up and front, with both atlas images embedded."""
    import cv2

    flip = np.array([1.0, -1.0, -1.0])
    v = (cards.vertices.reshape(-1, 3) * flip * 0.001).astype("<f4")
    n = (cards.normals.reshape(-1, 3) * flip).astype("<f4")
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    images = []
    base = np.empty(cards.shape.shape, "u1")
    base[..., :3] = 255
    base[..., 3] = cards.shape[..., 0]
    for image in (base, cards.shape, cards.detail):
        images.append(cv2.imencode(".png", image[..., [2, 1, 0, 3]])[1].tobytes())
    blocks = [
        v.tobytes(),
        n.tobytes(),
        cards.uv.reshape(-1, 2).astype("<f4").tobytes(),
        cards.triangles().astype("<u4").tobytes(),
        *images,
    ]
    views, binary = [], b""
    for k, block in enumerate(blocks):
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(block)})
        if k < 4:
            views[-1]["target"] = 34963 if k == 3 else 34962
        binary += block + bytes(-len(block) % 4)

    def accessor(view, kind, count, component=5126, **extra):
        return {
            "bufferView": view,
            "componentType": component,
            "type": kind,
            "count": count,
            **extra,
        }

    doc = {
        "asset": {"version": "2.0", "generator": "curvilinear-groom"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "HairCards"}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [
            {
                "name": "Hair cards",
                "doubleSided": True,
                "alphaMode": "MASK",
                "alphaCutoff": 0.33,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*map(float, color), 1.0],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.42,
                },
                "extras": {
                    "shape": {
                        "image": 1,
                        "channels": "opacity, direction u, direction v, depth",
                    },
                    "detail": {
                        "image": 2,
                        "channels": "root to tip, strand id, visibility, thickness",
                    },
                },
            }
        ],
        "textures": [{"source": 0}],
        "images": [
            {"bufferView": 4 + k, "mimeType": "image/png", "name": name}
            for k, name in enumerate(("color", "shape", "detail"))
        ],
        "accessors": [
            accessor(0, "VEC3", len(v), min=v.min(0).tolist(), max=v.max(0).tolist()),
            accessor(1, "VEC3", len(n)),
            accessor(2, "VEC2", len(v)),
            accessor(3, "SCALAR", 3 * len(cards.triangles()), 5125),
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with Path(path).open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
