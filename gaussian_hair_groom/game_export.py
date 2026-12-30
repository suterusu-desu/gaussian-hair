"""Package a finished groom for real-time use.

One folder holds everything an engine needs: Alembic curves, a compact binary
with simulation rods that hang exactly as groomed, a shadow volume and cards
drawn from the strands. Every number is measured from the files as written.
"""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from . import alembic_curves, shadow_field, strand_cards
from .pack_clearance import Sweep, pack_strands, sample_radii, unpack_strands
from .rest_shape import Rods, rest_shape
from .rod_geometry import distances, respace, root_dense_fractions
from .rod_motion import Simulation, Wall, head_turn, settle_wisps

MAGIC = b"CGRM"


def write_pack(path, arrays, info):
    """Aligned little-endian arrays behind a JSON directory."""
    entries, blocks, at = [], [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        a = a.astype(a.dtype.newbyteorder("<"))
        entries.append(
            {"name": name, "dtype": a.dtype.name, "shape": list(a.shape), "offset": at}
        )
        blocks.append(a.tobytes())
        at += -(-len(blocks[-1]) // 64) * 64
    head = json.dumps({"info": info, "arrays": entries}, separators=(",", ":")).encode()
    start = -(-(16 + len(head)) // 64) * 64
    with Path(path).open("wb") as f:
        f.write(MAGIC + struct.pack("<IQ", 1, len(head)) + head)
        f.write(bytes(start - f.tell()))
        for entry, block in zip(entries, blocks, strict=True):
            f.write(bytes(start + entry["offset"] - f.tell()))
            f.write(block)


def read_pack(path):
    raw = Path(path).read_bytes()
    version, size = struct.unpack_from("<IQ", raw, 4)
    if raw[:4] != MAGIC or version != 1:
        raise ValueError("Not a groom package")
    head = json.loads(raw[16 : 16 + size])
    start = -(-(16 + size) // 64) * 64
    out = {}
    for e in head["arrays"]:
        count = int(np.prod(e["shape"]))
        a = np.frombuffer(
            raw, np.dtype(e["dtype"]).newbyteorder("<"), count, start + e["offset"]
        )
        out[e["name"]] = a.reshape(e["shape"])
    return out, head["info"]


def packed_rods(arrays):
    """Rods for the simulator from a package that was read back."""
    names = ("points", "frames", "rest_length", "rest_bend", "mass")
    x, q, length, bend, mass = (arrays["rod_" + n].astype(float) for n in names)
    stretch, flex = (
        arrays["rod_" + n + "_compliance"].astype(float) for n in ("stretch", "bend")
    )
    return Rods(x, q, length, bend, mass, stretch, flex, np.ones(len(x)))


def quantize(points):
    """Sixteen bits per axis over the bounds of the groom."""
    low, high = points.min((0, 1)).astype(float), points.max((0, 1)).astype(float)
    scale = (high - low).max() / 65535
    return ((points - low) / scale + 0.5).astype("u2"), low.tolist(), float(scale)


def representatives(points, owner):
    """The most typical strand of each cluster becomes its simulated rod."""
    q = respace(points, 9).reshape(len(points), -1)
    length = distances(points).sum(1)
    chosen = np.empty(owner.max() + 1, int)
    for k in range(len(chosen)):
        ids = np.flatnonzero(owner == k)
        far = np.linalg.norm(q[ids] - q[ids].mean(0), axis=1)
        short = (np.median(length[ids]) - length[ids]).clip(0)
        chosen[k] = ids[(far + 2 * short).argmin()]
    return chosen


def bind(points, rods, owner):
    """Three nearby rods and weights for every strand, its own cluster first."""
    from scipy.spatial import cKDTree

    n = len(rods)
    a = respace(points, 7).reshape(len(points), -1)
    b = respace(rods, 7).reshape(n, -1)
    k = min(4, n)
    gap, near = cKDTree(b).query(a, k=k, workers=-1)
    gap, near = gap.reshape(len(a), k), near.reshape(len(a), k)
    own = np.linalg.norm(a - b[owner], axis=1)
    gap = np.where(near == owner[:, None], np.inf, gap)
    order = np.argsort(gap, axis=1)[:, :2]
    pad = 3 - 1 - order.shape[1]
    ids = np.column_stack((owner, np.take_along_axis(near, order, 1)))
    gap = np.column_stack((own, np.take_along_axis(gap, order, 1)))
    if pad:
        ids = np.pad(ids, ((0, 0), (0, pad)))
        gap = np.pad(gap, ((0, 0), (0, pad)), constant_values=np.inf)
    weight = 1 / (gap / 7**0.5 + 0.8) ** 2
    weight[~np.isfinite(gap)] = 0
    ids[~np.isfinite(gap)] = 0
    return ids.astype("u2"), (weight / weight.sum(1, keepdims=True)).astype("f4")


def encode_weights(weights):
    """Preserve rigid translation exactly after byte quantization."""
    q = np.asarray(weights, float)
    share = q / q.sum(1, keepdims=True) * 255
    floor = np.floor(share)
    order = np.argsort(floor - share, axis=1, kind="stable")
    extra = np.arange(q.shape[1]) < (255 - floor.sum(1, keepdims=True))
    np.put_along_axis(floor, order, np.take_along_axis(floor, order, 1) + extra, 1)
    return floor.astype("u1")


def rest_curvature(points, radii, fibers, *, chunk=8192):
    """Stress-free curvature and torsion of every fiber, in 1/mm per point."""
    out = np.zeros(points.shape, "f4")
    for i in range(0, len(points), chunk):
        s = slice(i, i + chunk)
        rods = rest_shape(points[s], radii[s], fibers=fibers[s])
        out[s, 1:-1] = rods.darboux()
        out[s, 0], out[s, -1] = out[s, 1], out[s, -2]
    return out


def lift(points, wall, room):
    """Raise rods until every station has `room` mm of air per rod.

    A rod has far fewer stations than its strand. Straight pieces between them
    would cut through a curved head even where the strand itself is clear.
    """
    from scipy.ndimage import gaussian_filter1d

    x = points.copy()
    want = np.broadcast_to(np.asarray(room)[:, None], x.shape[:2]).copy()
    want[:, 0], want[:, 1] = -np.inf, 0.6 * want[:, 1]
    for _ in range(12):
        middle = 0.5 * (x[:, 1:] + x[:, :-1])
        between = (0.8 * want[:, 1:] - wall.gap(middle)).clip(0)
        between[:, 0] = 0
        short = (want - wall.gap(x)).clip(0)
        short[:, 1:] = np.maximum(short[:, 1:], between)
        short[:, :-1] = np.maximum(short[:, :-1], between)
        short[:, 0] = 0
        if short.max() < 1e-3:
            break
        soft = np.maximum(short, gaussian_filter1d(short, 1.2, axis=1))
        soft[:, 0] = 0
        x += soft[..., None] * wall.normal(x)
    return x


def shake(
    rods,
    wall,
    center,
    contact,
    *,
    degrees=50.0,
    seconds=0.35,
    rest=2.5,
    rate=480,
    clearance=None,
    batch_contact=False,
):
    """Turn the head sharply, stop, let it swing and check every sampled frame.

    `contact` marks strands that touch the mesh itself, not the grid. Returns
    the report and those marks.
    """
    sim = Simulation(rods, wall, rate=rate, clearance=clearance)
    swing, step = [], rate // 16
    touched = np.zeros(len(rods.x), bool)
    snapshots = []
    poses = head_turn(seconds, rate, degrees=degrees, center=center)
    peak = np.zeros(len(rods.x))
    hold = max(1, round(rest * rate / step))
    for k in range(0, len(poses) + hold * step, step):
        moving = poses[k : k + step]
        peak = np.maximum(
            peak, sim.run(moving) if len(moving) else sim.rest(step / rate)
        )
        x = sim.local()
        swing.append(float(np.linalg.norm(x - rods.x, axis=2)[:, -1].mean()))
        if batch_contact:
            snapshots.append(x)
        else:
            touched |= contact(x)
    if batch_contact:
        # One BVH build for the entire sampled test on high-resolution heads.
        hits = contact(np.concatenate(snapshots))
        touched |= hits.reshape(len(snapshots), len(rods.x)).any(0)
    return {
        "degrees": degrees,
        "seconds": seconds,
        "frames_checked": len(swing),
        "peak_tip_offset_mm": max(swing),
        "largest_frame_change_mm": float(abs(np.diff(swing)).max()),
        "peak_speed_m_s": float(np.percentile(peak, 99) / 1000),
        "final_offset_mm": float(np.linalg.norm(x - rods.x, axis=2).mean()),
        "strands_through_skin": int(touched.sum()),
    }, touched


def package(
    job,
    folder=None,
    *,
    mesh=None,
    cards=960,
    rod_stations=40,
    strand_stations=40,
    curve_stations=64,
    atlas=4096,
    resolution=64,
):
    """Write the real-time package next to a checked groom."""
    from .rods import hosts

    folder = Path(folder or job.root / "package")
    if folder.exists():
        raise FileExistsError("Preserve the existing package or remove it first")
    if mesh is None:
        job.check()
        _, scalp = job.surface()
        body = hosts(job, scalp)[2] if (job.root / "rods.json").exists() else None
        collision = scalp if body is None else body
        checkout = None
    else:
        # Both the native-radius checkout and every decoded sweep must
        # use the same in-memory render surface. The original capture
        # still owns all binding triangles and the growth policy.
        collision, checkout = job.check(mesh=mesh)
        body = scalp = collision
    with np.load(job.root / "groom.npz") as data:
        return _write_checked(
            job,
            folder,
            data,
            scalp,
            body,
            collision,
            checkout,
            cards,
            rod_stations,
            strand_stations,
            curve_stations,
            atlas,
            resolution,
        )


def _write_checked(
    job,
    folder,
    data,
    scalp,
    body,
    collision,
    checkout,
    cards,
    rod_stations,
    strand_stations,
    curve_stations,
    atlas,
    resolution,
):
    """Keep the source archive open only for the duration of a verified export."""
    from .strand_fit import Solid

    n = len(data["host"])
    p = data["points"].reshape(n, -1, 3).astype(float)
    r = data["radii"].reshape(n, -1).astype(float)
    macro = data["macro"] if "macro" in data else data["parent"]
    if np.unique(macro).size > cards:
        macro = np.zeros(n, int)
    center = (scalp.v[scalp.t[scalp.eligible]].reshape(-1, 3)).mean(0)
    center = 0.5 * (center + scalp.v.mean(0))
    stage = folder.with_name(folder.name + ".partial")
    stage.mkdir(exist_ok=True)

    field = shadow_field.bake(p[:, ::2], r[:, ::2], resolution=resolution)
    shadow_field.write_dds(stage / "shadow-count.dds", field.values[..., :4])
    shadow_field.write_dds(
        stage / "shadow-visibility.dds", field.values[..., [5, 6, 7, 4]]
    )

    strips = strand_cards.build(
        {"points": p[:, ::2], "radii": r[:, ::2], "macro": macro},
        center,
        field,
        cards=cards,
        atlas=atlas,
    )
    pigment = (
        np.median(data["colors"], axis=0) if "colors" in data else (0.1, 0.06, 0.04)
    )
    strand_cards.write_glb(stage / "cards.glb", strips, pigment)

    chosen = representatives(p, strips.owner)
    rod_frac = root_dense_fractions(rod_stations)
    guides = respace(p[chosen], rod_stations, fractions=rod_frac)
    thick = sample_radii(p[chosen], r[chosen], rod_frac).astype("f4")
    probe = job._probe()
    sweep = Sweep(job.mesh, probe, body=body)
    host = data["host"]
    rod_host = host[chosen]
    solid = Solid(collision.v, collision.t, probe, 1.0, 10.0, resolution=256)
    wall = Wall(solid.grid, np.asarray(solid.low, float), float(solid.step), 0.9)

    def contact(x, indices=None):
        if indices is None:
            indices = np.arange(len(guides))
        ids = np.tile(indices, len(x) // len(indices))
        bad, _ = sweep.failures(x, thick[ids], rod_host[ids])
        return bad.any(1)

    # Find the least clearance at which each rod stays outside the mesh, both
    # hanging still and swinging. Rods are independent, so retry only a few.
    groomed = guides
    clearance = np.full(len(guides), 0.35)
    for _ in range(8):
        guides = lift(groomed, wall, clearance)
        close = contact(guides)
        if not close.any():
            break
        clearance[close] += 0.25
    rods, _, loose = settle_wisps(guides, thick, wall)
    pending = np.arange(len(guides))
    for _ in range(6):
        trial = rest_shape(guides[pending], thick[pending], fibers=rods.fibers[pending])
        room = 1.5 * clearance[pending] + 0.4
        _, close = shake(
            trial,
            wall,
            center,
            lambda x: contact(x, pending),
            clearance=room,
            batch_contact=True,
        )
        pending = pending[close]
        if not len(pending):
            break
        clearance[pending] += 0.4
        guides[pending] = lift(groomed[pending], wall, clearance[pending])
    rods = rest_shape(guides, thick, fibers=rods.fibers)
    margin = 1.5 * clearance + 0.4

    bonded = np.percentile(rods.fibers, [5, 50, 95]).tolist()
    ids, weights = bind(p, guides, strips.owner)
    k = min(curve_stations, p.shape[1])
    curve_frac = root_dense_fractions(k)
    fine = respace(p, k, fractions=curve_frac)
    wide = sample_radii(p, r, curve_frac)
    fine, curve_correction = sweep.correct(
        fine,
        (0.2 * wide).astype("f4").astype(float) * 5,
        host,
        decode=lambda x, _: alembic_curves.to_scene(x) * [10.0, -10.0, -10.0],
    )
    curvature = rest_curvature(fine, wide, rods.fibers[strips.owner])

    root_uv = data["root_uv"] if "root_uv" in data else np.zeros((n, 2), "f4")
    group = np.asarray(macro, "i4")
    objects = [
        alembic_curves.curves(
            "strands",
            alembic_curves.to_scene(fine),
            np.full(n, k),
            0.2 * wide,
            uv=root_uv,
            attributes=[
                ("groom_id", np.arange(n, dtype="i4"), "uni"),
                ("groom_group_id", group, "uni"),
                ("groom_root_uv", root_uv.astype("f4"), "uni"),
                ("groom_closest_guides", ids.astype("i4"), "uni"),
                ("groom_guide_weights", weights, "uni"),
                ("groom_rest_curvature", (10 * curvature).reshape(-1, 3), "vtx"),
            ],
        ),
        alembic_curves.curves(
            "guides",
            alembic_curves.to_scene(guides),
            np.full(len(guides), rod_stations),
            0.2 * thick,
            attributes=[
                ("groom_guide", np.ones(1, "i2"), "con"),
                ("groom_id", np.arange(len(guides), dtype="i4"), "uni"),
                ("groom_group_id", group[chosen], "uni"),
                (
                    "groom_rest_curvature",
                    (10 * rest_curvature(guides, thick, rods.fibers)).reshape(-1, 3),
                    "vtx",
                ),
            ],
        ),
    ]
    alembic_curves.write_archive(stage / "groom.abc", objects)
    del objects, curvature
    saved = alembic_curves.read_archive(stage / "groom.abc")

    def verify_curves(entry, faces, stations):
        shape = (len(faces), stations)
        return sweep.verify(
            entry[".geom/P"].reshape(*shape, 3) * [10.0, -10.0, -10.0],
            entry[".geom/width"].reshape(shape).astype(float) * 5,
            faces,
        )

    abc_check = verify_curves(saved["/strands"], host, k)
    abc_guides = verify_curves(saved["/guides"], rod_host, rod_stations)
    del saved

    strand_frac = root_dense_fractions(strand_stations)
    q = respace(p, strand_stations, fractions=strand_frac)
    width = sample_radii(p, r, strand_frac)
    strands, grid, correction = pack_strands(sweep, q, width, host)
    back, _ = unpack_strands(strands, grid)
    loss = np.linalg.norm(respace(back, k, fractions=curve_frac) - fine, axis=2)
    del q, width, fine, wide
    root_mid = 0.5 * (back[:, 0] + back[:, 1])
    root_quarter = 0.75 * back[:, 0] + 0.25 * back[:, 1]
    root_chord_dips = int(
        ((wall.gap(root_mid) < 0) | (wall.gap(root_quarter) < 0)).sum()
    )
    optics = {}
    for name in ("eumelanin", "pheomelanin", "roughness"):
        if name in data:
            a = data[name].astype("f4")
            a = a[:, np.linspace(0, a.shape[1] - 1, 8).astype(int)]
            top = float(max(a.max(), 1e-6))
            optics[name] = (a / top * 255 + 0.5).astype("u1")
            optics[name + "_scale"] = np.float32([top / 255])
    arrays = {
        **strands,
        "strand_rods": ids,
        "strand_rod_weights": encode_weights(weights),
        "strand_group": group.astype("u2"),
        "strand_card": strips.owner.astype("u2"),
        "strand_face": data["host"].astype("u4"),
        "strand_barycentric": data["bary"].astype("f4"),
        "strand_root_uv": np.asarray(root_uv, "f4"),
        **optics,
        "rod_points": rods.x.astype("f4"),
        "rod_radius": thick,
        "rod_frames": rods.q.astype("f4"),
        "rod_rest_length": rods.length.astype("f4"),
        "rod_rest_bend": rods.bend.astype("f4"),
        "rod_stretch_compliance": rods.stretch.astype("f4"),
        "rod_bend_compliance": rods.flex.astype("f4"),
        "rod_mass": rods.mass.astype("f4"),
        "rod_clearance": margin.astype("f4"),
        "rod_face": data["host"][chosen].astype("u4"),
        "rod_barycentric": data["bary"][chosen].astype("f4"),
    }
    info = {
        "units": "mm, g, s. Right, down, back. Quaternions are w, x, y, z.",
        **grid,
        "gravity": [0, 9810, 0],
        "station_fractions": strand_frac.tolist(),
        "rod_station_fractions": rod_frac.tolist(),
        "manifest": job.tag,
    }
    if checkout is not None:
        info["registered_host"] = collision.provenance
    write_pack(stage / "groom.cgb", arrays, info)
    # Test the actual storage precision and the entire decoded shaft.
    reopened, header = read_pack(stage / "groom.cgb")
    if checkout is not None and header.get("registered_host") != collision.provenance:
        raise ValueError("Stored render host differs from the checked binding")
    strands_check = sweep.verify(
        *unpack_strands(reopened, header), reopened["strand_face"]
    )
    rods = packed_rods(reopened)
    thick = reopened["rod_radius"]
    rod_host = reopened["rod_face"]
    margin = reopened["rod_clearance"]
    rod_check = sweep.verify(rods.x, thick, rod_host)
    held = Simulation(rods, wall, clearance=margin)
    held.rest(1.0)
    drift = np.linalg.norm(held.x - rods.x, axis=2)
    motion, crossed = shake(
        rods, wall, center, contact, clearance=margin, batch_contact=True
    )
    if crossed.any():
        raise ValueError(
            f"Moving rods intersect host after packing: {int(crossed.sum())}"
        )

    absorption = None
    if "eumelanin" in data and "absorbers" in data:
        e, f = (np.median(data[c].astype("f4")) for c in ("eumelanin", "pheomelanin"))
        a = np.asarray(data["absorbers"], float).reshape(-1, 2, 3).mean(0)
        absorption = e * a[0] + f * a[1]
    volume = {
        "size": resolution,
        "origin_mm": field.origin.tolist(),
        "voxel_mm": field.step,
        "shadow-count": "R mean fibers crossed, GBA slope over light direction",
        "shadow-visibility": "RGB mean open direction, A ambient visibility",
        "forward_attenuation": None
        if absorption is None
        else shadow_field.forward_attenuation(absorption).tolist(),
    }
    report = {
        "manifest": job.tag,
        "strands": n,
        "rods": len(rods.x),
        "cards": len(strips.vertices),
        "card_triangles": len(strips.triangles()),
        "sag_mm": {
            "mean": float(drift.mean()),
            "p99": float(np.percentile(drift, 99)),
            "max": float(drift.max()),
        },
        "rod_lift_mm": float(np.linalg.norm(guides - groomed, axis=2).max(1).mean()),
        "unsettled_rods": len(loose),
        "wisp_fibers": bonded,
        "head_turn": motion,
        "clearance": {
            "alembic_strands": abc_check | curve_correction,
            "alembic_guides": abc_guides,
            "packed_strands": strands_check | correction,
            "packed_rods": rod_check,
        },
        "rod_clearance_mm": np.percentile(margin, [50, 95, 100]).tolist(),
        "strand_error_mm": {
            "p95": float(np.percentile(loss, 95)),
            "max": float(loss.max()),
            "quantization": correction["quantization"],
            "root_chord_dips": root_chord_dips,
        },
        "volume": volume,
        "files": {},
    }
    if checkout is not None:
        report["host_checkout"] = checkout
    for path in sorted(stage.iterdir()):
        if path.name != "package.json":
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            report["files"][path.name] = {
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
    if checkout is not None:
        collision.confirm()
    (stage / "package.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    stage.replace(folder)
    return report
