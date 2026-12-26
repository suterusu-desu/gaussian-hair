"""Files written for engines must read back to the same hair."""

import struct

import numpy as np
import pytest

from gaussian_hair_groom import alembic_curves as abc
from gaussian_hair_groom import strand_cards
from gaussian_hair_groom.game_export import (
    bind,
    packed_rods,
    quantize,
    read_pack,
    representatives,
    rest_curvature,
    write_pack,
)
from gaussian_hair_groom.rest_shape import rest_shape
from gaussian_hair_groom.rod_motion import Simulation
from gaussian_hair_groom.shadow_field import (
    bake,
    forward_attenuation,
    read_dds,
    write_dds,
)


def panel(count=600, stations=40, seed=6):
    """Four locks hanging in front of a head centered at the origin."""
    rng = np.random.default_rng(seed)
    lock = np.arange(count) % 4
    s = np.tile(np.linspace(0, 1, stations), (count, 1))
    x = (lock * 22 - 33 + rng.normal(0, 3.5, count))[:, None]
    p = np.stack(
        (
            x + 2 * np.sin(5 * s + lock[:, None]),
            -60 + 120 * s,
            -95 + rng.normal(0, 0.8, count)[:, None] + 4 * np.sin(3 * s),
        ),
        -1,
    )
    return {
        "points": p.astype("f4"),
        "radii": np.full((count, stations), 0.04, "f4"),
        "macro": lock,
    }


def test_alembic_round_trip_keeps_curves_and_attributes(tmp_path):
    g = panel(12, 9)
    p = abc.to_scene(g["points"])
    counts = np.full(12, 9)
    counts[0] = 4
    p = np.concatenate((p[0, :4], p[1:].reshape(-1, 3)))
    curl = np.random.default_rng(1).normal(size=p.shape).astype("f4")
    node = abc.curves(
        "strands",
        p,
        counts,
        np.linspace(0.01, 0.02, len(p)),
        uv=np.zeros((12, 2)),
        attributes=[
            ("groom_rest_curvature", curl, "vtx"),
            ("groom_group_id", np.arange(12, dtype="i4"), "uni"),
            ("groom_group_name", ["lock"], "con"),
        ],
    )
    path = abc.write_archive(
        tmp_path / "a.abc", [node, abc.curves("g", p[:4], [4], np.ones(4))]
    )
    found = abc.read_archive(path)
    a = found["/strands"]
    np.testing.assert_array_equal(a[".geom/P"], p)
    np.testing.assert_array_equal(a[".geom/nVertices"], counts)
    np.testing.assert_array_equal(a[".geom/curveBasisAndType"], [[1, 0, 0, 0]])
    np.testing.assert_array_equal(a[".geom/.arbGeomParams/groom_rest_curvature"], curl)
    assert a[".geom/.arbGeomParams/groom_group_name"] == ["lock"]
    np.testing.assert_allclose(a[".geom/.selfBnds"][0, :3], p.min(0))
    assert len(found["/g"][".geom/P"]) == 4


def test_alembic_rejects_mismatched_input(tmp_path):
    with pytest.raises(ValueError, match="positive widths"):
        abc.curves("a", np.zeros((4, 3)), [4], np.zeros(4))
    with pytest.raises(ValueError, match="scope"):
        abc.curves(
            "a",
            np.zeros((4, 3)),
            [4],
            np.ones(4),
            attributes=[("groom_id", np.zeros(2, "i4"), "uni")],
        )
    broken = tmp_path / "b.abc"
    broken.write_bytes(b"Ogawa\x00\x00\x01" + bytes(8))
    with pytest.raises(ValueError, match="complete"):
        abc.read_archive(broken)


def test_binary_package_holds_the_groom_under_gravity(tmp_path):
    g = panel(24, 30)
    p, r = g["points"].astype(float), g["radii"].astype(float)
    rods = rest_shape(p, r, fibers=12)
    arrays = {
        "rod_points": rods.x,
        "rod_frames": rods.q,
        "rod_rest_length": rods.length,
        "rod_rest_bend": rods.bend,
        "rod_stretch_compliance": rods.stretch,
        "rod_bend_compliance": rods.flex,
        "rod_mass": rods.mass,
    }
    write_pack(
        tmp_path / "g.cgb", {k: v.astype("f4") for k, v in arrays.items()}, {"a": 1}
    )
    found, info = read_pack(tmp_path / "g.cgb")
    assert info == {"a": 1}
    held = Simulation(packed_rods(found))
    held.rest(0.5)
    assert np.linalg.norm(held.x - p, axis=2).mean() < 0.1
    points, low, scale = quantize(p)
    assert abs(points * scale + low - p).max() <= scale


def test_rest_curvature_matches_a_circle_without_weight():
    angle = np.linspace(0, 2, 60)
    p = np.stack((20 * np.sin(angle), 0 * angle, 20 - 20 * np.cos(angle)), -1)[None]
    from gaussian_hair_groom.rest_shape import rest_shape as solve

    rods = solve(p, np.full((1, 60), 0.04), gravity=(0, 0, 0))
    bend = rods.darboux()[0]
    np.testing.assert_allclose(np.linalg.norm(bend[:, :2], axis=1), 1 / 20, rtol=2e-3)
    assert abs(bend[:, 2]).max() < 1e-9
    assert rest_curvature(p, np.full((1, 60), 0.04), np.ones(1)).shape == p.shape


def test_every_strand_follows_nearby_rods():
    g = panel(200, 24)
    p = g["points"].astype(float)
    rods = p[representatives(p, g["macro"])]
    ids, weight = bind(p, rods, g["macro"])
    np.testing.assert_allclose(weight.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(ids[:, 0], g["macro"])
    assert (weight[:, 0] > 0.4).mean() > 0.9


def test_shadow_volume_counts_fibers_towards_the_light(tmp_path):
    # A slab of parallel hair, 10 mm thick, seen across and along its strands.
    rng = np.random.default_rng(2)
    n, r = 9000, 0.04
    root = np.column_stack(
        (rng.uniform(-30, 30, n), np.full(n, -30.0), rng.uniform(-5, 5, n))
    )
    p = root[:, None] + np.linspace(0, 60, 25)[None, :, None] * [0, 1.0, 0]
    field = bake(p, np.full(p.shape[:2], r), resolution=48)
    middle = np.zeros((1, 3))
    expected = n * 2 * r / 60 / 2
    across = field.values[24, 24, 24]
    # First-order harmonics average over the sphere, so test the mean count.
    assert across[0] > 0.8 * expected
    edge = field.count(np.array([[0, 0, -4.5]]), np.array([0, 0, -1.0]))
    deep = field.count(np.array([[0, 0, -4.5]]), np.array([0, 0, 1.0]))
    assert edge[0] < 0.35 * deep[0]
    visible = field.sample(np.array([[0, 0, -4.5]]))[0]
    assert field.sample(middle)[0, 4] < visible[4] < 1
    assert visible[7] < 0
    write_dds(tmp_path / "v.dds", field.values[..., :4])
    np.testing.assert_allclose(
        read_dds(tmp_path / "v.dds"), field.values[..., :4], rtol=2e-3, atol=1e-4
    )
    with pytest.raises(ValueError, match="four channels"):
        write_dds(tmp_path / "w.dds", field.values)


def test_darker_fibers_pass_less_light():
    clear, brown = forward_attenuation(np.array([[0.0] * 3, [0.4, 0.7, 1.4]]))
    assert clear[0] == pytest.approx((1 - 0.046) ** 2)
    assert brown[0] > brown[1] > brown[2] > 0


def test_cards_reproduce_the_silhouette_and_stay_in_their_tiles(tmp_path):
    g = panel()
    cards = strand_cards.build(g, np.zeros(3), cards=16, atlas=512, tile=(128, 64))
    assert cards.vertices.shape == (16, 14, 3, 3)
    assert len(np.unique(cards.owner)) == 16
    # No card mixes two ribbons.
    for k in range(16):
        assert len(np.unique(g["macro"][cards.owner == k])) == 1
    tile = np.floor(cards.uv * [512 / 64, 512 / 128])
    assert (tile == tile[:, :1, :1]).all()
    W, K = np.eye(4), np.array([[500.0, 0, 128], [0, 500, 128], [0, 0, 1]])
    W[2, 3] = 700
    image = strand_cards.silhouette(cards, W, K, (256, 256))
    # Physical coverage of the strands themselves, from their projected area.
    import cv2

    from gaussian_hair_groom.rod_geometry import respace

    q = respace(g["points"], 400).reshape(-1, 3) + [0, 0, 700]
    uv = q[:, :2] / q[:, 2:] * 500 + 128
    step = np.linalg.norm(np.diff(uv.reshape(600, 400, 2), axis=1), axis=2).mean()
    width = 2 * 0.04 * 500 / q[:, 2].mean()
    count = np.histogram2d(uv[:, 1], uv[:, 0], 256, [[0, 256]] * 2)[0]
    truth = 1 - np.exp(-cv2.GaussianBlur(count * step * width, (0, 0), 1.0))
    assert image.sum() == pytest.approx(truth.sum(), rel=0.12)
    a, b = (
        cv2.GaussianBlur(np.float64(i), (0, 0), 2.0).ravel() for i in (image, truth)
    )
    assert np.corrcoef(a, b)[0, 1] > 0.95
    path = tmp_path / "c.glb"
    strand_cards.write_glb(path, cards)
    raw = path.read_bytes()
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    assert len(mesh.faces) == 16 * 13 * 2 * 2


def test_cards_need_room_in_the_atlas():
    with pytest.raises(ValueError, match="tiles"):
        strand_cards.build(panel(80), np.zeros(3), cards=99, atlas=512, tile=(128, 64))


def test_root_dense_respace_prevents_convex_scalp_chord_cut():
    from gaussian_hair_groom.rod_geometry import respace, root_dense_fractions

    # A 400 mm strand rooted on an 85 mm convex skull dome, laying closely over
    # the scalp (0.20 mm clearance) before sweeping tangentially around the dome.
    radius = 85.0
    s = np.linspace(0.0, 400.0, 192)
    theta = s / radius
    lift = 0.20 * (1.0 - np.exp(-s / 2.2)) + 2.5 * np.clip((s - 18.0) / 100.0, 0.0, 1.0)
    r = radius + lift
    curve = np.stack(
        (r * np.sin(theta), -r * np.cos(theta), np.zeros_like(s)), axis=-1
    )[None]

    # High-resolution groom clears the skull everywhere (including segment midpoints).
    mid_fine = 0.5 * (curve[:, 0] + curve[:, 1])
    assert np.linalg.norm(mid_fine, axis=-1).min() > radius

    # Uniform 40-station resampling creates an ~10 mm chord that dips inside the skull.
    q_uni = respace(curve, 40)
    mid_uni = 0.5 * (q_uni[:, 0] + q_uni[:, 1])
    assert np.linalg.norm(mid_uni, axis=-1).min() < radius

    # Root-dense 40-station resampling preserves the root arch and keeps zero chord-cuts.
    frac = root_dense_fractions(40)
    q_dense = respace(curve, 40, fractions=frac)
    for alpha in (0.25, 0.5, 0.75):
        pt = (1.0 - alpha) * q_dense[:, 0] + alpha * q_dense[:, 1]
        assert np.linalg.norm(pt, axis=-1).min() > radius

    # Rods on the same root-dense schedule hold equilibrium under gravity cleanly.
    rods = rest_shape(q_dense, np.full((1, 40), 0.04), fibers=16.0)
    sim = Simulation(rods)
    sim.rest(0.5)
    assert np.linalg.norm(sim.x - rods.x, axis=2).max() < 0.05

