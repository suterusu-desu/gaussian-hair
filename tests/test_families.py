"""Physical family release on a planar host and calibrated synthetic views."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("embreex")
pytest.importorskip("numba")

from gaussian_hair_groom.fiber_families import (
    drape_family,
    families,
    family_index,
    hairpins,
    subset,
    transport_offset,
)
from gaussian_hair_groom.photo_polish import polish, tangent_planes
from gaussian_hair_groom.raycast import EmbreeScene, TriangleMesh
from gaussian_hair_groom.ribbons import choose_banks, launch, seam_support
from gaussian_hair_groom.strand_binding import unit


def fixture():
    v = np.array([[-25.0, 0, -25], [-25, 0, 25], [25, 0, -25]])
    t = np.array([[0, 1, 2]])
    host = SimpleNamespace(
        v=v,
        t=t,
        cell=np.array([0]),
        scene=EmbreeScene(),
        width=100.0,
        part=np.array([[-20.0, 0.0], [20.0, 0.0]]),
        center=np.array([0.0, 1.0, 0.0]),
        side=lambda p: p[..., 0],
        bad=lambda p, r, f: np.zeros(len(p), bool),
        normals=lambda i: np.tile([0.0, 1.0, 0.0], (len(i), 1)),
    )
    host.handle = TriangleMesh(host.scene, v.astype("f4"), t.astype("i4"))
    scalp = SimpleNamespace(
        uv=np.array([[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]]), udim=np.array([1001])
    )
    g = {
        "host": np.zeros(8, int),
        "parent": np.arange(8),
        "bary": np.tile([0.3, 0.3, 0.4], (8, 1)),
        "member": np.zeros(8, int),
        "radii": np.full((8, 20), 0.04),
        "support": np.linspace(0, 1, 8),
    }
    g["root_uv"] = g["bary"] @ scalp.uv[0]
    g["udim"] = scalp.udim[g["host"]]
    g["points"] = (g["bary"] @ v)[:, None] + np.arange(20)[None, :, None] * np.array(
        [-0.8, 0.5, 0.04]
    )
    return host, scalp, g


def test_parallel_transport_on_curl_and_pole():
    t = np.linspace(0, 3, 40)
    p = np.stack([np.cos(t), np.sin(t), t], axis=1)[None]
    axis = unit(np.gradient(p, axis=1))
    v = transport_offset(p, axis[:, 0])
    np.testing.assert_allclose(np.linalg.norm(v, axis=2), 1)
    np.testing.assert_allclose((v * axis).sum(2), 0, atol=1.0e-7)
    assert (v[:, 1:] * v[:, :-1]).sum(2).min() > 0.99


def test_release_bindings_density_and_spacing():
    h, s, g = fixture()
    d, report = families(h, s, g, 19)
    assert report["pairs"] == 5 and report["triples"] == 3
    assert len(d["points"]) == 19
    np.testing.assert_allclose(d["points"][:, 0], d["bary"] @ h.v, atol=2.0e-6)
    np.testing.assert_allclose(d["root_uv"], d["bary"] @ s.uv[0])
    offsets = d["points"] - g["points"][d["parent"]]
    lengths = np.linalg.norm(offsets[d["member"] != 0], axis=2)
    assert 0.24999 <= lengths.min() <= lengths.max() <= 0.55001
    assert np.all(d["udim"] == 1001)


def test_grouped_drape_survives_reordering():
    h, s, g = fixture()
    d, _ = families(h, s, g, 18)
    d = subset(d, np.arange(18)[::-1])
    rows, link = family_index(d)
    centers = subset(d, rows)
    before = d["points"].copy()
    motion = np.arange(8)[:, None] * np.linspace(0, 1, 20)
    centers["points"][:, :, 2] += motion
    drape_family(d, centers, rows, link)
    np.testing.assert_allclose(d["points"][:, :, 2] - before[:, :, 2], motion[link])
    d["member"][:] = 1
    with pytest.raises(ValueError):
        family_index(d)


def test_hairpins_use_segment_distance():
    p = np.array([[[0.0, 0, 0], [10, 0, 0], [10, 8, 0], [5, 8, 0], [5, 2, 0]]])
    assert hairpins(p)[0]
    p[0, -1, 1] += 0.01
    assert not hairpins(p)[0]


def test_bank_rejection_and_launch():
    h, _, g = fixture()
    g["points"][0, 4, 0] = 1
    g = choose_banks(h, g)
    assert len(g["host"]) == 7
    before = g["points"][:, 0].copy()
    launch(h, g)
    seam_support(h, g)
    q = g["points"]
    np.testing.assert_array_equal(q[:, 0], before)
    angles = np.degrees(np.arcsin(unit(q[:, 1] - q[:, 0])[:, 1]))
    assert np.all((angles >= 20) & (angles <= 28))
    assert q[:, :, 0].max() < 0


def view():
    mask = np.ones((64, 64), "f4")
    return {
        "K": np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1]], "f4"),
        "W": np.eye(4, dtype="f4"),
        "depth": mask * 100,
        "axis": np.dstack([mask, mask * 0]),
        "weight": mask,
    }


def test_perspective_normals_and_occluded_polish():
    h, _s, g = fixture()
    v = view()
    n = tangent_planes(v)
    assert n[32, 32, 1] > 0.99 and abs(n[32, 32, 0]) < 1.0e-6
    assert n[0, 32, 2] > 0 and n[-1, 32, 2] < 0
    x = np.linspace(-18, 18, 20)
    g["points"][:] = np.stack([x, np.sin(0.5 * x), x * 0 + 40.0], axis=1)
    p = g["points"].copy()
    polish(h, g, [dict(v, depth=v["depth"] * 0)])
    np.testing.assert_array_equal(p, g["points"])
    polish(h, g, [v])
    np.testing.assert_array_equal(p[:, :2], g["points"][:, :2])
    assert g["points"][:, 6:, 1].std() < p[:, 6:, 1].std()


def test_lining_moves_whole_families_or_rejects_every_member():
    from gaussian_hair_groom.ribbons import lining

    h, s, g = fixture()
    # Place the follicles inside the 6.5 mm reference-scale inner bank.
    h.width = 146.0
    g["points"][:, :, 2] += 6
    g["bary"][:] = [0.18, 0.42, 0.4]
    d, _ = families(h, s, g, 21)
    before = d["points"].copy()
    rows, link = family_index(d)
    h.bad = lambda p, r, f: np.ones(len(p), bool)
    assert lining(h, d)["accepted"] == 0
    np.testing.assert_array_equal(before, d["points"])
    h.bad = lambda p, r, f: np.zeros(len(p), bool)
    assert lining(h, d)["accepted"] > 0
    shift = d["points"] - before
    np.testing.assert_allclose(shift, shift[rows[link]], atol=3.0e-6)
    np.testing.assert_array_equal(before[:, 0], d["points"][:, 0])
