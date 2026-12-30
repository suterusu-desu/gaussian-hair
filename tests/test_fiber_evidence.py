"""Synthetic pinhole cameras, an occluding plate, curls and stray splats."""

import json

import numpy as np
import pytest
from PIL import Image

from gaussian_hair_groom.__main__ import main
from gaussian_hair_groom.config import scalp_masks
from gaussian_hair_groom.fiber_evidence import (
    HairSupport,
    HostDepth,
    interpretation_planes,
    ordered_votes,
    ownership,
    rooted_support,
)
from gaussian_hair_groom.fiber_sensor import exposure, line_signal, still_hair
from gaussian_hair_groom.flow import fuse_planes
from gaussian_hair_groom.hair_stills import select_stills
from gaussian_hair_groom.pipeline import Pipeline
from gaussian_hair_groom.strand_clearance import Probe


def fixture_camera():
    w = np.eye(4)
    w[2, 3] = 120
    k = np.array([[120, 0, 64], [0, 120, 48], [0, 0, 1]], float)
    return w, k


def record(tags, name="test", **kwargs):
    w, k = fixture_camera()
    return {
        "id": name,
        "image": f"{name}.png",
        "resolution": [128, 96],
        "tags": tags,
        "W": w.tolist(),
        "K": k.tolist(),
        **kwargs,
    }


def test_still_contract_ignores_bald_and_nonhair_sensors(tmp_path):
    rows = [
        record(["clean", "left"]),
        record(["macro", "eyes"]),
        record(["macro", "nape"], "neck"),
    ]
    rows += [record(["haired", "hold"], "hold"), record(["haired", "top"], "crown")]
    selected = select_stills(rows, tmp_path)
    assert [s.id for s in selected] == ["neck", "crown"]
    assert selected[0].image == tmp_path / "neck.png"
    with pytest.raises(ValueError, match="reserved"):
        select_stills(rows, tmp_path, reserved=[tmp_path / "neck.png"])
    with pytest.raises(ValueError, match="reserved"):
        select_stills(
            rows + [record(["holdout"], "unused") | {"image": "./neck.png"}], tmp_path
        )
    for bad in [
        {"weight": -1},
        {"weight": True},
        {"weight": np.nan},
        {"W": np.diag([-1, 1, 1, 1])},
        {"K": np.zeros((3, 3))},
        {"resolution": [0, 97]},
        {"image": ""},
        {"tags": ["haired", "hair-matte"]},
    ]:
        with pytest.raises(ValueError):
            select_stills([rows[-1] | bad], tmp_path)
    Image.new("RGB", (96, 128)).save(tmp_path / "neck.png")
    with pytest.raises(ValueError, match="disagree"):
        selected[0].read()


def test_native_line_response_has_no_step_edge_or_tile_boundary():
    col = np.arange(4096)[None, :]
    alpha = np.ones((39, len(col[0])), "f4")
    stripe = (alpha * (24 + 29 * (col % 4 > 1))).astype("u1")
    rgb = np.repeat(stripe[:, :, None], 3, 2)
    axis, weight, ridge = line_signal(rgb, alpha)
    assert np.mean(axis[..., 0]) < -0.95
    assert np.mean(weight) > 0.85 and ridge.mean() > 0.4
    # Four single-pixel phases have identical mean luminance. Reducing the
    # image before extracting the lines would give no axis at all.
    native, stride = exposure(rgb, alpha, 204, tile=124)
    assert stride == 4 and native[..., 2].mean() < -0.85
    whole = exposure(rgb, alpha, 204, tile=4096)[0]
    np.testing.assert_allclose(native, whole, atol=2e-5)
    step = rgb[:, :80].copy()
    step[:, :40] = 30
    step[:, 40:] = 220
    assert not line_signal(step, alpha[:, :80])[1].any()


def test_subject_matte_is_not_a_foreground_hair_label():
    rgb = np.full((10, 10, 3), [172, 111, 99], "u1")
    rgb[3:5] = 27
    mask = np.full((10, 10), 255, "u1")
    mask[:, :2] = 0
    hair = still_hair(rgb, mask, {"haired"}, "dark", None)
    assert hair[3, 3] == 1 and hair[0, 3] == 0 and hair[4, 0] == 0
    assert still_hair(rgb, mask, {"hair-matte"}, "dark", None)[0, 3] == 1


def test_rod_matte_removes_unrelated_dark_skin_and_keeps_wisps_and_curls():
    w, k = fixture_camera()
    field = dict(
        x=np.array([[0, 0, -3], [28, 0, 3]], dtype=float),
        cov=np.tile(np.eye(3), (2, 1, 1)),
        opacity=np.full(2, 0.6),
    )
    support = HairSupport(field, np.array([False, True]))
    depth = np.full((96, 128), 120.0)
    face = np.zeros_like(depth, int)
    face[:12] = 1
    face[:, :10] = -1
    matte = np.ones_like(depth, dtype="f4")
    hair = support(w, k, depth, face, matte)
    assert matte.min() == 1 and hair[48, 64] == 1
    assert np.all(hair[:12] == 1) and np.all(hair[:, :10] == 1)
    assert hair[48, 92] == 0 and hair[48, 36] == 0
    candidates = np.zeros_like(matte)
    candidates[48, 63:68] = 0.2
    candidates[48, 63] = 0.9
    candidates[51, 64] = 0.3
    kept = support(w, k, depth, face, candidates)
    assert kept[48, 67] == np.float32(0.2) and kept[51, 64] == 0
    growth, brows = np.array([False, True]), np.array([True, False])
    uncertain = HairSupport(field, growth, brows)
    assert uncertain(w, k, depth, face, matte)[48, 64] == 0
    lock = {key: np.repeat(value, 8, axis=0) for key, value in field.items()}
    dense = HairSupport(lock, growth, brows)
    assert dense(w, k, depth, face, matte)[48, 64] == 1


def test_stdio_jobs_bound_every_still_and_matte_to_the_job(tmp_path):
    from gaussian_hair_groom.mcp_server import manifest

    folder = tmp_path / "one"
    folder.mkdir()
    np.savez(folder / "mesh.npz", **plate())
    Image.new("L", (128, 96)).save(folder / "view.png")
    for key in ("image", "matte"):
        still = record(["haired"], "view") | {key: "../elsewhere.png"}
        path = folder / "capture.json"
        path.write_text(json.dumps({"mesh": "mesh.npz", "hair_stills": [still]}))
        with pytest.raises(ValueError, match="local asset"):
            manifest(tmp_path, "one")


def test_ordered_opacity_counts_actual_front_and_excludes_behind_mesh():
    # One native pixel on the optical axis. Independently computable alpha.
    p = np.array([[0, 0, z] for z in [8, 6, 13]], float)
    k = np.array([[10.0, 0, 0.5], [0, 10, 0.5], [0, 0, 1]])
    splats = dict(x=p, cov=np.tile(np.eye(3), (3, 1, 1)), opacity=np.full(3, 0.85))
    inputs = np.ones((1, 1, 5), "f4")
    votes = ordered_votes(
        splats, np.eye(4), k, inputs, np.full((1, 1), 10.0), np.ones((1, 1))
    )
    peak = 0.85 / (1 + 0.3 * (p[:, 2] / 10) ** 2)
    np.testing.assert_allclose(
        votes[:, 0], [(1 - peak[1]) * peak[0], peak[1], 0], rtol=1e-5
    )
    np.testing.assert_allclose(votes[:, 0], votes[:, 3])
    assert not votes[:, 2].any()


def test_brow_occlusion_is_view_dependent():
    w, k = fixture_camera()
    mesh = plate() | {"group_names": ["brows"], "groups": [np.array([1, 0, 0, 0])]}
    scene = HostDepth(mesh)
    z, ear, uncertain = scene(w, k, (96, 128), with_brows=True)
    assert not ear.any()
    assert uncertain[26, 40] and not uncertain[70, 88]
    np.testing.assert_allclose([z[26, 40], z[70, 88]], 120, atol=1e-4)
    w[0, 3] += 62
    _, _, shifted = scene(w, k, (96, 128), with_brows=True)
    assert not shifted[26, 40]


def test_long_pale_splat_over_pinna_cannot_hide_behind_hair_center():
    k = np.array([[10.0, 0, 8.5], [0, 10, 8.5], [0, 0, 1]])
    splats = dict(
        x=np.array([[0.0, 0, 10], [0, 0, 10]]),
        cov=np.array([np.diag([16, 0.04, 0.1]), np.diag([0.04, 16, 0.1])]),
        opacity=np.full(2, 0.9),
    )
    ears = np.zeros((17, 17))
    ears[:, :5] = 1
    votes = ordered_votes(
        splats, np.eye(4), k, np.ones((17, 17, 5)), np.full((17, 17), 50.0), ears
    )
    assert votes[0, 3] > 0.1 and votes[1, 3] == 0
    values = np.column_stack((votes[:, :4], np.full(2, 3), votes[:, 4]))
    keep, stats = ownership(
        {"rgb": np.array([[0.8] * 3, [0.15] * 3])},
        values,
        np.zeros(2, bool),
        np.full(2, 2.0),
        np.full(3, 0.8),
        dark=True,
    )
    assert keep.tolist() == [False, True]
    assert stats["pale_ear_rejected"] == 1
    # A genuinely pale strand has an independently supplied hair matte.
    assert ownership(
        {"rgb": np.full((2, 3), 0.8)},
        values,
        np.zeros(2, bool),
        np.full(2, 2.0),
        np.full(3, 0.8),
        dark=False,
    )[0].all()


def test_confirmed_background_evidence_needs_multiple_views():
    x = np.array([[0.0, 0, 0], [0, 1, 0]])
    data = dict(
        rgb=np.full((2, 3), 0.1),
        x=x,
        fringe_fraction=np.full(2, 0.83),
        fringe_views=np.arange(1, 3),
    )
    scores = np.tile([1, 0.53, 0.30, 0, 3, 0.15], (2, 1))
    keep, _ = ownership(
        data, scores, np.ones(2, bool), np.ones(2), np.full(3, 0.8), dark=True
    )
    assert keep.tolist() == [True, False]
    scores[:, 1:3] = [0.85, 0.05]
    keep, _ = ownership(
        data, scores, np.ones(2, bool), np.ones(2), np.full(3, 0.8), dark=True
    )
    assert keep.all()


def test_plane_intersection_handles_skew_and_conflicting_macro():
    point = np.array([[4.0, 2, 19]])
    tangent = np.array([0.4, 0.2, -0.3])
    k = np.array([[350, 7, 102], [0, 191, 95], [0, 0, 1]], float)
    planes = []
    for offset in [-8, 8]:
        w = np.eye(4)
        w[0, 3] = offset
        xyz = point + w[:3, 3] + np.stack([tangent * -1, tangent])
        q = xyz @ k.T
        dx, dy = np.diff(q[:, :2] / q[:, 2:], axis=0)[0]
        angle = 2 * np.arctan2(dy, dx)
        plane = interpretation_planes(
            point, w, k, np.array([[np.cos(angle), np.sin(angle), 1]])
        )
        planes.append(plane)
        matrix = np.empty((3, 3))
        j, l = np.triu_indices(3)
        matrix[j, l] = matrix[l, j] = plane
        np.testing.assert_allclose(matrix @ tangent, 0, atol=1e-7)
    prior = np.array([[0.0, 0, 0, 0.5, 0, 0.5]])
    opposed = np.array([[5.0, 0, 0, 0, 0, 0]])
    np.testing.assert_allclose(fuse_planes(prior, prior, opposed), prior)
    gained = fuse_planes(planes[0], planes[0], planes[1])
    matrix[j, l] = matrix[l, j] = gained
    val, vec = np.linalg.eigh(matrix)
    assert val[1] > 0.001
    assert abs(vec[:, 0] @ tangent) == pytest.approx(np.linalg.norm(tangent))


def test_ear_relative_envelope_scales_with_head_and_excludes_tissue():
    v = np.array(
        [
            [-70, 0, 0],
            [70, 0, 0],
            [-70, 44, 2],
            [70, 44, 2],
            [0, -80, 10],
            [-30, -69, 25],
            [30, -70, 26],
            [0, 12, -80],
            [0, 121, 42],
            [61, 14, -27],
            [0, 57, 64],
        ],
        float,
    )
    mesh = {
        "vertices": v,
        "triangles": np.array([[4, 5, 6]]),
        "group_names": ["ears", "skin_exterior"],
        "groups": [np.arange(len(v)) < 4, np.ones(len(v))],
    }
    valid = scalp_masks(mesh)["scalp"]
    assert np.flatnonzero(valid).tolist() == [4, 5, 6, 9, 10]
    shifted = mesh | {"vertices": v * 0.38 + [14, -18, 3]}
    np.testing.assert_array_equal(scalp_masks(shifted)["scalp"], valid)
    with pytest.raises(ValueError, match="both ears"):
        scalp_masks(mesh | {"groups": [np.arange(len(v)) < 2, np.ones(len(v))]})


def plate():
    return {
        "vertices": np.array(
            [[-63, -47, 0], [63, -47, 0], [-63, 47, 0], [63, 47, 0]], float
        ),
        "triangles": np.array([[0, 2, 1], [1, 2, 3]]),
        "scalp_faces": np.array([True, False]),
        "exclude_faces": np.array([False, True]),
    }


def test_connected_ends_can_pass_over_skin_without_seeding_a_second_layer():
    points = np.array(
        [[0, 0, -1], [2, 0, -2], [3, 0, -1.5], [35, 22, -8], [3, 0, -0.08]]
    )
    face = np.array([0, 1, 1, 1, 1])
    keep = rooted_support(
        plate(), points, face, -points[:, 2], np.ones(len(points), bool)
    )
    assert keep.tolist() == [True, True, True, False, False]


def test_rods_bundle_separates_before_flow_and_volume(tmp_path):
    from gaussian_capture import write_bundle

    v = np.arange(-26, 27, 3)
    x, y = np.meshgrid(v, v)
    centers = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -2.0)))
    centers = np.vstack((centers, [[-4, 3, 9], [42, 7, -2]]))
    n = len(centers)
    cloud = dict(
        x=centers.astype("f4"),
        q=np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
        s=np.full((n, 3), 0.8, "f4"),
        o=np.full(n, 0.72, "f4"),
        c=np.full((n, 3), 0.065, "f4"),
    )
    cloud["c"][-1] = 0.8
    w, k = fixture_camera()
    cameras = np.tile(w, (9, 1, 1))
    cameras[:, 0, 3] = np.arange(-4, 5) * 0.1
    bundle = write_bundle(
        tmp_path / "bundle",
        W=cameras,
        K=np.tile(k, (9, 1, 1)),
        resolution=(128, 96),
        splats=cloud,
        splits={"train": list(range(8)), "val": [8]},
    )
    rgb = np.full((96, 128, 3), 204, "u1")
    rgb[12:84, 28:100] = (35 + 20 * np.cos(np.arange(72) * 1.1)).astype("u1")[
        None, :, None
    ]
    frames = np.tile(rgb, (9, 1, 1, 1))
    frames[8] = 253
    np.save(tmp_path / "frames.npy", frames)
    np.savez(tmp_path / "mesh.npz", **plate())
    for name in ("hair", "skin"):
        Image.fromarray(rgb).save(bundle / f"{name}.png")
    source = bundle / "manifest.json"
    meta = json.loads(source.read_text())
    meta["stills"] = [
        record(["macro", "hairline"], "hair"),
        record(["clean", "left"], "skin"),
    ]
    source.write_text(json.dumps(meta))
    main(
        [
            "from-bundle",
            str(bundle),
            "--mesh",
            str(tmp_path / "mesh.npz"),
            "--frames",
            str(tmp_path / "frames.npy"),
            "--out",
            str(tmp_path / "job"),
            "--rods",
        ]
    )
    job = Pipeline(tmp_path / "job" / "capture.json")
    assert job.meta["separate_hair"] and [s.id for s in job.capture.stills] == ["hair"]
    assert job.train == list(range(8)) and job.hold == [8]
    job._probe = lambda: Probe(tmp_path, native=False)
    job.flow()
    job.volume()
    field = job.field()
    assert len(job.field(raw=True)["x"]) == n
    assert field["raw_index"].max() < n - 2
    assert len(field["x"]) > 240 and np.any(field["still_planes"])
    assert job.measured()["index"].max() < len(field["x"])
    report = json.loads((job.root / "flow.json").read_text())
    assert report["separation"]["stills"]["hair"] > 0
    assert report["separation"]["cameras"] == job.train
    job.tag = "different"
    with pytest.raises(ValueError, match="repeat"):
        job.field()
