"""Known-truth controls for transport-adjacent reconstruction tools."""

import numpy as np
import pytest

from gaussian_hair_groom import drift_flow as drift
from gaussian_hair_groom import interior_flow as flow
from gaussian_hair_groom.eval_strands import evaluate
from gaussian_hair_groom.groom_qa import usability


def line(*x):
    return np.column_stack([x, np.zeros((len(x), 2))]).astype(float)


def test_per_sample_votes_and_asymmetric_macro():
    gt = [line(0, 1, 2, 3, 4)]
    pred = [line(0, 0.01, 0.02, 1, 2), line(2, 3, 4)]
    result = evaluate(pred, gt, 0.03, 0)
    assert result == {"precision": 1, "recall": 1, "f1": 1, "sc": 0.5, "reverse_sc": 1}
    assert evaluate(gt + gt, gt, 0, 0)["sc"] == 1


def test_omits_tips_and_checks_direction():
    a = [line(0, 1, 2)]
    b = [line(1, 0, -1)]
    assert evaluate(b, a, 0, 0)["f1"] == 1
    assert evaluate(b, a, 0, 0, bidirectional=False)["sc"] == 0
    assert evaluate([line(0, 1)], a, 0)["recall"] == 0.5
    with pytest.raises(ValueError):
        evaluate([line(0, 0)], a)


def test_usability():
    q = usability(
        [line(0, 1, 2, 0), line(0, 1, 2, 3)],
        hairpin_mm=0.1,
        penetrated=[False, True],
        root_gap_mm=[0, 2],
    )
    assert q["root_gap_mm"] == pytest.approx([1, 1.8])
    assert q["penetration_pct"] == 50 and q["hairpins"] == 1
    assert q["turns_120"] == q["turns_130"] == 1
    assert usability([line(0, 1, 2)])["penetration_pct"] is None


def test_body_gap_and_excluded_seating(tmp_path):
    from gaussian_hair_groom.groom_qa import body_usability
    from gaussian_hair_groom.strand_clearance import Probe

    v = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]])
    t = np.array([[0, 1, 2], [1, 3, 2]])
    p = np.tile(np.arange(3.0)[None, :, None], (2, 1, 3))
    p[0, :, :2] = 0.99
    p[1, :, :2] = 0.4
    p[1, :, 2] += 0.2
    r = np.full(p.shape[:2], 0.04)
    q = body_usability(
        p, r, np.zeros(2, int), v, t, Probe(tmp_path), scalp=t[:1], excluded=t[1:]
    )
    assert q["root_gap_mm"] == pytest.approx([0.1, 0.18])
    assert q["penetration_pct"] == 50.0


def test_signed_forest_obeys_ridge():
    x = line(0, 1, 2, 3)
    a = line(-1, 1, -1, 1)
    ref = line(1, 1, -1, -1)
    assert np.allclose(flow.sign_axes(x, a, ref, banks=[1, 1, -1, -1]), ref)
    assert np.allclose(flow.sign_axes(x, a, ref[0]), line(1, 1, 1, 1))


def test_harmonic_linear_with_insulating_walls():
    m = np.ones((7, 4, 3), bool)
    fixed = np.zeros_like(m)
    fixed[[0, -1]] = True
    values = np.zeros(m.shape)
    values[-1] = 1
    assert np.allclose(
        flow.harmonic(m, fixed, values), np.linspace(0, 1, 7)[:, None, None]
    )
    m[3] = False
    fixed[-1] = False
    with pytest.raises(ValueError, match="Unanchored"):
        flow.harmonic(m, fixed, values)


def test_gravity_and_mask():
    m = np.ones((4, 1, 1), bool)
    n = np.zeros(m.shape + (3,))
    n[..., 0] = 1
    shell = m.copy()
    shell[:-1] = False
    v = flow.interior(m, shell, n, shell[::-1], n)
    assert np.allclose(v[0, 0, 0], np.array([1, 1, 0]) / np.sqrt(2))
    assert np.allclose(v[-1, 0, 0], [1, 0, 0])
    assert np.array_equal(
        flow.occluded_scalp([0.5, 0.6, 0.1, 1], [1, 9, 0, 0], 10, [1, 1, 1, 0]),
        [False, True, True, False],
    )


def test_coherence_switch():
    roots = line(0, 1, 2, 3)
    curves = roots[:, None] + line(0, 1)
    assert np.allclose(flow.interpolate(roots, curves, line(0.2)), [line(0.2, 1.2)])
    curves[1:3, 1, 0] -= 2
    assert np.allclose(flow.interpolate(roots, curves, line(0.2)), [line(0.2, 1.2)])


def test_drift_and_occlusion():
    image = np.zeros((7, 7, 2))
    image[1, 5] = [-1, 0]
    pixels = np.array([[3, 3], [-3, -3]])
    args = image, np.ones((7, 7)), pixels, np.array([np.eye(2)] * 2)
    assert np.allclose(drift.patch_max(*args), [[1, 0], [0, 0]])
    assert np.allclose(drift.fuse(np.array([np.eye(3)[:2]] * 2), [args]), line(1, 0))
    t = np.array([[0.0, 1, 0], [1, 0, 0], [-1, 0, 0]])
    assert abs(drift.spherical_medoid(t, [1, 0.8, 0.7])[0]) == 1
    assert np.array_equal(drift.suppress(np.zeros((3, 3)), t, [3, 2, 1], 1, 1), [0, 1])


@pytest.mark.parametrize(
    "paths",
    [
        [line(1, 2), line(0, 1, 2, 3, 4)],
        [line(0, 1, 2), line(4, 3, 2)],
        [line(0, 1, 2, 3), line(1, 2, 3, 4)],
        [line(0, 1), line(2, 1), line(2, 3), line(4, 3)],
    ],
)
def test_stitch_stages(paths):
    out = drift.stitch(paths, 0.2)
    assert len(out) == 1
    assert np.allclose(out[0], line(0, 1, 2, 3, 4)) or np.allclose(
        out[0], line(4, 3, 2, 1, 0)
    )
