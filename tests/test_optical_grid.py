import numpy as np
import pytest

from gaussian_hair_groom.optical_grid import optical_grid


def straight():
    return np.float32(
        [[[0, 0, 0], [4, 0, 0], [12, 0, 0]], [[0, 1, 0], [4, 1, 0], [12, 1, 0]]]
    )


def test_projected_area_is_conserved_without_intercurve_edges():
    p = straight()
    r = np.array([[0.04, 0.02, 0.03], [0.03, 0.03, 0.04]])
    grid = optical_grid(p, r, 16)
    area = np.sum((r[:, :-1] + r[:, 1:]) * [4, 8])
    np.testing.assert_allclose(
        grid.area.sum((0, 1, 2)) * grid.step**2, [0, area, area], rtol=2e-6
    )
    assert (0 < grid.escape).all() and (grid.escape <= 1).all()


def test_reverse_and_refine_preserve_extinction_and_orientation():
    p = straight()
    r = np.full(p.shape[:2], 0.05)
    a = optical_grid(p, r, 16)
    b = optical_grid(p[:, ::-1], r, 16)
    c = optical_grid(p[:, ::2], r[:, ::2], 16)
    np.testing.assert_allclose(a.escape, b.escape, atol=1e-6)
    np.testing.assert_allclose(a.escape, c.escape, atol=1e-6)
    point = p[:, 1:2]
    assert (a.depth(point) > 0).all()
    np.testing.assert_equal(a.depth(point + 100), 0)
    assert (a.depth(point) < optical_grid(p, r * 2, 16).depth(point)).all()


def test_invalid_optical_fibers():
    p = straight()
    with pytest.raises(ValueError):
        optical_grid(p, np.zeros(p.shape[:2]))
    with pytest.raises(ValueError):
        optical_grid(p, np.ones(p.shape[:2]), -2)
    with pytest.raises(ValueError):
        optical_grid(p * 0, np.ones(p.shape[:2]))
