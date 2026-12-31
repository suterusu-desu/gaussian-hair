"""Generated hair stays off skin that the photographs show to be bare."""

import numpy as np

from gaussian_hair_groom.clear_skin import clear_skin, crossing, stand_in
from gaussian_hair_groom.fiber_families import hairpins
from gaussian_hair_groom.hair_groom import strand_shape
from gaussian_hair_groom.rod_geometry import bend_admissible, distances

SIZE, FOCAL, FAR, BALL = 256, 420.0, 520.0, 70.0
CENTER = np.zeros(3)


def photograph(angle, line=False):
    """A ball of skin with a cap of dark hair above y = -20, seen from the front."""
    c, s = np.cos(angle), np.sin(angle)
    W = np.eye(4, dtype="f4")
    W[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    W[2, 3] = FAR
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]], "f4")
    y, x = (np.indices((SIZE, SIZE)) + 0.5 - SIZE / 2) * FAR / FOCAL
    r = np.hypot(x, y)
    depth = np.where(r < BALL, FAR - np.sqrt((BALL**2 - r**2).clip(0)), 1e6)
    hair = (r < BALL) & (y < -20)
    # Skin gets darker towards its edge, without any narrow line.
    shade = np.repeat(190 - 0.6 * r[..., None], 3, 2)
    rgb = np.where((r < BALL)[..., None], shade, 205)
    rgb = np.where(hair[..., None], 22, rgb)
    if line:
        rgb[150:200, 128] = 60
    return {
        "W": W,
        "K": K,
        "rgb": rgb.astype("u1"),
        "matte": hair.astype("f2"),
        "depth": depth.astype("f4"),
    }


def arc(low, high, side=0.0, lift=2.0, count=32):
    """A hair over the front of the ball between two heights."""
    y = np.linspace(low, high, count)
    ring = np.sqrt((BALL + lift) ** 2 - y**2)
    return np.column_stack((np.full(count, side), y, -np.sqrt(ring**2 - side**2)))


def views(**kw):
    return [photograph(a, **kw) for a in (-0.3, -0.1, 0.1, 0.3)]


def test_hair_over_bare_skin_is_found_and_hair_under_the_matte_is_not():
    inside, across = arc(-55, -28), arc(-55, 30)
    behind = across * [1, 1, -1]
    bad, enter = crossing(np.stack([inside, across, behind]), views(), CENTER)
    assert bad.tolist() == [False, True, False]
    assert -24 < across[enter[1], 1] < 0


def test_a_line_that_the_photographs_show_is_kept():
    lone = arc(32, 58)[None]
    assert crossing(lone, [photograph(0.0)] * 4, CENTER)[0][0]
    assert not crossing(lone, [photograph(0.0, line=True)] * 4, CENTER)[0][0]


def test_shortened_hair_keeps_its_seat_and_colour():
    points = np.stack([arc(-55, -28), arc(-55, 30)]).astype("f4")
    was = points.copy()
    length = np.linalg.norm(np.diff(was[1], axis=0), axis=1).sum()
    groom = {"points": points, "pigment_mm": np.full(2, 5.0)}
    assert clear_skin(groom, views(), CENTER) == 1
    assert np.array_equal(points[0], was[0])
    assert np.array_equal(points[1, 0], was[1, 0])
    assert points[1, -1, 1] < -10
    assert not crossing(points, views(), CENTER)[0].any()
    assert np.isclose(groom["pigment_mm"][1], length, rtol=1e-4)
    assert clear_skin(groom, [], CENTER) == 0


def seated(hair):
    """The shape checks of the stages that follow."""
    return bend_admissible(hair, CENTER) & ~hairpins(hair) & ~strand_shape(hair)[1]


def test_a_stub_can_still_be_seated():
    t = np.linspace(0, 1, 128) ** 1.2
    y = 34 * t
    lift = 2 + 9 * np.sin(np.pi * np.minimum(1, 4 * t) / 2)
    hair = np.column_stack((0 * y, y, -np.sqrt((BALL + lift) ** 2 - y**2)))[None]
    hair = hair.astype("f4")
    assert seated(hair)[0]
    groom = {"points": hair}
    assert clear_skin(groom, views(), CENTER) == 1
    assert distances(hair).sum() < 7
    assert seated(hair)[0]
    assert groom["stub"].tolist() == [True]


def test_a_stub_is_replaced_by_its_nearest_neighbor():
    roots = np.array([[0, 0, 0], [9, 0, 0], [4, 0, 0], [30, 0, 0]], "f4")
    points = roots[:, None] + np.linspace(0, 1, 5)[None, :, None] * [0, 0, 5]
    assert stand_in({"points": points}).tolist() == [0, 1, 2, 3]
    groom = {"points": points, "stub": np.array([False, False, True, False])}
    assert stand_in(groom).tolist() == [0, 1, 0, 3]


def test_a_curl_keeps_the_stations_that_draw_it():
    """Most stations of this hair lie in one tight wave under the matte."""
    fine = np.linspace(0, 1, 6001)
    y = -58 + 88 * fine
    wave = 3.2 * np.sin(2 * np.pi * fine / 0.09) * np.exp(-(((fine - 0.2) / 0.05) ** 2))
    path = np.column_stack((wave, y, -np.sqrt((BALL + 2) ** 2 - y**2 - wave**2)))
    e = np.diff(path, axis=0)
    length = np.linalg.norm(e, axis=1)
    u = e / length[:, None]
    turn = np.arccos((u[1:] * u[:-1]).sum(1).clip(-1, 1))
    dense = np.r_[0.0, np.cumsum(length + 6 * np.r_[turn, 0.0])]
    at = np.interp(np.linspace(0, dense[-1], 128), dense, np.arange(len(fine)))
    hair = np.column_stack([np.interp(at, np.arange(len(fine)), x) for x in path.T])
    hair = hair[None].astype("f4")
    assert seated(hair)[0]
    assert clear_skin({"points": hair}, views(), CENTER) == 1
    assert hair[0, -1, 1] < -10
    assert seated(hair)[0]
