"""Forward simulation of clamped Cosserat rods, used to verify rest shapes.

Extended position-based dynamics with one direct solve per strand and step.
A strand is a chain, so its constraint system is block tridiagonal and stiff
hair converges at once instead of over hundreds of relaxation sweeps.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@njit(cache=False, fastmath=True)
def _cross_matrix(v, out):
    out[0, 0] = out[1, 1] = out[2, 2] = 0.0
    out[0, 1], out[0, 2], out[1, 2] = -v[2], v[1], -v[0]
    out[1, 0], out[2, 0], out[2, 1] = v[2], -v[1], v[0]


@njit(fastmath=True)
def _qmul(a, b, o):
    o[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    o[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
    o[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
    o[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]


@njit(fastmath=True)
def _matrix(q, m):
    w, x, y, z = q
    m[0, 0], m[0, 1], m[0, 2] = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
    )
    m[1, 0], m[1, 1], m[1, 2] = (
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
    )
    m[2, 0], m[2, 1], m[2, 2] = (
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    )


@njit(fastmath=True)
def _factor(a):
    """In-place Cholesky of a 6 by 6 block. False when it is not definite."""
    for j in range(6):
        s = a[j, j]
        for k in range(j):
            s -= a[j, k] * a[j, k]
        if not s > 0:
            return False
        a[j, j] = np.sqrt(s)
        for i in range(j + 1, 6):
            s = a[i, j]
            for k in range(j):
                s -= a[i, k] * a[j, k]
            a[i, j] = s / a[j, j]
    return True


@njit(fastmath=True)
def _solve(a, b, columns):
    for c in range(columns):
        for i in range(6):
            s = b[i, c]
            for k in range(i):
                s -= a[i, k] * b[k, c]
            b[i, c] = s / a[i, i]
        for i in range(5, -1, -1):
            s = b[i, c]
            for k in range(i + 1, 6):
                s -= a[k, i] * b[k, c]
            b[i, c] = s / a[i, i]


@njit(fastmath=True)
def _correct(x, q, lam, length, bend, stretch, flex, iw, ir, h2):
    """One Newton step of all constraints of a strand."""
    n = len(q)
    diag = np.zeros((n, 6, 6))
    upper = np.zeros((n, 6, 6))
    rhs = np.zeros((n, 6, 1))
    G = np.zeros((n, 3, 3))
    S = np.zeros((n, 3, 3))
    R = np.empty((3, 3))
    d = np.empty(3)
    p = np.empty(4)
    c = np.empty(4)
    for j in range(n):
        _matrix(q[j], R)
        for a in range(3):
            d[a] = R[a, 2]
        _cross_matrix(d, S[j])
        for a in range(3):
            value = (x[j + 1, a] - x[j, a]) / length[j] - d[a]
            alpha = stretch[j] / h2
            rhs[j, a, 0] = -value - alpha * lam[j, a]
            diag[j, a, a] += (iw[j] + iw[j + 1]) / length[j] ** 2 + alpha
            for b in range(3):
                diag[j, a, b] += ir[j] * ((1.0 if a == b else 0.0) - d[a] * d[b])
        if j == n - 1:
            for a in range(3):
                diag[j, 3 + a, 3 + a] = 1.0
            continue
        c[0], c[1], c[2], c[3] = q[j, 0], -q[j, 1], -q[j, 2], -q[j, 3]
        _qmul(c, q[j + 1], p)
        sign = 1.0 if p[0] >= 0 else -1.0
        for a in range(4):
            p[a] *= sign
        # Derivative of the joint rotation: 0.5 (w I - [v]x) R^T.
        for a in range(3):
            for b in range(3):
                g = p[0] * R[b, a]
                a1, a2 = (a + 1) % 3, (a + 2) % 3
                g -= p[1 + a1] * R[b, a2] - p[1 + a2] * R[b, a1]
                G[j, a, b] = 0.5 * g
        for a in range(3):
            alpha = flex[j, a] / h2
            rhs[j, 3 + a, 0] = -(p[1 + a] - bend[j, a]) - alpha * lam[j, 3 + a]
            diag[j, 3 + a, 3 + a] += alpha
            for b in range(3):
                t = s = 0.0
                for k in range(3):
                    t += G[j, a, k] * G[j, b, k]
                    s -= S[j, b, k] * G[j, a, k]
                diag[j, 3 + a, 3 + b] += (ir[j] + ir[j + 1]) * t
                diag[j, 3 + a, b] += ir[j] * s
                diag[j, b, 3 + a] += ir[j] * s
    for j in range(n - 1):
        for a in range(3):
            upper[j, a, a] = -iw[j + 1] / (length[j] * length[j + 1])
            for b in range(3):
                t = s = 0.0
                for k in range(3):
                    s += G[j, a, k] * S[j + 1, b, k]
                    t -= G[j, a, k] * G[j + 1, b, k]
                upper[j, 3 + a, b] = ir[j + 1] * s
                if j + 1 < n - 1:
                    upper[j, 3 + a, 3 + b] = ir[j + 1] * t
    work = np.empty((6, 7))
    solved = np.zeros((n, 6, 7))
    for j in range(n):
        if j:
            for a in range(6):
                for b in range(6):
                    s = 0.0
                    for k in range(6):
                        s += upper[j - 1, k, a] * solved[j - 1, k, b]
                    diag[j, a, b] -= s
                s = 0.0
                for k in range(6):
                    s += upper[j - 1, k, a] * solved[j - 1, k, 6]
                rhs[j, a, 0] -= s
        if not _factor(diag[j]):
            return False
        for a in range(6):
            for b in range(6):
                work[a, b] = upper[j, a, b]
            work[a, 6] = rhs[j, a, 0]
        _solve(diag[j], work, 7)
        solved[j] = work
    z = np.zeros((n, 6))
    for j in range(n - 1, -1, -1):
        for a in range(6):
            s = solved[j, a, 6]
            if j < n - 1:
                for b in range(6):
                    s -= solved[j, a, b] * z[j + 1, b]
            z[j, a] = s
    turn = np.zeros((n, 3))
    for j in range(n):
        for a in range(6):
            lam[j, a] += z[j, a]
        for a in range(3):
            move = z[j, a] / length[j]
            x[j, a] -= iw[j] * move
            x[j + 1, a] += iw[j + 1] * move
            s = 0.0
            for k in range(3):
                s += S[j, k, a] * z[j, k]
            turn[j, a] += s
            if j < n - 1:
                s = 0.0
                for k in range(3):
                    s += G[j, k, a] * z[j, 3 + k]
                turn[j, a] -= s
                turn[j + 1, a] += s
    for j in range(n):
        size = 0.0
        for a in range(3):
            turn[j, a] *= 0.5 * ir[j]
            size += turn[j, a] ** 2
        c[0] = 1.0
        c[1], c[2], c[3] = turn[j, 0], turn[j, 1], turn[j, 2]
        _qmul(c, q[j], p)
        size = np.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2 + p[3] ** 2)
        for a in range(4):
            q[j, a] = p[a] / size
    return True


@njit(fastmath=True)
def _distance(grid, low, step, p, normal):
    """Trilinear signed distance and its outward direction."""
    i0 = np.empty(3, np.int64)
    f = np.empty(3)
    for a in range(3):
        t = min(max((p[a] - low[a]) / step, 0.0), grid.shape[a] - 1.001)
        i0[a] = int(t)
        f[a] = t - i0[a]
    value = 0.0
    normal[:] = 0.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                v = grid[i0[0] + i, i0[1] + j, i0[2] + k]
                wx = f[0] if i else 1 - f[0]
                wy = f[1] if j else 1 - f[1]
                wz = f[2] if k else 1 - f[2]
                value += v * wx * wy * wz
                normal[0] += (v if i else -v) * wy * wz
                normal[1] += (v if j else -v) * wx * wz
                normal[2] += (v if k else -v) * wx * wy
    size = np.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
    for a in range(3):
        normal[a] /= max(size, 1e-12)
    return value


@njit(parallel=True, fastmath=True)
def _advance(
    x,
    q,
    v,
    w,
    roots,
    root_frames,
    length,
    bend,
    stretch,
    flex,
    mass,
    gravity,
    poses,
    before,
    h,
    drag,
    home,
    keep,
    span,
    margin,
    grid,
    low,
    step,
    friction,
    peak,
):
    """Integrate through a sequence of rigid head poses, one per substep."""
    good = np.ones(len(x), np.bool_)
    n = q.shape[1]
    for s in prange(len(x)):
        iw = 1.0 / mass[s]
        iw[0] = 0.0
        ir = np.empty(n)
        for j in range(n):
            ir[j] = 1.0 / (0.02 * (mass[s, j] + mass[s, j + 1]) * length[s, j] ** 2)
        ir[0] = 0.0
        lam = np.zeros((n, 6))
        old_x = np.empty_like(x[s])
        old_q = np.empty_like(q[s])
        a4 = np.empty(4)
        b4 = np.empty(4)
        local = np.empty(3)
        normal = np.empty(3)
        root_x = roots[s]
        root_q = root_frames[s]
        turn = np.empty((3, 3))
        air = np.exp(-drag * h)
        for t in range(len(poses)):
            old_x[:] = x[s]
            old_q[:] = q[s]
            for i in range(1, n + 1):
                for a in range(3):
                    v[s, i, a] = v[s, i, a] * air + h * gravity[a]
                    x[s, i, a] += h * v[s, i, a]
            for j in range(1, n):
                a4[0] = 0.0
                for a in range(3):
                    a4[1 + a] = 0.5 * h * air * w[s, j, a]
                _qmul(a4, q[s, j], b4)
                size = 0.0
                for a in range(4):
                    b4[a] += q[s, j, a]
                    size += b4[a] ** 2
                for a in range(4):
                    q[s, j, a] = b4[a] / np.sqrt(size)
            # The root follows the head.
            pose = poses[t]
            _matrix(pose[:4], turn)
            for a in range(3):
                x[s, 0, a] = pose[4 + a]
                for b in range(3):
                    x[s, 0, a] += turn[a, b] * root_x[b]
            a4[:] = pose[:4]
            _qmul(a4, root_q, b4)
            q[s, 0] = b4
            lam[:] = 0.0
            if not _correct(
                x[s], q[s], lam, length[s], bend[s], stretch[s], flex[s], iw, ir, h * h
            ):
                good[s] = False
                break
            if grid.size > 1:
                # A straight piece can cut an edge that both its ends clear.
                for i in range(1, n):
                    away = 0.0
                    for a in range(3):
                        local[a] = 0.0
                        for b in range(3):
                            middle = 0.5 * (x[s, i, b] + x[s, i + 1, b])
                            local[a] += turn[b, a] * (middle - pose[4 + b])
                        rest = 0.5 * (home[s, i, a] + home[s, i + 1, a])
                        away += (local[a] - rest) ** 2
                    room = min(margin[s], span[s, i] + 0.5 * np.sqrt(away))
                    gap = _distance(grid, low, step, local, normal) - room
                    if gap < 0:
                        for a in range(3):
                            push = 0.0
                            for b in range(3):
                                push -= turn[a, b] * gap * normal[b]
                            x[s, i, a] += push
                            x[s, i + 1, a] += push
            for i in range(1, n + 1):
                if grid.size > 1:
                    # Collide in the frame of the head.
                    for a in range(3):
                        local[a] = 0.0
                        for b in range(3):
                            local[a] += turn[b, a] * (x[s, i, b] - pose[4 + b])
                    # The groom may rest closer than the grid can resolve. Demand
                    # the full margin only once a node has left that place.
                    away = 0.0
                    for a in range(3):
                        away += (local[a] - home[s, i, a]) ** 2
                    room = min(margin[s], keep[s, i] + 0.5 * np.sqrt(away))
                    gap = _distance(grid, low, step, local, normal) - room
                    if gap < 0:
                        was = np.empty(3)
                        back = poses[t - 1] if t else before
                        m0 = np.empty((3, 3))
                        _matrix(back[:4], m0)
                        for a in range(3):
                            was[a] = 0.0
                            for b in range(3):
                                was[a] += m0[b, a] * (old_x[i, b] - back[4 + b])
                        slide = np.empty(3)
                        along = 0.0
                        for a in range(3):
                            local[a] -= gap * normal[a]
                            slide[a] = local[a] - was[a]
                            along += slide[a] * normal[a]
                        size = 0.0
                        for a in range(3):
                            slide[a] -= along * normal[a]
                            size += slide[a] ** 2
                        size = np.sqrt(size)
                        share = min(1.0, friction * -gap / max(size, 1e-12))
                        for a in range(3):
                            local[a] -= share * slide[a]
                        for a in range(3):
                            x[s, i, a] = pose[4 + a]
                            for b in range(3):
                                x[s, i, a] += turn[a, b] * local[b]
                speed = 0.0
                for a in range(3):
                    v[s, i, a] = (x[s, i, a] - old_x[i, a]) / h
                    speed += v[s, i, a] ** 2
                peak[s] = max(peak[s], np.sqrt(speed))
            for j in range(1, n):
                a4[0] = old_q[j, 0]
                for a in range(3):
                    a4[1 + a] = -old_q[j, 1 + a]
                _qmul(q[s, j], a4, b4)
                sign = 2.0 / h if b4[0] >= 0 else -2.0 / h
                for a in range(3):
                    w[s, j, a] = sign * b4[1 + a]
    return good


@dataclass
class Wall:
    """Signed distance grid of the head in its own frame, in mm."""

    grid: np.ndarray
    low: np.ndarray
    step: float
    margin: float = 0.0

    def gap(self, x):
        from scipy.ndimage import map_coordinates

        at = np.moveaxis((x - self.low) / self.step, -1, 0)
        return map_coordinates(self.grid, at, order=1, mode="nearest")

    def normal(self, x):
        """Outward direction, from central differences over one cell."""
        d = self.step * np.eye(3)
        g = np.stack([self.gap(x + a) - self.gap(x - a) for a in d], -1)
        return g / np.linalg.norm(g, axis=-1, keepdims=True).clip(1e-9)


class Simulation:
    """Rods clamped to a rigidly moving head."""

    def __init__(
        self,
        rods,
        wall=None,
        *,
        rate=480,
        drag=5.0,
        friction=0.35,
        gravity=None,
        clearance=None,
    ):
        from .rest_shape import GRAVITY

        if rate < 60 or drag < 0 or not 0 <= friction <= 2:
            raise ValueError("Invalid simulation settings")
        self.rods = rods
        self.wall = wall
        self.h = 1 / rate
        self.drag, self.friction = float(drag), float(friction)
        self.gravity = np.asarray(GRAVITY if gravity is None else gravity, float)
        self.x, self.q = rods.x.copy(), rods.q.copy()
        self.v, self.w = np.zeros_like(self.x), np.zeros(self.q.shape[:2] + (3,))
        # Stations that already rest closer than the margin keep their gap. The
        # groom was cleared against the mesh itself, the grid is only rounder.
        self.keep = np.zeros(self.x.shape[:2])
        self.margin = np.zeros(len(self.x))
        self.span = self.keep[:, 1:]
        if wall is not None:
            self.margin += wall.margin if clearance is None else clearance
            middle = 0.5 * (self.x[:, 1:] + self.x[:, :-1])
            self.keep = np.minimum(wall.gap(self.x) - 1e-6, self.margin[:, None])
            self.span = np.minimum(wall.gap(middle) - 1e-6, self.margin[:, None])
        self.pose = np.array([[1.0, 0, 0, 0, 0, 0, 0]])

    def run(self, poses):
        """Advance one step for every row (quaternion, translation) of poses."""
        poses = np.asarray(poses, float)
        # Repeat the current pose so contact friction sees its true motion.
        wall = self.wall
        r = self.rods
        peak = np.zeros(len(self.x))
        good = _advance(
            self.x,
            self.q,
            self.v,
            self.w,
            r.x[:, 0],
            r.q[:, 0],
            r.length,
            r.bend,
            r.stretch,
            r.flex,
            r.mass,
            self.gravity,
            poses,
            self.pose[0],
            self.h,
            self.drag,
            r.x,
            self.keep,
            self.span,
            self.margin,
            np.zeros((1, 1, 1), "f4") if wall is None else wall.grid,
            np.zeros(3) if wall is None else np.asarray(wall.low, float),
            1.0 if wall is None else float(wall.step),
            self.friction,
            peak,
        )
        if not good.all() or not np.isfinite(self.x).all():
            raise FloatingPointError("Unstable rods")
        self.pose = poses[-1:]
        return peak

    def local(self):
        """Current nodes in the frame of the head."""
        from .rest_shape import conjugate, rotate

        q = np.broadcast_to(conjugate(self.pose[0, :4]), self.x.shape[:2] + (4,))
        return rotate(q, self.x - self.pose[0, 4:])

    def rest(self, seconds):
        """Hold the head still."""
        return self.run(np.repeat(self.pose, max(1, round(seconds / self.h)), 0))


def head_turn(seconds, rate, *, degrees=50.0, center=(0.0, 0.0, 0.0), axis=(0, 1.0, 0)):
    """Smooth rotation about a vertical axis through the head and a hard stop."""
    n = max(2, round(seconds * rate))
    u = np.arange(1, n + 1) / n
    angle = np.radians(degrees) * u * u * (3 - 2 * u)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    q = np.column_stack((np.cos(angle / 2), np.sin(angle / 2)[:, None] * axis))
    from .rest_shape import rotate

    c = np.asarray(center, float)
    return np.column_stack((q, c - rotate(q, np.broadcast_to(c, (n, 3)))))


def settle_wisps(
    points,
    radii,
    wall=None,
    *,
    sizes=(4, 8, 16, 32, 64),
    seconds=1.0,
    limit=0.5,
    reserve=3.0,
    **material,
):
    """Smallest wisp size per strand that stands still under gravity.

    An equilibrium can be unstable: a long soft hair would rather tip over.
    Real hairs do not hang alone, neighbors stick together and bend as one.
    Bond only as many as each strand needs, found by simulating it freely, and
    keep a reserve so that a shaken strand returns to its groomed shape.
    Returns rods, the drift of every node and the strands that never settled.
    """
    from .rest_shape import rest_shape

    fibers = np.full(len(points), float(sizes[0]))
    pending = np.arange(len(points))
    drift = np.zeros(points.shape[:2])
    for size in sizes:
        fibers[pending] = size
        rods = rest_shape(points[pending], radii[pending], fibers=size, **material)
        sim = Simulation(rods, wall)
        sim.rest(seconds)
        moved = np.linalg.norm(sim.x - points[pending], axis=2)
        drift[pending] = moved
        pending = pending[moved.max(1) > limit]
        if not len(pending):
            break
    fibers *= reserve
    return rest_shape(points, radii, fibers=fibers, **material), drift, pending
