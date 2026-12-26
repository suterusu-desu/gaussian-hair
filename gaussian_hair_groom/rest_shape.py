"""Rest shapes that hang exactly as groomed.

A captured hairstyle already sags under gravity. Simulated from its own shape
it would sag a second time. Read each strand as a Cosserat rod in equilibrium,
clamped at the root, and solve for the stress-free shape whose loaded shape is
the groom. The chain is open, so the internal force and moment at each joint
follow from the weight beyond it, without iteration.

Units are mm, g and s, so forces are micronewtons and moduli are pascals.
World gravity points along +y, down.
"""

from dataclasses import dataclass, fields

import numpy as np

YOUNG = 4.0e9
POISSON = 0.37
DENSITY = 1.32e-3
GRAVITY = (0.0, 9810.0, 0.0)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-30)


def multiply(a, b):
    """Product of quaternions stored as (w, x, y, z)."""
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdims=True)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:]
    return np.concatenate((w, v + np.cross(a[..., 1:], b[..., 1:])), -1)


def rotate(q, v):
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def conjugate(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def between(a, b):
    """Shortest rotation between unit vectors."""
    w = 1 + (a * b).sum(-1, keepdims=True)
    v = np.cross(a, b)
    flip = w[..., 0] < 1e-9
    if flip.any():
        other = np.eye(3)[abs(a[flip]).argmin(-1)]
        v[flip] = _unit(np.cross(a[flip], other))
        w[flip] = 0
    return _unit(np.concatenate((w, v), -1))


def frames(directions):
    """Twist-free frames whose third axis follows the given directions."""
    q = np.empty(directions.shape[:2] + (4,))
    q[:, 0] = between(
        np.broadcast_to([0.0, 0, 1], directions[:, 0].shape), directions[:, 0]
    )
    for j in range(1, directions.shape[1]):
        q[:, j] = _unit(
            multiply(between(directions[:, j - 1], directions[:, j]), q[:, j - 1])
        )
    return q


@dataclass
class Rods:
    """Discrete rods with their stress-free shape. Leading axis is the strand."""

    x: np.ndarray  # nodes at equilibrium, mm
    q: np.ndarray  # frame of each segment at equilibrium
    length: np.ndarray  # stress-free segment length, mm
    bend: np.ndarray  # vector part of the stress-free joint rotation
    mass: np.ndarray  # per node, g
    stretch: np.ndarray  # compliance of each segment
    flex: np.ndarray  # compliance of each joint about the frame axes
    fibers: np.ndarray  # strands that bend together

    def take(self, rows):
        return Rods(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    def darboux(self):
        """Stress-free curvature and torsion at the inner nodes, per mm.

        Two bending components and the twist, in the frame of each segment.
        """
        size = np.linalg.norm(self.bend, axis=2)
        angle = 2 * np.arcsin(size.clip(0, 1))
        span = 0.5 * (self.length[:, 1:] + self.length[:, :-1])
        return self.bend * (angle / size.clip(1e-12) / span)[..., None]


def lumped(points, radii, density=DENSITY):
    """Half of each segment's mass goes to either end."""
    length = np.linalg.norm(np.diff(points, axis=1), axis=2)
    r = 0.5 * (radii[:, 1:] + radii[:, :-1])
    m = density * np.pi * r**2 * length
    mass = np.zeros(radii.shape)
    mass[:, :-1] += 0.5 * m
    mass[:, 1:] += 0.5 * m
    return mass, r


def rest_shape(
    points,
    radii,
    *,
    fibers=1.0,
    young=YOUNG,
    poisson=POISSON,
    density=DENSITY,
    gravity=GRAVITY,
):
    """Stress-free rods whose equilibrium under gravity is exactly `points`.

    `fibers` counts how many strands bend as one bonded wisp. Stiffness of a
    bonded bundle grows faster than its weight, by about this factor.
    """
    x = np.asarray(points, float)
    radii = np.asarray(radii, float)
    if (
        x.ndim != 3
        or x.shape[1] < 3
        or radii.shape != x.shape[:2]
        or not np.isfinite(x).all()
        or not (np.isfinite(radii) & (radii > 0)).all()
    ):
        raise ValueError("Expected finite strands with positive radii")
    e = np.diff(x, axis=1)
    if (np.linalg.norm(e, axis=2) < 1e-6).any():
        raise ValueError("Collapsed segment")
    n = len(x)
    fibers = np.broadcast_to(np.asarray(fibers, float), (n,)).copy()
    if (fibers < 1).any() or young <= 0 or density <= 0:
        raise ValueError("Invalid material")
    mass, r = lumped(x, radii, density)
    g = np.asarray(gravity, float)
    axial = young * np.pi * r**2
    # Internal force of a segment balances the weight of everything below it.
    beyond = np.cumsum(mass[:, :0:-1], axis=1)[:, ::-1]
    force = -beyond[..., None] * g
    strain = -force / axial[..., None]
    # Pick the length that leaves a unit director after axial and shear strain.
    ee, es = (e * e).sum(2), (e * strain).sum(2)
    rest = strain * strain
    inverse = (es + np.sqrt(es**2 - ee * (rest.sum(2) - 1))) / ee
    length = 1 / inverse
    director = _unit(e * inverse[..., None] - strain)
    q = frames(director)
    # Moments accumulate from the free end towards the root.
    torque = np.cross(force * length[..., None], director)
    moment = -np.cumsum(torque[:, :0:-1], axis=1)[:, ::-1]
    p = multiply(conjugate(q[:, :-1]), q[:, 1:])
    p *= np.where(p[..., :1] < 0, -1.0, 1.0)
    local = 2 * rotate(conjugate(q[:, :-1]), moment)
    # Solve (w I + [v]x) m = local for the multiplier of each joint.
    w, v = p[..., :1], p[..., 1:]
    det = w * (w * w + (v * v).sum(-1, keepdims=True))
    m = (
        w * w * local - w * np.cross(v, local) + v * (v * local).sum(-1, keepdims=True)
    ) / det
    ring = 0.5 * (r[:, 1:] + r[:, :-1])
    span = 0.5 * (length[:, 1:] + length[:, :-1])
    bending = young * np.pi * ring**4 / 4 * fibers[:, None]
    twisting = bending / (1 + poisson)
    flex = span[..., None] / (4 * np.stack((bending, bending, twisting), -1))
    bend = v + flex * m
    return Rods(x, q, length, bend, mass, 1 / (axial * length), flex, fibers)


def natural(rods, limit=0.7):
    """Rods whose joints stay within a plausible stress-free bend."""
    return np.linalg.norm(rods.bend, axis=2).max(1) < limit


def unloaded(rods):
    """The stress-free curves themselves, grown from the clamped roots."""
    q = np.empty_like(rods.q)
    q[:, 0] = rods.q[:, 0]
    w = np.sqrt((1 - (rods.bend**2).sum(2, keepdims=True)).clip(0))
    joint = np.concatenate((w, rods.bend), -1)
    for j in range(joint.shape[1]):
        q[:, j + 1] = _unit(multiply(q[:, j], joint[:, j]))
    d = rotate(q, np.array([0.0, 0, 1])) * rods.length[..., None]
    return np.concatenate((rods.x[:, :1], rods.x[:, :1] + d.cumsum(1)), 1)
