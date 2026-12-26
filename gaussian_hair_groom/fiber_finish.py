"""Fit the shape of the finished fibers, not only the guides they grow from.

Every fiber carries a few frozen displacement patterns: a blend toward the
neighboring guides, a change of bundle width, a stronger or weaker version of
the wave its guides already follow, gathering into locks, a curl shared by the
whole lock, slow independent waves and outward lift. A small smooth field over
the scalp and along the arc sets how strongly each pattern acts. In addition,
every lock may bend its path by a few smooth millimetres. Only these two are
learned, from renders of all the fibers compared with the training photographs.

Resolved features are compared pixel by pixel. Detail finer than a pixel is
random, so it is compared through local statistics.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from . import eye_scores as eye
from .fiber_families import hairpins, transport_offset
from .fiber_fit import coordinates, display, sample_lattice
from .fiber_light import FiberLight
from .flow import tangents
from .hair_splat import rasterize
from .loose_locks import displacements, propose, pursue
from .optical_depth import unit
from .optical_grid import optical_grid
from .rod_fit import camera_batches
from .rod_geometry import (
    bend_admissible,
    distances,
    signed_mask,
    spline_basis,
    turns,
)
from .rod_hierarchy import projection
from .scalp_uv import sphere_dir_to_uv
from .view_sampling import representative_indices

PATTERNS = ("blend", "width", "swing", "gather", "curl", "wave", "lift", "hook")
# Gain at rest and its bounds. Curl, wave and lift are in mm, the rest fractions.
REST = np.float32([0.45, 0.0, 0.0, 0.25, 1.50, 0.25, 3.00, 1.0])
LOW = np.float32([0.0, -0.5, -0.4, 0.0, 0.0, 0.0, 0.0, 0.8])
HIGH = np.float32([1.0, 1.2, 1.8, 0.90, 9.0, 3.0, 14.0, 1.3])


REACH = 15.0
BENDS = 9


def gains(values):
    """Smooth bounded gains. Zero parameters give the rest state."""
    low, high, rest = (values.new_tensor(a) for a in (LOW, HIGH, REST))
    middle = ((rest - low) / (high - low)).clamp(0.01, 0.99)
    return low + (high - low) * (values + middle.logit()).sigmoid()


def neighbors(guides, roots, parent, side, *, count=4, reach=11.0):
    """Nearby guides that run alongside each fiber's own guide.

    A neighbor must stay close and parallel through its upper half and leave
    from the same bank of the part. Weights depend on the fiber's own root, so
    adjacent fibers blend alike and the flow stays coherent.
    """
    n, k = guides.shape[:2]
    many = min(24, n)
    near = cKDTree(guides[:, 0]).query(guides[:, 0], k=list(range(1, many + 1)))[1]
    rows = np.linspace(0, round(0.62 * (k - 1)), 10).astype(int)
    path = guides[:, rows]
    gap = np.linalg.norm(path[near] - path[:, None], axis=3)
    way = unit(path[:, -1] - path[:, 0])
    alike = (way[near] * way[:, None]).sum(2)
    length = distances(guides).sum(1)
    ratio = length[near] / length[:, None].clip(1e-6)
    bank = np.sign(side)
    ok = (gap.max(2) < reach) & (alike > 0.8) & (abs(np.log(ratio)) < 0.35)
    ok &= bank[near] == bank[:, None]
    ok[:, 0] = True
    order = np.argsort(np.where(ok, gap.mean(2), np.inf), axis=1)[:, :count]
    row = np.arange(n)[:, None]
    index, valid = near[row, order], ok[row, order]
    d2 = np.square(roots[:, None] - guides[index[parent], 0]).sum(2)
    weight = np.exp(-d2 / (2 * 2.3**2)) * valid[parent] + 1e-6 * (
        index[parent] == parent[:, None]
    )
    return index, (weight / weight.sum(1, keepdims=True)).astype("f")


def carrier_wave(guides, *, share=0.11, shortest=7.0, longest=18.0):
    """Each guide minus its own slow path: the waves it already has, in place.

    Averaging many observations of a wave flattens it but keeps its phase, so
    a stronger copy of what is left restores the wave that was seen.
    """
    k = guides.shape[1]
    length = distances(guides).sum(1)
    sigma = np.clip(share * length, shortest, longest) * (k - 1) / length.clip(1e-3)
    out = np.empty_like(guides)
    pad = k - 1
    # Mirror through the end points, so the slow path starts and ends on them.
    long = np.concatenate(
        (
            2 * guides[:, :1] - guides[:, pad:0:-1],
            guides,
            2 * guides[:, -1:] - guides[:, -2 : -pad - 2 : -1],
        ),
        axis=1,
    )
    f = np.fft.rfftfreq(long.shape[1])
    keep = np.exp(-2 * (np.pi * f[None] * sigma[:, None]) ** 2)
    slow = np.fft.irfft(
        np.fft.rfft(long, axis=1) * keep[..., None], n=long.shape[1], axis=1
    )[:, pad : pad + k]
    out[:] = guides - slow
    return out


def lock_centers(guides, side, rng, *, size=11.0):
    """Group guides that run together into locks of varied size.

    Returns the lock of each guide and the mean path of every lock. Locks never
    span the part.
    """
    n, k = guides.shape[:2]
    at = np.linspace(0, k - 1, 4).round().astype(int)
    trait = (guides[:, at] * np.array([0.7, 1, 1, 0.8])[None, :, None]).reshape(n, -1)
    label = np.zeros(n, int)
    found = 0
    for bank in np.unique(np.sign(side)):
        rows = np.flatnonzero(np.sign(side) == bank)
        many = max(1, round(len(rows) / size))
        # Every seed keeps its own reach, so large and small locks mix.
        seeds = trait[rows[rng.permutation(len(rows))[:many]]]
        reach = np.exp(rng.normal(0, 0.28, many))
        for _ in range(9):
            d = ((trait[rows][:, None] - seeds[None]) ** 2).sum(2) / reach[None] ** 2
            own = d.argmin(1)
            total = np.bincount(own, minlength=many)
            for c in range(trait.shape[1]):
                mean = np.bincount(own, trait[rows, c], many) / total.clip(1)
                seeds[:, c] = np.where(total > 0, mean, seeds[:, c])
        names, own = np.unique(own, return_inverse=True)
        label[rows] = found + own
        found += len(names)
    total = np.bincount(label, minlength=found)
    path = np.zeros((found, k, 3))
    np.add.at(path, label, guides)
    return label, path / total[:, None, None]


def wavelength(path, frame):
    """Dominant wavelength in mm of the wave that each lock already shows."""
    wave = carrier_wave(path)
    k = path.shape[1]
    side = np.einsum("lsc,ldsc->lds", wave, frame)
    side = (side - side.mean(2, keepdims=True)) * np.hanning(k)
    power = np.square(np.abs(np.fft.rfft(side, n=8 * k, axis=2))).sum(1)
    peak = power[:, 4:].argmax(1) + 4
    return 8 * k / peak * distances(path).sum(1) / (k - 1)


def helices(rng, seen):
    """One loose, slightly irregular spiral per lock.

    Its wavelength follows the wave seen in the pictures. Three components per
    axis: the spiral itself and two weak ones that break its regularity.
    """
    n = len(seen)
    usual = float(np.median(seen))
    length = np.sqrt(np.clip(seen, 0.5 * usual, 1.6 * usual) * usual)
    length = (0.9 * length * np.exp(rng.normal(0, 0.18, n))).clip(30, 170)
    loose = waves(rng, n, 0.6 * usual, 1.5 * usual)
    loose[2] *= 0.22
    start = rng.uniform(0, 2 * np.pi, n)
    hand = rng.choice([-1.0, 1.0], n)
    flat = rng.uniform(0.45, 0.95, n)
    loose[0, :, :, 0] = (2 * np.pi / length)[:, None]
    loose[1, :, 0, 0], loose[1, :, 1, 0] = start, start + hand * np.pi / 2
    loose[2, :, 0, 0], loose[2, :, 1, 0] = 1.0, flat
    # Short waves stay shallow, as the bending of hair would keep them.
    size = np.minimum(1, (length / usual) ** 1.6) * np.exp(rng.normal(0, 0.35, n))
    loose[2] *= size[:, None, None]
    return loose


def waves(rng, count, shortest, longest):
    """Random sinusoids with unit variance: wavelength, phase and amplitude."""
    length = np.exp(rng.uniform(np.log(shortest), np.log(longest), (count, 2, 3)))
    amplitude = rng.uniform(0.6, 1.4, (count, 2, 3))
    amplitude /= np.sqrt(0.5 * np.square(amplitude).sum(2, keepdims=True))
    phase = rng.uniform(0, 2 * np.pi, (count, 2, 3))
    return np.stack((2 * np.pi / length, phase, amplitude)).astype("f")


@dataclass
class Patterns:
    """Frozen per-fiber randomness that can be evaluated at any resolution."""

    guides: np.ndarray
    parent: np.ndarray
    index: np.ndarray
    weight: np.ndarray
    axis: np.ndarray
    up: np.ndarray
    swing: np.ndarray
    lock: np.ndarray
    path: np.ndarray
    frame: np.ndarray
    wavelength: np.ndarray
    curl: np.ndarray
    phase: np.ndarray
    wave: np.ndarray
    lift: np.ndarray
    flyer: np.ndarray
    scale: np.ndarray
    center: np.ndarray
    tuft: np.ndarray
    tuft_path: np.ndarray
    join: np.ndarray
    hook: np.ndarray
    hook_part: np.ndarray

    @classmethod
    def build(cls, groom, guides, normal, center, side, *, seed=641):
        rng = np.random.default_rng(seed)
        parent = groom["parent"].astype(int)
        n = len(parent)
        index, weight = neighbors(guides, groom["points"][:, 0], parent, side)
        axis = transport_offset(guides.astype("f"), normal.astype("f"))
        up = np.cross(axis, unit(np.gradient(guides, axis=1)))
        lock, path = lock_centers(guides, side, rng)
        across = transport_offset(path, unit(path[:, 0] - center))
        frame = np.stack((across, np.cross(across, unit(np.gradient(path, axis=1)))), 1)
        seen = wavelength(path, frame)
        curl = helices(rng, seen)
        # Guides and fibers of one lock run slightly out of step.
        phase = rng.normal(0, 0.30, len(guides))[parent] + rng.normal(0, 0.16, n)
        scale = np.exp(rng.normal(0, 0.32, n)).clip(0.4, 2.2)
        # Traced loose ends and the hairline keep most of their own shape.
        loose = groom.get("extended", np.zeros(n, bool)) | groom["wisp"]
        scale = np.where(loose, 0.25, np.where(groom["fine"], 0.45, scale))
        # Most fibers lie calmly in their lock. A few cross it on their own way.
        stray = waves(rng, n, 18, 60)
        free = np.exp(rng.normal(0, 1.15, n)).clip(0, 9)
        stray[2] *= (free / np.sqrt(np.mean(free**2)))[:, None, None]
        # A small share breaks away from the head in open loops. The rest stays.
        lift = np.exp(rng.normal(0, 0.55, n)).clip(0, 3)
        lift *= np.where(rng.random(n) < 0.14, 1.0, 0.03)
        flyer = waves(rng, n, 34, 80)
        flyer[2] *= 0.5
        # Small locks may hook outward. Some of their fibers stay behind.
        # About a hundred fibers each, since fewer would read as frizz.
        tuft, tuft_path = lock_centers(guides, side, rng, size=7.0)
        join = rng.normal(1, 0.10, n).clip(0.7, 1.3) * (rng.random(n) < 0.9)
        join = np.where(loose | groom["fine"], 0, join)
        return cls(
            guides.astype("f"),
            parent,
            index,
            weight,
            axis.astype("f"),
            up.astype("f"),
            carrier_wave(guides).astype("f"),
            lock,
            path.astype("f"),
            frame.astype("f"),
            seen.astype("f"),
            curl.astype("f"),
            phase.astype("f"),
            stray,
            lift.astype("f"),
            flyer,
            scale.astype("f"),
            np.asarray(center, "f"),
            tuft,
            tuft_path.astype("f"),
            join.astype("f"),
            np.zeros_like(tuft_path, "f"),
            np.zeros(tuft_path.shape[:2], "f"),
        )

    def with_hooks(self, state):
        """The same patterns with the hooks that a fit has chosen."""
        return replace(self, hook=state["hook"], hook_part=state["hook_part"])

    def hold(self, points, rows, device="cpu"):
        """How far each station follows its lock: not at all at the root."""
        p = torch.as_tensor(points, dtype=torch.float32, device=device)
        arc = F.pad(p.diff(dim=1).norm(dim=2).cumsum(1), (1, 0))
        t = ((arc - 5) / 34).clamp(0, 1)
        own = torch.as_tensor(self.scale[rows], device=device).clamp_max(1)
        # Loose ends and hairline fibers were traced one by one.
        own = torch.where(own < 0.5, own, torch.ones_like(own))
        # A path moves its lock as a whole. It may still correct a hook.
        calm = 0.5 + 0.5 * self.calm(points.shape[1], rows, device)
        return (t * t * (3 - 2 * t) * own[:, None])[..., None] * calm

    def calm(self, stations, rows, device="cpu"):
        """What a hooked lock leaves to all other motion.

        Its path comes from the pictures. Without this, the smooth controls
        would undo it and fray its fibers.
        """
        at = np.linspace(0, self.hook_part.shape[1] - 1, stations)
        i = at.astype(int).clip(max=self.hook_part.shape[1] - 2)
        f = (at - i).astype("f")
        part = self.hook_part[self.tuft[self.parent[rows]]]
        part = part[:, i] * (1 - f) + part[:, i + 1] * f
        part = part * (self.join[rows] > 0)[:, None]
        part = torch.as_tensor(part, dtype=torch.float32, device=device)
        return (1 - 0.88 * part)[..., None]

    def evaluate(self, points, rows, device="cpu"):
        """Displacement of each pattern at the stations of `points`."""

        def send(a):
            return torch.as_tensor(a, dtype=torch.float32, device=device)

        k = points.shape[1]
        at = np.linspace(0, self.guides.shape[1] - 1, k)
        i = at.astype(int).clip(max=self.guides.shape[1] - 2)
        f = (at - i).astype("f")[None, :, None]
        owner = self.parent[rows]

        def sample(a, who):
            return send(a[who][:, i] * (1 - f) + a[who][:, i + 1] * f)

        p, own = send(points), sample(self.guides, owner)
        arc = F.pad(p.diff(dim=1).norm(dim=2).cumsum(1), (1, 0))
        u = arc / arc[:, -1:].clamp_min(1e-4)
        axis, up = sample(self.axis, owner), sample(self.up, owner)
        blend, swing = -own, 0
        for j in range(self.index.shape[1]):
            who, much = self.index[owner, j], send(self.weight[rows, j])
            blend = blend + much[:, None, None] * sample(self.guides, who)
            swing = swing + much[:, None, None] * sample(self.swing, who)
        lock = self.lock[owner]
        middle = sample(self.path, lock)
        along = F.normalize(torch.gradient(own, dim=1)[0], dim=2)
        gather = middle - p
        gather = gather - (gather * along).sum(2, keepdim=True) * along
        # Never pull a stray fiber across the head to its lock.
        far = gather.norm(dim=2, keepdim=True)
        gather = gather * (9 / far.clamp_min(9))
        # A baby hair of 2 cm has no counterpart along a guide of 40 cm.
        spread = p - own
        far = spread.norm(dim=2, keepdim=True)
        spread = spread * (9 / far.clamp_min(9))

        def ramp(start, span):
            t = ((arc - start) / span).clamp(0, 1)
            return (t * t * (3 - 2 * t))[..., None]

        def ripple(table, who, along, late=0.0):
            q, phase, amplitude = (send(a[who]) for a in table)
            turn = q[:, :, None] * along[:, None, :, None] + phase[:, :, None]
            return (amplitude[:, :, None] * (turn + late).sin()).sum(3)[..., None]

        late = send(self.phase[rows])[:, None, None, None]
        reach = send(distances(self.path).sum(1)[lock])
        curl = ripple(self.curl, lock, u * reach[:, None], late)
        curl = curl[:, 0] * sample(self.frame[:, 0], lock) + curl[:, 1] * sample(
            self.frame[:, 1], lock
        )
        wave = ripple(self.wave, rows, arc)
        wave = wave[:, 0] * axis + wave[:, 1] * up

        ray = p[:, -1] - send(self.center)
        ray = torch.stack((ray[:, 0], ray[:, 1].clamp_max(0), ray[:, 2]), 1)
        out = F.normalize(ray, dim=1)[:, None]
        tail = ((u - 0.3) / 0.7).clamp(0, 1).pow(1.6)[..., None]
        loop = ripple(self.flyer, rows, arc)
        away = (out + loop[:, 0] * axis + loop[:, 1] * up) * tail
        close = ((u - 0.22) / 0.78).clamp(0, 1)[..., None]
        close = close * close * (3 - 2 * close)
        scale = send(self.scale[rows])[:, None, None]
        tuft = self.tuft[owner]
        # A lock that leaves the head closes to a point.
        close_up = sample(self.tuft_path, tuft) - p
        close_up = close_up - (close_up * along).sum(2, keepdim=True) * along
        far = close_up.norm(dim=2, keepdim=True)
        close_up = close_up * (11 / far.clamp_min(11))
        hook = sample(self.hook, tuft) + 0.84 * close_up * sample(
            self.hook_part[..., None], tuft
        )
        hook = hook * send(self.join[rows])[:, None, None]
        calm = self.calm(k, rows, device)
        return torch.stack(
            (
                blend * ramp(2, 17) * scale.clamp_max(1) * calm,
                spread * ramp(6, 22) * scale.clamp_max(1) * calm,
                swing * ramp(6, 30) * scale.clamp_max(1) * calm,
                gather * close * scale.clamp_max(1) * calm,
                curl
                * ramp(12, 46)
                * scale.clamp_max(1)
                * (0.6 + 0.8 * u**2)[..., None]
                * calm,
                wave * ramp(5, 26) * scale * calm,
                away * send(self.lift[rows])[:, None, None] * scale * calm,
                hook,
            ),
            -1,
        )


def bent(raw):
    """Path corrections of the locks in mm, softly limited."""
    return REACH * torch.tanh(raw / REACH)


def carry(raw, basis, lock, ease):
    """Displacement of every fiber station by its lock."""
    return torch.einsum("sk,lkc->lsc", basis, bent(raw))[lock] * ease


def offsets(field, coord, patterns):
    """Sum of all patterns with their local gains, and the gains themselves."""
    g = gains(sample_lattice(field, coord))
    return (patterns * g[:, :, None]).sum(-1), g


def point_spread(views, *, limit=1.4):
    """Blur of the photographs in pixels, from hard edges that are not hair.

    Fit the width of the steepest transitions of bare skin or cloth against
    the backdrop. Video is softer than a render and must not be mistaken for
    soft hair.
    """
    import cv2

    found = []
    for v in views:
        lum = cv2.cvtColor(v["rgb"], cv2.COLOR_RGB2GRAY).astype("f4")
        body = (v["depth"] < 1e5).astype("u1")
        hair = cv2.dilate((v["matte"] > 0.02).astype("u1"), np.ones((13, 13), "u1"))
        rim = cv2.dilate(body, np.ones((3, 3), "u1")) - cv2.erode(
            body, np.ones((3, 3), "u1")
        )
        zone = cv2.dilate(rim, np.ones((9, 9), "u1")) * (1 - hair)
        gx, gy = (
            cv2.Sobel(lum, 5, 1, 0, scale=1 / 8),
            cv2.Sobel(lum, 5, 0, 1, scale=1 / 8),
        )
        g = np.hypot(gx, gy) * zone
        ys, xs = np.nonzero(g > max(8.0, 0.6 * g.max()))
        for y, x in zip(ys[::7], xs[::7], strict=True):
            d = np.array([gx[y, x], gy[y, x]]) / max(g[y, x], 1e-6)
            t = np.arange(-6, 6.01, 0.5, "f4")
            path = np.float32((x + t * d[0], y + t * d[1]))[:, None]
            line = cv2.remap(lum, *path, cv2.INTER_LINEAR)[0]
            step = np.diff(line).clip(0)
            if line.max() - line.min() < 25 or step.sum() < 0.9 * np.ptp(line):
                continue
            m = t[:-1] + 0.25
            c = (m * step).sum() / step.sum()
            found.append(np.sqrt((((m - c) ** 2) * step).sum() / step.sum()))
    if len(found) < 40:
        return 0.0
    # The rim of a rounded surface shades gradually, so trust the sharp ones.
    return float(np.clip(np.percentile(found, 20), 0, limit))


def visible(alpha):
    """Opacity that an eye or a camera notices. Faint fuzz fades to nothing."""
    return alpha * ((alpha - 0.045) / 0.08).clamp(0, 1)


def loose_hair(alpha, sky, px):
    """Local amount of hair 2-6, 6-12 and 12-22 mm outside its own solid shape.

    Measured from each picture's own bulk, so a wide solid outline does not
    pass for loose hair. Pooled over about two centimetres, because a loose curl
    is never in the same place twice. Compared more finely, no loose hair at
    all would score better than the right amount beside its place.
    """
    # The head belongs to the solid shape, or thin hair on the crown would not.
    sky = sky.to(alpha.dtype)
    solid = torch.maximum(alpha.detach() * sky, 1 - sky)
    away = eye.distance(eye.core(solid, px), 24 * px) / px
    bands = torch.stack([(away > lo) & (away <= hi) for lo, hi in HALO])
    return eye.blur(visible(alpha) * sky * bands, 8 * px)


def solid_width(alpha, sky):
    """Share of solid hair along the outline. Loose hair hardly counts."""
    return eye.blur(((alpha - 0.2) / 0.4).clamp(0, 1) * sky.to(alpha.dtype), 6.0)


def widening(image, cam):
    """Solid hair beyond the outline that the photograph and the guides allow."""
    wider = solid_width(image[..., 0], cam["sky"]) - cam["widest"].float()
    return wider.clamp_min(0).mean()


def camera(view, send, center):
    """Training evidence for one view, with its precomputed statistics."""
    mask = send(view["matte"])
    rgb = send(view["rgb"]) / 255
    inside = (-F.max_pool2d(-mask[None, None], 7, 1, 3)[0, 0] > 0.85).float()
    logs = eye.log_luminance(rgb)
    axis = eye.orientation(logs, inside)
    z = (view["W"][:3, :3] @ center + view["W"][:3, 3])[2]
    signed = signed_mask(view["matte"])
    sky = send(view["depth"]) > 1e5
    px = float(view["K"][0, 0] / max(1.0, z))
    rim = send(np.exp(-0.5 * ((signed - 3 * px) / (6 * px)) ** 2)) * sky
    # Mattes drop fine flyaways, darkness misses the body of lighter hair.
    dark = eye.soft_alpha(rgb)
    alpha = torch.maximum(dark, mask) * sky
    n = max(4, min(mask.shape) // 36)
    # The same evidence that placed the guides.
    if "axis" in view:
        flow = view["axis"] * view["weight"][..., None]
    else:
        flow, weight = tangents(view["rgb"], np.asarray(view["matte"], "f4"))
        flow = flow * weight[..., None]
    return {
        "W": send(view["W"]),
        "K": send(view["K"]),
        "depth": send(view["depth"]) + 0.45,
        "matte": mask.half(),
        "rgb": rgb.half(),
        "backdrop": rgb[:n, :n].reshape(-1, 3).median(0).values,
        "inside": inside.half(),
        "contrast": eye.contrast(logs, inside).add(1e-5).log().half(),
        "axis": eye.flow_mean(axis, inside).half(),
        "strand": eye.flow_mean(axis, inside, 4.0).half(),
        "flow": send(flow).permute(2, 0, 1).half(),
        "distance": send(np.clip(signed, -12, 16)).half(),
        "rim": rim.half(),
        # Matting turns a dense group of flyaways half opaque. That is not solid.
        "widest": (
            solid_width(torch.maximum(dark, (mask > 0.7).float()), sky) + 0.01
        ).half(),
        "loose": loose_hair(alpha, sky, px).half(),
        "sky": sky.half(),
        "alpha": alpha.half(),
        "px": px,
        "broken": eye.contrast(alpha, rim.clamp_min(1e-3), 9.0, (1.4, 2.8))
        .add(2e-4)
        .log()
        .half(),
    }


def render(points, edges, radii, optical, cam, light, basis, probe=None):
    """Every fiber at its physical width under the fitted light."""
    a, b, u, w = projection(points, edges, cam)
    tangent = points[edges + 1] - points[edges]
    toward = -(a + b) @ cam["W"][:3, :3]
    sigma = radii + 0.05
    # Same optical area as an opaque cylinder of this diameter.
    norm = 2 * (12**0.5) * 256 / 315 * 5 / (np.pi * 12)
    return rasterize(
        (u, w),
        (a[:, 2], b[:, 2]),
        None,
        tangent.norm(dim=1),
        cam["K"],
        cam["depth"].shape,
        sigma,
        norm * radii / sigma,
        None,
        "beta",
        cam["depth"],
        depth_mode="midpoint",
        appearance=FiberLight(tangent, toward, optical, light, basis),
        probe=probe,
    )


def compare(image, cam, *, spread=0.0, bias=None):
    """Statistics inside the hair, soft edges around it and the silhouette."""
    alpha = image[..., 0]
    matte = cam["matte"].float()
    photo = cam["rgb"].float()
    behind = torch.lerp(cam["backdrop"].expand_as(photo), photo, 1 - matte[..., None])
    rgb = display(image[..., 1:4] + (1 - alpha[..., None]) * decode(behind))
    if spread:
        rgb = eye.blur(rgb.permute(2, 0, 1), spread).permute(1, 2, 0)
    inside = cam["inside"].float() * (alpha.detach() > 0.6)
    total = inside.sum().clamp_min(1)
    logs = eye.log_luminance(rgb.clamp(0, 1.5))
    detail = eye.contrast(logs, inside).add(1e-5).log()
    if bias is not None:
        detail = detail + bias[:, None, None]
    weight = detail.new_tensor([0.5, 1.0, 1.0, 1.0, 1.0])[:, None, None]
    fine = ((detail - cam["contrast"].float()).abs() * weight * inside).sum() / (
        weight.sum() * total
    )
    axis = eye.orientation(logs, inside)
    mean, goal = eye.flow_mean(axis, inside), cam["axis"].float()
    size, wanted = ((a.square().sum(0) + 1e-8).sqrt() for a in (mean, goal))
    mixed = ((size - wanted).abs() * inside).sum() / total
    # Direction of single locks where the photograph shows one clearly.
    near, clear = eye.flow_mean(axis, inside, 4.0), cam["strand"].float()
    seen = (clear.square().sum(0) + 1e-8).sqrt() * inside
    turn = (
        1
        - (near * clear).sum(0)
        / ((near.square().sum(0) + 1e-8) * (clear.square().sum(0) + 1e-8)).sqrt()
    )
    turn = (turn * seen.square()).sum() / seen.square().sum().clamp_min(1)
    miss = alpha - matte
    away = cam["distance"].float()
    # Loose hairs outside the outline never match pixel by pixel. Only their
    # local amount counts there, or the fit would comb every one of them flat.
    edge = (miss.abs() * (away < 2)).mean()
    edge = edge + (eye.blur(miss, 6.0).abs() * (1 + 0.24 * away.abs())).mean()
    rim = cam["rim"].float()
    area = rim.sum().clamp_min(1)
    edge = edge + 0.15 * eye.blur(miss * rim, 3.0).abs().sum() / area
    sky, goal = cam["sky"].float(), cam["loose"].float()
    mine = loose_hair(alpha, sky, cam["px"])
    # Compare ratios where either picture has loose hair.
    share = goal + mine.detach()
    loose = ((mine + 0.01) / (goal + 0.01)).log().abs() * share
    loose = loose.sum() / share.sum().clamp_min(1)
    broken = eye.contrast(alpha, rim.clamp_min(1e-3), 9.0, (1.4, 2.8)).add(2e-4).log()
    broken = ((broken - cam["broken"].float()).abs() * rim).sum() / (2 * area)
    return torch.stack((fine, mixed, turn, edge, loose, broken))


def follow(points, edges, cam):
    """Angle between the hairs themselves and the photographed strands.

    Shading alone can imitate a direction with highlights that cross the hair.
    """
    h, w = cam["matte"].shape
    p = points @ cam["W"][:3, :3].T + cam["W"][:3, 3]
    a, b = p[edges], p[edges + 1]
    c, d = 0.5 * (a + b), b - a
    with torch.no_grad():
        x, y = ((c @ cam["K"].T)[:, :2] / c[:, 2:]).round().long().unbind(1)
        ok = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (c[:, 2] > 1e-3)
        spot = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
        near = torch.minimum(surface(points, cam), cam["depth"])
        ok &= c[:, 2] < near.flatten()[spot] + 2.5
        row, spot = ok.nonzero()[:, 0], spot[ok]
    c, d = c[row], d[row]
    u, v = (d[:, :2] * c[:, 2:] - c[:, :2] * d[:, 2:]).unbind(1)
    size = (u.square() + v.square() + 1e-9).sqrt()
    # Long segments cover more of the picture than those seen end on.
    long = (size / c[:, 2].square()).detach()
    double = torch.stack((u.square() - v.square(), 2 * u * v)) / size.square() * long
    flow = points.new_zeros((2, h * w)).index_add(1, spot, double).view(2, h, w)
    flow = eye.blur(flow, 1.2)
    goal = cam["flow"].float()
    # The faint tail of the blur is not hair.
    good = flow.detach().square().sum(0) > 1e-8
    clear = goal.square().sum(0).sqrt() * good
    turn = torch.atan2(
        torch.where(good, flow[0] * goal[1] - flow[1] * goal[0], 0.0),
        torch.where(good, (flow * goal).sum(0), 1.0) + 1e-12,
    )
    return 0.5 * (turn.abs() * clear).sum() / clear.sum().clamp_min(1)


def decode(rgb):
    return torch.where(
        rgb < 0.04045, rgb / 12.92, ((rgb.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4)
    )


HALO = ((2, 6), (6, 12), (12, 22))
LOSSES = (
    "contrast",
    "variety",
    "direction",
    "silhouette",
    "halo",
    "outline",
    "strands",
)


def surface(points, cam):
    """Depth of the nearest hair around every pixel. Far away without any."""
    h, w = cam["matte"].shape
    c = points @ cam["W"][:3, :3].T + cam["W"][:3, 3]
    x, y = ((c @ cam["K"].T)[:, :2] / c[:, 2:]).round().long().unbind(1)
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (c[:, 2] > 1e-3)
    near = torch.full((h * w,), 1e6, device=points.device)
    near.scatter_reduce_(0, y[ok] * w + x[ok], c[ok, 2], "amin")
    return -F.max_pool2d(-near.view(1, 1, h, w), 5, 1, 2)[0, 0]


def find_hooks(
    patterns, points, scene, cams, center, *, device, seed=77, views=72, load=dict
):
    """Choose outward hooks from hair seen against the backdrop."""
    path = patterns.tuft_path
    if len(cams) < 24:
        # A few views cannot tell loose locks from a wider outline.
        return {
            "hook": np.zeros_like(path),
            "hook_part": np.zeros(path.shape[:2], "f"),
        }
    rng = np.random.default_rng(seed)
    found = propose(path, center, rng, patterns.wavelength)
    cams = [
        load(cams[i])
        for i in np.linspace(0, len(cams) - 1, min(views, len(cams)), dtype=int)
    ]
    chosen = pursue(
        found,
        [(c["W"], c["K"]) for c in cams],
        [c["alpha"].float() for c in cams],
        [visible(scene(points, c)) for c in cams],
        [c["sky"].float() for c in cams],
        [c["px"] for c in cams],
        strands=[c["flow"].float() for c in cams],
        front=[surface(points, c) for c in cams],
    )
    move, part = displacements(path, found, chosen)
    return {"hook": move, "hook_part": part}


def prepare(groom, stations, device):
    """Points, edges, radii and optics of all fibers at reduced stations."""
    n, k = groom["points"].shape[:2]
    m = min(stations, k)
    at = np.linspace(0, k - 1, m).round().astype(int)

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    points = groom["points"][:, at].astype("f")
    edges = (
        torch.arange(n, device=device)[:, None] * m + torch.arange(m - 1, device=device)
    ).flatten()
    half = (at[1:] + at[:-1]) // 2
    names = ("eumelanin", "pheomelanin", "roughness")
    material = [send(groom[c][:, half].astype("f4")) for c in names]
    material = torch.stack(material, -1).reshape(-1, 3)
    radii = groom["radii"][:, at]

    def optical(p):
        grid = optical_grid(p, radii, 80)
        depth = send(grid.depth((p[:, 1:] + p[:, :-1]) * 0.5)).reshape(-1, 1)
        return torch.cat((material, depth), 1)

    return points, edges, send(groom["radii"][:, half]).flatten(), optical


def fit_finish(
    groom,
    patterns,
    optics,
    views,
    center,
    *,
    device="cuda",
    batch=8,
    steps=None,
    resolution=12,
    knots=7,
    stations=44,
    weights=(1.0, 3.2, 1.3, 14.0, 2.0, 0.8, 30.0),
    bias=None,
    random_seed=455,
    lr=0.11,
    lock_lr=0.4,
    hold=3000.0,
):
    """Learn pattern gains from renders of every finished fiber."""
    start = time.monotonic()
    n = len(groom["points"])
    if steps is None:
        steps = max(2 if n <= 8192 else 120, (len(views) + batch - 1) // batch)
    if (
        type(steps) is not int
        or steps < 1
        or not 8 <= batch <= min(16, len(views))
        or resolution < 4
        or knots < 3
        or len(weights) != len(LOSSES)
    ):
        raise ValueError("Invalid finishing controls")

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    rng = np.random.default_rng(random_seed)
    base_np, edges, radii, optical_of = prepare(groom, stations, device)
    base = send(base_np)

    def evaluate():
        blocks = np.split(np.arange(n), range(16384, n, 16384))
        return torch.cat(
            [patterns.evaluate(base_np[r], r, device).half() for r in blocks]
        )

    shapes = evaluate()
    uv = send(sphere_dir_to_uv(base_np[:, 0] - center))
    arc = F.pad(base.diff(dim=1).norm(dim=2).cumsum(1), (1, 0))
    coord = coordinates(uv, arc / arc[:, -1:].clamp_min(1e-5))
    light, basis = send(optics["sh"]), send(optics["basis"])
    optical = optical_of(base_np)
    # Evidence of hundreds of views fills a graphics card. It waits in main memory.
    photos = [
        {k: a.cpu() if torch.is_tensor(a) else a for k, a in c.items()}
        for c in (camera(v, send, center) for v in views)
    ]

    def load(cam):
        return {k: a.to(device) if torch.is_tensor(a) else a for k, a in cam.items()}

    pick = representative_indices(views, 24)
    spread = point_spread([views[j] for j in pick])
    bias = None if bias is None else send(bias)
    field = base.new_zeros(
        (knots, resolution, resolution, len(PATTERNS)), requires_grad=True
    )
    many = int(patterns.lock.max()) + 1
    paths = base.new_zeros((many, BENDS, 3), requires_grad=True)
    ribs = send(spline_basis(base.shape[1], BENDS))
    lock = torch.as_tensor(patterns.lock[patterns.parent], device=device)
    with torch.no_grad():
        resting = base + offsets(field, coord, shapes)[0]
        hooks = find_hooks(
            patterns,
            resting.flatten(0, 1),
            lambda q, c: render(q, edges, radii, optical, c, light, basis)[..., 0],
            [photos[j] for j in representative_indices(views, 72)],
            center,
            load=load,
            device=device,
        )
        # Cameras of a video disagree about the outline by several pixels, and the
        # guides have settled that. The finish may loosen the hair, but must take
        # back a part of their excess width. Averaged along the outline, curls that
        # cross it either way cancel out.
        for cam in photos:
            near = load(cam)
            alpha = render(
                resting.flatten(0, 1), edges, radii, optical, near, light, basis
            )[..., 0]
            limit = near["widest"].float()
            excess = (solid_width(alpha, near["sky"]) - limit).clamp_min(0)
            cam["widest"] = (limit + 0.9 * excess).half().cpu()
    if torch.device(device).type == "cuda":
        # The search needs several GB once. Give them back before the fit.
        torch.cuda.empty_cache()
    patterns = patterns.with_hooks(hooks)
    ease = patterns.hold(base_np, slice(None), device)
    hooked = int((hooks["hook_part"][:, -1] > 0).sum())
    print("Hooks", hooked, "of", len(hooks["hook"]), "small locks", flush=True)
    shapes = evaluate()
    solver = torch.optim.Adam(
        [{"params": [field], "lr": lr}, {"params": [paths], "lr": lock_lr}], eps=1e-9
    )
    scale = base.new_tensor(weights)
    seen, history = np.zeros(len(views), int), []
    print(
        "Finish",
        n,
        "fibers",
        steps,
        "updates, photo blur",
        round(spread, 2),
        flush=True,
    )
    for step, chosen in enumerate(camera_batches(len(views), batch, steps, rng)):
        seen[chosen] += 1
        solver.zero_grad(set_to_none=True)
        shift, strength = offsets(field, coord, shapes)
        moved = carry(paths, ribs, lock, ease)
        p = base + shift + moved
        if step and step % 24 == 0:
            optical = optical_of(p.detach().cpu().numpy())
        leaf = p.detach().flatten(0, 1).requires_grad_()
        rows, push = 0, torch.zeros_like(leaf)
        for j in chosen:
            # Each graph is released before the next one, as memory is short.
            photo = load(photos[j])
            share = views[j].get("camera_share", 1.0)
            turn = follow(leaf, edges, photo)
            (turn * scale[-1] * share / batch).backward()
            image = render(leaf, edges, radii, optical, photo, light, basis)
            # Only whole locks can widen the solid hair. The amounts of loose hair
            # must not pay for them.
            wide = widening(image, photo) * hold * share / batch
            push += torch.autograd.grad(wide, leaf, retain_graph=True)[0]
            terms = compare(image, photo, spread=spread, bias=bias)
            ((terms @ scale[:-1]) * share / batch).backward()
            terms = torch.cat((terms, turn[None]))
            rows = rows + terms.detach() / batch
        # Prefer the least change that explains the photographs.
        rough = sum(field.diff(dim=d).square().mean() for d in range(3))
        reg = 0.0006 * field.square().mean() + 0.005 * rough
        reg = reg + 2e-4 * paths.square().sum(2).mean()
        reg = reg + 6e-4 * paths.diff(n=2, dim=1).square().sum(2).mean()
        torch.autograd.backward(
            (p, moved, reg),
            (leaf.grad.view_as(p), push.view_as(p), torch.ones_like(reg)),
        )
        if step == 0:
            # Hidden locks have almost no gradient and must not random-walk.
            size = float(paths.grad.square().mean().sqrt())
            solver.param_groups[1]["eps"] = 0.25 * size
        # Settle the amounts first. Locks that move early would hide the curl.
        t = step / steps
        wake = min(1.0, max(0.12, 3 * (t - 0.15)))
        for group, rate in zip(solver.param_groups, (lr, lock_lr * wake), strict=True):
            group["lr"] = rate * (1 - 0.85 * t**2)
        solver.step()
        history.append(rows.cpu().numpy())
        if step == 0 or (step + 1) % 24 == 0:
            recent = np.mean(history[-16:], axis=0)
            print(
                "Finish",
                step + 1,
                dict(zip(LOSSES, recent.round(4).tolist(), strict=True)),
                "gains",
                strength.detach().mean((0, 1)).cpu().numpy().round(3).tolist(),
                "locks",
                round(float(bent(paths.detach()).norm(dim=2).mean()), 2),
                f"{time.monotonic() - start:.0f}s",
                flush=True,
            )
    history = np.stack(history)
    values = field.detach().cpu().numpy()
    moved = bent(paths.detach()).cpu().numpy()
    if (
        not np.isfinite(moved).all()
        or not np.isfinite(values).all()
        or not np.isfinite(history).all()
    ):
        raise FloatingPointError("Unstable finishing fit")
    window = max(1, min(16, steps // 4))
    report = {
        "steps": steps,
        "batch": batch,
        "fibers": n,
        "photo_blur_px": spread,
        "initial": dict(zip(LOSSES, history[:window].mean(0).tolist(), strict=True)),
        "final": dict(zip(LOSSES, history[-window:].mean(0).tolist(), strict=True)),
        "gains": dict(
            zip(PATTERNS, strength.detach().mean((0, 1)).cpu().tolist(), strict=True)
        ),
        "lock_shift_mm": float(np.linalg.norm(moved, axis=2).mean()),
        "hooked_locks": hooked,
        "cameras": int((seen > 0).sum()),
        "seconds": time.monotonic() - start,
    }
    return {
        "finish": values,
        "locks": paths.detach().cpu().numpy(),
        **hooks,
        "center": np.asarray(center),
        "history": history,
        "visits": seen,
    }, report


def spread_bends(points, limit, rounds=80):
    """Spread every turn beyond its limit over the stations next to it.

    `limit` is given per joint in degrees. Only the surroundings of a sharp
    turn are smoothed, so waves and curls elsewhere keep their size.
    """
    q = points.copy()
    rows = np.arange(len(q))
    for _ in range(rounds):
        over = turns(q[rows]) > limit[rows]
        sharp = over.any(1)
        rows, over = rows[sharp], over[sharp]
        if not len(rows):
            break
        near = np.pad(over.astype("f"), ((0, 0), (1, 1)))
        near = gaussian_filter1d(maximum_filter1d(near, 5, axis=1), 1.5, axis=1)
        x = q[rows]
        middle = 0.5 * (x[:, :-2] + x[:, 2:]) - x[:, 1:-1]
        x[:, 1:-1] += 0.85 * near[:, 1:-1, None] * middle
        q[rows] = x
    return q


def relax_bends(points, shift, limit=14.2, rounds=8):
    """Keep a displacement within the bend limit without giving up its shape.

    Sharp turns are first spread along the fiber. What still turns too far
    fades around that station only, since a shorter step of the whole strand
    would drop it out of its lock.
    """
    was = turns(points)
    limit = np.maximum(limit, was + 0.05)
    shift = spread_bends(points + shift, limit) - points
    weight = np.ones(points.shape[:2], "f")
    for _ in range(rounds):
        angle = turns(points + weight[..., None] * shift)
        over = angle > limit
        rows = np.flatnonzero(over.any(1))
        if not len(rows):
            break
        allowed = limit[rows]
        excess = np.where(over[rows], 1 - allowed / angle[rows].clip(allowed), 0)
        excess = np.pad((0.4 + 1.6 * excess) * over[rows], ((0, 0), (1, 1)))
        fade = maximum_filter1d(excess, 5, axis=1)
        fade = gaussian_filter1d(fade, 3.0, axis=1)
        weight[rows] *= 1 - fade.clip(0, 0.9)
    return weight[..., None] * shift


def displacement(points, rows, patterns, state):
    """Total learned motion of some fibers in mm, before any safety check."""
    arc = np.c_[np.zeros(len(points)), distances(points).cumsum(1)]
    coord = coordinates(
        torch.from_numpy(sphere_dir_to_uv(points[:, 0] - state["center"]).astype("f")),
        torch.from_numpy((arc / arc[:, -1:].clip(1e-5)).astype("f")),
    )
    field, paths = (
        torch.as_tensor(state[k], dtype=torch.float32) for k in ("finish", "locks")
    )
    ribs = torch.as_tensor(spline_basis(points.shape[1], BENDS), dtype=torch.float32)
    lock = patterns.lock[patterns.parent[rows]]
    shift = offsets(field, coord, patterns.evaluate(points, rows))[0]
    return (shift + carry(paths, ribs, lock, patterns.hold(points, rows))).numpy()


def deflect(points, shift, center):
    """Turn motion toward the head into motion along and slightly off it."""
    ray = points - center
    ray[..., 1] = ray[..., 1].clip(max=0)
    out = unit(ray)
    inward = (shift * out).sum(2, keepdims=True).clip(max=0)
    return shift - 1.15 * inward * out


def apply_finish(groom, patterns, state, host, *, chunk=4096, workers=4):
    """Move every fiber as far toward its fitted shape as the checks allow.

    Roots, radii and materials are unchanged. A fiber that would touch the
    skin, kink or bend too sharply takes a shorter step, or none.
    """
    points, radii = groom["points"], groom["radii"]
    center = state["center"]
    if "hook" in state:
        patterns = patterns.with_hooks(state)
    loose = groom.get("curly_tip", np.zeros(len(points), bool))
    taken, reached = np.zeros((2, len(points)), "f")

    def move(first):
        rows = np.arange(first, min(len(points), first + chunk))
        p = points[rows].astype("f")
        wanted = displacement(p, rows, patterns, state)
        shift = relax_bends(p, wanted)
        pending = np.arange(len(rows))
        for step in (1.0, 0.99, 0.7, 0.45, 0.25, 0.1):
            if step == 0.99:
                shift[pending] = relax_bends(
                    p[pending], deflect(p[pending], shift[pending], center)
                )
            q = p[pending] + step * shift[pending]
            q[:, 0] = p[pending, 0]
            r, face = radii[rows[pending]], groom["host"][rows[pending]]
            ok = bend_admissible(q, center, loose[rows[pending]]) & ~hairpins(q)
            ok[ok] &= ~host.bad(q[ok], r[ok], face[ok])
            points[rows[pending[ok]]] = q[ok]
            taken[rows[pending[ok]]] = step
            pending = pending[~ok]
            if not len(pending):
                break
        # Share of the fitted motion of the outer half that survives the checks.
        half = slice(p.shape[1] // 2, None)
        want = wanted[:, half]
        got = ((points[rows][:, half] - p[:, half]) * want).sum((1, 2))
        reached[rows] = got / np.square(want).sum((1, 2)).clip(1e-6)

    # Every chunk owns its rows and the contact probe releases the lock.
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(move, range(0, len(points), chunk)))
    return {
        "full": float((taken > 0.9).mean()),
        "partial": float(((taken > 0) & (taken < 0.9)).mean()),
        "kept": float((taken == 0).mean()),
        "reached": float(np.median(reached)),
    }
