"""Let the errors of a finished groom, found in space, decide where its hair goes.

Every training photograph is compared with a render of all the fibers. Two error
volumes follow these pictures: one for everything that differs, and one only for
loose hair that a photograph shows against the backdrop and the groom lacks. The
first scores the fibers. The second holds the curls outside the outline, whose
depth no single picture can tell.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from . import eye_scores as eye
from .error_volume import ErrorVolume, error_image, rotation, sources
from .face_frame import displace
from .fiber_finish import decode, prepare, render
from .fiber_fit import display
from .hair_splat import Probe
from .optical_depth import ease
from .photo_locks import carry, frames, middles, spread_views
from .rod_geometry import distances, turns

# Depth band in mm within which an error counts as lying on the visible hair.
BAND_MM = 3.0


def evidence(view, center, device="cpu"):
    """What the comparison needs of one photograph, at about a pixel per mm.

    Single hairs of a video never match pixel by pixel, so nothing is lost by
    looking at both pictures at this scale. Held in main memory until needed.
    """

    def send(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    rgb, mask, depth = send(view["rgb"]) / 255, send(view["matte"]), view["depth"]
    z = float((view["W"][:3, :3] @ center + view["W"][:3, 3])[2])
    px = float(view["K"][0, 0] / max(1.0, z))
    step = max(1, round(px))
    h, w = (n // step * step for n in mask.shape)
    # Skin hides hair where every pixel of a block shows it.
    depth = send(depth)[:h, :w]
    wall = F.max_pool2d(depth[None, None], step)[0, 0] + 0.45
    n = max(4, min(mask.shape) // 36)
    K = send(view["K"]).clone()
    K[:2] /= step
    sky = wall > 1e5
    # A matte loses fine hair, darkness before the backdrop still shows it.
    seen = shrink(torch.maximum(eye.soft_alpha(rgb), mask)[:h, :w], step) * sky
    return {
        "W": send(view["W"]),
        "K": K,
        "depth": wall,
        "matte": shrink(mask[:h, :w], step).half(),
        "rgb": shrink(rgb[:h, :w], step).half(),
        "backdrop": rgb[:n, :n].reshape(-1, 3).median(0).values,
        "seen": seen.half(),
        "sky": sky,
        "distance": z,
        "mm": step / px,
    }


def shrink(image, step):
    if step == 1:
        return image
    flat = image[None, None] if image.dim() == 2 else image.permute(2, 0, 1)[None]
    out = F.avg_pool2d(flat, step)[0]
    return out[0] if image.dim() == 2 else out.permute(1, 2, 0)


def end_on_skin(moments, wall):
    """Where a ray ends on skin, the skin takes the light that hair lets pass."""
    mean, spread, clear = moments.unbind(-1)
    solid = wall < 1e5
    middle = mean + clear * (wall - mean)
    wide = (1 - clear) * (spread + (mean - middle).square())
    wide = wide + clear * (wall - middle).square()
    return torch.stack(
        (
            torch.where(solid, middle, mean),
            torch.where(solid, wide, spread),
            torch.where(solid, 0.0, clear),
        ),
        -1,
    )


@dataclass
class Findings:
    """Two volumes, what more hair would change, and three numbers per fiber."""

    wrong: ErrorVolume
    missing: ErrorVolume
    score: np.ndarray
    impact: np.ndarray
    gradient: np.ndarray
    report: dict
    balance: "Balance | None" = None


class Balance:
    """What one more lock would do to the pictures, for every place around the head.

    Missing hair pulls locks outward. Behind it most photographs may show the
    backdrop, and a lock there would do more harm than good. Every cell holds the
    mean drop of the error over all photographs if hair of opacity `solid` were
    there: positive where they lack hair, negative where they show none.
    """

    def __init__(self, points, *, cell=2.0, margin=30.0, solid=0.7):
        flat = points.reshape(-1, 3)
        self.cell, self.solid, self.views = cell, solid, 0
        self.low = flat.amin(0) - margin
        size = ((flat.amax(0) + margin - self.low) / cell).ceil().int().tolist()
        axes = [torch.arange(n, device=flat.device) for n in size]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
        self.at = self.low + cell * (grid.flatten(0, 2) + 0.5)
        self.sum, self.shape = flat.new_zeros(len(self.at)), size

    def add(self, have, cam):
        """Count one photograph. Skin hides the cells behind it."""
        photo = torch.maximum(cam["seen"].float(), cam["matte"].float())
        more = have + (1 - have) * self.solid
        gain = eye.blur((have - photo).abs() - (more - photo).abs(), 1.0)
        h, w = gain.shape
        for part in torch.arange(len(self.at), device=gain.device).split(4_000_000):
            q = self.at[part] @ cam["W"][:3, :3].T + cam["W"][:3, 3]
            z = q[:, 2].clamp_min(1.0)
            u = (q[:, 0] / z * cam["K"][0, 0] + cam["K"][0, 2]).long()
            v = (q[:, 1] / z * cam["K"][1, 1] + cam["K"][1, 2]).long()
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (q[:, 2] > 1)
            u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
            ok &= z < cam["depth"][v, u]
            self.sum[part] += torch.where(ok, gain[v, u], 0.0)
        self.views += 1

    def along(self, p):
        """Mean drop of the error at every point of `p`."""
        if not hasattr(self, "table"):
            mean = self.sum / max(1, self.views)
            self.table = mean.view(*self.shape).cpu().numpy()
            self.corner = self.low.cpu().numpy()
        at = (p - self.corner) / self.cell - 0.5
        out = map_coordinates(self.table, at.reshape(-1, 3).T, order=1, mode="nearest")
        return out.reshape(p.shape[:-1])


def compare_view(image, moments, cam):
    """Error image, missing hair before the backdrop, and where rays end."""
    have, matte = image[..., 0], cam["matte"].float()
    photo = cam["rgb"].float()
    behind = torch.lerp(cam["backdrop"].expand_as(photo), photo, 1 - matte[..., None])
    rgb = display(image[..., 1:4] + (1 - have[..., None]) * decode(behind)).clamp(0, 1)
    hair = torch.maximum(have, matte)
    # Solid hair is judged by its look, everything outside by its amount.
    outside = ((0.75 - hair) / 0.3).clamp(0, 1)
    amount = [a * cam["sky"] for a in (have, cam["seen"].float())]
    halo = [eye.blur(a * outside, 1.0) for a in amount]
    error = error_image(rgb, photo, halo=halo) * (hair > 0.02)
    # A trace of darkness is noise of the video, not hair.
    lack = eye.blur(amount[1], 1.0) - eye.blur(amount[0], 1.0)
    lack = (lack - 0.03).clamp_min(0)
    return error, lack, end_on_skin(moments, cam["depth"]), rgb


def find_errors(
    groom,
    optics,
    views,
    center,
    *,
    device="cuda",
    stations=44,
    rounds=2,
    looks=220,
    count=None,
    random_seed=1511,
):
    """Render training views, fit the volumes to their errors, score all fibers.

    At most `looks` views, as far apart as possible, take part.
    """
    start = time.monotonic()
    n = len(groom["points"])
    count = count or max(256, min(60000, round(0.64 * n)))

    def send(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    base, edges, radii, optical_of = prepare(groom, stations, device)
    optical = optical_of(base)
    light, basis = send(optics["sh"]), send(optics["basis"])
    if len(views) > looks:
        views = [views[i] for i in spread_views(views, center, looks)]
    cams = [evidence(v, center) for v in views]
    cloud = send(base[:, 2:]).flatten(0, 1)
    extent = float(3 * cloud.std(0).max())
    spacing = float(np.median([c["mm"] for c in cams]))
    make = {"spacing": spacing, "seed": random_seed}
    wrong = ErrorVolume.around(cloud, count, extent, reach=6.0, **make)
    missing = ErrorVolume.around(cloud, count, extent, reach=24.0, **make)
    rng = np.random.default_rng(random_seed)
    score, impact, gradient = (torch.zeros(n, device=device) for _ in range(3))
    points = send(base)
    balance = Balance(points[::5, ::4])
    total = rounds * len(cams)
    period = max(6, round(total / 7))
    done = 0
    for turn in range(rounds):
        last = turn == rounds - 1
        for j in rng.permutation(len(cams)):
            cam = {k: send(a) if torch.is_tensor(a) else a for k, a in cams[j].items()}
            cam["sky"] = cam["sky"] > 0
            leaf = points.flatten(0, 1).clone().requires_grad_(last)
            probe = Probe()
            image = render(leaf, edges, radii, optical, cam, light, basis, probe)
            with torch.no_grad():
                error, lack, moments, _ = compare_view(image, probe.moments, cam)
            beta = BAND_MM / cam["distance"]
            rays = {"moments": moments, "wall": cam["depth"], "beta": beta}
            depth = wrong.update((cam["W"], cam["K"]), error, **rays)
            missing.update((cam["W"], cam["K"]), lack, **rays)
            done += 1
            if done % period == 0 and done < 0.85 * total:
                wrong.relocate(0.06)
                missing.relocate(0.10)
            if last:
                with torch.no_grad():
                    balance.add(image[..., 0].detach(), cam)
                probe.error = depth
                photo, matte = cam["rgb"].float(), cam["matte"].float()
                inside = (matte > 0.85).float()[..., None]
                miss = display(image[..., 1:4]) - photo
                loss = (miss.abs() * inside).mean(-1).sum() + (
                    image[..., 0] - matte
                ).abs().sum()
                loss.backward()
                own, most = probe.per_curve(n)
                score += own
                impact = torch.maximum(impact, most)
                pull = leaf.grad.view(n, -1, 3).norm(dim=2).sum(1)
                gradient += pull
    report = {
        "views": len(cams),
        "ellipsoids": count,
        "error_loss": [float(np.mean(wrong.log[k])) for k in ENDS],
        "missing_loss": [float(np.mean(missing.log[k])) for k in ENDS],
        "seconds": time.monotonic() - start,
    }
    return Findings(
        wrong,
        missing,
        *(a.cpu().numpy() for a in (score, impact, gradient)),
        report,
        balance,
    )


ENDS = (slice(0, 20), slice(-20, None))


class Room:
    """Missing hair on a grid: projected area in mm2 that every cell still lacks."""

    def __init__(
        self, volume, points, *, cell=1.5, blur=2.0, margin=30.0, samples=128, seed=4
    ):
        flat = points.reshape(-1, 3)
        self.cell, self.low = cell, flat.min(0) - margin
        self.shape = tuple(np.ceil((np.ptp(flat, 0) + 2 * margin) / cell).astype(int))
        body = volume.body
        with torch.no_grad():
            rng = torch.Generator(body.mean.device).manual_seed(seed)
            size = body.log_scale.exp()
            # Integral of the truncated falloff, nearly that of a full Gaussian.
            mass = body.log_density.exp() * size.prod(1) * (2 * np.pi) ** 1.5
            z = torch.randn(
                len(body), samples, 3, generator=rng, device=body.mean.device
            )
            turn = rotation(body.quaternion) * size[:, None]
            at = body.mean[:, None] + torch.einsum("nij,nkj->nki", turn, z)
            low = at.new_tensor(self.low)
            i = ((at - low) / cell).floor().long().flatten(0, 1)
            limit = i.new_tensor(self.shape)
            ok = ((i >= 0) & (i < limit)).all(1)
            i = (i[:, 0] * limit[1] + i[:, 1]) * limit[2] + i[:, 2]
            mass = mass[:, None].expand(-1, samples).flatten() / samples
            grid = mass.new_zeros(int(limit.prod()))
            grid.index_add_(0, i[ok], mass[ok])
        # As smooth as what is taken out later, or that would be lost in cells
        # that happened to get no sample.
        self.blur = blur / cell
        self.lack = gaussian_filter(grid.view(*self.shape).cpu().numpy(), self.blur)

    def total(self):
        return float(self.lack.sum())

    def cells(self, p):
        return (p - self.low) / self.cell - 0.5

    def density(self):
        """Lacking area per mm3."""
        return self.lack / self.cell**3

    def take(self, p, amount):
        """Fill in hair of `amount` mm2 at every point of `p`."""
        i = np.rint(self.cells(p)).astype(int)
        ok = ((i >= 0) & (i < self.shape)).all(1)
        have = np.zeros(self.shape, "f4")
        np.add.at(have, tuple(i[ok].T), np.broadcast_to(amount, len(p))[ok])
        self.lack = (self.lack - gaussian_filter(have, self.blur)).clip(0)


def curls(paths, center, rng, *, most=15.0):
    """One random curl for the end of every path, as an offset at each station.

    The end lifts off, turns over by up to half a circle and drifts sideways, as
    the tip of a wavy lock does. Its base stays where it is.
    """
    n, k, _ = paths.shape
    _, r, b = frames(paths, center)
    length = distances(paths).sum(1)
    u = np.linspace(0, 1, k)[None]
    start = 1 - (rng.uniform(18, 62, n) / length).clip(0.15, 0.75)[:, None]
    e = ((u - start) / (1 - start)).clip(0, 1)
    size = rng.uniform(0.25, 1, n)[:, None] * most
    turn = rng.uniform(1.2, 3.4, n)[:, None]
    hand = rng.choice((-1.0, 1.0), n)[:, None]
    up = size * ease(e / 0.6) * np.sin(turn * e)
    side = rng.uniform(0.1, 0.9, n)[:, None] * size * hand
    side = side * ease(e) * (0.5 - 0.5 * np.cos(turn * e))
    offset = up[..., None] * r + side[..., None] * b
    return gaussian_filter1d(offset, 3.0, axis=1, mode="nearest"), e


def raise_curls(
    groom,
    host,
    lock,
    room,
    rng,
    *,
    balance=None,
    tries=60,
    most=15.0,
    share=0.5,
    rounds=14,
    empty=0.3,
    tip=0.7,
    moved=None,
):
    """Lift the ends of whole locks into the places that lack hair.

    Every lock proposes random curls. The one that crosses most missing hair wins
    and takes up what it fills, so that the next lock looks elsewhere. A curl in
    air where all pictures show nothing costs as much as a filled one earns. With
    `balance`, every curl also has to bring the groom closer to the photographs,
    and those that do most win.
    """
    points, center = groom["points"], np.asarray(host.center, float)
    who, many = middles(points, lock)
    able = many >= 8
    if moved is not None:
        able &= ~moved
    guide = points[who].astype(float)
    n, k, _ = guide.shape
    step = distances(guide).mean(1)
    broad = 2 * np.median(groom["radii"], axis=1)[who] * many
    at = np.arange(0, k, 4)
    # Locks below others would have to pass through them.
    level = np.linalg.norm(guide - center, axis=2)
    density = room.density()
    full = density[density > 0]
    if not len(full):
        return {"curls": 0}
    toll = empty * np.percentile(full, 90)
    best, worth = np.zeros(n), np.zeros(n)
    chosen = np.zeros((n, k, 3))
    along = np.zeros((n, k))
    ready = np.flatnonzero(able)
    # A curl of thick hair does not turn tighter than about 5 mm.
    bend = np.maximum(turns(guide).max(1) + 1, np.degrees(step / 5.0)).clip(max=14.5)
    for _ in range(tries):
        offset, e = curls(guide[ready], center, rng, most=most)
        path = guide[ready][:, at] + offset[:, at]
        rise = np.linalg.norm(path - center, axis=2) - level[ready][:, at]
        value = map_coordinates(density, room.cells(path).reshape(-1, 3).T, order=1)
        value = value.reshape(path.shape[:2]) - toll
        value = (value * (rise > 1.0)).sum(1) * 4 * step[ready]
        ok = turns(guide[ready] + offset).max(1) < bend[ready]
        gain = value
        if balance is not None:
            gain = (balance.along(path) * (rise > 1.0)).sum(1) * 4 * step[ready]
        better = ok & (value > 0) & (gain > best[ready])
        best[ready[better]], worth[ready[better]] = gain[better], value[better]
        chosen[ready[better]], along[ready[better]] = offset[better], e[better]
    # Best first. Check again what is left before a lock may move.
    picked, waiting = [], np.flatnonzero(best > 0)
    waiting = waiting[np.argsort(-best[waiting])]
    limit = round(share * able.sum())
    for block in np.array_split(waiting, rounds):
        if len(picked) >= limit or not len(block):
            break
        density = room.density()
        path = guide[block][:, at] + chosen[block][:, at]
        rise = np.linalg.norm(chosen[block][:, at], axis=2) > 1.0
        value = map_coordinates(density, room.cells(path).reshape(-1, 3).T, order=1)
        value = ((value.reshape(rise.shape) - toll) * rise).sum(1) * 4 * step[block]
        good = value > 0.4 * worth[block]
        block, path, rise = block[good], path[good], rise[good]
        picked += block.tolist()
        area = broad[block] * 4 * step[block]
        room.take(path[rise], np.repeat(area[:, None], len(at), 1)[rise])
    picked = np.array(picked[:limit], int)
    use = np.zeros(n, bool)
    use[picked] = True
    rows = np.flatnonzero((lock >= 0) & use[lock.clip(0)])
    place, p = lock[rows], points[rows].astype(float)
    new = guide + chosen
    done = displace(
        groom,
        host,
        rows,
        carry(p, guide[place], new[place], center, along[place], tip=tip),
    )
    if moved is not None:
        moved |= use
    return {"curls": len(picked), "hairs": len(rows), "moved": int(done)}


def relocate_hairs(groom, host, found, lock, count, rng, *, progress=1.0, apart=0.5):
    """Turn hairs that no picture shows into company for hairs with large errors.

    A copy grows beside its source and stays in its lock. Counts stay the same.
    """
    points = groom["points"]
    normal = ~(groom["wisp"] | groom["fine"] | groom["extended"])
    poor = np.flatnonzero(normal & (found.impact < 0.02))
    poor = poor[np.argsort(found.impact[poor], kind="stable")][:count]
    allowed = normal & (lock >= 0)
    allowed[poor] = False
    source = sources(
        found.gradient, found.score, len(poor), progress, rng, allowed=allowed
    )
    if not len(source):
        return 0
    p = points[source].astype(float)
    # A steady offset across the lock, none at the shared follicle.
    way = rng.normal(0, apart, (len(p), 1, 3))
    arc = np.c_[np.zeros(len(p)), distances(p).cumsum(1)]
    q = (p + way * ease(arc / 12)[..., None]).astype(points.dtype)
    good = turns(q).max(1) < 14.9
    good[good] = ~host.bad(
        q[good], groom["radii"][source[good]], groom["host"][source[good]]
    )
    poor, source, q = poor[good], source[good], q[good]
    for value in groom.values():
        # A constant shared by all hairs is one read-only row.
        if np.ndim(value) and len(value) == len(points) and value.flags.writeable:
            value[poor] = value[source]
    points[poor] = q
    lock[poor] = lock[source]
    return len(poor)


def sculpt(groom, host, optics, views, lock, rng, *, times=3, device="cuda", **options):
    """Alternate between measuring the errors in space and moving hair there."""
    center, log = np.asarray(host.center, float), []
    moved = np.zeros(lock.max() + 1, bool)
    for turn in range(times):
        found = find_errors(groom, optics, views, center, device=device)
        room = Room(found.missing, groom["points"][::5, ::4].astype(float))
        row = {**found.report, "lack_mm2": room.total()}
        row |= raise_curls(
            groom, host, lock, room, rng, balance=found.balance, moved=moved, **options
        )
        row["left_mm2"] = room.total()
        count = round(0.03 * len(lock))
        row["relocated"] = relocate_hairs(
            groom, host, found, lock, count, rng, progress=(turn + 1) / times
        )
        print("Sculpt", turn + 1, row, flush=True)
        log.append(row)
    return log
