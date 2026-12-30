"""Trace connected guides along measured strand directions, from the part to the tips."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .config import domain
from .interior_flow import interpolate
from .raycast import cast
from .root_throat import quintic
from .strand_binding import unit


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def on_scalp(scene, x, z, top):
    """Drop vertical rays onto the host to turn (x, z) into surface points."""
    origin = np.column_stack([x, np.full(len(x), top), z])
    down = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    face, _, depth = cast(scene, origin, down)
    origin[:, 1] += np.where(face >= 0, depth, 0)
    return origin, face >= 0


def ridge(score, bend):
    """Best continuous column per row, front to back, by dynamic programming."""
    rows, width = score.shape
    total = score[0].copy()
    back = np.zeros((rows, width), int)
    columns = np.arange(width)
    span = np.arange(-2, 3)
    for r in range(1, rows):
        source = columns[:, None] + span
        prior = np.where(
            (source >= 0) & (source < width),
            total[source.clip(0, width - 1)] - bend * span**2,
            -1e9,
        )
        pick = prior.argmax(1)
        total = prior[columns, pick] + score[r]
        back[r] = source[columns, pick]
    column = int(total.argmax())
    path = [column]
    for r in range(rows - 1, 0, -1):
        column = back[r, column]
        path.append(column)
    return np.array(path[::-1])


def part_line(capture, mesh, scene, field, ids, scale=1.0):
    """Follow the visible seam where strands leave the scalp to either side.

    Right of a part the axis falls to the right, left of it to the left, so the
    product of its horizontal and vertical components changes sign there. That
    locates the seam within a few millimetres. The scalp showing through as a
    narrow line in the high views then places it.
    """
    vertices, _ = domain(mesh)
    v = mesh["vertices"][vertices]
    low, high = v.min(0), v.max(0)
    center = 0.5 * (low + high)
    crown = v[:, 1] < low[1] + 0.45 * (high[1] - low[1])
    zs = np.arange(v[crown, 2].min(), center[2] + 0.35 * (high[2] - low[2]), 2 * scale)
    xs = center[0] + np.arange(-34, 34.5, 1.0) * scale
    gx, gz = np.meshgrid(xs, zs)
    seam, hit = on_scalp(scene, gx.ravel(), gz.ravel(), low[1] - 50 * scale)
    # Signed fall of the hair just above each scalp sample.
    top = field["normal"][:, 1] < -0.35
    x, d = field["x"][top], field["direction"][top]
    fall = 2 * d[:, 0] * d[:, 1] * field["confidence"][top]
    if not len(x):
        raise ValueError("Cannot locate a part without crown observations")
    distance, near = cKDTree(x[:, [0, 2]]).query(
        seam[:, [0, 2]], k=np.arange(1, min(48, len(x)) + 1)
    )
    weight = np.exp(-((distance / (5 * scale)) ** 2))
    fall = (fall[near] * weight).sum(1) / np.maximum(weight.sum(1), 1e-9)
    fall = fall.reshape(gx.shape)
    left = np.cumsum(fall, 1) - fall
    turn = -left / len(xs)
    turn += (fall.sum(1, keepdims=True) - left - fall) / len(xs)
    turn /= np.abs(turn).max(1, keepdims=True) + 1e-9
    # Mean contrast of a thin line against its surroundings, from above.
    position = np.array([-capture.W[i][:3, 3] @ capture.W[i][:3, :3] for i in ids])
    height = -unit(position - center)[:, 1]
    chosen = np.asarray(ids)[np.argsort(-height)[: max(4, len(ids) // 10)]]
    chosen = [i for i in chosen if height[list(ids).index(i)] > 0.3]
    line = np.zeros(gx.shape)
    for i in chosen:
        W, K = capture.W[i], capture.K[i]
        gray = cv2.cvtColor(capture.frames[i], cv2.COLOR_RGB2GRAY).astype("f4")
        gray = np.log(gray + 8)
        detail = cv2.GaussianBlur(gray, (0, 0), 1.3) - cv2.GaussianBlur(gray, (0, 0), 9)
        q = (seam @ W[:3, :3].T + W[:3, 3]) @ K.T
        uv = np.float32(q[:, :2] / q[:, 2:]) - 0.5
        value = cv2.remap(detail, uv[:, :1], uv[:, 1:], cv2.INTER_LINEAR)
        line += value.reshape(gx.shape) / len(chosen)
    auxiliary = False
    if getattr(capture, "stills", ()):
        from .root_windows import part_contrast

        signal, support = part_contrast(capture.stills, scene, seam, hit, scale)
        gain = (0.38 if chosen else 1.0) * support.reshape(gx.shape)
        line += gain * (np.clip(signal.reshape(gx.shape), -0.7, 0.7) - line)
        auxiliary = bool(np.any(gain))
    # Flat hair over the crown barely tilts, so its slope only breaks ties. The
    # seam is brighter than dark hair and darker than fair hair. Try both.
    prior = 0.12 * turn - 0.1 * ((gx - center[0]) / (34 * scale)) ** 2
    prior[~hit.reshape(gx.shape)] = -9
    paths = [
        ridge(prior + 2 * np.clip(sign * line, -0.3, 0.6), 0.03) for sign in (1, -1)
    ]
    rows = np.arange(len(zs))
    marks = [sign * line[rows, q] for sign, q in zip((1, -1), paths, strict=True)]
    best = int(marks[1].mean() > marks[0].mean())
    path, seen = paths[best], gaussian_filter1d(marks[best], 2)
    x = gaussian_filter1d(xs[path], 1.4, mode="nearest")
    # The part ends where the scalp line fades out.
    lit = seen > 0.3 * np.percentile(seen, 85)
    end = seam_extent(lit) if chosen or auxiliary else len(zs) - 1
    keep = slice(0, end + 1)
    return np.column_stack([zs[keep], x[keep]])


def seam_extent(lit):
    """Stop at the first sustained loss of contrast after a visible part."""
    n = len(lit)
    hits = np.flatnonzero(lit & (np.arange(n) > n // 4))
    if not len(hits):
        return n - 1
    # Keep continuity through a local crossing, ignore isolated rear highlights.
    breaks = np.flatnonzero(np.diff(hits) > max(3, n // 12))
    return int(hits[breaks[0]] if len(breaks) else hits[-1])


def farthest(points, count, rng):
    """Even coverage of the hair surface, crown included."""
    chosen = [int(rng.integers(len(points)))]
    distance = np.full(len(points), np.inf)
    for _ in range(count - 1):
        delta = points - points[chosen[-1]]
        distance = np.minimum(distance, np.einsum("ij,ij->i", delta, delta))
        chosen.append(int(distance.argmax()))
    return np.array(chosen)


class Tracer:
    """Advance along the local consensus of signless axes on the visible layer."""

    def __init__(self, field, scale, body):
        self.x = field["x"].astype(float)
        self.d = field["direction"].astype(float)
        self.n = field["normal"].astype(float)
        self.c = field["confidence"].astype(float) + 0.03
        if len(self.x) < 20 or len(body) < 12:
            raise ValueError("Too few hair samples for supported tracing")
        self.tree = cKDTree(self.x)
        self.reach = 2.4 * scale
        self.step = 2.0 * scale
        # Every hair splat, for gaps where no photograph resolved a direction.
        self.body = cKDTree(body)

    def drift(self, p):
        """Offset to the middle of the hair around each point, and its distance."""
        distance, near = self.body.query(p, k=12, workers=8)
        return self.body.data[near].mean(1) - p, distance[:, 0]

    def __call__(self, p, heading, normal):
        distance, near = self.tree.query(p, k=20, workers=8)
        # Widen the search where few directions were resolved.
        reach = np.clip(0.8 * distance[:, 5:6], self.reach, 2.5 * self.reach)
        weight = np.exp(-((distance / reach) ** 2)) * self.c[near]
        # A sheet of hair facing the other way is a different layer.
        weight *= np.clip((self.n[near] * normal[:, None]).sum(2) + 0.2, 0, 1)
        axis = self.d[near]
        along = (axis * heading[:, None]).sum(2)
        # Axes across the heading say nothing about where this strand goes.
        weight *= np.clip((abs(along) - 0.25) / 0.35, 0, 1)
        total = weight.sum(1)
        mean = (axis * (weight * np.sign(along))[..., None]).sum(1)
        coherence = np.linalg.norm(mean, axis=1) / np.maximum(total, 1e-12)
        facing = unit((self.n[near] * weight[..., None]).sum(1) + 1e-9 * normal)
        middle = (self.x[near] * weight[..., None]).sum(1) / np.maximum(
            total[:, None], 1e-12
        )
        offset = middle - p
        depth = (offset * facing).sum(1, keepdims=True) * facing
        # Free to slide across a lock, held once it starts to leave the hair.
        side = offset - (offset * heading).sum(1, keepdims=True) * heading - depth
        hold = ease((distance[:, :1] - 0.5 * self.reach) / (1.5 * self.reach))
        alive = (distance[:, 0] < 4 * self.step) & (total > 1e-4) & (coherence > 0.55)
        return unit(mean + 1e-9 * heading), facing, depth + hold * side, alive


def trace(tracer, seeds, length, coast=45.0):
    """Follow each seed both ways, to the end of the hair.

    Locks separate towards the tips and measured directions thin out. A line may
    coast through such a gap for up to `coast` mm while it stays inside hair.
    """
    steps = int(np.ceil(length / tracer.step))
    patience = int(np.ceil(coast * tracer.reach / 2.4 / tracer.step))
    halves = []
    for sign in (-1, 1):
        p = tracer.x[seeds].copy()
        heading = sign * tracer.d[seeds]
        normal = tracer.n[seeds].copy()
        alive = np.ones(len(p), bool)
        idle = np.zeros(len(p), int)
        path, faces = [], []
        for _ in range(steps):
            axis, facing, shift, ok = tracer(p, heading, normal)
            pull, near = tracer.drift(p)
            pull -= (pull * heading).sum(1, keepdims=True) * heading
            idle += ~ok
            alive &= ok | ((idle <= patience) & (near < 2 * tracer.step))
            if not alive.any():
                break
            facing = np.where(ok[:, None], facing, normal)
            axis = np.where(ok[:, None], axis, unit(heading + 0.04 * pull))
            shift = np.where(ok[:, None], shift, 0.5 * pull)
            heading = np.where(
                alive[:, None], unit(0.45 * heading + 0.55 * axis), heading
            )
            normal = np.where(alive[:, None], unit(normal + facing), normal)
            p = np.where(alive[:, None], p + heading * tracer.step + 0.4 * shift, p)
            path.append(np.where(alive[:, None], p, np.nan))
            faces.append(normal.copy())
        halves.append((np.array(path), np.array(faces)))
    lines = []
    for i, s in enumerate(seeds):
        parts, sides = [], []
        for path, faces in halves:
            n = int(np.isfinite(path[:, i, 0]).sum()) if len(path) else 0
            parts.append(path[:n, i] if n else np.empty((0, 3)))
            sides.append(faces[:n, i] if n else np.empty((0, 3)))
        lines.append(
            (
                np.vstack([parts[0][::-1], tracer.x[s : s + 1], parts[1]]),
                np.vstack([sides[0][::-1], tracer.n[s : s + 1], sides[1]]),
            )
        )
    return lines


def orient(lines, seam, minimum, scale=1.0):
    """Point every line away from the part and drop what lies beyond its crossing.

    A line also ends where it has climbed well above its lowest point, which is a
    path that turned round at the hem and not a strand.
    """
    tree = cKDTree(seam)
    result = []
    for p, n in lines:
        if len(p) < 4:
            continue
        distance = tree.query(p)[0]
        if distance[0] > distance[-1]:
            p, n, distance = p[::-1], n[::-1], distance[::-1]
        # Start from the closest approach to the seam, searched on the root side.
        start = int(distance[: max(2, 2 * len(p) // 3)].argmin())
        # Skip a run alongside the seam. It belongs to the scalp line.
        beside = distance[start:] < distance[start] + 3 * scale
        start += int(np.argmin(np.r_[beside, False])) - 1
        rise = np.maximum.accumulate(p[start:, 1]) - p[start:, 1]
        climbed = np.flatnonzero(rise > 25 * scale)
        end = start + int(climbed[0]) if len(climbed) else len(p)
        if len(climbed):
            end = start + int(p[start:end, 1].argmax()) + 1
        p, n = p[start:end], n[start:end]
        if len(p) > 3 and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > minimum:
            result.append((p, n))
    return result


def graft(lines, scalp, scale):
    """Extend locks that emerge from under others along the lock that covers them."""
    gap = np.array([scalp.tree.query(p[0])[0] for p, _ in lines])
    # Full hair rides several centimetres above the crown. Elsewhere a lock that
    # starts away from the skin has come out from under another one.
    crown = np.array([p[0, 1] < scalp.config.tuft_y for p, _ in lines])
    done = gap < np.where(crown, 52, 14) * scale
    for _ in range(4):
        if done.all() or not done.any():
            break
        ids = np.flatnonzero(done)
        points = np.vstack([lines[i][0] for i in ids])
        owner = np.repeat(ids, [len(lines[i][0]) for i in ids])
        station = np.concatenate([np.arange(len(lines[i][0])) for i in ids])
        axis = np.vstack([unit(np.gradient(lines[i][0], axis=0)) for i in ids])
        tree = cKDTree(points)
        fresh = []
        for i in np.flatnonzero(~done):
            p, n = lines[i]
            heading = unit(p[min(6, len(p) - 1)] - p[0])
            distance, near = tree.query(p[0], k=40, distance_upper_bound=16 * scale)
            near = near[np.isfinite(distance)]
            if not len(near):
                continue
            cost = np.linalg.norm(points[near] - p[0], axis=1) / scale
            cost += 30 * np.clip(0.93 - axis[near] @ heading, 0, 1)
            cost += 60 * (station[near] < 3)
            best = near[cost.argmin()]
            if axis[best] @ heading < 0.7 or cost.min() > 22:
                continue
            j, k = owner[best], station[best]
            up, side = lines[j][0][:k], lines[j][1][:k]
            if len(up) < 3:
                continue
            shift = p[0] - lines[j][0][k]
            arc = np.linalg.norm(np.diff(lines[j][0][: k + 1], axis=0), axis=1)
            remaining = np.cumsum(arc[::-1])[::-1]
            fade = ease(1 - remaining / (70 * scale))[:, None]
            # Tuck the hidden run just beneath the lock it follows.
            tuck = 1.5 * scale * ease(remaining / (30 * scale))[:, None]
            tuck = tuck * ease(np.arange(k) / 12)[:, None]
            joined = np.vstack([up + shift * fade - side * tuck, p])
            fresh.append((i, (joined, np.vstack([side, n]))))
        if not fresh:
            break
        for i, line in fresh:
            lines[i] = line
            done[i] = True
    return [line for line, ok in zip(lines, done, strict=True) if ok]


def root(scalp, lines, seam, scale, stations):
    """Seat each line on the scalp, leaving along the surface at a shallow angle."""
    from .hair_fit import resample

    curves, hosts = [], []
    axis = np.interp(scalp.centers[scalp.eligible, 2], seam[:, 2], seam[:, 0])
    side = np.sign(scalp.centers[scalp.eligible, 0] - axis)
    top = scalp.centers[scalp.eligible, 1] < scalp.config.tuft_y
    front = scalp.centers[scalp.eligible, 2] < seam[-1, 2]
    trees = {}
    for s in (-1, 1):
        ids = np.flatnonzero((side == s) | ~top | ~front)
        trees[s] = (cKDTree(scalp.centers[scalp.eligible[ids]]), ids)
    for p, _ in lines:
        p = gaussian_filter1d(p, 1.0, axis=0, mode="nearest")
        ahead = p[min(9, len(p) - 1)]
        s = np.sign(ahead[0] - np.interp(ahead[2], seam[:, 2], seam[:, 0])) or 1
        heading = unit(p[min(5, len(p) - 1)] - p[0])
        tree, ids = trees[s]
        # Step back up the lock so it can climb to its layer at a low angle.
        gap = scalp.tree.query(p[0])[0]
        _, k = tree.query(p[0] - heading * max(4 * scale, 1.3 * gap))
        if gap > 54 * scale:
            continue
        face = scalp.eligible[ids[k]]
        base, normal = scalp.centers[face], scalp.normal[face]
        # Join a few stations downstream so the lift has room to settle.
        arc = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        reach = np.clip(0.5 * np.linalg.norm(p[0] - base), 5 * scale, 26 * scale)
        j = min(int(np.searchsorted(arc, reach)), len(p) - 4)
        if j < 0:
            continue
        chord = np.linalg.norm(p[j] - base)
        flat = p[j] - base
        flat = unit(flat - normal * (flat @ normal))
        leave = unit(flat + 0.5 * normal)
        arrive = unit(p[min(j + 2, len(p) - 1)] - p[max(j - 1, 0)])
        t = np.linspace(0, 1, 9, endpoint=False)[:, None]
        stub = quintic(base, p[j], leave * chord, arrive * chord, 0.0, 0.0, t)
        curves.append(resample(np.vstack([stub, p[j:]]), stations))
        hosts.append(face)
    if len(curves) < 2:
        raise ValueError("Not enough attached guides")
    return np.array(curves), np.array(hosts)


def bare(capture, scalp, curves, views):
    """Stations that several cameras show in front of clear skin or backdrop."""
    from .hair_volume import observable, project

    against, seen = np.zeros((2, *curves.shape[:2]))
    for i in views:
        W, K = capture.W[i], capture.K[i]
        hair = cv2.dilate(capture.observation(i)[1], np.ones((7, 7), "u1"))
        h, w = hair.shape
        uv, depth = project(curves, W, K)
        u, v = np.floor(uv).astype(int).transpose(2, 0, 1)
        visible = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = u.clip(0, w - 1), v.clip(0, h - 1)
        visible &= observable(capture, W, curves)
        # A stray on the face can sit just under the skin. Count it all the same.
        skin = scalp.zbuffer(W, K, (h, w), hair)[v, u]
        visible &= depth < skin + 8 * scalp.config.scale
        seen += visible
        against += visible & (hair[v, u] < 0.25)
    return (seen >= 0.15 * len(views)) & (against > 0.25 * seen)


def trim(curves, exposed, minimum):
    """End each guide where it leaves the photographed hair. Drop early leavers."""
    from .hair_fit import resample

    curves = curves.copy()
    n = curves.shape[1]
    run = exposed[:, :-2] & exposed[:, 1:-1] & exposed[:, 2:]
    kept = np.ones(len(curves), bool)
    for i in np.flatnonzero(run.any(1)):
        end = int(run[i].argmax())
        path = curves[i, : end + 1]
        reach = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        kept[i] = end > 5 and reach > minimum
        if kept[i]:
            curves[i] = resample(path, n)
    return curves, kept


def carry(curves, scale, reach=12.0):
    """Continue locks that stop partway along hair that runs on without them.

    A trace can lose its direction in the middle of a lock, or be cut where one
    view disagrees with the rest. A guide that would more than double in length
    by going on with its neighbours was cut short. Shorter layers end near the
    ends of the hair around them and stay as they are.
    """
    from .hair_fit import resample

    n = curves.shape[1]
    edges = np.linalg.norm(np.diff(curves, axis=1), axis=2)
    arc = np.pad(edges.cumsum(1), ((0, 0), (1, 0)))
    length = arc[:, -1]
    left = (length[:, None] - arc).ravel()
    points = curves.reshape(-1, 3)
    axis = unit(np.gradient(curves, axis=1)).reshape(-1, 3)
    result = curves.copy()
    found = cKDTree(points).query_ball_point(curves[:, -1], reach * scale)
    for i, near in enumerate(found):
        near = np.asarray(near)
        # Others that stop here too may have been cut short by the same cause.
        near = near[(near // n != i) & (left[near] > 20 * scale)]
        # The last stations bend with whatever stopped the trace.
        heading = unit(curves[i, -3] - curves[i, n // 2])
        agree = axis[near] @ heading
        near, agree = near[agree > 0.6], agree[agree > 0.6]
        far = left[near] > max(length[i], 60 * scale)
        if np.unique(near // n).size < 3 or far.mean() < 0.5:
            continue
        near, agree = near[far], agree[far]
        cost = np.linalg.norm(points[near] - curves[i, -1], axis=1) / scale
        best = near[(cost + 30 * (1 - agree)).argmin()]
        onward = curves[best // n, best % n + 1 :]
        gone = np.linalg.norm(onward - points[best], axis=1)
        fade = ease(1 - gone / (70 * scale))[:, None]
        shift = curves[i, -1] - points[best]
        result[i] = resample(np.vstack([curves[i], onward + shift * fade]), n)
    return result


def distinct(curves, radius):
    """Keep one of each group of lines that merged onto the same path."""
    pick = np.linspace(0, curves.shape[1] - 1, 12).round().astype(int)
    path = curves[:, pick].reshape(len(curves), -1)
    pairs = cKDTree(path).query_pairs(radius * np.sqrt(12), output_type="ndarray")
    kept = np.ones(len(curves), bool)
    for i, j in pairs[np.lexsort(pairs.T[::-1])]:
        if kept[i]:
            kept[j] = False
    return kept


def seed(scalp, field, splats, count, capture, views, seed=42):
    """Guides for every visible lock, in the archive format of the stroke lift."""
    if type(count) is not int or not 2 <= count <= 4096:
        raise ValueError("Invalid guide count")
    scale = scalp.config.scale
    rng = np.random.default_rng(seed)
    body = np.asarray(splats["x"], float)
    solid = np.asarray(splats["opacity"]).ravel()
    body = body[solid >= np.quantile(solid, 0.3)]
    # The bright scalp line reads as a strand along the part. Leave it out.
    x = field["x"]
    aside = np.abs(x[:, 0] - np.interp(x[:, 2], *scalp.part.T)) > 5 * scale
    aside |= (x[:, 1] > scalp.config.tuft_y) | (x[:, 2] > scalp.part[-1, 0])
    field = {k: v[aside] if len(v) == len(x) else v for k, v in field.items()}
    tracer = Tracer(field, scale, body)
    strong = np.flatnonzero(
        field["confidence"] > np.quantile(field["confidence"], 0.25)
    )
    if not len(strong):
        strong = np.arange(len(field["x"]))
    knots = np.linspace(scalp.part[0, 0], scalp.part[-1, 0], 48)
    line, _ = on_scalp(
        scalp.scene,
        np.interp(knots, *scalp.part.T),
        knots,
        scalp.v[:, 1].min() - 50 * scale,
    )
    span = np.ptp(field["x"][:, 1])
    # Lines converge into the main waves. Later rounds seed what is still bare.
    lines, open_ = [], rng.permutation(strong)[:24000]
    for share in (0.5, 0.25, 0.25):
        amount = min(int(np.ceil(share * count)), len(open_))
        if amount < 2:
            break
        chosen = open_[farthest(tracer.x[open_], amount, rng)]
        fresh = trace(tracer, chosen, 1.4 * span)
        lines += orient(fresh, line, 25 * scale, scale)
        if not lines:
            open_ = np.setdiff1d(open_, chosen)
            continue
        covered = cKDTree(np.vstack([p for p, _ in lines]))
        open_ = open_[covered.query(tracer.x[open_])[0] > 3 * scale]
    traced = len(lines)
    if not lines:
        raise ValueError("No coherent paths reach the scalp")
    lines = graft(lines, scalp, scale)
    longest = max(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p, _ in lines)
    stations = int(np.clip(np.ceil(longest / (7 * scale)), 36, 96))
    curves, host = root(scalp, lines, line, scale, stations)
    curves, kept = trim(curves, bare(capture, scalp, curves, views), 40 * scale)
    curves, host = curves[kept], host[kept]
    for reach in (12.0, 20.0, 30.0):
        curves = carry(curves, scale, reach)
    # Pull only unsupported interior stations toward coherent nearby paths.
    # Crossing layers keep the nearest path. Never displace an attached root.
    if len(curves) >= 5:
        bank = np.sign(curves[:, 0, 0] - np.interp(curves[:, 0, 2], *scalp.part.T))
        for side in (-1, 1):
            ids = np.flatnonzero(bank == side)
            if len(ids) < 5:
                continue
            paths = curves[ids]
            holes = tracer.tree.query(paths)[0] > 5 * scale
            holes[:, :2] = False
            if holes.any():
                blend = interpolate(paths[:, 0], paths, paths[:, 0], leave_out=True)
                delta = blend - paths
                delta *= np.minimum(
                    1.0, scale / np.maximum(np.linalg.norm(delta, axis=2), 1e-8)
                )[..., None]
                curves[ids] += (
                    gaussian_filter1d(holes.astype(float), 1.2, axis=1)[..., None]
                    * delta
                )
                curves[ids, :2] = paths[:, :2]
    single = distinct(curves, 2.0 * scale)
    curves, host = curves[single], host[single]
    gray = np.full(len(curves), 0.4)
    if "rgb" in splats:
        index = cKDTree(splats["x"]).query(curves[:, ::3])[1]
        gray = np.median(splats["rgb"][index].mean(2), 1).clip(0.08, 0.8)
    print(
        {
            "seeds": count,
            "traced": traced,
            "rooted": len(kept),
            "over_bare_skin": int((~kept).sum()),
            "kept": len(curves),
        },
        flush=True,
    )
    # Width follows spacing, so the guides together tile the hair.
    spacing = np.sqrt(4 * np.pi * (0.75 * 100 * scale) ** 2 / len(curves))
    return {
        "curves": curves,
        "host": host,
        "gray": gray,
        "width": np.full(len(curves), np.clip(0.22 * spacing, 1.2, 3.7 * scale)),
        "confidence": np.ones(len(curves)),
        "view": np.full(len(curves), -1),
    }
