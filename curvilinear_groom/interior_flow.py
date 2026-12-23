"""Orientation, masked harmonic extension and depth-stratified transport."""

import heapq

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .path_flux import layers, redistribute
from .raycast import cast
from .strand_binding import unit


def occluded_scalp(prob_hair, vis_total, views, eligible):
    """Recover low-visibility seats strictly inside anatomical permission."""
    p, v = np.asarray(prob_hair), np.asarray(vis_total)
    if views <= 0 or not np.all((v >= 0) & (v <= views) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid observed probabilities or counts")
    return np.asarray(eligible, bool) & ((p > 0.5) | (v / views < 0.1))


def sign_axes(
    x,
    axes,
    reference=(0, 1, 0),
    *,
    banks=None,
    neighbors=8,
    trials=100,
    seed=0,
    max_distance=np.inf,
):
    """Try perturbed Prim forests and retain the best all-edge dot score.

    Distinct bank labels never communicate. Reference may be one signed
    vector per node, e.g. an observed root departure or local gravity prior.
    """
    x = np.asarray(x, float)
    a = unit(np.asarray(axes, float))
    n = len(x)
    if (
        not n
        or a.shape != (n, 3)
        or trials < 1
        or neighbors < 1
        or not np.isfinite(a).all()
        or np.any(np.linalg.norm(a, axis=1) < 0.99)
    ):
        raise ValueError("Invalid graph or axes")
    ref = np.broadcast_to(reference, a.shape)
    dist, j = cKDTree(x).query(x, k=list(range(1, min(n, neighbors + 1) + 1)))
    i = np.broadcast_to(np.arange(n)[:, None], j.shape)
    take = (i != j) & (dist <= max_distance)
    if banks is not None:
        bank = np.asarray(banks)
        take &= bank[i] == bank[j]
    i, j = np.unique(np.sort(np.column_stack([i[take], j[take]]), axis=1), axis=0).T
    dot = np.sum(a[i] * a[j], axis=1)
    adjacency = [[] for _ in range(n)]
    for edge, (u, v) in enumerate(zip(i, j, strict=True)):
        flip = -1 if dot[edge] < 0 else 1
        adjacency[u].append((edge, int(v), flip))
        adjacency[v].append((edge, int(u), flip))
    rng = np.random.default_rng(seed)
    best = -np.inf
    for _ in range(trials):
        cost = 1 - abs(dot) + rng.normal(0, 0.05, len(i))
        sign = np.zeros(n, np.int8)
        for root in range(n):
            if sign[root]:
                continue
            queue = [(0.0, root, 1)]
            component = []
            while queue:
                _, u, s = heapq.heappop(queue)
                if sign[u]:
                    continue
                sign[u] = s
                component.append(u)
                for edge, v, flip in adjacency[u]:
                    if not sign[v]:
                        heapq.heappush(queue, (cost[edge], v, s * flip))
            if (sign[component, None] * a[component] * ref[component]).sum() < 0:
                sign[component] *= -1
        score = dot @ (sign[i] * sign[j])
        if score > best:
            best = score
            result = a * sign[:, None]
    return result


def harmonic(mask, fixed, values, *, rtol=1.0e-9):
    """Solve scalar or multichannel harmonic data with missing faces insulated."""
    mask = np.asarray(mask, bool)
    fixed = np.asarray(fixed, bool)
    values = np.asarray(values, float)
    if (
        mask.ndim != 3
        or not mask.any()
        or fixed.shape != mask.shape
        or values.shape[:3] != mask.shape
        or values.ndim not in (3, 4)
    ):
        raise ValueError("Expected a nonempty voxel domain and matching data")
    if (fixed & ~mask).any() or not np.isfinite(values[fixed]).all():
        raise ValueError("Invalid boundary")
    ids = np.full(mask.shape, -1, int)
    ids[mask] = np.arange(mask.sum())
    links = []
    for axis in range(3):
        grid = np.moveaxis(ids, axis, 0)
        left, right = grid[:-1], grid[1:]
        ok = (left >= 0) & (right >= 0)
        links.append(np.array([left[ok], right[ok]]))
    a, b = np.concatenate(links, axis=1)
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(mask.sum(),) * 2).tocsr()
    adj = adj + adj.T
    count, labels = connected_components(adj, directed=False)
    bound = fixed[mask]
    if len(np.unique(labels[bound])) != count:
        raise ValueError("Unanchored Neumann component")
    lap = diags(adj.sum(1).A1) - adj
    free = ~bound
    op = lap[free][:, free]
    solution = values[mask].reshape(len(bound), -1)
    if free.any():
        rhs = adj[free][:, bound] @ solution[bound]
        for channel, target in enumerate(rhs.T):
            y, status = cg(op, target, rtol=rtol, atol=1.0e-12)
            if status:
                raise ArithmeticError("Harmonic solve did not converge")
            solution[free, channel] = y
    out = np.zeros_like(values)
    out[mask] = solution.reshape(out[mask].shape)
    return out


def interior(mask, shell, axes, scalp, normals, down=(0, 1, 0)):
    """Dirichlet data are dense XYZ grids. Keep neck faces out of scalp."""
    if (shell & scalp).any():
        raise ValueError("Conflicting boundary labels")
    d = unit(np.asarray(down, float))
    n = unit(normals[scalp])
    values = np.zeros(mask.shape + (3,))
    values[shell] = unit(axes[shell])
    values[scalp] = unit(n + np.minimum(n @ d + 1, 1)[:, None] * d)
    if np.any(np.linalg.norm(values[shell | scalp], axis=1) < 0.99):
        raise ValueError("Degenerate boundary direction")
    return harmonic(mask, shell | scalp, values)


def interpolate(
    roots, paths, targets, frames=None, target_frames=None, *, leave_out=False
):
    """Interpolate root-relative paths, optionally in local row-basis frames."""
    if len(roots) < 4 or (frames is None) != (target_frames is None):
        raise ValueError("Need four guides and compatible local frames")
    if leave_out:
        if len(roots) < 5 or not np.array_equal(roots, targets):
            raise ValueError("Leave-one-out needs five aligned roots")
        distance, idx = cKDTree(roots).query(targets, k=5)
        # Coincident roots can cause a different tied index to be returned first.
        mask = idx != np.arange(len(roots))[:, None]
        keep = mask & (mask.cumsum(1) <= 4)
        distance, idx = distance[keep].reshape(-1, 4), idx[keep].reshape(-1, 4)
    else:
        distance, idx = cKDTree(roots).query(targets, k=4)
    local = paths - paths[:, :1]
    if frames is not None:
        local = local @ frames.transpose(0, 2, 1)
    samples = local[idx]
    tangents = unit(np.diff(samples, axis=2))
    a, b = np.triu_indices(4, 1)
    c = (tangents[:, a] * tangents[:, b]).sum(3).mean((1, 2)).clip(0, 1)
    alpha = np.where(c <= 0.9, 1 - 1.63 * c**5, 0.4 * (1 - c))[:, None, None]
    w = 1 / np.maximum(distance, 1.0e-12)
    mean = np.einsum("ij,ijkl->ikl", w / w.sum(1, keepdims=True), samples)
    shape = alpha * samples[:, 0] + (1 - alpha) * mean
    if frames is not None:
        shape = shape @ target_frames
    return targets[:, None] + shape


def transport_interior(host, groom, field, rng, sample):
    """In-place path exchange followed by a field-guided interior proposal."""
    return {
        "transfer": redistribute(host, groom, field, rng),
        "layers": layers(host, groom, field, rng, interior=sample),
    }


def rear_grid(host, field, seed):
    """Fitted posterior columns. No inferred constraints on the lower neck."""
    w = host.width
    origin = host.center + w * np.array([-0.50, 0, 0])
    step = w / 32
    shape = (33, int((host.height - origin[1]) / step) + 1, 48)
    grid = np.moveaxis(np.indices(shape), 0, -1) * step + origin
    xy = grid[:, :, 0, :2].reshape(-1, 2)
    ray = np.column_stack([xy, np.full(len(xy), host.v[:, 2].max() + w)])
    face, _, dist = cast(host.scene, ray, np.tile([0.0, 0.0, -1.0], (len(xy), 1)))
    z = ray[:, 2] - dist
    x = field["x"]
    candidates = np.flatnonzero(x[:, 2] > origin[2] + w * 0.25)
    neighborhoods = cKDTree(x[candidates, :2]).query_ball_point(xy, w * 0.055)
    upper = np.full(len(xy), -np.inf)
    sample = np.zeros(len(xy), int)
    for i, ids in enumerate(neighborhoods):
        if len(ids) < 5 or face[i] < 0:
            continue
        idx = candidates[ids]
        upper[i] = np.percentile(x[idx, 2], 90)
        sample[i] = idx[
            np.argmin(np.linalg.norm(x[idx] - np.r_[xy[i], upper[i]], axis=1))
        ]
    depth = grid[..., 2].reshape(len(xy), -1)
    mask = (depth >= z[:, None]) & (depth <= upper[:, None])
    mask[mask.sum(1) < 3] = False
    mask = mask.reshape(shape)
    shell = mask & ~np.roll(mask, -1, axis=2)
    shell[:, :, -1] = mask[:, :, -1]
    inner = mask & ~np.roll(mask, 1, axis=2)
    inner[:, :, 0] = mask[:, :, 0]
    scalp = inner.copy()
    valid = np.zeros(len(face), bool)
    valid[face >= 0] = host.cell[face[face >= 0]] >= 0
    scalp &= valid.reshape(shape[:2])[..., None]
    axes = np.zeros_like(grid)
    normals = np.zeros_like(grid)
    idx = sample[shell.any(2).ravel()]
    shell_xyz = grid[shell]
    if not len(idx):
        return None, {"voxels": 0, "shell": 0}
    axes[shell] = sign_axes(
        shell_xyz, field["direction"][idx], seed=seed, max_distance=step * 3
    )
    normals[scalp] = host.normals(face[scalp.any(2).ravel()])
    solution = interior(mask, shell, axes, scalp, normals)
    residual = np.zeros_like(solution)
    for axis in range(3):
        for sign in (-1, 1):
            ok = mask & np.roll(mask, sign, axis)
            np.moveaxis(ok, axis, 0)[0 if sign == 1 else -1] = False
            residual[ok] += (np.roll(solution, sign, axis) - solution)[ok]
    free = mask & ~(shell | scalp)
    stats = {
        "voxels": int(mask.sum()),
        "shell": int(shell.sum()),
        "scalp": int(scalp.sum()),
        "max_residual": float(abs(residual[free]).max(initial=0.0)),
        "trials": 100,
    }

    def sample_grid(points):
        coords = ((points - origin) / step).T
        v = np.column_stack(
            [
                map_coordinates(channel, coords, order=1)
                for channel in solution.transpose(3, 0, 1, 2)
            ]
        )
        stats.update(
            queries=len(v), supported=int((np.linalg.norm(v, axis=1) > 0.1).sum())
        )
        return v

    return sample_grid, stats
