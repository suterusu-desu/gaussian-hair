"""Clean-room PyTorch curvilinear splats, after Shramko et al., arXiv:2611.12716v2.

Use either a midpoint pinhole scale or gsplat's projected transverse variance
and arc-length measure (supplement S2.4, S2.6), with a fixed fourth-order
compact kernel or a Gaussian. No separate end caps, external KNN or learned
priors. Constant-depth collinear subdivision preserves optical mass.
"""

import math

import torch


def _beta_integral(x):
    # Integral of (1-x^2)^4 over the compact support.
    x = x.clamp(-1, 1)
    z = x.square()
    return x * (1 + z * (-4 / 3 + z * (6 / 5 + z * (-4 / 7 + z / 9))))


def convolution(pixel, a, b, width, kernel="gaussian"):
    """Unit-mass segment measure convolved with a peak-one kernel.

    width is Gaussian sigma or compact support radius. Multiply by physical
    edge mass to get optical depth. Handle a view parallel to the shaft by
    the midpoint limit, including gradients with respect to both ends.
    """
    v = b - a
    q = pixel - a
    length = torch.linalg.vector_norm(v, dim=-1)
    small = length < 1.0e-3 * width
    safe = torch.where(small, width, length)
    along = (q * v).sum(-1) / safe
    cross = q[..., 0] * v[..., 1] - q[..., 1] * v[..., 0]
    perpendicular2 = (cross / safe).square()
    limit2 = (q - v * 0.5).square().sum(-1) / width.square()
    if kernel == "gaussian":
        scale = math.sqrt(2) * width
        area = torch.erf((length - along) / scale) + torch.erf(along / scale)
        integral = math.sqrt(math.pi / 2) * width * area / safe
        value = integral * torch.exp(-0.5 * perpendicular2 / width.square())
        return torch.where(small, torch.exp(-0.5 * limit2), value)
    if kernel == "beta":
        h = (1 - perpendicular2 / width.square()).clamp_min(0)
        chord = width * h.clamp_min(1.0e-10).sqrt()
        area = _beta_integral((length - along) / chord) + _beta_integral(along / chord)
        value = h**4 * chord * area / safe
        return torch.where(small, (1 - limit2).clamp_min(0) ** 4, value.clamp_min(0))
    raise ValueError("Expected gaussian or beta")


def composite(index, depth, tau, features, size):
    """Front-to-back compositing of unordered pixel hits into premultiplied features."""
    by_depth = depth.argsort()
    order = by_depth[index[by_depth].argsort(stable=True)]
    idx, thickness = index[order], tau[order]
    # Double prefix sums avoid cancellation over millions of sparse hits.
    prefix = torch.cat([tau.new_zeros(1), thickness.double().cumsum(0)])[:-1]
    start = torch.ones_like(idx)
    start[1:] = (idx[1:] != idx[:-1]).long()
    local = prefix - prefix[start.bool()][start.cumsum(0) - 1]
    weight = torch.exp(-local.to(tau.dtype)) * -torch.expm1(-thickness)
    result = features.new_zeros((size, features.shape[-1]))
    return result.index_add_(0, idx, features[order] * weight[:, None])


class Probe:
    """Side outputs of one rasterizer pass.

    The forward pass fills `moments` with expected depth, depth variance and final
    transmittance per pixel. A caller may then set an `error` image. The backward
    pass fills `score` per segment: the error summed under its blending weight, and
    the largest blending weight that it has in any pixel.
    """

    def __init__(self):
        self.moments = self.error = self.score = None
        self.segments = 0

    def per_curve(self, count):
        """Error sums and largest weights of `count` curves of equal length."""
        score = self.score.view(count, -1, 2)
        return score[..., 0].sum(1), score[..., 1].amax(1)


@torch.no_grad()
def witness(probe, index, depth, tau, edge, count, shape):
    """Reference of the side outputs. The scores do not wait for a backward pass."""
    order = depth.argsort()
    order = order[index[order].argsort(stable=True)]
    idx, thickness = index[order], tau[order].double()
    prefix = torch.cat([thickness.new_zeros(1), thickness.cumsum(0)])[:-1]
    start = torch.ones_like(idx)
    start[1:] = (idx[1:] != idx[:-1]).long()
    local = prefix - prefix[start.bool()][start.cumsum(0) - 1]
    weight = torch.exp(-local) * -torch.expm1(-thickness)
    z = depth[order].double()

    def total(value):
        return value.new_zeros(shape[0] * shape[1]).index_add_(0, idx, value)

    alpha = total(weight)
    mean = total(weight * z) / alpha.clamp_min(1e-30)
    spread = total(weight * (z - mean[idx]).square()) / alpha.clamp_min(1e-30)
    probe.moments = torch.stack((mean, spread, 1 - alpha), 1).view(*shape, 3).to(tau)
    probe.segments, owner = count, edge[order]
    probe.score = tau.new_zeros((count, 2))
    if probe.error is not None:
        value = (weight * probe.error.flatten()[idx]).to(tau)
        probe.score[:, 0].index_add_(0, owner, value)
    probe.score[:, 1].scatter_reduce_(0, owner, weight.to(tau), "amax")


@torch.no_grad()
def _footprint(a, b, extent, height, width):
    low = (torch.minimum(a, b) - extent[:, None]).floor().long()
    high = (torch.maximum(a, b) + extent[:, None]).ceil().long()
    limit = low.new_tensor([width, height])
    low = torch.minimum(low.clamp_min(0), limit)
    high = torch.minimum(high.clamp_min(0), limit)
    spans = high - low
    size = spans.prod(1)
    edge = torch.arange(len(size), device=size.device).repeat_interleave(size)
    lane = torch.arange(len(edge), device=size.device) - (size.cumsum(0) - size)[edge]
    x, y = low[edge].unbind(1)
    stride = spans[edge, 0]
    x = x + lane % stride
    y = y + lane // stride
    return edge, x + width * y, torch.stack([x, y], 1).to(a.dtype) + 0.5


def projected_nodes(camera, K, image_size, sigma, projection):
    """Pinhole reference or gsplat's differentiable Gaussian projection.

    Only project the knot means and covariance via gsplat. Accumulation uses
    the continuous segment integral below, not overlapping point splats.
    """
    if not (torch.isfinite(camera).all() and (camera[..., 2] > 0).all()):
        raise ValueError("Expected finite curves in front of the camera")
    if projection == "pinhole":
        p = camera @ K.T
        return p[..., :2] / p[..., 2:], None
    if projection != "gsplat":
        raise ValueError("Unknown projection backend")
    from gsplat.cuda._torch_impl import _persp_proj

    h, w = image_size
    n, s, _ = camera.shape
    unit = torch.eye(3, dtype=camera.dtype, device=camera.device)
    cov = (sigma.square()[:, None, None, None] * unit).expand(n, s, 3, 3)
    uv, pixel_cov = _persp_proj(
        camera.reshape(1, -1, 3), cov.reshape(1, -1, 3, 3), K[None], w, h
    )
    return uv.reshape(n, s, 2), pixel_cov.reshape(n, s, 2, 2)


@torch.no_grad()
def _hit_depth(pixel, edge, a, b, za, zb, midpoint, mode):
    """Choose one depth per footprint hit for hard occlusion and sorting.

    The closest point on the projected segment interpolates inverse depth.
    Convert its screen fraction to an actor-space fraction before lerping Z.
    A segment projected end-on has no screen ordering, so retain its midpoint.
    These discrete decisions have no backward path. The convolution still
    differentiates both endpoints and the projected width.
    """
    if mode == "midpoint":
        return midpoint[edge]
    if mode != "perspective":
        raise ValueError("Unknown depth mode")
    direction = b - a
    length2 = direction.square().sum(1)
    along = ((pixel - a[edge]) * direction[edge]).sum(1)
    t = (along / length2.clamp_min(1e-9)[edge]).clamp(0, 1)
    z0, z1 = za[edge], zb[edge]
    fraction = t * z0 / torch.lerp(z1, z0, t)
    depth = torch.lerp(z0, z1, fraction)
    return torch.where(length2[edge] > 1e-9, depth, midpoint[edge])


def render(
    curves,
    W,
    K,
    image_size,
    sigma,
    strength,
    gray,
    kernel="gaussian",
    zbuffer=None,
    *,
    projection="pinhole",
    depth_mode="perspective",
):
    """Render alpha, gray and double-angle tangent via a pinhole camera.

    curves [B,S,3], sigma [B] and center points share actor units. strength
    [B] gives reference optical depth at the axis of a broadside long edge.
    The screen prefilter has variance 0.1 px² for a Gaussian and 0.3 px² for
    the compact profile, whose support radius sqrt(12)*sigma matches moments.
    Depth is sampled on the projected centerline per hit, not integrated
    through the kernel. Use "midpoint" only to reproduce older guide fits.
    """
    camera = curves @ W[:3, :3].T + W[:3, 3]
    if not (
        (sigma > 0).all()
        and (strength >= 0).all()
        and torch.isfinite(sigma + strength).all()
    ):
        raise ValueError("Invalid fiber width or strength")
    uv, cov = projected_nodes(camera, K, image_size, sigma, projection)
    owner = torch.arange(len(curves), device=curves.device).repeat_interleave(
        curves.shape[1] - 1
    )
    return rasterize(
        (uv[:, :-1].reshape(-1, 2), uv[:, 1:].reshape(-1, 2)),
        (camera[:, :-1, 2].flatten(), camera[:, 1:, 2].flatten()),
        None if cov is None else 0.5 * (cov[:, :-1] + cov[:, 1:]).reshape(-1, 2, 2),
        torch.linalg.vector_norm(curves.diff(dim=1), dim=-1).flatten(),
        K,
        image_size,
        sigma[owner],
        strength[owner],
        gray[owner],
        kernel,
        zbuffer,
        depth_mode=depth_mode,
    )


def rasterize(
    ends,
    depths,
    footprint,
    lengths,
    K,
    image_size,
    sigma,
    strength,
    gray,
    kernel="gaussian",
    zbuffer=None,
    *,
    depth_mode="perspective",
    softening=1e-9,
    mip_variance=None,
    backend="auto",
    appearance=None,
    probe=None,
):
    """Composite independent projected segments with per-segment attributes.

    `softening` in px² fades the direction of segments too short to have one.
    A FiberLight appearance supplies linear segment radiance in place of gray.
    A `probe` collects depth moments and scores of the segments.
    """
    h, w = image_size
    a, b = ends
    za, zb = depths
    z = 0.5 * (zb + za)
    scale = torch.sqrt(K[0, 0] * K[1, 1]) / z
    s = scale * sigma
    dx, dy = (b - a).unbind(1)
    if footprint is not None:
        # Use the projected variance transverse to each segment. A point
        # viewed end-on uses the mean eigenvalue, without a singular tangent.
        normal = torch.stack((-dy, dx), 1)
        n2 = normal.square().sum(1)
        transverse = torch.einsum("ni,nij,nj->n", normal, footprint, normal)
        isotropic = footprint.diagonal(dim1=1, dim2=2).mean(1)
        s = (
            torch.where(n2 > 1e-9, transverse / n2.clamp_min(1e-9), isotropic)
            .clamp_min(1e-12)
            .sqrt()
        )
    if kernel not in ("gaussian", "beta") or backend not in ("auto", "tiles", "torch"):
        raise ValueError("Invalid footprint or rasterizer")
    filtered2 = s.square() + (0.3 if kernel == "beta" else 0.1)
    if mip_variance is not None:
        filtered2 = filtered2 + scale.square() * mip_variance
    radius = filtered2.sqrt()
    norm = math.sqrt(2 * math.pi)
    cutoff = 6 * radius
    if kernel == "beta":
        radius = radius * math.sqrt(12)
        cutoff = radius
        norm = math.sqrt(12) * 256 / 315
    mass = strength * lengths * scale * s / (norm * filtered2)
    denominator = (dx.square() + dy.square() + softening).clamp_min(1e-9)
    features = torch.cat(
        (
            torch.ones_like(z[:, None]),
            z[:, None] if appearance is not None else gray.reshape(len(z), -1),
            ((dx.square() - dy.square()) / denominator)[:, None],
            (2 * dx * dy / denominator)[:, None],
        ),
        1,
    )
    if backend == "tiles" or (
        backend == "auto"
        and depth_mode == "midpoint"
        and a.is_cuda
        and a.dtype == torch.float32
    ):
        from .hair_splat_gpu import render_tiles

        if depth_mode != "midpoint":
            raise ValueError("Tiles require midpoint ordering")
        return render_tiles(
            a,
            b,
            z,
            radius,
            mass,
            features,
            image_size,
            zbuffer,
            kernel,
            appearance,
            probe,
        )
    if appearance is not None:
        from .fiber_light import radiance

        rgb = radiance(appearance, native=False)
        if rgb.shape != (len(a), 3) or rgb.dtype != a.dtype or rgb.device != a.device:
            raise ValueError("Expected matching segment appearance")
        features = torch.cat((features[:, :1], rgb, features[:, -2:]), dim=1)
    edge, px, pixel = _footprint(a, b, cutoff, h, w)
    depth = _hit_depth(pixel, edge, a, b, za, zb, z, depth_mode)
    if zbuffer is not None:
        visible = depth <= zbuffer.flatten()[px]
        depth = depth[visible]
        edge, px, pixel = edge[visible], px[visible], pixel[visible]
    tau = convolution(pixel, a[edge], b[edge], radius[edge], kernel) * mass[edge]
    if probe is not None:
        witness(probe, px, depth, tau, edge, len(a), (h, w))
    return composite(px, depth, tau, features[edge], h * w).reshape(
        h, w, features.shape[1]
    )


def attraction(tips, starts, tip_sigma, start_sigma):
    """Isotropic log-covariance discrepancy and squared endpoint distance."""
    distance2 = (tips - starts).square().sum(-1)
    covariance = 12 * (tip_sigma.log() - start_sigma.log()).square()
    return (distance2 + covariance).mean()


def merge(roots, tails, tolerance):
    """Weld paired oriented fragments once their endpoints have converged."""
    distance = torch.linalg.vector_norm(roots[:, -1] - tails[:, 0], dim=-1)
    if not torch.isfinite(distance).all() or (distance > tolerance).any():
        raise ValueError("Unresolved curve endpoints")
    joint = (roots[:, -1:] + tails[:, :1]) * 0.5
    return torch.cat((roots[:, :-1], joint, tails[:, 1:]), dim=1)


@torch.no_grad()
def mip_filter(a, b, cameras, image_size, variance=0.2):
    """World-space variance from the finest observed projected frequency.

    Clip the segment against each homogeneous frustum before measuring
    depth. Even an edge with both endpoints off screen can be visible.
    """
    h, w = image_size
    best = a.new_zeros(len(a))
    for W, K in cameras:
        P = K @ W[:3, :]
        p = a @ P[:, :3].T + P[:, 3]
        q = b @ P[:, :3].T + P[:, 3]

        def planes(x):
            u, v, z = x.unbind(1)
            return torch.stack([u, w * z - u, v, h * z - v, z - 1.0e-4], 1)

        start, end = planes(p), planes(q)
        slope = end - start
        t = -start / torch.where(slope == 0, 1.0, slope)
        low = torch.where(slope > 0, t, 0.0).amax(1).clamp_min(0)
        high = torch.where(slope < 0, t, 1.0).amin(1).clamp_max(1)
        valid = (low <= high) & ((start >= 0) | (end >= 0)).all(1)
        dz = q[:, 2] - p[:, 2]
        near = p[:, 2] + dz * torch.where(dz > 0, low, high)
        freq = torch.maximum(K[0, 0], K[1, 1]) / near.clamp_min(1.0e-4)
        best = torch.maximum(best, torch.where(valid, freq, 0.0))
    return torch.where(best > 0, variance / best.square(), 0.0)
