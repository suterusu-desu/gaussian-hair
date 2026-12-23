"""Photo-constrained guide reconstruction from sparse oriented stroke annotations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from .config import GroomConfig, domain, hairline
from .hair_volume import Capture, Volume, project, validate_views
from .raycast import EmbreeScene, TriangleMesh, cast
from .strand_binding import unit


def wander(x, z, width):
    """Stagger follicles along the part so it reads as skin between hairs, not a cut."""
    u, v = z / width, x / width
    return width * (
        0.30 * np.sin(1.31 * u + 0.4)
        + 0.24 * np.sin(2.83 * u + 1.7 * np.sin(0.9 * v))
        + 0.20 * np.sin(5.17 * u + 2.1 * v)
    )


class Scalp:
    """Hairline eligibility combines a hand-bounded region with local volumetric evidence."""

    def __init__(self, mesh, volume, bounds=None, style=None, measured=False):
        self.v = np.asarray(mesh["vertices"])
        if self.v.dtype.kind != "f":
            self.v = self.v.astype(float)
        self.t = mesh["triangles"]
        if (
            self.v.ndim != 2
            or self.v.shape[1] != 3
            or not np.isfinite(self.v).all()
            or self.t.ndim != 2
            or self.t.shape[1] != 3
            or not len(self.t)
            or self.t.dtype.kind not in "ui"
            or self.t.min() < 0
            or self.t.max() >= len(self.v)
        ):
            raise ValueError("Invalid host triangulation")
        self.scene = EmbreeScene()
        self.handle = TriangleMesh(
            self.scene,
            np.ascontiguousarray(self.v, "f4"),
            np.ascontiguousarray(self.t, "i4"),
        )
        corners = self.v[self.t]
        face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.area = 0.5 * np.linalg.norm(face, axis=1)
        self.normal = unit(face)
        exterior, eligible = domain(mesh)
        points = self.v[exterior]
        if style is None and "group_names" in mesh:
            style = {"preset": "classic"}
        bounds = hairline(points, bounds)
        self.config = GroomConfig.derive(points, bounds, style)
        self.volume = volume
        self.part_width = bounds["width"]
        self.measured = measured
        self.torso = None
        x, y, z = self.v.T
        self.boundary = np.asarray(bounds["height_by_z"])
        edge = np.interp(z, *self.boundary.T)
        boundary = np.clip(0.5 + (edge - y) / 6, 0, 1)
        zx = np.asarray(bounds["part_x_by_z"])
        self.part = zx
        distance = np.abs(x - np.interp(z, *zx.T) - wander(x, z, bounds["width"]))
        end = zx[-1, 0]
        fade = np.clip((end - z) / max(0.25 * (end - zx[0, 0]), 1e-6), 0, 1)
        strength = fade**2 * (3 - 2 * fade)
        part = 1 - strength * np.maximum(0, 1 - distance / bounds["width"]) * (
            y < self.config.part_y
        )
        ok = np.where((boundary > 0) & exterior)[0]
        normals = np.zeros_like(self.v)
        for j in range(3):
            np.add.at(normals, self.t[:, j], face)
        directions = unit(normals[ok])
        reach = np.arange(1, self.config.support_depth_mm + 0.5, 2)
        samples = self.v[ok, None] + directions[:, None] * reach[None, :, None]
        evidence = volume.lookup(volume.density, samples) * volume.lookup(
            volume.support, samples
        )
        # Hair lies thin beside a part because it has only just left the skin,
        # not because fewer follicles grow there. Depth of hair sets the density
        # only when no direction was measured to say where the hair is rooted.
        strength = 1 - np.exp(-evidence.sum(1) * (20 if measured else 2))
        if measured and (strength > 0.5).any():
            # Close small unphotographed gaps between scalp with hair over it.
            gap = cKDTree(self.v[ok][strength > 0.5]).query(self.v[ok], workers=-1)[0]
            strength = np.maximum(
                strength, np.clip(2 - gap / (8 * self.config.scale), 0, 1)
            )
        self.density = np.zeros(len(self.v))
        self.density[ok] = strength * boundary[ok] * part[ok]
        self.prob = self.area * self.density[self.t].mean(1) * eligible
        if not self.prob.sum() > 0:
            raise ValueError("No supported scalp region")
        self.prob /= self.prob.sum()
        self.eligible = np.flatnonzero(self.prob > 0)
        self.centers = corners.mean(1)
        self.tree = cKDTree(self.centers[self.eligible])
        self.uv = mesh.get("triangle_uvs", np.zeros((len(self.t), 3, 2)))
        self.udim = mesh.get("triangle_udim_tiles", np.full(len(self.t), 1001))

    def zbuffer(self, W, K, shape, hair=None):
        """Depth of the host at each pixel.

        Photographs may leave out the body below the neck. With `hair`, a clear
        pixel where that body would stand hides whatever lies behind it, since
        the backdrop seen there is a cutout and not evidence against the hair.
        """
        y, x = np.indices(shape, dtype="f4")
        rays = np.stack((x.ravel() + 0.5, y.ravel() + 0.5, np.ones(x.size, "f4")), 1)
        d = rays @ np.linalg.inv(K).T @ W[:3, :3]
        o = np.broadcast_to(-W[:3, 3] @ W[:3, :3], d.shape)
        hit, _, z = cast(self.scene, o, d)
        depth = np.where(hit >= 0, z, np.inf)
        if hair is not None and self.torso is not None:
            clear = np.flatnonzero(hair.ravel() < 0.5)
            hit, _, z = cast(self.torso, o[clear], d[clear])
            depth[clear] = np.minimum(depth[clear], np.where(hit >= 0, z, np.inf))
        return depth.reshape(shape)

    def save(self, out, size=2048):
        ids = self.eligible
        np.savez_compressed(
            out / "scalp.npz",
            density=self.density,
            triangles=ids,
            udim=self.udim[ids],
            triangle_uvs=self.uv[ids],
        )
        for tile in np.unique(self.udim[ids]):
            image = np.zeros((size, size), "uint16")
            for i in ids[self.udim[ids] == tile]:
                p = self.uv[i] * [size, -size] + [0, size]
                cv2.fillConvexPoly(
                    image,
                    np.rint(p).astype("i4"),
                    round(65535 * self.density[self.t[i]].mean()),
                )
            # A UV seam can fall between texel centers. Pad the empty border
            # by one texel for bilinear lookups, retaining all interior weights.
            border = cv2.dilate(image, np.ones((3, 3), np.uint8))
            image = np.where(image == 0, border, image)
            if not cv2.imwrite(str(out / f"hairline.{tile}.png"), image):
                raise OSError(f"Could not write hairline UDIM {tile}")


def resample(points, count):
    distance = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    good = np.r_[True, np.diff(distance) > 1.0e-6]
    return CubicSpline(distance[good], points[good], bc_type="natural")(
        np.linspace(0, distance[-1], count)
    )


def lift_strokes(strokes, capture, volume, scalp, count=28):
    """Back-project to the first well-supported volume layer before skin.

    Depth outliers are suppressed along each observed image-space arc. Only
    depth is smoothed, preserving the reference trace under reprojection.
    """
    records = []
    for view, traces in strokes.items():
        i = int(view)
        W, K = capture.W[i], capture.K[i]
        zbuffer = scalp.zbuffer(W, K, capture.frames.shape[1:3])
        for stroke in traces:
            uv = resample(np.asarray(stroke[1:]).reshape(-1, 2), count)
            origin, rays, d, w = volume.lift(uv, W, K)
            u, v = uv.astype(int).T
            if (
                (u < 0).any()
                or (u >= zbuffer.shape[1]).any()
                or (v < 0).any()
                or (v >= zbuffer.shape[0]).any()
            ):
                raise ValueError("Reference stroke exits the calibrated frame")
            w[d[None, :] > zbuffer[v, u, None] + 0.5] = 0
            mass = w.sum(1)
            good = mass > 0.04
            if good.sum() < 3:
                raise ValueError(
                    f"Stroke lacks visible support in view {i}: {stroke[:5]}"
                )
            z = d[(w.cumsum(1) < 0.36 * mass[:, None]).sum(1)]
            z = np.interp(np.arange(count), np.flatnonzero(good), z[good])
            med = median_filter(z, 5, mode="nearest")
            z = gaussian_filter1d(np.clip(z, med - 4, med + 4), 2.3, mode="nearest")
            points = origin + rays * z[:, None]
            scale = getattr(capture, "gray_scale", 60)
            gray = capture.frames[i, v, u].mean(1).clip(0, scale).mean() / scale
            records.append((points, stroke[0], gray, good.mean(), i))
    p, sigma, gray, confidence, view = map(np.array, zip(*records, strict=True))
    # Estimate the hidden follicle by extending observed flow toward the scalp.
    tangents = unit(p[:, 3] - p[:, 0])
    _, k = scalp.tree.query(p[:, 0] - tangents * 5)
    host = scalp.eligible[k]
    return p, host, sigma, gray, confidence, view


def feed(scalp, tails, host, width, device):
    """Grow short root stubs and attract their free ends to the measured fragments."""
    import torch

    from .hair_splat import attraction, merge

    t = np.linspace(0, 1, 7)[None, :, None]
    root = scalp.centers[host, None]
    delta = tails[:, 0:1] - root
    length = np.linalg.norm(delta, axis=2, keepdims=True)
    normal = scalp.normal[host, None]
    tangent = unit(tails[:, 2] - tails[:, 0])[:, None]
    scale = np.minimum(length * 0.65, 12.0)
    tip = tails[:, 0:1] - tangent * np.minimum(length * 0.18, 3.0)
    stub = (
        root
        + (tip - root) * (3 * t * t - 2 * t**3)
        + scale * t * (1 - t) * ((1 - t) * normal - t * tangent)
    )
    tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
    observed = tensor(tails)
    stub = tensor(stub)
    radius = tensor(width)
    adjust = torch.zeros_like(stub[:, -1], requires_grad=True)
    log_radius = torch.zeros_like(radius, requires_grad=True)
    solver = torch.optim.Adam([adjust, log_radius], lr=0.22)
    for _ in range(85):
        loss = attraction(
            stub[:, -1] + adjust, observed[:, 0], log_radius.exp(), radius
        )
        solver.zero_grad()
        loss.backward()
        solver.step()
    converged = stub + adjust.detach()[:, None] * tensor(t) ** 2
    merged = merge(converged, observed, tolerance=0.1)
    curves = np.array([resample(q, 36) for q in merged.cpu().numpy()])
    return curves


def overlay(capture, curves, out, label, views):
    for i in views:
        W, K = capture.W[i], capture.K[i]
        uv, z = project(curves, W, K)
        img = (
            (capture.frames[i, :, :, ::-1].copy().astype("f4") * 1.15)
            .clip(0, 255)
            .astype("u1")
        )
        for line, d in zip(uv, z, strict=True):
            if np.mean(d) < W[2, 3] + 10:
                cv2.polylines(
                    img,
                    [line.round().astype("i4")],
                    False,
                    (60, 175, 140),
                    1,
                    cv2.LINE_AA,
                )
                cv2.circle(img, line[0].astype(int), 2, (50, 50, 240), -1)
        cv2.imwrite(str(out / f"{label}-{i}.png"), img)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "surface", "volume", "annotations", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--splats", type=Path, help="Build a new volume from x, cov, opacity"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    annotations = json.loads(args.annotations.read_text())
    capture = Capture(args.capture)
    validate_views(
        len(capture.frames), annotations["train"], annotations["hold"], annotations
    )
    if args.splats:
        vol = Volume.build(capture, np.load(args.splats), annotations["volume"])
        vol.save(args.volume)
    else:
        vol = Volume(**dict(np.load(args.volume)))
    scalp = Scalp(np.load(args.surface), vol, annotations["cap"])
    scalp.save(args.output)
    tails, host, width, gray, confidence, view = lift_strokes(
        annotations["strokes"], capture, vol, scalp
    )
    print("visible support", np.percentile(confidence, [0, 5, 50, 100]))
    np.savez(
        args.output / "lift.npz",
        tails=tails,
        host=host,
        width=width,
        gray=gray,
        confidence=confidence,
        view=view,
    )
    curves = feed(scalp, tails, host, width, args.device)
    np.savez(
        args.output / "initial.npz", curves=curves, host=host, width=width, gray=gray
    )
    overlay(capture, curves, args.output, "lift", map(int, annotations["strokes"]))


if __name__ == "__main__":
    main()
