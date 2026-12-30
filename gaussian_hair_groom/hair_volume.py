"""Fuse calibrated hair observations and volumetric splats in actor millimetres."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .view_sampling import ViewPlan


def project(x, W, K):
    camera = x @ W[:3, :3].T + W[:3, 3]
    q = camera @ K.T
    return q[..., :2] / q[..., 2:], q[..., 2]


def observe(
    image, mode="dark", matte=None, background=None, palette=None, tolerance=55.0
):
    """Matte and undirected tangent tensor from RGB bytes and optional alpha."""
    rgb = image.astype("f4")
    if background is None:
        background = np.median(rgb[:20, :20], axis=(0, 1))
    contrast = np.max(np.abs(rgb - background), axis=2)
    subject = np.clip((contrast - 2) / 10, 0, 1)
    red, green = rgb[:, :, 0], rgb[:, :, 1]
    hair = subject * np.minimum(
        np.clip((85 - red) / 35, 0, 1), np.clip((20 - red + green) / 14, 0, 1)
    )
    if mode == "supplied":
        if matte is None:
            raise ValueError("Missing hair alpha")
        mask = np.asarray(matte)
        hair = mask.astype("f4")
        if mask.dtype.kind == "u":
            hair /= np.iinfo(mask.dtype).max
        if (
            hair.shape != rgb.shape[:2]
            or not np.isfinite(hair).all()
            or hair.min() < 0
            or hair.max() > 1
        ):
            raise ValueError("Invalid aligned hair alpha")
        subject = np.maximum(subject, hair)
    elif mode == "chroma":
        if not palette or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Supply hair RGB swatches and positive tolerance")

        def lab(a):
            return cv2.cvtColor(np.float32(a) / 255, cv2.COLOR_RGB2LAB)

        colors = np.asarray(palette, float)
        if (
            colors.ndim != 2
            or colors.shape[1] != 3
            or not np.isfinite(colors).all()
            or colors.min() < 0
            or colors.max() > 255
        ):
            raise ValueError("Expected RGB byte swatches")
        pixels = lab(rgb)
        distance = np.full(subject.shape, np.inf, "f4")
        for c in lab(colors[None])[0]:
            delta = (pixels - c) * [0.65, 1, 1]
            distance = np.minimum(distance, np.linalg.norm(delta, axis=2))
        hair = subject * np.clip(2 - 2 * distance / tolerance, 0, 1).astype("f4")
    elif mode != "dark":
        raise ValueError("Unknown hair matte mode")
    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(np.log1p(luminance), (0, 0), 0.9)
    x, y = cv2.spatialGradient(np.uint8(np.clip(gray * 40, 0, 255)))
    x, y = x.astype("f4"), y.astype("f4")
    tensor = cv2.GaussianBlur(
        np.stack((y * y - x * x, -2 * x * y, x * x + y * y), -1), (0, 0), 2
    )
    flow = tensor[:, :, :2] / (tensor[:, :, 2:] + 8)
    return subject, hair, flow


def validate_views(count, train, hold, annotations=None):
    """Reject aliased rows and reuse of evaluation images in annotated fitting.

    Different authoring passes may share training views. Evaluation rows must
    stay out of the volume, image-space stroke lift and silhouette pruning.
    The learned upstream field may itself have seen these cameras.
    """

    def rows(group, ids):
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or any(
                isinstance(i, (bool, np.bool_))
                or not isinstance(i, (int, np.integer))
                or not 0 <= i < count
                for i in ids
            )
        ):
            raise ValueError(f"Expected in-range calibrated row IDs for {group}")
        unique = set(ids)
        if len(unique) != len(ids):
            raise ValueError(f"Duplicate rows in {group}")
        return unique

    test = rows("hold", hold)
    sources = {"train": rows("train", train)}
    if annotations is not None:
        for stage in ("volume", "prune"):
            if stage in annotations:
                sources[stage] = rows(stage, annotations[stage])
        if "strokes" in annotations:
            strokes = annotations["strokes"]
            if not isinstance(strokes, dict) or any(
                not isinstance(key, str) or not key.isdecimal() or key != str(int(key))
                for key in strokes
            ):
                raise ValueError("Expected canonical stroke row IDs")
            sources["strokes"] = rows("strokes", list(map(int, strokes)))
    for stage, ids in sources.items():
        if test & ids:
            raise ValueError(f"Expected {stage} and evaluation views to be disjoint")


class Capture:
    def __init__(self, manifest):
        root = Path(manifest).parent
        meta = json.loads(Path(manifest).read_text(encoding="utf-8"))
        frames = np.load(root / meta["training_frames"], mmap_mode="r")
        first = meta.get("orbit_start", 0)
        if type(first) is not int or not 0 <= first < len(frames):
            raise ValueError("Invalid calibrated sequence start")
        self.frames = frames[first:]
        if (
            self.frames.ndim != 4
            or self.frames.shape[-1] != 3
            or self.frames.dtype != np.uint8
        ):
            raise ValueError("Expected RGB byte frames")
        with np.load(root / meta["scene_npz"]) as scene:
            self.W, self.K = scene["W"], scene["K"]
            self.view_plan = ViewPlan.from_scene(scene, meta)
        if (
            self.W.shape[1:] not in ((3, 4), (4, 4))
            or self.K.shape[1:] != (3, 3)
            or not np.isfinite(self.W).all()
            or not np.isfinite(self.K).all()
            or (self.K[:, [0, 1], [0, 1]] <= 0).any()
        ):
            raise ValueError("Invalid camera matrices")
        if self.K.dtype.kind != "f":
            self.K = self.K.astype(float)
        if len(self.W) != len(self.frames) or len(self.K) != len(self.frames):
            raise ValueError("No one-to-one frame calibration")

        self.mode = meta.get("matte_mode", "supplied" if "mattes" in meta else "dark")
        self.bust = meta.get("bust_cut_mm")
        if self.bust is not None:
            cut = np.asarray(self.bust, dtype=float)
            if cut.shape != (2,) or not np.isfinite(cut).all():
                raise ValueError("Expected bust cut [height, rear depth] in mm")
        self.alpha = None
        self.options = {
            k: meta[k] for k in ("palette", "background", "tolerance") if k in meta
        }
        if self.mode == "supplied":
            self.alpha = np.load(root / meta["mattes"], mmap_mode="r")[first:]
            if self.alpha.shape != self.frames.shape[:3]:
                raise ValueError("Mismatched matte sequence")
        self.gray_scale = 60 if self.mode == "dark" else 255
        from .hair_stills import select_stills

        self.stills = select_stills(meta.get("hair_stills", []), root)

    def observation(self, i):
        return observe(
            self.frames[i],
            self.mode,
            None if self.alpha is None else self.alpha[i],
            **self.options,
        )

    def samples(self, ids):
        for i in ids:
            yield self.W[i], self.K[i], self.observation(i)


def observable(capture, W, xyz):
    """Do not carve a rear curtain through the missing torso of a cutout.

    A front or front-oblique camera looks along positive local Z. Side
    and back images still constrain the entire descending silhouette.
    """
    cut = getattr(capture, "bust", None)
    if cut is None or W[2, 2] <= 0.20:
        return np.ones(xyz.shape[:-1], bool)
    return (xyz[..., 1] < cut[0]) | (xyz[..., 2] < cut[1])


@dataclass
class Volume:
    origin: np.ndarray
    step: float
    density: np.ndarray
    support: np.ndarray
    orientation: np.ndarray | None = None

    def flow(self, xyz, tangent):
        """Interpolate signless structure tensors, orient locally along a stroke."""
        if self.orientation is None:
            raise ValueError("Rebuild the volume for orientation-guided growth")
        shape = xyz.shape
        coords = xyz.reshape(-1, 3)
        ref = tangent.reshape(-1, 3)
        result = np.zeros_like(ref, dtype=float)
        for i in range(0, len(coords), 65536):
            sl = slice(i, i + 65536)
            a = np.empty((len(coords[sl]), 3, 3), dtype="f4")
            for channel, (j, k) in zip(
                self.orientation, zip(*np.triu_indices(3)), strict=True
            ):
                a[:, j, k] = a[:, k, j] = self.lookup(channel, coords[sl])
            values, axes = np.linalg.eigh(a)
            axis = axes[:, :, 2]
            alignment = (axis * ref[sl]).sum(1)
            confidence = (values[:, 2] - values[:, 1]) / np.maximum(values.sum(1), 1e-5)
            # Crossing fibers, isotropic blobs and transverse axes cannot turn a lock.
            weight = np.clip((abs(alignment) - 0.45) / 0.4, 0, 1) * confidence
            result[sl] = (axis * np.sign(alignment[:, None]) - ref[sl]) * weight[
                :, None
            ]
        return result.reshape(shape)

    def lookup(self, field, xyz):
        coords = (xyz - self.origin) / self.step
        return map_coordinates(field, np.moveaxis(coords, -1, 0), order=1)

    def save(self, path):
        np.savez_compressed(
            path, **{k: v for k, v in vars(self).items() if v is not None}
        )

    @classmethod
    def build(cls, capture, splats, ids, step=2.0, flow=None):
        """Gaussian mass by 3D cubature, gated by robust photographic support.

        Points at +/-sqrt(3)*sigma on eigenaxes preserve mean and covariance
        before voxel binning. Opacity is converted to log transmittance. This
        is relative support for guides, not a substitute volumetric renderer.
        """
        x, cov, opacity = (splats[k] for k in ("x", "cov", "opacity"))
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or not len(x)
            or cov.shape != (len(x), 3, 3)
            or opacity.shape != (len(x),)
            or not np.isfinite(cov).all()
            or (opacity < 0).any()
            or (opacity > 1).any()
            or not np.isfinite(step)
            or step <= 0
        ):
            raise ValueError("Invalid hair splats")
        eig, axes = np.linalg.eigh(cov)
        if (
            not np.isfinite(x).all()
            or eig.min() < -1e-4
            or not np.isfinite(opacity).all()
        ):
            raise ValueError("Invalid hair splats")
        sigma = np.sqrt(np.maximum(0, eig))
        mass = -np.log1p(-np.clip(opacity, 0, 0.99999)) * sigma[:, 1] * sigma[:, 2]
        # Limit the influence of badly conditioned outliers from occluded surfaces.
        mass = np.minimum(mass, np.quantile(mass, 0.985))
        origin = np.floor((x.min(0) - 6) / step) * step
        shape = np.ceil((x.max(0) + 6 - origin) / step).astype(int) + 1
        if np.prod(shape.astype(float)) > 32_000_000:
            raise ValueError("Oversize hair volume")
        density = np.zeros(shape, "f4")
        for j in range(3):
            d = axes[:, :, j] * (np.sqrt(3) * sigma[:, j : j + 1])
            for p in (x + d, x - d):
                ijk = np.rint((p - origin) / step).astype(int)
                inside = ((ijk >= 0) & (ijk < shape)).all(1)
                np.add.at(density, tuple(ijk[inside].T), mass[inside] / (6 * step**2))
        density = gaussian_filter(density, 2.2 / step)
        # Local consensus of strand axes, never by the arbitrary sign of an axis.
        # Directions measured in the photographs replace covariance axes, which
        # describe packing. Without them weight by elongation and optical mass.
        if flow is None:
            major = axes[:, :, 2]
            w = mass * (eig[:, 2] - eig[:, 1]) / np.maximum(eig[:, 2], 1e-9)
            sites = x
        else:
            sites, major = flow["x"], flow["direction"]
            w = np.asarray(flow["confidence"], "f4") * mass.mean()
        centers = tuple(np.rint((sites - origin) / step).astype(int).T)
        tensor = np.zeros((6, *shape), "f4")
        for channel, (a, b) in zip(tensor, zip(*np.triu_indices(3)), strict=True):
            np.add.at(channel, centers, w * major[:, a] * major[:, b])
            gaussian_filter(channel, 4.0 / step, output=channel)
        ijk = np.nonzero(density > 0.0001)
        xyz = origin + np.column_stack(ijk).astype("f4") * step
        votes = np.zeros(len(xyz), "f4")
        hits = np.zeros(len(xyz), "f4")
        count = 0
        available = np.zeros(len(xyz), "f4")
        for W, K, (subject, hair, _) in capture.samples(ids):
            uv, _ = project(xyz, W, K)
            u, v = np.floor(uv).astype(int).T
            inside = (
                (u >= 0) & (u < subject.shape[1]) & (v >= 0) & (v < subject.shape[0])
            )
            visible = observable(capture, W, xyz)
            available += visible
            inside &= visible
            idx = (v[inside], u[inside])
            # Slight dilation avoids carving away flyaways at one-pixel calibration errors.
            votes[inside] += cv2.dilate(subject, np.ones((7, 7), "u1"))[idx]
            hits[inside] += hair[idx]
            count += 1
        if not count:
            raise ValueError("At least one observation is required")
        support = np.zeros_like(density)
        denom = available.clip(min=1)
        support[ijk] = np.clip((votes / denom - 0.86) / 0.12, 0, 1) * np.clip(
            (hits / denom - 0.24) / 0.34, 0, 1
        )
        return cls(origin, step, density, support, tensor)

    def lift(self, uv, W, K):
        """Back-project stroke samples to a robust front layer of supported mass."""
        directions = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T
        origin = -W[:3, 3] @ W[:3, :3]
        center = self.origin + self.step * (np.asarray(self.density.shape) - 1) / 2
        zmid = (center - origin) @ W[2, :3]
        span = np.linalg.norm(self.density.shape) * self.step / 2
        depths = zmid + np.arange(-span, span, self.step * 0.5)
        rays = directions @ W[:3, :3]
        samples = origin + rays[:, None, :] * depths[None, :, None]
        density = self.lookup(self.density, samples) * self.lookup(
            self.support, samples
        )
        tau = density * (self.step * 0.5)
        weight = -np.expm1(-tau) * np.exp(tau - tau.cumsum(axis=1))
        return origin, rays, depths, weight
