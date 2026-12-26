"""Joint calibrated multi-view fitting of connected guide curves."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

from .hair_fit import Scalp, overlay
from .hair_splat import render
from .hair_volume import Capture, Volume, validate_views
from .view_sampling import camera_shares


def prepare(capture, scalp, i, size, device):
    W, K = capture.W[i], capture.K[i].copy()
    frame = capture.frames[i]
    h, w = frame.shape[:2]
    K[0] *= size / w
    K[1] *= size / h
    z = scalp.zbuffer(W, K, (size, size))
    _, matte, flow = capture.observation(i)
    gray = frame.astype("f4").mean(2).clip(0, capture.gray_scale) / capture.gray_scale
    target = np.dstack([matte, matte * gray, flow * matte[:, :, None]])
    target = cv2.resize(target, (size, size), interpolation=cv2.INTER_AREA)
    return tuple(
        torch.as_tensor(a, device=device, dtype=torch.float32)
        for a in (W, K, z, target)
    )


def losses(image, reference):
    coverage = reference[:, :, 0].sum().clamp_min(1)
    matte = (image[:, :, 0] - reference[:, :, 0]).abs().sum() / coverage
    photo = (image[:, :, 1] - reference[:, :, 1]).abs().sum() / coverage
    # Direction is modulo pi. Flat patches supply no spurious alignment target.
    observed = reference[:, :, 2:]
    confidence = torch.linalg.vector_norm(observed, dim=-1)
    flow = (confidence - (image[:, :, 2:] * observed).sum(2)).sum() / coverage
    return torch.stack([matte, photo, flow])


def spline_basis(paths, knot_mm):
    """Per-guide natural cubic basis in normalized arc length."""
    from scipy.interpolate import CubicSpline

    if not np.isfinite(knot_mm) or knot_mm <= 0:
        raise ValueError("Expected positive knot spacing")
    arc = np.linalg.norm(np.diff(paths, axis=1), axis=2).cumsum(1)
    if not np.isfinite(arc).all() or (arc[:, -1] <= 0).any():
        raise ValueError("Invalid guide lengths")
    count = np.clip(
        1 + np.ceil(arc[:, -1] / knot_mm), 11, max(11, paths.shape[1])
    ).astype(int)
    u = np.column_stack([np.zeros(len(paths)), arc / arc[:, -1:]])
    basis = np.zeros((*paths.shape[:2], count.max()), "f4")
    for n in np.unique(count):
        idx = count == n
        spline = CubicSpline(np.linspace(0, 1, n), np.eye(n), bc_type="natural")
        basis[idx, :, :n] = spline(u[idx])
    return basis, count


def optimize(
    capture,
    scalp,
    initial,
    out,
    device,
    size,
    steps,
    kernel,
    train,
    hold,
    projection="pinhole",
    depth_mode="perspective",
    options=None,
):
    started = time.monotonic()
    validate_views(len(capture.frames), train, hold)
    fine = size
    batch = 1
    if options is not None:
        fine = options.get("fine", size)
        batch = options.get("batch", 4)
        if (
            type(batch) is not int
            or not 1 <= batch <= 8
            or type(fine) is not int
            or not size <= fine <= 1024
        ):
            raise ValueError("Invalid resolution or batch")
    shares = dict(zip(train, camera_shares(capture, train), strict=True))
    views = {i: prepare(capture, scalp, i, size, device) for i in train + hold}
    detail = {}
    rng = np.random.default_rng(6081)
    tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    p = initial["curves"]
    smooth = gaussian_filter1d(
        p, 1.15 if options is None else 0.53, axis=1, mode="nearest"
    )
    smooth[:, 0] = p[:, 0]
    base = tensor(smooth)
    # Smoothly varying offsets keep short-wavelength view noise out of the fibers.
    count = np.full(len(p), 11)
    if options is not None:
        matrix, count = spline_basis(p, options.get("knot_mm", 18))
        basis = tensor(matrix)
    knots = torch.zeros(
        (len(p), 3, int(count.max())), device=device, requires_grad=True
    )
    log_width = torch.zeros(len(p), device=device, requires_grad=True)
    shade = torch.zeros_like(log_width, requires_grad=True)
    solver = torch.optim.Adam(
        [{"params": [knots], "lr": 0.48}, {"params": [log_width, shade], "lr": 0.028}]
    )
    logs = []
    queue = []
    for step in range(steps + 1):
        if options is None:
            offset = F.interpolate(
                knots, size=p.shape[1], mode="linear", align_corners=True
            )
            offset = F.avg_pool1d(
                offset, 5, stride=1, padding=2, count_include_pad=False
            ).transpose(1, 2)
        else:
            offset = basis @ knots.transpose(1, 2)
        offset = (
            offset
            * torch.linspace(0, 8, p.shape[1], device=device).clamp(max=1)[
                None, :, None
            ]
        )
        curves = base + offset
        widths = tensor(initial["width"]) * 1.35 * log_width.clamp(-0.5, 0.35).exp()
        gray = (tensor(initial["gray"]) + shade).clamp(0.02, 0.9)

        def evaluate(i, curves=curves, widths=widths, gray=gray, step=step):
            # Always score held views at the same resolution as the baseline.
            resolution = fine if i in train and step >= steps // 2 else size
            if resolution != size and i not in detail:
                detail[i] = prepare(capture, scalp, i, resolution, device)
            W, K, z, target = (views if resolution == size else detail)[i]
            img = render(
                curves,
                W,
                K,
                (resolution, resolution),
                widths,
                torch.full_like(gray, 2.6),
                gray,
                kernel,
                z + 0.2,
                projection=projection,
                depth_mode=depth_mode,
            )
            return losses(img, target), img, target

        if step in {0, steps // 2, steps}:
            with torch.no_grad():
                metrics = []
                for i in hold:
                    values, image, reference = evaluate(i)
                    metrics.append(values.cpu().numpy())
                    panel = (
                        torch.cat((reference[:, :, :2], image[:, :, :2]), dim=1)
                        .cpu()
                        .numpy()
                    )
                    cv2.imwrite(
                        str(out / f"check-{step}-{i}.png"),
                        np.uint8(np.clip(panel[:, :, 1] * 360, 0, 255)),
                    )
            quality = np.mean(metrics, axis=0).tolist()
            logs.append(
                {
                    "step": step,
                    "holdout": quality,
                    "elapsed": time.monotonic() - started,
                }
            )
            print(logs[-1], flush=True)
            np.savez(
                out / f"fit-{step}.npz",
                curves=curves.detach().cpu().numpy(),
                host=initial["host"],
                width=widths.detach().cpu().numpy(),
                gray=gray.detach().cpu().numpy(),
            )
        if step == steps:
            break
        if len(queue) < min(batch, len(train)):
            queue = rng.permutation(train).tolist()
        rows = [queue.pop() for _ in range(min(batch, len(train)))]
        solver.zero_grad()
        # One view at a time. The mean gradient is unchanged and only a single
        # image graph is held, which matters with several hundred long guides.
        for i in rows:
            error = evaluate(i)[0] @ tensor([1, 0.55, 0.8]) * shares[i] / len(rows)
            if not torch.isfinite(error):
                raise ValueError("Non-finite splatting loss")
            error.backward(retain_graph=True)
            del error
        prior = (
            offset.square().mean() * 0.001
            + offset.diff(n=2, dim=1).square().mean()
            * (0.04 if options is None else 0.0016)
            + log_width.square().mean() * 0.12
            + shade.square().mean() * 0.3
        )
        prior.backward()
        solver.step()
        if step == round(steps * 0.7):
            for group in solver.param_groups:
                group["lr"] *= 0.35
    meta = {
        "train": train,
        "hold": hold,
        "kernel": kernel,
        "projection": projection,
        "depth_mode": depth_mode,
        "columns": ["mask_l1", "premultiplied_gray_l1", "flow_error"],
        "history": logs,
        "device": device,
        "size": size,
        "fine": fine,
        "batch": min(batch, len(train)),
        "knots": count.tolist(),
    }
    (out / "fit.json").write_text(json.dumps(meta, indent=2))
    overlay(capture, curves.detach().cpu().numpy(), out, "fitted", hold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "surface", "volume", "annotations", "initial", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--kernel", default="gaussian", choices=["gaussian", "beta"])
    parser.add_argument(
        "--projection", default="pinhole", choices=["pinhole", "gsplat"]
    )
    parser.add_argument(
        "--depth-mode",
        default="perspective",
        choices=["perspective", "midpoint"],
        help="Per-pixel depth for occlusion and sorting, or midpoint for legacy fits",
    )
    parser.add_argument("--size", default=192, type=int)
    parser.add_argument("--steps", default=120, type=int)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cap = Capture(args.capture)
    vol = Volume(**dict(np.load(args.volume)))
    annotations = json.loads(args.annotations.read_text())
    validate_views(
        len(cap.frames), annotations["train"], annotations["hold"], annotations
    )
    scalp = Scalp(np.load(args.surface), vol, annotations["cap"])
    optimize(
        cap,
        scalp,
        np.load(args.initial),
        args.output,
        args.device,
        args.size,
        args.steps,
        args.kernel,
        annotations["train"],
        annotations["hold"],
        args.projection,
        args.depth_mode,
    )


if __name__ == "__main__":
    main()
