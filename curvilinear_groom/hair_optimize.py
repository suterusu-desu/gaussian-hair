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
):
    started = time.monotonic()
    validate_views(len(capture.frames), train, hold)
    views = {i: prepare(capture, scalp, i, size, device) for i in train + hold}
    rng = np.random.default_rng(6081)
    tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    p = initial["curves"]
    smooth = gaussian_filter1d(p, 1.15, axis=1, mode="nearest")
    smooth[:, 0] = p[:, 0]
    base = tensor(smooth)
    # Smoothly varying offsets keep short-wavelength view noise out of the fibers.
    knots = torch.zeros((len(p), 3, 11), device=device, requires_grad=True)
    log_width = torch.zeros(len(p), device=device, requires_grad=True)
    shade = torch.zeros_like(log_width, requires_grad=True)
    solver = torch.optim.Adam(
        [{"params": [knots], "lr": 0.48}, {"params": [log_width, shade], "lr": 0.028}]
    )
    logs = []
    queue = []
    for step in range(steps + 1):
        offset = F.interpolate(
            knots, size=p.shape[1], mode="linear", align_corners=True
        ).transpose(1, 2)
        offset = F.avg_pool1d(
            offset.transpose(1, 2), 5, stride=1, padding=2, count_include_pad=False
        ).transpose(1, 2)
        offset = (
            offset
            * torch.linspace(0, 8, p.shape[1], device=device).clamp(max=1)[
                None, :, None
            ]
        )
        curves = base + offset
        widths = tensor(initial["width"]) * 1.35 * log_width.clamp(-0.5, 0.35).exp()
        gray = (tensor(initial["gray"]) + shade).clamp(0.02, 0.9)

        def evaluate(i, curves=curves, widths=widths, gray=gray):
            W, K, z, target = views[i]
            img = render(
                curves,
                W,
                K,
                (size, size),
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
        if not queue:
            queue = rng.permutation(train).tolist()
        loss, _, _ = evaluate(queue.pop())
        prior = (
            offset.square().mean() * 0.001
            + offset.diff(n=2, dim=1).square().mean() * 0.04
            + log_width.square().mean() * 0.12
            + shade.square().mean() * 0.3
        )
        error = loss @ tensor([1, 0.55, 0.8]) + prior
        if not torch.isfinite(error):
            raise ValueError("Non-finite splatting loss")
        solver.zero_grad()
        error.backward()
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
