"""Closed-loop test against hair whose every strand is known.

Photographs cannot say whether a hidden strand is right. Render a known groom
from the calibrated cameras of a real job, reconstruct from those pictures
alone and compare the two sets of curves in space. The pictures come from a
path tracer, not from the rasterizer used for fitting, so the solver cannot
invert its own approximations.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

TOLERANCES = ((2.0, 20.0), (3.0, 30.0), (4.0, 40.0))


def unpack(groom):
    """Points, offsets and radii from packed or rectangular strands."""
    p = np.asarray(groom["points"], "f4")
    r = np.asarray(groom["radii"], "f4") if "radii" in groom else None
    if p.ndim == 3:
        offsets = np.arange(len(p) + 1) * p.shape[1]
        return p.reshape(-1, 3), offsets, None if r is None else r.ravel()
    return p, np.asarray(groom["offsets"]), r


def segments(groom, spacing=1.0, limit=2_000_000, seed=5):
    """Points spread evenly by length over all strands, with unit tangents."""
    p, offsets, _ = unpack(groom)
    keep = np.ones(len(p) - 1, bool)
    keep[offsets[1:-1] - 1] = False
    a = p[:-1][keep]
    d = p[1:][keep] - a
    length = np.linalg.norm(d, axis=1)
    if not np.isfinite(length).all() or length.sum() <= 0:
        raise ValueError("Expected finite strands with length")
    count = max(1, int(min(limit, length.sum() / spacing)))
    rng = np.random.default_rng(seed)
    at = (np.arange(count) + rng.random(count)) * (length.sum() / count)
    total = np.cumsum(length)
    i = np.searchsorted(total, at).clip(max=len(a) - 1)
    t = ((at - total[i] + length[i]) / length[i].clip(1e-9)).clip(0, 1)[:, None]
    return a[i] + t * d[i], d[i] / length[i, None].clip(1e-9)


def matched(query, target, tolerances=TOLERANCES, neighbors=24):
    """Share of query points with a nearby, similarly directed target point."""
    x, t = query
    y, u = target
    reach = max(d for d, _ in tolerances)
    gap, near = cKDTree(y).query(
        x, k=min(neighbors, len(y)), distance_upper_bound=reach, workers=-1
    )
    gap, near = gap.reshape(len(x), -1), near.reshape(len(x), -1)
    found = near < len(y)
    align = abs((u[np.where(found, near, 0)] * t[:, None]).sum(2))
    return np.array(
        [
            (found & (gap <= d) & (align >= np.cos(np.radians(a)))).any(1).mean()
            for d, a in tolerances
        ]
    )


def recovery(found, truth, *, samples=400_000, tolerances=TOLERANCES):
    """Precision, recall and their harmonic mean for each distance and angle.

    Strand count and thickness are free, so both sets are compared as a
    distribution of short oriented pieces with the same sampling density.
    """
    rows = {}
    rng = np.random.default_rng(23)
    a, b = segments(found), segments(truth)
    # Equal density on both sides, otherwise a denser target matches by chance.
    size = min(len(a[0]), len(b[0]))

    def thin(s, count):
        i = rng.permutation(len(s[0]))[:count]
        return s[0][i], s[1][i]

    a, b = thin(a, size), thin(b, size)
    precision = matched(thin(a, samples), b, tolerances)
    recall = matched(thin(b, samples), a, tolerances)
    for (d, angle), p, r in zip(tolerances, precision, recall, strict=True):
        rows[f"{d:g}mm_{angle:g}deg"] = {
            "precision": float(p),
            "recall": float(r),
            "f": float(2 * p * r / max(p + r, 1e-9)),
        }
    return rows


def curl(groom, spacing=2.0, window=30.0):
    """Typical wave size of each strand: deviation from its smoothed path."""
    p, offsets, _ = unpack(groom)
    rng = np.random.default_rng(3)
    ids = rng.permutation(len(offsets) - 1)[:3000]
    out = []
    for i in ids:
        q = p[offsets[i] : offsets[i + 1]]
        s = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
        if s[-1] < 2 * window:
            continue
        t = np.arange(0, s[-1], spacing)
        q = np.stack([np.interp(t, s, q[:, a]) for a in range(3)], 1)
        # This length of kernel cancels waves up to about the stated window.
        n = max(3, int(1.6 * window / spacing)) | 1
        kernel = np.hanning(n + 2)[1:-1]
        kernel /= kernel.sum()
        smooth = np.stack([np.convolve(q[:, a], kernel, "valid") for a in range(3)], 1)
        side = np.linalg.norm(q[n // 2 : len(q) - n // 2] - smooth, axis=1)
        out.append(np.sqrt(np.mean(side**2)))
    return float(np.median(out)) if out else 0.0


def wavy_sphere(count=1500, stations=48, *, radius=80.0, seed=11):
    """A small synthetic groom on a ball, for checks without private data.

    Hair grows from the upper cap, falls outward and carries waves whose size
    and phase vary slowly between neighboring strands.
    """
    rng = np.random.default_rng(seed)
    height = rng.uniform(0.15, 1, count)
    turn = rng.uniform(0, 2 * np.pi, count)
    ring = np.sqrt(1 - height**2)
    root = np.stack((ring * np.cos(turn), -height, ring * np.sin(turn)), 1)
    s = np.linspace(0, 1, stations)[None, :, None]
    length = (55 + 25 * np.sin(2 * turn) + rng.uniform(-6, 6, count))[:, None, None]
    out = root * (1, 0, 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(1e-6)
    angle = np.arccos(height)[:, None] + s[:, :, 0] * length[:, :, 0] / radius
    lift = 1 + 0.09 * np.sin(np.pi * 0.5 * s[:, :, 0])
    p = radius * (
        out[:, None] * (np.sin(angle) * lift)[..., None]
        - np.array([0, 1, 0]) * (np.cos(angle) * lift)[..., None]
    )
    side = np.cross(out, [0, 1, 0])
    phase = 3 * turn[:, None] + rng.normal(0, 0.35, (count, 1))
    wave = np.sin(phase + 2 * np.pi * s[:, :, 0] * length[:, :, 0] / 28)
    p += (1.6 * s[:, :, 0] * wave)[..., None] * side[:, None]
    return {
        "points": p.astype("f4"),
        "radii": np.full((count, stations), 0.04, "f4"),
    }


def make_job(source, truth, folder, blender, *, samples=48, gray=0.62, views=None):
    """Replace the photographs of a job with renders of a known groom.

    Cameras, head and view split stay the same. Fitted hair, splats and every
    other result of the original photographs are left behind. `views` limits the
    new job to some cameras of the source.
    """
    source, folder = Path(source).resolve(), Path(folder).resolve()
    truth = Path(truth).resolve()
    meta = json.loads(source.read_text(encoding="utf8"))
    folder.mkdir(parents=True)
    root = source.parent
    keep = {
        k: meta[k]
        for k in ("mesh", "masks", "body", "mm_per_unit", "scene_npz", "train", "hold")
        if k in meta
    }
    for key in ("mesh", "masks", "body"):
        if key in keep:
            shutil.copyfile(root / meta[key], folder / Path(meta[key]).name)
            keep[key] = Path(meta[key]).name
    frames = np.load(root / meta["training_frames"], mmap_mode="r")
    n, h, w = frames.shape[:3]
    if meta.get("orbit_start", 0):
        raise ValueError("Trim the calibrated sequence before building a benchmark")
    views = np.unique(range(n) if views is None else views).tolist()
    for key in ("train", "hold"):
        keep[key] = [views.index(i) for i in keep[key] if i in views]
        if not keep[key]:
            raise ValueError("Keep training and held-out cameras")
    with np.load(root / meta["scene_npz"]) as scene:
        np.savez(folder / "scene.npz", W=scene["W"][views], K=scene["K"][views])
    keep["scene_npz"] = "scene.npz"
    render_views(
        folder,
        root,
        meta,
        truth,
        blender,
        (h, w),
        views,
        samples=samples,
        gray=gray,
        mattes=True,
    )
    keep |= {
        "training_frames": "rgb.npy",
        "mattes": "mattes.npy",
        "matte_mode": "supplied",
        "dense_gaussians": {},
        "rods": {},
    }
    (folder / "capture.json").write_text(json.dumps(keep, indent=1), encoding="utf8")
    return folder / "capture.json"


def render_views(
    folder,
    root,
    meta,
    groom,
    blender,
    size,
    views,
    *,
    samples,
    gray,
    mattes=False,
    environment=None,
):
    """Path trace chosen cameras. Writes rgb.npy and, on request, mattes.npy."""
    from .config import load_mesh

    shown = load_mesh(
        root / meta.get("body", meta["mesh"]), None, meta.get("mm_per_unit", 1)
    )
    with np.load(root / meta["scene_npz"]) as scene:
        cameras = {k: scene[k] for k in ("W", "K")}
    # Every file of a job stays inside its folder.
    with tempfile.TemporaryDirectory(prefix="scene-", dir=folder) as work:
        work = Path(work)
        np.savez(
            work / "scene.npz",
            vertices=shown["vertices"],
            triangles=shown["triangles"],
            views=np.asarray(list(views)),
            size=np.asarray(size),
            samples=samples,
            gray=gray,
            mattes=mattes,
            **cameras,
            **({} if environment is None else {"environment": environment}),
        )
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")
        }
        subprocess.run(
            [
                str(blender),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                str(Path(__file__).with_name("known_scene.py")),
                "--",
                str(work / "scene.npz"),
                str(groom),
                str(folder),
            ],
            env=env,
            check=True,
            stdout=sys.stderr,
        )


def score(job, truth, blender=None, *, samples=96):
    """Compare a finished benchmark job with its truth in space and to the eye."""
    from . import eye_scores
    from .config import domain
    from .pipeline import Pipeline

    job = Pipeline(job)
    with np.load(truth) as a:
        known = {k: a[k] for k in ("points", "radii", "offsets")}
    with np.load(job.root / "groom.npz") as a:
        found = {k: a[k] for k in ("points", "radii", "offsets")}
    report = {
        "recovery": recovery(found, known),
        "wave_mm": {"found": curl(found), "truth": curl(known)},
    }
    if blender is None:
        return report
    views = job.hold[:: max(1, len(job.hold) // 6)][:6]
    h, w = job.capture.frames.shape[1:3]
    folder = job.root / "known-check"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    render_views(
        folder,
        job.root,
        job.meta,
        job.root / "groom.npz",
        blender,
        (h, w),
        views,
        samples=samples,
        gray=0.62,
        mattes=True,
    )
    pictures, mattes = np.load(folder / "rgb.npy"), np.load(folder / "mattes.npy")
    skin = job.mesh["vertices"][domain(job.mesh)[0]]
    center = (skin.min(0) + skin.max(0)) / 2
    rows = {"truth": [], "found": []}
    overlap = []
    for j, i in enumerate(views):
        W, K = job.capture.W[i], job.capture.K[i]
        px = float(K[0, 0] / (W[:3, :3] @ center + W[:3, 3])[2])
        matte = job.capture.observation(i)[1]
        for name, rgb, mask in (
            ("truth", np.asarray(job.capture.frames[i]), matte),
            ("found", pictures[j], mattes[j].astype("f4") / 255),
        ):
            rows[name].append(eye_scores.measure(rgb.astype("f4") / 255, mask, px))
        a, b = matte > 0.5, mattes[j] > 127
        overlap.append(float((a & b).sum() / max(1, (a | b).sum())))
    mean = {
        name: {k: float(np.mean([r[k] for r in v])) for k in v[0]}
        for name, v in rows.items()
    }
    report |= {
        "views": views,
        "overlap": float(np.mean(overlap)),
        "eye": mean,
        "eye_distance": eye_scores.distance_to(mean["found"], mean["truth"]),
    }
    return report


def plates(job, blender, folder, *, samples=256, rows=None, gray=0.62):
    """Render the checked groom from held-out cameras, one PNG per camera."""
    import cv2

    job.check()
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError("Preserve the existing plates or choose another folder")
    rows = list(job.hold if rows is None else rows)
    size = job.capture.frames.shape[1:3]
    with tempfile.TemporaryDirectory(prefix="plates-", dir=job.root) as work:
        render_views(
            work,
            job.root,
            job.meta,
            job.root / "groom.npz",
            blender,
            size,
            rows,
            samples=samples,
            gray=gray,
        )
        images = np.load(Path(work) / "rgb.npy")
    folder.mkdir(parents=True)
    for i, image in zip(rows, images, strict=True):
        if not cv2.imwrite(str(folder / f"{i:03d}.png"), image[..., ::-1]):
            raise OSError("Failed to save plate")
    return folder


def outline_sector(W):
    """Image angles from straight up round to the back of a head seen side-on."""
    side = float(W[0, 2])
    if abs(side) <= 0.6:
        return None
    return (-np.pi / 2, 0.25) if side > 0 else (-np.pi - 0.25, -np.pi / 2)


def score_plates(job, folder):
    """Eye-matching scores of plates named by camera, next to the photographs."""
    import cv2
    import torch

    from . import eye_scores
    from .config import domain, load_mesh
    from .head_check import depths

    v = job.mesh["vertices"][domain(job.mesh)[0]]
    middle = (v.min(0) + v.max(0)) / 2
    shown = job.mesh
    if "body" in job.meta:
        shown = load_mesh(job.root / job.meta["body"], None, job.meta["mm_per_unit"])
    depth_of = depths(shown["vertices"], shown["triangles"])
    h, w = job.capture.frames.shape[1:3]
    rows, table = [], {"photo": [], "plate": []}
    for i in job.hold:
        path = Path(folder) / f"{i:03d}.png"
        if not path.is_file():
            continue
        plate = cv2.imread(str(path))
        if plate is None:
            raise ValueError(f"Unreadable plate {path.name}")
        plate = cv2.resize(plate[..., ::-1], (w, h), interpolation=cv2.INTER_AREA)
        W, K = job.capture.W[i], job.capture.K[i]
        c = W[:3, :3] @ middle + W[:3, 3]
        px, at = float(K[0, 0] / c[2]), (K @ c)[:2] / c[2]
        matte = np.asarray(job.capture.observation(i)[1], "f4")
        depth = depth_of(W, K, (h, w))
        sky = cv2.erode((~np.isfinite(depth)).astype("u1"), np.ones((5, 5), "u1"))
        sector = outline_sector(W)
        options = {"allowed": torch.as_tensor(sky > 0), "body": np.isfinite(depth)}
        if sector is not None:
            options |= {"center": at.tolist(), "sector": sector}
        for name, image in (("photo", job.capture.frames[i]), ("plate", plate)):
            rgb = np.asarray(image, "f4") / 255
            table[name].append(eye_scores.measure(rgb, matte, px, **options))
        rows.append(int(i))
    if not rows:
        raise ValueError("No plates named after held-out cameras")
    keys = list(dict.fromkeys(k for r in table["photo"] for k in r))
    mean = {
        name: {k: float(np.nanmean([r[k] for r in found if k in r])) for k in keys}
        for name, found in table.items()
    }
    return {
        "cameras": rows,
        **mean,
        "distance": eye_scores.distance_to(mean["plate"], mean["photo"]),
    }


def benchmark(job, truth, folder, blender, *, samples=48, every=3):
    """Render a known groom, rebuild it from the renders alone and compare.

    Every third training camera is enough for a dense orbit.
    """
    from .pipeline import Pipeline

    rows = list(job.train[::every]) + list(job.hold)

    manifest = make_job(
        job.root / "capture.json", truth, folder, blender, samples=samples, views=rows
    )
    blind = Pipeline(manifest, device=job.device)
    blind.run()
    report = score(manifest, truth, blender)
    (blind.root / "known-score.json").write_text(json.dumps(report, indent=1), "utf8")
    print(report, flush=True)
    return report
