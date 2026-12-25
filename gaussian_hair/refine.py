"""Late-stage editing on qualified curves. The original archive stays replayable."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .hair_sculpt import extend_underlayer, frontal, part, qualified, sculpt_arc
from .hair_wisps import stereo_pairs, trace_locks


def settings(job, path):
    recipe = json.loads(Path(path).read_text("utf8"))
    if "views" not in recipe:
        recipe["views"] = job.views(12)
    views = recipe["views"]
    if not views or len(set(views)) != len(views) or not set(views) <= set(job.train):
        raise ValueError("Screening views must be unique training rows")
    for a, number, others, count, width in recipe.get("stereo", []):
        if not {a, *others} <= set(job.train) or number < 0:
            raise ValueError("Stereo matching requires training annotations")
    return recipe


def load_curves(file):
    data = dict(np.load(file))
    n = len(data["host"])
    data.pop("offsets")
    data["points"] = data["points"].reshape(n, -1, 3)
    data["radii"] = data["radii"].reshape(n, -1)
    return data


def save_curves(file, data):
    n, k = data["points"].shape[:2]
    out = dict(
        data,
        points=data["points"].reshape(-1, 3),
        radii=data["radii"].ravel(),
        offsets=np.arange(n + 1, dtype="i4") * k,
    )
    np.savez(file, **out)


def propose(job, recipe, folder, source=None):
    """Keep part exchange atomic. Score subsequent arc edits in whole lock groups."""
    _, scalp = job.surface()
    probe = job._probe()
    base = load_curves(source or job.root / "groom.npz")
    rng = np.random.default_rng(1206)
    if "route" in base:
        # A follow-up artist edit must not re-sculpt every unmarked follicle.
        pairs = np.empty((0, 2), int)
        stats = {"local_edit": True}
    else:
        pairs, report = part(scalp, probe, base)
        stats = {"part": report, "frontal": frontal(scalp, probe, base, rng)}
    print(stats, flush=True)
    save_curves(folder / "sculpt.npz", base)
    marks, records = stereo_pairs(
        job.capture, job.meta.get("strokes", {}), recipe.get("stereo", []), job.train
    )
    stats["tracking"] = records
    stats["pairs"] = [
        {"first": a, "second": b, "uv": uv.tolist()}
        for a, b, _, _, uv in marks["pairs"]
    ]
    p = base["points"].copy()
    labels = np.where(base["wisp"] | (base["contour"] >= 0), -2, -1).astype("i4")
    labels[pairs.ravel()] = -2
    # Reserve previous contour work. trace_locks treats non-negative rows as protected.
    protected = labels == -2
    labels[protected] = len(records) + len(recipe.get("arcs", []))
    stats["stereo"] = trace_locks(
        scalp, job.capture, marks, p, base["radii"], labels, rng, probe, 0.0
    )
    labels[protected] = -2
    stereo_count = len(stats["stereo"])
    print("Stereo candidates", sum(a["selected"] for a in stats["stereo"]), flush=True)
    fit = np.load(job.fitted())["curves"]
    for j, (guide, lo, hi, count, width) in enumerate(recipe.get("arcs", [])):
        if not (
            0 <= guide < len(fit) and 0 <= lo < hi <= 1 and count > 0 and width > 0
        ):
            raise ValueError("Invalid guide arc")
        arc = fit[
            guide, round(lo * (fit.shape[1] - 1)) : 1 + round(hi * (fit.shape[1] - 1))
        ]
        take, q = sculpt_arc(
            p, labels == -1, arc, count, width, rng, hi == 1, scalp.config.scale
        )
        p[take] = q
        labels[take] = stereo_count + j
    offset = stereo_count + len(recipe.get("arcs", []))
    if "underlayer" in recipe:
        for family, indices, paths in extend_underlayer(
            scalp, p, labels == -1, fit, recipe["underlayer"], rng
        ):
            p[indices] = paths
            labels[indices] = offset + family
    ids = np.flatnonzero(labels >= 0)
    passed = qualified(scalp, probe, base, ids, p[ids])
    stats.update(proposed=len(ids), rejected_geometry=int((~passed).sum()))
    ids = ids[passed]
    np.savez(
        folder / "routes.npz", pairs=pairs, ids=ids, groups=labels[ids], points=p[ids]
    )
    (folder / "proposals.json").write_text(json.dumps(stats, indent=2))
    print("Safe candidates", len(ids), flush=True)


def refine(job, path=None, *, inline=False):
    from .production import recipe as derive
    from .production import round_ends, waves
    from .visibility import select_families

    automatic = path is None
    source = (job.root / "growth" if automatic else job.root) / "groom.npz"
    folder = job.root / ("production" if automatic else "refined")
    folder.mkdir(exist_ok=True)
    output = job.root if automatic or inline else folder
    if (output / "export").exists():
        raise FileExistsError(
            "Preserve the exported groom and refine in a fresh directory"
        )
    _, s = job.surface()
    fit = np.load(job.fitted())["curves"]
    if automatic:
        with np.load(source) as data:
            plan = derive(s, fit, job.views(12), len(data["host"]))
        if s.measured:
            # The measured branch applies the field-guided arch after optical screening.
            plan["dress_part"].pop("arch_mm")
            # Allow low crossings to shade the part naturally. Only cut high bridges.
            plan["dress_part"]["seam_mm"] = 5.0 * s.config.scale
        path = folder / "plan.json"
        path.write_text(json.dumps(plan, indent=2))
    recipe = settings(job, path)
    stamp = hashlib.sha256()
    for f in (
        source,
        job.fitted(),
        Path(path),
    ):
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                stamp.update(block)
    stamp.update(job.tag.encode())
    stamp.update(Path(__file__).read_bytes())
    for name in ("hair_sculpt.py", "hair_wisps.py"):
        stamp.update(Path(__file__).with_name(name).read_bytes())
    cache = folder / "provenance.txt"
    if not cache.exists() or cache.read_text() != stamp.hexdigest():
        propose(job, recipe, folder, source)
        cache.write_text(stamp.hexdigest())
    data = load_curves(folder / "sculpt.npz")
    routes = np.load(folder / "routes.npz")
    ids, groups = routes["ids"], routes["groups"]
    src = data["points"]
    summary = json.loads((folder / "proposals.json").read_text())
    accepted, report = select_families(
        job.capture,
        s,
        recipe["views"],
        src,
        data["radii"],
        ids,
        routes["points"],
        groups,
    )
    selected = ids[accepted]
    src[selected] = routes["points"][accepted]
    offset = int(data["contour"].max()) + 1
    stereo = groups[accepted] < len(summary["stereo"])
    infill = groups[accepted] >= len(summary["stereo"]) + len(recipe.get("arcs", []))
    data["contour"][selected[~infill]] = offset + groups[accepted][~infill]
    data.setdefault("route", np.full(len(src), -1, "i4"))
    data["route"][selected] = groups[accepted]
    report.update(
        accepted=len(selected),
        stereo_strands=int(stereo.sum()),
        arc_strands=int((~(stereo | infill)).sum()),
        underlayer_strands=int(infill.sum()),
        contoured=int((data["contour"] >= 0).sum()),
    )
    (folder / "screen.json").write_text(json.dumps(report, indent=2))
    if "dress_part" in recipe:
        from .hair_sculpt import dress_part

        stats = dress_part(s, job._probe(), data, recipe["dress_part"])
        (folder / "dressing.json").write_text(json.dumps(stats, indent=2))
    if "forward_wave" in recipe:
        from .drape import forward_wave

        with np.load(job.fitted()) as fitted:
            report = forward_wave(
                s, job._probe(), data, fitted["curves"], **recipe["forward_wave"]
            )
        (folder / "drape.json").write_text(json.dumps(report, indent=2))
    if automatic:
        from .drape import forward_wave
        from .hair_groom import strand_shape

        reports = []
        probe = job._probe()
        for controls in waves(s, fit):
            metrics = forward_wave(s, probe, data, fit, **controls)
            reports.append({"settings": controls, **metrics})
        p = data["points"]
        candidate = p.copy()
        from .production import spread_curtain

        changed = 0 if s.measured else round_ends(s, candidate, fit)
        curtain = spread_curtain(s, candidate) if changed else 0
        _, bad = strand_shape(candidate)
        p[~bad] = candidate[~bad]
        (folder / "drape.json").write_text(
            json.dumps(
                {
                    "waves": reports,
                    "hem": changed,
                    "spread": curtain,
                    "reverted": int(bad.sum()),
                },
                indent=2,
            )
        )
    if automatic and s.measured:
        from .banks import finish_banks
        from .config import domain
        from .path_flux import Host, redistribute
        from .root_throat import dimensional_arch, pair_crossings, rebind
        from .supply import curtain_target

        excluded = ~domain(job.mesh)[1]
        host = Host(s.v, s.t, s.eligible, s.t[excluded], s.part, job._probe())
        field = job.measured()
        rng = np.random.default_rng(47)
        curtain = curtain_target(s.config, job.field())
        edits = {}
        if curtain is not None:
            edits["transport"] = redistribute(host, data, field, rng, curtain=curtain)
        edits["pairing"] = pair_crossings(host, data)
        edits["slots"] = rebind(host, data, rng)
        roots = {**dimensional_arch(host, data, field), **edits}
        roots["banks"] = finish_banks(host, data, field, s)
        (folder / "arches.json").write_text(json.dumps(roots, indent=2))
    save_curves(output / "groom.npz", data)
    del data, src, s
    job.check(output)
