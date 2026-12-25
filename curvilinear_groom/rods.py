"""Orchestrate an optical-depth constrained fit from a physical seed archive."""

import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .airy_layer import add_airy_layer, restore_airy, save_airy
from .config import domain
from .direct_fit import photograph
from .face_frame import gather_strays, hug_ears, match_outline, stagger_turns
from .fiber_finish import Patterns, apply_finish, fit_finish
from .fiber_fit import apply_material, fit_material, pigment_reach
from .follicle_lod import design_count, sample_distribution
from .light_meter import meter
from .optical_depth import ScalpChart
from .part_banks import cover_bare, crown_dip, open_banks, open_part
from .path_flux import Host
from .refine import load_curves, save_curves
from .render_residual import residual, shift_pigment
from .rod_fit import optimize_rods
from .rod_geometry import (
    crown_contrast,
    distances,
    envelope,
    packed_envelope,
    reduce_guides,
)
from .rod_hierarchy import fit_hierarchy
from .rod_packing import settle_rods
from .rod_skin import synthesize
from .root_fit import fit_distribution
from .strand_fit import Solid


def hosts(job, scalp):
    """One contact model for fitting, progressive sampling and replay."""
    probe = job._probe()
    allowed = domain(job.mesh)[1]
    head = Host(scalp.v, scalp.t, scalp.eligible, scalp.t[~allowed], scalp.part, probe)
    body = job.standing(scalp)
    host = head
    if body is not scalp:
        ids = np.flatnonzero(allowed[: len(body.t)])
        ok = np.zeros(len(body.t), bool)
        ok[ids] = (scalp.v[scalp.t[ids]] == body.v[body.t[ids]]).all((1, 2))
        host = Host(body.v, body.t, scalp.eligible, body.t[~ok], scalp.part, probe)
    return head, host, body


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def budgets_for(count, budgets):
    if budgets is None:
        budgets = sorted(
            {min(w, max(1, round(count * w / 94000))) for w in (5000, 25000)}
        )
    if (
        not isinstance(budgets, (list, tuple))
        or not budgets
        or len(budgets) > 16
        or any(type(b) is not int or not 1 <= b <= count for b in budgets)
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError(
            "Expected distinct positive LOD budgets within the model capacity"
        )
    return sorted(budgets)


def write_lods(job, data, source_count, budgets):
    """Only promote a prefix after a separate, full clearance pass."""
    out = job.root / "lods"
    out.mkdir(exist_ok=True)
    reports = {}
    for n in budgets:
        if n > len(data["host"]):
            raise ValueError("Unmaterialized LOD request")
        subset = {k: v[:n] for k, v in data.items()}
        counts = np.bincount(subset["parent"])
        info = {
            "manifest": job.tag,
            "strands": n,
            "source": source_count,
            "groups": len(np.unique(subset["macro"])),
            "bundles": int(np.sum(counts > 0)),
            "mean_multiplicity": source_count / n,
        }
        folder = out / str(n)
        with tempfile.TemporaryDirectory(dir=out) as name:
            stage = Path(name)
            save_curves(stage / "groom.npz", subset)
            job.check(stage, standing=True)
            (stage / "report.json").write_text(
                json.dumps(info, indent=2), encoding="utf8"
            )
            folder.mkdir(exist_ok=True)
            for entry in ("groom.npz", "check.json", "report.json"):
                (stage / entry).replace(folder / entry)
        reports[str(n)] = info
    return reports


def regenerate(job, budgets=None):
    """Resample a frozen model. Never read hero fibers or invoke an optimizer."""
    stage = job.root / "rods"
    with np.load(stage / "transport.npz") as archive:
        model = dict(archive)
    if model["manifest"].item() != job.tag:
        raise ValueError("Changed manifest, refit scalp transport")
    limit = (
        model.get("requested", model["capacity"])
        if budgets is None
        else model["capacity"]
    )
    budgets = budgets_for(int(limit), budgets)
    for name in ("quadrature", "optics"):
        if _digest(stage / (name + ".npz")) != model[name + "_sha256"].item():
            raise ValueError("Inconsistent transport model")
    source = load_curves(stage / "quadrature.npz")
    with np.load(stage / "optics.npz") as archive:
        optics = dict(archive)
    _, scalp = job.surface()
    _, host, _ = hosts(job, scalp)
    out, _ = sample_distribution(source, model, optics, host, scalp, max(budgets))
    if "airy_sha256" in model:
        if _digest(stage / "airy.npz") != model["airy_sha256"].item():
            raise ValueError("Inconsistent transport model")
        restore_airy(stage / "airy.npz", out)
        apply_material(out, optics)
    return write_lods(job, out, int(model["source_count"]), budgets)


def reconstruct(
    job,
    source,
    stage,
    *,
    count=6200,
    target=94000,
    steps=None,
    batch=8,
    modes=16,
    stations=56,
    quantile=0.88,
    hierarchy=None,
    optics=None,
    transport=None,
    finish=None,
):
    """Recover guides and resynthesize every strand. Never read held-out photos."""
    if any(type(x) is not int for x in (count, target, batch, modes, stations)) or not (
        4 <= modes <= stations
        and 0 < quantile < 1
        and (steps is None or (type(steps) is int and steps > 0))
    ):
        raise ValueError("Invalid optical rod controls")
    if not 8 <= batch <= min(16, len(job.train)) or not 0 < target <= 20 * count:
        raise ValueError("Invalid rod budget or too few training cameras")
    if job.device == "cpu" and count > 512:
        raise ValueError("Use --device cuda for production rod fitting")
    if hierarchy is not None and (
        not isinstance(hierarchy, dict)
        or set(hierarchy)
        - {
            "steps",
            "count",
            "random_seed",
            "ridge_weight",
            "cohesion",
            "lr",
            "relief_strength",
        }
    ):
        raise ValueError("Unknown ribbon controls")
    if optics is not None and (
        not isinstance(optics, dict)
        or set(optics) - {"steps", "resolution", "knots", "random_seed"}
    ):
        raise ValueError("Unknown optical inversion controls")
    if transport is not None and (
        not isinstance(transport, dict)
        or set(transport) - {"steps", "resolution", "samples", "random_seed"}
    ):
        raise ValueError("Unknown scalp transport controls")
    if finish is not None and (
        not isinstance(finish, dict)
        or set(finish)
        - {
            "steps",
            "resolution",
            "knots",
            "weights",
            "random_seed",
            "lr",
            "lock_lr",
            "bias",
        }
    ):
        raise ValueError("Unknown finishing controls")
    quadrature = design_count(count)
    if target > 2 * quadrature:
        raise ValueError("Requested output exceeds the supported quadrature")
    _, scalp = job.surface()
    field = job.field()
    with np.load(source) as archive:
        measured = "route_manifest" in archive
        if measured and archive["route_manifest"].item() != job.tag:
            raise ValueError("Measured routes belong to a different capture")
        g = dict(archive) if measured else load_curves(source)
    calibration = {
        k: np.median(g[k], axis=0).tolist()
        for k in ("root_colors", "colors", "tip_colors")
        if k in g
    }
    head, host, body = hosts(job, scalp)
    probe = job._probe()
    opened = 0
    if np.median(distances(g["points"]).sum(1)) > 1.45 * head.width:
        g, opened = open_part(head, g, np.random.default_rng(902))
    chart = ScalpChart.build(head, field, quantile=quantile)
    np.savez(stage / "chart.npz", **asdict(chart))
    solid = Solid(body.v, body.t, probe, 1.0, 10.0, resolution=256)
    # The inverse solver needs neither dual cells nor the legacy distance map.
    # Drop them per view so a full camera pool fits in workstation memory.
    from concurrent.futures import ThreadPoolExecutor

    def observation(index):
        view = photograph(job.capture, scalp, index)
        del view["cell"], view["away"]
        return view

    with ThreadPoolExecutor(max_workers=4) as workers:
        views = list(workers.map(observation, job.train))

    def subset(n):
        return [
            views[i]
            for i in np.linspace(0, len(views) - 1, min(n, len(views)), dtype=int)
        ]

    seed = reduce_guides(
        g, head, chart, subset(42), field=field, count=count, stations=stations
    )
    drape = {}
    if measured and body is not scalp:
        from .rod_routes import drape_rest

        drape = drape_rest(job, scalp, body, seed)
    np.savez(stage / "rest.npz", **seed)
    long = np.median(distances(seed["rest"]).sum(1)) > 1.45 * head.width
    if steps is None:
        steps = max(480 if long else 944, (len(views) + batch - 1) // batch)
    model, fit = optimize_rods(
        seed,
        views,
        solid,
        device=job.device,
        modes=modes,
        batch=batch,
        steps=steps,
        angle_weight=1.65 if long else 2.28,
        silhouette_weight=7.0 if long else 10.8,
    )
    np.savez(stage / "fit.npz", **model)
    model["points"] = envelope(
        model["points"], chart, subset(52), strength=1.24 if long else 0.22
    )
    settled, packing = settle_rods(
        model,
        seed,
        solid,
        device=job.device,
        stations=192 if long else 128,
        copies=int(np.ceil(quadrature / count)),
    )
    np.save(stage / "settled.npy", settled)
    settled = packed_envelope(
        settled, subset(52), chart, copies=int(np.ceil(quadrature / count)), field=field
    )
    settled, hierarchy_state, wave = fit_hierarchy(
        settled,
        seed,
        views,
        solid,
        chart.center,
        long=long,
        device=job.device,
        batch=batch,
        **(hierarchy or {}),
    )
    if long:
        restored = crown_contrast(settled, chart, views, copies=quadrature / count)
    else:
        from .ridge_relief import support_sheet

        restored = support_sheet(settled, chart, field)
    hierarchy_state["change"] += restored - settled
    settled = restored
    model["macro"] = hierarchy_state["macro"]
    np.savez(stage / "hierarchy.npz", points=settled, **hierarchy_state)
    layered = 0
    if long:
        settled, g, seed, layered = open_banks(
            host,
            chart,
            g,
            seed,
            settled,
            np.random.default_rng(903),
            copies=quadrature / count,
        )
    out, stats = synthesize(
        host, scalp, chart, g, seed, model, settled, target=quadrature, views=subset(52)
    )
    carriers = stats.pop("carriers")
    mesh = job.mesh
    reading = meter(subset(40), mesh["vertices"], mesh["triangles"])
    out["pigment_mm"] = pigment_reach(out)
    intrinsic, lighting = fit_material(
        out,
        settled,
        seed["feather"],
        chart.center,
        views,
        device=job.device,
        batch=batch,
        meter=None if reading is None else reading[0],
        **(optics or {}),
    )
    lighting["skin_reading"] = None if reading is None else reading[1]
    patterns = Patterns.build(
        out, carriers, seed["normal"], chart.center, host.side(carriers[:, 0])
    )
    finish, traced = dict(finish or {}), None
    blender = getattr(job, "blender", None)
    if blender and "bias" not in finish:
        # A few path traced views tell how the fast renderer differs.
        traced = residual(job, blender, out, intrinsic)
        finish["bias"] = traced["bias"]
        intrinsic = shift_pigment(intrinsic, traced["pigment"])
        apply_material(out, intrinsic)
    shape, finishing = fit_finish(
        out,
        patterns,
        intrinsic,
        views,
        chart.center,
        device=job.device,
        batch=batch,
        **finish,
    )
    finishing["path_tracer"] = traced
    finishing["applied"] = apply_finish(out, patterns, shape, host)
    if long:
        finishing["covered"] = cover_bare(host, out, np.random.default_rng(904))
        finishing["hugged"] = hug_ears(out, host)
        finishing["staggered"] = stagger_turns(out, host, np.random.default_rng(905))
        finishing["gathered"] = gather_strays(out, host)
        finishing["matched"] = match_outline(out, host, subset(64))
    apply_material(out, intrinsic)
    np.savez(stage / "finish.npz", **shape)
    # The design measure is independent of the output budget. Save patch
    # geometry before fitting any scalp controls.
    save_curves(stage / "quadrature.npz", out)
    np.savez(stage / "optics.npz", **intrinsic)
    model, allocation = fit_distribution(
        out, head, chart, views, device=job.device, batch=batch, **(transport or {})
    )
    model.update(
        manifest=np.asarray(job.tag),
        capacity=np.int64(min(20 * count, 2 * quadrature)),
        requested=np.int64(target),
        quadrature_sha256=np.asarray(_digest(stage / "quadrature.npz")),
        optics_sha256=np.asarray(_digest(stage / "optics.npz")),
    )
    out, draw = sample_distribution(out, model, intrinsic, host, scalp, target)
    # Loose hair is judged against the strands outside the matte, which every
    # fit above has to ignore.
    airy = add_airy_layer(
        out, host, subset(48), np.random.default_rng(1210), curly=not long
    )
    apply_material(out, intrinsic)
    save_airy(stage / "airy.npz", out)
    model["airy_sha256"] = np.asarray(_digest(stage / "airy.npz"))
    np.savez(stage / "transport.npz", **model)
    save_curves(stage / "groom.npz", out)
    lods = write_lods(job, out, quadrature, budgets_for(target, None))
    counts = np.bincount(out["parent"])
    stats.update(
        retained=target,
        bundles=int((counts > 0).sum()),
        max_bundle=int(counts.max()),
        wisps=int(out["wisp"].sum()),
        fine=int(out["fine"].sum()),
        extended=int(out["extended"].sum()),
        outer=int(out["outer"].sum()),
    )
    allocation.update(draw=draw, visits=model["visits"].tolist())
    return dict(
        manifest=job.tag,
        train=job.train,
        source="measured" if measured else "physical",
        reflectance=calibration,
        routes=len(g["points"]),
        opened=opened,
        layered=layered,
        airy=airy,
        crown_dip_mm=crown_dip(host, out["points"][out["airy"] == 0]) if long else None,
        drape=drape,
        fit=fit,
        packing=packing,
        hierarchy=wave,
        optics=lighting,
        finish=finishing,
        transport=allocation,
        lods=lods,
        **stats,
    )
