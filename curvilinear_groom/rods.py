"""Orchestrate an optical-depth constrained fit from a physical seed archive."""

from dataclasses import asdict

import numpy as np

from .config import domain
from .direct_fit import photograph
from .fiber_fit import fit_material
from .optical_depth import ScalpChart
from .path_flux import Host
from .refine import load_curves, save_curves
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
from .strand_fit import Solid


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
    probe = job._probe()
    allowed = domain(job.mesh)[1]
    head = Host(scalp.v, scalp.t, scalp.eligible, scalp.t[~allowed], scalp.part, probe)
    chart = ScalpChart.build(head, field, quantile=quantile)
    np.savez(stage / "chart.npz", **asdict(chart))
    body = job.standing(scalp)
    host = head
    if body is not scalp:
        ids = np.flatnonzero(allowed[: len(body.t)])
        ok = np.zeros(len(body.t), bool)
        ok[ids] = (scalp.v[scalp.t[ids]] == body.v[body.t[ids]]).all((1, 2))
        host = Host(body.v, body.t, scalp.eligible, body.t[~ok], scalp.part, probe)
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
        copies=int(np.ceil(target / count)),
    )
    np.save(stage / "settled.npy", settled)
    settled = packed_envelope(
        settled, subset(52), chart, copies=int(np.ceil(target / count)), field=field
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
        restored = crown_contrast(settled, chart, views, copies=target / count)
    else:
        from .ridge_relief import support_sheet

        restored = support_sheet(settled, chart, field)
    hierarchy_state["change"] += restored - settled
    settled = restored
    model["macro"] = hierarchy_state["macro"]
    np.savez(stage / "hierarchy.npz", points=settled, **hierarchy_state)
    out, stats = synthesize(
        host, scalp, chart, g, seed, model, settled, target=target, views=subset(52)
    )
    intrinsic, lighting = fit_material(
        out,
        settled,
        seed["feather"],
        chart.center,
        views,
        device=job.device,
        batch=batch,
        **(optics or {}),
    )
    np.savez(stage / "optics.npz", **intrinsic)
    save_curves(stage / "groom.npz", out)
    return dict(
        manifest=job.tag,
        train=job.train,
        source="measured" if measured else "physical",
        reflectance=calibration,
        routes=len(g["points"]),
        drape=drape,
        fit=fit,
        packing=packing,
        hierarchy=wave,
        optics=lighting,
        **stats,
    )
