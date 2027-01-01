"""Manifest-driven public API. Each stage consumes only its predecessors."""

import hashlib
import json
import os
import subprocess
import tempfile
from copy import copy
from pathlib import Path

import numpy as np

from .config import domain, load_mesh
from .glb import _streams, read_glb
from .hair_curls import breakup
from .hair_export import bound_curves, controls
from .hair_finish import release, style
from .hair_fit import Scalp, feed, lift_strokes
from .hair_groom import bundles, children, export, verify_arrays
from .hair_lod import write_lines
from .hair_motion import witness
from .hair_volume import Capture, Volume, validate_views
from .hair_wisps import split_ends
from .raycast import EmbreeScene, TriangleMesh
from .strand_clearance import Probe
from .view_sampling import select_views, subset_photographs


def excluded_seats(mesh, probe, points, radii, *, body=None):
    """Restrict the seating exception to unchanged growth triangles, in mm."""
    _, allowed = domain(mesh)
    v, t = mesh["vertices"], mesh["triangles"]
    if body is not None:
        # A cut host can have a closing cap where the uncut bust continues.
        # A reused face index alone does not authorize a different triangle.
        candidates = np.flatnonzero(allowed[: len(body.t)])
        same = (v[t[candidates]] == body.v[body.t[candidates]]).all((1, 2))
        v, t = body.v, body.t
        allowed = np.zeros(len(t), bool)
        allowed[candidates[same]] = True
    if allowed.all():
        return np.zeros(len(points), bool)
    hits = probe.query(
        v * 0.001,
        t[~allowed],
        points[:, :2] * 0.001,
        radii[:, :2] * 0.001,
        seated=False,
    )
    return hits.any(axis=1)


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")


def load(path):
    with np.load(path) as data:
        return dict(data)


def native(folder, blender):
    with tempfile.TemporaryDirectory() as profile:
        env = os.environ.copy()
        for key in ["PYTHONHOME", "PYTHONPATH"]:
            env.pop(key, None)
        for name in ("CONFIG", "SCRIPTS", "DATAFILES", "EXTENSIONS", "RESOURCES"):
            dest = Path(profile) / name
            dest.mkdir()
            env["BLENDER_USER_" + name] = str(dest)
        subprocess.run(
            [
                str(blender),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                str(Path(__file__).with_name("hair_blender.py")),
                "--",
                str(folder.resolve()),
            ],
            env=env,
            check=True,
        )


class Pipeline:
    def __init__(self, manifest, *, device="cpu", blender=None):
        manifest = Path(manifest)
        self.device = device
        self.blender = blender
        self.root = root = manifest.resolve().parent
        self.meta = m = json.loads(manifest.read_text("utf8"))
        if m.get("rods") is not None and m.get("direct") is not None:
            raise ValueError("Choose one final fit, rods or direct")
        self.capture = Capture(manifest)
        recover = m.get("recover_dark_strands", False)
        if type(recover) is not bool or (
            recover
            and (
                not m.get("separate_hair")
                or self.capture.mode != "dark"
                or m.get("rods") is None
            )
        ):
            raise ValueError(
                "recover_dark_strands needs automatic dark hair separation and rods"
            )
        self.train, self.hold = m["train"], m["hold"]
        validate_views(len(self.capture.frames), self.train, self.hold, m)
        for ids in [
            m.get("prune", []),
            m.get("volume", []),
            map(int, m.get("strokes", {})),
            map(int, m.get("contours", {})),
        ]:
            if not set(ids) <= set(self.train):
                raise ValueError("All fitting data must be training rows")
        self.mesh = load_mesh(
            root / m["mesh"],
            root / m["masks"] if "masks" in m else None,
            m.get("mm_per_unit", 1),
        )
        if (
            m.get("separate_hair")
            and "group_names" in self.mesh
            and not {"scalp", "scalp_faces"}.intersection(self.mesh)
        ):
            from .config import scalp_masks

            self.mesh.update(scalp_masks(self.mesh))
        self.tag = hashlib.sha256(manifest.read_bytes()).hexdigest()

    def _probe(self):
        # Never launch a pre-existing executable supplied alongside an input.
        if not hasattr(self, "_cache"):
            self._cache = tempfile.TemporaryDirectory(prefix="curves-")
        return Probe(self._cache.name)

    def head(self):
        """Warn before solving if the head mesh and the captured skin disagree."""
        from .head_check import check, exposed_skin, skin_points

        name = self.meta.get("skin", self.meta.get("splats", "splats.npz"))
        archive = load(self.root / name)
        if "skin" in self.meta:
            points = np.asarray(archive["x"], float)
        elif "skin" in archive:
            points = skin_points(archive)
        else:
            points = exposed_skin(archive, self.capture, self.mesh, self.views(16))
        report = check(
            points, self.mesh["vertices"], self.mesh["triangles"], self._probe()
        )
        save(self.root / "head-check.json", report | {"manifest": self.tag})
        print({"head": report}, flush=True)
        return report

    def run(self):
        """From calibrated inputs to the checked, refined default groom."""
        if "splats" not in self.meta and not (self.root / "splats.npz").exists():
            self.gaussians()
        self.head()
        self.flow()
        self.volume()
        self.fit()
        self.optimize()
        self.groom()
        self.finish()

    def gaussians(self):
        from .gaussians import fit_dense, fit_field

        options = self.meta.get("dense_gaussians")
        fit = fit_dense if options is not None else fit_field
        fit(
            self.capture,
            self.train,
            self.mesh,
            self.root / "splats.npz",
            device=self.device,
            **dict(options or {}),
        )

    def views(self, count):
        return select_views(getattr(self, "capture", None), self.train, count)

    def flow(self):
        """Measure strand directions in the training photographs."""
        from .flow import disagreement, measure, spread

        a = self.field(raw=True)
        separation = None
        if self.meta.get("separate_hair"):
            from .fiber_evidence import separate

            a, separation = separate(
                self.capture,
                self.mesh,
                a,
                self.views(40),
                self._probe(),
                recover_dark_strands=self.meta.get("recover_dark_strands", False),
            )
            np.savez(self.root / "hair-field.npz", **a, manifest=np.asarray(self.tag))
        width = np.ptp(self.mesh["vertices"][domain(self.mesh)[0], 0])
        scale = width / 146
        rows = self.meta.get("flow_views", self.views(160))
        if not set(rows) <= set(self.train):
            raise ValueError("Strand directions need training rows")
        found = measure(self.capture, self.mesh, a, rows, scale)
        np.savez(self.root / "flow.npz", **found)
        report = {"manifest": self.tag, "views": rows, "points": len(found["x"])}
        if separation is not None:
            report["separation"] = separation
        if getattr(self.capture, "view_plan", None) is not None:
            report["direction_support"] = spread(self.capture.W[rows]).tolist()
        # Keep raw rod jobs blind to validation photographs, including diagnostics.
        if self.meta.get("rods") is None:
            axes = np.linalg.eigh(a["cov"][found["index"]])[1][:, :, 2]
            packed = dict(found, direction=axes)
            for name, field in (("measured", found), ("covariance", packed)):
                report[name + "_degrees"] = disagreement(
                    self.capture, self.mesh, a, field, self.hold, scale
                )
        save(self.root / "flow.json", report)
        print(
            {"points": len(found["x"])}
            | {
                k: float(np.mean(v)) for k, v in report.items() if k.endswith("degrees")
            },
            flush=True,
        )

    def steps(self):
        measured = (self.root / "flow.npz").exists()
        return self.meta.get("steps", 600 if measured else 100)

    def fitted(self):
        """The optimized guides."""
        return self.root / f"fit-{self.steps()}.npz"

    def measured(self):
        path = self.root / "flow.npz"
        if not path.exists():
            return None
        if json.loads((self.root / "flow.json").read_text())["manifest"] != self.tag:
            raise ValueError("Changed manifest, measure strand directions again")
        return load(path)

    def field_path(self, *, raw=False):
        if self.meta.get("separate_hair") and not raw:
            return self.root / "hair-field.npz"
        return self.root / self.meta.get("splats", "splats.npz")

    def field(self, *, raw=False):
        a = load(self.field_path(raw=raw))
        if self.meta.get("separate_hair") and not raw:
            if a.pop("manifest").item() != self.tag:
                raise ValueError("Changed capture, repeat hair separation in flow")
            if ("dark_ridge" in a) != self.meta.get("recover_dark_strands", False):
                raise ValueError("Ridge evidence disagrees with the capture manifest")
        if "train" not in a:
            raise ValueError(
                "Declare upstream Gaussian training row IDs in the splat archive"
            )
        validate_views(len(self.capture.frames), a["train"].tolist(), self.hold)
        if not set(a["train"]) <= set(self.train):
            raise ValueError("Foreign training views")
        return a

    def _seed_fields(self):
        from .dark_ridges import keyed

        return keyed(self.field(), self.measured())

    def volume(self):
        m = self.meta
        a, flow = self._seed_fields()
        v = Volume.build(
            self.capture,
            a,
            m.get("volume", self.views(48)),
            m.get("voxel_mm", 2.5),
            flow,
        )
        v.save(self.root / "volume.npz")
        save(
            self.root / "split.json",
            {
                "manifest": self.tag,
                "train": self.train,
                "hold": self.hold,
                "active": int((v.support > 0).sum()),
            },
        )

    def surface(self):
        if json.loads((self.root / "split.json").read_text())["manifest"] != self.tag:
            raise ValueError("Changed manifest, rebuild volume and dependent stages")
        v = Volume(**load(self.root / "volume.npz"))
        from .auto_seed import boundary, defaults, local_bounds

        inferred = boundary(self.mesh, v)
        flow = self.measured()
        if flow is not None and (self.root / "part.json").exists():
            inferred["part_x_by_z"] = json.loads((self.root / "part.json").read_text())
        bounds = local_bounds(inferred, self.meta.get("bounds", {}))
        save(self.root / "bounds.json", bounds)
        style = defaults(
            self.mesh,
            v,
            self.meta.get("style", {}),
            self.field_path(),
        )
        s = Scalp(self.mesh, v, bounds, style, measured=flow is not None)
        save(self.root / "style.json", vars(s.config))
        if s.measured and "body" in self.meta:
            body = self.standing(s)
            s.torso = EmbreeScene()
            TriangleMesh(s.torso, body.v.astype("f4"), body.t.astype("i4"))
        return v, s

    def auto_seed(self):
        """Compatibility entry point for the same combined guide stage."""
        self.fit()

    def fit(self):
        from .auto_seed import combine, seed

        source, flow = self._seed_fields()
        options = self.meta.get("auto_seed", {})
        if flow is None:
            v, s = self.surface()
            initial = seed(s, v, source, options.get("count", 180))
        else:
            from . import flow_guides

            scene = Volume(**load(self.root / "volume.npz"))
            scene = Scalp(self.mesh, scene).scene
            width = np.ptp(self.mesh["vertices"][domain(self.mesh)[0], 0])
            line = flow_guides.part_line(
                self.capture, self.mesh, scene, flow, self.train, width / 146
            )
            save(self.root / "part.json", line.tolist())
            v, s = self.surface()
            initial = flow_guides.seed(
                s,
                flow,
                source,
                options.get("count", 1600),
                self.capture,
                self.views(28),
            )
        if self.meta.get("strokes"):
            p, h, w, g, confidence, view = lift_strokes(
                self.meta["strokes"], self.capture, v, s
            )
            manual = {
                "curves": feed(s, p, h, w, self.device),
                "host": h,
                "width": w,
                "gray": g,
                "confidence": confidence,
                "view": view,
            }
            initial = combine(initial, manual)
        self._initial(s, initial)

    def _initial(self, s, initial):
        np.savez(self.root / "initial.npz", **initial)
        np.savez(
            self.root / "eligibility.npz",
            eligible=s.eligible,
            density=s.density,
            prob=s.prob,
        )

    def optimize(self):
        from .hair_optimize import optimize

        _, s = self.surface()
        m = self.meta
        if m.get("rods") is not None:
            # Use measured streamlines for the physical seed. The optical
            # stage is the only inverse-rendering solve in this route.
            from .strand_fit import prepare_guides

            initial = load(self.root / "initial.npz")
            initial["curves"] = prepare_guides(initial["curves"], s.config.scale)
            if m.get("recover_dark_strands"):
                from .dark_ridges import extend

                initial = extend(
                    initial,
                    s,
                    self.measured(),
                    self.field(),
                    self.capture,
                    self.views(28),
                    self._probe(),
                )
            np.savez(self.fitted(), **initial)
            return
        if s.measured:
            from .strand_fit import fit

            fit(
                self.capture,
                s,
                self._probe(),
                load(self.root / "initial.npz"),
                self.root,
                self.device,
                self.train,
                self.hold,
                self.steps(),
                {"skip": m.get("skip", []), **m.get("optimization", {})},
            )
            return
        optimize(
            self.capture,
            s,
            load(self.root / "initial.npz"),
            self.root,
            self.device,
            m.get("size", 224 if self.device == "cuda" else 128),
            self.steps(),
            m.get("kernel", "beta"),
            self.train,
            self.hold,
            projection="gsplat",
            options=m.get(
                "optimization",
                {"knot_mm": 17, "batch": 4, "fine": max(m.get("size", 224), 448)}
                if self.device == "cuda"
                else {"batch": 4},
            ),
        )

    def _route_seed(self):
        # Explicit post-growth edits still need the full physical groom.
        # Strokes and bounds have already entered the measured guides.
        m = self.meta
        return (
            m.get("rods") is not None
            and not any(m.get(k) for k in ("contours", "refine", "curls"))
            and (self.root / "flow.npz").is_file()
        )

    def groom(self):
        _, s = self.surface()
        m = self.meta
        rng = np.random.default_rng(47)
        probe = self._probe()
        poses = {"neutral": s.v * 0.001}
        fit = load(self.fitted())
        sections = m.get("sections", True)
        views = m.get("prune", self.views(12))
        extra = None
        if m.get("recover_dark_strands") and self._route_seed():
            start = len(load(self.root / "initial.npz")["curves"])
            extra = {k: v[start:] for k, v in fit.items()}
            fit = {k: v[:start] for k, v in fit.items()}
        if s.measured:
            from .supply import curtain_target

            field = self.field()
            if extra is not None:
                from .dark_ridges import keyed

                field, _ = keyed(field)
            s.curtain = curtain_target(s.config, field)
        q, h, b, owner = bundles(
            s, fit, probe, rng, m.get("bundles", 15000), sections, m.get("profile")
        )
        if self._route_seed():
            from .rod_routes import measured_routes

            routes = measured_routes(self, q, h, b, owner)
            if extra is not None:
                from .dark_ridges import insert_routes

                insert_routes(s, probe, extra, start, routes, m["rods"])

            np.savez(self.root / "routes.npz", route_manifest=self.tag, **routes)
            save(
                self.root / "growth.json",
                {
                    "manifest": self.tag,
                    "measured_routes": len(q),
                    "guides": len(fit["curves"])
                    + (len(extra["curves"]) if extra is not None else 0),
                    "train": self.views(64),
                },
            )
            return
        valid, guides = export(
            self.root / "bundles.npz",
            s,
            probe,
            q,
            h,
            b,
            owner,
            rng,
            poses,
            self.capture,
            views,
            np.zeros(len(q), bool),
            sections,
        )
        p, h, b, owner = children(s, q[valid], rng, m.get("copies", 14), sections)
        _, fibers = export(
            self.root / "children.npz",
            s,
            probe,
            p,
            h,
            b,
            owner,
            rng,
            poses,
            self.capture,
            views,
            np.zeros(len(p), bool),
            sections,
        )
        save(self.root / "growth.json", {"guides": guides, "fibers": fibers})

    def finish(self):
        if (self.root / "export").exists():
            raise FileExistsError("Preserve the exported groom in its current job")
        if self._route_seed():
            self.rods(fresh=True, routes=True)
            return
        (self.root / "undraped.npz").unlink(missing_ok=True)
        (self.root / "rods.json").unlink(missing_ok=True)
        v, s = self.surface()
        rng = np.random.default_rng(374)
        sections = self.meta.get("sections", True)
        if s.measured:
            from .supply import curtain_target

            s.curtain = curtain_target(s.config, self.field())
        candidate, stats = style(s, load(self.root / "children.npz"), rng, sections)
        if self.meta.get("curls", bool(self.meta.get("contours"))):
            stats["curls"] = breakup(
                candidate,
                load(self.root / "bundles.npz"),
                v,
                self.capture,
                self.meta.get("contours", {}),
                sections=sections,
                cohesion=s.config.cohesion,
            )
        if "profile" in self.meta:
            from .hair_profile import compact

            candidate["points"] = compact(
                candidate["points"], self.meta["profile"]
            ).astype("f4")
        if self.meta.get("wisps", True):
            selected = split_ends(
                candidate["points"],
                candidate["radii"],
                candidate["contour"],
                candidate["contour"],
                rng,
                s.config,
            )
            candidate["wisp"] |= selected
            stats["split_tips"] = int(selected.sum())
        from .finish_fields import pigment, settle
        from .production import crown

        stats["settling"] = settle(
            candidate["points"], v, **self.meta.get("settling", {})
        )
        # Measured guides already carry the height of the crown.
        if self.measured() is None:
            stats["crown"] = crown(s, candidate["points"])
        source = self.field()
        mode = self.meta.get(
            "color_mode", "splat" if "rgb" in source and not s.config.legacy else "flat"
        )
        if mode == "splat":
            if not set(source["train"]) <= set(self.train):
                raise ValueError("Foreign pigment views")
            stats["pigment"] = pigment(candidate, v, source)
        elif mode != "flat":
            raise ValueError("Unknown color mode")
        probe = self._probe()
        # Test the entire proximal edge for a second hit, including the first half mm.
        _, returns = probe.seat_contacts(
            s.v * 0.001,
            s.t,
            candidate["points"][:, :2] * 0.001,
            candidate["radii"][:, :2] * 0.001,
        )
        stats["seat_returns_rejected"] = int(returns.sum())
        outside = excluded_seats(
            self.mesh, probe, candidate["points"], candidate["radii"]
        )
        stats["excluded_seats_rejected"] = int(outside.sum())
        candidate = {k: a[~(returns | outside)] for k, a in candidate.items()}
        from .refine import refine

        stage = self.root / "growth"
        stage.mkdir(exist_ok=True)
        release(s, probe, candidate, {"neutral": s.v * 0.001}, stage, stats)
        del candidate, source, v, s
        refine(self)
        if self.meta.get("refine"):
            save(self.root / "overrides.json", self.meta["refine"])
            refine(self, self.root / "overrides.json", inline=True)
        if self.meta.get("rods") is not None:
            self.rods(fresh=True)
        elif self.meta.get("direct") is not None:
            self.direct(fresh=True)
        elif "body" in self.meta:
            (self.root / "groom.npz").replace(self.root / "undraped.npz")
            (self.root / "check.json").replace(self.root / "undraped-check.json")
            self.drape()

    def rods(self, *, fresh=False, routes=False):
        """Build from a raw job or refit a saved seed with coupled optical rods."""
        from shutil import copyfile

        from .rods import reconstruct

        if (self.root / "export").exists():
            raise FileExistsError("Preserve the exported groom in its current job")
        stage = self.root / "rods"
        stage.mkdir(exist_ok=True)
        seed = stage / "seed.npz"
        tag = stage / "source.json"
        source = self.root / "groom.npz"
        if not fresh and not seed.exists() and not source.exists():
            if self.meta.get("direct") is not None:
                raise ValueError("Choose one final fit, rods or direct")
            self.meta["rods"] = self.meta.get("rods") or {}
            return self.run()
        if fresh or not seed.exists():
            base = self.root / "routes.npz" if routes else source
            if routes:
                with np.load(base) as data:
                    if data["route_manifest"].item() != self.tag:
                        raise ValueError("Changed manifest, rebuild measured routes")
            copyfile(base, seed)
            save(tag, {"manifest": self.tag, "source": base.name})
        elif json.loads(tag.read_text())["manifest"] != self.tag:
            raise ValueError("Rebuild the rod seed after changing the manifest")
        report = reconstruct(self, seed, stage, **(self.meta.get("rods") or {}))
        self.check(stage, standing=True)
        save(stage / "report.json", report)
        candidate = self.root / "qualified-rods.npz"
        copyfile(stage / "groom.npz", candidate)
        candidate.replace(source)
        copyfile(stage / "check.json", self.root / "check.json")
        save(self.root / "rods.json", report)

    def package(self, folder=None, **options):
        """Write curves, simulation rods, shadows and cards for a game engine."""
        from .game_export import package

        return package(self, folder, **options)

    def plates(self, blender, *, folder="plates", samples=256, rows=None):
        """Path trace the groom from the held-out cameras."""
        from .known_hair import plates

        return plates(self, blender, self.root / folder, samples=samples, rows=rows)

    def score(self, folder="plates"):
        """Compare rendered plates with the held-out photographs as an eye would."""
        from .known_hair import score_plates

        report = score_plates(self, self.root / folder)
        save(self.root / "eye-score.json", report | {"manifest": self.tag})
        return report

    def lod(self, budgets=None):
        """Resample the learned follicle measure at one or more budgets."""
        from .rods import regenerate

        return regenerate(self, budgets)

    def direct(self, *, fresh=False):
        """Fit connected fibers to original pixels, then qualify and drape."""
        from .direct_fit import fit_schedule, observations
        from .fiber_families import families, parents
        from .path_flux import Host
        from .photo_polish import polish
        from .refine import load_curves, save_curves
        from .ribbons import (
            choose_banks,
            curl_groups,
            launch,
            lining,
            seam_support,
            separate,
        )
        from .strand_fit import Solid

        if (self.root / "export").exists():
            raise FileExistsError("Preserve the exported groom in its current job")
        volume, s = self.surface()
        opts = dict(self.meta.get("direct", {}))
        if self.device == "cpu" and opts.get("count", 42000) > 2048:
            raise ValueError(
                "Use --device cuda for a native fit or request a small CPU count"
            )
        rows = self.views(opts.pop("views", len(self.train)))
        source = self.root / "groom.npz"
        free = self.root / "undraped.npz"
        stage = self.root / "direct"
        stage.mkdir(exist_ok=True)
        seed = stage / "seed.npz"
        if fresh or not seed.exists():
            data = load_curves(
                free if not fresh and "body" in self.meta and free.exists() else source
            )
            save_curves(seed, data)
            save(stage / "source.json", {"manifest": self.tag})
        else:
            if json.loads((stage / "source.json").read_text())["manifest"] != self.tag:
                raise ValueError(
                    "Rebuild the physical seed after changing the manifest"
                )
            data = load_curves(seed)
        probe = self._probe()
        host = Host(s.v, s.t, s.eligible, s.t[~domain(self.mesh)[1]], s.part, probe)
        report = {"train": rows, "separation": separate(host, data, field=self.field())}
        long = report["separation"]["bank_sweep"]
        if long:
            report["departure"] = launch(host, data)
            data = choose_banks(host, data)
        target = opts.pop("target", 102000 if long else 94800)
        solid = Solid(s.v, s.t, probe, 1.0, 10.0, resolution=256)
        views = observations(self.capture, s, rows)
        fitted = stage / "graph.npz"
        opts.setdefault("stations", 42 if long else 28)
        opts.setdefault("steps", 4048 if long else 4116)
        opts.setdefault("interval", 506 if long else 686)
        if long and opts["steps"] >= 8 * len(rows) and opts["steps"] % len(rows) == 0:
            opts.setdefault(
                "freeze_steps", (opts["steps"] // (4 * len(rows))) * len(rows)
            )
        report["optimization"] = fit_schedule(
            data,
            views,
            volume,
            solid,
            len(s.v),
            fitted,
            device=self.device,
            field=self.measured(),
            **opts,
        )
        del solid
        centers, report["physical"] = parents(data, load(fitted), host, long=long)
        del data
        sample = subset_photographs(self.capture, rows, views, 68)
        del views
        report["polish"] = polish(host, centers, sample, strength=1.18)
        if long:
            report["seam"] = seam_support(host, centers)
            centers = choose_banks(host, centers)
        else:
            report["curls"] = curl_groups(host, centers)
        data, report["families"] = families(host, s, centers, target, banks=long)
        del centers
        if long:
            report["lining"] = lining(host, data)
        save_curves(stage / "groom.npz", data)
        save(stage / "report.json", report)
        self.check(stage)
        if "body" in self.meta:
            save_curves(free, data)
            save(
                self.root / "undraped-check.json",
                json.loads((stage / "check.json").read_text()),
            )
            self.drape(sample)
        else:
            save_curves(source, data)
            save(
                self.root / "check.json", json.loads((stage / "check.json").read_text())
            )

    def standing(self, s):
        """The scalp on its whole body when the photographs show only the head."""
        if "body" not in self.meta:
            return s
        body = load_mesh(
            self.root / self.meta["body"], scale=self.meta.get("mm_per_unit", 1)
        )
        v, t = body["vertices"], body["triangles"]
        # Root indices carry over only when both meshes share the scalp.
        if len(t) <= s.eligible.max() or not np.array_equal(
            v[t[s.eligible]], s.v[s.t[s.eligible]]
        ):
            raise ValueError("The body must begin with the triangles of the host")
        s = copy(s)
        s.v, s.t = v, t
        return s

    def drape(self, training=None):
        """Lay the photographed hair over the body the photographs leave out."""
        from .body import lay_over
        from .hair_groom import strand_shape
        from .refine import load_curves, save_curves
        from .strand_clearance import check

        if (self.root / "export").exists():
            raise FileExistsError("Preserve the exported groom in its current job")
        _, s = self.surface()
        data = load_curves(self.root / "undraped.npz")
        grouped = "member" in data and "optimized_id" in data
        if grouped:
            from .direct_fit import observations
            from .fiber_families import drape_family, family_index, hairpins, subset
            from .photo_polish import polish

            bound = data
            rows, link = family_index(bound)
            data = subset(bound, rows)
            if training is None:
                train = self.views(
                    self.meta.get("direct", {}).get("views", len(self.train))
                )
                training = observations(
                    self.capture,
                    s,
                    select_views(self.capture, train, 68),
                )
        options = dict(self.meta.get("drape", {}))
        start = options.pop("start_mm", float(s.v[:, 1].max()) - 12 * s.config.scale)
        s = self.standing(s)
        report = lay_over(data["points"], s.v, s.t, start, s.config.scale, **options)
        field = self.measured()
        if field is not None:
            from .interior_flow import rear_grid
            from .path_flux import Host, close_layers, layers

            host = Host(
                s.v, s.t, s.eligible, np.empty((0, 3), int), s.part, self._probe()
            )
            if (data["points"][:, -1, 1] > host.height).any():
                sample, report["grid"] = rear_grid(host, field, 47)
                report["layers"] = layers(
                    host,
                    data,
                    field,
                    np.random.default_rng(47),
                    share=0.30,
                    interior=sample,
                )
                report["depth_relaxation"] = close_layers(host, data, field)
            del host
        if grouped:
            from .path_flux import Host

            host = Host(
                s.v, s.t, s.eligible, np.empty((0, 3), int), s.part, self._probe()
            )
            if field is not None and "depth_relaxation" in report:
                report["staggered"] = close_layers(host, data, field, staggered=True)
            report["draped_slopes"] = polish(
                host, data, training, strength=1.18, protect_mm=0.19 * host.width
            )
            drape_family(bound, data, rows, link)
            data = bound
            del host
        _, bad = strand_shape(data["points"])
        report["shape_rejected"] = int(bad.sum())
        hits, report["contacts"] = check(
            self._probe(),
            data["points"] * 0.001,
            data["radii"] * 0.001,
            data["host"],
            s.v * 0.001,
            s.t,
        )
        good = ~(bad | hits.any(1))
        if grouped:
            good &= ~hairpins(data["points"])
            good &= ~self._probe().query(
                s.v * 0.001,
                s.t,
                data["points"][:, 1:] * 0.001,
                data["radii"][:, 1:] * 0.001,
                seated=False,
            ).any(1)
            good = (np.bincount(link[~good], minlength=len(rows)) == 0)[link]
        report["retained"] = int(good.sum())
        save_curves(self.root / "groom.npz", {k: a[good] for k, a in data.items()})
        save(self.root / "body.json", report)
        print(report)
        self.check()

    def check(self, folder=None, *, standing=False, mesh=None):
        """Test the unaltered archive on the fit host and optional render host."""
        _, s = self.surface()
        if standing or (
            (not folder or folder == self.root)
            and (
                (self.root / "undraped.npz").exists()
                or (self.root / "rods.json").exists()
            )
        ):
            s = self.standing(s)
        folder = folder or self.root
        path = folder / "groom.npz"
        if mesh is not None:
            from .registered_host import RegisteredHost

            with np.load(path) as archive:
                render = RegisteredHost.load(
                    mesh, path, s, archive["host"], self.meta.get("mm_per_unit", 1)
                )
        with np.load(path) as archive:
            d = {k: archive[k] for k in ("host", "bary", "offsets", "points", "radii")}
        probe = self._probe()
        result = self._check_surface(s, d, probe)
        if mesh is not None:
            checkout = self._check_surface(render, d, probe, registered=True)
            render.confirm()
            record = {
                "manifest": self.tag,
                "registered_host": render.provenance,
                "fit": result,
                "render": checkout,
            }
            print(record, flush=True)
            save(folder / "check-mesh.json", record)
            return render, record
        print(result)
        save(folder / "check.json", result)
        growth = self.root / "growth" / "clearance.json"
        if folder == self.root and growth.is_file():
            stats = json.loads(growth.read_text())
            stats.update(
                retained=result["strands"], final={"neutral": result["neutral"]}
            )
            save(folder / "clearance.json", stats)

    def _check_surface(self, s, d, probe, *, registered=False):
        p, _ = bound_curves(d, s.v, s.t)
        if (
            not np.isin(d["host"], s.eligible).all()
            or not (np.isfinite(d["radii"]) & (d["radii"] > 0)).all()
        ):
            raise ValueError("Invalid root or radii")
        v = s.v * 0.001
        result = verify_arrays(d, s, probe, {"neutral": v})
        r = d["radii"].reshape(p.shape[:2]) * 0.001
        _, returns = probe.seat_contacts(v, s.t, p[:, :2] * 0.001, r[:, :2])
        if excluded_seats(
            self.mesh,
            probe,
            p,
            d["radii"].reshape(p.shape[:2]),
            body=s if registered or "body" in self.meta else None,
        ).any():
            raise ValueError("Seated edge touches an excluded triangle")
        if (
            returns.any()
            or probe.query(v, s.t, p[:, 1:] * 0.001, r[:, 1:], seated=False).any()
        ):
            raise ValueError("Unexpected proximal or shaft contact")
        result.update(
            strands=len(p),
            segments=len(p) * (p.shape[1] - 1),
            seat_returns=0,
            excluded_seats=0,
        )
        return result

    def export(self, blender=None, source=None):
        source = source or self.root
        self.check(source)
        folder = source / "export"
        controls(source / "groom.npz", folder, self.meta.get("control_mm", 24))
        fibers = load(folder / "groom.npz")
        ids = np.repeat(fibers["parent"][:, None], 3, axis=1)
        fibers.update(
            guide_ids=ids.astype("u4"),
            guide_weights=np.tile([1.0, 0, 0], (len(ids), 1)).astype("f4"),
        )
        write_lines(folder, self.mesh, fibers, load(folder / "guides.npz"))
        path = folder / "lines.json"
        manifest = json.loads(path.read_text())
        manifest["schema"] = "curvilinear.lss/1"
        save(path, manifest)
        streams, _ = _streams(manifest, *read_glb(folder / "groom.glb"))
        for name, d in streams.items():
            np.column_stack((d["positions"], d["radii"])).astype("<f4").tofile(
                folder / f"{name}-vertices.bin"
            )
            d["segment_indices"].astype("<u4").tofile(folder / f"{name}-indices.bin")
        if blender:
            native(folder, blender)

    def motion(self, source=None):
        source = source or self.root
        v, t = self.mesh["vertices"], self.mesh["triangles"]
        a = 0.22
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        center = v.mean(0)
        poses = [v, (v - center) @ R.T + center, v]
        guides = load(source / "export/guides.npz")
        stats = [witness(guides, t, poses, hz) for hz in (30, 60)]
        if (
            max(
                max(row["end_tip_displacement_mm"], row["max_root_error_mm"])
                for row in stats
            )
            > 1e-4
        ):
            raise ValueError("Root transport drift")
        save(source / "motion.json", stats)
