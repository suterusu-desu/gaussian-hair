"""Manifest-driven public API. Each stage consumes only its predecessors."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .config import domain, load_mesh
from .glb import _streams, read_glb
from .hair_curls import breakup
from .hair_export import bound_curves, controls
from .hair_finish import release, style
from .hair_fit import Scalp, feed, lift_strokes
from .hair_groom import bundles, children, export, verify
from .hair_lod import write_lines
from .hair_motion import witness
from .hair_volume import Capture, Volume, validate_views
from .hair_wisps import split_ends
from .strand_clearance import Probe


def excluded_seats(mesh, probe, points, radii):
    """The seating exception applies only on the growth surface, in mm."""
    _, allowed = domain(mesh)
    if allowed.all():
        return np.zeros(len(points), bool)
    hits = probe.query(
        mesh["vertices"] * 0.001,
        mesh["triangles"][~allowed],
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
    def __init__(self, manifest, *, device="cpu"):
        manifest = Path(manifest)
        self.device = device
        self.root = root = manifest.resolve().parent
        self.meta = m = json.loads(manifest.read_text("utf8"))
        self.capture = c = Capture(manifest)
        self.train, self.hold = m["train"], m["hold"]
        validate_views(len(c.frames), self.train, self.hold, m)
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
        self.tag = hashlib.sha256(manifest.read_bytes()).hexdigest()

    def _probe(self):
        # Never launch a pre-existing executable supplied alongside an input.
        if not hasattr(self, "_cache"):
            self._cache = tempfile.TemporaryDirectory(prefix="curves-")
        return Probe(self._cache.name)

    def gaussians(self):
        from .gaussians import fit_field

        fit_field(
            self.capture,
            self.train,
            self.mesh,
            self.root / "splats.npz",
            device=self.device,
        )

    def volume(self):
        m = self.meta
        a = load(self.root / m.get("splats", "splats.npz"))
        if "train" not in a:
            raise ValueError(
                "Declare upstream Gaussian training row IDs in the splat archive"
            )
        validate_views(len(self.capture.frames), a["train"].tolist(), self.hold)
        if not set(a["train"]) <= set(self.train):
            raise ValueError("Foreign training views")
        v = Volume.build(
            self.capture, a, m.get("volume", self.train), m.get("voxel_mm", 2.0)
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
        return v, Scalp(
            self.mesh, v, self.meta.get("bounds"), self.meta.get("style", {})
        )

    def fit(self):
        v, s = self.surface()
        p, h, w, g, confidence, view = lift_strokes(
            self.meta["strokes"], self.capture, v, s
        )
        curves = feed(s, p, h, w, self.device)
        np.savez(
            self.root / "initial.npz",
            curves=curves,
            host=h,
            width=w,
            gray=g,
            confidence=confidence,
            view=view,
        )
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
        optimize(
            self.capture,
            s,
            load(self.root / "initial.npz"),
            self.root,
            self.device,
            m.get("size", 128),
            m.get("steps", 100),
            m.get("kernel", "beta"),
            self.train,
            self.hold,
            projection="gsplat",
        )

    def groom(self):
        _, s = self.surface()
        m = self.meta
        rng = np.random.default_rng(47)
        probe = self._probe()
        poses = {"neutral": s.v * 0.001}
        fit = load(self.root / f"fit-{m.get('steps', 100)}.npz")
        sections = m.get("sections", True)
        views = m.get("prune", self.train)
        q, h, b, owner = bundles(
            s, fit, probe, rng, m.get("bundles", 1800), sections, m.get("profile")
        )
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
        p, h, b, owner = children(s, q[valid], rng, m.get("copies", 8), sections)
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
        v, s = self.surface()
        rng = np.random.default_rng(374)
        sections = self.meta.get("sections", True)
        candidate, stats = style(s, load(self.root / "children.npz"), rng, sections)
        if self.meta.get("curls", True):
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
        release(s, probe, candidate, {"neutral": s.v * 0.001}, self.root, stats)
        self.check()

    def check(self, folder=None):
        _, s = self.surface()
        folder = folder or self.root
        path = folder / "groom.npz"
        d = load(path)
        p, _ = bound_curves(d, s.v, s.t)
        if (
            not np.isin(d["host"], s.eligible).all()
            or not (np.isfinite(d["radii"]) & (d["radii"] > 0)).all()
        ):
            raise ValueError("Invalid root or radii")
        probe = self._probe()
        v = s.v * 0.001
        result = verify(path, s, probe, {"neutral": v})
        r = d["radii"].reshape(p.shape[:2]) * 0.001
        _, returns = probe.seat_contacts(v, s.t, p[:, :2] * 0.001, r[:, :2])
        if excluded_seats(self.mesh, probe, p, d["radii"].reshape(p.shape[:2])).any():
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
        print(result)
        save(folder / "check.json", result)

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
