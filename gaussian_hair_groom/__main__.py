"""Reconstruct a strand groom from a calibrated image sequence."""

import json
from argparse import ArgumentParser
from pathlib import Path


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "from-bundle",
            "views",
            "run",
            "gaussians",
            "head",
            "flow",
            "volume",
            "fit",
            "auto_seed",
            "optimize",
            "groom",
            "finish",
            "direct",
            "rods",
            "lod",
            "drape",
            "refine",
            "polish",
            "check",
            "export",
            "motion",
            "package",
            "plates",
            "score",
            "benchmark",
        ],
    )
    parser.add_argument(
        "manifest",
        help="Path to capture.json, or a gaussian-capture splat-bundle directory for from-bundle",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--blender",
        help="Blender executable. Required by plates and benchmark. Optional at export "
        "and for run and rods, which then calibrate shading with a few traced views",
    )
    parser.add_argument("--plates", default="plates", help="Folder of plates to score")
    parser.add_argument("--truth", help="Known groom archive for benchmark")
    parser.add_argument(
        "--out",
        "--output",
        dest="output",
        help="New job folder for from-bundle, polish or benchmark, or a new JSON file for views",
    )
    parser.add_argument(
        "--mesh",
        help="Aligned head for from-bundle, or a same-topology render host for polish, check and package",
    )
    parser.add_argument("--frames", help="Optional RGB uint8 .npy frame stack for from-bundle")
    parser.add_argument("--mattes", help="Optional hair matte .npy stack for from-bundle")
    parser.add_argument("--masks", help="Optional separate scalp/exclude mask archive for from-bundle")
    parser.add_argument(
        "--matte-mode",
        choices=["supplied", "chroma", "dark"],
        help="Matte mode written into capture.json by from-bundle",
    )
    parser.add_argument(
        "--rods",
        action="store_true",
        help="Set up hair separation, calibrated hair stills and optical rods in the job",
    )
    parser.add_argument(
        "--recipe", help="Training-view lock and arc annotations for refine"
    )
    parser.add_argument(
        "--refined",
        action="store_true",
        help="Use the separately checked refined archive",
    )
    parser.add_argument(
        "--budgets", nargs="+", type=int, help="Strand counts to regenerate with lod"
    )
    parser.add_argument(
        "--balance-views",
        action="store_true",
        help="Use angular camera sampling in a new bundle job",
    )
    parser.add_argument(
        "--crossing", type=float, help="Overlap weight for a new angular job"
    )
    parser.add_argument(
        "--elevation-weight", type=float, help="Elevation balance for a new angular job"
    )
    parser.add_argument(
        "--view-count",
        type=int,
        help="Number of training representatives to inspect with views",
    )
    args = parser.parse_args(argv)
    if args.mesh and args.stage not in ("from-bundle", "polish", "check", "package"):
        parser.error("--mesh applies to from-bundle, polish, check and package")
    if args.stage != "from-bundle" and (
        args.balance_views
        or args.crossing is not None
        or args.elevation_weight is not None
    ):
        parser.error("Choose view weights at from-bundle")
    if args.stage != "views" and args.view_count is not None:
        parser.error("--view-count applies to views")
    if args.stage == "views":
        from .view_sampling import view_report

        report = view_report(
            args.manifest, 48 if args.view_count is None else args.view_count
        )
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf8") as output:
                output.write(text + "\n")
        print(text)
        return
    if args.stage == "from-bundle":
        from .bundle import manifest_from_bundle

        if not args.mesh or not args.output:
            parser.error("from-bundle requires --mesh and --out")
        extra = {}
        if args.matte_mode:
            extra["matte_mode"] = args.matte_mode
        if args.rods:
            extra["rods"] = {}
        target = manifest_from_bundle(
            args.manifest,
            mesh=args.mesh,
            out_dir=args.output,
            training_frames=args.frames,
            mattes=args.mattes,
            masks=args.masks,
            balance_views=args.balance_views,
            crossing=args.crossing,
            elevation_weight=args.elevation_weight,
            extra=extra or None,
        )
        print(target)
        return
    if args.budgets is not None and args.stage != "lod":
        parser.error("--budgets applies to lod")
    if args.stage == "polish":
        from .rod_polish import polish

        if not args.output or args.refined or args.device != "cpu":
            parser.error("polish runs on CPU and requires a new sibling --out folder")
        print(polish(args.manifest, args.output, mesh=args.mesh))
        return
    from .pipeline import Pipeline

    job = Pipeline(args.manifest, device=args.device, blender=args.blender)
    folder = job.root / "refined" if args.refined else job.root
    if args.refined and args.stage not in ("export", "motion", "check"):
        parser.error("--refined applies to check, export and motion")
    if args.stage in ("plates", "benchmark") and not args.blender:
        parser.error(f"{args.stage} requires --blender")
    if args.stage == "benchmark":
        from .known_hair import benchmark

        if not args.truth or not args.output:
            parser.error("benchmark requires --truth and --output")
        benchmark(job, args.truth, args.output, args.blender)
    elif args.stage == "plates":
        job.plates(args.blender, folder=args.plates)
    elif args.stage == "score":
        job.score(args.plates)
    elif args.stage == "refine":
        from .refine import refine

        if not args.recipe:
            parser.error("refine requires --recipe")
        refine(job, args.recipe)
    elif args.stage == "lod":
        job.lod(args.budgets)
    elif args.stage == "export":
        job.export(args.blender, folder)
    elif args.stage == "check" and args.mesh:
        job.check(folder, mesh=args.mesh)
    elif args.stage == "package" and args.mesh:
        job.package(mesh=args.mesh)
    elif args.stage in ("motion", "check"):
        getattr(job, args.stage)(folder)
    else:
        getattr(job, args.stage)()


if __name__ == "__main__":
    main()
