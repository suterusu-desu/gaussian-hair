"""Reconstruct a strand groom from a calibrated image sequence."""

from argparse import ArgumentParser

from .pipeline import Pipeline


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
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
            "check",
            "export",
            "motion",
            "package",
            "plates",
            "score",
            "benchmark",
        ],
    )
    parser.add_argument("manifest")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--blender",
        help="Blender executable. Required by plates and benchmark. Optional at export "
        "and for run and rods, which then calibrate shading with a few traced views",
    )
    parser.add_argument("--plates", default="plates", help="Folder of plates to score")
    parser.add_argument("--truth", help="Known groom archive for benchmark")
    parser.add_argument("--output", help="New job folder for benchmark")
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
    args = parser.parse_args()
    if args.budgets is not None and args.stage != "lod":
        parser.error("--budgets applies to lod")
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
    elif args.stage in ("motion", "check"):
        getattr(job, args.stage)(folder)
    else:
        getattr(job, args.stage)()


if __name__ == "__main__":
    main()
