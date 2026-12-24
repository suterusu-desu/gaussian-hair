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
        ],
    )
    parser.add_argument("manifest")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--blender", help="Also create and reopen Blender and Alembic assets at export"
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
    args = parser.parse_args()
    if args.budgets is not None and args.stage != "lod":
        parser.error("--budgets applies to lod")
    job = Pipeline(args.manifest, device=args.device)
    folder = job.root / "refined" if args.refined else job.root
    if args.refined and args.stage not in ("export", "motion", "check"):
        parser.error("--refined applies to check, export and motion")
    if args.stage == "refine":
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
