"""Reconstruct a strand groom from a calibrated image sequence."""

from argparse import ArgumentParser

from .pipeline import Pipeline


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "gaussians",
            "volume",
            "fit",
            "optimize",
            "groom",
            "finish",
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
    args = parser.parse_args()
    job = Pipeline(args.manifest, device=args.device)
    if args.stage == "export":
        job.export(args.blender)
    else:
        getattr(job, args.stage)()


if __name__ == "__main__":
    main()
