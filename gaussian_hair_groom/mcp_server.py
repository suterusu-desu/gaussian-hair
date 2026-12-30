"""Local stdio tools over operator-provisioned, single-writer job directories."""

import argparse
import asyncio
import json
import re
import stat
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .pipeline import Pipeline

STAGES = (
    "run",
    "gaussians",
    "head",
    "flow",
    "volume",
    "fit",
    "optimize",
    "groom",
    "finish",
    "direct",
    "rods",
    "lod",
    "drape",
    "motion",
    "package",
)
TOOLS = {
    "inspect_capture": "Validate a job and summarize its host and calibrated split.",
    "auto_seed": "Generate guides from an existing optical volume.",
    "run_stage": "Run the whole pipeline (run) or one stage in the job directory.",
    "check_clearance": "Recheck all physical radii and excluded seats.",
    "export_groom": "Check clearance and export bound geometry and line streams.",
    "render_plates": "Write depth-tested optical coverage beside held-out frames.",
    "check_head": "Compare the head mesh with bare skin in the Gaussian capture.",
    "package_groom": "Write curves, simulation rods, shadows and cards for engines.",
    "score_plates": "Score rendered plates against held-out photographs.",
}
JOB = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


def schema(name):
    properties = {"job": {"type": "string", "pattern": JOB}}
    required = ["job"]
    if name == "run_stage":
        required.append("stage")
        properties["stage"] = {"type": "string", "enum": list(STAGES)}
        properties["budgets"] = {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 1,
            "maxItems": 16,
            "uniqueItems": True,
        }
    if name == "score_plates":
        properties["plates"] = {"type": "string", "pattern": JOB}
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def reserved(name):
    return (
        re.fullmatch(
            r"(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", name.split(".")[0], re.IGNORECASE
        )
        is not None
    )


def safe_node(path):
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or not (
            stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        )
    ):
        raise ValueError("Linked or special files are not allowed")


def manifest(root, job):
    if not isinstance(job, str) or not re.fullmatch(JOB, job) or reserved(job):
        raise ValueError("Invalid job key")
    root = Path(root).resolve(strict=True)
    folder = root / job
    safe_node(folder)
    if not folder.is_dir() or folder.resolve().parent != root:
        raise ValueError("Invalid job folder")

    def inspect_tree(base):
        for child in base.iterdir():
            safe_node(child)
            if child.is_dir():
                inspect_tree(child)

    inspect_tree(folder)
    path = folder / "capture.json"
    m = json.loads(path.read_text("utf8"))
    if not isinstance(m, dict) or "mesh" not in m:
        raise ValueError("Missing host")
    assets = {
        k: m[k]
        for k in (
            "mesh",
            "masks",
            "body",
            "splats",
            "skin",
            "training_frames",
            "scene_npz",
            "mattes",
        )
        if k in m
    }
    stills = m.get("hair_stills", [])
    if not isinstance(stills, list):
        raise ValueError("Invalid calibrated stills")
    for index, still in enumerate(stills):
        if not isinstance(still, dict):
            raise ValueError("Expected a calibrated still")
        assets[f"still-{index}-image"] = still.get("image")
        if still.get("matte") is not None:
            assets[f"still-{index}-matte"] = still["matte"]
    for key, value in assets.items():
        if (
            not isinstance(value, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,119}", value)
            or reserved(value)
        ):
            raise ValueError("Expected local asset filename")
        asset = folder / value
        exts = (".glb", ".obj", ".npz") if key in ("mesh", "body") else (".npy", ".npz")
        if key.startswith("still-"):
            exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        if (
            asset.suffix.lower() not in exts
            or not asset.is_file()
            or asset.resolve().parent != folder
        ):
            raise ValueError("Invalid asset")
        if asset.suffix.lower() == ".obj":
            with asset.open(encoding="utf8") as stream:
                if any(
                    line.strip()
                    and line.split()[0].lower()
                    not in {"v", "vn", "vt", "f", "o", "g", "s"}
                    and not line.lstrip().startswith("#")
                    for line in stream
                ):
                    raise ValueError("Only geometry OBJ records allowed")
        if asset.suffix.lower() == ".glb":
            from .glb import read_glb

            doc, _ = read_glb(asset)

            def external(item):
                if isinstance(item, list):
                    return any(map(external, item))
                return isinstance(item, dict) and (
                    "uri" in item or any(map(external, item.values()))
                )

            if external(doc):
                raise ValueError("Embedded GLB only")
    # These numbers are also used in output filenames.
    for key in ("steps", "size", "bundles", "copies"):
        if key in m and (type(m[key]) is not int or not 0 <= m[key] <= 100000):
            raise ValueError("Invalid numeric option")
    return path


def plates(job):
    import cv2
    import numpy as np

    from .refine import load_curves
    from .visibility import coverage

    if not job.hold:
        raise ValueError("No calibrated test views")
    job.check()
    _, surface = job.surface()
    data = load_curves(job.root / "groom.npz")
    output = []
    for i in job.hold:
        frame = job.capture.frames[i]
        w, k = job.capture.W[i], job.capture.K[i]
        depth = surface.zbuffer(w, k, frame.shape[:2])
        tau = coverage(data["points"], data["radii"], w, k, depth, False, (0.0, 0.0))
        preview = np.repeat((255 * np.exp(-tau)).astype("u1")[..., None], 3, axis=2)
        filename = f"coverage-{i}.png"
        pixels = np.hstack([frame, preview])[:, :, ::-1]
        if not cv2.imwrite(str(job.root / filename), pixels):
            raise OSError("Failed to save coverage plate")
        output.append(filename)
    return {"plates": output}


def dispatch(root, name, args, *, device="cpu"):
    if name not in TOOLS or not isinstance(args, dict):
        raise ValueError("Invalid tool request")
    spec = schema(name)
    if not set(spec["required"]) <= args.keys() <= spec["properties"].keys() or (
        "budgets" in args
        and (args.get("stage") != "lod" or not isinstance(args["budgets"], list))
    ):
        raise ValueError("Invalid tool request")
    stage = args.get("stage")
    if name == "run_stage" and stage not in STAGES:
        raise ValueError("Invalid stage")
    job = Pipeline(manifest(root, args["job"]), device=device)
    if name == "inspect_capture":
        from .config import domain

        _, allowed = domain(job.mesh)
        return {
            "train": len(job.train),
            "hold": len(job.hold),
            "eligible_faces": int(allowed.sum()),
            "manifest": job.tag,
        }
    if name == "render_plates":
        return plates(job)
    if name == "check_head":
        return job.head()
    if name == "package_groom":
        return job.package()
    if name == "score_plates":
        folder = args.get("plates", "plates")
        if not re.fullmatch(JOB, str(folder)) or reserved(folder):
            raise ValueError("Invalid plates folder")
        return job.score(folder)
    if name == "check_clearance":
        job.check()
        return json.loads((job.root / "check.json").read_text())
    if name == "export_groom":
        job.export()
    elif stage == "lod":
        return {
            "completed": stage,
            "manifest": job.tag,
            "lods": job.lod(args.get("budgets")),
        }
    elif name == "auto_seed":
        job.auto_seed()
    else:
        getattr(job, stage)()
    return {"completed": stage or name, "manifest": job.tag}


def server(root, *, device="cpu"):
    from mcp import types
    from mcp.server import Server

    api = Server("gaussian-hair")

    @api.list_tools()
    async def tools():
        return [
            types.Tool(name=k, description=v, inputSchema=schema(k))
            for k, v in TOOLS.items()
        ]

    @api.call_tool()
    async def run(name, arguments):
        with redirect_stdout(sys.stderr):
            result = dispatch(root, name, arguments, device=device)
        return [
            types.TextContent(type="text", text=json.dumps(result, allow_nan=False))
        ]

    return api


async def serve(root, *, device="cpu"):
    from mcp.server.stdio import stdio_server

    # On Windows, initialize native runtimes before the stdio worker blocks
    # on its first pipe read. Lazy DLL imports can wait on the CRT stream lock.
    if sys.platform == "win32":
        from importlib import import_module

        for module in ("torch", "numba", "trimesh"):
            import_module(module)
    api = server(root, device=device)
    async with stdio_server() as (reader, writer):
        await api.run(reader, writer, api.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("Select an existing jobs directory")
    asyncio.run(serve(args.root.resolve(), device=args.device))


if __name__ == "__main__":
    main()
