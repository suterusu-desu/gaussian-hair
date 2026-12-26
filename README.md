# gaussian-hair-groom

Reconstructs rooted 3D hair strands from calibrated multi-view pictures and a 3D Gaussian field on any aligned collision head mesh — zero pretrained hair prior and zero hairstyle library. Outputs editable Blender curves, Alembic, glTF, and a compact real-time engine package (quantized strands, Cosserat simulation rods, progressive LODs, hair cards, and a 64³ self-shadow volume).

`gaussian-hair-groom` is **head-agnostic**: it consumes calibrated `splat-bundle` outputs from [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) alongside any registered head mesh (such as a fitted GNM v4 head from [gaussian-gnm-fit](https://github.com/suterusu-desu/gaussian-gnm-fit), FLAME, MetaHuman, or a scan).

## Install

Requires Git and Python 3.11 or newer. Blender is needed for Cycles rendering and `.blend`/Alembic verification. Having `g++` or `clang++` on `PATH` compiles the fast swept-radius clearance probe.

```sh
git clone https://github.com/suterusu-desu/gaussian-hair-groom
cd gaussian-hair-groom
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere), then install:

```sh
python -m pip install -e ".[fit]"
```

[Optical rods](docs/RODS.md) — our recommended solver for final grooms — additionally requires an NVIDIA GPU, CUDA PyTorch, and `nvcc` (install `.[rods]` instead of `.[fit]` if you already have upstream splats and do not need `gsplat`).

## Input

- Calibrated multi-view images covering the full head (`training_frames`, `scene_npz`).
- Hair coverage mattes (supplied alpha masks work best, or built-in `chroma`/`dark` modes).
- A registered collision head mesh (`.npz`, `.glb`, or `.obj`) in the same millimeter frame and neutral pose. Because a 3 mm head offset visibly shifts the hairline, run `gaussian-hair-groom head capture.json` before solving to check bare-skin alignment ([head mesh contract](docs/CAPTURE.md#the-head-mesh)).
- Optional upstream Gaussian splats (`splats.npz` or a `gaussian-capture` bundle via `gaussian-hair-groom from-bundle`). If omitted, the first stage fits a coarser field automatically.

**How we validated it:** our own builds generated turnaround views of an invented character with an image model, turned them into 720 × 720 multi-view turntable clips with a video model, fitted the splats and neutral head mesh, and solved 94k-strand grooms with 0 skin contacts (for example, 271 calibrated frames and 335k hair splats). Real filmed footage has not yet been tested end-to-end.

## Run

Describe the job in `capture.json` (see [Prepare a capture](docs/CAPTURE.md)), or generate it directly from a `gaussian-capture` / `gaussian-head-actor` `splat-bundle`, then run:

```sh
gaussian-hair-groom from-bundle path/to/bundle --mesh head.npz --out job --rods
gaussian-hair-groom head job/capture.json
gaussian-hair-groom run job/capture.json --device cuda
gaussian-hair-groom export job/capture.json --blender blender
gaussian-hair-groom package job/capture.json
```

`run` writes the checked strand archive (`groom.npz`); `export` writes editable `.blend`, `.abc`, `.glb`, and LSS line buffers ([output files](docs/OUTPUT.md)); `package` builds the compact real-time asset (`groom.cgb`, 960 pre-solved Cosserat simulation rods, hair cards, and 64³ shadow volume — see [docs/REALTIME.md](docs/REALTIME.md)).

## Limits

Hanging, layered, and wavy styles with visible strand flow work best. Tight braids, updos, and heavily self-occluding styles are harder and may benefit from [optional guide strokes](docs/CAPTURE.md#optional-guidance). Clearance checks verify zero strand-head intersections at full fiber radius, not strand-strand collisions.

## How It Works

1. **Hair field & alignment:** loads a calibrated 3DGS hair cloud (or fits one in [`gaussians.py`](gaussian_hair_groom/gaussians.py)) and audits skin-to-mesh registration.
2. **3D strand orientation:** fuses multi-view 2D Gabor filter directions into a 3D tangent field ([`flow.py`](gaussian_hair_groom/flow.py)).
3. **Guide streamlines:** traces parting-aware guide curves through the 3D field and seats roots on the scalp ([`flow_guides.py`](gaussian_hair_groom/flow_guides.py)).
4. **Differentiable optical-rod fit:** bends elastic guides against multi-view mattes, luminance, signed multiscale relief, and an online 3D error volume while inverting cuticle pigment and studio lighting ([`strand_fit.py`](gaussian_hair_groom/strand_fit.py), [`rod_fit.py`](gaussian_hair_groom/rod_fit.py), [`fiber_fit.py`](gaussian_hair_groom/fiber_fit.py)).
5. **Strand growth & progressive LODs:** expands guides into physical tapered strands, wisps, and deterministic lower-count LODs (`94k / 25k / 5k`) with inverse-gravity rest curvature ([`hair_groom.py`](gaussian_hair_groom/hair_groom.py), [`rod_skin.py`](gaussian_hair_groom/rod_skin.py)).
6. **Swept-radius clearance & packaging:** verifies zero head/body penetrations across every fiber segment ([`strand_clearance.py`](gaussian_hair_groom/strand_clearance.py)) and packages engine assets ([`game_export.py`](gaussian_hair_groom/game_export.py)).

See [How a groom is built](docs/PIPELINE.md) for the full stage breakdown.

## Documentation

- **Using:** [capture format](docs/CAPTURE.md), [output files](docs/OUTPUT.md), [real-time package](docs/REALTIME.md), [manual edits](docs/REFINING.md), [MCP server](docs/MCP.md)
- **Method:** [pipeline](docs/PIPELINE.md), [optical rods](docs/RODS.md), [hidden hair & transport](docs/HIDDEN_HAIR.md), [direct fitting](docs/DIRECT.md)

## Tests

The full test suite requires Python 3.12 and [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) cloned alongside this repository:

```sh
python -m pip install -e ../gaussian-capture -e ".[fit,test]"
python -m pytest -q
```

Legacy module names (`gaussian_hair`, `curvilinear_groom`) remain importable as zero-warning compatibility aliases. Keep captures, head meshes, and finished grooms outside Git.

## Credits

The differentiable curve renderer is an independent implementation of [Spaghetti Splatting](https://arxiv.org/abs/2611.12716v2), and the 3D residual search is an independent implementation of [EViL](https://arxiv.org/abs/2612.39566). Projection uses [gsplat](https://github.com/nerfstudio-project/gsplat).

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
