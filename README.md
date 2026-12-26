# Gaussian Hair


> **Head fitting & modular DAG:** `gaussian-hair` is **head-agnostic** — it consumes any calibrated [`gaussian-capture`](https://github.com/suterusu-desu/gaussian-capture) `splat-bundle` (via `gaussian_hair.bundle.manifest_from_bundle`) together with an aligned collision head mesh, and runs a pre-flight skin-vs-mesh alignment check (`gaussian-hair head`). Accurate root seating depends on having a closely fitted head mesh; our validation captures used a fitted GNM v4 head built by [`gaussian-head`](https://github.com/suterusu-desu/gaussian-head).

Reconstruct rooted hair on a masked triangle mesh using calibrated images, a Gaussian field and optional artist traces. The result is an editable set of tapered curves with physical radii, per-fiber colors, barycentric attachments and guide associations. All fitting and rendering runs locally.

```text
RGB + hair alpha + cameras  -->  anisotropic 3D Gaussians
                                       |
masked host  -->  estimated part + measured streamlines
                                       |
optional strokes + bounds   -->  multi-view guide fitting
                                       |
                    rooted locks, children and tapered wisps
                                       |
             settling, part exchange, screening and draping
                                       |
         radius checks  -->  Curves / Alembic / GLB lines / LSS
```

All jobs start with automatic covariance tracing and scalp boundary estimation. Artist strokes and control intervals add local information. Occluded growth is inferred. The initial guide fit uses grayscale. [Optical rods](docs/RODS.md) fits coupled cubic guides to batches of calibrated photographs and binds new fibers with optical-depth and contact constraints. [Native direct fitting](docs/DIRECT.md) adds RGB, degree-one directional appearance and variable topology before physical qualification.

## Install from a checkout

Use Python 3.11 or newer. The example was exercised on Python 3.13 with CPU PyTorch, gsplat 1.5.3 and Blender 5.2. A C++17 compiler named g++ or clang++ is strongly recommended for large grooms. Without one the swept-radius probe uses a slow Python implementation. Embree still provides mesh visibility and centerline queries. Blender is an optional external application.

```sh
python -m venv .venv
# Activate the environment in your shell
python -m pip install -e ".[fit,test]"
python -m pytest
gaussian-hair --help
```

The base installation only provides dependencies for lightweight strand consumers. Install the fit extra for the CLI. GPU fitting can use a compatible CUDA build of PyTorch and --device cuda. The portable reference uses gsplat's differentiable projection. The optional native strand pass builds its own tiled CUDA renderer with nvcc. The dense Gaussian fit uses the public gsplat rasterizer.

## Start from a registered hair field

For a capture that already has a Gaussian archive, install the `rods` extra,
set `"rods": {}` in the capture and run
`gaussian-hair run capture.json --device cuda`. This builds measured
routes, reflectance anchors, optical depth, elastic rods, a signed
crest and valley fit, packed bundles, a joint three-path material and lighting
fit, photo-supported loose curls, continuous follicle transport and checked strand levels from the supplied data. See [optical rods](docs/RODS.md)
for the inputs, optional physical seed and equivalent Python and MCP calls.

## Reproduce the copper bob

Use a fresh output directory. With Blender on PATH, run from this checkout. The Blender scripts run in background mode. For isolated preferences set BLENDER_USER_CONFIG, BLENDER_USER_DATAFILES, BLENDER_USER_EXTENSIONS, BLENDER_USER_RESOURCES and BLENDER_USER_SCRIPTS to empty temporary directories.

```sh
python examples/copper.py ../copper
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P examples/render.py -- ../copper target
python examples/pack_views.py ../copper
gaussian-hair gaussians ../copper/capture.json
gaussian-hair volume ../copper/capture.json
gaussian-hair fit ../copper/capture.json
gaussian-hair optimize ../copper/capture.json
gaussian-hair groom ../copper/capture.json
gaussian-hair finish ../copper/capture.json
gaussian-hair check ../copper/capture.json
gaussian-hair export ../copper/capture.json --blender blender
gaussian-hair motion ../copper/capture.json
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P examples/render.py -- ../copper result
python examples/plates.py ../copper
```

The demo generates a mannequin, a 24,576-strand target and two camera elevations plus four independent evaluation views. No downloaded assets are needed. The generator simulates manual annotations by projecting sparse procedural arcs onto **training images only**, rounding to pixels and adding noise. The reconstruction never reads the target strand archive. The demo tests a favorable case with known calibration, segmentation and color. Real footage needs those inputs prepared separately.

The Gaussian stage carves candidate centers in the training visual hull and fits 12,500 means, covariance factors, opacities and RGB by differentiable front-to-back compositing. The volume stage deposits mass at both signs of √3 standard deviations along each eigenaxis. The fit stage lifts strokes into supported density in front of the skin. Optimization adjusts low-frequency knots, widths and shade with a fourth-order compact Beta or Gaussian segment integral, perspective depth and confidence-weighted double-angle tangent loss. Evaluation views never drive gradients or stopping.

Read fit.json for normalized matte L1, premultiplied grayscale L1 and undirected flow error before, midway and after fitting. The comparison and detail plates show the final geometry. render-metrics.json measures soft mask IoU, normalized mask L1 and mean absolute RGB error over target hair. The curve loss and final Cycles metrics have different meanings. Loose ends, broad waves and the width of the part are useful visual checks.

## Default reconstruction

Use a calibrated camera manifest as described below. No artist annotations or separate recipe are required.

```sh
gaussian-hair run capture.json --device cuda
gaussian-hair export capture.json --blender blender
```

Omit the device flag for CPU. The run command reuses a supplied field or a local splats.npz. If neither exists it fits a field. It then runs flow, volume, fit, optimize, groom and finish. Each stage is also callable separately. Use a fresh job folder for different inputs.

- **Strand directions.** The flow stage measures direction in up to 160 training views and stores it in flow.npz. Filters at 24 angles produce tangent observations. Weak observations receive a bounded boost from aligned ridges within a 5×5 patch. The axis closest to the visible tangent planes estimates strand direction. flow.json reports separate held-out angles for this field and for the Gaussian covariance axes. Optical rod runs skip this diagnostic to keep evaluation photographs out of reconstruction. Earlier staged jobs without flow.npz can still finish through the covariance fallback.
- **Measured guides.** Guides are streamlines of the measured directions, grown both ways from evenly spread seeds, trimmed where several cameras show clear skin or backdrop, continued along their neighbors where they were cut short, and seated with a quintic bridge. Unsupported stations can borrow a bounded displacement from four neighboring guides on the same side of the part. A contrast ridge in overhead views locates the part where directions separate. Elastic fairing and a direction-sensitive sheet comb prepare the free-vertex solve without moving roots, first edges or endpoints.
- **Measured fit.** `strand_fit` moves every vertex except the follicle. The loss has asymmetric coverage, brightness, an alpha-normalized angle to the 24-angle tangents, the squared turning angle per unit length and a distance transform that brings strays back from anywhere in the image. A signed distance grid keeps strands off the head at every step. Segments divide where their ends are pulled in opposite directions. Tips grow into photographed hair and withdraw from clear backdrop. Defaults are 600 steps over 96 views at 256 then 448 pixels. Override any key of `optimization`, such as `turn` or `direction`. One guide stands for about a hundred hairs, so both weights are larger than those published for single strands.
- **Hair share.** Trilinear mass fitting distributes strands among viable guides. On long styles, opacity and projected cross section estimate front demand. A second allocation after seating transfers whole paths within scalp area limits. It keeps at least one representative of each participating clump and the majority of each rear patch. Unsupported transfers are left unfilled.
- **Covariance guides.** Without measured directions, scalp rays sample optical mass. A low-mass channel with changes in the signless orientation tensor suggests the part. Supported shaft traces integrate the principal covariance field in both directions and attach to eligible faces. Optional `auto_seed.count` budgets proposals. `auto_seed` and `fit` invoke the same stage. Both retain automatic guides when strokes are present. The manual guides come first to preserve legacy guide indices. Supplied part or height controls affect their own depth interval. Look at bounds.json, style.json and initial.npz.
- **Spline optimization.** Covariance guides and existing jobs keep the spline fit. Natural cubic offsets use arc length, at least 11 knots and a cap at the sample count for long guides. The batched objective penalizes second differences. CUDA defaults to four training views per update and 224 to 448 resolution. Evaluation stays at the starting resolution. Adjust `optimization.knot_mm`, `batch` (1–8) and `fine` to control work.
- **Growth and finish.** Measured flow, the host surface and support volume guide root departure, shoulder placement, and the rear envelope. Spacing relaxes crowded samples while preserving the seated edge. `settling` can adjust `margin_mm`, `spacing_mm`, `threshold` and `max_move_mm`. Distance-based taper preserves mass through long bends. The part fades into the whorl.
- **Refinement.** Finish includes Hungarian crossing exchange, frontal tangent variation and training-only optical screening of measured arcs and rear infill. Measured roots use staggered seats, a paired trajectory exchange and field-aligned dimensional arches. Fresh seats get new UV and tile bindings. The covariance fallback keeps its normal-height target and terminal support correction. The finished archive is groom.npz. Inspect check.json, growth/clearance.json and the production directory for the generated plan, screening decisions, dressing and drape reports. Clearance includes all shaft edges and an unseated radius test against excluded triangles at the root. This is a static host check. Spacing does not guarantee pairwise hair separation.
- **Body.** When the photographs show only a head, set `mesh` to the head and neck and `body` to the whole bust. The bust must start with the same triangles. Hair grows against what was photographed, then the drape stage lays it over the shoulders and rechecks clearance. The photographed version stays in undraped.npz. For sufficiently long rear locks an interior Laplace field guides a bounded depth redistribution. body.json records which proposals cleared the host. Clear pixels where the missing body would stand hide the hair behind it and are not counted against that hair.
- **Rod optics.** The measured rod solver estimates eumelanin, pheomelanin and roughness over scalp position and strand length. Use `hair_blender.archive_material(archive)` to load the physical material in Cycles. The studio SH estimate stays in the fit receipt.
- **Pigment.** With normalized splat `rgb` (N,3) the relative preset estimates a diffuse palette. Clump-smoothed local chromaticity modulates the root, shaft and tip. Luminance is constrained to increase or stay level. An explicit `color_mode` of `flat` retains the configured palette. Blender reads curve attributes with `reviewed_material(gradient=True, tips=True)` for the three-anchor ramp. Older consumers retain the shaft color. Apply `boundary_fade` before the per-corner scalp mask to soften excluded edges.

Upright hanging hair is the best-supported case. Horizontal styles, braids, severe occlusion and isotropic fields can require extra traces. Align the collision host and supply its binary masks before running.

## Local MCP quickstart

```sh
python -m pip install -e ".[fit,mcp]"
gaussian-hair-mcp --root ./jobs
```

Configure the client for stdio using that executable and an absolute jobs directory. Prepare each trusted job as a dedicated writable folder such as `jobs/demo` with `capture.json` and flat, local asset filenames. Only the operator chooses the root. Keep other writers out while serving. Links, special files, path components, external GLB resources and OBJ material references are rejected. Jobs can overwrite their own stage outputs. Use the CLI for an external Blender process, GPU selection or an artist recipe.

All nine tools require a job key, e.g. `{"job":"demo"}`. Call `inspect_capture`, then `run_stage` with `{"job":"demo","stage":"run"}` for a checked default groom. To run individual stages, choose `stage` from `gaussians`, `head`, `flow`, `volume`, `fit`, `optimize`, `groom`, `finish`, `direct`, `rods`, `lod`, `drape`, `motion` or `package` in pipeline order. After a rod fit, the optional `budgets` array for stage `lod` resamples the learned distribution on CPU. The `auto_seed` tool is equivalent to fit. `check_clearance` audits the finished groom and `export_groom` writes bound geometry and line streams. `render_plates` writes CPU depth-tested optical coverage beside the held-out images. Cycles beauty rendering is separate. `check_head` compares the head mesh with bare skin in the capture, `package_groom` writes the [real-time package](docs/REALTIME.md) and `score_plates` compares a local folder of rendered plates with the held-out photographs.

## Head mesh contract

The library reconstructs hair, not heads. Bring any head that is already registered to the capture, as `.glb`, `.obj` or `.npz`, with a scalp mask. A FLAME or VHAP fit, a MetaHuman head, a scan or a hand-made mesh all work. Nothing in the solver depends on a topology, an identity model or a vertex count.

The mesh must

- share the coordinate frame and scale of the cameras and Gaussians, and have the neutral pose of the photographs,
- be the skin itself, without hair volume, with outward winding,
- mark growing skin with `scalp` or `scalp_faces`, and ears, face and neck with `exclude` or `exclude_faces`,
- include whatever the hair rests on. A separate `body` can carry the shoulders.

Hair roots sit on this mesh and every contact is measured against it. The solver cannot tell a wrong head from unusual hair, so check the registration first. The `head` stage runs before every solve. It finds bare skin in the Gaussian field, around the face and ears, and warns when the typical distance to the mesh exceeds 2 mm. The warning includes the shift that would help most. Results go to head-check.json. Differences above 3 mm visibly move the hairline.

Skin is found automatically when the field covers the whole scene. For a hair-only field, name a second archive of skin centers `x` (N,3) as `skin` in the capture, or add a boolean `skin` array to the splats. Without either, the report says that nothing was checked.

Our own validation runs used a fitted neutral GNM head registered to the Gaussian capture. That model, its weights and the captures are not part of this repository, and none of them is needed to run it.

## Input contract

Use the generated capture.json as a worked example. Paths are relative to that file. Use a separate directory for each experiment. Regenerate downstream files after any input change.

- Coordinates are right, down, back in millimetres. A front camera looks along positive Z. W maps world points to camera coordinates, K maps camera coordinates to pixels. Pixel centers are half-integers. Use per-frame W of shape (N,3,4) or (N,4,4) and K of shape (N,3,3) in scene_npz. Undistort first.
- training_frames names a uint8 RGB NPY array (N,H,W,3), including evaluation rows. train and hold are disjoint nonempty lists of row indices. Optional volume and prune subsets, strokes and contours must reference training rows. Never put duplicates of the same image in both splits.
- matte_mode may be supplied with mattes naming aligned (N,H,W) unsigned or normalized floating hair alpha, chroma with palette listing RGB byte triplets and optional Lab tolerance and background RGB, or dark for the original solid-background detector. Supplied masks work best when hair and skin colors overlap. Chroma and dark assume a plain background.
- mesh names an NPZ with vertices and zero-based triangles, or an OBJ or GLB. Convert positions with mm_per_unit, e.g. 1000 for metres. Inputs must already have the working orientation and outward winding. Provide binary scalp and exclude vertex masks or scalp_faces and exclude_faces face masks, inline in NPZ or via a masks NPZ. Match indices after import. Exclusions win. Include ears, neck and any shoulder collision geometry. Optional triangle_uvs and triangle_udim_tiles carry root UVs. Missing UVs give placeholder zeros. A pre-exported GNM group_names/groups archive can supply skin_exterior and ears instead, with explicit hairline bounds.
- bounds contains increasing [z,y] height_by_z and [z,x] part_x_by_z control pairs plus positive width in mm. Defaults use the masked mesh. style overrides fields of GroomConfig including linear color, and part_fraction from 0 to 0.5 for extra same-side growth along a visible part. The classic preset with dark matte preserves the legacy style frame. Override the geometry for a different head.
- For long waves, `style.support_depth_mm` controls how far to look along scalp normals for volume support (2–250 mm, scaled from head width). `style.drape_fraction` sets the share of remaining bundles that follow hanging locks after reserving part roots (0–0.9, inferred from length). Use it only with measured long locks. Sampling grows beyond 52 stations for long guides, while the 9 mm segment limit stays in force. Supply a shoulder mesh if shoulder clearance matters.
- For conflicting silhouettes, `hair_wisps.supported_routes` checks artist edits against an explicit subset of training views of the affected layer. Rejected edits revert to the original strand. Record the subset, inspect opposite views and run the full clearance check on the merged groom.
- strokes maps a frame number string to lists of [width_mm,u0,v0,u1,v1,...] from root toward tip. Include overlapping views. A stroke needs at least three stations supported by the volume. The optional splats archive contains x (N,3), cov (N,3,3) in square millimetres, opacity (N,) in [0,1], and train listing all actual upstream training row IDs. Skip gaussians if supplying this archive. Provenance is a producer declaration.
- kernel accepts beta or gaussian. Set steps, size, bundles, copies, sections, curls and wisps to control cost and refinement. Optional profile supplies axis_limits_mm (y, left, right), center_mm, nape_mm and crown_mm for the side-band pass. See hair_profile.compact for sign conventions. Use trusted local inputs and tools only.

## Coherent locks and late refinement

On the relative preset, set `style.cohesion` toward 1 to suppress independent scatter, `flow_strength` to blend in the local principal axes of elongated splats and `tip_taper` to narrow the child bundle toward its ends. All three are fractions. Set `split_probability` and `split_start` for the fraction chosen for tip breakup and the fractional station where it begins. A narrower part and an increased `part_fraction` can supply full-length locks close to a seam.

Set `root_color` and `color` as linear RGB triples. The root shade transitions to the shaft over `root_fade`. `pigment_variation` scales fiber variation. The default pipeline uses zero edge brightening and finer edge radii. In Blender use `configure_cycles`, `reviewed_material` with the gradient enabled and `shade_scalp` with a feathered `scalp_mask` on the eligible mesh.

For a neck cutout, the optional top-level `bust_cut_mm` is [height, rear depth]. In front-facing views (W[2,2] > 0.2), samples at or below this height and at or behind this depth are unobserved. Side and rear cameras still constrain them. This does not add collision geometry.

For a mesh with a neck and shoulders, set `profile.shoulder_y_mm` to the height at which the hanging locks can meet the bust and `shoulder_margin_mm` to a positive buffer. The guide pass measures both surfaces along the depth axis and routes each lock to the side requiring less motion. Smooth falloff spreads the correction along the lock. This is a static placement aid. The full mesh remains in the final swept-radius test.

To limit proud arcs close to the part, supply `profile.part_envelope_mm` as increasing [z, upper y] pairs and `part_band_mm` as a positive lateral falloff distance. Use these options alongside the side-band profile fields above. With an explicit scalp domain, `scalp_fade` can soften the transition into skin independently of sparse volume density. Pass the result through `scalp_mask` with only eligible scalp triangles.

Optional artist edits are layered on the checked default. Supply a `refine` object in the manifest to apply them at finish, or use a separate JSON recipe after finish to preserve both versions. Install the fit extra for CPU optical screening with Numba.

```sh
python -m gaussian_hair refine capture.json --recipe locks.json
python -m gaussian_hair check capture.json --refined
python -m gaussian_hair export capture.json --refined --blender blender
python -m gaussian_hair motion capture.json --refined
```

- `views` is a nonempty list of unique training camera indices. Choose views covering both sides of each edited lock.
- Optional `stereo` entries are [training view, zero-based stroke in that view, list of partner training views, fiber budget, width in mm]. Bidirectional tracking, triangulation and reprojection checks can reject a trace.
- Optional `arcs` entries are [zero-based fitted guide, start fraction, end fraction, fiber budget, width in mm]. An end of 1 replaces the tail. Earlier ends blend back into the original lock. Include at least three distinct guide samples.
- Optional `underlayer` takes `guides` (fitted indices), `count` and `width_mm` for filling sparse regions using measured paths.
- For early shoulder routing, `profile.forward_locks` takes triples of minimum X, maximum X and maximum Z at the shoulder start. For an explicit post-screen edit, add `forward_wave` to the refinement recipe. It selects locks at height `anchor_mm` using `region_mm` (one such triple) and `min_length_mm` (remaining vertical reach). Supply `guides` (fitted indices), `blend_mm` (start and end heights), `shoulder_mm`, `margin_mm` and optional `spread_mm` for interpolation across neighboring locks. The edit rechecks geometry. Inspect it separately from the earlier optical screen.
- In `dress_part`, optional `seam_mm` rejects strands that cross higher than this gap over the scalp in the specified depth range. Optional `fringe_limit_mm` with that setting also removes frontal outliers extending past the hairline.
- Optional `dress_part` applies after optical selection. Set `depth_range_mm` (increasing depth pair), `width_mm` (lateral reach), `lift_mm` (target height over the scalp), `feather_mm` (transition length) and `opening_mm` (half-width of the frontal fan). The solver eases high opposing crossings down and tapers fibers at the frontal boundary. It retains the original curve if no trial passes. Review the final result separately from the earlier optical scores.

The solver pairs opposite crossings along the part, exchanges tails with cubic bridges and fairs local hairline departures. Both strands in a pair must pass the turn and skin checks. Stereo, arc and underlayer proposals retain the seated edge. Optical screening tests whole candidate families after geometry rejection. It uses skin depth and transmission exp(−coverage), requiring increased hair support and no increase in background coverage summed across views. Inspect per-view changes in `refined/screen.json` and the full neutral check in `refined/check.json`. The default archive remains available for separate recipe edits. Always start in a fresh directory if input assets change.

## Python and output

```python
from gaussian_hair.pipeline import Pipeline
from gaussian_hair.config import GroomConfig

job = Pipeline("../copper/capture.json")
job.check()
print(GroomConfig.classic())
```

The check stage tests the saved float32 strands. The root is intentionally seated on the skin. A connected contact prefix is allowed there. The first edge is checked for a return after separation, the full shaft is checked from 0.5 mm onward, and all edges after the first are checked without that exception. Centerline and inward-departure tests are separate. This does not test hair against hair or simulate dynamics. Motion exercises a reversible rigid turn via local triangle frames.

Export writes export/lines.json with schema curvilinear.lss/1, a GLB with hidden Guides and visible line primitives, and two raw streams per role. Vertices are little-endian float32 XYZ plus radius in metres, Y up. Indices are little-endian uint32 segment start indices with end equal to start plus one. UV, attachment and guide attributes remain in the GLB. With --blender the worker independently reopens curves.blend and both Alembic caches. Use a fresh export directory. The lower-level hair_lod module handles bounded station reduction and an optional fingerprint-checked external validator. No external runtime is required to write the basic buffers.

The first edge is swept at full radius from the follicle itself against every face outside the declared growth domain. This closes the sub-millimetre seating exception at mask boundaries. Finish counts rejected roots and check repeats the test on the saved geometry.

## Measurement and validation

[Measured shell to seated fibers](docs/MATH_NEXT.md) describes the default
transport, field, root and guide stages and the separate CPU experiments.
Full-density XPBD remains opt-in. The eval_strands module reports 3D precision,
recall and best-strand consistency against registered curves. Declare the
reference, sampling, units, direction convention and tolerances. Images alone
cannot supply 3D strand ground truth.

## References

George Shramko, Shrisudhan Govindarajan, Rudy Lam, Yizheng Xie, Daniel Rebain, David B. Lindell and Andrea Tagliasacchi, [Spaghetti Splatting: Differentiating Curvilinear Dirac Masses via Convolution](https://arxiv.org/abs/2611.12716v2), 2026. Independent implementation.

Florian Hahlbohm, Linus Franke, Lukas Radl, Darius Rückert, Tim Weyrich, Martin Eisemann and Marcus Magnor, [EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS](https://arxiv.org/abs/2612.39566), 2026. Independent implementation, adapted to connected fibers.

Projection uses [gsplat](https://github.com/nerfstudio-project/gsplat). [Google GNM](https://github.com/google/GNM) is one optional source of labeled head geometry.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
