# Curvilinear Groom

Reconstruct rooted hair from a calibrated turntable, a masked triangle mesh and sparse image strokes. The result is an editable set of tapered curves with physical radii, per-fiber colors, barycentric attachments and guide associations. All fitting and rendering runs locally.

```text
RGB + hair alpha + cameras   -->  anisotropic 3D Gaussians
           |                               |
           +----> tangent flow       density + support
                       |                   |
masked mesh + part --> depth-tested stroke lift --> connected guides
                                                       |
                             multi-view curve optimization
                                                       |
         root-frame expansion + undercoat + curls + wisps
                                                       |
       tapered clearance --> Curves / Alembic / GLB lines / LSS
```

This is a semi-automatic reconstruction tool. Supply the intended hairline, part, linear fiber color and oriented traces for a real shot. Occluded growth is inferred. View-independent tint is separate from the optimized grayscale appearance.

## Install from a checkout

Use Python 3.11 or newer. The example was exercised on Python 3.13 with CPU PyTorch, gsplat 1.5.3 and Blender 5.2. A C++17 compiler named g++ or clang++ is strongly recommended for large grooms. Without one the swept-radius probe uses a slow Python implementation. Embree still provides mesh visibility and centerline queries. Blender is an optional external application.

```sh
python -m venv .venv
# Activate the environment in your shell
python -m pip install -e ".[fit,test]"
python -m pytest
curvilinear-groom --help
```

The base installation only provides dependencies for lightweight strand consumers. Install the fit extra for the CLI. GPU fitting can use a compatible CUDA build of PyTorch and --device cuda. Both Gaussian and curve projection use the differentiable tensor implementation in gsplat.

## Reproduce the copper bob

Use a fresh output directory. With Blender on PATH, run from this checkout. The Blender scripts run in background mode. For isolated preferences set BLENDER_USER_CONFIG, BLENDER_USER_DATAFILES, BLENDER_USER_EXTENSIONS, BLENDER_USER_RESOURCES and BLENDER_USER_SCRIPTS to empty temporary directories.

```sh
python examples/copper.py ../copper
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P examples/render.py -- ../copper target
python examples/pack_views.py ../copper
curvilinear-groom gaussians ../copper/capture.json
curvilinear-groom volume ../copper/capture.json
curvilinear-groom fit ../copper/capture.json
curvilinear-groom optimize ../copper/capture.json
curvilinear-groom groom ../copper/capture.json
curvilinear-groom finish ../copper/capture.json
curvilinear-groom check ../copper/capture.json
curvilinear-groom export ../copper/capture.json --blender blender
curvilinear-groom motion ../copper/capture.json
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P examples/render.py -- ../copper result
python examples/plates.py ../copper
```

The demo generates a mannequin, a 24,576-strand target and two camera elevations plus four independent evaluation views. No downloaded assets are needed. The generator simulates manual annotations by projecting sparse procedural arcs onto **training images only**, rounding to pixels and adding noise. The reconstruction never reads the target strand archive. The demo tests a favorable case with known calibration, segmentation and color. Real footage needs those inputs prepared separately.

The Gaussian stage carves candidate centers in the training visual hull and fits 12,500 means, covariance factors, opacities and RGB by differentiable front-to-back compositing. The volume stage deposits mass at both signs of √3 standard deviations along each eigenaxis. The fit stage lifts strokes into supported density in front of the skin. Optimization adjusts low-frequency knots, widths and shade with a fourth-order compact Beta or Gaussian segment integral, perspective depth and confidence-weighted double-angle tangent loss. Evaluation views never drive gradients or stopping.

Read fit.json for normalized matte L1, premultiplied grayscale L1 and undirected flow error before, midway and after fitting. The comparison and detail plates show the final geometry. render-metrics.json measures soft mask IoU, normalized mask L1 and mean absolute RGB error over target hair. The curve loss and final Cycles metrics have different meanings. Loose ends, broad waves and the width of the part are useful visual checks.

## Input contract

Use the generated capture.json as a worked example. Paths are relative to that file. Use a separate directory for each experiment. Regenerate downstream files after any input change.

- Coordinates are right, down, back in millimetres. A front camera looks along positive Z. W maps world points to camera coordinates, K maps camera coordinates to pixels. Pixel centers are half-integers. Use per-frame W of shape (N,3,4) or (N,4,4) and K of shape (N,3,3) in scene_npz. Undistort first.
- training_frames names a uint8 RGB NPY array (N,H,W,3), including evaluation rows. train and hold are disjoint nonempty lists of row indices. Optional volume and prune subsets, strokes and contours must reference training rows. Never put duplicates of the same image in both splits.
- matte_mode may be supplied with mattes naming aligned (N,H,W) unsigned or normalized floating hair alpha, chroma with palette listing RGB byte triplets and optional Lab tolerance and background RGB, or dark for the original solid-background detector. Supplied masks work best when hair and skin colors overlap. Chroma and dark assume a plain background.
- mesh names an NPZ with vertices and zero-based triangles, or an OBJ or GLB. Convert positions with mm_per_unit, e.g. 1000 for metres. Inputs must already have the working orientation and outward winding. Provide binary scalp and exclude vertex masks or scalp_faces and exclude_faces face masks, inline in NPZ or via a masks NPZ. Match indices after import. Exclusions win. Include ears, neck and any shoulder collision geometry. Optional triangle_uvs and triangle_udim_tiles carry root UVs. Missing UVs give placeholder zeros. A pre-exported GNM group_names/groups archive can supply skin_exterior and ears instead, with explicit hairline bounds.
- bounds contains increasing [z,y] height_by_z and [z,x] part_x_by_z control pairs plus positive width in mm. Defaults use the masked mesh. style overrides fields of GroomConfig including linear color, and part_fraction from 0 to 0.5 for extra same-side growth along a visible part. The classic preset with dark matte preserves the legacy style frame. Override the geometry for a different head.
- For long waves, `style.support_depth_mm` controls how far to look along scalp normals for volume support (2–250 mm, default 30). `style.drape_fraction` sets the share of remaining bundles that follow hanging locks after reserving part roots (0–0.9, default 0). Use it only with measured long locks. Sampling grows beyond 52 stations for long guides, while the 9 mm segment limit stays in force. Supply a shoulder mesh if shoulder clearance matters.
- For conflicting silhouettes, `hair_wisps.supported_routes` checks artist edits against an explicit subset of training views of the affected layer. Rejected edits revert to the original strand. Record the subset, inspect opposite views and run the full clearance check on the merged groom.
- strokes maps a frame number string to lists of [width_mm,u0,v0,u1,v1,...] from root toward tip. Include overlapping views. A stroke needs at least three stations supported by the volume. The optional splats archive contains x (N,3), cov (N,3,3) in square millimetres, opacity (N,) in [0,1], and train listing all actual upstream training row IDs. Skip gaussians if supplying this archive. Provenance is a producer declaration.
- kernel accepts beta or gaussian. Set steps, size, bundles, copies, sections, curls and wisps to control cost and refinement. Optional profile supplies axis_limits_mm (y, left, right), center_mm, nape_mm and crown_mm for the side-band pass. See hair_profile.compact for sign conventions. Use trusted local inputs and tools only.

## Coherent locks and late refinement

On the relative preset, set `style.cohesion` toward 1 to suppress independent scatter, `flow_strength` to blend in the local principal axes of elongated splats and `tip_taper` to narrow the child bundle toward its ends. All three are fractions. Set `split_probability` and `split_start` for the fraction chosen for tip breakup and the fractional station where it begins. A narrower part and an increased `part_fraction` can supply full-length locks close to a seam.

Set `root_color` and `color` as linear RGB triples. The root shade transitions to the shaft over `root_fade`. `pigment_variation` scales fiber variation. `edge_brightening` and `edge_thinning` default to zero on the relative preset. In Blender use `configure_cycles`, `reviewed_material` with the gradient enabled and `shade_scalp` with a feathered `scalp_mask` on the eligible mesh.

For a neck cutout, the optional top-level `bust_cut_mm` is [height, rear depth]. In front-facing views (W[2,2] > 0.2), samples at or below this height and at or behind this depth are unobserved. Side and rear cameras still constrain them. This does not add collision geometry.

For a mesh with a neck and shoulders, set `profile.shoulder_y_mm` to the height at which the hanging locks can meet the bust and `shoulder_margin_mm` to a positive buffer. The guide pass measures both surfaces along the depth axis and routes each lock to the side requiring less motion. Smooth falloff spreads the correction along the lock. This is a static placement aid. The full mesh remains in the final swept-radius test.

To limit proud arcs close to the part, supply `profile.part_envelope_mm` as increasing [z, upper y] pairs and `part_band_mm` as a positive lateral falloff distance. Use these options alongside the side-band profile fields above. With an explicit scalp domain, `scalp_fade` can soften the transition into skin independently of sparse volume density. Pass the result through `scalp_mask` with only eligible scalp triangles.

After finish, an optional JSON recipe drives a separate refinement pass. Install the fit extra for CPU optical screening with Numba.

```sh
python -m curvilinear_groom refine capture.json --recipe locks.json
python -m curvilinear_groom check capture.json --refined
python -m curvilinear_groom export capture.json --refined --blender blender
python -m curvilinear_groom motion capture.json --refined
```

- `views` is a nonempty list of unique training camera indices. Choose views covering both sides of each edited lock.
- Optional `stereo` entries are [training view, zero-based stroke in that view, list of partner training views, fiber budget, width in mm]. Bidirectional tracking, triangulation and reprojection checks can reject a trace.
- Optional `arcs` entries are [zero-based fitted guide, start fraction, end fraction, fiber budget, width in mm]. An end of 1 replaces the tail. Earlier ends blend back into the original lock. Include at least three distinct guide samples.
- Optional `underlayer` takes `guides` (fitted indices), `count` and `width_mm` for filling sparse regions using measured paths.
- Optional `dress_part` applies after optical selection. Set `depth_range_mm` (increasing depth pair), `width_mm` (lateral reach), `lift_mm` (target height over the scalp), `feather_mm` (transition length) and `opening_mm` (half-width of the frontal fan). The solver eases high opposing crossings down and tapers fibers at the frontal boundary. It retains the original curve if no trial passes. Review the final result separately from the earlier optical scores.

The solver pairs opposite crossings along the part, exchanges tails with cubic bridges and fairs local hairline departures. Both strands in a pair must pass the turn and skin checks. Stereo, arc and underlayer proposals retain the seated edge. Optical screening tests whole candidate families after geometry rejection. It uses skin depth and transmission exp(−coverage), requiring increased hair support and no increase in background coverage summed across views. Inspect per-view changes in `refined/screen.json` and the full neutral check in `refined/check.json`. The unrefined archive remains available. Always start in a fresh directory if input assets change.

## Python and output

```python
from curvilinear_groom.pipeline import Pipeline
from curvilinear_groom.config import GroomConfig

job = Pipeline("../copper/capture.json")
job.check()
print(GroomConfig.classic())
```

The check stage tests the saved float32 strands. The root is intentionally seated on the skin. A connected contact prefix is allowed there. The first edge is checked for a return after separation, the full shaft is checked from 0.5 mm onward, and all edges after the first are checked without that exception. Centerline and inward-departure tests are separate. This does not test hair against hair or simulate dynamics. Motion exercises a reversible rigid turn via local triangle frames.

Export writes export/lines.json with schema curvilinear.lss/1, a GLB with hidden Guides and visible line primitives, and two raw streams per role. Vertices are little-endian float32 XYZ plus radius in metres, Y up. Indices are little-endian uint32 segment start indices with end equal to start plus one. UV, attachment and guide attributes remain in the GLB. With --blender the worker independently reopens curves.blend and both Alembic caches. Use a fresh export directory. The lower-level hair_lod module handles bounded station reduction and an optional fingerprint-checked external validator. No external runtime is required to write the basic buffers.

The first edge is swept at full radius from the follicle itself against every face outside the declared growth domain. This closes the sub-millimetre seating exception at mask boundaries. Finish counts rejected roots and check repeats the test on the saved geometry.

## References

George Shramko, Shrisudhan Govindarajan, Rudy Lam, Yizheng Xie, Daniel Rebain, David B. Lindell and Andrea Tagliasacchi, [Spaghetti Splatting: Differentiating Curvilinear Dirac Masses via Convolution](https://arxiv.org/abs/2611.12716v2), 2026. Independent implementation. Projection uses [gsplat](https://github.com/nerfstudio-project/gsplat). [Google GNM](https://github.com/google/GNM) is one optional source of labeled head geometry.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
