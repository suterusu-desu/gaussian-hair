# How a groom is built

`gaussian-hair-groom run` takes a capture through every stage below and leaves the finished hair in `groom.npz`. You can also call each stage by name, which helps when you want to inspect or change one. Each stage reads the files of the one before it. Start a fresh job folder when the inputs change.

```text
gaussians → flow → volume → fit → optimize → groom → finish → check → export
```

`run` reuses a Gaussian field you supply, or a local `splats.npz`, and fits one if it finds neither. With `"rods": {}` in the capture it hands over to [optical rods](RODS.md) for the final fit, the method we use for finished work. [Direct fitting](DIRECT.md) is an alternative for the same step.

## Soft volume

First the hair becomes a cloud of soft, stretched blobs. It has no strands yet, but it says where hair is, how dense it is and roughly which way it runs.

The Gaussian stage carves candidate centers in the training visual hull and fits 12,500 means, covariance factors, opacities and RGB by differentiable front-to-back compositing. The volume stage deposits mass at both signs of √3 standard deviations along each eigenaxis. The fit stage lifts strokes into supported density in front of the skin. Optimization adjusts low-frequency knots, widths and shade with a fourth-order compact Beta or Gaussian segment integral, perspective depth and confidence-weighted double-angle tangent loss. Evaluation views never drive gradients or stopping.

## Strand directions

Next the program looks for fine lines in every photograph. A line in one picture only gives a direction on the image. The same line seen from several angles gives a direction in space.

The flow stage measures direction in up to 160 training views and stores it in flow.npz. Filters at 24 angles produce tangent observations. Weak observations receive a bounded boost from aligned ridges within a 5×5 patch. The axis closest to the visible tangent planes estimates strand direction. flow.json reports separate held-out angles for this field and for the Gaussian covariance axes. Optical rod runs skip this diagnostic to keep evaluation photographs out of reconstruction. Earlier staged jobs without flow.npz can still finish through the covariance fallback.

## Guides

Following those directions step by step draws long curves through the hair. These guides stand in for the whole hairstyle, each for about a hundred hairs.

Guides are streamlines of the measured directions, grown both ways from evenly spread seeds, trimmed where several cameras show clear skin or backdrop, continued along their neighbors where they were cut short, and seated with a quintic bridge. Unsupported stations can borrow a bounded displacement from four neighboring guides on the same side of the part. A contrast ridge in overhead views locates the part where directions separate. Elastic fairing and a direction-sensitive sheet comb prepare the free-vertex solve without moving roots, first edges or endpoints.

## Fit to the photographs

The guides are then drawn over the photographs and bent until they agree with them in outline, brightness and direction.

`strand_fit` moves every vertex except the follicle. The loss has asymmetric coverage, brightness, an alpha-normalized angle to the 24-angle tangents, the squared turning angle per unit length and a distance transform that brings strays back from anywhere in the image. A signed distance grid keeps strands off the head at every step. Segments divide where their ends are pulled in opposite directions. Tips grow into photographed hair and withdraw from clear backdrop. Defaults are 600 steps over 96 views at 256 then 448 pixels. Override any key of `optimization`, such as `turn` or `direction`. One guide stands for about a hundred hairs, so both weights are larger than those published for single strands.

Read fit.json for normalized matte L1, premultiplied grayscale L1 and undirected flow error before, midway and after fitting. render-metrics.json measures soft mask IoU, normalized mask L1 and mean absolute RGB error over target hair. The curve loss and final Cycles metrics have different meanings.

## Fill in the hair

Each guide becomes a lock of many hairs. This step decides how many hairs each one gets, where they are rooted and how they settle on the head.

Trilinear mass fitting distributes strands among viable guides. On long styles, opacity and projected cross section estimate front demand. A second allocation after seating transfers whole paths within scalp area limits. It keeps at least one representative of each participating clump and the majority of each rear patch. Unsupported transfers are left unfilled.

Measured flow, the host surface and support volume guide root departure, shoulder placement, and the rear envelope. Spacing relaxes crowded samples while preserving the seated edge. `settling` can adjust `margin_mm`, `spacing_mm`, `threshold` and `max_move_mm`. Distance-based taper preserves mass through long bends. The part fades into the whorl.

Finish includes Hungarian crossing exchange, frontal tangent variation and training-only optical screening of measured arcs and rear infill. Measured roots use staggered seats, a paired trajectory exchange and field-aligned dimensional arches. Fresh seats get new UV and tile bindings. The covariance fallback keeps its normal-height target and terminal support correction. The finished archive is groom.npz. Inspect check.json, growth/clearance.json and the production directory for the generated plan, screening decisions, dressing and drape reports. Clearance includes all shaft edges and an unseated radius test against excluded triangles at the root. This is a static host check. Spacing does not guarantee pairwise hair separation.

[From measured surface to seated hair](HIDDEN_HAIR.md) explains the reasoning behind these steps.

## Shoulders

If the photographs stop at the neck, the hair can be laid over a separate body afterwards.

When the photographs show only a head, set `mesh` to the head and neck and `body` to the whole bust. The bust must start with the same triangles. Hair grows against what was photographed, then the drape stage lays it over the shoulders and rechecks clearance. The photographed version stays in undraped.npz. For sufficiently long rear locks an interior Laplace field guides a bounded depth redistribution. body.json records which proposals cleared the host. Clear pixels where the missing body would stand hide the hair behind it and are not counted against that hair.

## Color

Color is estimated twice, once as physical pigment and once as a simple palette for tools that need plain colors.

The measured rod solver estimates eumelanin, pheomelanin and roughness over scalp position and strand length. Use `hair_blender.archive_material(archive)` to load the physical material in Cycles. The studio SH estimate stays in the fit receipt.

With normalized splat `rgb` (N,3) the relative preset estimates a diffuse palette. Clump-smoothed local chromaticity modulates the root, shaft and tip. Luminance is constrained to increase or stay level. An explicit `color_mode` of `flat` retains the configured palette. Blender reads curve attributes with `reviewed_material(gradient=True, tips=True)` for the three-anchor ramp. Older consumers retain the shaft color. Apply `boundary_fade` before the per-corner scalp mask to soften excluded edges.

## Clearance check

No hair may pass through the head. Every saved hair is tested at its full thickness.

The check stage tests the saved float32 strands. The root is intentionally seated on the skin. A connected contact prefix is allowed there. The first edge is checked for a return after separation, the full shaft is checked from 0.5 mm onward, and all edges after the first are checked without that exception. Centerline and inward-departure tests are separate. This does not test hair against hair or simulate dynamics. Motion exercises a reversible rigid turn via local triangle frames.

The first edge is swept at full radius from the follicle itself against every face outside the declared growth domain. This closes the sub-millimetre seating exception at mask boundaries. Finish counts rejected roots and check repeats the test on the saved geometry.

## When directions cannot be measured

With too few usable lines in the photographs, or with jobs made by an older version, the program falls back to the shape of the blobs and a smoother curve fit.

Without measured directions, scalp rays sample optical mass. A low-mass channel with changes in the signless orientation tensor suggests the part. Supported shaft traces integrate the principal covariance field in both directions and attach to eligible faces. Optional `auto_seed.count` budgets proposals. `auto_seed` and `fit` invoke the same stage. Both retain automatic guides when strokes are present. The manual guides come first to preserve legacy guide indices. Supplied part or height controls affect their own depth interval. Look at bounds.json, style.json and initial.npz.

Covariance guides and existing jobs keep the spline fit. Natural cubic offsets use arc length, at least 11 knots and a cap at the sample count for long guides. The batched objective penalizes second differences. CUDA defaults to four training views per update and 224 to 448 resolution. Evaluation stays at the starting resolution. Adjust `optimization.knot_mm`, `batch` (1–8) and `fine` to control work.
