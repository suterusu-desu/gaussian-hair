# Direct fitting

Instead of bending a few thousand guides, this stage moves tens of thousands of finished hairs one by one until they match the photographs. It keeps small irregularities that guides smooth away, but it needs a good groom to start from. Use it as an alternative to [optical rods](RODS.md), never together with them.

The native pass starts from an existing checked groom. It fits a stratified subset of the real fibers at the input pixel resolution. The host and cameras stay fixed. Store the same calibration, matte and training split used by the upstream flow fit.

## Run

Install the fit extra, a CUDA build of PyTorch, nvcc and a matching C++17 host toolchain. Run in a trusted writable job directory before exporting.

```sh
gaussian-hair-groom direct job/capture.json --device cuda
gaussian-hair-groom check job/capture.json
```

To include the pass in a fresh reconstruction, put a `direct` object in the initial manifest and use `run --device cuda` with the manifest path. An empty object selects defaults. Changing the manifest invalidates upstream stage metadata. Use the standalone stage on an existing job to retain its manifest. The MCP server accepts an operator-selected `--device cuda`. Clients use `run_stage` with stage `direct`. Device selection stays with the operator.

| Option | Default | Meaning |
|---|---:|---|
| count | 42000 | Independent polylines, capped by eligible fibers |
| target | 94800 or 102000 | Physical budget for compact or long styles, limited by the number of valid pairs and triples |
| stations | 28 or 42 | Short or long initialization, before adaptive edits |
| views | Full training split | Optional limit selects evenly spaced rows |
| steps | 4116 or 4048 | One native image per update, shuffled without replacement per epoch |
| interval | 686 or 506 | Graph edits and nearby-axis refresh |
| direction_weight | 0.14 | Exposure and measured field alignment |
| angle_weight | 0.68 | Projected orientation loss |
| turn_weight | 0.047 | Scale-normalized curvature penalty |
| freeze_steps | 0 for compact styles | Long runs with at least eight complete epochs and no partial epoch use the last quarter rounded down to whole epochs. Set zero to keep adapting. |
| knots | 8 | Per-fiber arc controls |
| kernel | beta | Compact fourth-order profile or gaussian |
| lr | 0.018 | Initial vertex step in mm |
| seed | 713 | Training sampler |

The portable tensor renderer is available for small CPU experiments. Keep counts small enough for the per-pixel hit lists. The native pass rejects CPU counts above 2048. Image precomputation uses host memory proportional to the number of selected pixels. CUDA uses memory proportional to tile overlap. The first render compiles the installed translation unit into a per-user cache keyed by source, compiler version and device architecture.

## What is fitted

- A 16×16 tile bins segment bounds and sorts by positive midpoint depth. Each 64-segment bucket records incoming transmittance and accumulated features. Its backward block reconstructs the suffix contribution from the final pixel and the prefix. Ordering, visibility and frustum clip choices are discrete.
- A frustum-clipped training-camera frequency bound refreshes every 100 steps and after topology changes. World variance is 0.2 divided by squared maximum frequency. Pixel variances are 0.3 for the compact kernel and 0.1 for the Gaussian. Mass compensation uses the unfiltered transverse scale.
- A visible dual cell on the fixed head surface carries a learnable RGB value. Cell zero represents the background. The proxy optimizes color only. The observed matte routes photometric derivatives between the proxy and the strand layer. The foreground carries RGB controls and first-order directional coefficients. RGB L1 and D-SSIM have weights 0.8 and 0.2.
- Coverage charges missing foreground twice as strongly as excess. Distance-transform samples, normalized double-angle measurements, scale-aware turning and a detached neighboring axis field guide geometry. The latter queries up to 64 nearby segments from the top 30 percent by image-gradient exposure, omits the same strand, and rejects weak or conflicting votes.
- Roots remain fixed. A 256³ signed-distance field rejects inward descent near the surface and projects in bounded increments. The grid cannot certify a swept edge. Physical release checks centerlines, tapered radii, the half-millimeter seating allowance, first-edge returns and full first-edge contact with excluded triangles.
- Opposing lateral gradients trigger splits. The observed hull and optical volume guide tip growth and retraction. Adam buffers follow surviving and interpolated vertices. Each graph records per-camera visit counts. A second axis term uses the most compatible confident observation among six nearby samples of the fixed measured field.
- Physical release samples the graph by arc length. Terminal opacity controls retained length. Short gaps can be bridged. Bad paths first restore proximal support, then backtrack toward the same follicle's seed. Remaining failures and tips returning to within 2 mm of a proximal segment are discarded.
- A two-pass depth buffer measures local direction error in up to 68 calibrated training images. Perspective tangent planes constrain visible edges. Screened integration limits the result to local shape changes and preserves the first edge. Physical rejection reverts the whole change.
- Long styles estimate separate crown banks from the Gaussian envelope and relative brightness along each meridian. Nominal crest widths span 4–9 mm at reference scale. The support pass turns a fraction of near-part roots diagonally before they fan out. Whole families then provide shallow longitudinal coverage where projected follicles are sparse. A family stays in place if any member fails the physical, turn or bank check. Launch angles are measured above the tangent plane. The compact pass uses supported centerlines as curl axes in a joint position and tangent space. It applies stronger attraction at the crown and releases sparse peripheral bends with fine radii. These are geometric priors. The shading coefficients learned for image reconstruction are kept separate from physical reflectance. For controlled Blender comparisons, `reviewed_material(..., matched_lobes=True)` holds the scattering settings constant when a gradient is present.

## Physical families

Every released path belongs to an independently fitted center. One or two parallel fibers follow the center in a rotation-minimizing frame. The radius of this bundle is 0.25–0.55 mm beyond the seating zone. This is separate from the individual fiber radius. Each sibling gets its own face, barycentrics, UV and tile. Projection at a domain edge can use a shorter offset inside the original triangle. A family with no valid sibling is dropped. Third fibers favor strong optical support. The target count is a budget within the achievable range of two to three fibers per retained center.

The archive stores graph row in `parent`, source row in `optimized_id` (after bank filtering), role in `member` (0 for the center, ±1 for siblings) and mean optical support in `support`. Drape moves centers as a group with their siblings. This keeps their offset vectors intact across the shoulder. A failed body contact removes the whole family. Check each final archive, including the stricter seat tests. These checks cover static host contact. They do not certify hair-to-hair contact or animation.

### Fine tuning a fitted graph

For a two-phase fit, the adaptive graph stays in `direct/graph-adaptive.npz`. The final graph and phase receipts each contain that phase’s own visits. The top-level optimization receipt totals both. This bounds repeated expansion of the tiled buffers. The last phase starts at 0.0032 mm for the default learning rate.

The Python optimizer accepts an optional `warm` mapping from a saved graph produced on the same seed, cameras and split. Check the input provenance before reuse. The function validates owner runs, matching seed IDs and positions, unchanged follicles and appearance dimensions. A new run keeps positions, curve parameters, appearance controls and proxy colors. It resets Adam, exposure estimates and camera counters. Keep the original receipt and count visits separately across phases. Set the interval to the number of additional steps to hold topology fixed. The command-line stage starts from the physical seed each time.

The first standalone call preserves its incoming archive as `direct/seed.npz`. Repeats start there. A fresh upstream finish refreshes the seed. The variable graph, appearance and optimizer history are saved in `direct/graph.npz` and `direct/report.json`. Physical checks precede publication to the working groom. For jobs with a body, check the free groom and the final drape independently.

## Optional upstream Gaussian field

In a new job without a supplied field, setting `"dense_gaussians": {}` selects the CUDA gsplat stage. It starts from the visual hull and fits native RGB and coverage. The options are `count` (24000), `budget` (250000), `steps` (3000), `interval` (150) and `erank` (0.003). The rank prior targets hair-only masks. Set its weight to zero for mixed anatomy. Visibility-weighted projected gradients select ellipsoids. Wide ellipsoids split along the long axis and compact ones clone with a small offset. Daughter opacity preserves transmittance at coincidence. The optimizer retains moments for unmodified survivors. The output event columns are step, population, pruned, split and cloned.

## Verification

```sh
python -m pytest -q
python tests/cuda_verify.py
```

The standalone device test requires CUDA. It compares forward pixels, gradients and directional differences against the reference for both kernels with overlapping buckets, a depth discontinuity, an end-on segment and partial edge tiles. A numerical pass certifies those fixtures. Judge the groom from held camera views and inspect its physical archive separately.
