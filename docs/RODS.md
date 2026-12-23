# Optical depth and coupled rods

Start with calibrated images and an anisotropic hair field. Use millimeters,
+Y down and +Z posterior. Supply the registered head, optional matching body,
growth and exclusion masks, calibrated cameras, training photographs and mattes
or a supported matte mode. The Gaussian archive needs `x`, `cov`, peak `opacity`
and `train`. The capture's training rows and holdout must be disjoint.

## Invocation

For an existing Gaussian field install the `rods` extra with CUDA-enabled
PyTorch, an available C++ compiler and nvcc. Add `"rods": {}` to
`capture.json`. In an input-only directory the following interfaces invoke
the same reconstruction.

- CLI — `curvilinear-groom run capture.json --device cuda`
- Python — `Pipeline("capture.json", device="cuda").run()` from
  `curvilinear_groom.pipeline`
- MCP — start `curvilinear-groom-mcp` with a private job root and CUDA
  device, then use `run_stage` with stage `run`.

The explicit `rods` command, `Pipeline.rods()` and MCP stage `rods` also
bootstrap a fresh capture without the manifest key. If a saved physical
groom and its matching job are available, the explicit stage can instead
refit them. Use one writer per job. A new run rebuilds initial routes.
The `fit` extra is necessary for optional upstream dense Gaussian fitting.
Select only one of `direct` or `rods`.

The initial streamlines combine measured training flow, Gaussian covariance,
the scalp domain and any supplied local strokes and bounds. Elastic fairing,
surface attachment and the front and rear distribution establish a set of
metric routes. At most 64 evenly spaced training views supply scene-linear
root, shaft and tip reflectance estimates from eroded matte interiors. These
are low and middle quantiles with an achromatic veil estimate. They cannot
resolve unknown lighting or absolute radiometric scale. Explicit late arc
and lock edits use the full physical seed path before rod fitting.

The default configuration is equivalent to

```json
{
  "rods": {
    "count": 6200,
    "target": 94000,
    "modes": 16,
    "stations": 56,
    "batch": 8,
    "quantile": 0.88
  }
}
```

The optional `steps` overrides 480 updates on long routes and 944 on short
routes. A batch requires 8 to 16 distinct cameras. Budget enough updates to
cover all training rows. Check visits in the report. Small CPU tests support
up to 512 guides. At full scale the implementation keeps training tensors on
the device. Memory grows with total image area and the number of rod samples.

## Method and units

1. Trace a spherical chart from the center of the eligible scalp bounds to
   the first triangle hit. Each anisotropic Gaussian is integrated from that
   hit outward. Completing the square along the ray gives a transverse
   Mahalanobis weight and a truncated normal CDF. Convert peak alpha to
   optical depth with −log(1 − alpha). Use the cumulative mass quantile
   as the local core boundary. A directional neighbor list, a finite ray
   length and a filtered transverse footprint approximate the field.
   Shadowed cavities and non-star-shaped surfaces require the separate
   triangle checks below.
2. Estimate effective rank from an extinction-weighted moment of unoriented
   principal axes. Nearly round splats receive less weight. The rank and
   guide length control lateral divergence. At the growth boundary optical
   support sets a 7–10 mm feather in density and root radius. When hair
   extends below the head, the depth distribution guides the allocation
   between front and rear routes.
3. Optimize cubic displacements and material roll with a 12 mm clamped
   launch. Rasterize projected segments with the tiled CUDA backend or
   the small tensor reference. Accumulate the per-camera adjoints before
   pulling them through the spline and taking one optimizer step. The
   image objective combines signed distance weighted coverage, projected
   exterior distance, RGB L1, D-SSIM and double-angle filter evidence.
   A discrete elastic model penalizes changes in length, bending and
   section twist. The energy includes gravity and one-sided SDF contact.
4. Deposit quadrature volumes onto a 3D grid. Transfer the gradient of
   excess density back to the rods. Alternate compliant axial and chord
   projections with a 0.15 mm SDF constraint. This clearance is a solver
   target. Grid interpolation alone cannot certify a continuous tube.
   Check the packed silhouette using projected optical area. Fair
   unsupported crests and use tangent frames with fitted roll to attach
   independent neighboring follicles. No elevated layer is exported.
5. Allocate up to 20 physical fibers per rod, including separately
   released single wisps. Pigment diversity comes from bounded per-fiber
   gain and the fitted bundle value. Seed reflectance sets the palette.
   Along the part, stagger near-bank seats and vary crossing heights.
   Diffuse along-part root counts separately for each bank. Taper this
   shift at the frontal endpoint and carry it along the early shaft.
   Ground fine 18–24 µm radius hairs on valid faces along the front and
   temple edge. Continue occasional outer curls through a tapered bend.
   Compare proposed glancing arcs against optical coverage in the
   training masks. Favor sparse exits and allow nearby parallel shafts
   to accompany supported curls. Group longer endings by compatible
   terminal paths and tangents.
   Root and tip colors share a single keratin scattering model in Cycles.
   Filter the actual sampled curves for closed tips, single-edge turns
   below 15 degrees and radius-aware contact. A seated first segment may
   contact its permitted follicle. Excluded triangles get no exception.

## Receipts and limitations

The stage keeps its input at `rods/seed.npz`. It writes the optical chart,
rest paths, spline fit, settled guides, candidate groom, qualification and
training report under `rods/`. A passing candidate replaces the working
groom. An exported job is protected from replacement. A rerun uses the
frozen seed for the explicit stage and checks its manifest digest.
The `fine` and `extended` arrays are boolean per-fiber labels.
Inspect the reflective anchors, training visits and packing residuals in
`rods.json`, and the continuous segment tests in `check.json`.

The measured route archive supplies topology and color anchors. The
optimizer cannot recover an entirely absent curtain from an empty seed.
The packing step approximates a fiber continuum. Final checks cover
fiber against host, including a supplied body, and do not certify
pairwise fiber separation. Numerical tests use sampled segments.
Inspect lit renders for longer-radius ridges or isolated curls even
when every single bend passes.
