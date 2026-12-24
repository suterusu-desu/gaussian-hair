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
Camera order and sampling seeds are deterministic. Parallel reductions
during fitting can change individual placements across rebuilds. For a
byte-level CPU isolation test, pin the BLAS, OpenMP and Numba thread counts
to one and compare runs with the same device and software versions.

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
5. Fit a hierarchy at three scales. Pool each training photo to three
   resolutions chosen from focal length and working distance. Steer the
   negative Gaussian Hessian of log luminance along the dominant eigenaxis.
   Compare signed responses, downweighting isotropic patches and excluding
   the matte boundary. Fit the transmittance-weighted relief of the packed
   guides directly through the same 16 × 16 rasterizer. A crest has opposite
   polarity from a shadow valley. Color stays fixed during this fit.
   Couple compatible departures over 0–25 mm and phase-align each route
   to a medoid in position and tangent space. Optimize the transported
   spline, arched cross section and residual microguide motion together.
   The section targets range from 10 to 18 mm. A dense visibility pass
   transfers the measured surface relief and transverse attraction to the
   visible shafts. Protect the upper scanline envelope as the lower
   curtains release in long hair. On short styles, restore lost interior
   opacity and depress unsupported arches over their full span. This
   shape-from-contrast cue is
   approximate in regions with strong specular highlights.
6. Check the apparent width of the upper slope against frontal training
   photographs when they have a uniform background. Before growing the
   final fibers, compare projected strip transmittance with observed edge
   contrast. Use a bounded, smooth lateral correction on high glancing
   arcs only. Protect the center, seated ends and lower curtains.
7. Allocate up to 20 physical fibers per rod, including separately
   released single wisps. After failed singleton trials a full bundle can
   try another wisp. A qualified wisp occupies one of the same slots. Pigment diversity comes from bounded per-fiber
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

8. Integrate projected fiber area per voxel and axis on the qualified
   geometry. Six escape probabilities give an effective optical depth.
   Invert one order-two log-radiance environment jointly with a trilinear
   scalp-disk and normalized-arc field of two pigment concentrations and
   cuticle roughness. Every camera uses the same material and environment.
   The CUDA tile backend evaluates surface reflection, forward transmission
   and internally reflected transmission before binning. Those rays use
   different cone spreads and half-angle shifts. Ordered transmittance
   composites their sum and a local two-stream return. Analytic adjoints
   flow through the light, optical depths, directions and absorption to
   the shared field. The tensor implementation is the numerical reference.

## Intrinsic material

The inverse problem is underdetermined. Median diffuse reflectances set the
scale and relative broadband extinction prior. The solver regularizes its
spatial changes and limits chromatic differences in the environment. The
result represents effective pigment in the capture's RGB bands. Absolute
chemical concentrations and a unique lighting solution cannot be inferred.
The three cones, six propagation directions and local return approximate
lighting during optimization. Cycles traces the final fibers independently.

The optional JSON object `rods.optics` accepts `resolution` (4–64 sites per
disk dimension, default 20), `knots` (3–32 along the strand, default 9),
`steps` and `random_seed`. Production defaults to 192 updates or one full
epoch, whichever is larger. The pipeline writes `rods/optics.npz` with the
lattice in (arc, v, u, channel) order, center, two absorption spectra,
prior, per-camera visit counts, optimization loss and 9 × 3 lighting fit.
Only the intrinsic quantities follow the fibers into `groom.npz`.

- `eumelanin`, `pheomelanin`, `roughness` are N × S half-precision arrays,
  one value per physical station in root-to-tip order.
- `absorbers` is the common 2 × 3 RGB optical-density basis repeated N
  times so any curve subset is self-contained. Multiply E and P by its
  respective rows and add before Beer attenuation.
- Use `hair_blender.archive_material(archive)` with `add_curves`. The
  material links these scalar station attributes to Chiang absorption
  and longitudinal roughness, IOR 1.55. Legacy RGB anchors are still
  exported for readers without a physical shader. No probe radiance,
  visibility or scalp color is needed to shade an inverted groom.

## Receipts and limitations

The stage keeps its input at `rods/seed.npz`. It writes the optical chart,
rest paths, spline fit, settled guides, candidate groom, qualification and
training report under `rods/`. A passing candidate replaces the working
groom. An exported job is protected from replacement. A rerun uses the
frozen seed for the explicit stage and checks its manifest digest.
The default hierarchy has 208 ribbons, limited by the number of distinct
routes. Its fine fit adds 480 updates for long styles or 448 for short styles.
Small CPU fixtures run at least one camera epoch. Override `rods.hierarchy.count`, `steps`, `ridge_weight`, `cohesion`,
`relief_strength`, `lr` or `random_seed` in the nested object for controlled
fits. See `rods.json` for per-level losses and separate camera visits.
`rods/hierarchy.npz` contains the macro assignment, spine indices,
section widths in mm, phase map, dense positions and fitted coefficients.
In `groom.npz` the per-fiber arrays `parent` and `macro` index the microguide
and macro ribbon. The `fine` and `extended` arrays are boolean per-fiber labels.
Inspect the reflective anchors, training visits and packing residuals in
`rods.json`, and the continuous segment tests in `check.json`.

The measured route archive supplies topology and color anchors. The
optimizer cannot recover an entirely absent curtain from an empty seed.
The packing step approximates a fiber continuum. Final checks cover
fiber against host, including a supplied body, and do not certify
pairwise fiber separation. Numerical tests use sampled segments.
Inspect lit renders for longer-radius ridges or isolated curls even
when every single bend passes.
