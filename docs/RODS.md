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
   temple edge. Qualify the actual samples at their physical radii.
   A seated first segment may contact its permitted follicle. Excluded
   triangles get no exception.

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

## Continuous scalp allocation and sampling

The fitted patches form a kernel density model on a pole-safe, equal-area
scalp disk. Its quadrature size depends on the number of microguides. The
requested output count never enters either fit. A cubic potential moves
seats by the gradient of a convex map. The lattice also predicts log mass,
base-radius gain, elevation and lateral steering. Its analytic Jacobian
remains positive across cell boundaries. With source mass multiplier
`m`, density per destination area changes by `m / det(DT)`. Sampling uses
`m` once and transports the result through T.

High-resolution training frames supervise visible part, forehead and
temple bands in the depth-tested tile renderer. It compares coverage,
multi-scale residuals and measured axes. A second transmission exposure
at low optical mass gives useful gradients at partly visible roots in
otherwise opaque overhead views. A local axial mass prior limits alternating
clumps and holes along each bank. The fitting pass uses a local tangent-plane
model. Realization projects to eligible triangles and shortens a proposed
move if necessary. Host color and the studio light do not vary in this fit.

A deterministic inverse-CDF sequence advances one sample per represented
ribbon, then fills using bit-reversed strata. Each draw has its own disk
sample and transported transverse offset. The same seed and fitted model
give nested prefixes, including the physical station attributes. Small
draws are sparse guides. Use their reported mean multiplicity for an
optical approximation or interpolate render strands from them. Their
radii stay physical at every budget.

- `rods.transport` accepts `resolution` (8–128), `samples` (at least 16),
  `steps` and `random_seed`. Production defaults to an 84 × 84 cubic
  lattice, up to 24,576 quadrature samples and at least 192 updates.
- `rods/quadrature.npz` stores the fixed source patches and reference
  shafts. `rods/transport.npz` records the fitted lattice, chart center,
  seed, loss, camera visits and input digests. `rods/optics.npz` supplies
  the intrinsic lattice. Keep these with the calibrated job, split,
  measured flow and volume. No previously drawn groom is needed.
- A 94,000-fiber run also checks and writes `lods/5000/groom.npz` and
  `lods/25000/groom.npz`, each with a check and a report. For a different
  budget run `curvilinear-groom lod capture.json --budgets 7500 24000`,
  call `Pipeline("capture.json").lod([7500, 24000])` or send
  `{"job":"demo","stage":"lod","budgets":[7500,24000]}` to `run_stage`.
  Use at most 16 distinct positive counts up to the stored capacity. The
  sampler runs on CPU without evaluating the fitting losses.
- In each draw `sample_id` is the persistent prefix index, `patch` is the
  source index, `scalp_uv` is the final disk location and `root_uv` is
  the mesh UV. `density` reports the normalized relative prediction at
  the source patch. `step_fraction` records the accepted move. Zero means
  the original triangle was used. The finite mesh, clearance line search
  and discrete sampling introduce small deviations from the smooth field.

## Airy ends and the dense contour

The signed-distance loss uses the strict 50% matte on the fitted carrier
rods. The renderer still evaluates the complete groom. After the packed
fit, sample alternate endings and score them in the training cameras.
Keep partial mattes in the 3–55% range. Also estimate opacity from narrow
dark lines against the nearby studio background. That second signal helps
when a thresholded segmentation has already lost the faint ends. Fixed
head and bust depth block it over the subject. A textured backdrop or
large camera drift can still make the estimate unreliable.

Measure the narrow lines that protrude from the opaque region, including
curls with a dark center and translucent edges. Weighted shortest paths
follow the lines back to the dense mass. When distance peaks before the
visible tip, test continuations through the bend until support stops.
Lift each track at the depth of a nearby grazing guide. The first cubic
arm follows the guide tangent and the second fits the measured arc. This
is a surface-based depth estimate, so compare several bends and retain
a lifted shape only when it beats the original continuation across views.

The score uses visible transmittance, local orientation, exposed length
and turning. A curl that looks convincing in one view can project to a
straight spike in another. Charge clear rays in those views and allow
closer exits where multiple cameras see them. Neighboring locks may
share the bend. Each keeps its own launch and staggered ending. The
density selector also considers the change in projected optical support
from individual siblings. It preserves the fine fringe and the nucleus
of supported curl families.

Other terminal groups peel away from the last wave. Single flyaways
compete for a separate budget. Check projected visibility again on
each actual candidate before sampling the continuous scalp distribution.
The number released depends on photographic support and clearance.
Each free tip tapers to a 4 µm radius. The transverse offset gathered
for a pointed core tuft is restored when the solver tests a free child.

Within each transported microguide, allocate adjacent intervals to its
open curl and dense sheet. A complete stratified cycle targets 3–10
fibers per small curl or one flyaway, preserving the total learned mass
of the guide. A guide with too little mass for a group retains at least
one dense sibling when feasible. Shorter prefixes can sample only part
of that curl.

Every release and resampled LOD must clear the host and reject closed
hairpins. Core fibers, the crown above the chart center, long styles and
the first 55% of each strand stay below 15° per edge. Only designated loose
curly ends below the crown may turn by up to 35°, beyond 55% in both arc
length and sample index. A curl returning into the crown loses that allowance.

- `release` is 0 for the dense layer, 1 for lifted companions, 2 for
  glancing curls and 3 for single flyaways. `outer` marks all three free
  classes and `curly_tip` enables the spatially restricted bend test.
- `halo_votes` records training cameras with a soft witness for the
  individual path before scalp resampling. `extended` marks hook members,
  `traced` marks those sharing a lifted image track and `wisp` marks
  single flyaways.
- `reach_mm` records the proposed lift or maximum excursion of the
  photographed track from its start. The visible gap behind a strand also
  depends on its neighbors, camera and host depth.
- The design allocates small subgroups inside a guide. Visibility, contact
  rejection and progressive sampling change the final number per guide.
  Sparse draws can retain only a single representative.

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
