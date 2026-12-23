# Optical depth and coupled rods

Use this stage for a calibrated hair field with an attached physical seed.
Coordinates are millimeters, with +Y down and +Z posterior. Supply the
registered head, optional matching body, binary growth and exclusion masks,
training photographs and calibrated cameras. The Gaussian archive needs
`x`, `cov`, peak `opacity` and `train`. Camera splits are checked before fitting.

## Invocation

With the fit extra and a CUDA-enabled PyTorch installation, run
`curvilinear-groom rods capture.json --device cuda` in a prepared job with
`groom.npz`, the matching volume and split. The equivalent MCP tool is
`run_stage` with `stage` set to `rods`. Launch the server with the appropriate
device and use a single writer per job. Use a fresh folder for different
inputs.

To select this method for a new job, add a `rods` object to the manifest
before building the volume and use `run`. The measured streamlines receive
elastic fairing before the seed groom is generated. The rod stage performs
the inverse rendering. The existing `direct` solver remains available for
previous manifests. Select only one final solver per job.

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

The optional `steps` overrides 304 updates on long routes and 512 on short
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
   support sets a 5–10 mm feather in density and root radius. When hair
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
   Root and tip colors share a single keratin scattering model in Cycles.
   Filter the actual sampled curves for closed tips, single-edge turns
   below 15 degrees and radius-aware contact. A seated first segment may
   contact its permitted follicle. Excluded triangles get no exception.

## Receipts and limitations

The stage keeps its input at `rods/seed.npz`. It writes the optical chart,
rest paths, spline fit, settled guides, candidate groom, qualification and
training report under `rods/`. A passing candidate replaces the working
groom. An exported job is protected from replacement. A rerun uses the
frozen seed and checks its manifest digest.

The scaffold supplies route topology and the reflectance scale. The
optimizer cannot recover an entirely absent curtain from an empty seed.
The packing step approximates a fiber continuum. Final checks cover
fiber against host, including a supplied body, and do not certify
pairwise fiber separation. Numerical tests use sampled segments.
Inspect lit renders for longer-radius ridges or isolated curls even
when every single bend passes.
