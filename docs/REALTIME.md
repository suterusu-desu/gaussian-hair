# Real-time package

`gaussian-hair-groom package capture.json` turns a checked groom into one folder
for an engine. Python callers use `Pipeline.package()` and MCP callers use
`package_groom`. The stage runs on CPU and never changes the groom.

| File | Content |
| --- | --- |
| groom.abc | Alembic curves with groom attributes, for DCC tools and engine importers |
| groom.cgb | Compact binary with quantized strands, simulation rods and bindings |
| cards.glb | Hair cards with a four-channel strand atlas, for distant levels |
| shadow-count.dds, shadow-visibility.dds | 64³ self-shadowing volume |
| package.json | Sizes, hashes and every measured property |

## Separate aligned bends and ends

Inspect the reconstructed strands closely before exporting. A group of
parallel fibers turning back through the same plane can look cut short
from the side, even halfway along its length. If the fit has repeated
returns, comb-like departures or parallel ends, try a separate CPU pass
on a finished rod job with at least 32 stations per strand.

```sh
gaussian-hair-groom polish job/capture.json --out candidate
gaussian-hair-groom package candidate/capture.json
```

Choose a new sibling folder so relative calibration paths keep working.
If using a revised render surface, pass the same `--mesh` to both commands.
The Python entry point is `gaussian_hair_groom.rod_polish.polish(source, output, mesh=path)`.

The solver finds turns along each three-dimensional shaft and gradually
rotates the bend plane among sibling fibers. It varies straight departures
and tapered ends only where nearby strands point in similar directions.
The first edge, root binding, strand IDs, widths and material samples stay
fixed. Length may vary by up to 6.5 percent per strand. If a change causes
contact after the seated edge, the original strand is retained. The whole
candidate must then pass the ordinary full-radius checks on every host.

The new job keeps the original manifest and fitting inputs. The copied
`rods.json` describes the source fit. Existing packages and LODs stay with
the source job. Use matched views to compare the result before promotion,
then rebuild the package to test the new guide motion and decoded curves.

## Check a revised render mesh

If unbound surfaces were sculpted after the groom fit, use the registered
render mesh as an additional collision host. Keep the original mesh and
`capture.json` intact.

```sh
gaussian-hair-groom check job/capture.json --mesh final-surface.npz
gaussian-hair-groom package job/capture.json --mesh final-surface.npz
```

The package command runs both checks itself. The separate check is useful
before committing to the full export. The equivalent Python calls are
`job.check(mesh=path)` and `job.package(mesh=path)`. Pass the path relative
to the working directory and use the same units as the original input.

- The revision must have identical vertex count, triangle order, winding
  and corner IDs, including the body if used for collision. All three
  corners of each occupied root triangle must retain their exact positions.
- Both surfaces are checked at the full strand count and native radii.
  The original growth mask still applies. A changed face cannot acquire
  a seating exemption. No strand is transported or rebound.
- The new `check-mesh.json` records both results alongside the original
  manifest digest, render mesh and groom file hashes, and hashes of both
  collision geometries. The original `check.json` remains intact.
- The render mesh drives the simulation distance field, chord checks,
  guide motion and decoded package verification. The CGB header contains
  `registered_host` and `package.json` contains `host_checkout`. Verify
  the digests against the intended files before loading a package.

## Rods that hang as groomed

A captured hairstyle is already deformed by gravity. Used as a rest shape, it
sags. `rest_shape` solves the opposite problem. It finds the curl each strand
would have without weight, so that gravity bends it into the captured shape.

For a static rod this has an exact solution. The internal force at any point
carries the weight below it. The internal moment follows from the tip upwards.
Dividing by the elastic stiffness gives the difference between the present and
the natural curvature. Stretch is removed in the same sweep. No iteration is
involved, and the residual is numerical noise.

An equilibrium can still be unstable. A long soft hair would rather tip over
than stand on its natural curl. Real hairs hold each other. `settle_wisps`
simulates each rod freely and bonds the fewest fibers that keep it standing,
times a reserve of three so that it returns after a shake.

The simulator in `rod_motion` is a reference, not a game solver. It uses the
compliant position-based form of the same energy. Stretch, bending and twist
are solved together per strand with a direct block tridiagonal factorization,
so stiffness does not depend on the iteration count.

Before the package is promoted it is read back and tested. All rods hang for a
second under gravity and sag is measured. The head then turns 50 degrees in
0.35 s and stops. Every sampled frame is checked against the mesh itself.
`package.json` records `sag_mm`, `head_turn.strands_through_skin` and the
clearance each rod needs.

## Clearance of stored geometry

Downsampling can turn a clear arch into a chord through the head. Widths
follow the same physical arc stations as positions. The encoder rounds
follicles outward and away from excluded triangles. It locally refits
intersecting chords within 1.5 mm, keeping the barycentric binding and the
physical radius. A failed check leaves the working `.partial` directory
for diagnosis.

The `clearance` section of `package.json` records continuous tapered-radius
and centerline tests on the decoded strands and guides in both files
against the collision mesh. Only initial, connected
follicle contact on growth triangles is allowed. The separate
`strand_error_mm.root_chord_dips` estimate samples an interpolated grid,
which can differ from the triangle test near a root.

The turn test checks guide geometry at 16 samples per second. The strand
tests cover the stored neutral groom. To qualify animated follower strands
or a deformed host, check those actual curves and poses in the consumer.

## groom.cgb

The file starts with `CGRM`, a uint32 version, a uint64 header length and a JSON
header. Array offsets are relative to the first multiple of 64 bytes after the
header. Each array starts on a multiple of 64 and is little-endian.
`game_export.read_pack` is a complete reader. Units are mm, g and s with axes
right, down and back.

- `strand_points` are uint16 positions. Multiply by `point_scale`, add `point_low`.
  Stations follow the root-concentrated arc-length schedule in `info["station_fractions"]`
  (denser near the follicle to preserve curved root arches over the part without
  chord-cutting the scalp, uniform along the hanging shaft).
- `strand_radius` is uint8, scaled by `radius_scale`.
- `strand_rods` and `strand_rod_weights` name three rods per strand. Divide
  each byte weight by the row sum (255 in new packages). Add the
  weighted rod displacement, in the moving frame, to the strand.
- `strand_face` and `strand_barycentric` attach the root to the head mesh.
- `eumelanin`, `pheomelanin` and `roughness` hold eight samples along the arc.
- `rod_points` and `rod_frames` give the pose at rest, with quaternions w, x, y, z.
- `rod_radius` gives the physical radius in millimeters at each guide station.
- `rod_rest_length`, `rod_rest_bend`, `rod_stretch_compliance`,
  `rod_bend_compliance` and `rod_mass` define the rod without weight.
- `rod_clearance` is the distance in mm that a moving rod keeps from the skin.

## groom.abc

Curves are linear, in cm with axes right, up and front. Widths are diameters.
`strands` holds every hair and `guides` the simulation rods. Attributes follow
common groom naming: `groom_id`, `groom_group_id`, `groom_root_uv`,
`groom_guide`, `groom_closest_guides` and `groom_guide_weights`. The additional
`groom_rest_curvature` stores two bending components and the twist of the
weightless shape at every vertex, in 1/cm.

The writer implements the public Ogawa container and needs no Alembic library.

## Shadow volume

Hair darkens by how many fibers light has crossed. `shadow_field` traces 48
directions through the fiber density of the finished strands. Each voxel keeps
the mean count and its slope over direction, mean visibility and the mean open
direction. For a light direction d the count is `R + dot(GBA, d)`.
`forward_attenuation` in package.json gives the tint per crossed fiber for the
measured pigment. Use it with any multiple-scattering approximation.

## Cards

Strands inside each packed ribbon are clustered, and every cluster becomes one
strip along its mean path. Nothing is guessed from a photograph. The atlas is
drawn from the very strands a card replaces, so coverage matches.

- Shape texture: opacity, strand direction in two channels, depth across the card.
- Detail texture: position from root to tip, strand ID, ambient visibility, thickness.
