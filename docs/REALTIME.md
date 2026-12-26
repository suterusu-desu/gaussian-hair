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

Before the package is written it is read back and tested. All rods hang for a
second under gravity and sag is measured. The head then turns 50 degrees in
0.35 s and stops. Every sampled frame is checked against the mesh itself.
`package.json` records `sag_mm`, `head_turn.strands_through_skin` and the
clearance each rod needs.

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
- `strand_rods` and `strand_rod_weights` name three rods per strand. Add the
  weighted rod displacement, in the moving frame, to the strand.
- `strand_face` and `strand_barycentric` attach the root to the head mesh.
- `eumelanin`, `pheomelanin` and `roughness` hold eight samples along the arc.
- `rod_points` and `rod_frames` give the pose at rest, with quaternions w, x, y, z.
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
