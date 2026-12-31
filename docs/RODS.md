# Optical rods

This is our best final fit. Each guide is treated as a thin elastic rod that resists bending and stretching, hangs under gravity and rests on the head. The rods are drawn over the photographs and bent until the two agree. They then grow into strands, and the pigment of the hair and the light in the room are estimated together, so the hair can be lit differently later.

The name joins both halves. *Optical* is how much light the hair blocks along each line of sight, which tells how deep the hair is. *Rods* keep the answer physically plausible where the photographs say little.

This page has two parts. The first is about running it. [Method and units](#method-and-units) is for readers who want the details.

## Turn it on

You need an NVIDIA graphics card, a CUDA build of PyTorch, the CUDA toolkit (`nvcc`) and a C++ compiler. Install the `rods` extra as well.

```sh
python -m pip install -e ".[fit,rods]"
```

Add `"rods": {}` to `capture.json` and run as usual.

```sh
gaussian-hair-groom run capture.json --device cuda
```

[Prepare a capture](CAPTURE.md) covers the rest of the file. From Python use `Pipeline("capture.json", device="cuda").run()`, and from an [AI assistant](MCP.md) run stage `run`.

To refit an existing result, run stage `rods` instead of `run`. A capture can use `rods` or `direct`, not both. If you supply your own splats, `opacity` must be the peak value of each one.

## Calibrated fiber evidence

For a [whole-head bundle](CAPTURE.md#whole-head-bundles-and-high-resolution-stills),
`head` reads the full field. During `flow`, up to 40 training cameras observe
the projected anisotropic footprints in depth order. The integrated weight
of each pixel is incoming transmittance times opacity. Rays stop at the
host mesh. This distinguishes a long pale splat over a pinna from a real
curl in front of it, even if both centers project onto the hair. Optional
capture fringe estimates need corroboration from the orbit. A connectivity
check removes isolated skin detail while allowing locks to hang below the
growth area. Later stages use `hair-field.npz` with indices back to the
unchanged source cloud. In automatic rod mattes, a dark skin feature away
from the scalp must lie near visible projected fibers. This keeps eyes and
brows out of the target without restricting free wisps or supplied mattes.

Still images contribute to oriented structure and physical root placement.
The ridge detector runs on original pixels, with overlapping tiles. It
checks both sides of each fiber before pooling measurements for the 3D
tangent solve. The orbit protects well-constrained locks from contradictory
close-ups. Visible crown samples compare a candidate part with both banks.

During follicle fitting, the solver projects the growth boundary and part
into each calibrated still. It selects up to four native 512-pixel windows
per close-up and two per whole-head picture. A shifted principal point
keeps the original pixel spacing. Each step adds a window to the orbit
batch. Gradients through the rendered shafts refine density, radius,
departure and follicle position. A pinna exposed in a close-up cannot by
itself erase a curl. Inspect the selected sensor IDs, window origins and
visits in the scalp fit alongside the original photographs. A camera with
no visible growth witnesses contributes no such window.

## Settings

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
   cuticle roughness. Every camera uses the same material and environment. An
   environment of second order cannot show a narrow highlight, so roughness
   stays within 0.035 of a prior typical for human hair.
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

### Reading the light from skin

Pigment and light are ambiguous when only hair is observed. Dark roots can
be explained by dark pigment or by a studio without a top light. Bare skin
on the registered head resolves this. `light_meter` samples the photographs
at visible skin points, takes the median over all cameras that see each
point and divides by a common skin albedo. The median tolerates video that
drifts between frames, and eyes, brows and shine are rejected as outliers. Skin
gives the level and direction of the light, a gray backdrop its hue. The
second-order fit becomes the prior and the starting point of the joint
inversion. `rods.json` records `optics.skin_reading`. With too little skin in
view the neutral prior remains.

## Open part

Measured routes near a part do not know on which side they are rooted. A
quarter to a third of them can start on the wrong side and cross it. For long
hair `part_banks` finds where each route crosses the measured line and moves
its root there, onto the side to which it already falls. A route that follows
the line before it falls has overshot its follicle and is rooted next to the
place where it leaves the line, at the latest near the whorl.

After the image fit, a shaft that drifted back over the line is given a few
millimetres of room. This ends well before the highest point of the crown, so
the hair behind the part closes over the head in one dome. `rods.json` reports
`crown_dip_mm`, the depth of the deepest valley in the outline from the front.
Shafts then slide a little along the part until no wide streak stays bare.

A photograph shows every visible hair starting at the line, so traced roots
pile up there, twenty times denser than hair grows. That looks like a sewn
weft. On a real head only the top layer grows beside the part, and what lies
below it is rooted farther out, under that layer. `layer_roots` goes through
the shafts from the top down. Each one starts at the first place along its own
path where the scalp still has room. Beside the part, hair then leaves the skin
in separate raised locks with gaps between them. The seats alternate along a
narrow, soft zigzag. The first rows at the forehead thin out, and small groups
of baby hairs fan out from the end of the part. Baby hairs take the pigment of
the first centimetres of their neighbors, not that of their tips. Level cameras
hardly see the first two centimetres of a shaft, so the pigment fit leaves them
at a prior that darkens warm hair toward the root. No strand is combed over the
line to hide it. `rods.json` reports `opened`, `layered` and `root_locks`.

The finish below gathers hairs into locks, which can open a hole beside the
part. `cover_bare` measures how much hair lies over the scalp from above and
from four tilted directions. Where the thinnest one shows the skin, it draws
hairs from well covered neighbors across, each one once and by at most 8 mm.
`finish.covered` lists the hairs and the thin area before and after.

Gathering strays and matching the outline can thin the same rows again. At the
end `clear_part` moves shafts off the line where they lie across it, and
`cover_bare` runs once more with `lend`: up to 8.5 % of the hairs, taken from the
densest places, become second hairs of the follicles beside a gap. No neighbor
moves. A hair that covers a thin place itself or forms the outline of the crown is
not lent, so no new gap or notch opens. Hairs on the part line get no second hair and none moves onto the line, so
the part stays open. Lifting locks can thin a place out once more, so long hair
ends with two short passes that lend up to 3 % each. `finish.cleared`,
`finish.lent` and `finish.closed` report all three.

## Finishing the fibers that are seen

The coupled rods are guides about 3 mm apart. Fibers copied around a guide at a
fraction of a millimetre look like combed wire, however well the guides
fit. `fiber_finish` therefore renders all finished fibers and fits how they
differ from their guide. Two things are learned.

The first is a path correction for every lock. Guides that run together form
locks of varied size, never across the part. A lock may bend its path by up to
15 mm with nine smooth control points, and does not move at its root. The
gradient comes from strand directions and the outline in the pictures.

The second is a set of gains, smooth over the scalp and along the strand, for
eight frozen displacement patterns:

| Pattern | Effect |
| --- | --- |
| `blend` | Fill between neighboring guides on the same side of the part |
| `width` | Open or close the bundle around a guide |
| `swing` | Restore the waves of the guides that averaging has flattened |
| `gather` | Draw the fibers toward the middle of their lock |
| `curl` | Give each lock a loose spiral, wider toward the tip, at the wavelength seen in the pictures |
| `wave` | Let single fibers leave their lock, most of them hardly at all |
| `lift` | Raise a few fibers away from the head |
| `hook` | Curl small locks away from the head where the photographs show it |

The field cannot displace single hairs or paint a view.

Guides follow the surface of the hair, so no gain can produce the curls that
stand off the outline. `loose_locks` proposes 44 outward hooks for every group
of about seven guides, sized by the waves of that hair. Half of them also trim
the lock by up to about half a wave, since a curl often ends in a shorter layer
above the fitted tips. A hook is kept when it covers hair that the pictures
show against the backdrop and the render still misses. A hook that crosses
plain backdrop in other views is dropped, as in carving a visual hull. So is
one that would lie across the photographed strands where other views see it in
front of the hair. A hooked lock closes toward its tip and the other patterns
fade along it, or they would undo the hook and fray it. At most 40 % of these
small locks may hook. Fewer than 24 views cannot decide this and give no hooks.
`rods.json` reports `hooked_locks`.

Overlap is compared directly inside the outline. Outside it, single loose hairs
never match pixel by pixel, so only their local amount counts. The solid
outline of each picture itself, head included, is the start of that zone, so a
wider head of hair does not pass for loose hair. Amounts are pooled over about
two centimetres and compared as ratios. Compared more finely, a bare outline
would score better than the right number of curls beside their place. The
opacity of loose hair is read from linear light: a pixel half covered by dark
hair loses half its light, but only about a quarter of its display value.

The frames of a generated or handheld video disagree about the outline by
several pixels, and the settled guides already balance that. The finish may
loosen the hair, but solid hair must stay within the photographed outline of
every training view plus 90 % of the excess that the guides had there. Only the
paths of whole locks answer for this, so the amount of loose hair stays free.
Averaged over about 12 px along the outline, curls that cross it either way
cancel out, and hair of less than 20 % coverage does not count.

Fine texture is compared through statistics, since no photograph shows where a
single fiber lies. Local means over 12 px compare contrast in five bands,
direction variety and the 2–22 mm halo. The direction of single locks is
compared over 4 px where the photograph shows one clearly. Highlights can
imitate a direction, so the mean direction of the visible hairs themselves is
compared as well, with the evidence that placed the guides. Video is softer
than a render. Its blur is measured on hard edges that are not hair and applied
to the render first.

Afterwards the shape is applied under the usual checks. A turn that would be
too sharp is spread over its neighbors, and only what remains fades around that
station. `applied.reached` is the share of the fitted motion that survives.
Motion toward the skin is turned aside. A fiber that still fails takes a
shorter step, or none.

`rods.finish` accepts `steps`, `resolution` (scalp sites, default 12), `knots`
(along the strand, default 7), `weights` (seven loss weights), `hold` (against
a wider outline), `lr`, `lock_lr`, `random_seed` and `bias`. The state is saved
in `rods/finish.npz`.

The rasterizer has no true shadows between single fibers. With `--blender`,
`render_residual` path traces 12 training cameras under the fitted light before
the fit. It compares the same statistics in both renderers and corrects the
contrast of the rasterizer by band. The same pictures are compared with the
photographs. Their color difference gives one root-to-tip correction for both
pigments, five knots each, solved robustly so single drifting frames count
little. A free exposure takes the common error, so brightness is not mistaken
for pigment. `rods.json` records everything under `finish.path_tracer`. Without
Blender the fit runs uncorrected.

## Locks from single photographs

The direction field averages many views over about 2 mm. Curls and waves differ
from lock to lock, and their average is a smooth cap or a set of parallel cords.
Each photograph still shows them. `photo_locks` therefore

1. traces the clearest strands of 36 photographs as streamlines, lifts them onto
   the visible fitted hair and directs them from root to tip,
2. keeps the best ones until they cover the head without repeating each other,
3. divides the hairs into locks of about 36 (90 in long hair) that run side by
   side, and leads one hair of each lock along the traces it meets,
4. gathers the others around it. The lock narrows to a tapered tip. 28 % stay on
   their fitted course 2 mm lower, so a gap between locks shows hair and no skin.

Long hair turns on a larger radius and gathers over 60 mm. Its first 45 mm keep
their fitted course, so the part and the crown stay as they are. `rods.WAVES`
holds these settings. `finish.locks` counts traces, locks and moved hairs.

The fitted outline already matches the photographs. `Envelope` measures it around
the head and down its sides. A long lock that swings more than 2 mm beyond it
moves inward as a whole at that station (`contain`). Slim locks also thin the edge
out, so `restore_outline` then brings the hair near the surface back to where the
outline was. Hair beside the part stays out of both steps, or a notch would open in
the crown. `finish.locks.outline_mm` holds the mean error before and after.

A lock that would leave the hair in the photographs returns to its fitted course.

In long hair the geometry now holds waves that the fitted roughness stood in for.
`lobe_without` takes the median angle between fitted hair and traces out of the
lobe, down to 0.3. Shorter curly hair keeps its fitted roughness. Hairs that run
parallel with one and the same roughness reflect like a plastic ribbon, so

- `stray` lets every hair leave the course of its lock by about 0.15 mm, in two
  smooth waves of its own, and neighbors cross at a few degrees,
- `sheen` in `optics.npz` varies the roughness from hair to hair by up to 19 %.
  The value depends only on the root, so every level of detail repeats it.

## Whole locks fitted to all views

A trace shows one side of a lock and guesses its depth. `lock_fit` therefore moves
the locks of curly hair once more, with all training views at once. Each lock is a
bundle with ten control points for its course and ten for its width. Its hairs keep
their places in it, and the first millimetres stay on the head. The differentiable
renderer draws the groom and Adam lowers five errors:

| Term | Compares |
|---|---|
| `strands` | mean direction of the visible hairs, with the evidence that placed the guides |
| `pattern` | lit ridges and dark gaps from 0.6 to 3 mm, without shading |
| `direction` | direction of single locks, where the photograph shows one clearly |
| `contrast` | local contrast in five bands |
| `outline` | hair before backdrop and skin, at 0.4 and 1.6 mm |

`pattern` divides out local contrast, since the light of the photographs is only
known roughly. Hidden locks have almost no gradient, so the step size is damped
for them and they rest. The result passes the same checks for contacts and bends as
every other motion.

`rods` runs 100 steps, lifts curls into places that lack hair (next section, three
rounds) and fits again for 220 steps. A new curl starts from a guess, and the second
fit puts it where the photographs show one. Small jobs run a share of these steps.

## Errors located in space

An error image tells where a render is wrong but not how deep. Errors seen from
all sides meet in one place, as in tomography. `error_volume` fits ellipsoids to
the error images of the training views, after EViL (see the references of the
README). A ray collects their exact line integrals, weighted by how close each one
lies to the surface that the ray sees. The tile renderer supplies that surface:
expected depth, variance and the light that passes. It also returns, for every
fiber, its largest visible share in any pixel and the error it is responsible for.

`error_guide` applies this to hair with some differences from the paper:

- Pictures are compared at about 1 px/mm. Single hairs of a video never match.
- Depth is tolerated within 3 mm, not within 2 % of the distance.
- Rays end on skin. Nothing behind it can explain an error.
- A second volume holds only hair that the photographs show before the backdrop
  and the groom lacks.

`sculpt` alternates between measuring and moving, three times for curly and twice
for long hair. Every lock proposes 60 random curls for its end. The best one wins,
takes up the missing hair that it fills, and moves as a whole bundle.

Missing hair alone is a poor guide. Many views show the backdrop behind the same
place, and locks that only chase it cover more backdrop than gaps. `Balance`
therefore holds, for every place around the head, how much hair there would lower
or raise the error of all views together. A lock moves only if that sum is
positive, and the largest one is the best curl.

After that, 3 % of the fibers, those that no picture shows, move to the follicles
of fibers with large errors. The count stays the same, and the limits for bends
and contacts hold for every move. `finish.sculpted` lists both losses, the missing
area in mm² and the moved hairs of every turn. A turn takes about a minute on a
desktop GPU and at most 220 of the views.

The volume finds the places. What stands there is a sample of plausible curls and
not a reconstruction of each lock.

## Loose hair around the outline

A matte turns thin hair in front of a bright backdrop into nothing. A fit to it
combs the outline flat, and an outline score counts every real wisp as an
error. The photographs still show these hairs, as pixels a little darker than
the backdrop beside them. `airy_layer` runs last and is judged by that
darkening alone. It replaces a few dense hairs, so the count stays the same:

- **Crescents**: 6 to 15 hairs of one lock leave the surface together, curl
  away in an open arc, broad at first, and close into a point. Up to 60 for long
  hair. The outline of curly hair comes from whole locks, see above.
- **Flyaways**: 2,600 to 3,600 single hairs for long and 400 to 700 for curly
  hair, of 16 to 22 µm radius, rise 6 to 21 mm off the surface in one long, even
  arc.
- **Sweeps**: 6 to 14 hairs of a lock that frames the face, only for combed long
  hair. Most hang a little below their lock across cheek and ear and return to
  it in a wide arc. The others do not turn down behind the ear with it but run
  on, fall and close into a point.

A few hundred hairs draw the outline of combed hair. Where a loose hair belongs
to one of their locks, `lend` turns a hidden hair rooted next to it into the
loose one instead (`airy.lent`), and the outline keeps its density.

Several candidates are tried for each place. Their shadows in 48 training views
are compared with the darkness that is still missing, in rounds. The comparison
is relative, because the few hairs far out are as visible as the many close to
the outline, and local over a few millimetres, because a loose hair is never in
the same place in two frames of a turntable. Sweeps are also compared with thin
dark lines on bare skin near the hair, without the edges of the face. There,
hair behind the head does not count as seen. Crescents may bend by up to 25° per
station. The dense hair keeps its own limits.

`groom.npz` marks them in `airy`: 0 dense, 1 crescent, 2 flyaway, 3 sweep. Outline
and width checks should use the dense hair. `rods/airy.npz` stores the replaced
hairs, so every detail level gets the same ones.

## No hair on bare skin

The short fringe at the hairline, wisps and loose hairs are drawn at random and
not measured. Some would lie on a forehead or a temple that the photographs show
to be bare. `clear_skin` looks along the line of sight from 48 training views
through each place of a hair. If the line ends on plain skin, no hair is there.
Skin with narrow dark lines on it does not count as plain. A place is empty if at
least three views say so and they outnumber those that see hair by three to two.

The fringe draws three times as many arcs as it needs and keeps those that touch
no empty place. After all finishing steps, a hair that still runs into one ends
just before it (`finish.cleared_skin`), and so do loose hairs
(`airy.cleared_skin`). A hair whose root lies in such a place is not drawn, and
its nearest neighbor is drawn once more. `polish` keeps the original of each hair
that it would move onto bare skin.

## Combed hair beside the face

Four steps in `face_frame` settle the dense long hair before the loose hair is
added. Each one moves finished hairs smoothly and keeps their limits.

`hug_ears` lays the locks in front of the ear onto it. The views see little of
the space below a lock that passes the ear, so a fit leaves the lock there as a
ledge over a hollow. The ear is found as the part of the skin that stands out
sideways by itself. Half the distance between the skin and the locks in front of
it is taken away, which keeps their order. A hair that forms the outline from the
front stays as a whole. `finish.hugged` counts the moved hairs.

`stagger_turns` loosens the hair where it drops behind the ear. Fitted locks tend
to turn there along one line, like the edge of a board. Two thirds of them now
turn up to about 15 mm earlier, and light gets through the outer turn. Hair that
forms the outline from the front stays. `finish.staggered` counts the moved hairs.

`gather_strays` gives a dense hair that hangs away from all others the path of a
neighbor (`finish.gathered`). Loose hair comes from the photographs only.

Finishing also moves the outline over the head by a few millimetres either way.
`match_outline` compares it with the photographs along the outline of every front
view and brings the outer hair back by at most 6 mm, in broad changes first and
finer ones after. How dark hair looks at its edge depends on the light, so that
is read from the photograph as well. Hair beside the part stays where it is, so
the crown gets no notch. Frames of a turntable can disagree by millimetres, so
views from behind do not count.
`finish.matched` gives the moved hairs and the mean distance before and after.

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
  budget run `gaussian-hair-groom lod capture.json --budgets 7500 24000`,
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

## Scores that follow the eye

Overlap and direction error do not notice hair that looks like wire or a
helmet. `eye_scores` measures what gives it away. `contrast` is local
log-luminance energy in four bands, `variety` is the local spread of strand
directions, `halo` is the soft area 2–22 mm outside the opaque shape and
`profile` is the gap and roughness of the outline in side views. The
distance is the mean log ratio to the photograph, zero being identical.

```sh
gaussian-hair-groom plates capture.json --blender blender
gaussian-hair-groom score capture.json
gaussian-hair-groom benchmark capture.json --truth known.npz --output ../known --blender blender --device cuda
```

`score` compares plates named by camera with the held-out photographs. Light
and skin color affect the result, so compare grooms under the same light.

`benchmark` answers a question no photograph can. It path traces a known
groom from the calibrated cameras, rebuilds it from those images alone and
compares strands in space. Precision, recall and their harmonic mean count
points within 2 mm and 20°, 3 mm and 30°, and 4 mm and 40°. Use a truth from
another tool, otherwise the benchmark only shows that a method agrees with
itself.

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
`airy` is a small integer label: 0 dense, 1 crescent, 2 flyaway, 3 sweep.
Inspect the reflective anchors, training visits and packing residuals in
`rods.json`, and the continuous segment tests in `check.json`.

The measured route archive supplies topology and color anchors. The
optimizer cannot recover an entirely absent curtain from an empty seed.
The packing step approximates a fiber continuum. Final checks cover
fiber against host, including a supplied body, and do not certify
pairwise fiber separation. Numerical tests use sampled segments.
Inspect lit renders for longer-radius ridges or isolated curls even
when every single bend passes.
