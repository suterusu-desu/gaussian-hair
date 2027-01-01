# Prepare a capture

A job is a folder with a `capture.json` file and the pictures, cameras and head mesh it names. Every path is relative to that file. Use a separate folder for each experiment.

This is a complete example.

```json
{
  "mesh": "head.npz",
  "scene_npz": "cameras.npz",
  "training_frames": "rgb.npy",
  "mattes": "matte.npy",
  "matte_mode": "supplied",
  "train": [0, 1, 2, 3, 4, 5],
  "hold": [6, 7],
  "splats": "splats.npz",
  "rods": {}
}
```

## The pieces

| Key | What it holds |
| --- | --- |
| `training_frames` | All pictures as one NumPy array, `uint8` RGB, shaped (pictures, height, width, 3). Remove lens distortion first. |
| `scene_npz` | One camera per picture. `W` maps world points to the camera, shaped (N, 3, 4) or (N, 4, 4). `K` maps the camera to pixels, shaped (N, 3, 3). |
| `mattes`, `matte_mode` | Where the hair is. With `supplied`, `mattes` names an array (N, height, width) of hair coverage. See [mattes](#mattes) for the other modes. |
| `mesh` | The head the hair grows from. See [the head mesh](#the-head-mesh). |
| `train`, `hold` | Which pictures to learn from and which to keep for checking. Both lists need entries and must not overlap. Never put two copies of a picture on opposite sides. |
| `splats` | Optional. An existing Gaussian field of the hair. See [splats](#splats). Without it the first stage fits one. |
| `rods` | Optional. `{}` turns on [optical rods](RODS.md), our best final fit. It needs an NVIDIA graphics card. |

Already have a bundle from [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) (or `gaussian-head-actor export-bundle`)? Generate a ready-to-run job directory from the CLI:

```sh
gaussian-hair-groom from-bundle bundle --mesh head.npz --out job --frames rgb.npy --mattes matte.npy --matte-mode supplied --rods
```

If the bundle already includes saved `frames/` (or `mattes/`), omit `--frames` / `--mattes` and `from-bundle` packs them automatically. The same helper is available in Python as `gaussian_hair.bundle.manifest_from_bundle`.

## Whole-head bundles and high-resolution stills

For dark hair against a plain bright background, you can run a whole-head capture with

```sh
gaussian-hair-groom from-bundle bundle --mesh head.npz --frames rgb.npy --out job --matte-mode dark --balance-views --rods
gaussian-hair-groom run job/capture.json --device cuda
gaussian-hair-groom package job/capture.json
```

Use `--matte-mode supplied` for hair coverage mattes. A whole-person foreground matte includes skin, so use `dark` or prepare hair-specific masks when that is all the bundle contains. The bundle and cameras must use millimeters.

For an unmodified measured-rod recipe with automatic dark separation, set
`"recover_dark_strands": true` in the new manifest before running flow to
test thin locks over skin. This is opt-in. The detector needs a dark valley,
independent camera directions, a connection to an existing lock and space
outside the host. A brow or a single dark edge is insufficient. Inspect
`flow.json` for `separation.dark_ridge_added` and `hair-field.npz` for
the `dark_ridge` mask. Use `flow.npz`'s `index` to select measured rows
and `raw_index` in the field to return to the input splats.

Volume and automatic guide seeding still use the original evidence.
The rod seed appends seated, clearance-tested guides. In the measured
route shortcut, each accepted guide can replace a redundant sibling
within the same total trial budget. Each old family retains at least
one route. For short styles the selection happens before insertion,
so changing a parent cannot shuffle the rod allocation. Replacements
must clear the host at both route and rod resolution. In `routes.npz`,
`ridge_rods` lists the selected route IDs and `ridge_replaced` marks
the replaced rows of `rods/rest.npz`. Both are absent when no short-style
replacement was accepted. Long styles use the original curtain allocation.
For recipes with custom post-growth edits the full groom
stage still applies. The optical fit can restore visible dark lines where
recovered evidence projects over the head. Candidate paths still need
the final optical solve, motion checks and image review.

With `--rods`, the converter sets `separate_hair` and links the calibrated hair exposures from the bundle's optional `stills` array as `hair_stills`. The conversion leaves the pixels at full resolution. An entry like this describes a single crop with an independent camera.

```json
{
  "id": "sideburn",
  "image": "stills/sideburn.png",
  "resolution": [4096, 4096],
  "W": [[1,0,0,0],[0,1,0,0],[0,0,1,620],[0,0,0,1]],
  "K": [[9200,0,2048],[0,9200,2048],[0,0,1]],
  "tags": ["macro", "sideburn-left"],
  "weight": 0.7
}
```

Supply measured cameras in the bundle world frame. Each `W` is a rigid world-to-camera transform, `K` is in undistorted original pixels and resolution is width then height. Paths in the bundle are absolute or relative to its root. A still can have a single-channel foreground `matte`, with 255 inside. Add `hair-matte` to the tags only if that matte is specific to hair.

- Tag full-head hair exposures `haired`. Add `top` for an elevated view revealing the part.
- Tag close-ups `macro` and one of `hairline`, `part`, `parting`, `nape`, `ear-left`, `ear-right`, `sideburn`, `sideburn-left` or `sideburn-right`. The camera determines which side is visible.
- `clean`, `hold`, `heldout`, `holdout`, `val`, `test`, `validation` and `evaluation` are excluded. Keep orientation-only references and unregistered pictures outside the array. Each exposure must have a distinct image path, separate from orbit frames.
- `weight` defaults to 1. Reduce it when the subject has changed the arrangement of a lock or exposed more of the nape. Omit a sensor whose geometry does not line up.

The [rod fit](RODS.md#calibrated-fiber-evidence) uses these exposures separately from the orbit split. After fitting, `groom.npz` contains the complete strand geometry. The [real-time package](REALTIME.md) is in `job/package`.

## Multiple orbits and elevations

Opt in when converting a calibrated bundle to give a short tilted pass a say in the fit, even when a level pass has many more frames.

```sh
gaussian-hair-groom from-bundle bundle --mesh head.npz --out job --frames rgb.npy --rods --balance-views --crossing 0.10 --elevation-weight 0.15
gaussian-hair-groom views job/capture.json --view-count 24 --out views.json
```

The Python equivalent is `manifest_from_bundle(..., balance_views=True, crossing=0.10, elevation_weight=0.15)`. Setting either weight enables the schedule. With `--balance-views` alone, the converter uses the bundle's settings and defaults missing weights to zero. Explicit zero overrides the recorded value. Without any of these options, jobs keep their previous index-based selection and uniform photometric weights.

The balance option requires a version of `gaussian-capture` that exports `angular_weights` during conversion. The converter records the per-camera path labels and world vertical in `scene.npz`, and the positive training probabilities and calibration identity under `view_sampling` in `capture.json`. Reading the schedule and running `views` only require NumPy. Recreate the job if you change its training split, path labels, camera extrinsics or world vertical.

- Each path starts with equal mass. Similar directions within a path share evidence so a pause does not dominate a pass. The input metadata can use sparse integer path IDs or string labels. A bundle with no labels is one path.
- `--elevation-weight` between 0 and 1 shifts mass toward sparse elevation bands. `--crossing` from 0 up to, but excluding, 1 shifts mass toward directions where different paths overlap. Disjoint paths receive no crossing bonus. A near-vertical traverse may receive a substantial share even with few frames. Inspect the report before increasing either weight.
- The selector starts with a measured representative of every path. For smaller budgets it keeps the highest-mass paths. It adds poorly represented directions and recenters each group on a real training camera. No interpolation fills unseen directions. A representative inherits the probability of nearby training rows on the same path. If an entire path is omitted, the remaining paths are normalized again.
- The report lists original camera rows, elevations, path counts and probability shares. `nearest_view_deg` describes the angular distance from each training optical axis to its nearest selected axis across all paths. This is a coverage diagnostic. It does not measure hair visibility or image quality. The report reads no photographs and requires a new filename if written to disk.
- The direct, strand and rod solvers use mean-one `camera_share` factors on image losses, including rod hierarchy, pigment, finishing and follicle fitting. Camera batches still contain distinct views. Elasticity, smoothness and contact keep their original units. Direction triangulation uses the angular camera subset and suppresses nearly coincident rays across paths. It gives a single image tangent one geometric constraint even when that photograph represents several training rows. Manual `flow_views` still takes precedence.

Reserved cameras never contribute to selection or probabilities. A training-only fit can still inherit information present in an upstream splat field. Keep evaluation views out of that field when independent validation matters.

## Units and axes

Everything is in millimeters. X points right, Y points down and Z points back, so a camera in front of the face looks along +Z. Pixel centers sit at half-integers, which puts the center of the first pixel at (0.5, 0.5).

## The head mesh

The library rebuilds hair, not heads. Bring any head that already lines up with the pictures, as `.glb`, `.obj` or `.npz`. A scan, a fitted face model or a hand-made mesh all work. Nothing depends on a particular topology.

The mesh must

- share the position and scale of the cameras, in the neutral pose of the photographs. If it is in meters, set `mm_per_unit` to 1000.
- be the skin itself, without hair volume, and with its faces pointing outward.
- mark where hair grows with `scalp` (per vertex) or `scalp_faces`, and mark ears, face and neck with `exclude` or `exclude_faces`. You need one of each. Where they disagree, `exclude` wins. Put the masks in the `.npz` or name a separate file as `masks`.
- include whatever the hair rests on. If the photographs show only a head, a separate `body` can carry the shoulders. It must start with the same triangles.

**Check the fit before anything else.** Roots sit on this mesh and every contact is measured against it, so a head that is 3 mm off visibly moves the hairline. The program cannot tell a wrong head from unusual hair.

If you have splats of the whole head, name them as `splats` and run

```sh
gaussian-hair-groom head capture.json
```

This compares the mesh with bare skin in the splats, around the face and ears. It warns when they are typically more than 2 mm apart and suggests the shift that would help most. Results go to `head-check.json`. The same check runs at the start of every job.

If your splats contain only hair, or you let the program fit them, there is no skin to compare and the report says that nothing was checked. Name a second archive with skin points `x` as `skin`, or lay the mesh over a few photographs and look.

`triangle_uvs` and `triangle_udim_tiles` are optional and give each root a texture coordinate. An optional per-vertex `ears` array in the mesh or mask file marks the pinnae for depth-tested hair separation.

For an upright head with no authored growth mask, a `from-bundle --rods` job can derive one with `config.scalp_masks(mesh)`. Give the mesh a string array `group_names` with `skin_exterior` and `ears`, and a numeric `groups` array of shape (groups, vertices) with weights in [0, 1]. Mark both ears. Their spacing sets the scale for a growth envelope over the forehead, temples, crown and nape. Inspect the envelope on the mesh and use explicit masks if the hairline falls outside it. Authored growth masks take precedence.

## Mattes

Supplied mattes work best, above all where hair and skin have similar colors. For a plain background there are two shortcuts. Set `matte_mode` to `chroma` and list the hair's RGB colors in `palette`, with an optional `background` color and `tolerance`. Or set it to `dark` for dark hair, which takes the background from the top left corner of each picture.

## Splats

An archive with `x` (N, 3), `cov` (N, 3, 3) in square millimeters, `opacity` (N) between 0 and 1, and `train`, the pictures it was fitted to. Optional `rgb` (N, 3) gives the hair its color. `train` must list every picture that was used, so that the pictures kept for checking stay independent.

## Optional guidance

The default needs no annotations. These help with a difficult hairstyle.

- **Bounds.** `bounds` places the hairline and the part. `height_by_z` and `part_x_by_z` are lists of points with increasing Z, and `width` is the width of the part in millimeters. The defaults come from the mesh.
- **Strokes.** `strokes` maps a picture number to lines you have drawn over the hair, each as `[width_mm, u0, v0, u1, v1, ...]` from root to tip. Draw the same lock in pictures that overlap. A stroke needs at least three points that fall on hair in the volume. Use training pictures only.
- **Long hair.** `style.support_depth_mm` sets how far from the scalp to look for hair, from 2 to 250 mm. `style.drape_fraction` sets how much of the remaining hair follows the hanging locks, from 0 to 0.9. Both have defaults based on the head and the hair. Supply shoulders if the hair touches them.
- **Conflicting outlines.** `hair_wisps.supported_routes` checks your edits against training pictures you choose and undoes those that the pictures contradict. Look at the opposite side afterwards.
- **Cost.** `steps`, `size`, `bundles`, `copies`, `sections`, `curls` and `wisps` trade time for detail. `kernel` is `beta` or `gaussian`.
- **Side silhouette.** `profile` takes `axis_limits_mm`, `center_mm`, `nape_mm` and `crown_mm`. See `compact` in [`hair_profile.py`](../gaussian_hair/hair_profile.py).

`style` accepts every field of `GroomConfig` in [`config.py`](../gaussian_hair/config.py). [Shape the result by hand](REFINING.md) describes the useful ones.
