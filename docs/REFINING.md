# Shape the result by hand

The default groom comes from the photographs alone. This page is for pushing it further: tighter locks, a cleaner part, a different color at the root, or a few locks redrawn from your own annotations.

Work on a copy of the job folder if its inputs change. Look at the result from both sides after every edit.

## Style

These go in the `style` object of `capture.json`. Fractions run from 0 to 1.

| Setting | Effect |
| --- | --- |
| `cohesion` | Higher values hold hairs together in locks and reduce random scatter |
| `flow_strength` | How much the direction of nearby splats bends the hair |
| `tip_taper` | How much each lock narrows toward its end |
| `split_probability`, `split_start` | How many tips fray, and how far along the hair that begins |
| `part_fraction` | Adds full-length hair close to the part, up to 0.5. Combine with a narrower part. |
| `root_color`, `color` | Root and shaft color, as linear RGB |
| `root_fade` | How far the root color reaches |
| `pigment_variation` | How much color varies from hair to hair |

In Blender, use `configure_cycles` and `reviewed_material(gradient=True)` from [`hair_blender.py`](../gaussian_hair/hair_blender.py). `shade_scalp` with a feathered `scalp_mask` tints the skin beneath, on scalp triangles only. `scalp_fade` softens the hairline into the skin.

## Neck, shoulders and part

These go in the `profile` object, except the first.

- **A neck that the picture cuts off.** The top-level `bust_cut_mm` is a height and a depth. In views from the front, hair below that height and behind that depth counts as unseen. Side and rear views still use it.
- **Shoulders.** `shoulder_y_mm` is the height where hanging hair can meet the bust, and `shoulder_margin_mm` is the gap to keep. Each lock goes to whichever side needs less movement. `forward_locks` sends chosen locks to the front early, as triples of smallest X, largest X and largest Z.
- **Hair that stands too high at the part.** `part_envelope_mm` is a list of depth and height pairs that caps it, and `part_band_mm` is how far to the sides the cap fades out. These need the side silhouette settings from [the capture guide](CAPTURE.md#optional-guidance).

None of these add collision. The finished hair is still checked against the full mesh.

## Edit individual locks

Write a recipe as a separate JSON file and apply it after the groom is finished. The default stays in place and the edited version goes to `refined/`.

```sh
gaussian-hair-groom refine capture.json --recipe locks.json
gaussian-hair-groom check capture.json --refined
gaussian-hair-groom export capture.json --refined --blender blender
gaussian-hair-groom motion capture.json --refined
```

You can also put the same settings in a `refine` object in `capture.json`, which applies them during `finish`.

| Setting | What it is |
| --- | --- |
| `views` | Training pictures that judge the edit, twelve spread around the head by default. Choose some from each side of every edited lock. |
| `stereo` | Locks to trace from your strokes, each as `[picture, stroke, [partner pictures], hairs, width_mm]`. A trace that does not match across pictures is rejected. |
| `arcs` | Locks to rebuild from a fitted guide, each as `[guide, start, end, hairs, width_mm]`. An end of 1 replaces the tip. An earlier end blends back into the lock. Cover at least three points of the guide. |
| `underlayer` | Fills thin areas along measured paths, with `guides`, `count` and `width_mm` |
| `forward_wave` | Moves locks over the shoulder. `region_mm`, `anchor_mm` and `min_length_mm` choose them, and `guides`, `blend_mm`, `shoulder_mm`, `margin_mm` and optional `spread_mm` shape them. |
| `dress_part` | Tidies the part, described below |

Strokes and guides count from zero.

**Tidying the part.** `dress_part` lowers hairs that cross too high and tapers the front edge. `depth_range_mm` sets where it acts, `width_mm` how far to the sides, `lift_mm` the target height above the scalp, `feather_mm` the transition and `opening_mm` half the width of the front fan. Optional `seam_mm` removes hairs that cross higher than this gap, and with it `fringe_limit_mm` removes strays beyond the hairline. If no change passes the checks, the hair keeps its shape.

## What an edit has to pass

Every edited hair must clear the skin and avoid sharp turns. A whole lock is then accepted only if it covers more photographed hair, without covering more background, summed over your chosen pictures. `refined/screen.json` shows the change in each picture and `refined/check.json` holds the clearance result.

`forward_wave` and `dress_part` run after that comparison, so judge them by eye.
