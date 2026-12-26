# Files you get

`gaussian-hair-groom export capture.json --blender blender` writes an `export` folder. Leave out `--blender` if you only need the plain files.

| File | Use it for |
| --- | --- |
| `curves.blend` | Editable hair curves in Blender |
| `groom.abc`, `guides.abc` | Alembic curves for other 3D software |
| `groom.glb` | Lines with their attachments and guides |
| `groom.npz`, `guides.npz` | NumPy arrays for your own code |
| `lines.json` and the `.bin` files | Raw line buffers for a ray tracer that supports line-swept spheres |

For a game engine use `gaussian-hair-groom package`, which adds hair cards, simulation rods and shadows. The [real-time package](REALTIME.md) describes it.

## Line buffers

These are for programs that draw hair as line-swept spheres. `lines.json` describes them. For the strands and again for the guides there are two raw little-endian files.

| File | Contents |
| --- | --- |
| `*-vertices.bin` | `float32` X, Y, Z and radius for each point, in meters with Y up |
| `*-indices.bin` | `uint32` index of the first point of each segment. The segment ends at the next point. |

Texture coordinates, attachments and the link from strand to guide are in `groom.glb`. With `--blender`, the export also reopens `curves.blend` and both Alembic files to check them. Export into a new folder each time.

## From Python

```python
from gaussian_hair.pipeline import Pipeline

job = Pipeline("capture.json", device="cuda")
job.run()
job.check()
job.export(blender="blender")
```

Every stage has a method of the same name.
