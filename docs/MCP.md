# Use it from an AI assistant

The package includes a local server for the [Model Context Protocol](https://modelcontextprotocol.io), so an assistant can inspect a capture, run the stages and export the result. It runs on your machine and only touches the folder you give it.

```sh
python -m pip install -e ".[fit,mcp]"
gaussian-hair-groom-mcp --root ./jobs
```

In your assistant's settings, add a stdio server with that executable and the full path of the jobs folder. Add `--device cuda` to let it use the graphics card.

## Set up a job

Give each job its own writable folder, such as `jobs/demo`, with `capture.json` and its files side by side. File names must be plain names without folders. The server refuses links, special files, external GLB resources and OBJ material references. Keep other programs out of the folder while the server runs, because a job may overwrite its own results.

## Tools

Every tool takes the job's name, for example `{"job": "demo"}`.

| Tool | What it does |
| --- | --- |
| `inspect_capture` | Reads the capture and reports what it contains. Start here. |
| `check_head` | Compares the head mesh with bare skin in the capture |
| `run_stage` | Runs one stage. `{"job": "demo", "stage": "run"}` makes a finished, checked groom. |
| `auto_seed` | Finds the scalp boundary, the part and the first guides. The same as stage `fit`. |
| `check_clearance` | Checks the finished hair against the head |
| `export_groom` | Writes the hair and its line buffers |
| `render_plates` | Draws where the hair covers the picture, beside the held-back photographs. This is a quick check, not a finished render. |
| `score_plates` | Compares a folder of your own renders with the held-back photographs |
| `package_groom` | Writes the [real-time package](REALTIME.md) |

`run_stage` accepts `run`, `gaussians`, `head`, `flow`, `volume`, `fit`, `optimize`, `groom`, `finish`, `direct`, `rods`, `lod`, `drape`, `motion` and `package`. After a rod fit, stage `lod` takes a list of strand counts as `budgets`.

Use the command line for anything that starts Blender or applies a [recipe of hand edits](REFINING.md).
