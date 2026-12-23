"""Build reproducible visual controls and measure the final Cycles alpha."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def plate(path, title, columns, rows, side=448):
    w = side * len(columns)
    out = Image.new("RGB", (w + 32, 96 + len(rows) * (side + 6)), "#121c23")
    pen = ImageDraw.Draw(out)
    pen.text((16, 14), title, fill="white", font=ImageFont.load_default(24))
    for i, text in enumerate(columns):
        pen.text(
            (16 + i * side, 54), text, fill="#8fdccd", font=ImageFont.load_default(18)
        )
    for y, row in enumerate(rows):
        for x, im in enumerate(row):
            out.paste(
                im.resize((side - 4, side - 4), Image.Resampling.LANCZOS),
                (16 + x * side, 84 + y * (side + 6)),
            )
    out.save(path)


def compare(folder):
    def get(kind, i):
        im = Image.open(folder / f"{kind}-{i:02}.png")
        return im.getchannel("A") if "mask" in kind else im.convert("RGB")

    rows = []
    scores = {}
    crops = []
    for i in json.loads((folder / "capture.json").read_text())["hold"]:
        a, b = get("target", i), get("result", i)
        rows.append([a, get("fitted", i), b])
        mask, pred = [
            np.asarray(get(kind, i), float) / 255 for kind in ("mask", "result-mask")
        ]
        ma, mb = [np.asarray(im, float) / 255 for im in (a, b)]
        scores[i] = {
            "soft_iou": np.minimum(mask, pred).sum() / np.maximum(mask, pred).sum(),
            "mask_l1": np.abs(mask - pred).sum() / mask.sum(),
            "rgb_l1": (np.abs(ma - mb).mean(2) * mask).sum() / mask.sum(),
        }
    plate(
        folder / "comparison.png",
        "Copper bob    /    Unseen cameras    /    Cycles",
        ["Target", "Fitted curves over target", "Reconstructed fibers"],
        rows,
    )
    for box in [
        (0, (108, 60, 332, 284)),
        (3, (112, 63, 336, 287)),
        (1, (82, 128, 306, 352)),
        (2, (105, 168, 329, 392)),
    ]:
        index, region = box
        crops.append([im.crop(region) for im in rows[index][::2]])
    plate(
        folder / "details.png",
        "Hairline    /    Part    /    Ear region    /    Rear tips",
        ["Target", "Reconstructed fibers"],
        crops,
        350,
    )
    (folder / "render-metrics.json").write_text(json.dumps(scores, indent=2))
    print(scores)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
