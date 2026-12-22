"""Pack all renders in calibration order. No split-dependent preprocessing."""

import sys
from pathlib import Path

import cv2
import numpy as np


def pack(folder):
    n = len(np.load(folder / "cameras.npz")["W"])
    rgb = np.stack(
        [cv2.imread(str(folder / f"target-{i:02}.png"))[:, :, ::-1] for i in range(n)]
    )
    alpha = np.stack(
        [cv2.imread(str(folder / f"mask-{i:02}.png"), -1)[:, :, 3] for i in range(n)]
    )
    if (alpha.max((1, 2)) == 0).any():
        raise ValueError("Empty hair pass")
    np.save(folder / "rgb.npy", rgb)
    np.save(folder / "matte.npy", alpha)
    print("Alpha coverage", alpha.mean((1, 2)) / 255)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
