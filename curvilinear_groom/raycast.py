"""Metric first-hit rays."""

import numpy as np
from embreex.mesh_construction import TriangleMesh as TriangleMesh
from embreex.rtcore_scene import EmbreeScene as EmbreeScene


def cast(scene, origin, directions):
    h = scene.run(
        np.ascontiguousarray(origin, dtype="f4"),
        np.ascontiguousarray(directions, dtype="f4"),
        output=1,
    )
    return (
        h["primID"],
        np.column_stack((1 - h["u"] - h["v"], h["u"], h["v"])),
        h["tfar"],
    )
