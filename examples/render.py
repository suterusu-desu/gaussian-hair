"""Blender background worker. Render Cycles beauty and occlusion-aware alpha."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json

from curvilinear_groom.hair_blender import add_curves, reviewed_material


def render(folder, mode):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.max_bounces = 5
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 448
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("Porcelain")
    scene.world.color = (0.24, 0.29, 0.34)
    camera = bpy.data.cameras.new("Calibration")
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)
    camera.lens = 1080 * 36 / 448
    camera.clip_start = 0.01
    for i, (pos, watts, size, color) in enumerate(
        [
            ((-0.44, -0.46, 0.50), 12, 0.44, (1, 0.86, 0.74)),
            ((0.48, -0.31, 0.16), 6, 0.40, (0.76, 0.88, 1)),
            ((0.15, 0.44, 0.53), 17, 0.37, (1, 0.93, 0.82)),
        ]
    ):
        lamp = bpy.data.lights.new(str(i), "AREA")
        lamp.energy = watts
        lamp.color = color
        lamp.size = size
        obj = bpy.data.objects.new(str(i), lamp)
        scene.collection.objects.link(obj)
        obj.location = pos
        obj.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    basis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    surf = np.load(folder / "head.npz")
    mesh = bpy.data.meshes.new("Porcelain")
    mesh.from_pydata(
        (surf["vertices"] @ basis.T * 0.001).tolist(), [], surf["triangles"].tolist()
    )
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    model = bpy.data.objects.new("Mannequin", mesh)
    scene.collection.objects.link(model)
    clay = bpy.data.materials.new("Clay")
    clay.diffuse_color = (0.34, 0.41, 0.44, 1)
    clay.roughness = 0.57
    mesh.materials.append(clay)
    mat = np.eye(4)
    mat[:3, :3] = basis * 0.001
    add_curves(
        folder / ("reference.npz" if mode == "target" else "groom.npz"),
        mat,
        reviewed_material(),
    )
    cams = np.load(folder / "cameras.npz")["W"]
    hold = json.loads((folder / "capture.json").read_text())["hold"]
    for label in ["target", "mask"] if mode == "target" else ["result", "result-mask"]:
        mask = label.endswith("mask")
        if mask:
            scene.render.film_transparent = True
            model.is_holdout = True
            scene.cycles.max_bounces = 0
            scene.cycles.use_denoising = False
        scene.cycles.samples = 4 if mask else 12
        for i, w in enumerate(cams):
            if mode != "target" and i not in hold:
                continue
            path = folder / f"{label}-{i:02}.png"
            if path.exists():
                continue
            matrix = np.eye(4)
            matrix[:3, :3] = basis @ w[:3, :3].T @ np.diag([1, -1, -1])
            matrix[:3, 3] = -basis @ w[:3, :3].T @ w[:3, 3] * 0.001
            scene.camera.matrix_world = Matrix(matrix.tolist())
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)


folder, mode = sys.argv[sys.argv.index("--") + 1 :]
render(Path(folder), mode)
