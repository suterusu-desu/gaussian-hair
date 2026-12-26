"""Blender worker of the known-hair test. Renders pictures and hair mattes."""

import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaussian_hair_groom.hair_blender import (
    add_curves,
    archive_material,
    configure_cycles,
)

BASIS = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)


def device(scene):
    """Use OptiX when present, else the processor."""
    scene.cycles.device = "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "OPTIX"
    except TypeError:
        return
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    if any(d.use for d in prefs.devices):
        scene.cycles.device = "GPU"


def lights(scene, center, scale):
    """Three soft panels at the proportions of a small portrait studio."""
    for name, at, watts, size in (
        ("key", (-0.46, -0.63, 0.50), 11, 0.54),
        ("fill", (0.51, -0.48, 0.27), 4, 0.65),
        ("back", (0.24, 0.48, 0.48), 5, 0.46),
    ):
        lamp = bpy.data.lights.new(name, "AREA")
        lamp.energy, lamp.size = watts * scale**2, size * scale
        o = bpy.data.objects.new(name, lamp)
        o.location = center + Vector(at) * scale
        o.rotation_euler = (center - o.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(o)


def surround(scene, radiance):
    """Light the scene with an equirectangular image of linear radiance."""
    h, w = radiance.shape[:2]
    image = bpy.data.images.new("Studio", w, h, float_buffer=True, is_data=True)
    rgba = np.ones((h, w, 4), "f4")
    rgba[..., :3] = radiance
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    tree = scene.world.node_tree
    node = tree.nodes.new("ShaderNodeTexEnvironment")
    node.image = image
    background = tree.nodes["Background"]
    tree.links.new(node.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = 1


def pixels(path, size):
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = "Non-Color"
    data = np.empty(len(image.pixels), "f4")
    image.pixels.foreach_get(data)
    bpy.data.images.remove(image)
    return data.reshape(*size, 4)[::-1]


def main(setup, groom, out):
    with np.load(setup) as a:
        s = dict(a)
    h, w = (int(x) for x in s["size"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    device(scene)
    configure_cycles(scene)
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.use_persistent_data = True
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Room")
    scene.world.use_nodes = True
    ambient = scene.world.node_tree.nodes["Background"]
    ambient.inputs[0].default_value = (0.16, 0.16, 0.16, 1)

    v = s["vertices"] @ BASIS.T * 0.001
    center = Vector(((v.min(0) + v.max(0)) / 2).tolist())
    if "environment" in s:
        surround(scene, s["environment"])
    else:
        lights(scene, center, 1.0)
    mesh = bpy.data.meshes.new("Head")
    mesh.from_pydata(v.tolist(), [], s["triangles"].tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    head = bpy.data.objects.new("Head", mesh)
    scene.collection.objects.link(head)
    skin = bpy.data.materials.new("Skin")
    skin.use_nodes = True
    shader = skin.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.50, 0.33, 0.25, 1)
    shader.inputs["Roughness"].default_value = 0.6
    mesh.materials.append(skin)
    matrix = np.eye(4)
    matrix[:3, :3] = BASIS * 0.001
    with np.load(groom) as archive:
        material = archive_material(archive)
    add_curves(groom, matrix, material)

    camera = bpy.data.cameras.new("Camera")
    camera.sensor_width, camera.clip_start = 36, 0.01
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)
    views = s["views"]
    rgb = np.lib.format.open_memmap(
        Path(out) / "rgb.npy", "w+", dtype="u1", shape=(len(views), h, w, 3)
    )
    matte = np.lib.format.open_memmap(
        Path(out) / "mattes.npy", "w+", dtype="u1", shape=(len(views), h, w)
    )
    with tempfile.TemporaryDirectory(prefix="frames-", dir=out) as folder:
        path = Path(folder) / "frame.png"
        scene.render.filepath = str(path)
        # All pictures first. Switching the head to a holdout rebuilds the scene.
        for alpha in (False, True) if s["mattes"] else (False,):
            head.is_holdout = alpha
            scene.cycles.samples = 12 if alpha else int(s["samples"])
            scene.cycles.max_bounces = 0 if alpha else 7
            for j, i in enumerate(views):
                W, K = s["W"][i], s["K"][i]
                m = np.eye(4)
                m[:3, :3] = BASIS @ W[:3, :3].T @ np.diag([1, -1, -1])
                m[:3, 3] = -BASIS @ W[:3, :3].T @ W[:3, 3] * 0.001
                scene.camera.matrix_world = Matrix(m.tolist())
                camera.lens = float(K[0, 0]) * 36 / w
                camera.shift_x = float(w / 2 - K[0, 2]) / w
                camera.shift_y = float(K[1, 2] - h / 2) / w
                bpy.ops.render.render(write_still=True)
                p = pixels(path, (h, w))
                if alpha:
                    matte[j] = (p[..., 3] * 255 + 0.5).astype("u1")
                    continue
                a = p[..., 3:]
                color = p[..., :3] * a + float(s["gray"]) * (1 - a)
                rgb[j] = (color.clip(0, 1) * 255 + 0.5).astype("u1")
    rgb.flush()
    matte.flush()


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1 :])
