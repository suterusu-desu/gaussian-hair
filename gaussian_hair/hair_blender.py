"""Materialize connected capture-space fibers in a Blender worker."""

import numpy as np

if __package__:
    from .pigment import ETA, EU, PHEO, absorption_basis, has_optics, station_attributes
else:
    # Blender can execute this file directly with --python.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pigment import ETA, EU, PHEO, absorption_basis, has_optics, station_attributes


def add_curves(path, matrix=None, material=None):
    """Import one strand archive, optionally baking an actor-to-world similarity."""
    import bpy

    with np.load(path) as data:
        points, radii, offsets, colors = (
            data[k] for k in ("points", "radii", "offsets", "colors")
        )
    if (
        points.shape != (len(radii), 3)
        or radii.ndim != 1
        or offsets.ndim != 1
        or offsets.dtype.kind not in "iu"
        or colors.shape != (len(offsets) - 1, 3)
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(points)
        or (np.diff(offsets.astype(np.int64)) < 2).any()
        or not np.isfinite(points).all()
        or not np.isfinite(colors).all()
        or not np.isfinite(radii).all()
        or (radii <= 0).any()
    ):
        raise ValueError("Invalid strand archive")
    if matrix is not None:
        transform = np.asarray(matrix, dtype=float)
        if transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1]):
            raise ValueError("Expected affine 4x4 transform")
        axes = transform[:3, :3]
        scale = np.linalg.norm(axes[0])
        if not scale or not np.allclose(axes.T @ axes / scale**2, np.eye(3), atol=1e-6):
            raise ValueError("Fiber radii require uniform scale")
        points = points @ axes.T + transform[:3, 3]
        radii = radii * scale
    hair = bpy.data.hair_curves.new("Photo strands")
    hair.add_curves(np.diff(offsets).tolist())
    hair.set_types(type="POLY")
    hair.position_data.foreach_set("vector", np.asarray(points, "f4").ravel())
    radius = hair.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", np.asarray(radii, "f4").ravel())
    pigment = hair.attributes.new("hair_color", "FLOAT_COLOR", "CURVE")
    rgba = np.column_stack((colors, np.ones(len(colors), "f4")))
    pigment.data.foreach_set("color", np.asarray(rgba, "f4").ravel())
    # Persist the actual binding alongside the editable geometry. Guide
    # identity and triangle numbers must survive reopening without Python.
    with np.load(path, allow_pickle=False) as data:
        for key, values in station_attributes(data):
            attr = hair.attributes.new(key, "FLOAT", "POINT")
            attr.data.foreach_set("value", values)
        if "tip_colors" in data:
            tips = data["tip_colors"]
            if tips.shape != colors.shape or not np.isfinite(tips).all():
                raise ValueError("Invalid tip colors")
            tip = hair.attributes.new("hair_tip", "FLOAT_COLOR", "CURVE")
            tip.data.foreach_set(
                "color",
                np.column_stack((tips, np.ones(len(tips), "f4"))).astype("f4").ravel(),
            )
        if "root_colors" in data:
            roots = data["root_colors"]
            fade = data["root_fade"]
            if (
                roots.shape != colors.shape
                or fade.shape != (len(colors),)
                or not ((roots >= 0) & (roots <= 1)).all()
                or not ((fade > 0) & (fade <= 1)).all()
            ):
                raise ValueError("Invalid root pigment")
            attr = hair.attributes.new("hair_root", "FLOAT_COLOR", "CURVE")
            attr.data.foreach_set(
                "color",
                np.column_stack([roots, np.ones(len(roots))]).astype("f4").ravel(),
            )
            attr = hair.attributes.new("hair_fade", "FLOAT", "CURVE")
            attr.data.foreach_set("value", fade.astype("f4"))
        for name, kind, size, prop in (
            ("host", "INT", 1, "value"),
            ("bary", "FLOAT_VECTOR", 3, "vector"),
            ("root_uv", "FLOAT2", 2, "vector"),
            ("udim", "INT", 1, "value"),
            ("parent", "INT", 1, "value"),
            ("macro", "INT", 1, "value"),
            ("fiber_index", "INT", 1, "value"),
        ):
            if name not in data:
                continue
            values = data[name]
            shape = (len(colors),) if size == 1 else (len(colors), size)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} binding")
            if kind == "INT" and (
                values.dtype.kind not in "iu"
                or values.min() < 0
                or values.max() > np.iinfo("i4").max
            ):
                raise ValueError(f"Invalid {name} index")
            layer = hair.attributes.new("gnm_" + name, kind, "CURVE")
            layer.data.foreach_set(
                prop, np.asarray(values, "i4" if size == 1 else "f4").ravel()
            )
    obj = bpy.data.objects.new(hair.name, hair)
    bpy.context.scene.collection.objects.link(obj)
    if material is not None:
        hair.materials.append(material)
    return obj


def export_alembic(path):
    """Round-trip a standalone cache in a disposable Blender worker scene."""
    from pathlib import Path

    import bpy

    path = Path(path)
    matrix = np.array(
        [[0.001, 0, 0, 0], [0, 0, 0.001, 0], [0, -0.001, 0, 0], [0, 0, 0, 1]]
    )
    if bpy.context.scene.objects:
        raise RuntimeError("Use an empty isolated Blender scene for Alembic export")
    obj = add_curves(path, matrix)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    abc = str(path.with_suffix(".abc"))
    bpy.ops.wm.alembic_export(filepath=abc, start=1, end=1, selected=True)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.wm.alembic_import(filepath=abc)
    hair = bpy.context.scene.objects[0].data
    with np.load(path) as source:
        points, radii = source["points"], source["radii"]
        if len(hair.curves) != len(source["host"]) or len(hair.points) != len(points):
            raise ValueError("Alembic topology changed")
        offsets = np.empty(len(hair.curves) + 1, "i4")
        hair.curve_offset_data.foreach_get("value", offsets)
        if not np.array_equal(offsets, source["offsets"]):
            raise ValueError("Alembic chain connectivity changed")
    p = np.empty_like(points)
    r = np.empty_like(radii)
    hair.position_data.foreach_get("vector", p.ravel())
    hair.attributes["radius"].data.foreach_get("value", r)
    delta = np.abs(points @ matrix[:3, :3].T - p).max()
    dr = np.abs(radii * 0.001 - r).max()
    if not delta < 1e-7 or not dr < 1e-9:
        raise ValueError("Alembic points or radii changed")
    return {
        "curves": len(hair.curves),
        "points": len(points),
        "position_error_m": float(delta),
        "radius_error_m": float(dr),
    }


def scalp_fade(vertices, density, bounds, feather_mm, part_radius_mm):
    """A continuous base under sparse roots, faded at the measured boundary.

    Apply scalp_mask afterwards with the explicit eligible face set. Unsupported
    spots inside a marked scalp retain shade even under a sparse density field.
    """
    if (
        not np.isfinite([feather_mm, part_radius_mm]).all()
        or min(feather_mm, part_radius_mm) <= 0
    ):
        raise ValueError("Expected positive feather and part radius")
    x, y, z = vertices.T
    edge = np.interp(z, *np.asarray(bounds["height_by_z"]).T) - y
    part = np.asarray(bounds["part_x_by_z"])
    distance = np.hypot(
        x - np.interp(z, *part.T), z - np.clip(z, part[0, 0], part[-1, 0])
    )
    fade = np.clip(edge / feather_mm, 0, 1)
    # Close the tint over a finite radius past the last control, so
    # there is no isolated bright disk or discontinuous endpoint.
    reach = max(0.56 * np.ptp(part[:, 0]), part_radius_mm)
    closure = np.clip((part[-1, 0] + 0.12 * reach - z) / reach, 0, 1)
    seam = np.exp(-((distance / part_radius_mm) ** 2)) * closure**2 * (3 - 2 * closure)
    return (
        (0.83 + 0.044 * np.clip(density, 0, 1))
        * fade**2
        * (3 - 2 * fade)
        * (1 - 0.48 * seam)
    )


def boundary_fade(vertices, triangles, eligible, feather_mm):
    """Approximate geodesic distance to the binary mask edge, in host units."""
    if not np.isfinite(feather_mm) or feather_mm <= 0:
        raise ValueError("Invalid edge width")
    mask = np.zeros(len(triangles), bool)
    mask[eligible] = True
    distance = np.full(len(vertices), feather_mm, dtype="f4")
    distance[triangles[~mask]] = 0
    edges = triangles[mask]
    a, b = edges.ravel(), edges[:, [1, 2, 0]].ravel()
    length = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    for _ in range(64):
        frontier = (distance[a] < feather_mm) | (distance[b] < feather_mm)
        i, j = a[frontier], b[frontier]
        step = length[frontier]
        old = distance.copy()
        np.minimum.at(distance, i, old[j] + step)
        np.minimum.at(distance, j, old[i] + step)
        if np.array_equal(distance, old):
            break
    t = distance / feather_mm
    return t * t * (3 - 2 * t)


def scalp_mask(triangles, eligible, density):
    """Per-corner shading. Preserve excluded faces even at a shared vertex."""
    result = np.zeros(triangles.shape, "f4")
    result[eligible] = np.clip(density[triangles[eligible]] * 1.8, 0, 1)
    return result


def shade_scalp(mesh, material, mask, pigment):
    """Blend clay toward root reflectance only inside the marked scalp domain."""
    if mask.size != len(mesh.loops) or not ((mask >= 0) & (mask <= 1)).all():
        raise ValueError("Incompatible scalp mask")
    attr = mesh.attributes.new("root_coverage", "FLOAT", "CORNER")
    attr.data.foreach_set("value", np.asarray(mask, "f4").ravel())
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    source = tree.nodes.new("ShaderNodeAttribute")
    source.attribute_name = "root_coverage"
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = shader.inputs["Base Color"].default_value
    mix.inputs[2].default_value = (*pigment, 1)
    tree.links.new(source.outputs["Fac"], mix.inputs[0])
    tree.links.new(mix.outputs[0], shader.inputs["Base Color"])


def configure_cycles(scene):
    scene.cycles.max_bounces = 7
    scene.cycles.transparent_max_bounces = 12


def _station_shader(tree, shader, basis):
    """Rebuild Beer extinction in the renderer. No SH or capture exposure."""

    def attribute(name):
        node = tree.nodes.new("ShaderNodeAttribute")
        node.attribute_name = name
        return node.outputs["Fac"]

    def optical_term(key, weights):
        scale = tree.nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        scale.inputs[0].default_value = weights
        tree.links.new(attribute(key), scale.inputs["Scale"])
        return scale.outputs[0]

    if basis is None:
        basis = EU, PHEO
    shader.parametrization = "ABSORPTION"
    extinction = tree.nodes.new("ShaderNodeVectorMath")
    extinction.operation = "ADD"
    tree.links.new(optical_term("eumelanin", basis[0]), extinction.inputs[0])
    tree.links.new(optical_term("pheomelanin", basis[1]), extinction.inputs[1])
    tree.links.new(extinction.outputs[0], shader.inputs["Absorption Coefficient"])
    tree.links.new(attribute("roughness"), shader.inputs["Roughness"])
    shader.inputs["Random Roughness"].default_value = 0


def reviewed_material(
    gradient=False, tips=False, *, matched_lobes=False, physical=False, basis=None
):
    """Use intrinsic optics when supplied. Keep RGB archives readable."""
    import bpy

    material = bpy.data.materials.new("Fiber reflectance")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    hair = nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "CHIANG"
    hair.inputs["Offset"].default_value = np.deg2rad(3)
    material.node_tree.links.new(hair.outputs[0], output.inputs["Surface"])
    material.name = "Measured-flow hair"
    tree = material.node_tree
    shader = next(
        node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfHairPrincipled"
    )
    shader.parametrization = "COLOR"
    shader.inputs["Roughness"].default_value = 0.25
    shader.inputs["Radial Roughness"].default_value = 0.315
    shader.inputs["Random Roughness"].default_value = 0.19
    shader.inputs["IOR"].default_value = ETA
    if physical:
        _station_shader(tree, shader, basis)
        return material
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "hair_color"
    color = attr.outputs["Color"]
    if gradient:
        # Intercept is normalized distance along each curve. The pigment is
        # already in linear reflectance, so no second tint multiplier is needed.
        root = tree.nodes.new("ShaderNodeAttribute")
        root.attribute_name = "hair_root"
        fade = tree.nodes.new("ShaderNodeAttribute")
        fade.attribute_name = "hair_fade"
        info = tree.nodes.new("ShaderNodeHairInfo")
        ramp = tree.nodes.new("ShaderNodeMapRange")
        ramp.interpolation_type = "SMOOTHSTEP"
        tree.links.new(info.outputs["Intercept"], ramp.inputs["Value"])
        tree.links.new(fade.outputs["Fac"], ramp.inputs["From Max"])
        mix = tree.nodes.new("ShaderNodeMixRGB")
        tree.links.new(ramp.outputs[0], mix.inputs[0])
        tree.links.new(root.outputs["Color"], mix.inputs[1])
        tree.links.new(color, mix.inputs[2])
        color = mix.outputs[0]
    if tips:
        tip = tree.nodes.new("ShaderNodeAttribute")
        tip.attribute_name = "hair_tip"
        ramp = tree.nodes.new("ShaderNodeMapRange")
        ramp.interpolation_type = "SMOOTHSTEP"
        ramp.inputs["From Min"].default_value = 0.52
        intercept = tree.nodes.new("ShaderNodeHairInfo").outputs["Intercept"]
        tree.links.new(intercept, ramp.inputs["Value"])
        mix = tree.nodes.new("ShaderNodeMixRGB")
        tree.links.new(ramp.outputs[0], mix.inputs[0])
        tree.links.new(color, mix.inputs[1])
        tree.links.new(tip.outputs["Color"], mix.inputs[2])
        color = mix.outputs[0]
    tree.links.new(color, shader.inputs["Color"])
    return material


def archive_material(archive):
    """Choose the fully linked shader for a strand archive."""
    return reviewed_material(
        "root_colors" in archive,
        "tip_colors" in archive,
        physical=has_optics(archive),
        basis=absorption_basis(archive),
    )


def dark_wave_material():
    """Dark wavy hair with a broad, subdued cuticle reflection."""
    material = reviewed_material()
    material.name = "Dark wave hair"
    tree = material.node_tree
    shader = next(
        node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfHairPrincipled"
    )
    shader.inputs["IOR"].default_value = 1.431
    shader.inputs["Roughness"].default_value = 0.196
    shader.inputs["Radial Roughness"].default_value = 0.245
    shader.inputs["Random Roughness"].default_value = 0.103
    color = shader.inputs["Color"]
    tint = tree.nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY"
    tint.inputs[1].default_value = (0.295, 0.234, 0.171)
    tree.links.new(color.links[0].from_socket, tint.inputs[0])
    tree.links.new(tint.outputs[0], color)
    return material


def _check(condition, description):
    if not condition:
        raise ValueError(description)


def _positions(data):
    v = np.empty((len(data), 3), "f4")
    data.foreach_get("vector", v.ravel())
    return v


def _curves(curves, source, matrix):
    with np.load(source, allow_pickle=False) as a:
        coords = _positions(curves.position_data)
        _check(len(curves.curves) == len(a["offsets"]) - 1, "Strand count changed")
        sizes = np.empty(len(curves.curves) + 1, "i4")
        curves.curve_offset_data.foreach_get("value", sizes)
        _check(np.array_equal(sizes, a["offsets"]), "Curve connectivity changed")
        radii = np.empty(len(coords), "f4")
        curves.attributes["radius"].data.foreach_get("value", radii)
        colors = np.empty((len(curves.curves), 4), "f4")
        curves.attributes["hair_color"].data.foreach_get("color", colors.ravel())
        expected = a["points"] @ matrix[:3, :3].T + matrix[:3, 3]
        err = np.linalg.norm(coords - expected, axis=1)
        dr = abs(radii - a["radii"] * 0.001).max()
        dc = abs(colors[:, :3] - a["colors"]).max()
        if "tip_colors" in a:
            curves.attributes["hair_tip"].data.foreach_get("color", colors.ravel())
            dc = max(dc, abs(colors[:, :3] - a["tip_colors"]).max())
        if "root_colors" in a:
            curves.attributes["hair_root"].data.foreach_get("color", colors.ravel())
            fade = np.empty(len(colors), "f4")
            curves.attributes["hair_fade"].data.foreach_get("value", fade)
            dc = max(
                dc,
                abs(colors[:, :3] - a["root_colors"]).max(),
                abs(fade - a["root_fade"]).max(),
            )
        optics = []
        for key, expected_values in station_attributes(a):
            layer = curves.attributes[key]
            _check(
                layer.domain == "POINT" and len(layer.data) == len(coords),
                "Changed material domain",
            )
            got = np.empty(len(coords), "f4")
            layer.data.foreach_get("value", got)
            _check(np.array_equal(got, expected_values), f"Changed station field {key}")
            optics.append(key)
        bindings = []
        for key in (
            "host",
            "bary",
            "root_uv",
            "udim",
            "parent",
            "macro",
            "fiber_index",
        ):
            if key not in a:
                continue
            attr = curves.attributes["gnm_" + key]
            original = a[key]
            _check(
                attr.domain == "CURVE" and len(attr.data) == len(original),
                "Changed curve bindings",
            )
            scalar = original.ndim == 1
            value = np.empty(original.shape, "i4" if scalar else "f4")
            attr.data.foreach_get("value" if scalar else "vector", value.ravel())
            _check(
                np.array_equal(value, original.astype(value.dtype)), f"Rebound {key}"
            )
            bindings.append(key)
    _check(
        err.max() < 1e-7 and dr < 1e-9 and dc < 1e-5,
        "Strands differ from audited archive",
    )
    return {
        "count": len(colors),
        "bindings": bindings,
        "optics": optics,
        "points": len(coords),
        "max_mm": float(1000 * err.max()),
        "radius_error_mm": float(1000 * dr),
        "color_error": float(dc),
    }


def export_pair(folder, *, legacy=False):
    """Export both curve sets with a reopen audit in a fresh worker process."""
    import json

    import bpy

    if not bpy.app.background:
        raise RuntimeError("Use a disposable background Blender for the pair export")
    paths = [folder / "guides.npz", folder / "groom.npz"]
    target = folder / "curves.blend"
    if any(
        p.exists()
        for p in [
            target,
            folder / "alembic.json",
            *(p.with_suffix(".abc") for p in paths),
        ]
    ):
        raise FileExistsError("Choose a fresh curve export directory")
    with (
        np.load(paths[0], allow_pickle=False) as guides,
        np.load(paths[1], allow_pickle=False) as groom,
    ):
        parents, selected = groom["parent"], guides["fiber_index"]
        if (
            parents.dtype.kind not in "iu"
            or selected.dtype.kind not in "iu"
            or parents.min() < 0
            or parents.max() >= len(selected)
            or selected.min() < 0
            or selected.max() >= len(parents)
            or not np.array_equal(parents[selected], np.arange(len(selected)))
        ):
            raise ValueError("Invalid render to guide binding")
    reports = {}
    for path in paths:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        reports[path.stem] = export_alembic(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    matrix = np.array(
        [[0.001, 0, 0, 0], [0, 0, 0.001, 0], [0, -0.001, 0, 0], [0, 0, 0, 1]]
    )
    with np.load(paths[1]) as fibers:
        gradient = "root_colors" in fibers
        tips = "tip_colors" in fibers
        physical = has_optics(fibers)
        basis = absorption_basis(fibers)
    configure_cycles(bpy.context.scene)
    material = (
        dark_wave_material()
        if legacy and not gradient and not physical
        else reviewed_material(gradient, tips, physical=physical, basis=basis)
    )
    for path in paths:
        obj = add_curves(path, matrix, material)
        obj.name = path.stem
        obj.hide_render = obj.hide_viewport = path.stem == "guides"
    bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(target))
    for path in paths:
        reports[path.stem]["blend"] = _curves(
            bpy.data.objects[path.stem].data, path, matrix
        )
    (folder / "alembic.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    (folder,) = sys.argv[sys.argv.index("--") + 1 :]
    export_pair(Path(folder).resolve())
