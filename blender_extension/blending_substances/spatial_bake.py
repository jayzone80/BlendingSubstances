"""One-click Auto-UV Bake Compiler for BlendingSubstances Spatial Materials.

Treats UVs strictly as a compiled export target:
1. Auto-generates a clean non-overlapping `BSub_BakedUV` map without modifying existing UVs.
2. Bakes BaseColor, Roughness, Metallic (via clean Emission routing so 100% metals bake exact albedo),
   Tangent-Space Normal, and Ambient Occlusion in Cycles.
3. Saves PBR PNGs + packed ORM (R=AO, G=Roughness, B=Metallic) and optionally builds a lightweight
   export-ready `<mat>_Baked` Principled BSDF material.
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty

from .bridge import get_session


def ensure_baked_uv_layer(
    obj: bpy.types.Object,
    uv_name: str = "BSub_BakedUV",
    angle_deg: float = 66.0,
    island_margin: float = 0.015,
    reuse_existing: bool = False,
) -> bpy.types.MeshUVLoopLayer:
    """Create (or reuse) a non-overlapping auto-packed UV layer on `obj`."""
    mesh = obj.data
    uv = mesh.uv_layers.get(uv_name)
    created = uv is None
    if created:
        uv = mesh.uv_layers.new(name=uv_name)
    mesh.uv_layers.active = uv
    uv.active_render = True

    if created or not reuse_existing:
        prev_active = bpy.context.view_layer.objects.active
        prev_selected = [o for o in bpy.context.selected_objects]
        prev_mode = getattr(prev_active, "mode", "OBJECT") if prev_active else "OBJECT"

        try:
            if prev_active and prev_mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(
                angle_limit=math.radians(angle_deg),
                island_margin=island_margin,
                area_weight=0.0,
                correct_aspect=True,
                scale_to_bounds=False,
            )
            bpy.ops.object.mode_set(mode="OBJECT")
        finally:
            bpy.ops.object.select_all(action="DESELECT")
            for o in prev_selected:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active and prev_active.name in bpy.data.objects:
                bpy.context.view_layer.objects.active = prev_active
    return uv


def _bake_single_channel(
    obj: bpy.types.Object,
    nt: bpy.types.NodeTree,
    bsdf: bpy.types.Node,
    out_node: bpy.types.Node,
    channel_name: str,
    res: int,
    bake_type: str,
    is_color: bool,
    margin_px: int,
    input_socket_name: str | None = None,
) -> bpy.types.Image:
    """Bake one channel into a fresh float bpy.data.images datablock without altering final material."""
    img_name = f"_BSubBake_{obj.name}_{channel_name}"
    old = bpy.data.images.get(img_name)
    if old is not None:
        bpy.data.images.remove(old)

    img = bpy.data.images.new(name=img_name, width=res, height=res, alpha=False, float_buffer=True)
    if not is_color:
        for cs in ("Non-Color", "Raw", "Linear Rec.709"):
            try:
                img.colorspace_settings.name = cs
                break
            except TypeError:
                continue

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.name = "_BSubBake_Target"
    tex_node.image = img
    nt.nodes.active = tex_node
    tex_node.select = True

    emit_node = None
    saved_surface_links = [(lk.from_socket, lk.to_socket) for lk in out_node.inputs["Surface"].links]

    try:
        if bake_type == "EMIT" and input_socket_name is not None:
            emit_node = nt.nodes.new("ShaderNodeEmission")
            emit_node.name = "_BSubBake_Emit"
            src_sock = bsdf.inputs[input_socket_name]
            if src_sock.is_linked:
                nt.links.new(src_sock.links[0].from_socket, emit_node.inputs["Color"])
            else:
                dv = src_sock.default_value
                if hasattr(dv, "__len__"):
                    emit_node.inputs["Color"].default_value = (dv[0], dv[1], dv[2], 1.0)
                else:
                    v = float(dv)
                    emit_node.inputs["Color"].default_value = (v, v, v, 1.0)
            for lk in list(out_node.inputs["Surface"].links):
                nt.links.remove(lk)
            nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

        scene = bpy.context.scene
        scene.render.bake.margin = margin_px
        scene.render.bake.use_clear = True
        if bake_type == "NORMAL":
            scene.render.bake.normal_space = "TANGENT"
            scene.render.bake.normal_r = "POS_X"
            scene.render.bake.normal_g = "POS_Y"
            scene.render.bake.normal_b = "POS_Z"

        bpy.ops.object.bake(type=bake_type)
    finally:
        for lk in list(out_node.inputs["Surface"].links):
            nt.links.remove(lk)
        for fs, ts in saved_surface_links:
            nt.links.new(fs, ts)
        if emit_node is not None and emit_node.name in nt.nodes:
            nt.nodes.remove(emit_node)
        if tex_node.name in nt.nodes:
            nt.nodes.remove(tex_node)

    return img


def _linear_to_srgb_arr(arr):
    import numpy as np

    c = np.clip(arr, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055)


def _save_image_png(img: bpy.types.Image, out_path: Path, encode_srgb: bool) -> None:
    import numpy as np

    w, h = int(img.size[0]), int(img.size[1])
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    if encode_srgb:
        px = buf.reshape(-1, 4)
        px[:, :3] = _linear_to_srgb_arr(px[:, :3])
    eng = get_session("__bake__")
    eng.write_rgba_f32_png(str(out_path), buf, w, h, bottom_up=True)


def _write_orm_png(
    ao_img: bpy.types.Image,
    rough_img: bpy.types.Image,
    metal_img: bpy.types.Image,
    out_path: Path,
) -> None:
    import numpy as np

    w, h = int(ao_img.size[0]), int(ao_img.size[1])
    n = w * h * 4
    ao = np.empty(n, dtype=np.float32)
    rg = np.empty(n, dtype=np.float32)
    mt = np.empty(n, dtype=np.float32)
    ao_img.pixels.foreach_get(ao)
    rough_img.pixels.foreach_get(rg)
    metal_img.pixels.foreach_get(mt)

    orm = np.empty((w * h, 4), dtype=np.float32)
    orm[:, 0] = ao.reshape(-1, 4)[:, 0]
    orm[:, 1] = rg.reshape(-1, 4)[:, 0]
    orm[:, 2] = mt.reshape(-1, 4)[:, 0]
    orm[:, 3] = 1.0
    eng = get_session("__bake__")
    eng.write_rgba_f32_png(str(out_path), orm.ravel(), w, h, bottom_up=True)


def _create_baked_material(
    base_name: str,
    uv_name: str,
    paths: dict[str, Path],
) -> bpy.types.Material:
    mname = f"{base_name}_Baked"
    mat = bpy.data.materials.get(mname) or bpy.data.materials.new(name=mname)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    uv_n = nt.nodes.new("ShaderNodeUVMap")
    uv_n.uv_map = uv_name
    uv_n.location = (-780, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 120)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (540, 120)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def load_tex(key: str, y: float, is_color: bool):
        img = bpy.data.images.load(str(paths[key]), check_existing=False)
        if not is_color:
            for cs in ("Non-Color", "Raw"):
                try:
                    img.colorspace_settings.name = cs
                    break
                except TypeError:
                    continue
        t = nt.nodes.new("ShaderNodeTexImage")
        t.name = f"Baked_{key}"
        t.image = img
        t.location = (-440, y)
        nt.links.new(uv_n.outputs["UV"], t.inputs["Vector"])
        return t

    t_bc = load_tex("BaseColor", 340, True)
    t_rg = load_tex("Roughness", 60, False)
    t_mt = load_tex("Metallic", -220, False)
    t_nm = load_tex("Normal", -500, False)

    nt.links.new(t_bc.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rg.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(t_mt.outputs["Color"], bsdf.inputs["Metallic"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (-100, -480)
    nt.links.new(t_nm.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


class BSUB_OT_bake_spatial_pbr(bpy.types.Operator):
    """Auto-unwrap to BSub_BakedUV and bake a UV-free Spatial Material Stack into game-ready PBR PNGs."""

    bl_idname = "bsub.bake_spatial_pbr"
    bl_label = "Bake to Auto-UV PBR"
    bl_description = (
        "Auto-pack a clean BSub_BakedUV layer and bake BaseColor, Roughness, Metallic, Normal, AO, and ORM PNGs "
        "ready for game engines / glTF export"
    )
    bl_options = {"REGISTER", "UNDO"}

    object_name: StringProperty(name="Object", default="")
    directory: StringProperty(name="Output Directory", subtype="DIR_PATH", default="")
    res: IntProperty(name="Bake Resolution", default=1024, min=256, max=4096)
    samples: IntProperty(name="Bake Samples", default=32, min=4, max=256)
    margin: IntProperty(name="Island Margin (px)", default=8, min=0, max=64)
    uv_name: StringProperty(name="UV Layer Name", default="BSub_BakedUV")
    reuse_uv: BoolProperty(name="Reuse Existing UV Layer", default=False)
    create_baked_material: BoolProperty(name="Create Baked Material", default=True)

    def invoke(self, context, event):
        if not self.directory:
            self.directory = "//baked_pbr/"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        obj = bpy.data.objects.get(self.object_name) if self.object_name else context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select or specify a Mesh object to bake")
            return {"CANCELLED"}

        mat = obj.active_material
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            self.report({"ERROR"}, f"Object '{obj.name}' has no node-based material")
            return {"CANCELLED"}

        nt = mat.node_tree
        bsdf = nt.nodes.get("BSub3D_BSDF") or next(
            (n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None
        )
        out_node = nt.nodes.get("BSub3D_Output") or next(
            (n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None
        )
        if bsdf is None or out_node is None:
            self.report({"ERROR"}, f"Material '{mat.name}' needs Principled BSDF + Material Output")
            return {"CANCELLED"}

        out_dir = Path(bpy.path.abspath(self.directory))
        if not str(out_dir):
            self.report({"ERROR"}, "No output directory specified")
            return {"CANCELLED"}
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Auto-generate clean non-overlapping UV map
        ensure_baked_uv_layer(obj, uv_name=self.uv_name, reuse_existing=self.reuse_uv)

        # Ensure only target mesh is selected & active for Cycles bake
        prev_active = context.view_layer.objects.active
        prev_selected = [o for o in context.selected_objects]
        scene = context.scene
        prev_engine = scene.render.engine
        prev_samples = getattr(scene.cycles, "samples", 64) if hasattr(scene, "cycles") else 64
        prev_denoise = getattr(scene.cycles, "use_denoising", True) if hasattr(scene, "cycles") else True

        baked_imgs: dict[str, bpy.types.Image] = {}
        saved_paths: dict[str, Path] = {}
        pfx = mat.name

        try:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            context.view_layer.objects.active = obj

            scene.render.engine = "CYCLES"
            scene.cycles.samples = self.samples
            scene.cycles.use_denoising = False

            specs = [
                ("BaseColor", "EMIT", True, "Base Color"),
                ("Roughness", "EMIT", False, "Roughness"),
                ("Metallic", "EMIT", False, "Metallic"),
                ("Normal", "NORMAL", False, None),
                ("AO", "AO", False, None),
            ]
            for ch_name, btype, is_col, sock_name in specs:
                img = _bake_single_channel(
                    obj,
                    nt,
                    bsdf,
                    out_node,
                    ch_name,
                    int(self.res),
                    btype,
                    is_col,
                    int(self.margin),
                    input_socket_name=sock_name,
                )
                baked_imgs[ch_name] = img
                p = out_dir / f"{pfx}_{ch_name}.png"
                _save_image_png(img, p, encode_srgb=is_col)
                saved_paths[ch_name] = p

            orm_path = out_dir / f"{pfx}_ORM.png"
            _write_orm_png(baked_imgs["AO"], baked_imgs["Roughness"], baked_imgs["Metallic"], orm_path)
            saved_paths["ORM"] = orm_path

            if self.create_baked_material:
                _create_baked_material(pfx, self.uv_name, saved_paths)
        finally:
            for img in baked_imgs.values():
                if img.name in bpy.data.images:
                    bpy.data.images.remove(img)
            scene.render.engine = prev_engine
            if hasattr(scene, "cycles"):
                scene.cycles.samples = prev_samples
                scene.cycles.use_denoising = prev_denoise
            bpy.ops.object.select_all(action="DESELECT")
            for o in prev_selected:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active and prev_active.name in bpy.data.objects:
                context.view_layer.objects.active = prev_active

        self.report(
            {"INFO"},
            f"Baked {pfx} ({self.res}px, UV='{self.uv_name}') -> {out_dir} [BaseColor, Roughness, Metallic, Normal, AO, ORM]",
        )
        return {"FINISHED"}


CLASSES = (BSUB_OT_bake_spatial_pbr,)
