"""Sync compiled Rust PBR buffers into Blender bpy.data.images and Principled BSDF.

Uses per-channel Merkle hashes from the Rust engine so unchanged maps skip
`foreach_set` + `img.update()` completely (zero redundant uploads).
"""

from __future__ import annotations

import bpy

from .bridge import BSubEngine, EvalStats

# Cache: image_name -> (merkle_hash, width, height)
_UPLOADED_HASHES: dict[str, tuple[int, int, int]] = {}


def clear_material_upload_cache() -> None:
    _UPLOADED_HASHES.clear()


def _set_colorspace(img: bpy.types.Image, preferred: str, fallbacks: tuple[str, ...]) -> str:
    # CRITICAL for Blender 5.x: assigning colorspace_settings.name on a generated float image
    # (even to the same value!) triggers IMA_SIGNAL_COLORMANAGE and wipes its pixel buffer!
    cur = img.colorspace_settings.name
    if cur == preferred:
        return cur
    for cs in (preferred, *fallbacks):
        if cur == cs:
            return cur
        try:
            img.colorspace_settings.name = cs
            return cs
        except TypeError:
            continue
    return img.colorspace_settings.name


def material_needs_hydration(mat: bpy.types.Material | None) -> bool:
    """Return True if the linked material is missing, has no nodes, or has un-uploaded/empty BSub images."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return True
    found_tex = False
    for n in mat.node_tree.nodes:
        if n.bl_idname == "ShaderNodeTexImage" and n.name.startswith("BSub_"):
            found_tex = True
            img = n.image
            if img is None or not img.has_data or img.size[0] == 0 or img.size[1] == 0:
                return True
            if img.name not in _UPLOADED_HASHES:
                return True
    return not found_tex


def _ensure_image(name: str, width: int, height: int, is_color: bool) -> tuple[bpy.types.Image, bool]:
    """Ensure a 32-bit float bpy.data.images buffer exists with matching dimensions.
    Returns `(image, encode_srgb_needed)`."""
    img = bpy.data.images.get(name)
    recreated = False
    if (
        img is None
        or not img.has_data
        or not img.is_float
        or img.size[0] != width
        or img.size[1] != height
    ):
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(
            name=name,
            width=width,
            height=height,
            alpha=True,
            float_buffer=True,
        )
        recreated = True

    if is_color:
        chosen = _set_colorspace(img, "Linear Rec.709", ("Linear", "sRGB"))
        encode_srgb = chosen == "sRGB"
    else:
        _set_colorspace(img, "Non-Color", ("Raw", "Linear Rec.709"))
        encode_srgb = False

    if recreated:
        _UPLOADED_HASHES.pop(name, None)

    return img, encode_srgb


def upload_channel_to_image(
    engine: BSubEngine,
    channel: str,
    image_name: str,
    width: int,
    height: int,
    is_color: bool,
    force: bool = False,
) -> bpy.types.Image:
    img, encode_srgb = _ensure_image(image_name, width, height, is_color=is_color)
    ch_hash = engine.get_channel_hash(channel)
    state = (ch_hash, width, height)
    if not force and ch_hash != 0 and _UPLOADED_HASHES.get(image_name) == state:
        return img

    rgba = engine.get_channel_rgba_f32(
        channel=channel,
        width=width,
        height=height,
        flip_y=True,
        encode_srgb_color=encode_srgb,
    )
    img.pixels.foreach_set(rgba)
    img.update()
    img.update_tag()
    if ch_hash != 0:
        _UPLOADED_HASHES[image_name] = state
    return img


def ensure_linked_material(
    tree: bpy.types.NodeTree,
    stats: EvalStats,
    engine: BSubEngine,
    force_upload: bool = False,
) -> bpy.types.Material:
    """Create or update the Principled BSDF material driven by this BSubNodeTree."""
    mat = tree.linked_material
    mat_name = tree.material_name or tree.name
    if mat is None:
        mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
        tree.linked_material = mat

    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    w, h = stats.width, stats.height
    pfx = f"BSub_{mat_name}"

    img_albedo = upload_channel_to_image(engine, "@albedo", f"{pfx}_BaseColor", w, h, True, force_upload)
    img_normal = upload_channel_to_image(engine, "@normal", f"{pfx}_Normal", w, h, False, force_upload)
    img_rough = upload_channel_to_image(engine, "@roughness", f"{pfx}_Roughness", w, h, False, force_upload)
    img_metal = upload_channel_to_image(engine, "@metallic", f"{pfx}_Metallic", w, h, False, force_upload)
    img_ao = upload_channel_to_image(engine, "@ao", f"{pfx}_AO", w, h, False, force_upload)
    img_height = upload_channel_to_image(engine, "@height", f"{pfx}_Height", w, h, False, force_upload)

    def get_or_new(bl_idname: str, name: str, loc: tuple[float, float]):
        n = nodes.get(name)
        if n is None or n.bl_idname != bl_idname:
            if n is not None:
                nodes.remove(n)
            n = nodes.new(bl_idname)
            n.name = name
            n.label = name
            n.location = loc
        return n

    bsdf = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (220, 120)

    out_node = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if out_node is None:
        out_node = nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (560, 120)

    def link_once(from_sock, to_sock):
        for lk in list(to_sock.links):
            if lk.from_socket == from_sock:
                return
            links.remove(lk)
        links.new(from_sock, to_sock)

    link_once(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    tex_coord = get_or_new("ShaderNodeTexCoord", "BSub_TexCoord", (-960, 0))
    mapping = get_or_new("ShaderNodeMapping", "BSub_Mapping", (-740, 0))
    link_once(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    ext_mode = "REPEAT" if tree.wrap_mode != "none" else "EXTEND"

    def make_tex(name: str, img: bpy.types.Image, y: float):
        n = get_or_new("ShaderNodeTexImage", name, (-460, y))
        if n.image != img:
            n.image = img
        if n.extension != ext_mode:
            n.extension = ext_mode
        link_once(mapping.outputs["Vector"], n.inputs["Vector"])
        return n

    n_albedo = make_tex("BSub_BaseColor", img_albedo, 420)
    n_ao = make_tex("BSub_AO", img_ao, 140)
    n_rough = make_tex("BSub_Roughness", img_rough, -140)
    n_metal = make_tex("BSub_Metallic", img_metal, -420)
    n_normal = make_tex("BSub_Normal", img_normal, -700)
    n_height = make_tex("BSub_Height", img_height, -980)

    ao_mix = get_or_new("ShaderNodeMix", "BSub_AOMultiply", (-100, 320))
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.clamp_result = True
    ao_mix.inputs["Factor"].default_value = 0.85
    rgba_inputs = [s for s in ao_mix.inputs if s.type == "RGBA"]
    rgba_outputs = [s for s in ao_mix.outputs if s.type == "RGBA"]
    if len(rgba_inputs) >= 2 and rgba_outputs:
        link_once(n_albedo.outputs["Color"], rgba_inputs[0])
        link_once(n_ao.outputs["Color"], rgba_inputs[1])
        link_once(rgba_outputs[0], bsdf.inputs["Base Color"])
    else:
        link_once(n_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    link_once(n_rough.outputs["Color"], bsdf.inputs["Roughness"])
    link_once(n_metal.outputs["Color"], bsdf.inputs["Metallic"])

    norm_map = get_or_new("ShaderNodeNormalMap", "BSub_NormalMap", (-100, -680))
    norm_map.space = "TANGENT"
    norm_map.inputs["Strength"].default_value = 1.0
    link_once(n_normal.outputs["Color"], norm_map.inputs["Color"])
    link_once(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    disp = get_or_new("ShaderNodeDisplacement", "BSub_Displacement", (220, -420))
    disp.inputs["Midlevel"].default_value = 0.5
    disp.inputs["Scale"].default_value = float(tree.depth)
    link_once(n_height.outputs["Color"], disp.inputs["Height"])
    link_once(disp.outputs["Displacement"], out_node.inputs["Displacement"])

    # Always keep BaseColor as the active ShaderNodeTexImage so Texture/Solid view never shows Height
    nodes.active = n_albedo
    nt.update_tag()
    return mat
