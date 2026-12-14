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
        old_img = img
        if old_img is not None:
            # Rename old image first so the fresh buffer takes the exact canonical name,
            # then user_remap so ALL spatial stacks & custom materials keep pointing at it!
            old_img.name = f"__bsub_old_{name}"
        img = bpy.data.images.new(
            name=name,
            width=width,
            height=height,
            alpha=True,
            float_buffer=True,
        )
        if old_img is not None:
            old_img.user_remap(img)
            bpy.data.images.remove(old_img)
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
    proj_mode = getattr(tree, "projection_mode", "UV")
    is_triplanar = proj_mode == "TRIPLANAR"
    if is_triplanar:
        link_once(tex_coord.outputs["Object"], mapping.inputs["Vector"])
        tw = max(float(getattr(tree, "tile_w", 2.0)), 1e-4)
        th = max(float(getattr(tree, "tile_h", 2.0)), 1e-4)
        mapping.inputs["Scale"].default_value = (1.0 / tw, 1.0 / th, 1.0 / tw)
    else:
        link_once(tex_coord.outputs["UV"], mapping.inputs["Vector"])
        mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)

    ext_mode = "REPEAT" if tree.wrap_mode != "none" else "EXTEND"
    box_blend = float(getattr(tree, "triplanar_blend", 0.22))

    def make_tex(name: str, img: bpy.types.Image, y: float):
        n = get_or_new("ShaderNodeTexImage", name, (-460, y))
        if n.image != img:
            n.image = img
        if n.extension != ext_mode:
            n.extension = ext_mode
        want_proj = "BOX" if is_triplanar else "FLAT"
        if n.projection != want_proj:
            n.projection = want_proj
        if is_triplanar:
            n.projection_blend = box_blend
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
    color_out = n_albedo.outputs["Color"]
    if len(rgba_inputs) >= 2 and rgba_outputs:
        link_once(n_albedo.outputs["Color"], rgba_inputs[0])
        link_once(n_ao.outputs["Color"], rgba_inputs[1])
        color_out = rgba_outputs[0]

    # Optional 3D Geometry Contact AO (grounds room corners, pedestal bases & crevices in Cycles/EEVEE)
    contact_ao = float(getattr(tree, "contact_ao", 0.0))
    contact_ao_dist = float(getattr(tree, "contact_ao_dist", 0.55))
    rough_out = n_rough.outputs["Color"]

    if contact_ao > 0.001:
        geo_ao = get_or_new("ShaderNodeAmbientOcclusion", "BSub_GeoAO", (-460, 680))
        geo_ao.samples = 16
        geo_ao.only_local = False
        geo_ao.inputs["Distance"].default_value = contact_ao_dist
        # Warm dusty tint in deep contact corners instead of dead flat black
        geo_ao.inputs["Color"].default_value = (1.0, 0.96, 0.90, 1.0)

        ao_pow = get_or_new("ShaderNodeMath", "BSub_GeoAOContrast", (-240, 680))
        ao_pow.operation = "POWER"
        ao_pow.use_clamp = True
        ao_pow.inputs[1].default_value = 2.1
        link_once(geo_ao.outputs["AO"], ao_pow.inputs[0])

        cao_mix = get_or_new("ShaderNodeMix", "BSub_ContactAOMix", (60, 340))
        cao_mix.data_type = "RGBA"
        cao_mix.blend_type = "MULTIPLY"
        cao_mix.clamp_result = True
        cao_mix.inputs["Factor"].default_value = contact_ao
        c_ins = [s for s in cao_mix.inputs if s.type == "RGBA"]
        c_outs = [s for s in cao_mix.outputs if s.type == "RGBA"]
        if len(c_ins) >= 2 and c_outs:
            link_once(color_out, c_ins[0])
            link_once(ao_pow.outputs["Value"], c_ins[1])
            color_out = c_outs[0]

        # Also subtly raise roughness in deep occluded corners so corners look dusty & matte
        ao_inv = get_or_new("ShaderNodeMath", "BSub_GeoAOInv", (-240, -140))
        ao_inv.operation = "SUBTRACT"
        ao_inv.use_clamp = True
        ao_inv.inputs[0].default_value = 1.0
        link_once(ao_pow.outputs["Value"], ao_inv.inputs[1])

        r_mix = get_or_new("ShaderNodeMix", "BSub_ContactAORough", (40, -140))
        r_mix.data_type = "FLOAT"
        r_mix.clamp_result = True
        f_ins = [s for s in r_mix.inputs if s.type == "VALUE"]
        f_outs = [s for s in r_mix.outputs if s.type == "VALUE"]
        if len(f_ins) >= 3 and f_outs:
            r_scale = get_or_new("ShaderNodeMath", "BSub_GeoAORoughAmt", (-100, -140))
            r_scale.operation = "MULTIPLY"
            r_scale.use_clamp = True
            r_scale.inputs[1].default_value = contact_ao * 0.55
            link_once(ao_inv.outputs["Value"], r_scale.inputs[0])
            link_once(r_scale.outputs["Value"], f_ins[0])
            link_once(n_rough.outputs["Color"], f_ins[1])
            f_ins[2].default_value = 0.92
            rough_out = f_outs[0]

    link_once(color_out, bsdf.inputs["Base Color"])
    link_once(rough_out, bsdf.inputs["Roughness"])
    link_once(n_metal.outputs["Color"], bsdf.inputs["Metallic"])

    if is_triplanar:
        # Tangent-free physical height bump works cleanly in Cycles & EEVEE with zero UV maps
        bump = get_or_new("ShaderNodeBump", "BSub_TriplanarBump", (-100, -680))
        bump.inputs["Strength"].default_value = 0.85
        bump.inputs["Distance"].default_value = max(float(tree.depth), 0.001)
        link_once(n_height.outputs["Color"], bump.inputs["Height"])
        link_once(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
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
