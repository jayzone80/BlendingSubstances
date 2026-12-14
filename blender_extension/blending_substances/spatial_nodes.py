"""Blender ShaderNode compiler for UV-free 3D Spatial Material Stacks (.bsub3d).

One `.bsub3d` file = ONE compiled Blender Material, assignable across any number of meshes
via native `ShaderNodeAttribute(attribute_type='OBJECT')` mesh selection flags.

Every Layer cleanly separates:
  - Content (Data): `FillContent` (.bsub or #hex) | `AdjustContent` (HSV + Rough/Metal) | `DecalContent`
  - Selection (`WHERE`): included mesh list (empty = Global) + shared volume boolean ops (`+`, `-`, `*`)
  - Mask (`HOW`): surface generators (`edge_wear`, `cavity`, `convexity`, `slope`, `height`, `noise`)
  - Influence (`0..1`)

Final factor is ALWAYS: `Selection * Mask * Influence`, composited via per-layer `Principled BSDF`
+ `ShaderNodeMixShader` (zero metal/dielectric half-metal halos) while preserving `BSub3D_BSDF` for
one-click Auto-UV PBR baking.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import math
from pathlib import Path
from typing import Optional

import bpy
from mathutils import Euler, Vector

from .bridge import get_session
from .dsl_sync import apply_dsl_to_tree, serialize_tree_to_dsl
from .material_link import upload_channel_to_image
from .spatial_dsl import (
    AdjustContent,
    DecalContent,
    FillContent,
    LayerSpec,
    MaskTermSpec,
    SpatialStackSpec,
    VolumeSpec,
    format_spatial_dsl,
)

VOLUMES_COLLECTION_NAME = "BSub_Volumes"


@dataclass
class _PBRSockets:
    color: bpy.types.NodeSocket
    rough: bpy.types.NodeSocket
    metal: bpy.types.NodeSocket
    normal: bpy.types.NodeSocket
    height: bpy.types.NodeSocket
    ao: bpy.types.NodeSocket


def _parse_hex_srgb_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"Invalid hex color '{hex_str}'")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0

    def to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (to_lin(r), to_lin(g), to_lin(b))


def _ensure_volumes_collection() -> bpy.types.Collection:
    col = bpy.data.collections.get(VOLUMES_COLLECTION_NAME)
    if col is None:
        col = bpy.data.collections.new(VOLUMES_COLLECTION_NAME)
        bpy.context.scene.collection.children.link(col)
    elif col.name not in bpy.context.scene.collection.children:
        try:
            bpy.context.scene.collection.children.link(col)
        except RuntimeError:
            pass
    return col


def _display_type_for_shape(shape: str) -> str:
    return {
        "box": "CUBE",
        "sphere": "SPHERE",
        "capsule": "CUBE",
        "cylinder": "CUBE",
        "plane": "SINGLE_ARROW",
    }.get(shape, "CUBE")


def ensure_volume_empty(
    name: str,
    shape: str,
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    size: tuple[float, float, float],
    preserve_existing_transform: bool = False,
) -> bpy.types.Object:
    """Create or update a wireframe controller Empty for a spatial volume or decal projector."""
    col = _ensure_volumes_collection()
    obj = bpy.data.objects.get(name)
    created = False
    if obj is None or obj.type != "EMPTY":
        obj = bpy.data.objects.new(name, None)
        col.objects.link(obj)
        created = True
    elif col not in obj.users_collection:
        col.objects.link(obj)

    obj.empty_display_type = _display_type_for_shape(shape)
    obj.show_in_front = True
    obj.hide_render = True

    if created or not preserve_existing_transform:
        obj.empty_display_size = 1.0
        obj.location = Vector(loc)
        obj.rotation_euler = Euler(
            (math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])),
            "XYZ",
        )
        sx = max(abs(size[0]) * 0.5, 1e-4)
        sy = max(abs(size[1]) * 0.5, 1e-4)
        sz = max(abs(size[2]) * 0.5, 1e-4)
        obj.scale = Vector((sx, sy, sz))

    obj["bsub_volume_shape"] = shape
    return obj


def _find_bsub_file(ref: str, search_dirs: list[Path]) -> Optional[Path]:
    p = Path(bpy.path.abspath(ref))
    if p.is_file():
        return p
    names = [ref] if ref.endswith(".bsub") else [ref, f"{ref}.bsub"]
    for d in search_dirs:
        for nm in names:
            cand = d / nm
            if cand.is_file():
                return cand
    return None


def _resolve_bsub_images(
    mat_ref: str,
    res: int,
    search_dirs: list[Path],
    cache: Optional[dict[str, dict]] = None,
) -> dict:
    s = mat_ref.strip()
    cache_key = f"{s}@{res}"
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    result: Optional[dict] = None

    if s.startswith("#"):
        parts = s.split(":")
        col = _parse_hex_srgb_to_linear(parts[0])
        rough = 0.5
        metal = 0.0
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                k = k.strip().lower()
                if k in ("r", "rough", "roughness"):
                    rough = float(v)
                elif k in ("m", "metal", "metallic"):
                    metal = float(v)
        result = {
            "kind": "const",
            "color": col,
            "rough": rough,
            "metal": metal,
            "depth": 0.01,
        }
    else:
        tree = bpy.data.node_groups.get(s)
        if tree is None or getattr(tree, "bl_idname", "") != "BSubNodeTree":
            tree = next(
                (
                    ng
                    for ng in bpy.data.node_groups
                    if getattr(ng, "bl_idname", "") == "BSubNodeTree"
                    and (ng.name == s or getattr(ng, "material_name", "") == s)
                ),
                None,
            )

        if tree is None:
            fpath = _find_bsub_file(s, search_dirs)
            if fpath is not None:
                tname = fpath.stem
                tree = bpy.data.node_groups.get(tname)
                if tree is None or getattr(tree, "bl_idname", "") != "BSubNodeTree":
                    tree = bpy.data.node_groups.new(name=tname, type="BSubNodeTree")
                tree.dsl_filepath = str(fpath)
                apply_dsl_to_tree(tree, fpath.read_text(encoding="utf-8"), res_override=res)

        if tree is not None:
            dsl = serialize_tree_to_dsl(tree, include_layout=True)
            eng = get_session(tree.name)
            stats = eng.eval_dsl(dsl, res_override=res)
            w, h = stats.width, stats.height
            mname = tree.material_name or tree.name
            pfx = f"BSub_{mname}"
            result = {
                "kind": "bsub",
                "name": mname,
                "albedo": upload_channel_to_image(eng, "@albedo", f"{pfx}_BaseColor", w, h, True),
                "normal": upload_channel_to_image(eng, "@normal", f"{pfx}_Normal", w, h, False),
                "rough": upload_channel_to_image(eng, "@roughness", f"{pfx}_Roughness", w, h, False),
                "metal": upload_channel_to_image(eng, "@metallic", f"{pfx}_Metallic", w, h, False),
                "ao": upload_channel_to_image(eng, "@ao", f"{pfx}_AO", w, h, False),
                "height": upload_channel_to_image(eng, "@height", f"{pfx}_Height", w, h, False),
                "tile_w": max(float(getattr(tree, "tile_w", 2.0)), 1e-4),
                "tile_h": max(float(getattr(tree, "tile_h", 2.0)), 1e-4),
                "depth": max(float(getattr(tree, "depth", 0.05)), 1e-4),
                "wrap_mode": getattr(tree, "wrap_mode", "xy"),
            }
        else:
            bmat = bpy.data.materials.get(s)
            if bmat is not None:
                if "bsub3d_dsl" in bmat:
                    raise ValueError(
                        f"Material '{bmat.name}' is itself a Spatial Stack — pick a base/author material instead"
                    )
                if bmat.use_nodes and bmat.node_tree is not None:
                    bsdf = next(
                        (n for n in bmat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"),
                        None,
                    )
                    disp = next(
                        (n for n in bmat.node_tree.nodes if n.bl_idname == "ShaderNodeDisplacement"),
                        None,
                    )
                    if bsdf is not None:
                        has_links = any(
                            bsdf.inputs[k].is_linked
                            for k in ("Base Color", "Roughness", "Metallic", "Normal")
                            if k in bsdf.inputs
                        ) or (disp is not None and disp.inputs["Height"].is_linked)
                        if has_links:
                            result = {
                                "kind": "bmat",
                                "name": bmat.name,
                                "material": bmat,
                                "depth": 0.02,
                            }
                        else:
                            bc = bsdf.inputs["Base Color"].default_value
                            result = {
                                "kind": "const",
                                "color": (bc[0], bc[1], bc[2]),
                                "rough": float(bsdf.inputs["Roughness"].default_value),
                                "metal": float(bsdf.inputs["Metallic"].default_value),
                                "depth": 0.01,
                            }
                else:
                    dc = bmat.diffuse_color
                    result = {
                        "kind": "const",
                        "color": (dc[0], dc[1], dc[2]),
                        "rough": float(getattr(bmat, "roughness", 0.5)),
                        "metal": float(getattr(bmat, "metallic", 0.0)),
                        "depth": 0.01,
                    }

    if result is None:
        raise ValueError(
            f"Material '{mat_ref}' not found as BSubNodeTree, .bsub file, Blender Material, or #hex shorthand"
        )
    if cache is not None:
        cache[cache_key] = result
    return result


def _resolve_decal_image(
    source: str,
    channel: str,
    res: int,
    search_dirs: list[Path],
    mat_cache: Optional[dict[str, dict]] = None,
) -> tuple[bpy.types.Image, Optional[bpy.types.Image]]:
    img = bpy.data.images.get(source)
    if img is not None:
        return img, None

    p = Path(bpy.path.abspath(source))
    if not p.is_file():
        for d in search_dirs:
            cand = d / source
            if cand.is_file():
                p = cand
                break
    if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tga", ".exr", ".webp", ".bmp"):
        img = bpy.data.images.load(str(p), check_existing=True)
        return img, None

    resolved = _resolve_bsub_images(source, res, search_dirs, cache=mat_cache)
    if resolved and resolved["kind"] == "bsub":
        ch_map = {
            "@albedo": resolved["albedo"],
            "@height": resolved["height"],
            "@roughness": resolved["rough"],
            "@metallic": resolved["metal"],
            "@ao": resolved["ao"],
            "@normal": resolved["normal"],
        }
        return ch_map.get(channel, resolved["albedo"]), resolved["height"]

    raise ValueError(f"Could not resolve decal source '{source}'")


# ---------------------------------------------------------------------------
# Shader node helpers
# ---------------------------------------------------------------------------


def _new_node(nt: bpy.types.NodeTree, bl_idname: str, name: str, loc: tuple[float, float]):
    n = nt.nodes.new(bl_idname)
    n.name = name
    n.label = name
    n.location = loc
    return n


def _mix_float(
    nt: bpy.types.NodeTree,
    prefix: str,
    fac_sock,
    a_sock_or_val,
    b_sock_or_val,
    loc: tuple[float, float],
    clamp_result: bool = True,
):
    m = _new_node(nt, "ShaderNodeMix", f"{prefix}_MixF", loc)
    m.data_type = "FLOAT"
    m.clamp_result = clamp_result
    f_ins = [s for s in m.inputs if s.enabled and s.type == "VALUE"]
    f_outs = [s for s in m.outputs if s.enabled and s.type == "VALUE"]
    if isinstance(fac_sock, bpy.types.NodeSocket):
        nt.links.new(fac_sock, f_ins[0])
    else:
        f_ins[0].default_value = float(fac_sock)
    if isinstance(a_sock_or_val, bpy.types.NodeSocket):
        nt.links.new(a_sock_or_val, f_ins[1])
    else:
        f_ins[1].default_value = float(a_sock_or_val)
    if isinstance(b_sock_or_val, bpy.types.NodeSocket):
        nt.links.new(b_sock_or_val, f_ins[2])
    else:
        f_ins[2].default_value = float(b_sock_or_val)
    return f_outs[0]


def _mix_rgba(
    nt: bpy.types.NodeTree,
    prefix: str,
    fac_sock,
    a_sock_or_col,
    b_sock_or_col,
    loc: tuple[float, float],
    blend_type: str = "MIX",
):
    m = _new_node(nt, "ShaderNodeMix", f"{prefix}_MixC", loc)
    m.data_type = "RGBA"
    m.blend_type = blend_type
    m.clamp_result = True
    c_ins = [s for s in m.inputs if s.enabled and s.type == "RGBA"]
    c_outs = [s for s in m.outputs if s.enabled and s.type == "RGBA"]
    if isinstance(fac_sock, bpy.types.NodeSocket):
        nt.links.new(fac_sock, m.inputs[0])
    else:
        m.inputs[0].default_value = float(fac_sock)
    if isinstance(a_sock_or_col, bpy.types.NodeSocket):
        nt.links.new(a_sock_or_col, c_ins[0])
    else:
        c_ins[0].default_value = (*a_sock_or_col[:3], 1.0)
    if isinstance(b_sock_or_col, bpy.types.NodeSocket):
        nt.links.new(b_sock_or_col, c_ins[1])
    else:
        c_ins[1].default_value = (*b_sock_or_col[:3], 1.0)
    return c_outs[0]


def _mix_normal(
    nt: bpy.types.NodeTree,
    prefix: str,
    fac_sock,
    a_sock,
    b_sock,
    loc: tuple[float, float],
):
    m = _new_node(nt, "ShaderNodeMix", f"{prefix}_MixN", loc)
    m.data_type = "VECTOR"
    v_ins = [s for s in m.inputs if s.enabled and s.type == "VECTOR"]
    v_outs = [s for s in m.outputs if s.enabled and s.type == "VECTOR"]
    if isinstance(fac_sock, bpy.types.NodeSocket):
        nt.links.new(fac_sock, m.inputs[0])
    else:
        m.inputs[0].default_value = float(fac_sock)
    nt.links.new(a_sock, v_ins[0])
    nt.links.new(b_sock, v_ins[1])
    norm = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_NormN", (loc[0] + 180, loc[1]))
    norm.operation = "NORMALIZE"
    nt.links.new(v_outs[0], norm.inputs[0])
    return norm.outputs["Vector"]


def _make_layer_bsdf(
    nt: bpy.types.NodeTree,
    name: str,
    pbr: _PBRSockets,
    contact_ao_sock: Optional[bpy.types.NodeSocket],
    contact_ao_amt: float,
    loc: tuple[float, float],
) -> bpy.types.NodeSocket:
    col_sock = pbr.color
    if contact_ao_sock is not None and contact_ao_amt > 0.001:
        col_sock = _mix_rgba(
            nt,
            f"{name}_CAO",
            contact_ao_amt,
            col_sock,
            contact_ao_sock,
            (loc[0] - 200, loc[1] + 80),
            blend_type="MULTIPLY",
        )
    bsdf = _new_node(nt, "ShaderNodeBsdfPrincipled", name, loc)
    nt.links.new(col_sock, bsdf.inputs["Base Color"])
    nt.links.new(pbr.rough, bsdf.inputs["Roughness"])
    nt.links.new(pbr.metal, bsdf.inputs["Metallic"])
    nt.links.new(pbr.normal, bsdf.inputs["Normal"])
    return bsdf.outputs["BSDF"]


def _mix_shader(
    nt: bpy.types.NodeTree,
    name: str,
    fac_sock,
    shader_a: bpy.types.NodeSocket,
    shader_b: bpy.types.NodeSocket,
    loc: tuple[float, float],
) -> bpy.types.NodeSocket:
    ms = _new_node(nt, "ShaderNodeMixShader", name, loc)
    if isinstance(fac_sock, bpy.types.NodeSocket):
        nt.links.new(fac_sock, ms.inputs["Fac"])
    else:
        ms.inputs["Fac"].default_value = float(fac_sock)
    nt.links.new(shader_a, ms.inputs[1])
    nt.links.new(shader_b, ms.inputs[2])
    return ms.outputs["Shader"]


def _combine_mask(
    nt: bpy.types.NodeTree,
    prefix: str,
    acc_sock: Optional[bpy.types.NodeSocket],
    new_sock: bpy.types.NodeSocket,
    op: str,
    loc: tuple[float, float],
) -> bpy.types.NodeSocket:
    op_l = op.lower()
    if acc_sock is None:
        if op_l == "subtract":
            inv = _new_node(nt, "ShaderNodeMath", f"{prefix}_InitSub", loc)
            inv.operation = "SUBTRACT"
            inv.use_clamp = True
            inv.inputs[0].default_value = 1.0
            nt.links.new(new_sock, inv.inputs[1])
            return inv.outputs["Value"]
        return new_sock

    n = _new_node(nt, "ShaderNodeMath", f"{prefix}_Comb", loc)
    if op_l == "add":
        n.operation = "MAXIMUM"
    elif op_l == "subtract":
        n.operation = "SUBTRACT"
    else:
        n.operation = "MULTIPLY"
    n.use_clamp = True
    nt.links.new(acc_sock, n.inputs[0])
    nt.links.new(new_sock, n.inputs[1])
    return n.outputs["Value"]


# ---------------------------------------------------------------------------
# Material, Volume, Mask, Adjust, and Decal builders
# ---------------------------------------------------------------------------


_SKIP_COPY_PROPS = frozenset(
    {
        "rna_type",
        "name",
        "label",
        "select",
        "location",
        "width",
        "height",
        "width_hidden",
        "dimensions",
        "bl_idname",
        "bl_label",
        "bl_description",
        "bl_icon",
        "bl_static_type",
        "bl_width_default",
        "bl_width_min",
        "bl_width_max",
        "bl_height_default",
        "bl_height_min",
        "bl_height_max",
        "type",
        "inputs",
        "outputs",
        "internal_links",
        "parent",
        "color",
        "use_custom_color",
        "hide",
        "mute",
        "show_options",
        "show_preview",
        "show_texture",
        "color_ramp",
        "mapping",
        "image_user",
        "texture_mapping",
        "color_mapping",
    }
)


def _copy_node_properties(src: bpy.types.Node, dst: bpy.types.Node) -> None:
    """Safely copy editable properties, ColorRamps, Curves, Images, and socket defaults from `src` to `dst`."""
    # Ensure structural props like data_type / node_tree copy before socket defaults
    for key in ("node_tree", "data_type", "operation", "blend_type", "interpolation_type", "mode", "space"):
        if hasattr(src, key) and hasattr(dst, key):
            try:
                setattr(dst, key, getattr(src, key))
            except Exception:
                pass

    for prop in src.bl_rna.properties:
        pid = prop.identifier
        if prop.is_readonly or pid in _SKIP_COPY_PROPS:
            continue
        try:
            setattr(dst, pid, getattr(src, pid))
        except Exception:
            pass

    if src.bl_idname == "ShaderNodeValToRGB":
        sr, dr = src.color_ramp, dst.color_ramp
        dr.color_mode = sr.color_mode
        dr.interpolation = sr.interpolation
        while len(dr.elements) > len(sr.elements):
            dr.elements.remove(dr.elements[-1])
        while len(dr.elements) < len(sr.elements):
            dr.elements.new(0.5)
        for se, de in zip(sr.elements, dr.elements):
            de.position = se.position
            de.color = tuple(se.color)

    if hasattr(src, "mapping") and hasattr(dst, "mapping") and hasattr(src.mapping, "curves"):
        try:
            for sc, dc in zip(src.mapping.curves, dst.mapping.curves):
                while len(dc.points) > len(sc.points):
                    dc.points.remove(dc.points[-1])
                while len(dc.points) < len(sc.points):
                    dc.points.new(0.5, 0.5)
                for sp, dp in zip(sc.points, dc.points):
                    dp.location = tuple(sp.location)
                    dp.handle_type = sp.handle_type
            dst.mapping.update()
        except Exception:
            pass

    for si, di in zip(src.inputs, dst.inputs):
        if hasattr(si, "default_value") and hasattr(di, "default_value"):
            try:
                val = si.default_value
                di.default_value = tuple(val) if hasattr(val, "__len__") else val
            except Exception:
                pass


def _build_blender_material_group(
    bmat: bpy.types.Material,
    proj: str,
    blend: float,
    bump_str: float,
) -> bpy.types.NodeTree:
    """Extract ANY Blender Principled BSDF material (downloaded PBR packs, procedural graphs, etc.)
    into a reusable ShaderNodeGroup outputting (Color, Roughness, Metallic, Normal, Height, AO)."""
    proj_l = proj.lower()
    is_cyl = proj_l in ("cylindrical", "cylinder", "tube")
    is_uv = proj_l == "uv"
    gname = f"_BSubSrc_{bmat.name}_{proj_l}"

    ng = bpy.data.node_groups.get(gname)
    if ng is None or ng.bl_idname != "ShaderNodeTree":
        ng = bpy.data.node_groups.new(name=gname, type="ShaderNodeTree")
    ng.nodes.clear()
    ng.interface.clear()

    ng.interface.new_socket(name="Vector", in_out="INPUT", socket_type="NodeSocketVector")
    ng.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Roughness", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Metallic", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Normal", in_out="OUTPUT", socket_type="NodeSocketVector")
    ng.interface.new_socket(name="Height", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="AO", in_out="OUTPUT", socket_type="NodeSocketFloat")

    g_in = ng.nodes.new("NodeGroupInput")
    g_in.location = (-1200, 0)
    g_out = ng.nodes.new("NodeGroupOutput")
    g_out.location = (800, 0)

    src_nt = bmat.node_tree
    src_bsdf = next((n for n in src_nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    src_disp = next((n for n in src_nt.nodes if n.bl_idname == "ShaderNodeDisplacement"), None)
    skip_nodes = {
        n
        for n in src_nt.nodes
        if n.bl_idname in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeDisplacement")
    }

    node_map: dict[bpy.types.Node, bpy.types.Node] = {}
    for sn in src_nt.nodes:
        if sn in skip_nodes:
            continue
        try:
            dn = ng.nodes.new(sn.bl_idname)
        except Exception:
            continue
        dn.name = sn.name
        dn.label = sn.label
        dn.location = tuple(sn.location)
        _copy_node_properties(sn, dn)
        node_map[sn] = dn

    # Recreate internal links
    for lk in src_nt.links:
        if lk.from_node in node_map and lk.to_node in node_map:
            fn = node_map[lk.from_node]
            tn = node_map[lk.to_node]
            fs_idx = list(lk.from_node.outputs).index(lk.from_socket)
            ts_idx = list(lk.to_node.inputs).index(lk.to_socket)
            if fs_idx < len(fn.outputs) and ts_idx < len(tn.inputs):
                ng.links.new(fn.outputs[fs_idx], tn.inputs[ts_idx])

    # In UV-free modes (triplanar / cylindrical), upgrade UV-driven TexImages cleanly to BOX / TUBE!
    if not is_uv:
        want_proj = "TUBE" if is_cyl else "BOX"
        # Redirect any links coming out of TexCoord.UV -> GroupInput.Vector
        for lk in list(ng.links):
            if lk.from_node.bl_idname == "ShaderNodeTexCoord" and lk.from_socket.name == "UV":
                to_sock = lk.to_socket
                ng.links.remove(lk)
                ng.links.new(g_in.outputs["Vector"], to_sock)

        for dn in ng.nodes:
            if dn.bl_idname == "ShaderNodeTexImage":
                dn.projection = want_proj
                if want_proj == "BOX":
                    dn.projection_blend = blend
                if not dn.inputs["Vector"].is_linked:
                    ng.links.new(g_in.outputs["Vector"], dn.inputs["Vector"])

    def _map_socket(src_sock: bpy.types.NodeSocket) -> Optional[bpy.types.NodeSocket]:
        if not src_sock.is_linked:
            return None
        lk = src_sock.links[0]
        if lk.from_node not in node_map:
            return None
        fn = node_map[lk.from_node]
        fs_idx = list(lk.from_node.outputs).index(lk.from_socket)
        return fn.outputs[fs_idx] if fs_idx < len(fn.outputs) else None

    # Wire outputs from Principled BSDF & Displacement
    geom = ng.nodes.new("ShaderNodeNewGeometry")
    geom.location = (360, -420)

    if src_bsdf is not None:
        c_sock = _map_socket(src_bsdf.inputs["Base Color"])
        if c_sock is not None:
            ng.links.new(c_sock, g_out.inputs["Color"])
        else:
            cn = ng.nodes.new("ShaderNodeRGB")
            cn.outputs[0].default_value = tuple(src_bsdf.inputs["Base Color"].default_value)
            ng.links.new(cn.outputs[0], g_out.inputs["Color"])

        r_sock = _map_socket(src_bsdf.inputs["Roughness"])
        if r_sock is not None:
            ng.links.new(r_sock, g_out.inputs["Roughness"])
        else:
            rn = ng.nodes.new("ShaderNodeValue")
            rn.outputs[0].default_value = float(src_bsdf.inputs["Roughness"].default_value)
            ng.links.new(rn.outputs[0], g_out.inputs["Roughness"])

        m_sock = _map_socket(src_bsdf.inputs["Metallic"])
        if m_sock is not None:
            ng.links.new(m_sock, g_out.inputs["Metallic"])
        else:
            mn = ng.nodes.new("ShaderNodeValue")
            mn.outputs[0].default_value = float(src_bsdf.inputs["Metallic"].default_value)
            ng.links.new(mn.outputs[0], g_out.inputs["Metallic"])

        h_sock = _map_socket(src_disp.inputs["Height"]) if src_disp is not None else None
        if h_sock is not None:
            ng.links.new(h_sock, g_out.inputs["Height"])
        else:
            hn = ng.nodes.new("ShaderNodeValue")
            hn.outputs[0].default_value = 0.5
            ng.links.new(hn.outputs[0], g_out.inputs["Height"])

        n_sock = _map_socket(src_bsdf.inputs["Normal"])
        # Tangent-space NormalMap breaks on 0-UV meshes; in UV-free modes, fall back to Height Bump or Geometry Normal
        if n_sock is not None and not is_uv and n_sock.node.bl_idname == "ShaderNodeNormalMap":
            if getattr(n_sock.node, "space", "TANGENT") == "TANGENT":
                if h_sock is not None:
                    bump = ng.nodes.new("ShaderNodeBump")
                    bump.inputs["Strength"].default_value = bump_str
                    bump.inputs["Distance"].default_value = 0.02
                    ng.links.new(h_sock, bump.inputs["Height"])
                    n_sock = bump.outputs["Normal"]
                else:
                    n_sock = geom.outputs["Normal"]
        ng.links.new(n_sock if n_sock is not None else geom.outputs["Normal"], g_out.inputs["Normal"])

    ao_v = ng.nodes.new("ShaderNodeValue")
    ao_v.outputs[0].default_value = 1.0
    ng.links.new(ao_v.outputs[0], g_out.inputs["AO"])
    return ng


def _build_material_sample(
    nt: bpy.types.NodeTree,
    prefix: str,
    resolved: dict,
    proj: str,
    axis: str,
    scale: float,
    blend: float,
    bump_str: float,
    height_offset: float,
    x0: float,
    y0: float,
    proj_empty: Optional[bpy.types.Object] = None,
) -> _PBRSockets:
    geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0 - 420))

    if resolved["kind"] == "bmat":
        # Universal Blender Material (downloaded PBR packs, custom Cycles/EEVEE node graphs, etc.)
        bmat = resolved["material"]
        src_ng = _build_blender_material_group(bmat, proj, blend, bump_str)
        proj_l = proj.lower()
        is_cyl = proj_l in ("cylindrical", "cylinder", "tube")
        is_uv = proj_l == "uv"
        sc = max(scale, 1e-4)

        tc = _new_node(nt, "ShaderNodeTexCoord", f"{prefix}_TC", (x0 - 420, y0))
        mp = _new_node(nt, "ShaderNodeMapping", f"{prefix}_Map", (x0 - 220, y0))
        mp.vector_type = "POINT"

        if is_cyl:
            if proj_empty is not None:
                tc.object = proj_empty
                sx, sy, sz = (
                    max(abs(float(proj_empty.scale.x)), 1e-4),
                    max(abs(float(proj_empty.scale.y)), 1e-4),
                    max(abs(float(proj_empty.scale.z)), 1e-4),
                )
            else:
                sx = sy = sz = 1.0
            nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
            mp.inputs["Location"].default_value = (0.5, 0.5, 0.0)
            ax = axis.lower()
            if ax == "x":
                mp.inputs["Scale"].default_value = (sx / sc, sy, sz)
                mp.inputs["Rotation"].default_value = (0.0, math.radians(90.0), 0.0)
            elif ax == "y":
                mp.inputs["Scale"].default_value = (sx, sy / sc, sz)
                mp.inputs["Rotation"].default_value = (math.radians(90.0), 0.0, 0.0)
            else:
                mp.inputs["Scale"].default_value = (sx, sy, sz / sc)
                mp.inputs["Rotation"].default_value = (0.0, 0.0, 0.0)
        elif is_uv:
            nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
            inv = 1.0 / sc
            mp.inputs["Scale"].default_value = (inv, inv, 1.0)
        else:
            nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])
            inv = 1.0 / sc
            mp.inputs["Scale"].default_value = (inv, inv, inv)

        grp = _new_node(nt, "ShaderNodeGroup", f"{prefix}_BMatGrp", (x0 + 80, y0))
        grp.node_tree = src_ng
        nt.links.new(mp.outputs["Vector"], grp.inputs["Vector"])

        h_out = grp.outputs["Height"]
        if abs(height_offset) > 1e-6:
            h_add = _new_node(nt, "ShaderNodeMath", f"{prefix}_HOff", (x0 + 300, y0 - 280))
            h_add.operation = "ADD"
            nt.links.new(h_out, h_add.inputs[0])
            h_add.inputs[1].default_value = height_offset
            h_out = h_add.outputs["Value"]

        return _PBRSockets(
            color=grp.outputs["Color"],
            rough=grp.outputs["Roughness"],
            metal=grp.outputs["Metallic"],
            normal=grp.outputs["Normal"],
            height=h_out,
            ao=grp.outputs["AO"],
        )

    if resolved["kind"] == "const":
        col_n = _new_node(nt, "ShaderNodeRGB", f"{prefix}_Color", (x0 + 200, y0 + 180))
        col_n.outputs[0].default_value = (*resolved["color"], 1.0)
        r_n = _new_node(nt, "ShaderNodeValue", f"{prefix}_Rough", (x0 + 200, y0 + 20))
        r_n.outputs[0].default_value = resolved["rough"]
        m_n = _new_node(nt, "ShaderNodeValue", f"{prefix}_Metal", (x0 + 200, y0 - 100))
        m_n.outputs[0].default_value = resolved["metal"]
        h_n = _new_node(nt, "ShaderNodeValue", f"{prefix}_Height", (x0 + 200, y0 - 220))
        h_n.outputs[0].default_value = 0.5 + height_offset
        ao_n = _new_node(nt, "ShaderNodeValue", f"{prefix}_AO", (x0 + 200, y0 - 320))
        ao_n.outputs[0].default_value = 1.0
        return _PBRSockets(
            color=col_n.outputs[0],
            rough=r_n.outputs[0],
            metal=m_n.outputs[0],
            normal=geom.outputs["Normal"],
            height=h_n.outputs[0],
            ao=ao_n.outputs[0],
        )

    proj_l = proj.lower()
    is_cyl = proj_l in ("cylindrical", "cylinder", "tube")
    is_uv = proj_l == "uv"

    tc = _new_node(nt, "ShaderNodeTexCoord", f"{prefix}_TC", (x0 - 420, y0))
    mp = _new_node(nt, "ShaderNodeMapping", f"{prefix}_Map", (x0 - 220, y0))
    mp.vector_type = "POINT"

    sc = max(scale, 1e-4)
    if is_cyl:
        if proj_empty is not None:
            tc.object = proj_empty
            sx, sy, sz = (
                max(abs(float(proj_empty.scale.x)), 1e-4),
                max(abs(float(proj_empty.scale.y)), 1e-4),
                max(abs(float(proj_empty.scale.z)), 1e-4),
            )
        else:
            sx = sy = sz = 1.0

        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        pitch = max(resolved["tile_h"] * sc, 1e-4)
        ax = axis.lower()
        mp.inputs["Location"].default_value = (0.5, 0.5, 0.0)
        if ax == "x":
            mp.inputs["Scale"].default_value = (sx / pitch, sy, sz)
            mp.inputs["Rotation"].default_value = (0.0, math.radians(90.0), 0.0)
        elif ax == "y":
            mp.inputs["Scale"].default_value = (sx, sy / pitch, sz)
            mp.inputs["Rotation"].default_value = (math.radians(90.0), 0.0, 0.0)
        else:
            mp.inputs["Scale"].default_value = (sx, sy, sz / pitch)
            mp.inputs["Rotation"].default_value = (0.0, 0.0, 0.0)
        tex_proj = "TUBE"
    elif is_uv:
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        inv = 1.0 / sc
        mp.inputs["Scale"].default_value = (inv, inv, 1.0)
        tex_proj = "FLAT"
    else:
        # Use World position for triplanar so multi-mesh assemblies align seamlessly across parts!
        nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])
        tw = resolved["tile_w"] * sc
        th = resolved["tile_h"] * sc
        mp.inputs["Scale"].default_value = (1.0 / tw, 1.0 / th, 1.0 / tw)
        tex_proj = "BOX"

    ext_mode = "REPEAT" if resolved.get("wrap_mode", "xy") != "none" else "EXTEND"

    def make_tex(sfx: str, img: bpy.types.Image, dy: float):
        t = _new_node(nt, "ShaderNodeTexImage", f"{prefix}_{sfx}", (x0 + 20, y0 + dy))
        t.image = img
        t.extension = ext_mode
        t.projection = tex_proj
        if tex_proj == "BOX":
            t.projection_blend = blend
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    t_alb = make_tex("Albedo", resolved["albedo"], 260)
    t_ao = make_tex("AO", resolved["ao"], 60)
    t_rgh = make_tex("Rough", resolved["rough"], -140)
    t_met = make_tex("Metal", resolved["metal"], -340)
    t_hgt = make_tex("Height", resolved["height"], -540)

    col_out = _mix_rgba(
        nt,
        f"{prefix}_AO",
        0.85,
        t_alb.outputs["Color"],
        t_ao.outputs["Color"],
        (x0 + 300, y0 + 220),
        blend_type="MULTIPLY",
    )

    if is_uv:
        t_nrm = make_tex("Normal", resolved["normal"], -740)
        nmap = _new_node(nt, "ShaderNodeNormalMap", f"{prefix}_NMap", (x0 + 300, y0 - 680))
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = bump_str
        nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
        norm_out = nmap.outputs["Normal"]
    else:
        bump = _new_node(nt, "ShaderNodeBump", f"{prefix}_Bump", (x0 + 300, y0 - 460))
        bump.inputs["Strength"].default_value = bump_str
        bump.inputs["Distance"].default_value = resolved["depth"] * max(sc, 0.1)
        nt.links.new(t_hgt.outputs["Color"], bump.inputs["Height"])
        norm_out = bump.outputs["Normal"]

    h_out = t_hgt.outputs["Color"]
    if abs(height_offset) > 1e-6:
        h_add = _new_node(nt, "ShaderNodeMath", f"{prefix}_HOff", (x0 + 300, y0 - 560))
        h_add.operation = "ADD"
        nt.links.new(h_out, h_add.inputs[0])
        h_add.inputs[1].default_value = height_offset
        h_out = h_add.outputs["Value"]

    return _PBRSockets(
        color=col_out,
        rough=t_rgh.outputs["Color"],
        metal=t_met.outputs["Color"],
        normal=norm_out,
        height=h_out,
        ao=t_ao.outputs["Color"],
    )


def _build_adjust_sample(
    nt: bpy.types.NodeTree,
    prefix: str,
    cur: _PBRSockets,
    adj: AdjustContent,
    x0: float,
    y0: float,
) -> _PBRSockets:
    """Create an HSV + Roughness/Metallic adjustment layer operating on the underlying `cur` PBR bundle."""
    hsv = _new_node(nt, "ShaderNodeHueSaturation", f"{prefix}_HSV", (x0, y0 + 200))
    hsv.inputs["Hue"].default_value = adj.hue
    hsv.inputs["Saturation"].default_value = adj.sat
    hsv.inputs["Value"].default_value = adj.val
    hsv.inputs["Fac"].default_value = 1.0
    nt.links.new(cur.color, hsv.inputs["Color"])
    col_out = hsv.outputs["Color"]

    r_out = cur.rough
    if abs(adj.rough_mul - 1.0) > 1e-4:
        rm = _new_node(nt, "ShaderNodeMath", f"{prefix}_RMul", (x0, y0 + 20))
        rm.operation = "MULTIPLY"
        rm.use_clamp = True
        nt.links.new(r_out, rm.inputs[0])
        rm.inputs[1].default_value = adj.rough_mul
        r_out = rm.outputs["Value"]
    if abs(adj.rough_add) > 1e-5:
        ra = _new_node(nt, "ShaderNodeMath", f"{prefix}_RAdd", (x0 + 180, y0 + 20))
        ra.operation = "ADD"
        ra.use_clamp = True
        nt.links.new(r_out, ra.inputs[0])
        ra.inputs[1].default_value = adj.rough_add
        r_out = ra.outputs["Value"]

    m_out = cur.metal
    if abs(adj.metal_add) > 1e-5:
        ma = _new_node(nt, "ShaderNodeMath", f"{prefix}_MAdd", (x0 + 180, y0 - 120))
        ma.operation = "ADD"
        ma.use_clamp = True
        nt.links.new(m_out, ma.inputs[0])
        ma.inputs[1].default_value = adj.metal_add
        m_out = ma.outputs["Value"]

    return _PBRSockets(
        color=col_out,
        rough=r_out,
        metal=m_out,
        normal=cur.normal,
        height=cur.height,
        ao=cur.ao,
    )


def _build_volume_mask(
    nt: bpy.types.NodeTree,
    prefix: str,
    vol: VolumeSpec,
    empty_obj: bpy.types.Object,
    x0: float,
    y0: float,
    extra_invert: bool = False,
    feather_override: Optional[float] = None,
) -> bpy.types.NodeSocket:
    tc = _new_node(nt, "ShaderNodeTexCoord", f"{prefix}_TC", (x0, y0))
    tc.object = empty_obj
    p_sock = tc.outputs["Object"]

    shape = vol.shape.lower()
    metric_sdf = False
    if shape == "box":
        metric_sdf = True
        sx, sy, sz = (
            max(abs(float(empty_obj.scale.x)), 1e-4),
            max(abs(float(empty_obj.scale.y)), 1e-4),
            max(abs(float(empty_obj.scale.z)), 1e-4),
        )
        v_abs = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Abs", (x0 + 180, y0))
        v_abs.operation = "ABSOLUTE"
        nt.links.new(p_sock, v_abs.inputs[0])

        v_sub1 = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Sub1", (x0 + 340, y0))
        v_sub1.operation = "SUBTRACT"
        nt.links.new(v_abs.outputs["Vector"], v_sub1.inputs[0])
        v_sub1.inputs[1].default_value = (1.0, 1.0, 1.0)

        v_mul = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_ToMeters", (x0 + 500, y0))
        v_mul.operation = "MULTIPLY"
        nt.links.new(v_sub1.outputs["Vector"], v_mul.inputs[0])
        v_mul.inputs[1].default_value = (sx, sy, sz)

        sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_Sep", (x0 + 660, y0))
        nt.links.new(v_mul.outputs["Vector"], sep.inputs["Vector"])

        m_xy = _new_node(nt, "ShaderNodeMath", f"{prefix}_MaxXY", (x0 + 820, y0 + 40))
        m_xy.operation = "MAXIMUM"
        nt.links.new(sep.outputs["X"], m_xy.inputs[0])
        nt.links.new(sep.outputs["Y"], m_xy.inputs[1])

        m_xyz = _new_node(nt, "ShaderNodeMath", f"{prefix}_SDF", (x0 + 980, y0))
        m_xyz.operation = "MAXIMUM"
        nt.links.new(m_xy.outputs["Value"], m_xyz.inputs[0])
        nt.links.new(sep.outputs["Z"], m_xyz.inputs[1])
        sdf_sock = m_xyz.outputs["Value"]

    elif shape == "sphere":
        v_len = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Len", (x0 + 220, y0))
        v_len.operation = "LENGTH"
        nt.links.new(p_sock, v_len.inputs[0])

        sdf_n = _new_node(nt, "ShaderNodeMath", f"{prefix}_SDF", (x0 + 440, y0))
        sdf_n.operation = "SUBTRACT"
        nt.links.new(v_len.outputs["Value"], sdf_n.inputs[0])
        sdf_n.inputs[1].default_value = 1.0
        sdf_sock = sdf_n.outputs["Value"]

    elif shape == "cylinder":
        sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_Sep", (x0 + 180, y0))
        nt.links.new(p_sock, sep.inputs["Vector"])

        c_xy = _new_node(nt, "ShaderNodeCombineXYZ", f"{prefix}_XY", (x0 + 350, y0 + 60))
        nt.links.new(sep.outputs["X"], c_xy.inputs["X"])
        nt.links.new(sep.outputs["Y"], c_xy.inputs["Y"])

        len_xy = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Rad", (x0 + 520, y0 + 60))
        len_xy.operation = "LENGTH"
        nt.links.new(c_xy.outputs["Vector"], len_xy.inputs[0])

        abs_z = _new_node(nt, "ShaderNodeMath", f"{prefix}_AbsZ", (x0 + 520, y0 - 80))
        abs_z.operation = "ABSOLUTE"
        nt.links.new(sep.outputs["Z"], abs_z.inputs[0])

        mx = _new_node(nt, "ShaderNodeMath", f"{prefix}_Max", (x0 + 690, y0))
        mx.operation = "MAXIMUM"
        nt.links.new(len_xy.outputs["Value"], mx.inputs[0])
        nt.links.new(abs_z.outputs["Value"], mx.inputs[1])

        sdf_n = _new_node(nt, "ShaderNodeMath", f"{prefix}_SDF", (x0 + 850, y0))
        sdf_n.operation = "SUBTRACT"
        nt.links.new(mx.outputs["Value"], sdf_n.inputs[0])
        sdf_n.inputs[1].default_value = 1.0
        sdf_sock = sdf_n.outputs["Value"]

    elif shape == "capsule":
        sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_Sep", (x0 + 180, y0))
        nt.links.new(p_sock, sep.inputs["Vector"])

        c_xy = _new_node(nt, "ShaderNodeCombineXYZ", f"{prefix}_XY", (x0 + 340, y0 + 80))
        nt.links.new(sep.outputs["X"], c_xy.inputs["X"])
        nt.links.new(sep.outputs["Y"], c_xy.inputs["Y"])

        len_xy = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Rad", (x0 + 500, y0 + 80))
        len_xy.operation = "LENGTH"
        nt.links.new(c_xy.outputs["Vector"], len_xy.inputs[0])

        abs_z = _new_node(nt, "ShaderNodeMath", f"{prefix}_AbsZ", (x0 + 340, y0 - 80))
        abs_z.operation = "ABSOLUTE"
        nt.links.new(sep.outputs["Z"], abs_z.inputs[0])

        sx, sy, sz = empty_obj.scale
        cap_r = min(max(sx, sy) / max(sz, 1e-4), 0.95)
        cap_half = max(1.0 - cap_r, 0.05)

        dz_mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_CapZ", (x0 + 500, y0 - 80))
        dz_mr.clamp = True
        dz_mr.inputs["From Min"].default_value = cap_half
        dz_mr.inputs["From Max"].default_value = 1.0
        dz_mr.inputs["To Min"].default_value = 0.0
        dz_mr.inputs["To Max"].default_value = 1.0
        nt.links.new(abs_z.outputs["Value"], dz_mr.inputs["Value"])

        comb_d = _new_node(nt, "ShaderNodeCombineXYZ", f"{prefix}_CombD", (x0 + 680, y0))
        nt.links.new(len_xy.outputs["Value"], comb_d.inputs["X"])
        nt.links.new(dz_mr.outputs["Result"], comb_d.inputs["Y"])

        d_len = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_DLen", (x0 + 840, y0))
        d_len.operation = "LENGTH"
        nt.links.new(comb_d.outputs["Vector"], d_len.inputs[0])

        sdf_n = _new_node(nt, "ShaderNodeMath", f"{prefix}_SDF", (x0 + 1000, y0))
        sdf_n.operation = "SUBTRACT"
        nt.links.new(d_len.outputs["Value"], sdf_n.inputs[0])
        sdf_n.inputs[1].default_value = 1.0
        sdf_sock = sdf_n.outputs["Value"]

    else:  # plane (half-space p.z >= 0)
        sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_Sep", (x0 + 180, y0))
        nt.links.new(p_sock, sep.inputs["Vector"])
        neg = _new_node(nt, "ShaderNodeMath", f"{prefix}_SDF", (x0 + 360, y0))
        neg.operation = "MULTIPLY"
        nt.links.new(sep.outputs["Z"], neg.inputs[0])
        neg.inputs[1].default_value = -1.0
        sdf_sock = neg.outputs["Value"]

    avg_half = max((abs(empty_obj.scale[0]) + abs(empty_obj.scale[1]) + abs(empty_obj.scale[2])) / 3.0, 1e-4)
    if vol.noise > 1e-4:
        tc_obj = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_NoiseGeom", (x0 + 520, y0 - 240))
        n_tex = _new_node(nt, "ShaderNodeTexNoise", f"{prefix}_Noise", (x0 + 700, y0 - 240))
        n_tex.inputs["Scale"].default_value = vol.noise_scale
        n_tex.inputs["Detail"].default_value = 5.0
        nt.links.new(tc_obj.outputs["Position"], n_tex.inputs["Vector"])

        noise_amp = vol.noise * (avg_half if metric_sdf else 1.0)
        n_map = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_NoiseAmt", (x0 + 880, y0 - 240))
        n_map.clamp = False
        n_map.inputs["From Min"].default_value = 0.0
        n_map.inputs["From Max"].default_value = 1.0
        n_map.inputs["To Min"].default_value = -noise_amp
        n_map.inputs["To Max"].default_value = noise_amp
        nt.links.new(n_tex.outputs["Fac"], n_map.inputs["Value"])

        sdf_add = _new_node(nt, "ShaderNodeMath", f"{prefix}_SDFWarp", (x0 + 1060, y0))
        sdf_add.operation = "ADD"
        nt.links.new(sdf_sock, sdf_add.inputs[0])
        nt.links.new(n_map.outputs["Result"], sdf_add.inputs[1])
        sdf_sock = sdf_add.outputs["Value"]

    eff_feather = max(float(vol.feather if feather_override is None else feather_override), 0.0)
    f_width = max(eff_feather, 1e-5) if metric_sdf else max(eff_feather / avg_half, 1e-4)
    invert = bool(vol.invert) ^ bool(extra_invert)

    mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Mask", (x0 + 1220, y0))
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    # Strictly inward from the wireframe (sdf = 0 at wireframe face -> 0.0 outside, 1.0 inside by feather)
    mr.inputs["From Min"].default_value = -f_width
    mr.inputs["From Max"].default_value = 0.0
    mr.inputs["To Min"].default_value = 0.0 if invert else 1.0
    mr.inputs["To Max"].default_value = 1.0 if invert else 0.0
    nt.links.new(sdf_sock, mr.inputs["Value"])
    return mr.outputs["Result"]


def _resolve_grunge_mask_image(sm: MaskTermSpec, res: int) -> bpy.types.Image:
    """Compile a seamless Rust `grunge` texture on the fly for UV-free Triplanar mask projection."""
    style = sm.style if sm.style in ("smudges", "scratches", "water_stains", "streaks", "dirt") else "dirt"
    g_res = min(max(int(res), 256), 1024)
    dsl = (
        f"bsub grunge_{style} res={g_res} tile=1,1 depth=0.05 wrap=xy normal=gl seed={sm.seed}\n"
        f"g = grunge {style} scale={sm.scale:.4g} balance={sm.balance:.3g} "
        f"contrast={sm.contrast:.3g} detail={sm.detail:.3g} seed={sm.seed}\n"
        f"out albedo=g height=g rough=g metal=0 ao=1\n"
    )
    key = f"__grunge_{style}_{sm.scale:.2f}_{sm.balance:.2f}_{sm.contrast:.2f}_{sm.detail:.2f}_{sm.seed}"
    eng = get_session(key)
    stats = eng.eval_dsl(dsl, res_override=g_res)
    import zlib

    h4 = zlib.crc32(key.encode("utf-8")) & 0xFFFF
    img_name = f"BSub_Mask_{style}_{sm.seed}_{h4:04x}"
    return upload_channel_to_image(eng, "@height", img_name, stats.width, stats.height, is_color=False)


def _apply_mask_range_and_weight(
    nt: bpy.types.NodeTree,
    prefix: str,
    raw_sock: bpy.types.NodeSocket,
    sm: MaskTermSpec,
    x0: float,
    y0: float,
) -> bpy.types.NodeSocket:
    """Apply per-mask `out_min..out_max` range and `weight` (0..1) cleanly based on `sm.op`."""
    sock = raw_sock
    if abs(sm.out_min) > 1e-4 or abs(sm.out_max - 1.0) > 1e-4:
        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_OutRng", (x0, y0))
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = sm.out_min
        mr.inputs["To Max"].default_value = sm.out_max
        nt.links.new(sock, mr.inputs["Value"])
        sock = mr.outputs["Result"]
        x0 += 180

    w = max(0.0, min(1.0, float(sm.weight)))
    if abs(w - 1.0) > 1e-4:
        if sm.op == "intersect":
            # Blend between 1.0 (no attenuation) and mask by `weight`
            sock = _mix_float(nt, f"{prefix}_WInt", w, 1.0, sock, (x0, y0))
        else:
            mul = _new_node(nt, "ShaderNodeMath", f"{prefix}_W", (x0, y0))
            mul.operation = "MULTIPLY"
            mul.use_clamp = True
            nt.links.new(sock, mul.inputs[0])
            mul.inputs[1].default_value = w
            sock = mul.outputs["Value"]
    return sock


def _build_mask_term(
    nt: bpy.types.NodeTree,
    prefix: str,
    sm: MaskTermSpec,
    x0: float,
    y0: float,
    res: int = 1024,
    search_dirs: Optional[list[Path]] = None,
    mat_cache: Optional[dict[str, dict]] = None,
) -> bpy.types.NodeSocket:
    kind = sm.kind.lower()
    raw_sock: bpy.types.NodeSocket

    if kind == "grunge":
        img = _resolve_grunge_mask_image(sm, res)
        geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0))
        mp = _new_node(nt, "ShaderNodeMapping", f"{prefix}_Map", (x0 + 180, y0))
        inv_t = 1.0 / max(sm.tile, 1e-4)
        mp.inputs["Scale"].default_value = (inv_t, inv_t, inv_t)
        nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])

        t = _new_node(nt, "ShaderNodeTexImage", f"{prefix}_GrungeTex", (x0 + 380, y0))
        t.image = img
        t.extension = "REPEAT"
        t.projection = "BOX"
        t.projection_blend = sm.blend
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])

        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Remap", (x0 + 660, y0))
        mr.clamp = True
        mr.inputs["From Min"].default_value = max(0.0, -sm.bias)
        mr.inputs["From Max"].default_value = min(1.0, 1.0 - sm.bias) if sm.bias > 0 else 1.0
        mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
        mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
        nt.links.new(t.outputs["Color"], mr.inputs["Value"])
        raw_sock = mr.outputs["Result"]
        return _apply_mask_range_and_weight(nt, prefix, raw_sock, sm, x0 + 860, y0)

    if kind == "tex":
        if not sm.source:
            raise ValueError(f"Mask '{prefix}' of kind 'tex' requires a source image or .bsub")
        img, _ = _resolve_decal_image(sm.source, sm.channel or "@height", res, search_dirs or [], mat_cache=mat_cache)
        geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0))
        mp = _new_node(nt, "ShaderNodeMapping", f"{prefix}_Map", (x0 + 180, y0))
        inv_t = 1.0 / max(sm.tile, 1e-4)
        mp.inputs["Scale"].default_value = (inv_t, inv_t, inv_t)
        nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])

        t = _new_node(nt, "ShaderNodeTexImage", f"{prefix}_MaskTex", (x0 + 380, y0))
        t.image = img
        t.extension = "REPEAT"
        t.projection = "BOX"
        t.projection_blend = sm.blend
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])

        bw = _new_node(nt, "ShaderNodeRGBToBW", f"{prefix}_BW", (x0 + 640, y0))
        nt.links.new(t.outputs["Color"], bw.inputs["Color"])

        half = 0.5 / max(sm.contrast, 0.1)
        center = 0.5 - sm.bias * 0.5
        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Remap", (x0 + 800, y0))
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        mr.inputs["From Min"].default_value = center - half
        mr.inputs["From Max"].default_value = center + half
        mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
        mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
        nt.links.new(bw.outputs["Val"], mr.inputs["Value"])
        raw_sock = mr.outputs["Result"]
        return _apply_mask_range_and_weight(nt, prefix, raw_sock, sm, x0 + 980, y0)

    if kind == "edge_wear":
        geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0 + 80))
        bev = _new_node(nt, "ShaderNodeBevel", f"{prefix}_Bevel", (x0, y0 - 80))
        bev.samples = 8
        bev.inputs["Radius"].default_value = max(sm.radius, 1e-4)

        # DISTANCE(Normal, BevelNormal) = 2*sin(theta/2) is linear in angle (8x more responsive
        # on chamfered / weighted-normal bevels than 1 - dot(N, B) which vanishes quadratically!)
        dist_n = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Dist", (x0 + 220, y0))
        dist_n.operation = "DISTANCE"
        nt.links.new(geom.outputs["Normal"], dist_n.inputs[0])
        nt.links.new(bev.outputs["Normal"], dist_n.inputs[1])

        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Remap", (x0 + 460, y0))
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        mr.inputs["From Min"].default_value = max(0.0, sm.bias)
        mr.inputs["From Max"].default_value = max(0.02, 0.55 / max(sm.contrast, 0.1))
        mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
        mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
        nt.links.new(dist_n.outputs["Value"], mr.inputs["Value"])
        return _apply_mask_range_and_weight(nt, prefix, mr.outputs["Result"], sm, x0 + 660, y0)

    if kind in ("cavity", "convexity"):
        ao = _new_node(nt, "ShaderNodeAmbientOcclusion", f"{prefix}_AO", (x0, y0))
        ao.samples = 16
        ao.only_local = False
        ao.inside = kind == "convexity"
        ao.inputs["Distance"].default_value = max(sm.dist, 1e-4)

        inv = _new_node(nt, "ShaderNodeMath", f"{prefix}_InvAO", (x0 + 220, y0))
        inv.operation = "SUBTRACT"
        inv.use_clamp = True
        inv.inputs[0].default_value = 1.0
        nt.links.new(ao.outputs["AO"], inv.inputs[1])

        pw = _new_node(nt, "ShaderNodeMath", f"{prefix}_Pow", (x0 + 400, y0))
        pw.operation = "POWER"
        pw.use_clamp = True
        nt.links.new(inv.outputs["Value"], pw.inputs[0])
        pw.inputs[1].default_value = max(sm.contrast, 0.1)

        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Remap", (x0 + 580, y0))
        mr.clamp = True
        mr.inputs["From Min"].default_value = max(0.0, sm.bias)
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
        mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
        nt.links.new(pw.outputs["Value"], mr.inputs["Value"])
        return _apply_mask_range_and_weight(nt, prefix, mr.outputs["Result"], sm, x0 + 760, y0)

    if kind == "slope":
        geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0))
        sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_SepN", (x0 + 200, y0))
        nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])

        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Slope", (x0 + 400, y0))
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        mr.inputs["From Min"].default_value = sm.min_val
        mr.inputs["From Max"].default_value = sm.max_val if sm.max_val != sm.min_val else sm.min_val + 0.01
        mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
        mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        return _apply_mask_range_and_weight(nt, prefix, mr.outputs["Result"], sm, x0 + 600, y0)

    if kind == "height":
        if sm.space == "world":
            src = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0))
            vec_sock = src.outputs["Position"]
        else:
            src = _new_node(nt, "ShaderNodeTexCoord", f"{prefix}_TC", (x0, y0))
            vec_sock = src.outputs["Object"]
        sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_SepP", (x0 + 200, y0))
        nt.links.new(vec_sock, sep.inputs["Vector"])

        mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Height", (x0 + 400, y0))
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        mr.inputs["From Min"].default_value = sm.min_val
        mr.inputs["From Max"].default_value = sm.max_val if sm.max_val != sm.min_val else sm.min_val + 0.01
        mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
        mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        return _apply_mask_range_and_weight(nt, prefix, mr.outputs["Result"], sm, x0 + 600, y0)

    # 3D procedural noise breakup (World position -> seamless across parts).
    # Blender's Perlin TexNoise Fac clusters in ~[0.30, 0.70], so scale half-range accordingly.
    geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0, y0))
    ns = _new_node(nt, "ShaderNodeTexNoise", f"{prefix}_Noise", (x0 + 200, y0))
    ns.inputs["Scale"].default_value = max(sm.scale, 0.01)
    ns.inputs["Detail"].default_value = sm.detail
    ns.inputs["Roughness"].default_value = 0.62
    nt.links.new(geom.outputs["Position"], ns.inputs["Vector"])

    half = 0.20 / max(sm.contrast, 0.1)
    center = 0.5 - sm.bias * 0.22
    mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_Remap", (x0 + 420, y0))
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    mr.inputs["From Min"].default_value = center - half
    mr.inputs["From Max"].default_value = center + half
    mr.inputs["To Min"].default_value = 1.0 if sm.invert else 0.0
    mr.inputs["To Max"].default_value = 0.0 if sm.invert else 1.0
    nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
    return _apply_mask_range_and_weight(nt, prefix, mr.outputs["Result"], sm, x0 + 620, y0)


@dataclass
class _DualTrackPBR:
    """Separates Dielectric and Conductor (Metal) parameter tracks across unlimited layers,
    compiling to ONLY 2 Principled BSDFs at the output (<=24 Cycles closures, zero white halos!)."""

    d_col: bpy.types.NodeSocket
    d_rough: bpy.types.NodeSocket
    d_norm: bpy.types.NodeSocket
    m_col: bpy.types.NodeSocket
    m_rough: bpy.types.NodeSocket
    m_norm: bpy.types.NodeSocket
    metal: bpy.types.NodeSocket
    height: bpy.types.NodeSocket
    ao: bpy.types.NodeSocket

    @classmethod
    def from_pbr(cls, p: _PBRSockets) -> "_DualTrackPBR":
        return cls(
            d_col=p.color,
            d_rough=p.rough,
            d_norm=p.normal,
            m_col=p.color,
            m_rough=p.rough,
            m_norm=p.normal,
            metal=p.metal,
            height=p.height,
            ao=p.ao,
        )


def _compute_track_fac(
    nt: bpy.types.NodeTree,
    prefix: str,
    fac: bpy.types.NodeSocket,
    base_w_sock: bpy.types.NodeSocket,
    top_w_sock: bpy.types.NodeSocket,
    x0: float,
    y0: float,
) -> bpy.types.NodeSocket:
    """Compute normalized track mix weight: (fac * top_w) / max(fac * top_w + (1 - fac) * base_w, 1e-5)."""
    one_f = _new_node(nt, "ShaderNodeMath", f"{prefix}_1f", (x0, y0 + 60))
    one_f.operation = "SUBTRACT"
    one_f.use_clamp = True
    one_f.inputs[0].default_value = 1.0
    nt.links.new(fac, one_f.inputs[1])

    wb = _new_node(nt, "ShaderNodeMath", f"{prefix}_wb", (x0 + 140, y0 + 60))
    wb.operation = "MULTIPLY"
    nt.links.new(one_f.outputs["Value"], wb.inputs[0])
    nt.links.new(base_w_sock, wb.inputs[1])

    wt = _new_node(nt, "ShaderNodeMath", f"{prefix}_wt", (x0 + 140, y0 - 40))
    wt.operation = "MULTIPLY"
    nt.links.new(fac, wt.inputs[0])
    nt.links.new(top_w_sock, wt.inputs[1])

    denom = _new_node(nt, "ShaderNodeMath", f"{prefix}_sum", (x0 + 280, y0 + 20))
    denom.operation = "ADD"
    nt.links.new(wb.outputs["Value"], denom.inputs[0])
    nt.links.new(wt.outputs["Value"], denom.inputs[1])

    safe_d = _new_node(nt, "ShaderNodeMath", f"{prefix}_safe", (x0 + 420, y0 + 20))
    safe_d.operation = "MAXIMUM"
    nt.links.new(denom.outputs["Value"], safe_d.inputs[0])
    safe_d.inputs[1].default_value = 1e-5

    div = _new_node(nt, "ShaderNodeMath", f"{prefix}_fac", (x0 + 560, y0))
    div.operation = "DIVIDE"
    div.use_clamp = True
    nt.links.new(wt.outputs["Value"], div.inputs[0])
    nt.links.new(safe_d.outputs["Value"], div.inputs[1])
    return div.outputs["Value"]


_BLEND_MODE_MAP = {
    "normal": "MIX",
    "mix": "MIX",
    "multiply": "MULTIPLY",
    "mul": "MULTIPLY",
    "screen": "SCREEN",
    "overlay": "OVERLAY",
    "soft_light": "SOFT_LIGHT",
    "add": "ADD",
    "darken": "DARKEN",
    "lighten": "LIGHTEN",
}


def _blend_dual_pbr(
    nt: bpy.types.NodeTree,
    prefix: str,
    base: _DualTrackPBR,
    top: _PBRSockets,
    fac_sock: Optional[bpy.types.NodeSocket],
    influence: float,
    height_blend: float,
    x0: float,
    y0: float,
    blend_mode: str = "normal",
) -> _DualTrackPBR:
    """Blend a Fill/Decal `_PBRSockets` onto `_DualTrackPBR` keeping Dielectric and Metal tracks pure."""
    if fac_sock is None:
        fac_v = _new_node(nt, "ShaderNodeValue", f"{prefix}_Inf", (x0, y0 + 260))
        fac_v.outputs[0].default_value = max(0.0, min(1.0, influence))
        fac = fac_v.outputs[0]
    elif abs(influence - 1.0) > 1e-4:
        mul = _new_node(nt, "ShaderNodeMath", f"{prefix}_Inf", (x0, y0 + 260))
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        nt.links.new(fac_sock, mul.inputs[0])
        mul.inputs[1].default_value = max(0.0, min(1.0, influence))
        fac = mul.outputs["Value"]
    else:
        fac = fac_sock

    if height_blend > 1e-4:
        dh = _new_node(nt, "ShaderNodeMath", f"{prefix}_dH", (x0 + 140, y0 + 420))
        dh.operation = "SUBTRACT"
        nt.links.new(top.height, dh.inputs[0])
        nt.links.new(base.height, dh.inputs[1])

        one_m = _new_node(nt, "ShaderNodeMath", f"{prefix}_1m", (x0 + 140, y0 + 300))
        one_m.operation = "SUBTRACT"
        one_m.inputs[0].default_value = 1.0
        nt.links.new(fac, one_m.inputs[1])

        m1m = _new_node(nt, "ShaderNodeMath", f"{prefix}_m1m", (x0 + 300, y0 + 320))
        m1m.operation = "MULTIPLY"
        nt.links.new(fac, m1m.inputs[0])
        nt.links.new(one_m.outputs["Value"], m1m.inputs[1])

        w_hb = _new_node(nt, "ShaderNodeMath", f"{prefix}_wHB", (x0 + 460, y0 + 380))
        w_hb.operation = "MULTIPLY"
        nt.links.new(dh.outputs["Value"], w_hb.inputs[0])
        w_hb.inputs[1].default_value = height_blend * 4.0

        delta = _new_node(nt, "ShaderNodeMath", f"{prefix}_Delta", (x0 + 620, y0 + 360))
        delta.operation = "MULTIPLY"
        nt.links.new(w_hb.outputs["Value"], delta.inputs[0])
        nt.links.new(m1m.outputs["Value"], delta.inputs[1])

        m_hb = _new_node(nt, "ShaderNodeMath", f"{prefix}_mHB", (x0 + 780, y0 + 320))
        m_hb.operation = "ADD"
        m_hb.use_clamp = True
        nt.links.new(fac, m_hb.inputs[0])
        nt.links.new(delta.outputs["Value"], m_hb.inputs[1])
        fac = m_hb.outputs["Value"]
        x0 += 840

    # Dielectric weights: (1 - base.metal) vs (1 - top.metal)
    base_dw = _new_node(nt, "ShaderNodeMath", f"{prefix}_BaseDW", (x0, y0 + 120))
    base_dw.operation = "SUBTRACT"
    base_dw.use_clamp = True
    base_dw.inputs[0].default_value = 1.0
    nt.links.new(base.metal, base_dw.inputs[1])

    top_dw = _new_node(nt, "ShaderNodeMath", f"{prefix}_TopDW", (x0, y0 + 20))
    top_dw.operation = "SUBTRACT"
    top_dw.use_clamp = True
    top_dw.inputs[0].default_value = 1.0
    nt.links.new(top.metal, top_dw.inputs[1])

    fac_d = _compute_track_fac(nt, f"{prefix}_FD", fac, base_dw.outputs["Value"], top_dw.outputs["Value"], x0 + 140, y0 + 100)
    fac_m = _compute_track_fac(nt, f"{prefix}_FM", fac, base.metal, top.metal, x0 + 140, y0 - 140)

    bt = _BLEND_MODE_MAP.get(blend_mode.lower(), "MIX")
    bx = x0 + 820
    if bt == "MIX":
        d_col = _mix_rgba(nt, f"{prefix}_DC", fac_d, base.d_col, top.color, (bx, y0 + 260), blend_type="MIX")
        m_col = _mix_rgba(nt, f"{prefix}_MC", fac_m, base.m_col, top.color, (bx, y0 - 180), blend_type="MIX")
    else:
        # Non-normal blend modes (Multiply, Screen, Overlay, Soft Light, Add, Darken, Lighten)
        # apply uniformly to color across BOTH Dielectric & Metal tracks by `fac`!
        d_col = _mix_rgba(nt, f"{prefix}_DC", fac, base.d_col, top.color, (bx, y0 + 260), blend_type=bt)
        m_col = _mix_rgba(nt, f"{prefix}_MC", fac, base.m_col, top.color, (bx, y0 - 180), blend_type=bt)
    d_rgh = _mix_float(nt, f"{prefix}_DR", fac_d, base.d_rough, top.rough, (bx, y0 + 120))
    d_nrm = _mix_normal(nt, f"{prefix}_DN", fac_d, base.d_norm, top.normal, (bx, y0 - 20))

    m_rgh = _mix_float(nt, f"{prefix}_MR", fac_m, base.m_rough, top.rough, (bx, y0 - 320))
    m_nrm = _mix_normal(nt, f"{prefix}_MN", fac_m, base.m_norm, top.normal, (bx, y0 - 460))

    met = _mix_float(nt, f"{prefix}_M", fac, base.metal, top.metal, (bx, y0 - 600))
    hgt = _mix_float(nt, f"{prefix}_H", fac, base.height, top.height, (bx, y0 - 720), clamp_result=False)
    ao = _mix_float(nt, f"{prefix}_AO", fac, base.ao, top.ao, (bx, y0 - 840))

    return _DualTrackPBR(
        d_col=d_col,
        d_rough=d_rgh,
        d_norm=d_nrm,
        m_col=m_col,
        m_rough=m_rgh,
        m_norm=m_nrm,
        metal=met,
        height=hgt,
        ao=ao,
    )


def _apply_adjust_dual(
    nt: bpy.types.NodeTree,
    prefix: str,
    base: _DualTrackPBR,
    adj: AdjustContent,
    fac_sock: Optional[bpy.types.NodeSocket],
    influence: float,
    x0: float,
    y0: float,
) -> _DualTrackPBR:
    """Apply an HSV + Roughness/Metallic adjustment layer cleanly to BOTH Dielectric and Metal tracks."""
    if fac_sock is None:
        fv = _new_node(nt, "ShaderNodeValue", f"{prefix}_Inf", (x0, y0 + 240))
        fv.outputs[0].default_value = max(0.0, min(1.0, influence))
        fac = fv.outputs[0]
    elif abs(influence - 1.0) > 1e-4:
        mul = _new_node(nt, "ShaderNodeMath", f"{prefix}_Inf", (x0, y0 + 240))
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        nt.links.new(fac_sock, mul.inputs[0])
        mul.inputs[1].default_value = max(0.0, min(1.0, influence))
        fac = mul.outputs["Value"]
    else:
        fac = fac_sock

    def shift_col(sfx: str, col_sock: bpy.types.NodeSocket, yy: float):
        hsv = _new_node(nt, "ShaderNodeHueSaturation", f"{prefix}_{sfx}_HSV", (x0 + 200, yy))
        hsv.inputs["Hue"].default_value = adj.hue
        hsv.inputs["Saturation"].default_value = adj.sat
        hsv.inputs["Value"].default_value = adj.val
        nt.links.new(fac, hsv.inputs["Fac"])
        nt.links.new(col_sock, hsv.inputs["Color"])
        return hsv.outputs["Color"]

    def shift_rough(sfx: str, r_sock: bpy.types.NodeSocket, yy: float):
        target_r = r_sock
        if abs(adj.rough_mul - 1.0) > 1e-4:
            rm = _new_node(nt, "ShaderNodeMath", f"{prefix}_{sfx}_RMul", (x0 + 200, yy))
            rm.operation = "MULTIPLY"
            rm.use_clamp = True
            nt.links.new(target_r, rm.inputs[0])
            rm.inputs[1].default_value = adj.rough_mul
            target_r = rm.outputs["Value"]
        if abs(adj.rough_add) > 1e-5:
            ra = _new_node(nt, "ShaderNodeMath", f"{prefix}_{sfx}_RAdd", (x0 + 360, yy))
            ra.operation = "ADD"
            ra.use_clamp = True
            nt.links.new(target_r, ra.inputs[0])
            ra.inputs[1].default_value = adj.rough_add
            target_r = ra.outputs["Value"]
        if target_r is r_sock:
            return r_sock
        return _mix_float(nt, f"{prefix}_{sfx}_RMix", fac, r_sock, target_r, (x0 + 540, yy))

    d_col = shift_col("D", base.d_col, y0 + 200)
    m_col = shift_col("M", base.m_col, y0 + 20)
    d_rgh = shift_rough("D", base.d_rough, y0 - 160)
    m_rgh = shift_rough("M", base.m_rough, y0 - 300)

    met = base.metal
    if abs(adj.metal_add) > 1e-5:
        ma = _new_node(nt, "ShaderNodeMath", f"{prefix}_MAdd", (x0 + 360, y0 - 440))
        ma.operation = "ADD"
        ma.use_clamp = True
        nt.links.new(base.metal, ma.inputs[0])
        ma.inputs[1].default_value = adj.metal_add
        met = _mix_float(nt, f"{prefix}_MMix", fac, base.metal, ma.outputs["Value"], (x0 + 540, y0 - 440))

    return _DualTrackPBR(
        d_col=d_col,
        d_rough=d_rgh,
        d_norm=base.d_norm,
        m_col=m_col,
        m_rough=m_rgh,
        m_norm=base.m_norm,
        metal=met,
        height=base.height,
        ao=base.ao,
    )


def _blend_pbr(
    nt: bpy.types.NodeTree,
    prefix: str,
    base: _PBRSockets,
    top: _PBRSockets,
    fac_sock: Optional[bpy.types.NodeSocket],
    influence: float,
    height_blend: float,
    x0: float,
    y0: float,
) -> tuple[_PBRSockets, bpy.types.NodeSocket]:
    if fac_sock is None:
        fac_v = _new_node(nt, "ShaderNodeValue", f"{prefix}_Inf", (x0, y0 + 260))
        fac_v.outputs[0].default_value = max(0.0, min(1.0, influence))
        fac = fac_v.outputs[0]
    elif abs(influence - 1.0) > 1e-4:
        mul = _new_node(nt, "ShaderNodeMath", f"{prefix}_Inf", (x0, y0 + 260))
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        nt.links.new(fac_sock, mul.inputs[0])
        mul.inputs[1].default_value = max(0.0, min(1.0, influence))
        fac = mul.outputs["Value"]
    else:
        fac = fac_sock

    if height_blend > 1e-4:
        dh = _new_node(nt, "ShaderNodeMath", f"{prefix}_dH", (x0 + 140, y0 + 420))
        dh.operation = "SUBTRACT"
        nt.links.new(top.height, dh.inputs[0])
        nt.links.new(base.height, dh.inputs[1])

        one_m = _new_node(nt, "ShaderNodeMath", f"{prefix}_1m", (x0 + 140, y0 + 300))
        one_m.operation = "SUBTRACT"
        one_m.inputs[0].default_value = 1.0
        nt.links.new(fac, one_m.inputs[1])

        m1m = _new_node(nt, "ShaderNodeMath", f"{prefix}_m1m", (x0 + 300, y0 + 320))
        m1m.operation = "MULTIPLY"
        nt.links.new(fac, m1m.inputs[0])
        nt.links.new(one_m.outputs["Value"], m1m.inputs[1])

        w_hb = _new_node(nt, "ShaderNodeMath", f"{prefix}_wHB", (x0 + 460, y0 + 380))
        w_hb.operation = "MULTIPLY"
        nt.links.new(dh.outputs["Value"], w_hb.inputs[0])
        w_hb.inputs[1].default_value = height_blend * 4.0

        delta = _new_node(nt, "ShaderNodeMath", f"{prefix}_Delta", (x0 + 620, y0 + 360))
        delta.operation = "MULTIPLY"
        nt.links.new(w_hb.outputs["Value"], delta.inputs[0])
        nt.links.new(m1m.outputs["Value"], delta.inputs[1])

        m_hb = _new_node(nt, "ShaderNodeMath", f"{prefix}_mHB", (x0 + 780, y0 + 320))
        m_hb.operation = "ADD"
        m_hb.use_clamp = True
        nt.links.new(fac, m_hb.inputs[0])
        nt.links.new(delta.outputs["Value"], m_hb.inputs[1])
        fac = m_hb.outputs["Value"]
        x0 += 840

    col = _mix_rgba(nt, f"{prefix}_C", fac, base.color, top.color, (x0 + 180, y0 + 220))
    rgh = _mix_float(nt, f"{prefix}_R", fac, base.rough, top.rough, (x0 + 180, y0 + 60))
    met = _mix_float(nt, f"{prefix}_M", fac, base.metal, top.metal, (x0 + 180, y0 - 100))
    nrm = _mix_normal(nt, f"{prefix}_N", fac, base.normal, top.normal, (x0 + 180, y0 - 260))
    hgt = _mix_float(nt, f"{prefix}_H", fac, base.height, top.height, (x0 + 180, y0 - 420), clamp_result=False)
    ao = _mix_float(nt, f"{prefix}_AO", fac, base.ao, top.ao, (x0 + 180, y0 - 560))

    return _PBRSockets(color=col, rough=rgh, metal=met, normal=nrm, height=hgt, ao=ao), fac


def _build_decal_sample(
    nt: bpy.types.NodeTree,
    prefix: str,
    base: _PBRSockets,
    decal: DecalContent,
    decal_empty: bpy.types.Object,
    color_img: bpy.types.Image,
    height_img: Optional[bpy.types.Image],
    x0: float,
    y0: float,
) -> tuple[_PBRSockets, bpy.types.NodeSocket]:
    """Evaluate decal PBR sample + its intrinsic projector cutout mask `(top_pbr, decal_mask)`."""
    tc = _new_node(nt, "ShaderNodeTexCoord", f"{prefix}_TC", (x0, y0))
    tc.object = decal_empty

    sep = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_Sep", (x0 + 180, y0))
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    u0, v0, u1, v1 = decal.rect
    map_u = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_MapU", (x0 + 360, y0 + 120))
    map_u.clamp = False
    map_u.inputs["From Min"].default_value = -1.0
    map_u.inputs["From Max"].default_value = 1.0
    map_u.inputs["To Min"].default_value = u0
    map_u.inputs["To Max"].default_value = u1
    nt.links.new(sep.outputs["X"], map_u.inputs["Value"])

    map_v = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_MapV", (x0 + 360, y0 - 60))
    map_v.clamp = False
    map_v.inputs["From Min"].default_value = -1.0
    map_v.inputs["From Max"].default_value = 1.0
    map_v.inputs["To Min"].default_value = v0
    map_v.inputs["To Max"].default_value = v1
    nt.links.new(sep.outputs["Y"], map_v.inputs["Value"])

    uv_comb = _new_node(nt, "ShaderNodeCombineXYZ", f"{prefix}_UV", (x0 + 560, y0 + 40))
    nt.links.new(map_u.outputs["Result"], uv_comb.inputs["X"])
    nt.links.new(map_v.outputs["Result"], uv_comb.inputs["Y"])

    v_abs = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_Abs", (x0 + 180, y0 - 260))
    v_abs.operation = "ABSOLUTE"
    nt.links.new(tc.outputs["Object"], v_abs.inputs[0])

    sep_a = _new_node(nt, "ShaderNodeSeparateXYZ", f"{prefix}_SepA", (x0 + 360, y0 - 260))
    nt.links.new(v_abs.outputs["Vector"], sep_a.inputs["Vector"])

    m_xy = _new_node(nt, "ShaderNodeMath", f"{prefix}_MaxXY", (x0 + 540, y0 - 220))
    m_xy.operation = "MAXIMUM"
    nt.links.new(sep_a.outputs["X"], m_xy.inputs[0])
    nt.links.new(sep_a.outputs["Y"], m_xy.inputs[1])

    m_xyz = _new_node(nt, "ShaderNodeMath", f"{prefix}_MaxXYZ", (x0 + 700, y0 - 260))
    m_xyz.operation = "MAXIMUM"
    nt.links.new(m_xy.outputs["Value"], m_xyz.inputs[0])
    nt.links.new(sep_a.outputs["Z"], m_xyz.inputs[1])

    in_box = _new_node(nt, "ShaderNodeMath", f"{prefix}_InBox", (x0 + 860, y0 - 260))
    in_box.operation = "LESS_THAN"
    nt.links.new(m_xyz.outputs["Value"], in_box.inputs[0])
    in_box.inputs[1].default_value = 1.0
    d_mask = in_box.outputs["Value"]

    if decal.angle_cutoff < 89.5:
        geom = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_Geom", (x0 + 360, y0 - 440))
        proj_z = (decal_empty.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        dot = _new_node(nt, "ShaderNodeVectorMath", f"{prefix}_AngDot", (x0 + 560, y0 - 440))
        dot.operation = "DOT_PRODUCT"
        nt.links.new(geom.outputs["Normal"], dot.inputs[0])
        dot.inputs[1].default_value = (proj_z.x, proj_z.y, proj_z.z)

        cos_cut = math.cos(math.radians(max(1.0, min(89.0, decal.angle_cutoff))))
        ang_mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_AngMask", (x0 + 740, y0 - 440))
        ang_mr.interpolation_type = "SMOOTHSTEP"
        ang_mr.clamp = True
        ang_mr.inputs["From Min"].default_value = cos_cut
        ang_mr.inputs["From Max"].default_value = min(cos_cut + 0.15, 0.999)
        ang_mr.inputs["To Min"].default_value = 0.0
        ang_mr.inputs["To Max"].default_value = 1.0
        nt.links.new(dot.outputs["Value"], ang_mr.inputs["Value"])

        d_mask = _combine_mask(nt, f"{prefix}_BoxAng", d_mask, ang_mr.outputs["Result"], "intersect", (x0 + 1020, y0 - 300))

    t_dec = _new_node(nt, "ShaderNodeTexImage", f"{prefix}_Img", (x0 + 760, y0 + 60))
    t_dec.image = color_img
    t_dec.extension = "CLIP"
    nt.links.new(uv_comb.outputs["Vector"], t_dec.inputs["Vector"])

    am = decal.alpha_mode.lower()
    if am == "luma":
        bw = _new_node(nt, "ShaderNodeRGBToBW", f"{prefix}_Luma", (x0 + 1020, y0 - 40))
        nt.links.new(t_dec.outputs["Color"], bw.inputs["Color"])
        a_sock = bw.outputs["Val"]
    elif am == "inv_luma":
        bw = _new_node(nt, "ShaderNodeRGBToBW", f"{prefix}_Luma", (x0 + 1020, y0 - 40))
        nt.links.new(t_dec.outputs["Color"], bw.inputs["Color"])
        inv = _new_node(nt, "ShaderNodeMath", f"{prefix}_InvLuma", (x0 + 1180, y0 - 40))
        inv.operation = "SUBTRACT"
        inv.use_clamp = True
        inv.inputs[0].default_value = 1.0
        nt.links.new(bw.outputs["Val"], inv.inputs[1])
        a_sock = inv.outputs["Value"]
    elif am == "height" and height_img is not None:
        t_am = _new_node(nt, "ShaderNodeTexImage", f"{prefix}_AlphaH", (x0 + 760, y0 + 260))
        t_am.image = height_img
        t_am.extension = "CLIP"
        nt.links.new(uv_comb.outputs["Vector"], t_am.inputs["Vector"])
        a_sock = t_am.outputs["Color"]
    else:
        a_sock = t_dec.outputs["Alpha"]

    d_mask = _combine_mask(nt, f"{prefix}_Alpha", d_mask, a_sock, "intersect", (x0 + 1240, y0 - 180))

    if decal.wear > 1e-4:
        geom_w = _new_node(nt, "ShaderNodeNewGeometry", f"{prefix}_WearGeom", (x0 + 900, y0 - 520))
        ns = _new_node(nt, "ShaderNodeTexNoise", f"{prefix}_WearNoise", (x0 + 1080, y0 - 520))
        ns.inputs["Scale"].default_value = decal.wear_scale
        ns.inputs["Detail"].default_value = 6.0
        ns.inputs["Roughness"].default_value = 0.65
        nt.links.new(geom_w.outputs["Position"], ns.inputs["Vector"])

        w_mr = _new_node(nt, "ShaderNodeMapRange", f"{prefix}_WearMask", (x0 + 1260, y0 - 520))
        w_mr.interpolation_type = "SMOOTHSTEP"
        w_mr.clamp = True
        thresh = 0.25 + decal.wear * 0.50
        w_mr.inputs["From Min"].default_value = thresh - 0.08
        w_mr.inputs["From Max"].default_value = thresh + 0.08
        w_mr.inputs["To Min"].default_value = 0.0
        w_mr.inputs["To Max"].default_value = 1.0
        nt.links.new(ns.outputs["Fac"], w_mr.inputs["Value"])

        d_mask = _combine_mask(nt, f"{prefix}_Wear", d_mask, w_mr.outputs["Result"], "intersect", (x0 + 1440, y0 - 240))

    r_sock = base.rough
    if decal.roughness >= 0.0:
        rv = _new_node(nt, "ShaderNodeValue", f"{prefix}_Rough", (x0 + 1240, y0 + 120))
        rv.outputs[0].default_value = decal.roughness
        r_sock = rv.outputs[0]

    m_sock = base.metal
    if decal.metallic >= 0.0:
        mv = _new_node(nt, "ShaderNodeValue", f"{prefix}_Metal", (x0 + 1240, y0 + 20))
        mv.outputs[0].default_value = decal.metallic
        m_sock = mv.outputs[0]

    n_sock = base.normal
    if abs(decal.height) > 1e-6:
        if height_img is not None:
            t_dh = _new_node(nt, "ShaderNodeTexImage", f"{prefix}_HImg", (x0 + 760, y0 + 320))
            t_dh.image = height_img
            t_dh.extension = "CLIP"
            nt.links.new(uv_comb.outputs["Vector"], t_dh.inputs["Vector"])
            dh_src = _combine_mask(
                nt, f"{prefix}_HClip", t_dh.outputs["Color"], d_mask, "intersect", (x0 + 1240, y0 + 260)
            )
        else:
            dh_src = d_mask
        bump = _new_node(nt, "ShaderNodeBump", f"{prefix}_Bump", (x0 + 1440, y0 + 180))
        bump.inputs["Strength"].default_value = 0.75
        bump.inputs["Distance"].default_value = abs(decal.height)
        bump.invert = decal.height < 0.0
        nt.links.new(dh_src, bump.inputs["Height"])
        nt.links.new(base.normal, bump.inputs["Normal"])
        n_sock = bump.outputs["Normal"]

    top_bundle = _PBRSockets(
        color=t_dec.outputs["Color"],
        rough=r_sock,
        metal=m_sock,
        normal=n_sock,
        height=base.height,
        ao=base.ao,
    )
    return top_bundle, d_mask


# ---------------------------------------------------------------------------
# Mesh Selection Attribute Sync & Single-Material Compiler
# ---------------------------------------------------------------------------


def _mesh_matches(obj_name: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    return any(fnmatchcase(obj_name, pat) for pat in patterns)


def _sel_attr_name(layer_idx: int, layer_name: str) -> str:
    safe = "".join(c if c.isalnum() or c == "_" else "_" for c in layer_name)
    return f"bsub_sel_{layer_idx}_{safe}"


def sync_mesh_selection_attributes(spec: SpatialStackSpec, target_meshes: list[bpy.types.Object]) -> None:
    """Stamp per-object `bsub_sel_*` float attributes onto all target meshes so ONE single material
    evaluates every layer's `select { meshes [...] }` cleanly in both Cycles & EEVEE at 60 FPS."""
    for obj in target_meshes:
        # Clean stale bsub_sel_* properties
        for k in list(obj.keys()):
            if k.startswith("bsub_sel_"):
                del obj[k]
        for idx, layer in enumerate(spec.layers):
            if layer.select.meshes:
                attr = _sel_attr_name(idx, layer.name)
                obj[attr] = 1.0 if _mesh_matches(obj.name, layer.select.meshes) else 0.0


def compile_spatial_stack(
    spec: SpatialStackSpec,
    search_dirs: Optional[list[Path]] = None,
    preserve_existing_empties: bool = False,
    assign_to_meshes: bool = True,
    use_rust: bool = True,
    force_reuv: bool = False,
) -> tuple[bpy.types.Material, list[bpy.types.Object], list[bpy.types.Object]]:
    """Compile a `.bsub3d` stack into ONE single Blender Material + shared controller Empties.

    By default (`use_rust=True`), compiles in multi-threaded Rust into a lightweight 6-node
    `Principled BSDF` backed by `BSub_AutoUV` (60 FPS EEVEE / instant Cycles / zero closure limits).
    Returns `(material, empties, assigned_meshes)`.
    """
    if use_rust:
        from .spatial_rust import compile_spatial_stack_rust

        return compile_spatial_stack_rust(
            spec,
            search_dirs=search_dirs,
            preserve_existing_empties=preserve_existing_empties,
            assign_to_meshes=assign_to_meshes,
            force_reuv=force_reuv,
        )

    dirs: list[Path] = list(search_dirs or [])
    if bpy.data.filepath:
        dirs.append(Path(bpy.data.filepath).resolve().parent)
    repo_examples = Path(__file__).resolve().parent.parent.parent / "examples"
    if repo_examples.is_dir():
        dirs.append(repo_examples)

    # 1. Create / update ALL shared named volume Empties + decal projector Empties
    vol_empties: dict[str, bpy.types.Object] = {}
    decal_empties: dict[int, bpy.types.Object] = {}
    all_empties: list[bpy.types.Object] = []

    for vname, vol in spec.volumes.items():
        ename = vol.empty_name or f"BSubVol_{vname}"
        vol.empty_name = ename
        e_obj = ensure_volume_empty(
            ename,
            vol.shape,
            vol.loc,
            vol.rot_deg,
            vol.size,
            preserve_existing_transform=preserve_existing_empties,
        )
        e_obj["bsub_volume_name"] = vname
        vol_empties[vname] = e_obj
        all_empties.append(e_obj)

    for idx, layer in enumerate(spec.layers):
        if isinstance(layer.content, DecalContent):
            dc = layer.content
            ename = dc.empty_name or f"BSubDecal_{spec.name}_{layer.name}"
            dc.empty_name = ename
            d_obj = ensure_volume_empty(
                ename,
                "box",
                dc.loc,
                dc.rot_deg,
                dc.size,
                preserve_existing_transform=preserve_existing_empties,
            )
            d_obj["bsub_decal"] = True
            decal_empties[idx] = d_obj
            all_empties.append(d_obj)

    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()

    # 2. Determine participating meshes and stamp OBJECT selection attributes
    scene_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if spec.meshes:
        target_meshes = [o for o in scene_meshes if _mesh_matches(o.name, spec.meshes)]
    else:
        target_meshes = scene_meshes

    sync_mesh_selection_attributes(spec, target_meshes)

    # 3. Compile ONE single Material containing the entire Base + Layer stack
    mat = bpy.data.materials.get(spec.name) or bpy.data.materials.new(name=spec.name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    mat_cache: dict[str, dict] = {}

    contact_ao_sock: Optional[bpy.types.NodeSocket] = None
    if spec.contact_ao > 0.001:
        geo_ao = _new_node(nt, "ShaderNodeAmbientOcclusion", "BSub3D_GeoAO", (-1600.0, 520.0))
        geo_ao.samples = 16
        geo_ao.only_local = False
        geo_ao.inputs["Distance"].default_value = spec.contact_ao_dist
        ao_pow = _new_node(nt, "ShaderNodeMath", "BSub3D_AOPow", (-1380.0, 520.0))
        ao_pow.operation = "POWER"
        ao_pow.use_clamp = True
        nt.links.new(geo_ao.outputs["AO"], ao_pow.inputs[0])
        ao_pow.inputs[1].default_value = 2.1
        contact_ao_sock = ao_pow.outputs["Value"]

    start_idx = 0
    if spec.base_material:
        base_res = _resolve_bsub_images(spec.base_material, spec.res, dirs, cache=mat_cache)
        base_pbr = _build_material_sample(
            nt,
            "Base",
            base_res,
            spec.base_proj,
            spec.base_axis,
            spec.base_scale,
            spec.base_blend,
            spec.base_bump,
            0.0,
            x0=-1200.0,
            y0=0.0,
        )
    elif (
        spec.layers
        and isinstance(spec.layers[0].content, FillContent)
        and spec.layers[0].select.is_empty()
        and not spec.layers[0].mask
        and spec.layers[0].influence >= 0.999
        and spec.layers[0].content.blend_mode == "normal"
    ):
        fc0 = spec.layers[0].content
        base_res = _resolve_bsub_images(fc0.material or "#30343a:r=0.55:m=0.0", spec.res, dirs, cache=mat_cache)
        p_empty = vol_empties.get(fc0.proj_volume) if fc0.proj_volume else None
        base_pbr = _build_material_sample(
            nt,
            f"L0_{spec.layers[0].name}",
            base_res,
            fc0.proj,
            fc0.axis,
            fc0.scale,
            fc0.blend,
            fc0.bump,
            fc0.height_offset,
            x0=-1200.0,
            y0=0.0,
            proj_empty=p_empty,
        )
        start_idx = 1
    else:
        base_res = _resolve_bsub_images("#30343a:r=0.55:m=0.0", spec.res, dirs, cache=mat_cache)
        base_pbr = _build_material_sample(
            nt,
            "BaseDefault",
            base_res,
            "triplanar",
            "z",
            1.0,
            0.22,
            0.0,
            0.0,
            x0=-1200.0,
            y0=0.0,
        )
    cur = _DualTrackPBR.from_pbr(base_pbr)

    x_cursor = -200.0

    for idx, layer in enumerate(spec.layers):
        if idx < start_idx:
            continue
        ly = -960.0 * (idx + 1)
        pfx = f"L{idx}_{layer.name}"

        # --- A. Evaluate SELECTION (WHERE: mesh OBJECT attribute * volume boolean stack) ---
        sel_sock: Optional[bpy.types.NodeSocket] = None
        if layer.select.meshes:
            attr_n = _new_node(nt, "ShaderNodeAttribute", f"{pfx}_MeshSel", (x_cursor - 520.0, ly + 560.0))
            attr_n.attribute_type = "OBJECT"
            attr_n.attribute_name = _sel_attr_name(idx, layer.name)
            sel_sock = attr_n.outputs["Factor"]

        vol_sock: Optional[bpy.types.NodeSocket] = None
        for v_i, vop in enumerate(layer.select.volumes):
            if vop.volume_name not in spec.volumes:
                raise ValueError(f"Layer '{layer.name}' references unknown volume '{vop.volume_name}'")
            vspec = spec.volumes[vop.volume_name]
            e_obj = vol_empties[vop.volume_name]
            vm = _build_volume_mask(
                nt,
                f"{pfx}_SelV{v_i}_{vop.volume_name}",
                vspec,
                e_obj,
                x0=x_cursor - 350.0,
                y0=ly + 420.0 - v_i * 220.0,
                extra_invert=vop.invert,
                feather_override=vop.feather,
            )
            vol_sock = _combine_mask(
                nt,
                f"{pfx}_SelVC{v_i}",
                vol_sock,
                vm,
                vop.op,
                (x_cursor + 1020.0, ly + 420.0 - v_i * 140.0),
            )

        if vol_sock is not None:
            sel_sock = _combine_mask(
                nt, f"{pfx}_SelAll", sel_sock, vol_sock, "intersect", (x_cursor + 1140.0, ly + 440.0)
            )

        # --- B. Evaluate MASK (HOW: surface generators combined independently of Selection!) ---
        mask_sock: Optional[bpy.types.NodeSocket] = None
        for m_i, mterm in enumerate(layer.mask):
            ms = _build_mask_term(
                nt,
                f"{pfx}_M{m_i}_{mterm.kind}",
                mterm,
                x0=x_cursor - 200.0,
                y0=ly - 140.0 - m_i * 220.0,
                res=spec.res,
                search_dirs=dirs,
                mat_cache=mat_cache,
            )
            mask_sock = _combine_mask(
                nt,
                f"{pfx}_MC{m_i}",
                mask_sock,
                ms,
                mterm.op,
                (x_cursor + 1020.0, ly - 140.0 - m_i * 140.0),
            )

        # --- C & D. Evaluate Layer Content & Composite into Dual-Track (Dielectric + Metal) ---
        content = layer.content
        final_mask: Optional[bpy.types.NodeSocket] = sel_sock
        if mask_sock is not None:
            final_mask = _combine_mask(
                nt, f"{pfx}_SelXMask", final_mask, mask_sock, "intersect", (x_cursor + 1200.0, ly + 260.0)
            )

        if isinstance(content, AdjustContent):
            cur = _apply_adjust_dual(
                nt,
                pfx,
                cur,
                content,
                final_mask,
                layer.influence,
                x0=x_cursor + 1340.0,
                y0=ly + 120.0,
            )
        elif isinstance(content, FillContent):
            l_res = _resolve_bsub_images(content.material, spec.res, dirs, cache=mat_cache)
            proj_empty: Optional[bpy.types.Object] = None
            if content.proj_volume and content.proj_volume in vol_empties:
                proj_empty = vol_empties[content.proj_volume]
            elif content.proj.lower() in ("cylindrical", "cylinder", "tube"):
                for vop in layer.select.volumes:
                    if vop.op == "add" and vop.volume_name in vol_empties:
                        proj_empty = vol_empties[vop.volume_name]
                        break
            top = _build_material_sample(
                nt,
                pfx,
                l_res,
                content.proj,
                content.axis,
                content.scale,
                content.blend,
                content.bump,
                content.height_offset,
                x0=x_cursor - 950.0,
                y0=ly,
                proj_empty=proj_empty,
            )
            cur = _blend_dual_pbr(
                nt,
                f"{pfx}_Mix",
                cur,
                top,
                final_mask,
                layer.influence,
                content.height_blend,
                x0=x_cursor + 1340.0,
                y0=ly + 120.0,
                blend_mode=content.blend_mode,
            )
        elif isinstance(content, DecalContent):
            d_obj = decal_empties[idx]
            c_img, h_img = _resolve_decal_image(content.source, content.channel, spec.res, dirs, mat_cache=mat_cache)
            # Decals inherit underlying roughness/normal from the dielectric track when unspecified
            decal_base = _PBRSockets(
                color=cur.d_col,
                rough=cur.d_rough,
                metal=cur.metal,
                normal=cur.d_norm,
                height=cur.height,
                ao=cur.ao,
            )
            top, decal_cutout = _build_decal_sample(
                nt, pfx, decal_base, content, d_obj, c_img, h_img, x0=x_cursor - 900.0, y0=ly
            )
            final_mask = _combine_mask(
                nt, f"{pfx}_XDecal", final_mask, decal_cutout, "intersect", (x_cursor + 1260.0, ly + 220.0)
            )
            cur = _blend_dual_pbr(
                nt,
                f"{pfx}_Mix",
                cur,
                top,
                final_mask,
                layer.influence,
                0.0,
                x0=x_cursor + 1340.0,
                y0=ly + 120.0,
            )
        else:
            raise ValueError(f"Unsupported layer content in '{layer.name}'")

        x_cursor += 2450.0

    # --- Final Output: ONLY 2 Principled BSDFs (Dielectric + Metal) mixed ONCE! ---
    # Zero Cycles closure overflow even with 50+ layers, and zero white half-metal halos!
    d_col_final = cur.d_col
    m_col_final = cur.m_col
    if contact_ao_sock is not None and spec.contact_ao > 0.001:
        d_col_final = _mix_rgba(
            nt,
            "BSub3D_DCAO",
            spec.contact_ao,
            d_col_final,
            contact_ao_sock,
            (x_cursor + 60, 340.0),
            blend_type="MULTIPLY",
        )
        m_col_final = _mix_rgba(
            nt,
            "BSub3D_MCAO",
            spec.contact_ao,
            m_col_final,
            contact_ao_sock,
            (x_cursor + 60, -140.0),
            blend_type="MULTIPLY",
        )
        x_cursor += 280.0

    d_bsdf = _new_node(nt, "ShaderNodeBsdfPrincipled", "BSub3D_DielectricBSDF", (x_cursor + 180, 320.0))
    nt.links.new(d_col_final, d_bsdf.inputs["Base Color"])
    nt.links.new(cur.d_rough, d_bsdf.inputs["Roughness"])
    d_bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(cur.d_norm, d_bsdf.inputs["Normal"])

    m_bsdf = _new_node(nt, "ShaderNodeBsdfPrincipled", "BSub3D_MetalBSDF", (x_cursor + 180, -180.0))
    nt.links.new(m_col_final, m_bsdf.inputs["Base Color"])
    nt.links.new(cur.m_rough, m_bsdf.inputs["Roughness"])
    m_bsdf.inputs["Metallic"].default_value = 1.0
    nt.links.new(cur.m_norm, m_bsdf.inputs["Normal"])

    final_shader = _mix_shader(
        nt,
        "BSub3D_FinalMixS",
        cur.metal,
        d_bsdf.outputs["BSDF"],
        m_bsdf.outputs["BSDF"],
        (x_cursor + 560, 120.0),
    )

    # Also keep single unified BSub3D_BSDF wired for one-click Auto-UV PBR Baking
    bake_col = _mix_rgba(nt, "BSub3D_BakeC", cur.metal, d_col_final, m_col_final, (x_cursor + 180, -680.0))
    bake_rgh = _mix_float(nt, "BSub3D_BakeR", cur.metal, cur.d_rough, cur.m_rough, (x_cursor + 180, -820.0))
    bake_nrm = _mix_normal(nt, "BSub3D_BakeN", cur.metal, cur.d_norm, cur.m_norm, (x_cursor + 180, -960.0))
    bsdf = _new_node(nt, "ShaderNodeBsdfPrincipled", "BSub3D_BSDF", (x_cursor + 540, -760.0))
    nt.links.new(bake_col, bsdf.inputs["Base Color"])
    nt.links.new(bake_rgh, bsdf.inputs["Roughness"])
    nt.links.new(cur.metal, bsdf.inputs["Metallic"])
    nt.links.new(bake_nrm, bsdf.inputs["Normal"])

    out = _new_node(nt, "ShaderNodeOutputMaterial", "BSub3D_Output", (x_cursor + 840, 120.0))
    nt.links.new(final_shader, out.inputs["Surface"])

    if spec.disp_scale > 1e-5:
        disp = _new_node(nt, "ShaderNodeDisplacement", "BSub3D_Disp", (x_cursor + 260, -280.0))
        disp.inputs["Midlevel"].default_value = 0.5
        disp.inputs["Scale"].default_value = spec.disp_scale
        nt.links.new(cur.height, disp.inputs["Height"])
        nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])

    dsl_canonical = format_spatial_dsl(spec)
    mat["bsub3d_dsl"] = dsl_canonical
    mat["bsub3d_stack_name"] = spec.name
    bpy.context.scene["bsub3d_dsl"] = dsl_canonical
    bpy.context.scene["bsub3d_stack_name"] = spec.name
    nt.update_tag()

    assigned: list[bpy.types.Object] = []
    if assign_to_meshes:
        for obj in target_meshes:
            if obj.data.materials:
                obj.data.materials[0] = mat
            else:
                obj.data.materials.append(mat)
            assigned.append(obj)

    return mat, all_empties, assigned
