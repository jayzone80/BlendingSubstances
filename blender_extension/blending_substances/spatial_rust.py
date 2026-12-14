"""Rust-powered `.bsub3d` Spatial Stack Compiler & 6-Node Principled BSDF Linker.

Replaces heavy 300-node Blender shader graphs with:
  1. Automatic non-overlapping `BSub_AutoUV` atlas across participating meshes (zero manual UVs).
  2. One-time multi-threaded Rust mesh geometry bake (WorldPos, WorldNormal, Tangent, MeshID,
     dihedral Curvature, and BVH ray-traced AO) cached by geometry fingerprint.
  3. ~15-50 ms multi-threaded Rust compositing of Fill / Adjust / Decal layers, neutral Volumes
     (+ Add / - Sub, inward per-layer Feather, Apply-Scale safe), Masks, Blend Modes, and
     decoupled Triplanar / Cylindrical projections.
  4. A fixed 6-node `Principled BSDF` Blender material (60 FPS EEVEE, fast Cycles, zero shader
     recompile stalls, instant PNG export).
"""

from __future__ import annotations

import math
import zlib
from pathlib import Path
from typing import Optional

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .bridge import BSubEngine, get_session
from .spatial_dsl import (
    AdjustContent,
    DecalContent,
    FillContent,
    SpatialStackSpec,
    format_spatial_dsl,
)

AUTO_UV_NAME = "BSub_AutoUV"


def _fmt_mat16(m: Matrix) -> str:
    vals: list[str] = []
    for r in range(4):
        for c in range(4):
            vals.append(f"{m[r][c]:.7g}")
    return ",".join(vals)


def _effective_empty_transforms(e: bpy.types.Object) -> tuple[Matrix, Matrix, tuple[float, float, float]]:
    """Return `(inv_mat, ortho_inv, half_extents)` accounting for `scale * empty_display_size`.

    Guarantees `Ctrl+A -> Apply Scale` on an Empty preserves its exact wireframe volume size,
    and `ortho_inv` strips scale so cylindrical textures are never squished by volume scaling.
    """
    loc, rot_q, scale = e.matrix_world.decompose()
    ds = max(abs(float(getattr(e, "empty_display_size", 1.0))), 1e-4)
    hx = max(abs(float(scale.x)) * ds, 1e-4)
    hy = max(abs(float(scale.y)) * ds, 1e-4)
    hz = max(abs(float(scale.z)) * ds, 1e-4)

    rot_m = rot_q.to_matrix().to_4x4()
    trans_m = Matrix.Translation(loc)
    ortho_world = trans_m @ rot_m
    eff_world = ortho_world @ Matrix.Diagonal((hx, hy, hz, 1.0))

    return eff_world.inverted(), ortho_world.inverted(), (hx, hy, hz)


def _parse_hex_inline_linear(mat_ref: str) -> Optional[tuple[tuple[float, float, float], float, float]]:
    s = mat_ref.strip()
    if not s.startswith("#"):
        return None
    parts = s.split(":")
    hx = parts[0].lstrip("#")
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    if len(hx) != 6:
        return None
    try:
        sr = int(hx[0:2], 16) / 255.0
        sg = int(hx[2:4], 16) / 255.0
        sb = int(hx[4:6], 16) / 255.0
    except ValueError:
        return None

    def to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    rough = 0.5
    metal = 0.0
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            kl = k.strip().lower()
            try:
                fv = float(v.strip())
            except ValueError:
                continue
            if kl in ("r", "rough", "roughness"):
                rough = max(0.0, min(1.0, fv))
            elif kl in ("m", "metal", "metallic"):
                metal = max(0.0, min(1.0, fv))
    return (to_lin(sr), to_lin(sg), to_lin(sb)), rough, metal


def _find_file(ref: str, search_dirs: list[Path]) -> Optional[Path]:
    p = Path(bpy.path.abspath(ref))
    if p.is_file():
        return p
    names = [ref] if "." in Path(ref).name else [ref, f"{ref}.bsub"]
    for d in search_dirs:
        for nm in names:
            cand = d / nm
            if cand.is_file():
                return cand
    return None


# ---------------------------------------------------------------------------
# Automatic Non-Overlapping Multi-Mesh `BSub_AutoUV` Atlas
# ---------------------------------------------------------------------------


def ensure_auto_uv_atlas(meshes: list[bpy.types.Object], force_repack: bool = False) -> bool:
    """Ensure every mesh in `meshes` has a non-overlapping `BSub_AutoUV` layer packed into `[0..1]^2`."""
    if not meshes:
        return False

    atlas_sig = ",".join(sorted(m.name for m in meshes))
    needs_pack = force_repack
    for obj in meshes:
        uv = obj.data.uv_layers.get(AUTO_UV_NAME)
        if uv is None or obj.data.get("bsub_autouv_sig") != atlas_sig:
            needs_pack = True
            break

    if not needs_pack:
        return False

    # Remember user's selection, active object, mode, and active UV layers
    view_layer = bpy.context.view_layer
    prev_active = view_layer.objects.active
    prev_sel = [o for o in bpy.context.selected_objects]
    prev_mode = prev_active.mode if (prev_active is not None and hasattr(prev_active, "mode")) else "OBJECT"
    prev_uv_active: dict[str, str] = {}

    if prev_mode != "OBJECT" and prev_active is not None:
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

    for obj in meshes:
        me = obj.data
        if me.uv_layers.active is not None:
            prev_uv_active[obj.name] = me.uv_layers.active.name
        uv = me.uv_layers.get(AUTO_UV_NAME) or me.uv_layers.new(name=AUTO_UV_NAME)
        me.uv_layers.active = uv
        me.uv_layers.active_index = list(me.uv_layers).index(uv)

    def _find_view3d_override() -> dict:
        wm = getattr(bpy.context, "window_manager", None)
        if wm is None:
            return {}
        for win in wm.windows:
            scr = getattr(win, "screen", None)
            if scr is None:
                continue
            for area in scr.areas:
                if area.type == "VIEW_3D":
                    reg = next((r for r in area.regions if r.type == "WINDOW"), None)
                    ov = {"window": win, "screen": scr, "area": area}
                    if reg is not None:
                        ov["region"] = reg
                    return ov
        return {}

    def _run_smart_project() -> None:
        for o in bpy.context.scene.objects:
            o.select_set(False)
        for obj in meshes:
            obj.hide_set(False)
            obj.select_set(True)
        view_layer.objects.active = meshes[0]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0),
            island_margin=0.015,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")

    try:
        ov = _find_view3d_override()
        if ov:
            with bpy.context.temp_override(**ov):
                _run_smart_project()
        else:
            _run_smart_project()
        for obj in meshes:
            obj.data["bsub_autouv_sig"] = atlas_sig
    finally:
        # Restore active UV layers (leaving BSub_AutoUV present without overwriting user's primary UV)
        for obj in meshes:
            orig_name = prev_uv_active.get(obj.name)
            if orig_name and orig_name in obj.data.uv_layers:
                obj.data.uv_layers.active = obj.data.uv_layers[orig_name]
        try:
            for o in bpy.context.scene.objects:
                o.select_set(False)
            for o in prev_sel:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active is not None and prev_active.name in bpy.data.objects:
                view_layer.objects.active = prev_active
        except Exception:
            pass

    return True


def _extract_evaluated_triangles(
    meshes: list[bpy.types.Object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, int, int]:
    """Extract evaluated world-space triangles + `BSub_AutoUV` UVs for Rust geometry baking."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    v_parts: list[np.ndarray] = []
    n_parts: list[np.ndarray] = []
    uv_parts: list[np.ndarray] = []
    ouv_parts: list[np.ndarray] = []
    mid_parts: list[np.ndarray] = []
    any_orig_uv = False
    hash_acc = 0x9E3779B9

    for m_idx, obj in enumerate(meshes):
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            me.calc_loop_triangles()
            n_tris = len(me.loop_triangles)
            if n_tris == 0:
                continue

            tri_loops = np.empty(n_tris * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("loops", tri_loops)

            n_verts = len(me.vertices)
            n_loops = len(me.loops)
            v_co = np.empty(n_verts * 3, dtype=np.float32)
            me.vertices.foreach_get("co", v_co)
            v_co = v_co.reshape((n_verts, 3))

            l_vidx = np.empty(n_loops, dtype=np.int32)
            me.loops.foreach_get("vertex_index", l_vidx)

            l_norm = np.empty(n_loops * 3, dtype=np.float32)
            me.loops.foreach_get("normal", l_norm)
            l_norm = l_norm.reshape((n_loops, 3))

            uv_layer = me.uv_layers.get(AUTO_UV_NAME) or me.uv_layers.active
            if uv_layer is None:
                l_uv = np.zeros((n_loops, 2), dtype=np.float32)
            else:
                l_uv = np.empty(n_loops * 2, dtype=np.float32)
                uv_layer.uv.foreach_get("vector", l_uv)
                l_uv = l_uv.reshape((n_loops, 2))

            orig_layer = next((u for u in me.uv_layers if u.name != AUTO_UV_NAME), None)
            if orig_layer is not None:
                any_orig_uv = True
                l_ouv = np.empty(n_loops * 2, dtype=np.float32)
                orig_layer.uv.foreach_get("vector", l_ouv)
                l_ouv = l_ouv.reshape((n_loops, 2))
            else:
                l_ouv = l_uv

            # Gather per-triangle-corner arrays
            tri_vidx = l_vidx[tri_loops]
            local_p = v_co[tri_vidx]
            local_n = l_norm[tri_loops]

            mw = obj.matrix_world
            rot3 = np.array(mw.to_3x3(), dtype=np.float32)
            trans = np.array(mw.to_translation(), dtype=np.float32)
            world_p = local_p @ rot3.T + trans

            n_mat = np.array(mw.to_3x3().inverted_safe().transposed(), dtype=np.float32)
            world_n = local_n @ n_mat.T
            n_len = np.linalg.norm(world_n, axis=1, keepdims=True)
            world_n = np.divide(world_n, np.maximum(n_len, 1e-6))

            v_parts.append(world_p.reshape(-1))
            n_parts.append(world_n.reshape(-1))
            uv_parts.append(l_uv[tri_loops].reshape(-1))
            ouv_parts.append(l_ouv[tri_loops].reshape(-1))
            mid_parts.append(np.full(n_tris, m_idx, dtype=np.uint32))

            sig = f"{obj.name}:{n_tris}:{mw[0][0]:.4f},{mw[0][3]:.4f},{mw[1][1]:.4f},{mw[1][3]:.4f},{mw[2][2]:.4f},{mw[2][3]:.4f}".encode()
            hash_acc = zlib.crc32(sig, hash_acc)
        finally:
            eval_obj.to_mesh_clear()

    if not v_parts:
        raise ValueError("No mesh triangles found to bake spatial material")

    verts = np.ascontiguousarray(np.concatenate(v_parts), dtype=np.float32)
    normals = np.ascontiguousarray(np.concatenate(n_parts), dtype=np.float32)
    uvs = np.ascontiguousarray(np.concatenate(uv_parts), dtype=np.float32)
    orig_uvs = np.ascontiguousarray(np.concatenate(ouv_parts), dtype=np.float32) if any_orig_uv else None
    mesh_ids = np.ascontiguousarray(np.concatenate(mid_parts), dtype=np.uint32)
    tri_count = int(mesh_ids.shape[0])

    # Include compact coordinate & UV checksum so geometry edits invalidate cache automatically
    step = max(1, verts.shape[0] // 256)
    hash_acc = zlib.crc32(verts[::step].tobytes(), hash_acc)
    hash_acc = zlib.crc32(uvs[::step].tobytes(), hash_acc)
    mesh_hash = ((hash_acc & 0xFFFFFFFF) << 32) | (tri_count & 0xFFFFFFFF)

    return verts, normals, uvs, orig_uvs, mesh_ids, tri_count, mesh_hash


# ---------------------------------------------------------------------------
# Material Tile Resolver (`.bsub`, Blender Materials, External Images)
# ---------------------------------------------------------------------------


def _img_to_f32_rgba(img: bpy.types.Image) -> tuple[int, int, np.ndarray]:
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Image '{img.name}' has no pixel data")
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return w, h, buf


def _resize_nn_rgba(buf: np.ndarray, sw: int, sh: int, tw: int, th: int) -> np.ndarray:
    if sw == tw and sh == th:
        return buf
    arr = buf.reshape((sh, sw, 4))
    yi = np.clip((np.arange(th) * (sh / th)).astype(np.int32), 0, sh - 1)
    xi = np.clip((np.arange(tw) * (sw / tw)).astype(np.int32), 0, sw - 1)
    return np.ascontiguousarray(arr[np.ix_(yi, xi)].reshape(-1), dtype=np.float32)


def _find_linked_image(sock: bpy.types.NodeSocket, depth: int = 0) -> Optional[bpy.types.Image]:
    if depth > 6 or not sock.is_linked:
        return None
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image is not None and node.image.has_data:
        return node.image
    for inp in node.inputs:
        if inp.is_linked:
            found = _find_linked_image(inp, depth + 1)
            if found is not None:
                return found
    return None


def _ensure_tile_in_rust(
    eng: BSubEngine,
    ref: str,
    tile_res: int,
    search_dirs: list[Path],
    is_decal: bool = False,
) -> tuple[str, Optional[tuple[tuple[float, float, float], float, float]]]:
    """Ensure a material/image source is loaded into Rust's `SpatialEngine.tiles` cache.

    Returns `(tile_key, solid_tuple_or_None)`.
    """
    solid = _parse_hex_inline_linear(ref)
    if solid is not None:
        return "", solid

    # 1. Check if `ref` points to a `.bsub` file on disk
    fpath = _find_file(ref, search_dirs)
    if fpath is not None and fpath.suffix.lower() == ".bsub":
        mtime = int(fpath.stat().st_mtime)
        key = f"bsub:{fpath.resolve()}:{tile_res}:{mtime}"
        if not eng.spatial_has_tile(key):
            dsl_txt = fpath.read_text(encoding="utf-8")
            ast = eng.parse_dsl_ast(dsl_txt)
            tile_w, tile_h = float(ast["tile"][0]), float(ast["tile"][1])
            eng.eval_dsl(dsl_txt, res_override=tile_res)
            eng.spatial_register_last_pbr(key, tile_w, tile_h)
        return key, None

    # 2. Check if `ref` is an external image file on disk (e.g. Decal PNG/JPG)
    if fpath is not None and fpath.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".exr", ".tga", ".bmp"):
        mtime = int(fpath.stat().st_mtime)
        key = f"imgfile:{fpath.resolve()}:{mtime}"
        if not eng.spatial_has_tile(key):
            img = bpy.data.images.load(str(fpath), check_existing=True)
            w, h, rgba = _img_to_f32_rgba(img)
            eng.spatial_register_tile_raw(
                key,
                w,
                h,
                1.0,
                1.0,
                rgba,
                albedo_is_srgb=True,
                default_rough=0.45,
                default_metal=0.0,
                flip_y=True,
            )
        return key, None

    # 3. Check if `ref` matches a `BSubNodeTree` in `bpy.data.node_groups`
    ng = bpy.data.node_groups.get(ref)
    if ng is not None and ng.bl_idname == "BSubNodeTree":
        from .dsl_sync import tree_to_dsl

        dsl_txt = tree_to_dsl(ng)
        h = zlib.crc32(dsl_txt.encode("utf-8"))
        key = f"bsubtree:{ng.name}:{tile_res}:{h}"
        if not eng.spatial_has_tile(key):
            ast = eng.parse_dsl_ast(dsl_txt)
            tile_w, tile_h = float(ast["tile"][0]), float(ast["tile"][1])
            eng.eval_dsl(dsl_txt, res_override=tile_res)
            eng.spatial_register_last_pbr(key, tile_w, tile_h)
        return key, None

    # 4. Check if `ref` is an existing Blender Material (`bpy.data.materials`)
    bmat = bpy.data.materials.get(ref)
    if bmat is not None and "bsub3d_dsl" not in bmat:
        # First check if a matching BSubNodeTree exists for this Blender material!
        for candidate_ng in bpy.data.node_groups:
            if candidate_ng.bl_idname == "BSubNodeTree" and (
                candidate_ng.name == bmat.name or getattr(candidate_ng, "material_name", "") == bmat.name
            ):
                return _ensure_tile_in_rust(eng, candidate_ng.name, tile_res, search_dirs, is_decal=is_decal)

        # Otherwise extract Principled BSDF images or constant values
        key = f"bmat:{bmat.name}"
        if not eng.spatial_has_tile(key):
            bsdf = None
            if bmat.use_nodes and bmat.node_tree is not None:
                bsdf = next((n for n in bmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                c = tuple(float(v) for v in bmat.diffuse_color[:3])
                return "", (c, float(bmat.roughness), float(bmat.metallic))

            alb_img = _find_linked_image(bsdf.inputs["Base Color"])
            rgh_img = _find_linked_image(bsdf.inputs["Roughness"])
            met_img = _find_linked_image(bsdf.inputs["Metallic"])
            nrm_img = _find_linked_image(bsdf.inputs["Normal"])

            def_col = tuple(float(v) for v in bsdf.inputs["Base Color"].default_value[:3])
            def_r = float(bsdf.inputs["Roughness"].default_value)
            def_m = float(bsdf.inputs["Metallic"].default_value)

            # Check if purely solid (no linked images)
            if alb_img is None and rgh_img is None and met_img is None and nrm_img is None:
                return "", (def_col, def_r, def_m)

            ref_img = alb_img or rgh_img or met_img or nrm_img
            assert ref_img is not None
            tw, th = min(int(ref_img.size[0]), tile_res), min(int(ref_img.size[1]), tile_res)
            tw, th = max(tw, 64), max(th, 64)

            if alb_img is not None:
                sw, sh, abuf = _img_to_f32_rgba(alb_img)
                abuf = _resize_nn_rgba(abuf, sw, sh, tw, th)
                alb_srgb = alb_img.colorspace_settings.name.lower() in ("srgb", "standard")
            else:
                abuf = np.empty(tw * th * 4, dtype=np.float32)
                abuf[0::4] = def_col[0]
                abuf[1::4] = def_col[1]
                abuf[2::4] = def_col[2]
                abuf[3::4] = 1.0
                alb_srgb = False

            rbuf = None
            if rgh_img is not None:
                sw, sh, tmp = _img_to_f32_rgba(rgh_img)
                tmp = _resize_nn_rgba(tmp, sw, sh, tw, th)
                rbuf = np.ascontiguousarray(tmp[0::4], dtype=np.float32)

            mbuf = None
            if met_img is not None:
                sw, sh, tmp = _img_to_f32_rgba(met_img)
                tmp = _resize_nn_rgba(tmp, sw, sh, tw, th)
                mbuf = np.ascontiguousarray(tmp[0::4], dtype=np.float32)

            nbuf = None
            if nrm_img is not None:
                sw, sh, tmp = _img_to_f32_rgba(nrm_img)
                tmp = _resize_nn_rgba(tmp, sw, sh, tw, th)
                nbuf = np.ascontiguousarray(tmp.reshape((-1, 4))[:, :3].reshape(-1), dtype=np.float32)

            eng.spatial_register_tile_raw(
                key,
                tw,
                th,
                1.0,
                1.0,
                abuf,
                albedo_is_srgb=alb_srgb,
                rough_f=rbuf,
                metal_f=mbuf,
                normal_rgb=nbuf,
                default_rough=def_r,
                default_metal=def_m,
                flip_y=True,
            )
        return key, None

    # 5. Check if `ref` is an existing `bpy.data.images` datablock
    bimg = bpy.data.images.get(ref)
    if bimg is not None and bimg.has_data:
        key = f"bimg:{bimg.name}:{bimg.size[0]}x{bimg.size[1]}"
        if not eng.spatial_has_tile(key):
            w, h, rgba = _img_to_f32_rgba(bimg)
            alb_srgb = bimg.colorspace_settings.name.lower() in ("srgb", "standard")
            eng.spatial_register_tile_raw(
                key,
                w,
                h,
                1.0,
                1.0,
                rgba,
                albedo_is_srgb=alb_srgb,
                default_rough=0.45,
                default_metal=0.0,
                flip_y=True,
            )
        return key, None

    return "", ((0.5, 0.5, 0.5), 0.5, 0.0)


# ---------------------------------------------------------------------------
# Lightweight 6-Node Principled BSDF Material Updater (ZERO Shader Recompile!)
# ---------------------------------------------------------------------------


def _ensure_spatial_image(name: str, res: int, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.get(name)
    if img is None or img.size[0] != res or img.size[1] != res:
        old = img
        img = bpy.data.images.new(name=name, width=res, height=res, alpha=False, float_buffer=False)
        try:
            img.colorspace_settings.name = colorspace
        except Exception:
            pass
        if old is not None:
            old.user_remap(img)
            bpy.data.images.remove(old)
            img.name = name
    else:
        try:
            if img.colorspace_settings.name != colorspace:
                img.colorspace_settings.name = colorspace
        except Exception:
            pass
    return img


def _ensure_fast_bsdf_material(
    mat_name: str,
    res: int,
    eng: BSubEngine,
) -> bpy.types.Material:
    """Create or update a 6-node Principled BSDF material backed by Rust-compiled PBR buffers."""
    mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nt = mat.node_tree

    img_alb = _ensure_spatial_image(f"BSub3D_{mat_name}_Albedo", res, "sRGB")
    img_rgh = _ensure_spatial_image(f"BSub3D_{mat_name}_Roughness", res, "Non-Color")
    img_met = _ensure_spatial_image(f"BSub3D_{mat_name}_Metallic", res, "Non-Color")
    img_nrm = _ensure_spatial_image(f"BSub3D_{mat_name}_Normal", res, "Non-Color")

    # Fast zero-flip upload straight from Rust buffers (y = 0 is UV v = 0)
    for ch_idx, img in ((0, img_alb), (1, img_rgh), (2, img_met), (3, img_nrm)):
        buf = eng.spatial_get_output_rgba_f32(ch_idx, res)
        img.pixels.foreach_set(buf)
        img.update()
        img.update_tag()

    # Force immediate 3D Viewport redraw (especially when triggered from a live timer!)
    wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        for win in wm.windows:
            scr = getattr(win, "screen", None)
            if scr is not None:
                for area in scr.areas:
                    if area.type in ("VIEW_3D", "NODE_EDITOR"):
                        area.tag_redraw()

    # Reuse existing 6-node graph if already wired -> ZERO GPU shader kernel recompilation!
    if (
        mat.get("bsub3d_fast_bsdf")
        and nt.nodes.get("BSub3D_BSDF") is not None
        and nt.nodes.get("BSub3D_TexAlb") is not None
        and nt.nodes.get("BSub3D_TexNrm") is not None
    ):
        nt.nodes["BSub3D_TexAlb"].image = img_alb
        nt.nodes["BSub3D_TexRgh"].image = img_rgh
        nt.nodes["BSub3D_TexMet"].image = img_met
        nt.nodes["BSub3D_TexNrm"].image = img_nrm
        return mat

    nt.nodes.clear()

    uv_node = nt.nodes.new("ShaderNodeUVMap")
    uv_node.name = "BSub3D_UV"
    uv_node.uv_map = AUTO_UV_NAME
    uv_node.location = (-760, 0)

    def make_tex(name: str, img: bpy.types.Image, loc: tuple[float, float]):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.name = name
        t.image = img
        t.location = loc
        nt.links.new(uv_node.outputs["UV"], t.inputs["Vector"])
        return t

    t_alb = make_tex("BSub3D_TexAlb", img_alb, (-480, 320))
    t_rgh = make_tex("BSub3D_TexRgh", img_rgh, (-480, 60))
    t_met = make_tex("BSub3D_TexMet", img_met, (-480, -200))
    t_nrm = make_tex("BSub3D_TexNrm", img_nrm, (-480, -460))

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.name = "BSub3D_NormalMap"
    nmap.space = "TANGENT"
    nmap.uv_map = AUTO_UV_NAME
    nmap.location = (-180, -440)
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "BSub3D_BSDF"
    bsdf.location = (80, 120)
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(t_met.outputs["Color"], bsdf.inputs["Metallic"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "BSub3D_Out"
    out.location = (380, 120)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat["bsub3d_fast_bsdf"] = True
    return mat


# ---------------------------------------------------------------------------
# Main Rust Spatial Stack Compiler Entry Point
# ---------------------------------------------------------------------------


def compile_spatial_stack_rust(
    spec: SpatialStackSpec,
    search_dirs: Optional[list[Path]] = None,
    preserve_existing_empties: bool = False,
    assign_to_meshes: bool = True,
    force_reuv: bool = False,
) -> tuple[bpy.types.Material, list[bpy.types.Object], list[bpy.types.Object]]:
    """Compile a `SpatialStackSpec` in Rust into a fast 6-node `Principled BSDF` material."""
    from .spatial_nodes import _mesh_matches, ensure_volume_empty

    dirs: list[Path] = list(search_dirs or [])
    if bpy.data.filepath:
        dirs.append(Path(bpy.data.filepath).resolve().parent)
    repo_examples = Path(__file__).resolve().parent.parent.parent / "examples" / "spatial"
    if repo_examples.is_dir():
        dirs.append(repo_examples)

    # 1. Ensure all shared Volume & Decal Empties exist
    vol_names = list(spec.volumes.keys())
    vol_index_map: dict[str, int] = {}
    vol_empties: dict[str, bpy.types.Object] = {}
    decal_empties: dict[int, bpy.types.Object] = {}
    all_empties: list[bpy.types.Object] = []

    for vi, vname in enumerate(vol_names):
        vol = spec.volumes[vname]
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
        vol_index_map[vname] = vi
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

    # 2. Gather participating meshes & ensure non-overlapping `BSub_AutoUV`
    scene_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if spec.meshes:
        target_meshes = [o for o in scene_meshes if _mesh_matches(o.name, spec.meshes)]
    else:
        target_meshes = scene_meshes

    if not target_meshes:
        raise ValueError("No Mesh objects in scene to compile spatial material onto")

    ensure_auto_uv_atlas(target_meshes, force_repack=force_reuv)
    mesh_index_map = {o.name: i for i, o in enumerate(target_meshes)}

    # 3. Extract evaluated geometry & bake once in Rust (cached by mesh_hash + res!)
    res = max(128, min(int(spec.res), 4096))
    tile_res = min(max(res, 512), 1024)
    eng = get_session(f"spatial:{spec.name}")

    verts, normals, uvs, orig_uvs, mesh_ids, tri_count, mesh_hash = _extract_evaluated_triangles(target_meshes)
    if force_reuv or not eng.spatial_has_mesh_bake(mesh_hash, res):
        ao_rays = 16 if res <= 1024 else 12
        eng.spatial_upload_mesh(
            verts,
            normals,
            uvs,
            mesh_ids,
            tri_count,
            res,
            mesh_hash,
            orig_uvs=orig_uvs,
            ao_rays=ao_rays,
        )

    # 4. Build normalized Rust spatial program + upload referenced material tiles
    prog_lines: list[str] = [f"HDR\tcontact_ao={spec.contact_ao:.4g}"]

    for vname in vol_names:
        vol = spec.volumes[vname]
        e_obj = vol_empties[vname]
        inv_m, ortho_inv, (hx, hy, hz) = _effective_empty_transforms(e_obj)
        prog_lines.append(
            f"VOL\tshape={vol.shape.lower()}\tinv={_fmt_mat16(inv_m)}\tortho={_fmt_mat16(ortho_inv)}"
            f"\the={hx:.6g},{hy:.6g},{hz:.6g}\tfeather={vol.feather:.6g}"
            f"\tinvert={1 if vol.invert else 0}\tnoise={vol.noise:.4g}\tnoise_scale={vol.noise_scale:.4g}"
        )

    # Support legacy programmatic `spec.base_material` if present
    layers_to_eval = list(spec.layers)
    if spec.base_material:
        from .spatial_dsl import LayerSpec

        layers_to_eval.insert(
            0,
            LayerSpec(
                name="base",
                content=FillContent(
                    material=spec.base_material,
                    proj=spec.base_proj,
                    axis=spec.base_axis,
                    scale=spec.base_scale,
                    blend=spec.base_blend,
                    bump=spec.base_bump,
                ),
                influence=1.0,
            ),
        )

    for idx, layer in enumerate(layers_to_eval):
        if not layer.enabled:
            continue
        # Resolve mesh indices for this layer's Selection
        m_ids_str = ""
        if layer.select.meshes:
            matched_ids = [
                str(mesh_index_map[o.name])
                for o in target_meshes
                if _mesh_matches(o.name, layer.select.meshes)
            ]
            # If layer specifies meshes that don't exist in target_meshes, use impossible ID 65534 so it skips cleanly
            m_ids_str = ",".join(matched_ids) if matched_ids else "65534"

        c = layer.content
        if isinstance(c, FillContent):
            tkey, solid = _ensure_tile_in_rust(eng, c.material or "#4a5058:r=0.50:m=0.0", tile_res, dirs)
            # Optional cylindrical reference volume (uses ONLY position + rotation via ortho_inv, NEVER scale!)
            pvol_str = ""
            if c.proj == "cylindrical":
                pvn = c.proj_volume
                if not pvn and layer.select.volumes:
                    pvn = next(
                        (v.volume_name for v in layer.select.volumes if v.op == "add"),
                        layer.select.volumes[0].volume_name,
                    )
                if pvn and pvn in vol_index_map:
                    pvol_str = f"\tpvol={vol_index_map[pvn]}"

            s_part = (
                f"\tsolid={solid[0][0]:.6g},{solid[0][1]:.6g},{solid[0][2]:.6g},{solid[1]:.4g},{solid[2]:.4g}"
                if solid is not None
                else f"\ttile={tkey}"
            )
            prog_lines.append(
                f"FILL{s_part}\tinf={layer.influence:.4g}\tmode={c.blend_mode}\tproj={c.proj}\taxis={c.axis}"
                f"{pvol_str}\tscale={c.scale:.5g}\tblend={c.blend:.4g}\tbump={c.bump:.4g}"
                f"\thb={c.height_blend:.4g}\thoff={c.height_offset:.5g}"
                + (f"\tmeshes={m_ids_str}" if m_ids_str else "")
            )
        elif isinstance(c, AdjustContent):
            prog_lines.append(
                f"ADJ\tinf={layer.influence:.4g}\th={c.hue:.4g}\ts={c.sat:.4g}\tv={c.val:.4g}"
                f"\tradd={c.rough_add:.4g}\trmul={c.rough_mul:.4g}\tmadd={c.metal_add:.4g}"
                + (f"\tmeshes={m_ids_str}" if m_ids_str else "")
            )
        elif isinstance(c, DecalContent):
            tkey, _ = _ensure_tile_in_rust(eng, c.source, tile_res, dirs, is_decal=True)
            orig_idx = idx - (1 if spec.base_material else 0)
            d_obj = decal_empties.get(orig_idx)
            if d_obj is not None:
                inv_m, _, _ = _effective_empty_transforms(d_obj)
                fwd_w = (d_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            else:
                inv_m = Matrix.Identity(4)
                fwd_w = Vector((0.0, 0.0, 1.0))

            amode = c.alpha_mode.lower()
            if amode == "auto":
                amode = "height" if c.source.lower().endswith(".bsub") else "alpha"
            prog_lines.append(
                f"DECAL\ttile={tkey}\tinf={layer.influence:.4g}"
                f"\trect={c.rect[0]:.5g},{c.rect[1]:.5g},{c.rect[2]:.5g},{c.rect[3]:.5g}"
                f"\tinv={_fmt_mat16(inv_m)}\tfwd={fwd_w.x:.6g},{fwd_w.y:.6g},{fwd_w.z:.6g}"
                f"\tcutoff={c.angle_cutoff:.4g}\trough={c.roughness:.4g}\tmetal={c.metallic:.4g}"
                f"\theight={c.height:.5g}\twear={c.wear:.4g}\twscale={c.wear_scale:.4g}\tamode={amode}"
                + (f"\tmeshes={m_ids_str}" if m_ids_str else "")
            )

        for vop in layer.select.volumes:
            if vop.volume_name in vol_index_map:
                vi = vol_index_map[vop.volume_name]
                f_str = f"\tfeather={vop.feather:.6g}" if vop.feather is not None else ""
                prog_lines.append(
                    f"VOP\tv={vi}\top={vop.op}\tinvert={1 if vop.invert else 0}{f_str}"
                )

        for mt in layer.mask:
            extra = ""
            if mt.kind == "grunge":
                extra = (
                    f"\tstyle={mt.style}\tscale={mt.scale:.4g}\tbalance={mt.balance:.4g}"
                    f"\tcontrast={mt.contrast:.4g}\tdetail={mt.detail:.4g}\tseed={mt.seed}"
                    f"\ttile={mt.tile:.4g}\tblend={mt.blend:.4g}\tmcontrast=1.0\tbias={mt.bias:.4g}"
                )
            elif mt.kind == "tex":
                tkey, _ = _ensure_tile_in_rust(eng, mt.source, min(tile_res, 512), dirs)
                extra = (
                    f"\ttile={tkey}\tch={mt.channel}\ttsize={mt.tile:.4g}\tblend={mt.blend:.4g}"
                    f"\tcontrast={mt.contrast:.4g}\tbias={mt.bias:.4g}"
                )
            elif mt.kind in ("slope", "height"):
                extra = f"\tmin={mt.min_val:.4g}\tmax={mt.max_val:.4g}"
            elif mt.kind == "noise":
                extra = (
                    f"\tscale={mt.scale:.4g}\tdetail={mt.detail:.4g}"
                    f"\tcontrast={mt.contrast:.4g}\tbias={mt.bias:.4g}"
                )
            else:
                extra = f"\tcontrast={mt.contrast:.4g}\tbias={mt.bias:.4g}"

            prog_lines.append(
                f"MASK\tkind={mt.kind}\top={mt.op}\tw={mt.weight:.4g}"
                f"\tomin={mt.out_min:.4g}\tomax={mt.out_max:.4g}\tinvert={1 if mt.invert else 0}{extra}"
            )

    program_str = "\n".join(prog_lines)
    elapsed_ms = eng.spatial_compile(mesh_hash, res, program_str)

    # 5. Update the 6-node Principled BSDF material (ZERO shader recompile!)
    mat = _ensure_fast_bsdf_material(spec.name, res, eng)
    mat["bsub3d_dsl"] = format_spatial_dsl(spec)
    mat["bsub3d_last_ms"] = float(elapsed_ms)
    mat["bsub3d_mesh_hash"] = str(mesh_hash)
    bpy.context.scene["bsub3d_dsl"] = mat["bsub3d_dsl"]

    assigned: list[bpy.types.Object] = []
    if assign_to_meshes:
        for m_obj in target_meshes:
            if m_obj.data.materials:
                m_obj.data.materials[0] = mat
            else:
                m_obj.data.materials.append(mat)
            assigned.append(m_obj)

    return mat, all_empties, assigned
