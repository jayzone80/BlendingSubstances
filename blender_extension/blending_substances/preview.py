"""Live GPU node thumbnails (cached unit-quad batches), zero-click 2D view,
downstream pinning, and automatic .bsub file/text hot-reloading."""

from __future__ import annotations

import os
import time
from pathlib import Path

import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from .bridge import get_session

# GPU texture cache: (tree_name, channel) -> (merkle_hash, thumb_px, GPUTexture)
_GPU_THUMB_CACHE: dict[tuple[str, str], tuple[int, int, gpu.types.GPUTexture]] = {}

# Last uploaded 2D Image Editor state: tree_name -> (channel, merkle_hash, size, tile_2x2, grid_overlay, grid_steps)
_LAST_2D_STATE: dict[str, tuple[str, int, int, bool, bool, int]] = {}

# Reusable GPU shaders & unit-quad batches (zero per-frame allocations!)
_IMG_SHADER = None
_COL_SHADER = None
_IMG_BATCH = None
_COL_BATCH = None

# Hot-reload tracking: tree_name -> (filepath, mtime_ns, text_hash)
_HOT_RELOAD_STATE: dict[str, tuple[str, int, int]] = {}
_LAST_HOT_CHECK_TIME = 0.0

_DRAW_HANDLER = None
_TIMER_REGISTERED = False


def _ensure_gpu_batches():
    global _IMG_SHADER, _COL_SHADER, _IMG_BATCH, _COL_BATCH
    if _IMG_SHADER is None:
        _IMG_SHADER = gpu.shader.from_builtin("IMAGE")
        _IMG_BATCH = batch_for_shader(
            _IMG_SHADER,
            "TRI_FAN",
            {
                "pos": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                "texCoord": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            },
        )
    if _COL_SHADER is None:
        _COL_SHADER = gpu.shader.from_builtin("UNIFORM_COLOR")
        _COL_BATCH = batch_for_shader(
            _COL_SHADER,
            "TRI_FAN",
            {"pos": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))},
        )
    return _IMG_SHADER, _COL_SHADER, _IMG_BATCH, _COL_BATCH


def mark_hot_reload_synced(tree_name: str, filepath: str, text_content: str) -> None:
    """Record current file mtime & text hash after Blender reads/writes DSL so we don't bounce-reload."""
    mtime_ns = 0
    if filepath:
        try:
            p = Path(bpy.path.abspath(filepath))
            if p.is_file():
                mtime_ns = p.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
    _HOT_RELOAD_STATE[tree_name] = (filepath or "", mtime_ns, hash(text_content))


def resolve_node_preview_channel(node: bpy.types.Node) -> tuple[str | None, bool]:
    """Return `(channel_name, is_color)` for a node's selected output."""
    if node is None:
        return None, False
    if node.bl_idname == "BSubOutputNode":
        ch = getattr(node, "preview_channel", "@sheet")
        return ch, ch in ("@albedo", "@sheet")

    out_idx = getattr(node, "preview_output", "0")
    if out_idx == "1" and getattr(node, "var_name2", ""):
        return node.var_name2, False

    var = getattr(node, "var_name", "")
    if not var:
        return None, False
    is_color = node.bl_idname in ("BSubGradMapNode", "BSubConstColorNode")
    if not is_color and node.outputs and node.outputs[0].bl_idname == "BSubColorSocket":
        is_color = True
    return var, is_color


def get_preview_target_node(tree: bpy.types.NodeTree) -> tuple[bpy.types.Node | None, bool]:
    """Return `(target_node, is_pinned)` for the 2D View."""
    pinned_name = getattr(tree, "pinned_node_name", "")
    if pinned_name:
        pinned = tree.nodes.get(pinned_name)
        if pinned is not None:
            return pinned, True
    return tree.nodes.active, False


def _ensure_preview_image(size: int) -> bpy.types.Image:
    name = "BSub_Preview"
    img = bpy.data.images.get(name)
    if img is None or not img.has_data or img.size[0] != size or img.size[1] != size or not img.is_float:
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(
            name=name,
            width=size,
            height=size,
            alpha=True,
            float_buffer=True,
        )

    cur_cs = img.colorspace_settings.name
    if cur_cs not in ("Non-Color", "Raw"):
        for cs in ("Non-Color", "Raw", "Linear Rec.709"):
            try:
                img.colorspace_settings.name = cs
                break
            except TypeError:
                continue
    return img


def _tag_redraw_areas(area_types: tuple[str, ...]) -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        if win.screen is None:
            continue
        for area in win.screen.areas:
            if area.type in area_types:
                area.tag_redraw()


def sync_2d_preview(tree: bpy.types.NodeTree, force: bool = False) -> bool:
    """Update `BSub_Preview` in the Image Editor for the pinned (or active) node."""
    if tree is None or getattr(tree, "bl_idname", "") != "BSubNodeTree":
        return False

    target, _ = get_preview_target_node(tree)
    channel, _ = resolve_node_preview_channel(target)
    if not channel:
        return False

    try:
        engine = get_session(tree.name)
    except Exception:
        return False

    ch_hash = engine.get_channel_hash(channel)
    if ch_hash == 0:
        return False

    size = int(getattr(tree, "preview_res", "512"))
    tile_2x2 = bool(getattr(tree, "preview_tile_2x2", False))
    grid_overlay = bool(getattr(tree, "preview_grid_overlay", False))
    grid_steps = int(getattr(tree, "preview_grid_steps", 10))
    state = (channel, ch_hash, size, tile_2x2, grid_overlay, grid_steps)
    if not force and _LAST_2D_STATE.get(tree.name) == state:
        return False

    try:
        rgba = engine.get_preview_rgba_f32(
            channel=channel,
            target_size=size,
            flip_y=True,
            encode_srgb_color=True,
            tile_2x2=tile_2x2,
        )
        if grid_overlay:
            engine.overlay_uv_grid_rgba_f32(rgba, size, size, major_steps=grid_steps, bottom_up=True)
    except Exception:
        return False

    img = _ensure_preview_image(size)
    img.pixels.foreach_set(rgba)
    img.update()
    img.update_tag()
    _LAST_2D_STATE[tree.name] = state
    _tag_redraw_areas(("IMAGE_EDITOR",))
    return True


def _get_or_upload_gpu_thumb(
    tree_name: str,
    engine,
    channel: str,
    thumb_px: int = 128,
) -> gpu.types.GPUTexture | None:
    ch_hash = engine.get_channel_hash(channel)
    if ch_hash == 0:
        return None
    key = (tree_name, channel)
    cached = _GPU_THUMB_CACHE.get(key)
    if cached is not None and cached[0] == ch_hash and cached[1] == thumb_px:
        return cached[2]

    try:
        rgba = engine.get_preview_rgba_f32(
            channel=channel,
            target_size=thumb_px,
            flip_y=True,
            encode_srgb_color=True,
            tile_2x2=False,
        )
        gbuf = gpu.types.Buffer("FLOAT", thumb_px * thumb_px * 4, rgba)
        tex = gpu.types.GPUTexture((thumb_px, thumb_px), format="RGBA32F", data=gbuf)
    except Exception:
        return None

    _GPU_THUMB_CACHE[key] = (ch_hash, thumb_px, tex)
    return tex


def _draw_node_thumbnails() -> None:
    ctx = bpy.context
    space = getattr(ctx, "space_data", None)
    if space is None or getattr(space, "tree_type", "") != "BSubNodeTree":
        return
    tree = getattr(space, "node_tree", None)
    if tree is None:
        return

    mode = getattr(tree, "thumb_mode", "ALL")
    if mode == "OFF":
        return

    try:
        engine = get_session(tree.name)
        img_shader, col_shader, img_batch, col_batch = _ensure_gpu_batches()
    except Exception:
        return

    ui_scale = float(ctx.preferences.system.ui_scale)
    disp_size = float(getattr(tree, "thumb_size", 96)) * ui_scale
    pad_y = 8.0 * ui_scale
    border = 2.0 * ui_scale
    border_size = disp_size + 2.0 * border
    pinned_name = getattr(tree, "pinned_node_name", "")
    active_node = tree.nodes.active

    gpu.state.blend_set("ALPHA")
    try:
        for node in tree.nodes:
            if getattr(node, "hide", False):
                continue
            is_pinned = bool(pinned_name and node.name == pinned_name)
            is_active = node == active_node
            is_selected = getattr(node, "select", False)
            if mode == "ACTIVE" and not (is_pinned or is_active or is_selected):
                continue

            channel, _ = resolve_node_preview_channel(node)
            if not channel:
                continue
            tex = _get_or_upload_gpu_thumb(tree.name, engine, channel, thumb_px=128)
            if tex is None:
                continue

            loc = getattr(node, "location_absolute", node.location)
            x0 = float(loc.x) * ui_scale
            y0 = float(loc.y) * ui_scale + pad_y

            if is_pinned:
                bcol = (1.0, 0.72, 0.14, 1.0)
            elif is_active:
                bcol = (0.38, 0.82, 1.0, 0.95)
            else:
                bcol = (0.10, 0.10, 0.10, 0.90)

            # Border quad via matrix transform (zero allocation)
            with gpu.matrix.push_pop():
                gpu.matrix.translate((x0 - border, y0 - border, 0.0))
                gpu.matrix.scale((border_size, border_size, 1.0))
                col_shader.bind()
                col_shader.uniform_float("color", bcol)
                col_batch.draw(col_shader)

            # Live thumbnail quad via matrix transform (zero allocation)
            with gpu.matrix.push_pop():
                gpu.matrix.translate((x0, y0, 0.0))
                gpu.matrix.scale((disp_size, disp_size, 1.0))
                img_shader.bind()
                img_shader.uniform_sampler("image", tex)
                img_batch.draw(img_shader)
    finally:
        gpu.state.blend_set("NONE")


def _check_hot_reload_for_trees() -> None:
    """Check watched .bsub files on disk and linked Blender Text datablocks for external edits."""
    from . import dsl_sync
    from .nodetree import is_sync_locked

    if is_sync_locked():
        return

    for tree in bpy.data.node_groups:
        if getattr(tree, "bl_idname", "") != "BSubNodeTree":
            continue

        # Auto-hydrate saved .blend graphs once on startup so thumbnails & linked materials are never blank
        if len(tree.nodes) > 0:
            try:
                eng = get_session(tree.name)
                if eng.get_channel_hash("@albedo") == 0:
                    dsl_sync.sync_from_tree_and_eval(tree, force_material_upload=True)
                    _tag_redraw_areas(("VIEW_3D", "NODE_EDITOR", "IMAGE_EDITOR"))
                    continue
            except Exception:
                pass

        if not getattr(tree, "hot_reload_dsl", True):
            continue

        prev_path, prev_mtime, prev_text_hash = _HOT_RELOAD_STATE.get(tree.name, ("", 0, 0))

        # 1. External .bsub file on disk (ideal when an LLM or external editor updates the file)
        fp = getattr(tree, "dsl_filepath", "")
        if fp:
            abs_p = bpy.path.abspath(fp)
            try:
                st = os.stat(abs_p)
                mtime = st.st_mtime_ns
            except OSError:
                mtime = 0
            if mtime and (fp != prev_path or mtime != prev_mtime):
                try:
                    src = Path(abs_p).read_text(encoding="utf-8")
                    if src.strip():
                        dsl_sync.apply_dsl_to_tree(tree, src, preserve_existing_layout=True)
                        mark_hot_reload_synced(tree.name, fp, src)
                        continue
                except Exception as exc:
                    tree.last_error = f"Hot reload: {exc}"
                    tree.last_status = "DSL Error (see panel)"
                    # Record mtime so we don't spam re-parse on the same broken save
                    _HOT_RELOAD_STATE[tree.name] = (fp, mtime, prev_text_hash)
                    continue

        # 2. Internal Blender Text datablock edits
        txt = getattr(tree, "dsl_text", None)
        if txt is not None:
            content = txt.as_string()
            h = hash(content)
            if prev_text_hash != 0 and h != prev_text_hash and content.strip():
                try:
                    dsl_sync.apply_dsl_to_tree(tree, content, preserve_existing_layout=True)
                    mark_hot_reload_synced(tree.name, fp, content)
                except Exception as exc:
                    tree.last_error = f"Hot reload: {exc}"
                    tree.last_status = "DSL Error (see panel)"
                    _HOT_RELOAD_STATE[tree.name] = (fp, prev_mtime, h)


def _poll_active_node_timer() -> float | None:
    """Lightweight poll for zero-click 2D preview selection + .bsub hot-reload."""
    global _LAST_HOT_CHECK_TIME
    if not _TIMER_REGISTERED:
        return None
    try:
        wm = bpy.context.window_manager
        if wm is not None:
            seen: set[str] = set()
            for win in wm.windows:
                if win.screen is None:
                    continue
                for area in win.screen.areas:
                    if area.type != "NODE_EDITOR":
                        continue
                    space = area.spaces.active
                    if space is None or getattr(space, "tree_type", "") != "BSubNodeTree":
                        continue
                    tree = getattr(space, "node_tree", None)
                    if tree is None or tree.name in seen:
                        continue
                    seen.add(tree.name)
                    if sync_2d_preview(tree, force=False):
                        area.tag_redraw()

        now = time.monotonic()
        if now - _LAST_HOT_CHECK_TIME >= 0.25:
            _LAST_HOT_CHECK_TIME = now
            _check_hot_reload_for_trees()
    except Exception:
        pass
    return 0.08


from bpy.app.handlers import persistent


@persistent
def _on_load_post(_dummy=None) -> None:
    """Clear stale caches and auto-hydrate all saved BSubNodeTree graphs when any .blend opens."""
    from . import dsl_sync
    from .bridge import clear_sessions
    from .material_link import clear_material_upload_cache

    clear_preview_caches()
    clear_material_upload_cache()
    clear_sessions()

    for tree in bpy.data.node_groups:
        if getattr(tree, "bl_idname", "") != "BSubNodeTree" or len(tree.nodes) == 0:
            continue
        try:
            tree.use_fake_user = True
            res = int(getattr(tree, "preview_res", "512"))
            dsl_sync.sync_from_tree_and_eval(tree, res_override=res, force_material_upload=True)
            fp = getattr(tree, "dsl_filepath", "")
            src = dsl_sync.serialize_tree_to_dsl(tree, include_layout=True)
            mark_hot_reload_synced(tree.name, fp, src)
        except Exception as exc:
            tree.last_error = f"Auto-hydrate: {exc}"

    # Auto-hydrate saved .bsub3d spatial materials (fast Rust compile on cold .blend load)
    try:
        from pathlib import Path
        from .spatial_dsl import parse_spatial_dsl
        from .spatial_nodes import compile_spatial_stack
        from .spatial_ops import _load_ui_from_spec, _snapshot_empty_transforms

        first_spec = None
        first_mat = ""
        for mat in list(bpy.data.materials):
            if "bsub3d_dsl" not in mat:
                continue
            spec = parse_spatial_dsl(mat["bsub3d_dsl"])
            if first_spec is None:
                first_spec, first_mat = spec, mat.name
            fp = mat.get("bsub3d_filepath")
            sdirs = [Path(fp).parent] if fp else []
            compile_spatial_stack(spec, search_dirs=sdirs, preserve_existing_empties=True, assign_to_meshes=False)
        if first_spec is not None and getattr(bpy.context, "scene", None) is not None:
            _load_ui_from_spec(bpy.context, first_spec, mat_name=first_mat)
            _snapshot_empty_transforms()
    except Exception:
        import traceback

        traceback.print_exc()


@persistent
def _on_render_pre(_dummy=None) -> None:
    """Ensure all BSubNodeTrees are hydrated before any Cycles/EEVEE render (including CLI renders)."""
    from . import dsl_sync

    for tree in bpy.data.node_groups:
        if getattr(tree, "bl_idname", "") != "BSubNodeTree" or len(tree.nodes) == 0:
            continue
        try:
            eng = get_session(tree.name)
            if eng.get_channel_hash("@albedo") == 0:
                res = int(getattr(tree, "preview_res", "512"))
                dsl_sync.sync_from_tree_and_eval(tree, res_override=res, force_material_upload=True)
        except Exception as exc:
            tree.last_error = f"Pre-render hydrate: {exc}"


def clear_preview_caches() -> None:
    global _IMG_SHADER, _COL_SHADER, _IMG_BATCH, _COL_BATCH
    _GPU_THUMB_CACHE.clear()
    _LAST_2D_STATE.clear()
    _HOT_RELOAD_STATE.clear()
    _IMG_SHADER = None
    _COL_SHADER = None
    _IMG_BATCH = None
    _COL_BATCH = None


def register_preview_handlers() -> None:
    global _DRAW_HANDLER, _TIMER_REGISTERED
    if _DRAW_HANDLER is None:
        _DRAW_HANDLER = bpy.types.SpaceNodeEditor.draw_handler_add(
            _draw_node_thumbnails, (), "WINDOW", "POST_VIEW"
        )
    if not _TIMER_REGISTERED:
        _TIMER_REGISTERED = True
        bpy.app.timers.register(_poll_active_node_timer, first_interval=0.2, persistent=True)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)
    if _on_render_pre not in bpy.app.handlers.render_pre:
        bpy.app.handlers.render_pre.append(_on_render_pre)


def unregister_preview_handlers() -> None:
    global _DRAW_HANDLER, _TIMER_REGISTERED
    _TIMER_REGISTERED = False
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if _on_render_pre in bpy.app.handlers.render_pre:
        bpy.app.handlers.render_pre.remove(_on_render_pre)
    if _DRAW_HANDLER is not None:
        try:
            bpy.types.SpaceNodeEditor.draw_handler_remove(_DRAW_HANDLER, "WINDOW")
        except Exception:
            pass
        _DRAW_HANDLER = None
    clear_preview_caches()
