"""Master-Detail 3D Viewport UI & Operators for BlendingSubstances Spatial Texturing (.bsub3d).

One `.bsub3d` file = One compiled Blender Material.
UI layout:
  1. Top: Spatial Material selector + Open/Save/Sync
  2. Layer List: clickable stack + neutral Add (+Fill/+Adjust/+Decal), Remove, Move Up/Down
  3. Selected Layer Inspector: live Influence + Blend Mode + [Properties | Selection | Mask] tabs
     with real sliders for Fill/Adjust/Decal, Mesh+Volume Selection (using BSub_Volumes Outliner empties),
     and per-Mask Weight/Range/Grunge/Tex!
  4. One-click Auto-UV PBR Bake & Projector Guide Export
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Vector

from .bridge import get_session
from .spatial_dsl import (
    AdjustContent,
    DecalContent,
    FillContent,
    LayerSpec,
    MaskTermSpec,
    SelectionSpec,
    SpatialStackSpec,
    VolumeOpSpec,
    VolumeSpec,
    format_spatial_dsl,
    parse_spatial_dsl,
)
from .spatial_nodes import VOLUMES_COLLECTION_NAME, compile_spatial_stack

_UI_LOCK = False
_DEBOUNCE_PENDING = False
_DEBOUNCE_DEADLINE = 0.0
_DEBOUNCE_DELAY_SEC = 0.5
_LAST_LOADED_LAYER: tuple[str, int] | None = None
_EMPTY_TRANSFORM_CACHE: dict[str, tuple] = {}
_RECOMPILING_NOW = False


def _list_spatial_materials() -> list[bpy.types.Material]:
    return [m for m in bpy.data.materials if "bsub3d_dsl" in m]


def _material_enum_items(self, context):
    mats = _list_spatial_materials()
    if not mats:
        return [("__NONE__", "(No Spatial Material)", "Open or create a .bsub3d spatial material")]
    return [(m.name, m.name, f"Edit spatial material '{m.name}'") for m in mats]


def _get_active_spatial_material(context) -> bpy.types.Material | None:
    ui = getattr(context.scene, "bsub_spatial_ui", None)
    if ui is not None:
        mname = ui.active_material
        if mname and mname != "__NONE__":
            m = bpy.data.materials.get(mname)
            if m is not None and "bsub3d_dsl" in m:
                return m
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type == "MESH" and obj.active_material is not None:
        if "bsub3d_dsl" in obj.active_material:
            return obj.active_material
    mats = _list_spatial_materials()
    return mats[0] if mats else None


def _get_active_spatial_dsl(context) -> tuple[str | None, Path | None, bpy.types.Material | None]:
    mat = _get_active_spatial_material(context)
    if mat is not None:
        fp = mat.get("bsub3d_filepath")
        return mat["bsub3d_dsl"], (Path(fp) if fp else None), mat
    if "bsub3d_dsl" in context.scene:
        fp = context.scene.get("bsub3d_filepath")
        return context.scene["bsub3d_dsl"], (Path(fp) if fp else None), None
    return None, None, None


def _sync_spec_transforms_from_empties(spec: SpatialStackSpec) -> bool:
    changed = False

    def pull_empty(ename: str):
        e = bpy.data.objects.get(ename) if ename else None
        if e is None:
            return None
        ds = max(abs(float(getattr(e, "empty_display_size", 1.0))), 1e-4)
        return (
            (float(e.location.x), float(e.location.y), float(e.location.z)),
            (
                math.degrees(e.rotation_euler.x),
                math.degrees(e.rotation_euler.y),
                math.degrees(e.rotation_euler.z),
            ),
            (
                abs(float(e.scale.x)) * ds * 2.0,
                abs(float(e.scale.y)) * ds * 2.0,
                abs(float(e.scale.z)) * ds * 2.0,
            ),
        )

    for vname, vol in spec.volumes.items():
        ename = vol.empty_name or f"BSubVol_{vname}"
        res = pull_empty(ename)
        if res is not None:
            vol.loc, vol.rot_deg, vol.size = res
            changed = True

    for layer in spec.layers:
        if isinstance(layer.content, DecalContent):
            res = pull_empty(layer.content.empty_name)
            if res is not None:
                layer.content.loc, layer.content.rot_deg, layer.content.size = res
                changed = True

    return changed


def _volume_empty_poll(self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "EMPTY" and "bsub_decal" not in obj


def _non_spatial_mat_poll(self, mat: bpy.types.Material) -> bool:
    """Allow picking ANY Blender material in the file except Spatial Stacks (prevents recursion)."""
    return mat is not None and "bsub3d_dsl" not in mat


def _srgb_hex_from_rgb(rgb) -> str:
    # Blender COLOR FloatVectorProperty is stored in linear space -> convert to sRGB hex for .bsub3d
    def to_srgb(c: float) -> int:
        c = max(0.0, min(1.0, float(c)))
        s = c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
        return int(round(max(0.0, min(1.0, s)) * 255.0))

    return f"#{to_srgb(rgb[0]):02x}{to_srgb(rgb[1]):02x}{to_srgb(rgb[2]):02x}"


def _parse_hex_inline_to_ui(mat_ref: str) -> tuple[tuple[float, float, float], float, float]:
    s = mat_ref.strip()
    parts = s.split(":")
    h = parts[0].lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (0.15, 0.17, 0.20), 0.55, 0.0

    def to_lin(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    col = (
        to_lin(int(h[0:2], 16) / 255.0),
        to_lin(int(h[2:4], 16) / 255.0),
        to_lin(int(h[4:6], 16) / 255.0),
    )
    rough = 0.55
    metal = 0.0
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            kl = k.strip().lower()
            if kl in ("r", "rough", "roughness"):
                rough = float(v)
            elif kl in ("m", "metal", "metallic"):
                metal = float(v)
    return col, rough, metal


def _load_ui_from_spec(
    context,
    spec: SpatialStackSpec,
    mat_name: str = "",
    select_layer: int | None = None,
    select_mask: int | None = None,
    reset_source_mode: bool = False,
) -> None:
    """Populate `scene.bsub_spatial_ui` sliders from the currently selected layer & mask."""
    global _UI_LOCK, _LAST_LOADED_LAYER
    ui = getattr(context.scene, "bsub_spatial_ui", None)
    if ui is None:
        return
    _UI_LOCK = True
    try:
        if mat_name and any(m.name == mat_name for m in _list_spatial_materials()):
            try:
                ui.active_material = mat_name
            except TypeError:
                pass

        res_str = str(spec.res) if str(spec.res) in ("512", "1024", "2048") else "1024"
        ui.spatial_res = res_str

        if not spec.layers:
            ui.active_layer_index = 0
            _LAST_LOADED_LAYER = None
            return
        target_layer = ui.active_layer_index if select_layer is None else select_layer
        idx = max(0, min(target_layer, len(spec.layers) - 1))
        ui.active_layer_index = idx
        if select_mask is not None:
            ui.active_mask_index = max(0, select_mask)
        lyr = spec.layers[idx]

        layer_key = (mat_name or spec.name, idx)
        layer_changed = reset_source_mode or (_LAST_LOADED_LAYER != layer_key)
        _LAST_LOADED_LAYER = layer_key

        ui.layer_name = lyr.name
        ui.layer_influence = float(lyr.influence)

        c = lyr.content
        if isinstance(c, FillContent):
            ui.fill_material = c.material
            if c.material.strip().startswith("#"):
                if layer_changed:
                    ui.fill_source_mode = "COLOR"
                col, rgh, met = _parse_hex_inline_to_ui(c.material)
                ui.fill_color = col
                ui.fill_rough = rgh
                ui.fill_metal = met
                ui.fill_mat_ptr = None
            else:
                bm = bpy.data.materials.get(c.material)
                if bm is None and c.material.endswith(".bsub"):
                    bm = bpy.data.materials.get(Path(c.material).stem)
                if bm is not None and "bsub3d_dsl" not in bm:
                    if layer_changed:
                        ui.fill_source_mode = "BSUB" if c.material.endswith(".bsub") else "MATERIAL"
                    ui.fill_mat_ptr = bm
                elif c.material.endswith(".bsub"):
                    if layer_changed:
                        ui.fill_source_mode = "BSUB"
                    ui.fill_mat_ptr = None
                else:
                    if layer_changed:
                        ui.fill_source_mode = "MATERIAL"
                    ui.fill_mat_ptr = None
            ui.fill_proj = c.proj if c.proj in ("triplanar", "cylindrical", "uv") else "triplanar"
            ui.fill_blend_mode = (
                c.blend_mode
                if c.blend_mode in ("normal", "multiply", "screen", "overlay", "soft_light", "add", "darken", "lighten")
                else "normal"
            )
            ui.fill_axis = c.axis if c.axis in ("x", "y", "z") else "z"
            ui.fill_scale = float(c.scale)
            ui.fill_bump = float(c.bump)
            ui.fill_height_blend = float(c.height_blend)
            ui.fill_height_offset = float(c.height_offset)
        elif isinstance(c, AdjustContent):
            ui.adj_hue = float(c.hue)
            ui.adj_sat = float(c.sat)
            ui.adj_val = float(c.val)
            ui.adj_rough_add = float(c.rough_add)
            ui.adj_metal_add = float(c.metal_add)
        elif isinstance(c, DecalContent):
            ui.decal_source = c.source
            ui.decal_rect = tuple(float(v) for v in c.rect)
            ui.decal_angle = float(c.angle_cutoff)
            ui.decal_wear = float(c.wear)
            ui.decal_alpha_mode = c.alpha_mode if c.alpha_mode in ("auto", "alpha", "height", "luma", "inv_luma") else "auto"

        # Sync per-layer volume feather sliders (keeps shared volumes neutral!)
        ui.layer_vol_items.clear()
        for vop in lyr.select.volumes:
            item = ui.layer_vol_items.add()
            vspec = spec.volumes.get(vop.volume_name)
            eff_f = vop.feather if vop.feather is not None else (vspec.feather if vspec else 0.001)
            item.feather = max(0.0, float(eff_f))

        if lyr.mask:
            m_idx = max(0, min(ui.active_mask_index, len(lyr.mask) - 1))
            ui.active_mask_index = m_idx
            m = lyr.mask[m_idx]
            ui.mask_op = m.op if m.op in ("add", "subtract", "intersect") else "add"
            ui.mask_weight = float(m.weight)
            ui.mask_out_min = float(m.out_min)
            ui.mask_out_max = float(m.out_max)
            ui.mask_contrast = float(m.contrast)
            ui.mask_bias = float(m.bias)
            ui.mask_invert = bool(m.invert)
            ui.mask_dist = float(m.dist)
            ui.mask_radius = float(m.radius)
            ui.mask_scale = float(m.scale)
            ui.mask_detail = float(m.detail)
            ui.mask_grunge_style = m.style if m.style in ("smudges", "scratches", "water_stains", "streaks", "dirt") else "dirt"
            ui.mask_tile = float(m.tile)
            ui.mask_balance = float(m.balance)
            ui.mask_seed = int(m.seed)
            ui.mask_tex_source = m.source
            ui.mask_tex_channel = m.channel
    finally:
        _UI_LOCK = False


def _empty_sig(obj: bpy.types.Object) -> tuple:
    mw = obj.matrix_world
    return (
        round(float(mw[0][0]), 5),
        round(float(mw[0][1]), 5),
        round(float(mw[0][2]), 5),
        round(float(mw[0][3]), 5),
        round(float(mw[1][0]), 5),
        round(float(mw[1][1]), 5),
        round(float(mw[1][2]), 5),
        round(float(mw[1][3]), 5),
        round(float(mw[2][0]), 5),
        round(float(mw[2][1]), 5),
        round(float(mw[2][2]), 5),
        round(float(mw[2][3]), 5),
        round(float(obj.empty_display_size), 5),
    )


def _snapshot_empty_transforms() -> None:
    """Record current Volume/Decal Empty transforms so live depsgraph edits detect only real changes."""
    _EMPTY_TRANSFORM_CACHE.clear()
    for o in bpy.data.objects:
        if o.type == "EMPTY" and ("bsub_volume_name" in o or "bsub_decal" in o):
            _EMPTY_TRANSFORM_CACHE[o.name] = _empty_sig(o)


def _recompile_and_store(
    context,
    spec: SpatialStackSpec,
    filepath: Path | None = None,
    preserve_empties: bool = True,
    select_layer: int | None = None,
    select_mask: int | None = None,
    reset_source_mode: bool = False,
    force_reuv: bool = False,
):
    global _RECOMPILING_NOW
    _RECOMPILING_NOW = True
    try:
        search_dirs = [filepath.parent] if filepath is not None else []
        mat, empties, assigned = compile_spatial_stack(
            spec,
            search_dirs=search_dirs,
            preserve_existing_empties=preserve_empties,
            assign_to_meshes=True,
            force_reuv=force_reuv,
        )
        dsl_str = mat.get("bsub3d_dsl", format_spatial_dsl(spec))
        if filepath is not None:
            context.scene["bsub3d_filepath"] = str(filepath)
            mat["bsub3d_filepath"] = str(filepath)

        tname = f"{spec.name}.bsub3d"
        txt = bpy.data.texts.get(tname) or bpy.data.texts.new(tname)
        txt.clear()
        txt.write(dsl_str)
        _load_ui_from_spec(
            context,
            spec,
            mat_name=mat.name,
            select_layer=select_layer,
            select_mask=select_mask,
            reset_source_mode=reset_source_mode,
        )
        _snapshot_empty_transforms()
        return mat, empties, assigned
    finally:
        _RECOMPILING_NOW = False


def _flush_debounced_spatial_recompile():
    global _DEBOUNCE_PENDING
    _DEBOUNCE_PENDING = False
    ctx = bpy.context
    if ctx is None or ctx.scene is None:
        return None
    dsl, fp, _ = _get_active_spatial_dsl(ctx)
    if not dsl:
        return None
    try:
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        _recompile_and_store(ctx, spec, filepath=fp, preserve_empties=True)
    except Exception:
        import traceback

        traceback.print_exc()
    return None


def _poll_debounced_spatial_recompile():
    global _DEBOUNCE_PENDING
    if not _DEBOUNCE_PENDING:
        return None
    remaining = _DEBOUNCE_DEADLINE - time.monotonic()
    if remaining > 0.01:
        # Still within quiet window — wait until 0.5s after the last drag/edit
        return max(0.02, min(remaining, 0.15))
    return _flush_debounced_spatial_recompile()


def _schedule_spatial_recompile(delay: float = _DEBOUNCE_DELAY_SEC) -> None:
    """Retriggerable debounce timer: resets the 0.5s countdown on every drag/slider tick."""
    global _DEBOUNCE_PENDING, _DEBOUNCE_DEADLINE
    _DEBOUNCE_DEADLINE = time.monotonic() + max(0.05, float(delay))
    if not _DEBOUNCE_PENDING:
        _DEBOUNCE_PENDING = True
        bpy.app.timers.register(_poll_debounced_spatial_recompile, first_interval=min(delay, 0.15))


def _on_material_or_index_changed(self, context):
    if _UI_LOCK:
        return
    dsl, _, mat = _get_active_spatial_dsl(context)
    if dsl:
        try:
            spec = parse_spatial_dsl(dsl)
            _load_ui_from_spec(context, spec, mat_name=mat.name if mat else "")
        except Exception:
            pass


def _on_fill_source_mode_changed(self, context):
    """Switch Fill source tab without snapping back when a Material or .bsub has not been picked yet."""
    if _UI_LOCK:
        return
    if self.fill_source_mode == "COLOR":
        _on_layer_ui_edited(self, context)
    elif self.fill_source_mode == "MATERIAL":
        if self.fill_mat_ptr is not None:
            _on_layer_ui_edited(self, context)
    elif self.fill_source_mode == "BSUB":
        if self.fill_material.strip().endswith(".bsub"):
            _on_layer_ui_edited(self, context)


def _on_layer_ui_edited(self, context):
    """Push live slider edits from `scene.bsub_spatial_ui` back into the active layer & schedule recompile."""
    global _UI_LOCK
    if _UI_LOCK:
        return
    _UI_LOCK = True
    try:
        dsl, fp, mat = _get_active_spatial_dsl(context)
        if not dsl:
            return
        try:
            spec = parse_spatial_dsl(dsl)
        except Exception:
            return
        if not (0 <= self.active_layer_index < len(spec.layers)):
            return
        lyr = spec.layers[self.active_layer_index]
        if self.layer_name.strip():
            lyr.name = self.layer_name.strip().replace(" ", "_")
        lyr.influence = float(self.layer_influence)

        c = lyr.content
        if isinstance(c, FillContent):
            if self.fill_source_mode == "MATERIAL":
                if self.fill_mat_ptr is not None:
                    c.material = self.fill_mat_ptr.name
                    self.fill_material = self.fill_mat_ptr.name
            elif self.fill_source_mode == "COLOR":
                hx = _srgb_hex_from_rgb(self.fill_color)
                c.material = f"{hx}:r={self.fill_rough:.2f}:m={self.fill_metal:.2f}"
                self.fill_material = c.material
            else:
                if self.fill_material.strip():
                    c.material = self.fill_material.strip()
            c.blend_mode = self.fill_blend_mode
            c.proj = self.fill_proj
            c.axis = self.fill_axis
            c.scale = float(self.fill_scale)
            c.bump = float(self.fill_bump)
            c.height_blend = float(self.fill_height_blend)
            c.height_offset = float(self.fill_height_offset)
        elif isinstance(c, AdjustContent):
            c.hue = float(self.adj_hue)
            c.sat = float(self.adj_sat)
            c.val = float(self.adj_val)
            c.rough_add = float(self.adj_rough_add)
            c.metal_add = float(self.adj_metal_add)
        elif isinstance(c, DecalContent):
            if self.decal_source.strip():
                c.source = self.decal_source.strip()
            c.rect = tuple(float(v) for v in self.decal_rect)  # type: ignore[assignment]
            c.angle_cutoff = float(self.decal_angle)
            c.wear = float(self.decal_wear)
            c.alpha_mode = self.decal_alpha_mode

        if lyr.mask and 0 <= self.active_mask_index < len(lyr.mask):
            m = lyr.mask[self.active_mask_index]
            m.op = self.mask_op
            m.weight = float(self.mask_weight)
            m.out_min = float(self.mask_out_min)
            m.out_max = float(self.mask_out_max)
            m.contrast = float(self.mask_contrast)
            m.bias = float(self.mask_bias)
            m.invert = bool(self.mask_invert)
            m.dist = float(self.mask_dist)
            m.radius = float(self.mask_radius)
            m.scale = float(self.mask_scale)
            m.detail = float(self.mask_detail)
            m.style = self.mask_grunge_style
            m.tile = float(self.mask_tile)
            m.balance = float(self.mask_balance)
            m.seed = int(self.mask_seed)
            if self.mask_tex_source.strip():
                m.source = self.mask_tex_source.strip()
            if self.mask_tex_channel.strip():
                m.channel = self.mask_tex_channel.strip()

        new_dsl = format_spatial_dsl(spec)
        if mat is not None:
            mat["bsub3d_dsl"] = new_dsl
        context.scene["bsub3d_dsl"] = new_dsl
        _schedule_spatial_recompile()
    finally:
        _UI_LOCK = False


def _on_vol_feather_edited(self, context):
    """Push per-layer volume feather edits back into the active layer's VolumeOpSpec."""
    global _UI_LOCK
    if _UI_LOCK:
        return
    _UI_LOCK = True
    try:
        dsl, _, mat = _get_active_spatial_dsl(context)
        if not dsl:
            return
        try:
            spec = parse_spatial_dsl(dsl)
        except Exception:
            return
        ui = context.scene.bsub_spatial_ui
        if not (0 <= ui.active_layer_index < len(spec.layers)):
            return
        _sync_spec_transforms_from_empties(spec)
        lyr = spec.layers[ui.active_layer_index]
        for i, vop in enumerate(lyr.select.volumes):
            if i < len(ui.layer_vol_items):
                vop.feather = max(0.0, float(ui.layer_vol_items[i].feather))
        new_dsl = format_spatial_dsl(spec)
        if mat is not None:
            mat["bsub3d_dsl"] = new_dsl
        context.scene["bsub3d_dsl"] = new_dsl
        _schedule_spatial_recompile()
    finally:
        _UI_LOCK = False


def _on_res_changed(self, context):
    if _UI_LOCK:
        return
    dsl, _, mat = _get_active_spatial_dsl(context)
    if not dsl:
        return
    try:
        spec = parse_spatial_dsl(dsl)
    except Exception:
        return
    spec.res = int(self.spatial_res)
    new_dsl = format_spatial_dsl(spec)
    if mat is not None:
        mat["bsub3d_dsl"] = new_dsl
    context.scene["bsub3d_dsl"] = new_dsl
    _schedule_spatial_recompile()


class BSubVolumeOpUI(bpy.types.PropertyGroup):
    feather: FloatProperty(
        name="Feather",
        description="Inward edge softness for this volume on this layer (0 = razor-sharp)",
        default=0.001,
        min=0.0,
        max=0.1,
        soft_max=0.025,
        step=0.05,
        precision=4,
        subtype="DISTANCE",
        update=_on_vol_feather_edited,
    )


class BSubSpatialUIState(bpy.types.PropertyGroup):
    active_material: EnumProperty(
        name="Material",
        description="Spatial Material (.bsub3d) to edit",
        items=_material_enum_items,
        update=_on_material_or_index_changed,
    )
    spatial_res: EnumProperty(
        name="Resolution",
        description="Rust spatial compositor texture resolution (512 = fastest live editing, 2048 = high detail)",
        items=[
            ("512", "512", "Fast live preview resolution (512x512)"),
            ("1024", "1024", "Balanced working resolution (1024x1024)"),
            ("2048", "2048", "High-detail output resolution (2048x2048)"),
        ],
        default="1024",
        update=_on_res_changed,
    )
    active_layer_index: IntProperty(
        name="Selected Layer",
        default=0,
        min=0,
        update=_on_material_or_index_changed,
    )
    active_mask_index: IntProperty(
        name="Selected Mask",
        default=0,
        min=0,
        update=_on_material_or_index_changed,
    )
    inspector_tab: EnumProperty(
        name="Tab",
        items=[
            ("PROPS", "Properties", "Layer material / adjustment / decal settings"),
            ("SELECT", "Selection", "WHERE: included meshes & spatial volumes"),
            ("MASK", "Mask", "HOW: surface generators, grunge maps & per-mask weights"),
        ],
        default="PROPS",
    )
    pick_volume_obj: PointerProperty(
        name="Volume",
        description="Pick any Empty in BSub_Volumes (or the scene) to connect to this layer's Selection",
        type=bpy.types.Object,
        poll=_volume_empty_poll,
    )
    layer_vol_items: CollectionProperty(type=BSubVolumeOpUI)

    # Live selected-layer fields
    layer_name: StringProperty(name="Name", default="", update=_on_layer_ui_edited)
    layer_influence: FloatProperty(
        name="Influence", default=1.0, min=0.0, max=1.0, subtype="FACTOR", update=_on_layer_ui_edited
    )

    # Fill content fields (Universal Material Picker | Quick Color Swatch | .bsub File)
    fill_source_mode: EnumProperty(
        name="Source",
        items=[
            ("MATERIAL", "Material", "Use any Blender material in this file (.bsub, downloaded PBR, or custom shader)"),
            ("COLOR", "Color", "Quick solid PBR color swatch + roughness & metallic"),
            ("BSUB", ".bsub", "Pick a .bsub procedural graph file on disk"),
        ],
        default="MATERIAL",
        update=_on_fill_source_mode_changed,
    )
    fill_mat_ptr: PointerProperty(
        name="Material",
        description="Pick any Blender material in this file (authored .bsub, downloaded PBR pack, or custom shader)",
        type=bpy.types.Material,
        poll=_non_spatial_mat_poll,
        update=_on_layer_ui_edited,
    )
    fill_color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.12, 0.14, 0.18),
        update=_on_layer_ui_edited,
    )
    fill_rough: FloatProperty(
        name="Roughness", default=0.55, min=0.0, max=1.0, subtype="FACTOR", update=_on_layer_ui_edited
    )
    fill_metal: FloatProperty(
        name="Metallic", default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=_on_layer_ui_edited
    )
    fill_material: StringProperty(name=".bsub / Ref", default="", update=_on_layer_ui_edited)
    fill_blend_mode: EnumProperty(
        name="Blend",
        description="Layer color blend mode",
        items=[
            ("normal", "Normal", "Standard physical material replacement"),
            ("multiply", "Multiply", "Darken / stain underlying color"),
            ("screen", "Screen", "Lighten / dusty lift"),
            ("overlay", "Overlay", "Contrast & color tint"),
            ("soft_light", "Soft Light", "Gentle color shift"),
            ("add", "Add", "Additive brighten"),
            ("darken", "Darken", "Keep darker color"),
            ("lighten", "Lighten", "Keep lighter color"),
        ],
        default="normal",
        update=_on_layer_ui_edited,
    )
    fill_proj: EnumProperty(
        name="Projection",
        items=[
            ("triplanar", "Triplanar", "UV-free metric box projection"),
            ("cylindrical", "Cylindrical", "Seamless 360-degree tube projection"),
            ("uv", "UV", "Standard UV map"),
        ],
        default="triplanar",
        update=_on_layer_ui_edited,
    )
    fill_axis: EnumProperty(
        name="Axis",
        items=[("x", "X", ""), ("y", "Y", ""), ("z", "Z", "")],
        default="z",
        update=_on_layer_ui_edited,
    )
    fill_scale: FloatProperty(name="Scale", default=1.0, min=0.02, soft_max=5.0, update=_on_layer_ui_edited)
    fill_bump: FloatProperty(name="Bump", default=0.65, min=0.0, max=2.0, update=_on_layer_ui_edited)
    fill_height_blend: FloatProperty(
        name="Height Blend", default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=_on_layer_ui_edited
    )
    fill_height_offset: FloatProperty(
        name="Height Offset", default=0.0, min=-0.05, max=0.05, precision=4, update=_on_layer_ui_edited
    )

    # Adjust (HSV + Rough/Metal) fields
    adj_hue: FloatProperty(name="Hue", default=0.5, min=0.0, max=1.0, update=_on_layer_ui_edited)
    adj_sat: FloatProperty(name="Saturation", default=1.0, min=0.0, max=2.0, update=_on_layer_ui_edited)
    adj_val: FloatProperty(name="Value", default=1.0, min=0.0, max=4.0, update=_on_layer_ui_edited)
    adj_rough_add: FloatProperty(name="Rough Shift", default=0.0, min=-1.0, max=1.0, update=_on_layer_ui_edited)
    adj_metal_add: FloatProperty(name="Metal Shift", default=0.0, min=-1.0, max=1.0, update=_on_layer_ui_edited)

    # Decal fields
    decal_source: StringProperty(name="Source", default="", update=_on_layer_ui_edited)
    decal_rect: FloatVectorProperty(
        name="UV Rect", size=4, default=(0.0, 0.0, 1.0, 1.0), min=0.0, max=1.0, update=_on_layer_ui_edited
    )
    decal_angle: FloatProperty(name="Angle Cutoff", default=55.0, min=5.0, max=90.0, update=_on_layer_ui_edited)
    decal_wear: FloatProperty(
        name="Wear", default=0.0, min=0.0, max=1.0, subtype="FACTOR", update=_on_layer_ui_edited
    )
    decal_alpha_mode: EnumProperty(
        name="Alpha",
        items=[
            ("auto", "Auto", ""),
            ("alpha", "Alpha", ""),
            ("height", "Height", ""),
            ("luma", "Luma", ""),
            ("inv_luma", "Inv Luma", ""),
        ],
        default="auto",
        update=_on_layer_ui_edited,
    )

    # Selected mask term fields
    mask_op: EnumProperty(
        name="Blend Op",
        items=[("add", "+ Add", ""), ("subtract", "- Sub", ""), ("intersect", "* Mult", "")],
        default="add",
        update=_on_layer_ui_edited,
    )
    mask_weight: FloatProperty(
        name="Weight",
        description="Per-mask 0..1 strength (tone down grunge overlay while keeping cavity strong)",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_layer_ui_edited,
    )
    mask_out_min: FloatProperty(name="Out Min", default=0.0, min=0.0, max=1.0, update=_on_layer_ui_edited)
    mask_out_max: FloatProperty(name="Out Max", default=1.0, min=0.0, max=1.0, update=_on_layer_ui_edited)
    mask_contrast: FloatProperty(name="Contrast", default=2.0, min=0.05, soft_max=6.0, update=_on_layer_ui_edited)
    mask_bias: FloatProperty(name="Bias", default=0.0, min=-1.0, max=1.0, update=_on_layer_ui_edited)
    mask_invert: BoolProperty(name="Invert", default=False, update=_on_layer_ui_edited)
    mask_dist: FloatProperty(name="AO Dist (m)", default=0.04, min=0.002, soft_max=0.5, update=_on_layer_ui_edited)
    mask_radius: FloatProperty(
        name="Edge Radius (m)", default=0.006, min=0.0005, soft_max=0.05, precision=4, update=_on_layer_ui_edited
    )
    mask_scale: FloatProperty(name="Scale", default=16.0, min=0.2, soft_max=80.0, update=_on_layer_ui_edited)
    mask_detail: FloatProperty(name="Detail", default=5.0, min=0.0, max=12.0, update=_on_layer_ui_edited)
    mask_grunge_style: EnumProperty(
        name="Style",
        items=[
            ("dirt", "Dirt", "Organic patchy dirt & grime"),
            ("smudges", "Smudges", "Broad greasy fingerprints & patina"),
            ("scratches", "Scratches", "Micro-abrasions & scuffs"),
            ("water_stains", "Water Stains", "Tide-ring damp stains"),
            ("streaks", "Streaks", "Vertical runoff streaks"),
        ],
        default="dirt",
        update=_on_layer_ui_edited,
    )
    mask_tile: FloatProperty(name="Tile (m)", default=0.5, min=0.02, soft_max=5.0, update=_on_layer_ui_edited)
    mask_balance: FloatProperty(
        name="Balance", default=0.5, min=0.0, max=1.0, subtype="FACTOR", update=_on_layer_ui_edited
    )
    mask_seed: IntProperty(name="Seed", default=42, min=0, update=_on_layer_ui_edited)
    mask_tex_source: StringProperty(name="Texture / .bsub", default="", update=_on_layer_ui_edited)
    mask_tex_channel: StringProperty(name="Channel", default="@height", update=_on_layer_ui_edited)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


class BSUB_OT_apply_spatial_dsl(bpy.types.Operator):
    """Parse .bsub3d DSL and compile into ONE Blender Material + shared volume Empties."""

    bl_idname = "bsub.apply_spatial_dsl"
    bl_label = "Apply .bsub3d Spatial Stack"
    bl_options = {"REGISTER", "UNDO"}

    dsl: StringProperty(name="DSL", default="")
    filepath: StringProperty(name="Filepath", subtype="FILE_PATH", default="")
    res: IntProperty(name="Resolution Override", default=0, min=0, max=4096)
    assign_to_target: BoolProperty(name="Assign to Matching Meshes", default=True)
    preserve_empties: BoolProperty(name="Preserve Existing Empty Transforms", default=False)

    def execute(self, context):
        src = self.dsl
        search_dirs: list[Path] = []
        fp: Path | None = None
        if not src and self.filepath:
            fp = Path(bpy.path.abspath(self.filepath))
            if not fp.is_file():
                self.report({"ERROR"}, f".bsub3d file not found: {fp}")
                return {"CANCELLED"}
            src = fp.read_text(encoding="utf-8")
            search_dirs.append(fp.parent)

        if not src.strip():
            self.report({"ERROR"}, "Empty .bsub3d DSL")
            return {"CANCELLED"}

        try:
            spec = parse_spatial_dsl(src)
            if self.res > 0:
                spec.res = self.res
            mat, empties, assigned = compile_spatial_stack(
                spec,
                search_dirs=search_dirs,
                preserve_existing_empties=self.preserve_empties,
                assign_to_meshes=self.assign_to_target,
            )
        except Exception as exc:
            self.report({"ERROR"}, f".bsub3d error: {exc}")
            return {"CANCELLED"}

        if fp is not None:
            context.scene["bsub3d_filepath"] = str(fp)
            mat["bsub3d_filepath"] = str(fp)

        tname = f"{spec.name}.bsub3d"
        txt = bpy.data.texts.get(tname) or bpy.data.texts.new(tname)
        txt.clear()
        txt.write(mat.get("bsub3d_dsl", src))
        _load_ui_from_spec(context, spec, mat_name=mat.name)

        self.report(
            {"INFO"},
            f"Compiled material '{mat.name}' -> {len(assigned)} mesh(es), {len(spec.layers)} layer(s), "
            f"{len(spec.volumes)} volume(s)",
        )
        return {"FINISHED"}


class BSUB_OT_sync_spatial_empties(bpy.types.Operator):
    bl_idname = "bsub.sync_spatial_empties"
    bl_label = "Sync Empties"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            self.report({"ERROR"}, "No active BlendingSubstances spatial material")
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        mat, _, _ = _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        self.report({"INFO"}, f"Synced '{mat.name}' from live Empties")
        return {"FINISHED"}


class BSUB_OT_select_layer(bpy.types.Operator):
    bl_idname = "bsub.select_layer"
    bl_label = "Select Layer"
    index: IntProperty(default=0)

    def execute(self, context):
        ui = context.scene.bsub_spatial_ui
        ui.active_layer_index = self.index
        ui.active_mask_index = 0
        dsl, _, mat = _get_active_spatial_dsl(context)
        if dsl:
            _load_ui_from_spec(context, parse_spatial_dsl(dsl), mat_name=mat.name if mat else "")
        return {"FINISHED"}


class BSUB_OT_select_mask(bpy.types.Operator):
    bl_idname = "bsub.select_mask"
    bl_label = "Select Mask"
    index: IntProperty(default=0)

    def execute(self, context):
        ui = context.scene.bsub_spatial_ui
        ui.active_mask_index = self.index
        dsl, _, mat = _get_active_spatial_dsl(context)
        if dsl:
            _load_ui_from_spec(context, parse_spatial_dsl(dsl), mat_name=mat.name if mat else "")
        return {"FINISHED"}


class BSUB_OT_add_layer_preset(bpy.types.Operator):
    """Add a neutral Fill, Adjust (HSV/Roughness), or Decal layer to the active spatial material."""

    bl_idname = "bsub.add_layer_preset"
    bl_label = "Add Layer"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        items=[
            ("FILL", "Fill Layer", "Add a neutral Fill layer (material, color, or .bsub)"),
            ("ADJUST", "Adjust Layer", "Add a neutral HSV / Roughness / Metallic adjustment layer"),
            ("DECAL", "Decal Layer", "Add a 3D projected Decal layer"),
        ],
        default="FILL",
    )

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            spec = SpatialStackSpec(name="Spatial_Material", res=1024)
        else:
            spec = parse_spatial_dsl(dsl)
            _sync_spec_transforms_from_empties(spec)

        idx = len(spec.layers) + 1
        sel_meshes = [o.name for o in context.selected_objects if o.type == "MESH"]

        if self.preset == "ADJUST":
            spec.layers.append(
                LayerSpec(
                    name=f"adjust_{idx}",
                    content=AdjustContent(hue=0.5, sat=1.0, val=1.0, rough_add=0.0, metal_add=0.0),
                    influence=1.0,
                    select=SelectionSpec(meshes=sel_meshes),
                )
            )
        elif self.preset == "DECAL":
            img_ref = next(
                (i.name for i in bpy.data.images if not i.name.startswith("BSub_") and i.has_data),
                "warning_decals.bsub",
            )
            spec.layers.append(
                LayerSpec(
                    name=f"decal_{idx}",
                    content=DecalContent(
                        source=img_ref,
                        rect=(0.0, 0.0, 1.0, 1.0),
                        loc=(0.0, 0.02, 0.0),
                        rot_deg=(90.0, 0.0, 180.0),
                        size=(0.1, 0.1, 0.03),
                    ),
                    influence=1.0,
                    select=SelectionSpec(meshes=sel_meshes),
                )
            )
        else:
            avail = next((m.name for m in bpy.data.materials if "bsub3d_dsl" not in m), "#2a2e36:r=0.55:m=0.15")
            spec.layers.append(
                LayerSpec(
                    name=f"fill_{idx}",
                    content=FillContent(material=avail),
                    influence=1.0,
                    select=SelectionSpec(meshes=sel_meshes),
                )
            )

        _recompile_and_store(
            context,
            spec,
            filepath=fp,
            preserve_empties=True,
            select_layer=len(spec.layers) - 1,
            select_mask=0,
        )
        return {"FINISHED"}


class BSUB_OT_toggle_layer_enabled(bpy.types.Operator):
    """Toggle a layer's visibility (eye icon) without losing its settings."""

    bl_idname = "bsub.toggle_layer_enabled"
    bl_label = "Toggle Layer Visibility"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1)

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        idx = self.index if self.index >= 0 else ui.active_layer_index
        if 0 <= idx < len(spec.layers):
            spec.layers[idx].enabled = not spec.layers[idx].enabled
            _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_remove_layer(bpy.types.Operator):
    bl_idname = "bsub.remove_layer"
    bl_label = "Remove Layer"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1)

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        idx = self.index if self.index >= 0 else ui.active_layer_index
        if 0 <= idx < len(spec.layers):
            spec.layers.pop(idx)
            new_idx = max(0, min(ui.active_layer_index, len(spec.layers) - 1))
            _recompile_and_store(
                context, spec, filepath=fp, preserve_empties=True, select_layer=new_idx, select_mask=0
            )
        return {"FINISHED"}


class BSUB_OT_move_layer(bpy.types.Operator):
    bl_idname = "bsub.move_layer"
    bl_label = "Reorder Layer"
    bl_options = {"REGISTER", "UNDO"}
    direction: IntProperty(default=-1)

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        i = ui.active_layer_index
        j = i + self.direction
        if 0 <= i < len(spec.layers) and 0 <= j < len(spec.layers):
            spec.layers[i], spec.layers[j] = spec.layers[j], spec.layers[i]
            _recompile_and_store(context, spec, filepath=fp, preserve_empties=True, select_layer=j)
        return {"FINISHED"}


class BSUB_OT_add_mask_term(bpy.types.Operator):
    """Add a procedural, geometric, Rust grunge, or triplanar texture mask to the selected layer."""

    bl_idname = "bsub.add_mask_term"
    bl_label = "Add Mask Generator"
    bl_options = {"REGISTER", "UNDO"}

    kind: EnumProperty(
        items=[
            ("cavity", "Cavity", "Crevice AO mask"),
            ("edge_wear", "Edge Wear", "Bevel curvature edge mask"),
            ("grunge", "Grunge (Triplanar)", "Seamless procedural Rust grunge map projected triplanar"),
            ("noise", "3D Noise", "World-space procedural noise"),
            ("tex", "Texture (Triplanar)", "Custom .bsub or image projected triplanar"),
            ("slope", "Upward Slope", "Normal.Z upward mask"),
        ],
        default="grunge",
    )

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        if not (0 <= ui.active_layer_index < len(spec.layers)):
            return {"CANCELLED"}
        lyr = spec.layers[ui.active_layer_index]

        if self.kind == "grunge":
            term = MaskTermSpec(
                kind="grunge",
                op="add" if lyr.mask else "add",
                weight=0.40 if lyr.mask else 1.0,
                style="dirt",
                scale=4.0,
                tile=0.45,
                balance=0.48,
                contrast=0.60,
                detail=0.55,
            )
        elif self.kind == "edge_wear":
            term = MaskTermSpec(kind="edge_wear", op="add", weight=1.0, radius=0.008, contrast=2.2, bias=0.05)
        elif self.kind == "cavity":
            term = MaskTermSpec(kind="cavity", op="add", weight=1.0, dist=0.05, contrast=1.2)
        elif self.kind == "tex":
            term = MaskTermSpec(kind="tex", op="add", weight=0.5, source="", channel="@height", tile=0.5, contrast=1.2)
        elif self.kind == "slope":
            term = MaskTermSpec(kind="slope", op="intersect", weight=1.0, min_val=0.4, max_val=0.9)
        else:
            term = MaskTermSpec(
                kind="noise",
                op="intersect" if lyr.mask else "add",
                weight=0.75 if lyr.mask else 1.0,
                scale=24.0,
                detail=6.0,
                contrast=1.5,
            )

        lyr.mask.append(term)
        _recompile_and_store(
            context, spec, filepath=fp, preserve_empties=True, select_mask=len(lyr.mask) - 1
        )
        return {"FINISHED"}


class BSUB_OT_remove_mask_term(bpy.types.Operator):
    bl_idname = "bsub.remove_mask_term"
    bl_label = "Remove Selected Mask"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        if 0 <= ui.active_layer_index < len(spec.layers):
            lyr = spec.layers[ui.active_layer_index]
            if 0 <= ui.active_mask_index < len(lyr.mask):
                lyr.mask.pop(ui.active_mask_index)
                new_m = max(0, min(ui.active_mask_index, len(lyr.mask) - 1))
                _recompile_and_store(context, spec, filepath=fp, preserve_empties=True, select_mask=new_m)
        return {"FINISHED"}


class BSUB_OT_add_spatial_volume(bpy.types.Operator):
    bl_idname = "bsub.add_spatial_volume"
    bl_label = "Add Spatial Volume"
    bl_options = {"REGISTER", "UNDO"}

    shape: EnumProperty(
        name="Shape",
        items=[
            ("box", "Box", "Box volume"),
            ("sphere", "Sphere", "Sphere volume"),
            ("capsule", "Capsule", "Capsule volume"),
            ("cylinder", "Cylinder", "Cylinder volume"),
            ("plane", "Half-Space Plane", "Planar half-space split"),
        ],
        default="box",
    )
    feather: FloatProperty(name="Feather (m)", default=0.001, min=0.0, soft_max=0.025)

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        obj = context.active_object

        if dsl:
            spec = parse_spatial_dsl(dsl)
            _sync_spec_transforms_from_empties(spec)
        else:
            if obj is None or obj.type != "MESH":
                self.report({"ERROR"}, "Select a Mesh object first to initialize a Spatial Stack")
                return {"CANCELLED"}
            base_ref = (
                obj.active_material.name
                if (obj.active_material and "bsub3d_dsl" not in obj.active_material)
                else "#4a5058:r=0.50:m=0.0"
            )
            spec = SpatialStackSpec(
                name=f"{obj.name}_Spatial",
                res=1024,
                layers=[LayerSpec(name="base", content=FillContent(material=base_ref), influence=1.0)],
            )

        if obj is not None and obj.type == "MESH":
            dims = obj.dimensions
            loc = (float(obj.location.x), float(obj.location.y), float(obj.location.z))
            sx = max(float(dims.x) * 0.5, 0.05)
            sy = max(float(dims.y) * 0.5, 0.05)
            sz = max(float(dims.z) * 0.5, 0.05)
        else:
            loc = (0.0, 0.0, 0.0)
            sx = sy = sz = 0.25

        idx = len(spec.volumes) + 1
        while f"{self.shape}_{idx}" in spec.volumes:
            idx += 1
        vname = f"{self.shape}_{idx}"
        ename = f"BSubVol_{vname}"
        spec.volumes[vname] = VolumeSpec(
            name=vname,
            shape=self.shape,
            empty_name=ename,
            loc=loc,
            rot_deg=(0.0, 0.0, 0.0),
            size=(sx, sy, sz),
            feather=self.feather,
        )

        # Auto-connect new volume to the currently selected layer's Selection!
        ui = context.scene.bsub_spatial_ui
        if 0 <= ui.active_layer_index < len(spec.layers):
            spec.layers[ui.active_layer_index].select.volumes.append(
                VolumeOpSpec(volume_name=vname, op="add", feather=self.feather)
            )

        _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)

        new_e = bpy.data.objects.get(ename)
        if new_e is not None:
            bpy.ops.object.select_all(action="DESELECT")
            new_e.select_set(True)
            context.view_layer.objects.active = new_e

        self.report({"INFO"}, f"Added reusable {self.shape} volume '{vname}'")
        return {"FINISHED"}


class BSUB_OT_select_volume(bpy.types.Operator):
    bl_idname = "bsub.select_volume"
    bl_label = "Select Volume Gizmo"
    empty_name: StringProperty(default="")

    def execute(self, context):
        e = bpy.data.objects.get(self.empty_name)
        if e is None:
            self.report({"WARNING"}, f"Volume Empty '{self.empty_name}' not found")
            return {"CANCELLED"}
        if e.type == "EMPTY":
            col = bpy.data.collections.get(VOLUMES_COLLECTION_NAME)
            if col is not None:
                col.hide_viewport = False
        bpy.ops.object.select_all(action="DESELECT")
        e.select_set(True)
        context.view_layer.objects.active = e
        return {"FINISHED"}


class BSUB_OT_cycle_volume_shape(bpy.types.Operator):
    bl_idname = "bsub.cycle_volume_shape"
    bl_label = "Cycle Volume Shape"
    bl_options = {"REGISTER", "UNDO"}
    volume_name: StringProperty(default="")

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        vol = spec.volumes.get(self.volume_name)
        if vol is None:
            return {"CANCELLED"}
        order = ("box", "sphere", "capsule", "cylinder", "plane")
        vol.shape = order[(order.index(vol.shape) + 1) % len(order)] if vol.shape in order else "box"
        _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_layer_connect_volume(bpy.types.Operator):
    bl_idname = "bsub.layer_connect_volume"
    bl_label = "Connect Volume to Selection"
    bl_options = {"REGISTER", "UNDO"}

    layer_index: IntProperty(default=-1)
    volume_name: StringProperty(default="")
    op: StringProperty(default="add")

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        lidx = self.layer_index if self.layer_index >= 0 else context.scene.bsub_spatial_ui.active_layer_index
        if not (0 <= lidx < len(spec.layers)):
            return {"CANCELLED"}

        vname = self.volume_name
        if not vname:
            picked = context.scene.bsub_spatial_ui.pick_volume_obj
            if picked is None:
                self.report({"WARNING"}, "Pick or select a volume Empty first")
                return {"CANCELLED"}
            vname = picked.get("bsub_volume_name", "") or picked.name.removeprefix("BSubVol_")
            if vname not in spec.volumes:
                # Register any scene Empty automatically as a reusable volume!
                shape = picked.get("bsub_volume_shape", "sphere" if picked.empty_display_type == "SPHERE" else "box")
                spec.volumes[vname] = VolumeSpec(
                    name=vname,
                    shape=shape,
                    empty_name=picked.name,
                    loc=(float(picked.location.x), float(picked.location.y), float(picked.location.z)),
                    rot_deg=(
                        math.degrees(picked.rotation_euler.x),
                        math.degrees(picked.rotation_euler.y),
                        math.degrees(picked.rotation_euler.z),
                    ),
                    size=(
                        abs(float(picked.scale.x)) * 2.0,
                        abs(float(picked.scale.y)) * 2.0,
                        abs(float(picked.scale.z)) * 2.0,
                    ),
                )

        if vname in spec.volumes:
            op_clean = self.op.lower() if self.op.lower() in ("add", "subtract", "intersect") else "add"
            spec.layers[lidx].select.volumes.append(VolumeOpSpec(volume_name=vname, op=op_clean, feather=0.001))
            _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_layer_cycle_op(bpy.types.Operator):
    bl_idname = "bsub.layer_cycle_op"
    bl_label = "Set Volume/Mask Op"
    bl_options = {"REGISTER", "UNDO"}

    layer_index: IntProperty(default=0)
    slot: EnumProperty(items=[("SELECT", "Select", ""), ("MASK", "Mask", "")], default="SELECT")
    item_index: IntProperty(default=0)
    set_op: StringProperty(default="")

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        if not (0 <= self.layer_index < len(spec.layers)):
            return {"CANCELLED"}
        lyr = spec.layers[self.layer_index]
        items = lyr.select.volumes if self.slot == "SELECT" else lyr.mask
        if 0 <= self.item_index < len(items):
            if self.set_op in ("add", "subtract", "intersect"):
                items[self.item_index].op = self.set_op
            else:
                order = ("add", "subtract", "intersect")
                cur = items[self.item_index].op
                items[self.item_index].op = order[(order.index(cur) + 1) % len(order)] if cur in order else "add"
            _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_layer_move_volume(bpy.types.Operator):
    """Reorder a volume modifier up or down in the active layer's Selection stack."""

    bl_idname = "bsub.layer_move_volume"
    bl_label = "Reorder Volume"
    bl_options = {"REGISTER", "UNDO"}

    layer_index: IntProperty(default=0)
    item_index: IntProperty(default=0)
    direction: IntProperty(default=-1)

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        if not (0 <= self.layer_index < len(spec.layers)):
            return {"CANCELLED"}
        vols = spec.layers[self.layer_index].select.volumes
        i = self.item_index
        j = i + self.direction
        if 0 <= i < len(vols) and 0 <= j < len(vols):
            vols[i], vols[j] = vols[j], vols[i]
            _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_rebuild_spatial_mesh_maps(bpy.types.Operator):
    """Re-generate BSub_AutoUV and re-bake Rust mesh geometry (Position, Normal, AO, Curvature)."""

    bl_idname = "bsub.rebuild_spatial_mesh_maps"
    bl_label = "Rebuild Mesh Maps"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            self.report({"WARNING"}, "No active spatial material")
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        mat, _, _ = _recompile_and_store(context, spec, filepath=fp, preserve_empties=True, force_reuv=True)
        ms = mat.get("bsub3d_last_ms", 0.0)
        self.report({"INFO"}, f"Rebuilt Auto-UV + Rust mesh maps ({ms:.1f} ms)")
        return {"FINISHED"}


class BSUB_OT_export_spatial_pbr_pngs(bpy.types.Operator):
    """Export Rust-compiled PBR PNG maps (BaseColor, Normal, Roughness, Metallic, AO, ORM)."""

    bl_idname = "bsub.export_spatial_pbr_pngs"
    bl_label = "Export PBR PNGs"

    directory: StringProperty(subtype="DIR_PATH")

    def invoke(self, context, event):
        if bpy.data.filepath:
            self.directory = str(Path(bpy.data.filepath).resolve().parent)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        dsl, fp, mat = _get_active_spatial_dsl(context)
        if not dsl or mat is None:
            self.report({"WARNING"}, "No active spatial material to export")
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        out_dir = Path(bpy.path.abspath(self.directory)) if self.directory else Path.cwd()
        eng = get_session(f"spatial:{spec.name}")
        eng.spatial_export_pngs(str(out_dir), spec.name)
        self.report({"INFO"}, f"Exported PBR PNGs ({spec.res}x{spec.res}) -> {out_dir}")
        return {"FINISHED"}


class BSUB_OT_layer_remove_item(bpy.types.Operator):
    bl_idname = "bsub.layer_remove_item"
    bl_label = "Remove Selection/Mask Item"
    bl_options = {"REGISTER", "UNDO"}

    layer_index: IntProperty(default=0)
    slot: EnumProperty(items=[("SELECT", "Select", ""), ("MASK", "Mask", "")], default="SELECT")
    item_index: IntProperty(default=0)

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        if not (0 <= self.layer_index < len(spec.layers)):
            return {"CANCELLED"}
        lyr = spec.layers[self.layer_index]
        items = lyr.select.volumes if self.slot == "SELECT" else lyr.mask
        if 0 <= self.item_index < len(items):
            items.pop(self.item_index)
            _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_layer_set_meshes(bpy.types.Operator):
    bl_idname = "bsub.layer_set_meshes"
    bl_label = "Update Layer Mesh Selection"
    bl_options = {"REGISTER", "UNDO"}

    layer_index: IntProperty(default=-1)
    mesh_name: StringProperty(default="")
    action: EnumProperty(
        items=[
            ("ADD_SELECTED", "Add Selected", "Add selected mesh names to this layer's Selection"),
            ("REMOVE_MESH", "Remove Mesh", "Remove one mesh from this layer's Selection"),
            ("SET_GLOBAL", "Clear Meshes", "Clear mesh list so this layer applies to all meshes"),
        ],
        default="ADD_SELECTED",
    )

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        lidx = self.layer_index if self.layer_index >= 0 else context.scene.bsub_spatial_ui.active_layer_index
        if not (0 <= lidx < len(spec.layers)):
            return {"CANCELLED"}
        lyr = spec.layers[lidx]
        if self.action == "SET_GLOBAL":
            lyr.select.meshes = []
        elif self.action == "REMOVE_MESH":
            if self.mesh_name in lyr.select.meshes:
                lyr.select.meshes.remove(self.mesh_name)
        else:
            sel = [o.name for o in context.selected_objects if o.type == "MESH"]
            if not sel:
                self.report({"WARNING"}, "Select one or more Mesh objects first")
                return {"CANCELLED"}
            for name in sel:
                if name not in lyr.select.meshes:
                    lyr.select.meshes.append(name)
        _recompile_and_store(context, spec, filepath=fp, preserve_empties=True)
        return {"FINISHED"}


class BSUB_OT_toggle_volumes_visibility(bpy.types.Operator):
    bl_idname = "bsub.toggle_volumes_visibility"
    bl_label = "Toggle Volume Gizmos"

    def execute(self, context):
        col = bpy.data.collections.get(VOLUMES_COLLECTION_NAME)
        if col is not None:
            col.hide_viewport = not col.hide_viewport
        return {"FINISHED"}


class BSUB_OT_import_spatial_file(bpy.types.Operator, ImportHelper):
    bl_idname = "bsub.import_spatial_file"
    bl_label = "Import .bsub3d"
    filename_ext = ".bsub3d"
    filter_glob: StringProperty(default="*.bsub3d;*.txt", options={"HIDDEN"})

    def execute(self, context):
        return bpy.ops.bsub.apply_spatial_dsl(filepath=self.filepath, assign_to_target=True)


class BSUB_OT_export_spatial_file(bpy.types.Operator, ExportHelper):
    bl_idname = "bsub.export_spatial_file"
    bl_label = "Save .bsub3d"
    filename_ext = ".bsub3d"
    filter_glob: StringProperty(default="*.bsub3d", options={"HIDDEN"})

    def execute(self, context):
        dsl, _, mat = _get_active_spatial_dsl(context)
        if not dsl:
            self.report({"ERROR"}, "No active spatial stack to save")
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        out_dsl = format_spatial_dsl(spec)
        Path(self.filepath).write_text(out_dsl, encoding="utf-8")
        if mat is not None:
            mat["bsub3d_dsl"] = out_dsl
            mat["bsub3d_filepath"] = self.filepath
        context.scene["bsub3d_dsl"] = out_dsl
        context.scene["bsub3d_filepath"] = self.filepath
        self.report({"INFO"}, f"Saved {self.filepath}")
        return {"FINISHED"}


class BSUB_OT_export_projector_guide(bpy.types.Operator):
    """Render an orthographic guide PNG matched 1:1 to a Decal Projector Empty for external overpainting/AI decals."""

    bl_idname = "bsub.export_projector_guide"
    bl_label = "Export Projector Guide PNG"

    empty_name: StringProperty(name="Projector Empty", default="")
    filepath: StringProperty(name="Output PNG", subtype="FILE_PATH", default="")
    res: IntProperty(name="Resolution (longest side)", default=1024, min=256, max=4096)
    samples: IntProperty(name="Render Samples", default=32, min=4, max=256)
    grid_overlay: BoolProperty(name="Overlay 0-1 Grid", default=True)
    grid_steps: IntProperty(name="Grid Divisions", default=10, min=2, max=20)

    def invoke(self, context, event):
        if not self.filepath:
            e_name = self.empty_name or (context.active_object.name if context.active_object else "decal")
            self.filepath = f"//{e_name}_guide.png"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        e = bpy.data.objects.get(self.empty_name) if self.empty_name else context.active_object
        if e is None or e.type != "EMPTY":
            self.report({"ERROR"}, "Select or specify a decal projector Empty first")
            return {"CANCELLED"}

        out_path = Path(bpy.path.abspath(self.filepath))
        if not str(out_path):
            return {"CANCELLED"}
        out_path.parent.mkdir(parents=True, exist_ok=True)

        mw = e.matrix_world.copy()
        w_x = max((mw.to_3x3() @ Vector((2.0, 0.0, 0.0))).length, 1e-4)
        w_y = max((mw.to_3x3() @ Vector((0.0, 2.0, 0.0))).length, 1e-4)
        w_z = max((mw.to_3x3() @ Vector((0.0, 0.0, 2.0))).length, 1e-4)

        if w_x >= w_y:
            res_x = int(self.res)
            res_y = max(16, int(round(self.res * (w_y / w_x))))
        else:
            res_y = int(self.res)
            res_x = max(16, int(round(self.res * (w_x / w_y))))

        cam_data = bpy.data.cameras.new("_BSub_ProjGuideCam")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(w_x, w_y)
        cam_data.clip_start = 0.0005
        cam_data.clip_end = w_z * 1.05

        cam_obj = bpy.data.objects.new("_BSub_ProjGuideCam", cam_data)
        context.scene.collection.objects.link(cam_obj)

        x_axis = (mw.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
        y_axis = (mw.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        z_axis = x_axis.cross(y_axis).normalized()
        y_axis = z_axis.cross(x_axis).normalized()
        cam_pos = mw @ Vector((0.0, 0.0, 1.0))

        cam_mat = mw.copy()
        cam_mat[0][0], cam_mat[1][0], cam_mat[2][0] = x_axis.x, x_axis.y, x_axis.z
        cam_mat[0][1], cam_mat[1][1], cam_mat[2][1] = y_axis.x, y_axis.y, y_axis.z
        cam_mat[0][2], cam_mat[1][2], cam_mat[2][2] = z_axis.x, z_axis.y, z_axis.z
        cam_mat[0][3], cam_mat[1][3], cam_mat[2][3] = cam_pos.x, cam_pos.y, cam_pos.z
        cam_mat[3][0], cam_mat[3][1], cam_mat[3][2], cam_mat[3][3] = 0.0, 0.0, 0.0, 1.0
        cam_obj.matrix_world = cam_mat

        scene = context.scene
        prev_cam = scene.camera
        prev_rx, prev_ry, prev_pct = scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage
        prev_path = scene.render.filepath
        prev_fmt = scene.render.image_settings.file_format
        prev_samples = getattr(scene.cycles, "samples", 64) if hasattr(scene, "cycles") else 64

        try:
            scene.camera = cam_obj
            scene.render.resolution_x = res_x
            scene.render.resolution_y = res_y
            scene.render.resolution_percentage = 100
            scene.render.filepath = str(out_path)
            scene.render.image_settings.file_format = "PNG"
            if hasattr(scene, "cycles"):
                scene.cycles.samples = self.samples
            bpy.ops.render.render(write_still=True)

            if self.grid_overlay and out_path.is_file():
                tmp_img = bpy.data.images.load(str(out_path), check_existing=False)
                try:
                    w, h = int(tmp_img.size[0]), int(tmp_img.size[1])
                    import array

                    try:
                        import numpy as np

                        buf = np.empty(w * h * 4, dtype=np.float32)
                    except ImportError:
                        buf = array.array("f", [0.0]) * (w * h * 4)
                    tmp_img.pixels.foreach_get(buf)
                    eng = get_session("__diag__")
                    eng.overlay_uv_grid_rgba_f32(buf, w, h, major_steps=self.grid_steps, bottom_up=True)
                    eng.write_rgba_f32_png(str(out_path), buf, w, h, bottom_up=True)
                finally:
                    bpy.data.images.remove(tmp_img)
        finally:
            scene.camera = prev_cam
            scene.render.resolution_x = prev_rx
            scene.render.resolution_y = prev_ry
            scene.render.resolution_percentage = prev_pct
            scene.render.filepath = prev_path
            scene.render.image_settings.file_format = prev_fmt
            if hasattr(scene, "cycles"):
                scene.cycles.samples = prev_samples
            bpy.data.objects.remove(cam_obj, do_unlink=True)
            bpy.data.cameras.remove(cam_data, do_unlink=True)

        self.report({"INFO"}, f"Exported projector guide ({res_x}x{res_y}) -> {out_path}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Master-Detail 3D Viewport N-Panel
# ---------------------------------------------------------------------------


class BSUB_OT_new_spatial_material(bpy.types.Operator):
    """Create a brand-new Spatial Material (.bsub3d) with a custom name and an initial Layer 1."""

    bl_idname = "bsub.new_spatial_material"
    bl_label = "New Spatial Material"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Material Name", default="Spatial_Material")
    assign_selected: BoolProperty(
        name="Assign to Selected Meshes",
        description="Assign this new spatial material to currently selected mesh objects",
        default=True,
    )

    def invoke(self, context, event):
        obj = context.active_object
        if obj is not None and obj.type == "MESH":
            base = f"{obj.name}_Mat"
        else:
            base = "Spatial_Material"
        cand = base
        n = 1
        while bpy.data.materials.get(cand) is not None:
            n += 1
            cand = f"{base}_{n}"
        self.name = cand
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        clean = self.name.strip().replace(" ", "_") or "Spatial_Material"
        # Ensure unique material name if user picked an existing non-spatial material name
        if clean in bpy.data.materials and "bsub3d_dsl" not in bpy.data.materials[clean]:
            n = 2
            while f"{clean}_{n}" in bpy.data.materials:
                n += 1
            clean = f"{clean}_{n}"

        sel_meshes = [o.name for o in context.selected_objects if o.type == "MESH"]
        obj = context.active_object
        init_mat = "#4a5058:r=0.50:m=0.0"
        if obj is not None and obj.type == "MESH" and obj.active_material is not None:
            if "bsub3d_dsl" not in obj.active_material:
                init_mat = obj.active_material.name

        spec = SpatialStackSpec(
            name=clean,
            meshes=sel_meshes if self.assign_selected else [],
            res=1024,
            layers=[LayerSpec(name="base", content=FillContent(material=init_mat), influence=1.0)],
        )
        _recompile_and_store(
            context,
            spec,
            filepath=None,
            preserve_empties=True,
            select_layer=0,
            select_mask=0,
            reset_source_mode=True,
        )
        self.report({"INFO"}, f"Created spatial material '{clean}'")
        return {"FINISHED"}


class BSUB_OT_rename_spatial_material(bpy.types.Operator):
    """Rename the active Spatial Material (.bsub3d) and keep its Blender material & DSL in sync."""

    bl_idname = "bsub.rename_spatial_material"
    bl_label = "Rename Spatial Material"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(name="Name", default="")

    def invoke(self, context, event):
        _, _, mat = _get_active_spatial_dsl(context)
        if mat is None:
            self.report({"WARNING"}, "No active spatial material to rename")
            return {"CANCELLED"}
        self.new_name = mat.name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        dsl, fp, mat = _get_active_spatial_dsl(context)
        if not dsl or mat is None:
            return {"CANCELLED"}
        clean = self.new_name.strip().replace(" ", "_")
        if not clean:
            self.report({"WARNING"}, "Material name cannot be empty")
            return {"CANCELLED"}
        old_name = mat.name
        if clean == old_name:
            return {"FINISHED"}

        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        mat.name = clean
        spec.name = mat.name
        new_dsl = format_spatial_dsl(spec)
        mat["bsub3d_dsl"] = new_dsl
        context.scene["bsub3d_dsl"] = new_dsl

        old_txt = bpy.data.texts.get(f"{old_name}.bsub3d")
        if old_txt is not None:
            old_txt.name = f"{mat.name}.bsub3d"
            old_txt.clear()
            old_txt.write(new_dsl)

        _load_ui_from_spec(context, spec, mat_name=mat.name)
        self.report({"INFO"}, f"Renamed spatial material '{old_name}' -> '{mat.name}'")
        return {"FINISHED"}


class BSUB_OT_browse_fill_bsub(bpy.types.Operator, ImportHelper):
    """Browse for a .bsub procedural graph file for the active Fill layer."""

    bl_idname = "bsub.browse_fill_bsub"
    bl_label = "Select .bsub Graph"
    filename_ext = ".bsub"
    filter_glob: StringProperty(default="*.bsub", options={"HIDDEN"})

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        if not (0 <= ui.active_layer_index < len(spec.layers)):
            return {"CANCELLED"}
        lyr = spec.layers[ui.active_layer_index]
        if not isinstance(lyr.content, FillContent):
            return {"CANCELLED"}

        picked = Path(self.filepath)
        ref = str(picked)
        if fp is not None:
            try:
                ref = str(picked.relative_to(fp.parent))
            except ValueError:
                ref = str(picked)

        lyr.content.material = ref
        _recompile_and_store(
            context,
            spec,
            filepath=fp,
            preserve_empties=True,
            select_layer=ui.active_layer_index,
            reset_source_mode=True,
        )
        return {"FINISHED"}


class BSUB_OT_browse_decal_source(bpy.types.Operator, ImportHelper):
    """Browse for an image or .bsub file for the active Decal layer."""

    bl_idname = "bsub.browse_decal_source"
    bl_label = "Select Decal Image or .bsub"
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.webp;*.exr;*.tga;*.bsub", options={"HIDDEN"})

    def execute(self, context):
        dsl, fp, _ = _get_active_spatial_dsl(context)
        if not dsl:
            return {"CANCELLED"}
        spec = parse_spatial_dsl(dsl)
        _sync_spec_transforms_from_empties(spec)
        ui = context.scene.bsub_spatial_ui
        if not (0 <= ui.active_layer_index < len(spec.layers)):
            return {"CANCELLED"}
        lyr = spec.layers[ui.active_layer_index]
        if not isinstance(lyr.content, DecalContent):
            return {"CANCELLED"}

        picked = Path(self.filepath)
        ref = str(picked)
        if fp is not None:
            try:
                ref = str(picked.relative_to(fp.parent))
            except ValueError:
                ref = str(picked)

        lyr.content.source = ref
        _recompile_and_store(
            context,
            spec,
            filepath=fp,
            preserve_empties=True,
            select_layer=ui.active_layer_index,
        )
        return {"FINISHED"}


class BSUB_PT_spatial_panel(bpy.types.Panel):
    """Master-Detail Spatial Texturing N-Panel: Material -> Layer List -> Selected Layer Inspector."""

    bl_label = "Spatial Texturing"
    bl_idname = "BSUB_PT_spatial_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BlendingSubstances"

    def draw(self, context):
        layout = self.layout
        ui = context.scene.bsub_spatial_ui
        dsl, _, mat = _get_active_spatial_dsl(context)
        active_obj = context.active_object
        active_vol_name = (
            active_obj.get("bsub_volume_name", "")
            if (active_obj is not None and active_obj.type == "EMPTY")
            else ""
        )

        # === 1. TOP: Spatial Material Selector, New/Rename & File I/O ===
        top_box = layout.box()
        mrow = top_box.row(align=True)
        mrow.prop(ui, "active_material", text="", icon="MATERIAL")
        mrow.operator("bsub.new_spatial_material", text="", icon="ADD")
        if mat is not None:
            mrow.operator("bsub.rename_spatial_material", text="", icon="GREASEPENCIL")

        row = top_box.row(align=True)
        row.operator("bsub.import_spatial_file", text="Open", icon="FILEBROWSER")
        row.operator("bsub.export_spatial_file", text="Save", icon="FILE_TICK")
        row.operator("bsub.sync_spatial_empties", text="Sync", icon="FILE_REFRESH")
        row.operator("bsub.toggle_volumes_visibility", text="", icon="HIDE_OFF")

        if mat is not None:
            rrow = top_box.row(align=True)
            rrow.prop(ui, "spatial_res", text="Res")
            ms = mat.get("bsub3d_last_ms")
            if ms is not None:
                rrow.label(text=f"{float(ms):.0f} ms")
            rrow.operator("bsub.rebuild_spatial_mesh_maps", text="", icon="MESH_UVSPHERE")

        spec = None
        if dsl:
            try:
                spec = parse_spatial_dsl(dsl)
            except Exception:
                layout.label(text="(Invalid .bsub3d DSL)", icon="ERROR")
                return

        if spec is None:
            layout.label(text="Create a new spatial material or open a .bsub3d:")
            layout.operator("bsub.new_spatial_material", text="New Spatial Material", icon="ADD")
            return

        # === 2. LAYER STACK LIST (Master) ===
        stack_box = layout.box()
        stack_box.label(text=f"Layers ({len(spec.layers)})", icon="RENDERLAYERS")

        # Compact clickable layer rows with per-layer Eye toggle & X delete
        sel_idx = max(0, min(ui.active_layer_index, len(spec.layers) - 1)) if spec.layers else -1
        for idx, lyr in enumerate(spec.layers):
            c = lyr.content
            icon = "NODE_MATERIAL" if isinstance(c, FillContent) else ("COLOR" if isinstance(c, AdjustContent) else "IMAGE_DATA")
            tag = "Fill" if isinstance(c, FillContent) else ("HSV" if isinstance(c, AdjustContent) else "Decal")
            row = stack_box.row(align=True)
            op_eye = row.operator(
                "bsub.toggle_layer_enabled",
                text="",
                icon=("HIDE_OFF" if lyr.enabled else "HIDE_ON"),
                emboss=False,
            )
            op_eye.index = idx
            sub = row.row(align=True)
            sub.active = lyr.enabled
            op_s = sub.operator(
                "bsub.select_layer",
                text=f"{idx + 1}. {lyr.name}  [{tag} {int(round(lyr.influence * 100))}%]",
                icon=icon,
                depress=(idx == sel_idx),
            )
            op_s.index = idx
            op_del = row.operator("bsub.remove_layer", text="", icon="X")
            op_del.index = idx

        # Neutral Add + Reorder bar
        bar = stack_box.row(align=True)
        op_f = bar.operator("bsub.add_layer_preset", text="+ Fill", icon="ADD")
        op_f.preset = "FILL"
        op_a = bar.operator("bsub.add_layer_preset", text="+ Adjust", icon="COLOR")
        op_a.preset = "ADJUST"
        op_d = bar.operator("bsub.add_layer_preset", text="+ Decal", icon="IMAGE_DATA")
        op_d.preset = "DECAL"
        op_up = bar.operator("bsub.move_layer", text="", icon="TRIA_UP")
        op_up.direction = -1
        op_dn = bar.operator("bsub.move_layer", text="", icon="TRIA_DOWN")
        op_dn.direction = 1

        # === 3. SELECTED LAYER INSPECTOR (Detail) ===
        if 0 <= sel_idx < len(spec.layers):
            lyr = spec.layers[sel_idx]
            insp = layout.box()
            insp.label(text=f"Layer: {lyr.name}", icon="PREFERENCES")

            # Influence + single layer-level Blend Mode (Fill layers)
            if isinstance(lyr.content, FillContent):
                brow = insp.row(align=True)
                brow.prop(ui, "fill_blend_mode", text="")
                brow.prop(ui, "layer_influence", slider=True)
            else:
                insp.prop(ui, "layer_influence", slider=True)

            # Tabs: [ Properties | Selection | Mask ]
            tabs = insp.row(align=True)
            tabs.prop(ui, "inspector_tab", expand=True)

            if ui.inspector_tab == "PROPS":
                insp.prop(ui, "layer_name")
                c = lyr.content
                if isinstance(c, FillContent):
                    srow = insp.row(align=True)
                    srow.prop(ui, "fill_source_mode", expand=True)
                    if ui.fill_source_mode == "MATERIAL":
                        insp.prop(ui, "fill_mat_ptr", text="Material")
                    elif ui.fill_source_mode == "COLOR":
                        insp.prop(ui, "fill_color", text="Color")
                        cr = insp.row(align=True)
                        cr.prop(ui, "fill_rough", text="Rough", slider=True)
                        cr.prop(ui, "fill_metal", text="Metal", slider=True)
                    else:
                        brow = insp.row(align=True)
                        brow.prop(ui, "fill_material", text="")
                        brow.operator("bsub.browse_fill_bsub", text="", icon="FILE_FOLDER")

                    if ui.fill_source_mode != "COLOR":
                        row = insp.row(align=True)
                        row.prop(ui, "fill_proj", text="Proj")
                        if ui.fill_proj == "cylindrical":
                            row.prop(ui, "fill_axis", text="")
                        insp.prop(ui, "fill_scale")
                        insp.prop(ui, "fill_bump", slider=True)
                    insp.prop(ui, "fill_height_blend", slider=True)
                    insp.prop(ui, "fill_height_offset")
                elif isinstance(c, AdjustContent):
                    insp.prop(ui, "adj_hue", slider=True)
                    insp.prop(ui, "adj_sat", slider=True)
                    insp.prop(ui, "adj_val", slider=True)
                    insp.prop(ui, "adj_rough_add", slider=True)
                    insp.prop(ui, "adj_metal_add", slider=True)
                elif isinstance(c, DecalContent):
                    drow = insp.row(align=True)
                    drow.prop(ui, "decal_source", text="Source")
                    drow.operator("bsub.browse_decal_source", text="", icon="FILE_FOLDER")
                    insp.prop(ui, "decal_rect")
                    insp.prop(ui, "decal_angle")
                    insp.prop(ui, "decal_wear", slider=True)
                    insp.prop(ui, "decal_alpha_mode")
                    d_ename = c.empty_name or f"BSubDecal_{spec.name}_{lyr.name}"
                    row = insp.row(align=True)
                    op_ds = row.operator("bsub.select_volume", text="Select Projector", icon="CAMERA_DATA")
                    op_ds.empty_name = d_ename
                    op_dg = row.operator("bsub.export_projector_guide", text="Guide PNG", icon="RENDER_STILL")
                    op_dg.empty_name = d_ename

            elif ui.inspector_tab == "SELECT":
                # --- Meshes ---
                mbox = insp.box()
                if lyr.select.meshes:
                    mbox.label(text=f"Meshes ({len(lyr.select.meshes)})", icon="MESH_DATA")
                    for mname in lyr.select.meshes:
                        mrow = mbox.row(align=True)
                        op_ms = mrow.operator("bsub.select_volume", text=mname, icon="OBJECT_DATA")
                        op_ms.empty_name = mname
                        op_rm = mrow.operator("bsub.layer_set_meshes", text="", icon="X")
                        op_rm.layer_index = sel_idx
                        op_rm.action = "REMOVE_MESH"
                        op_rm.mesh_name = mname
                else:
                    mbox.label(text="Meshes: All (none filtered)", icon="MESH_DATA")

                op_am = mbox.operator("bsub.layer_set_meshes", text="+ Add Selected Meshes", icon="ADD")
                op_am.layer_index = sel_idx
                op_am.action = "ADD_SELECTED"

                # --- Volumes ---
                vbox = insp.box()
                vbox.label(text=f"Volumes ({len(lyr.select.volumes)})", icon="CUBE")
                for v_i, vop in enumerate(lyr.select.volumes):
                    v_spec = spec.volumes.get(vop.volume_name)
                    v_ename = (v_spec.empty_name if v_spec else "") or f"BSubVol_{vop.volume_name}"
                    v_shape = v_spec.shape.capitalize() if v_spec else "Box"

                    vcard = vbox.box()
                    top_r = vcard.row(align=True)
                    op_sv = top_r.operator("bsub.select_volume", text=vop.volume_name, icon="EMPTY_DATA")
                    op_sv.empty_name = v_ename
                    if len(lyr.select.volumes) > 1:
                        op_vu = top_r.operator("bsub.layer_move_volume", text="", icon="TRIA_UP")
                        op_vu.layer_index = sel_idx
                        op_vu.item_index = v_i
                        op_vu.direction = -1
                        op_vd = top_r.operator("bsub.layer_move_volume", text="", icon="TRIA_DOWN")
                        op_vd.layer_index = sel_idx
                        op_vd.item_index = v_i
                        op_vd.direction = 1
                    op_x = top_r.operator("bsub.layer_remove_item", text="", icon="X")
                    op_x.layer_index = sel_idx
                    op_x.slot = "SELECT"
                    op_x.item_index = v_i

                    bot_r = vcard.row(align=True)
                    op_add = bot_r.operator("bsub.layer_cycle_op", text="+ Add", depress=(vop.op == "add"))
                    op_add.layer_index = sel_idx
                    op_add.slot = "SELECT"
                    op_add.item_index = v_i
                    op_add.set_op = "add"

                    op_sub = bot_r.operator("bsub.layer_cycle_op", text="- Sub", depress=(vop.op == "subtract"))
                    op_sub.layer_index = sel_idx
                    op_sub.slot = "SELECT"
                    op_sub.item_index = v_i
                    op_sub.set_op = "subtract"

                    op_sh = bot_r.operator("bsub.cycle_volume_shape", text=v_shape)
                    op_sh.volume_name = vop.volume_name

                    if v_i < len(ui.layer_vol_items):
                        vcard.prop(ui.layer_vol_items[v_i], "feather", text="Feather", slider=True)

                # Attach an existing Empty from BSub_Volumes / scene
                psplit = vbox.split(factor=0.68, align=True)
                psplit.prop(ui, "pick_volume_obj", text="")
                op_ca = psplit.operator("bsub.layer_connect_volume", text="+ Attach")
                op_ca.layer_index = sel_idx
                op_ca.volume_name = ""
                op_ca.op = "add"

                # Create a new volume Empty in BSub_Volumes & attach to this layer
                arow = vbox.row(align=True)
                for shp, lbl in (("box", "+ Box"), ("sphere", "+ Sphere"), ("capsule", "+ Caps"), ("plane", "+ Plane")):
                    op_v = arow.operator("bsub.add_spatial_volume", text=lbl)
                    op_v.shape = shp

            elif ui.inspector_tab == "MASK":
                # Mask term list
                m_sel = max(0, min(ui.active_mask_index, len(lyr.mask) - 1)) if lyr.mask else -1
                for m_i, mterm in enumerate(lyr.mask):
                    sym = {"add": "+", "subtract": "-", "intersect": "*"}.get(mterm.op, "+")
                    sub_lbl = f" ({mterm.style})" if mterm.kind == "grunge" else ""
                    mrow = insp.row(align=True)
                    op_ms = mrow.operator(
                        "bsub.select_mask",
                        text=f"{sym} {mterm.kind}{sub_lbl}  [{int(round(mterm.weight * 100))}%]",
                        icon="MOD_MASK",
                        depress=(m_i == m_sel),
                    )
                    op_ms.index = m_i

                # Add / Remove mask buttons
                mbar = insp.row(align=True)
                for k, lbl in (("cavity", "+Cav"), ("edge_wear", "+Edge"), ("grunge", "+Grunge"), ("noise", "+Noise"), ("tex", "+Tex")):
                    op_a = mbar.operator("bsub.add_mask_term", text=lbl)
                    op_a.kind = k
                if lyr.mask:
                    insp.operator("bsub.remove_mask_term", text="Remove Selected Mask", icon="REMOVE")

                # Selected mask term properties
                if 0 <= m_sel < len(lyr.mask):
                    m = lyr.mask[m_sel]
                    mbox = insp.box()
                    mbox.prop(ui, "mask_op", expand=True)
                    mbox.prop(ui, "mask_weight", slider=True)
                    r_out = mbox.row(align=True)
                    r_out.prop(ui, "mask_out_min", text="Min")
                    r_out.prop(ui, "mask_out_max", text="Max")

                    if m.kind in ("cavity", "convexity"):
                        mbox.prop(ui, "mask_dist")
                    elif m.kind == "edge_wear":
                        mbox.prop(ui, "mask_radius")
                    elif m.kind == "noise":
                        mbox.prop(ui, "mask_scale")
                        mbox.prop(ui, "mask_detail")
                    elif m.kind == "grunge":
                        mbox.prop(ui, "mask_grunge_style")
                        mbox.prop(ui, "mask_tile")
                        mbox.prop(ui, "mask_scale")
                        mbox.prop(ui, "mask_balance", slider=True)
                        mbox.prop(ui, "mask_detail", slider=True)
                        mbox.prop(ui, "mask_seed")
                    elif m.kind == "tex":
                        mbox.prop(ui, "mask_tex_source")
                        mbox.prop(ui, "mask_tex_channel")
                        mbox.prop(ui, "mask_tile")

                    mbox.prop(ui, "mask_contrast")
                    mbox.prop(ui, "mask_bias", slider=True)
                    mbox.prop(ui, "mask_invert")

        # === 4. EXPORT / PROJECTOR FOOTER ===
        if mat is not None:
            f_row = layout.row(align=True)
            f_row.operator("bsub.export_spatial_pbr_pngs", text="Export PBR PNGs", icon="EXPORT")
            if active_obj is not None and active_obj.type == "EMPTY" and "bsub_decal" in active_obj:
                f_row.operator("bsub.export_projector_guide", text="Guide PNG", icon="RENDER_STILL")


@persistent
def _on_spatial_depsgraph_update(scene, depsgraph):
    """Live-sync when a Volume or Decal Empty is moved, rotated, scaled, or Apply-Scaled."""
    if _UI_LOCK or _RECOMPILING_NOW:
        return
    if not _list_spatial_materials():
        return
    changed = False
    for upd in depsgraph.updates:
        raw_id = upd.id
        if isinstance(raw_id, bpy.types.Object) and raw_id.type == "EMPTY":
            obj = bpy.data.objects.get(raw_id.name) or raw_id
            if "bsub_volume_name" in obj or "bsub_decal" in obj:
                mw = raw_id.matrix_world
                sig = (
                    round(float(mw[0][0]), 5),
                    round(float(mw[0][1]), 5),
                    round(float(mw[0][2]), 5),
                    round(float(mw[0][3]), 5),
                    round(float(mw[1][0]), 5),
                    round(float(mw[1][1]), 5),
                    round(float(mw[1][2]), 5),
                    round(float(mw[1][3]), 5),
                    round(float(mw[2][0]), 5),
                    round(float(mw[2][1]), 5),
                    round(float(mw[2][2]), 5),
                    round(float(mw[2][3]), 5),
                    round(float(obj.empty_display_size), 5),
                )
                if _EMPTY_TRANSFORM_CACHE.get(obj.name) != sig:
                    _EMPTY_TRANSFORM_CACHE[obj.name] = sig
                    changed = True
    if changed:
        _schedule_spatial_recompile()


def register_spatial_handlers() -> None:
    if _on_spatial_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_spatial_depsgraph_update)


def unregister_spatial_handlers() -> None:
    if _on_spatial_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_spatial_depsgraph_update)


CLASSES = (
    BSubVolumeOpUI,
    BSubSpatialUIState,
    BSUB_OT_apply_spatial_dsl,
    BSUB_OT_sync_spatial_empties,
    BSUB_OT_select_layer,
    BSUB_OT_select_mask,
    BSUB_OT_add_layer_preset,
    BSUB_OT_toggle_layer_enabled,
    BSUB_OT_remove_layer,
    BSUB_OT_move_layer,
    BSUB_OT_add_mask_term,
    BSUB_OT_remove_mask_term,
    BSUB_OT_add_spatial_volume,
    BSUB_OT_select_volume,
    BSUB_OT_cycle_volume_shape,
    BSUB_OT_layer_connect_volume,
    BSUB_OT_layer_cycle_op,
    BSUB_OT_layer_move_volume,
    BSUB_OT_rebuild_spatial_mesh_maps,
    BSUB_OT_export_spatial_pbr_pngs,
    BSUB_OT_layer_remove_item,
    BSUB_OT_layer_set_meshes,
    BSUB_OT_toggle_volumes_visibility,
    BSUB_OT_import_spatial_file,
    BSUB_OT_export_spatial_file,
    BSUB_OT_export_projector_guide,
    BSUB_OT_new_spatial_material,
    BSUB_OT_rename_spatial_material,
    BSUB_OT_browse_fill_bsub,
    BSUB_OT_browse_decal_source,
    BSUB_PT_spatial_panel,
)
