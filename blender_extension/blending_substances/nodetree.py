"""Custom Blender NodeTree and typed sockets for BlendingSubstances."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

# Global re-entrancy guard while programmatically syncing DSL <-> NodeTree
_SYNC_LOCK = False

# Debounce pending live compiles so slider drags coalesce smoothly without freezing UI
_PENDING_TREES: set[str] = set()
_DEBOUNCE_SCHEDULED = False

# Track last link topology per tree so dragging nodes across canvas never triggers a compile
_LAST_LINK_SIG: dict[str, tuple] = {}


def is_sync_locked() -> bool:
    return _SYNC_LOCK


def set_sync_locked(val: bool) -> None:
    global _SYNC_LOCK
    _SYNC_LOCK = val


def _link_signature(tree: bpy.types.NodeTree) -> tuple:
    return tuple(
        sorted(
            (
                lk.from_node.name,
                lk.from_socket.name,
                lk.to_node.name,
                lk.to_socket.name,
            )
            for lk in tree.links
        )
    )


def record_link_signature(tree: bpy.types.NodeTree) -> None:
    _LAST_LINK_SIG[tree.name] = _link_signature(tree)


def _flush_debounced_evals():
    global _DEBOUNCE_SCHEDULED
    _DEBOUNCE_SCHEDULED = False
    names = list(_PENDING_TREES)
    _PENDING_TREES.clear()
    if _SYNC_LOCK:
        return None
    from . import dsl_sync

    for name in names:
        tree = bpy.data.node_groups.get(name)
        if tree is not None and getattr(tree, "bl_idname", "") == "BSubNodeTree":
            dsl_sync.sync_from_tree_and_eval(tree)
    return None


def trigger_tree_eval(tree: bpy.types.NodeTree | None, immediate: bool = False) -> None:
    global _DEBOUNCE_SCHEDULED
    if _SYNC_LOCK or tree is None:
        return
    if getattr(tree, "bl_idname", "") != "BSubNodeTree":
        return
    if not getattr(tree, "auto_compile", True):
        return
    if immediate:
        from . import dsl_sync

        dsl_sync.sync_from_tree_and_eval(tree)
        return

    _PENDING_TREES.add(tree.name)
    if not _DEBOUNCE_SCHEDULED:
        _DEBOUNCE_SCHEDULED = True
        bpy.app.timers.register(_flush_debounced_evals, first_interval=0.03)


def _on_tree_prop_update(self, context):
    trigger_tree_eval(self)


def _on_material_name_update(self, context):
    if _SYNC_LOCK:
        return
    new_name = (self.material_name or "").strip()
    if not new_name:
        return
    # Mirror graph name and linked material name cleanly
    if self.name != new_name:
        self.name = new_name
    if self.linked_material is not None and self.linked_material.name != new_name:
        self.linked_material.name = new_name
    if self.dsl_text is not None:
        want_txt = f"{new_name}.bsub"
        if self.dsl_text.name != want_txt:
            self.dsl_text.name = want_txt
    trigger_tree_eval(self)


def _on_preview_prop_update(self, context):
    from . import preview

    preview.sync_2d_preview(self, force=True)
    preview._tag_redraw_areas(("NODE_EDITOR", "IMAGE_EDITOR"))


def _on_socket_update(self, context):
    node = getattr(self, "node", None)
    tree = getattr(node, "id_data", None) if node else None
    trigger_tree_eval(tree)


class BSubNodeTree(bpy.types.NodeTree):
    """DSL-driven procedural PBR material node tree."""

    bl_idname = "BSubNodeTree"
    bl_label = "BlendingSubstances"
    bl_icon = "TEXTURE"

    material_name: StringProperty(
        name="Material Name",
        description="Mirrored graph & linked Blender material name (editing renames both)",
        default="material",
        update=_on_material_name_update,
    )
    preview_res: EnumProperty(
        name="Preview Res",
        description="Interactive compilation resolution",
        items=[
            ("128", "128", "Ultra-fast draft preview"),
            ("256", "256", "Fast interactive preview"),
            ("512", "512", "Standard interactive preview"),
            ("1024", "1024", "High-res preview"),
            ("2048", "2048", "2K preview"),
        ],
        default="512",
        update=_on_tree_prop_update,
    )
    export_res: EnumProperty(
        name="Export Res",
        description="Resolution used when baking/exporting PBR PNGs",
        items=[
            ("512", "512", "512x512"),
            ("1024", "1024", "1K (1024x1024)"),
            ("2048", "2048", "2K (2048x2048)"),
            ("4096", "4096", "4K (4096x4096)"),
        ],
        default="2048",
    )
    tile_w: FloatProperty(
        name="Tile W (m)",
        default=2.0,
        min=0.05,
        soft_max=20.0,
        update=_on_tree_prop_update,
    )
    tile_h: FloatProperty(
        name="Tile H (m)",
        default=2.0,
        min=0.05,
        soft_max=20.0,
        update=_on_tree_prop_update,
    )
    depth: FloatProperty(
        name="Depth (m)",
        description="Physical height range represented by 0..1 height",
        default=0.12,
        min=0.001,
        soft_max=1.0,
        update=_on_tree_prop_update,
    )
    wrap_mode: EnumProperty(
        name="Wrap",
        items=[
            ("xy", "XY Tile", "Seamless toroidal wrap on X and Y"),
            ("x", "X Only", "Wrap horizontally only (trim sheet)"),
            ("y", "Y Only", "Wrap vertically only"),
            ("none", "None", "Clamp edges (non-tiling)"),
        ],
        default="xy",
        update=_on_tree_prop_update,
    )
    normal_conv: EnumProperty(
        name="Normal",
        items=[
            ("gl", "OpenGL (+Y)", "Blender / glTF / Godot / Unity (+Y)"),
            ("dx", "DirectX (-Y)", "Unreal / DirectX (-Y)"),
        ],
        default="gl",
        update=_on_tree_prop_update,
    )
    seed: IntProperty(
        name="Seed",
        default=42,
        min=0,
        update=_on_tree_prop_update,
    )
    auto_compile: BoolProperty(
        name="Live Compile",
        description="Recompile automatically when nodes or parameters change",
        default=True,
    )
    dsl_text: PointerProperty(
        name="DSL Text",
        type=bpy.types.Text,
        description="Linked Blender Text datablock storing the live .bsub DSL",
    )
    dsl_filepath: StringProperty(
        name="DSL File",
        subtype="FILE_PATH",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
        description="External .bsub file path watched for automatic hot-reloading",
        default="",
    )
    hot_reload_dsl: BoolProperty(
        name="Hot Reload DSL",
        description="Automatically reload when the .bsub file on disk or linked Text datablock changes",
        default=True,
    )
    contact_ao: FloatProperty(
        name="Contact AO",
        description="3D Cycles/EEVEE geometry Ambient Occlusion darkening in corners and contact creases",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_tree_prop_update,
    )
    contact_ao_dist: FloatProperty(
        name="AO Dist (m)",
        description="Ray distance (meters) for 3D geometry Contact AO",
        default=0.55,
        min=0.05,
        soft_max=2.5,
        update=_on_tree_prop_update,
    )
    projection_mode: EnumProperty(
        name="Projection",
        description="How the compiled material maps onto 3D geometry",
        items=[
            ("UV", "UV Map", "Standard UV coordinates with tangent-space normal map"),
            ("TRIPLANAR", "Triplanar (UV-Free)", "Metric object-space box projection with tangent-free height bump (zero UVs required)"),
        ],
        default="UV",
        update=_on_tree_prop_update,
    )
    triplanar_blend: FloatProperty(
        name="Box Blend",
        description="Triplanar box projection blend softness across face transitions",
        default=0.22,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_tree_prop_update,
    )
    linked_material: PointerProperty(
        name="Target Material",
        type=bpy.types.Material,
        description="Blender Principled BSDF material synced from this graph",
    )
    last_status: StringProperty(
        name="Status",
        default="Ready",
    )
    last_error: StringProperty(
        name="Last Error",
        default="",
    )
    pinned_node_name: StringProperty(
        name="Pinned Node",
        description="Lock the 2D View (BSub_Preview) to this downstream node while editing upstream",
        default="",
        update=_on_preview_prop_update,
    )
    thumb_mode: EnumProperty(
        name="Node Previews",
        description="Live GPU thumbnails drawn above nodes in the graph",
        items=[
            ("ALL", "All Nodes", "Show live GPU thumbnail above every node"),
            ("ACTIVE", "Selected & Pinned", "Show thumbnails only on selected and pinned nodes"),
            ("OFF", "Off", "Hide node thumbnails"),
        ],
        default="ALL",
        update=_on_preview_prop_update,
    )
    thumb_size: IntProperty(
        name="Thumb Size",
        description="Display size of node thumbnails in UI pixels",
        default=96,
        min=48,
        max=220,
        update=_on_preview_prop_update,
    )
    preview_tile_2x2: BoolProperty(
        name="Tile 2x2",
        description="Tile BSub_Preview 2x2 in the Image Editor to inspect seams",
        default=False,
        update=_on_preview_prop_update,
    )
    preview_grid_overlay: BoolProperty(
        name="UV Grid 0-1",
        description="Overlay a 0.0-1.0 diagnostic UV coordinate grid & ruler on BSub_Preview",
        default=False,
        update=_on_preview_prop_update,
    )
    preview_grid_steps: IntProperty(
        name="Grid Divisions",
        description="Number of major grid divisions across 0..1 (e.g. 10 = every 0.1)",
        default=10,
        min=2,
        max=20,
        update=_on_preview_prop_update,
    )

    def update(self):
        # Blender invokes update() on node drag/selection too; only compile when links actually changed!
        if _SYNC_LOCK:
            return
        sig = _link_signature(self)
        if _LAST_LINK_SIG.get(self.name) == sig:
            return
        _LAST_LINK_SIG[self.name] = sig
        trigger_tree_eval(self)


class BSubGraySocket(bpy.types.NodeSocket):
    """Grayscale scalar buffer socket (0..1)."""

    bl_idname = "BSubGraySocket"
    bl_label = "Gray"

    default_value: FloatProperty(
        name="Value",
        default=0.5,
        min=0.0,
        max=1.0,
        update=_on_socket_update,
    )
    show_default: BoolProperty(default=True)

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked or not self.show_default:
            layout.label(text=text)
        else:
            layout.prop(self, "default_value", text=text)

    def draw_color(self, context, node):
        return (0.72, 0.72, 0.72, 1.0)


class BSubColorSocket(bpy.types.NodeSocket):
    """Linear RGB color buffer socket."""

    bl_idname = "BSubColorSocket"
    bl_label = "Color"

    default_value: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.5, 0.5, 0.5),
        update=_on_socket_update,
    )
    show_default: BoolProperty(default=True)

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked or not self.show_default:
            layout.label(text=text)
        else:
            layout.prop(self, "default_value", text=text)

    def draw_color(self, context, node):
        return (0.88, 0.72, 0.22, 1.0)


class BSubAnySocket(bpy.types.NodeSocket):
    """Polymorphic Gray-or-Color socket (supports scalar or color literal fallback)."""

    bl_idname = "BSubAnySocket"
    bl_label = "Gray / Color"

    literal_kind: EnumProperty(
        name="Kind",
        items=[
            ("SCALAR", "Scalar", "Grayscale constant"),
            ("COLOR", "Color", "RGB color constant"),
        ],
        default="SCALAR",
        update=_on_socket_update,
    )
    default_scalar: FloatProperty(
        name="Value",
        default=0.5,
        min=0.0,
        max=1.0,
        update=_on_socket_update,
    )
    default_color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.5, 0.5, 0.5),
        update=_on_socket_update,
    )
    show_default: BoolProperty(default=True)

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked or not self.show_default:
            layout.label(text=text)
        else:
            row = layout.row(align=True)
            if self.literal_kind == "COLOR":
                row.prop(self, "default_color", text=text)
            else:
                row.prop(self, "default_scalar", text=text)

    def draw_color(self, context, node):
        return (0.35, 0.78, 0.85, 1.0)


CLASSES = (
    BSubNodeTree,
    BSubGraySocket,
    BSubColorSocket,
    BSubAnySocket,
)
