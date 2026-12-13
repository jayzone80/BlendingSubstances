"""Vertical-slice BlendingSubstances node classes (1:1 parity with .bsub DSL ops)."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)

from .nodetree import trigger_tree_eval


def _on_node_prop_update(self, context):
    tree = getattr(self, "id_data", None)
    trigger_tree_eval(tree)


def _on_stop_update(self, context):
    # PropertyGroup's id_data is the owning NodeTree
    tree = getattr(self, "id_data", None)
    trigger_tree_eval(tree)


def _on_node_preview_change(self, context):
    from . import preview

    tree = getattr(self, "id_data", None)
    if tree is not None:
        preview.sync_2d_preview(tree, force=True)
        preview._tag_redraw_areas(("NODE_EDITOR", "IMAGE_EDITOR"))


class BSubGradStop(bpy.types.PropertyGroup):
    pos: FloatProperty(name="Pos", default=0.0, min=0.0, max=1.0, update=_on_stop_update)
    color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.5, 0.5, 0.5),
        update=_on_stop_update,
    )


class BSUB_OT_grad_add_stop(bpy.types.Operator):
    bl_idname = "bsub.grad_add_stop"
    bl_label = "Add Gradient Stop"
    node_name: StringProperty()

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None:
            return {"CANCELLED"}
        node = tree.nodes.get(self.node_name)
        if node is None:
            return {"CANCELLED"}
        st = node.stops.add()
        st.pos = 0.5
        st.color = (0.5, 0.5, 0.5)
        trigger_tree_eval(tree)
        return {"FINISHED"}


class BSUB_OT_grad_remove_stop(bpy.types.Operator):
    bl_idname = "bsub.grad_remove_stop"
    bl_label = "Remove Gradient Stop"
    node_name: StringProperty()
    index: IntProperty()

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None:
            return {"CANCELLED"}
        node = tree.nodes.get(self.node_name)
        if node is None or len(node.stops) <= 1:
            return {"CANCELLED"}
        node.stops.remove(self.index)
        trigger_tree_eval(tree)
        return {"FINISHED"}


class BSubNodeBase(bpy.types.Node):
    """Base class for all BlendingSubstances nodes."""

    bsub_op: str = ""

    var_name: StringProperty(
        name="ID",
        description="Primary buffer variable name in the .bsub DSL",
        default="",
        update=_on_node_prop_update,
    )
    var_name2: StringProperty(
        name="ID 2",
        description="Secondary buffer variable name (for 2-output nodes)",
        default="",
        update=_on_node_prop_update,
    )

    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == "BSubNodeTree"

    def draw_buttons_ext(self, context, layout):
        tree = self.id_data
        is_pinned = bool(tree and getattr(tree, "pinned_node_name", "") == self.name)
        op = layout.operator(
            "bsub.toggle_pin",
            text="Unpin 2D View" if is_pinned else "Pin to 2D View",
            icon="PINNED" if is_pinned else "UNPINNED",
            depress=is_pinned,
        )
        op.node_name = self.name
        layout.prop(self, "var_name", text="DSL Var")
        if len(self.outputs) > 1:
            layout.prop(self, "var_name2", text="DSL Var 2")


# ---------- Generators ----------


class BSubTileGridNode(BSubNodeBase):
    bl_idname = "BSubTileGridNode"
    bl_label = "Tile Grid"
    bl_width_default = 200
    bsub_op = "tile_grid"

    rows: IntProperty(name="Rows", default=8, min=1, max=128, update=_on_node_prop_update)
    cols: IntProperty(name="Cols", default=4, min=1, max=128, update=_on_node_prop_update)
    stagger: FloatProperty(name="Stagger", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    gap: FloatProperty(name="Gap", default=0.035, min=0.0, max=0.5, precision=3, update=_on_node_prop_update)
    bevel: FloatProperty(name="Bevel", default=0.05, min=0.001, max=0.5, precision=3, update=_on_node_prop_update)
    rand_h: FloatProperty(name="Rand Height", default=0.22, min=0.0, max=1.0, update=_on_node_prop_update)
    tilt: FloatProperty(name="Tilt", default=0.08, min=0.0, max=1.0, update=_on_node_prop_update)
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)
    preview_output: EnumProperty(
        name="Preview",
        items=[("0", "Height", "Preview Height output"), ("1", "ID", "Preview Brick ID output")],
        default="0",
        update=_on_node_preview_change,
    )

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Height")
        self.outputs.new("BSubGraySocket", "ID")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "preview_output", expand=True)
        row = layout.row(align=True)
        row.prop(self, "rows")
        row.prop(self, "cols")
        layout.prop(self, "stagger")
        layout.prop(self, "gap")
        layout.prop(self, "bevel")
        layout.prop(self, "rand_h")
        layout.prop(self, "tilt")
        layout.prop(self, "seed")


class BSubFbmNode(BSubNodeBase):
    bl_idname = "BSubFbmNode"
    bl_label = "FBM Noise"
    bl_width_default = 185
    bsub_op = "fbm"

    scale_x: FloatProperty(name="Scale X", default=8.0, min=1.0, soft_max=64.0, update=_on_node_prop_update)
    scale_y: FloatProperty(name="Scale Y", default=8.0, min=1.0, soft_max=64.0, update=_on_node_prop_update)
    octaves: IntProperty(name="Octaves", default=4, min=1, max=12, update=_on_node_prop_update)
    lacunarity: FloatProperty(name="Lacunarity", default=2.0, min=1.0, max=4.0, update=_on_node_prop_update)
    gain: FloatProperty(name="Gain", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    ridged: BoolProperty(name="Ridged", default=False, update=_on_node_prop_update)
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "scale_x", text="X")
        row.prop(self, "scale_y", text="Y")
        layout.prop(self, "octaves")
        layout.prop(self, "lacunarity")
        layout.prop(self, "gain")
        layout.prop(self, "ridged")
        layout.prop(self, "seed")


class BSubVoronoiNode(BSubNodeBase):
    bl_idname = "BSubVoronoiNode"
    bl_label = "Voronoi"
    bl_width_default = 185
    bsub_op = "voronoi"

    scale_x: FloatProperty(name="Scale X", default=6.0, min=1.0, soft_max=64.0, update=_on_node_prop_update)
    scale_y: FloatProperty(name="Scale Y", default=6.0, min=1.0, soft_max=64.0, update=_on_node_prop_update)
    jitter: FloatProperty(name="Jitter", default=0.9, min=0.0, max=1.0, update=_on_node_prop_update)
    mode: EnumProperty(
        name="Mode",
        items=[
            ("f1", "F1", "Distance to nearest cell"),
            ("f2", "F2", "Distance to 2nd nearest cell"),
            ("f2_minus_f1", "F2 - F1", "Cracks / cell boundaries"),
            ("edge", "Edge", "Exact perpendicular edge distance"),
            ("id", "Cell ID", "Deterministic random value per cell"),
        ],
        default="f1",
        update=_on_node_prop_update,
    )
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode", text="")
        row = layout.row(align=True)
        row.prop(self, "scale_x", text="X")
        row.prop(self, "scale_y", text="Y")
        layout.prop(self, "jitter")
        layout.prop(self, "seed")


class BSubGrungeNode(BSubNodeBase):
    bl_idname = "BSubGrungeNode"
    bl_label = "Grunge"
    bl_width_default = 195
    bsub_op = "grunge"

    style: EnumProperty(
        name="Style",
        items=[
            ("smudges", "Smudges", "Domain-warped oily cloud smudges (gold, glass, polish)"),
            ("scratches", "Scratches", "Curved & straight micro-scratches with dust"),
            ("water_stains", "Water Stains", "Dried droplet rings & moisture spots"),
            ("streaks", "Streaks", "Vertical gravity drips & rain leaks"),
            ("dirt", "Dirt", "Clumped grime, cracks & pitted dust"),
        ],
        default="smudges",
        update=_on_node_prop_update,
    )
    scale: FloatProperty(name="Scale", default=4.0, min=1.0, max=32.0, update=_on_node_prop_update)
    balance: FloatProperty(name="Balance", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    contrast: FloatProperty(name="Contrast", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    detail: FloatProperty(name="Detail", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        layout.prop(self, "style", text="")
        layout.prop(self, "scale")
        layout.prop(self, "balance")
        layout.prop(self, "contrast")
        layout.prop(self, "detail")
        layout.prop(self, "seed")


class BSubConstGrayNode(BSubNodeBase):
    bl_idname = "BSubConstGrayNode"
    bl_label = "Constant Gray"
    bl_width_default = 160
    bsub_op = "const_gray"

    value: FloatProperty(name="Value", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.22, 0.22, 0.22)

    def draw_buttons(self, context, layout):
        layout.prop(self, "value")


class BSubConstColorNode(BSubNodeBase):
    bl_idname = "BSubConstColorNode"
    bl_label = "Constant Color"
    bl_width_default = 160
    bsub_op = "const_color"

    color_val: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.5, 0.5, 0.5),
        update=_on_node_prop_update,
    )

    def init(self, context):
        self.outputs.new("BSubColorSocket", "Out")
        self.use_custom_color = True
        self.color = (0.34, 0.28, 0.14)

    def draw_buttons(self, context, layout):
        layout.prop(self, "color_val", text="")


class BSubShapeNode(BSubNodeBase):
    bl_idname = "BSubShapeNode"
    bl_label = "Shape"
    bl_width_default = 190
    bsub_op = "shape"

    kind: EnumProperty(
        name="Shape",
        items=[
            ("disc", "Disc", "Beveled circle / ellipse"),
            ("box", "Box", "Beveled rectangle"),
            ("paraboloid", "Paraboloid", "Smooth dome"),
            ("cone", "Cone", "Conical spike"),
            ("pyramid", "Pyramid", "Square pyramid"),
            ("polygon", "Polygon", "Regular N-gon"),
            ("blade", "Blade / Leaf", "Tapered arched blade"),
        ],
        default="disc",
        update=_on_node_prop_update,
    )
    sx: FloatProperty(name="Width", default=0.8, min=0.01, max=2.0, update=_on_node_prop_update)
    sy: FloatProperty(name="Height", default=0.8, min=0.01, max=2.0, update=_on_node_prop_update)
    cx: FloatProperty(name="Pos X", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    cy: FloatProperty(name="Pos Y", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    bevel: FloatProperty(name="Bevel", default=0.15, min=0.001, max=1.0, update=_on_node_prop_update)
    rot: FloatProperty(name="Rotation", default=0.0, soft_min=-180.0, soft_max=180.0, update=_on_node_prop_update)
    curve: FloatProperty(name="Curve", default=0.0, min=-1.0, max=1.0, update=_on_node_prop_update)
    sides: IntProperty(name="Sides", default=6, min=3, max=16, update=_on_node_prop_update)

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        layout.prop(self, "kind", text="")
        row = layout.row(align=True)
        row.prop(self, "sx", text="W")
        row.prop(self, "sy", text="H")
        row = layout.row(align=True)
        row.prop(self, "cx", text="X")
        row.prop(self, "cy", text="Y")
        layout.prop(self, "bevel")
        layout.prop(self, "rot")
        if self.kind == "polygon":
            layout.prop(self, "sides")
        elif self.kind == "blade":
            layout.prop(self, "curve")


class BSubGradientNode(BSubNodeBase):
    bl_idname = "BSubGradientNode"
    bl_label = "Gradient"
    bl_width_default = 180
    bsub_op = "gradient"

    angle: FloatProperty(name="Angle", default=0.0, soft_min=-180.0, soft_max=180.0, update=_on_node_prop_update)
    freq: FloatProperty(name="Frequency", default=1.0, min=0.05, soft_max=16.0, update=_on_node_prop_update)
    radial: BoolProperty(name="Radial", default=False, update=_on_node_prop_update)
    wave: BoolProperty(name="Periodic Wave", default=False, update=_on_node_prop_update)

    def init(self, context):
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        if not self.radial:
            layout.prop(self, "angle")
        layout.prop(self, "freq")
        row = layout.row(align=True)
        row.prop(self, "radial", toggle=True)
        row.prop(self, "wave", toggle=True)


class BSubSplatterNode(BSubNodeBase):
    bl_idname = "BSubSplatterNode"
    bl_label = "Splatter"
    bl_width_default = 205
    bsub_op = "splatter"

    count: IntProperty(name="Count", default=120, min=1, max=10000, update=_on_node_prop_update)
    scale_min: FloatProperty(name="Scale Min", default=0.08, min=0.005, max=2.0, update=_on_node_prop_update)
    scale_max: FloatProperty(name="Scale Max", default=0.16, min=0.005, max=2.0, update=_on_node_prop_update)
    aspect: FloatProperty(name="Aspect", default=1.0, min=0.1, max=10.0, update=_on_node_prop_update)
    rot_min: FloatProperty(name="Rot Min", default=0.0, soft_min=-360.0, soft_max=360.0, update=_on_node_prop_update)
    rot_max: FloatProperty(name="Rot Max", default=360.0, soft_min=-360.0, soft_max=360.0, update=_on_node_prop_update)
    h_min: FloatProperty(name="Height Min", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    h_max: FloatProperty(name="Height Max", default=1.0, min=0.0, max=1.0, update=_on_node_prop_update)
    mode: EnumProperty(
        name="Mode",
        items=[("max", "Max", "Max height"), ("add", "Add", "Additive"), ("over", "Over", "Alpha over")],
        default="max",
        update=_on_node_prop_update,
    )
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)
    preview_output: EnumProperty(
        name="Preview",
        items=[("0", "Height", "Preview Height"), ("1", "ID", "Preview Stamp ID")],
        default="0",
        update=_on_node_preview_change,
    )

    def init(self, context):
        s1 = self.inputs.new("BSubGraySocket", "Stamp")
        s1.show_default = False
        s2 = self.inputs.new("BSubGraySocket", "Mask")
        s2.show_default = False
        self.outputs.new("BSubGraySocket", "Height")
        self.outputs.new("BSubGraySocket", "ID")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "preview_output", expand=True)
        layout.prop(self, "mode", text="")
        layout.prop(self, "count")
        row = layout.row(align=True)
        row.prop(self, "scale_min", text="S")
        row.prop(self, "scale_max", text="")
        layout.prop(self, "aspect")
        row = layout.row(align=True)
        row.prop(self, "rot_min", text="Rot")
        row.prop(self, "rot_max", text="")
        row = layout.row(align=True)
        row.prop(self, "h_min", text="H")
        row.prop(self, "h_max", text="")
        layout.prop(self, "seed")


class BSubTileSamplerNode(BSubNodeBase):
    bl_idname = "BSubTileSamplerNode"
    bl_label = "Tile Sampler"
    bl_width_default = 215
    bsub_op = "tile_sampler"

    rows: IntProperty(name="Rows", default=6, min=1, max=64, update=_on_node_prop_update)
    cols: IntProperty(name="Cols", default=6, min=1, max=64, update=_on_node_prop_update)
    stagger: FloatProperty(name="Stagger", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    scale: FloatProperty(name="Scale", default=0.85, min=0.05, max=4.0, update=_on_node_prop_update)
    scale_rand: FloatProperty(name="Scale Rand", default=0.15, min=0.0, max=1.0, update=_on_node_prop_update)
    scale_map_str: FloatProperty(name="Scale Map Str", default=0.5, min=-2.0, max=2.0, update=_on_node_prop_update)
    rot: FloatProperty(name="Rotation", default=0.0, soft_min=-180.0, soft_max=180.0, update=_on_node_prop_update)
    rot_rand: FloatProperty(name="Rot Rand", default=0.0, min=0.0, max=1.0, update=_on_node_prop_update)
    rot_map_str: FloatProperty(name="Rot Map Str", default=1.0, min=-2.0, max=2.0, update=_on_node_prop_update)
    pos_rand: FloatProperty(name="Pos Rand", default=0.15, min=0.0, max=1.0, update=_on_node_prop_update)
    h_rand: FloatProperty(name="Height Rand", default=0.2, min=0.0, max=0.95, update=_on_node_prop_update)
    mask_thresh: FloatProperty(name="Mask Thresh", default=0.1, min=0.0, max=1.0, update=_on_node_prop_update)
    mode: EnumProperty(
        name="Mode",
        items=[("max", "Max", "Max height"), ("add", "Add", "Additive"), ("over", "Over", "Alpha over")],
        default="max",
        update=_on_node_prop_update,
    )
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)
    preview_output: EnumProperty(
        name="Preview",
        items=[("0", "Height", "Preview Height"), ("1", "ID", "Preview Tile ID")],
        default="0",
        update=_on_node_preview_change,
    )

    def init(self, context):
        for name in ("Pattern", "Scale Map", "Rot Map", "Mask"):
            s = self.inputs.new("BSubGraySocket", name)
            s.show_default = False
        self.outputs.new("BSubGraySocket", "Height")
        self.outputs.new("BSubGraySocket", "ID")
        self.use_custom_color = True
        self.color = (0.18, 0.30, 0.38)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "preview_output", expand=True)
        layout.prop(self, "mode", text="")
        row = layout.row(align=True)
        row.prop(self, "rows")
        row.prop(self, "cols")
        layout.prop(self, "stagger")
        row = layout.row(align=True)
        row.prop(self, "scale")
        row.prop(self, "scale_rand", text="Rnd")
        layout.prop(self, "pos_rand")
        row = layout.row(align=True)
        row.prop(self, "rot")
        row.prop(self, "rot_rand", text="Rnd")
        layout.prop(self, "h_rand")
        if self.inputs["Scale Map"].is_linked:
            layout.prop(self, "scale_map_str")
        if self.inputs["Rot Map"].is_linked:
            layout.prop(self, "rot_map_str")
        if self.inputs["Mask"].is_linked:
            layout.prop(self, "mask_thresh")
        layout.prop(self, "seed")


# ---------- Filters & Warps ----------


class BSubBlurNode(BSubNodeBase):
    bl_idname = "BSubBlurNode"
    bl_label = "Blur"
    bl_width_default = 175
    bsub_op = "blur"

    rad: FloatProperty(name="Radius", default=2.0, min=0.0, soft_max=32.0, update=_on_node_prop_update)
    aniso: FloatProperty(name="Aniso", default=0.0, min=0.0, max=1.0, update=_on_node_prop_update)
    angle: FloatProperty(name="Angle", default=0.0, soft_min=-180.0, soft_max=180.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubAnySocket", "In")
        s.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "rad")
        layout.prop(self, "aniso")
        if self.aniso > 0.01:
            layout.prop(self, "angle")


class BSubSlopeBlurNode(BSubNodeBase):
    bl_idname = "BSubSlopeBlurNode"
    bl_label = "Slope Blur"
    bl_width_default = 185
    bsub_op = "slope_blur"

    strength: FloatProperty(name="Strength", default=0.02, min=0.0, soft_max=0.15, precision=3, update=_on_node_prop_update)
    samples: IntProperty(name="Samples", default=8, min=1, max=32, update=_on_node_prop_update)
    mode: EnumProperty(
        name="Mode",
        items=[
            ("min", "Min (Chip/Erode)", "Minimum along slope — chipping & wear"),
            ("max", "Max (Dilate)", "Maximum along slope"),
            ("avg", "Avg (Blur)", "Average along slope"),
        ],
        default="min",
        update=_on_node_prop_update,
    )

    def init(self, context):
        s1 = self.inputs.new("BSubAnySocket", "In")
        s1.show_default = False
        s2 = self.inputs.new("BSubGraySocket", "Slope")
        s2.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode", text="")
        layout.prop(self, "strength")
        layout.prop(self, "samples")


class BSubWarpNode(BSubNodeBase):
    bl_idname = "BSubWarpNode"
    bl_label = "Warp"
    bl_width_default = 175
    bsub_op = "warp"

    strength: FloatProperty(name="Strength", default=0.05, soft_min=-0.25, soft_max=0.25, precision=3, update=_on_node_prop_update)

    def init(self, context):
        s1 = self.inputs.new("BSubAnySocket", "In")
        s1.show_default = False
        s2 = self.inputs.new("BSubGraySocket", "Guide")
        s2.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "strength")


class BSubDirWarpNode(BSubNodeBase):
    bl_idname = "BSubDirWarpNode"
    bl_label = "Directional Warp"
    bl_width_default = 180
    bsub_op = "dir_warp"

    strength: FloatProperty(name="Strength", default=0.08, soft_min=-0.5, soft_max=0.5, precision=3, update=_on_node_prop_update)
    angle: FloatProperty(name="Angle", default=0.0, soft_min=-180.0, soft_max=180.0, update=_on_node_prop_update)

    def init(self, context):
        s1 = self.inputs.new("BSubAnySocket", "In")
        s1.show_default = False
        s2 = self.inputs.new("BSubGraySocket", "Guide")
        s2.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "strength")
        layout.prop(self, "angle")


class BSubVectorWarpNode(BSubNodeBase):
    bl_idname = "BSubVectorWarpNode"
    bl_label = "Vector Warp"
    bl_width_default = 175
    bsub_op = "vector_warp"

    strength: FloatProperty(name="Strength", default=0.05, soft_min=-0.5, soft_max=0.5, precision=3, update=_on_node_prop_update)

    def init(self, context):
        s1 = self.inputs.new("BSubAnySocket", "In")
        s1.show_default = False
        s2 = self.inputs.new("BSubColorSocket", "Vector")
        s2.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "strength")


class BSubFloodFillNode(BSubNodeBase):
    bl_idname = "BSubFloodFillNode"
    bl_label = "Flood Fill"
    bl_width_default = 185
    bsub_op = "flood_fill"

    mode: EnumProperty(
        name="Mode",
        items=[
            ("id", "Random ID", "Unique random grayscale per island"),
            ("grad_x", "Gradient X", "Horizontal gradient per island"),
            ("grad_y", "Gradient Y", "Vertical gradient per island"),
            ("rand_grad", "Random Gradient", "Random-angle gradient per island"),
            ("size", "Island Size", "Normalized area per island"),
        ],
        default="id",
        update=_on_node_prop_update,
    )
    thresh: FloatProperty(name="Threshold", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    seed: IntProperty(name="Seed", default=42, min=0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "Mask")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode", text="")
        layout.prop(self, "thresh")
        layout.prop(self, "seed")


class BSubDistanceNode(BSubNodeBase):
    bl_idname = "BSubDistanceNode"
    bl_label = "Distance"
    bl_width_default = 180
    bsub_op = "distance"

    thresh: FloatProperty(name="Threshold", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    max_dist: FloatProperty(name="Max Dist UV", default=0.15, min=0.002, max=1.0, precision=3, update=_on_node_prop_update)
    inside: BoolProperty(name="Inside", default=False, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "Mask")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "max_dist")
        layout.prop(self, "thresh")
        layout.prop(self, "inside")


class BSubBevelNode(BSubNodeBase):
    bl_idname = "BSubBevelNode"
    bl_label = "Bevel"
    bl_width_default = 180
    bsub_op = "bevel"

    dist: FloatProperty(name="Distance", default=0.04, soft_min=-0.25, soft_max=0.25, precision=3, update=_on_node_prop_update)
    smooth: FloatProperty(name="Smoothness", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    thresh: FloatProperty(name="Threshold", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "Mask")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "dist")
        layout.prop(self, "smooth")
        layout.prop(self, "thresh")


class BSubEdgeDetectNode(BSubNodeBase):
    bl_idname = "BSubEdgeDetectNode"
    bl_label = "Edge Detect"
    bl_width_default = 180
    bsub_op = "edge_detect"

    width: FloatProperty(name="Edge Width", default=0.015, min=0.001, max=0.25, precision=3, update=_on_node_prop_update)
    roundness: FloatProperty(name="Roundness", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    tol: FloatProperty(name="Tolerance", default=0.1, min=0.001, max=0.95, precision=3, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "width")
        layout.prop(self, "roundness")
        layout.prop(self, "tol")


class BSubTransformNode(BSubNodeBase):
    bl_idname = "BSubTransformNode"
    bl_label = "Transform 2D"
    bl_width_default = 190
    bsub_op = "transform"

    tile_x: FloatProperty(name="Tile X", default=1.0, min=0.05, soft_max=16.0, update=_on_node_prop_update)
    tile_y: FloatProperty(name="Tile Y", default=1.0, min=0.05, soft_max=16.0, update=_on_node_prop_update)
    off_x: FloatProperty(name="Off X", default=0.0, soft_min=-1.0, soft_max=1.0, update=_on_node_prop_update)
    off_y: FloatProperty(name="Off Y", default=0.0, soft_min=-1.0, soft_max=1.0, update=_on_node_prop_update)
    rot: FloatProperty(name="Rotation", default=0.0, soft_min=-180.0, soft_max=180.0, update=_on_node_prop_update)
    wrap_override: EnumProperty(
        name="Wrap",
        items=[
            ("inherit", "Inherit", "Use graph wrap mode"),
            ("xy", "XY Tile", "Repeat both axes"),
            ("x", "X Only", "Repeat X, clamp Y"),
            ("y", "Y Only", "Repeat Y, clamp X"),
            ("none", "Clamp", "No repeat"),
        ],
        default="inherit",
        update=_on_node_prop_update,
    )

    def init(self, context):
        s = self.inputs.new("BSubAnySocket", "In")
        s.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "tile_x", text="TX")
        row.prop(self, "tile_y", text="TY")
        row = layout.row(align=True)
        row.prop(self, "off_x", text="OX")
        row.prop(self, "off_y", text="OY")
        layout.prop(self, "rot")
        layout.prop(self, "wrap_override", text="")


class BSubQuantizeNode(BSubNodeBase):
    bl_idname = "BSubQuantizeNode"
    bl_label = "Quantize"
    bl_width_default = 175
    bsub_op = "quantize"

    steps: IntProperty(name="Steps", default=6, min=2, max=64, update=_on_node_prop_update)
    smooth: FloatProperty(name="Smooth", default=0.15, min=0.0, max=0.5, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.24, 0.20, 0.36)

    def draw_buttons(self, context, layout):
        layout.prop(self, "steps")
        layout.prop(self, "smooth")


# ---------- Tone, Blends & Color ----------


class BSubLevelsNode(BSubNodeBase):
    bl_idname = "BSubLevelsNode"
    bl_label = "Levels"
    bl_width_default = 190
    bsub_op = "levels"

    in_lo: FloatProperty(name="In Min", default=0.0, min=0.0, max=1.0, update=_on_node_prop_update)
    in_hi: FloatProperty(name="In Max", default=1.0, min=0.0, max=1.0, update=_on_node_prop_update)
    out_lo: FloatProperty(name="Out Min", default=0.0, min=0.0, max=1.0, update=_on_node_prop_update)
    out_hi: FloatProperty(name="Out Max", default=1.0, min=0.0, max=1.0, update=_on_node_prop_update)
    gamma: FloatProperty(name="Gamma", default=1.0, min=0.05, soft_max=4.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "in_lo", text="In")
        row.prop(self, "in_hi", text="")
        row = layout.row(align=True)
        row.prop(self, "out_lo", text="Out")
        row.prop(self, "out_hi", text="")
        layout.prop(self, "gamma")


class BSubHistScanNode(BSubNodeBase):
    bl_idname = "BSubHistScanNode"
    bl_label = "Histogram Scan"
    bl_width_default = 180
    bsub_op = "hist_scan"

    pos: FloatProperty(name="Position", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    contrast: FloatProperty(name="Contrast", default=0.5, min=0.0, max=0.999, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        layout.prop(self, "pos")
        layout.prop(self, "contrast")


class BSubInvertNode(BSubNodeBase):
    bl_idname = "BSubInvertNode"
    bl_label = "Invert"
    bl_width_default = 140
    bsub_op = "invert"

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)


class BSubBlendNode(BSubNodeBase):
    bl_idname = "BSubBlendNode"
    bl_label = "Blend"
    bl_width_default = 185
    bsub_op = "blend"

    mode: EnumProperty(
        name="Mode",
        items=[
            ("copy", "Copy", "Overwrite"),
            ("add", "Add", "Additive"),
            ("sub", "Subtract", "Subtractive"),
            ("mul", "Multiply", "Multiply"),
            ("screen", "Screen", "Screen"),
            ("max", "Max", "Lighten / Max"),
            ("min", "Min", "Darken / Min"),
            ("overlay", "Overlay", "Overlay"),
            ("soft_light", "Soft Light", "Soft Light"),
        ],
        default="overlay",
        update=_on_node_prop_update,
    )
    strength: FloatProperty(name="Opacity", default=1.0, min=0.0, max=1.0, update=_on_node_prop_update)

    def init(self, context):
        self.inputs.new("BSubAnySocket", "A")
        self.inputs.new("BSubAnySocket", "B")
        m = self.inputs.new("BSubGraySocket", "Mask")
        m.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode", text="")
        layout.prop(self, "strength")


class BSubHeightBlendNode(BSubNodeBase):
    bl_idname = "BSubHeightBlendNode"
    bl_label = "Height Blend"
    bl_width_default = 190
    bsub_op = "height_blend"

    offset: FloatProperty(name="Offset", default=0.0, min=-1.0, max=1.0, update=_on_node_prop_update)
    contrast: FloatProperty(name="Contrast", default=0.75, min=0.0, max=0.995, update=_on_node_prop_update)
    preview_output: EnumProperty(
        name="Preview",
        items=[("0", "Height", "Preview blended Height"), ("1", "Mask", "Preview top Mask")],
        default="0",
        update=_on_node_preview_change,
    )

    def init(self, context):
        s1 = self.inputs.new("BSubGraySocket", "Bottom")
        s1.show_default = False
        s2 = self.inputs.new("BSubGraySocket", "Top")
        s2.show_default = False
        self.outputs.new("BSubGraySocket", "Height")
        self.outputs.new("BSubGraySocket", "Mask")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "preview_output", expand=True)
        layout.prop(self, "offset")
        layout.prop(self, "contrast")


class BSubMixNode(BSubNodeBase):
    bl_idname = "BSubMixNode"
    bl_label = "Mix"
    bl_width_default = 180
    bsub_op = "mix"

    def init(self, context):
        self.inputs.new("BSubAnySocket", "A")
        self.inputs.new("BSubAnySocket", "B")
        s = self.inputs.new("BSubGraySocket", "By")
        s.show_default = False
        self.outputs.new("BSubAnySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)


class BSubGradMapNode(BSubNodeBase):
    bl_idname = "BSubGradMapNode"
    bl_label = "Gradient Map"
    bl_width_default = 215
    bsub_op = "grad_map"

    stops: CollectionProperty(type=BSubGradStop)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubColorSocket", "Color")
        self.use_custom_color = True
        self.color = (0.34, 0.26, 0.14)
        # Default 2 stops
        s0 = self.stops.add()
        s0.pos = 0.0
        s0.color = (0.1, 0.1, 0.1)
        s1 = self.stops.add()
        s1.pos = 1.0
        s1.color = (0.8, 0.8, 0.8)

    def draw_buttons(self, context, layout):
        for idx, st in enumerate(self.stops):
            row = layout.row(align=True)
            row.prop(st, "color", text="")
            row.prop(st, "pos", text="")
            op = row.operator("bsub.grad_remove_stop", text="", icon="X")
            op.node_name = self.name
            op.index = idx
        op = layout.operator("bsub.grad_add_stop", text="Add Stop", icon="ADD")
        op.node_name = self.name


class BSubAutoLevelsNode(BSubNodeBase):
    bl_idname = "BSubAutoLevelsNode"
    bl_label = "Auto Levels"
    bl_width_default = 155
    bsub_op = "auto_levels"

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)


class BSubHistRangeNode(BSubNodeBase):
    bl_idname = "BSubHistRangeNode"
    bl_label = "Histogram Range"
    bl_width_default = 180
    bsub_op = "hist_range"

    pos: FloatProperty(name="Position", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)
    range: FloatProperty(name="Range", default=0.5, min=0.0, max=1.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        layout.prop(self, "pos")
        layout.prop(self, "range")


class BSubPowNode(BSubNodeBase):
    bl_idname = "BSubPowNode"
    bl_label = "Power"
    bl_width_default = 165
    bsub_op = "pow"

    exp: FloatProperty(name="Exponent", default=1.0, min=0.05, soft_max=8.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        layout.prop(self, "exp")


class BSubClampNode(BSubNodeBase):
    bl_idname = "BSubClampNode"
    bl_label = "Clamp"
    bl_width_default = 175
    bsub_op = "clamp"

    lo: FloatProperty(name="Min", default=0.0, min=0.0, max=1.0, update=_on_node_prop_update)
    hi: FloatProperty(name="Max", default=1.0, min=0.0, max=1.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "In")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.28, 0.26, 0.16)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "lo")
        row.prop(self, "hi")


class BSubHslNode(BSubNodeBase):
    bl_idname = "BSubHslNode"
    bl_label = "HSL Adjust"
    bl_width_default = 180
    bsub_op = "hsl"

    h: FloatProperty(name="Hue", default=0.0, soft_min=-0.5, soft_max=0.5, update=_on_node_prop_update)
    s: FloatProperty(name="Saturation", default=1.0, min=0.0, soft_max=2.0, update=_on_node_prop_update)
    l: FloatProperty(name="Lightness", default=1.0, min=0.0, soft_max=2.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubColorSocket", "Color")
        s.show_default = False
        self.outputs.new("BSubColorSocket", "Color")
        self.use_custom_color = True
        self.color = (0.34, 0.26, 0.14)

    def draw_buttons(self, context, layout):
        layout.prop(self, "h")
        layout.prop(self, "s")
        layout.prop(self, "l")


class BSubExtractNode(BSubNodeBase):
    bl_idname = "BSubExtractNode"
    bl_label = "Channel Extract"
    bl_width_default = 170
    bsub_op = "extract"

    ch: EnumProperty(
        name="Channel",
        items=[("r", "Red", "R channel"), ("g", "Green", "G channel"), ("b", "Blue", "B channel"), ("lum", "Luminance", "Grayscale luminance")],
        default="lum",
        update=_on_node_prop_update,
    )

    def init(self, context):
        s = self.inputs.new("BSubColorSocket", "Color")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.34, 0.26, 0.14)

    def draw_buttons(self, context, layout):
        layout.prop(self, "ch", text="")


class BSubRgbMergeNode(BSubNodeBase):
    bl_idname = "BSubRgbMergeNode"
    bl_label = "RGB Merge"
    bl_width_default = 165
    bsub_op = "rgb_merge"

    def init(self, context):
        self.inputs.new("BSubGraySocket", "R")
        self.inputs.new("BSubGraySocket", "G")
        self.inputs.new("BSubGraySocket", "B")
        self.outputs.new("BSubColorSocket", "Color")
        self.use_custom_color = True
        self.color = (0.34, 0.26, 0.14)


# ---------- PBR Analysis & Output ----------


class BSubCurvatureNode(BSubNodeBase):
    bl_idname = "BSubCurvatureNode"
    bl_label = "Curvature"
    bl_width_default = 175
    bsub_op = "curvature"

    rad: FloatProperty(name="Radius", default=2.5, min=0.5, soft_max=16.0, update=_on_node_prop_update)
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=5.0, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "Height")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.34, 0.24)

    def draw_buttons(self, context, layout):
        layout.prop(self, "rad")
        layout.prop(self, "strength")


class BSubHbaoNode(BSubNodeBase):
    bl_idname = "BSubHbaoNode"
    bl_label = "Ambient Occlusion (HBAO)"
    bl_width_default = 195
    bsub_op = "hbao"

    rad: FloatProperty(name="Radius UV", default=0.08, min=0.005, max=0.25, precision=3, update=_on_node_prop_update)
    strength: FloatProperty(name="Strength", default=1.2, min=0.0, soft_max=3.0, update=_on_node_prop_update)
    dirs: IntProperty(name="Directions", default=8, min=4, max=32, update=_on_node_prop_update)

    def init(self, context):
        s = self.inputs.new("BSubGraySocket", "Height")
        s.show_default = False
        self.outputs.new("BSubGraySocket", "Out")
        self.use_custom_color = True
        self.color = (0.18, 0.34, 0.24)

    def draw_buttons(self, context, layout):
        layout.prop(self, "rad")
        layout.prop(self, "strength")
        layout.prop(self, "dirs")


class BSubOutputNode(BSubNodeBase):
    bl_idname = "BSubOutputNode"
    bl_label = "PBR Output"
    bl_width_default = 205
    bsub_op = "out"

    preview_channel: EnumProperty(
        name="Preview Map",
        description="Which PBR channel to display on this node and in the 2D View",
        items=[
            ("@sheet", "2x2 PBR Sheet", "Albedo | Normal / Height | AO"),
            ("@albedo", "Base Color", "Linear/sRGB Base Color"),
            ("@normal", "Normal", "Tangent-space Normal Map"),
            ("@height", "Height", "Height / Displacement"),
            ("@roughness", "Roughness", "Roughness Map"),
            ("@ao", "AO", "Ambient Occlusion"),
            ("@metallic", "Metallic", "Metallic Map"),
            ("@orm", "ORM", "Packed R=AO G=Rough B=Metal"),
        ],
        default="@sheet",
        update=_on_node_preview_change,
    )

    def init(self, context):
        a = self.inputs.new("BSubAnySocket", "Albedo")
        a.literal_kind = "COLOR"
        a.default_color = (0.5, 0.5, 0.5)
        h = self.inputs.new("BSubGraySocket", "Height")
        h.default_value = 0.5
        r = self.inputs.new("BSubGraySocket", "Roughness")
        r.default_value = 0.78
        m = self.inputs.new("BSubGraySocket", "Metallic")
        m.default_value = 0.0
        ao = self.inputs.new("BSubGraySocket", "AO")
        ao.default_value = 1.0
        self.use_custom_color = True
        self.color = (0.42, 0.18, 0.18)

    def draw_buttons(self, context, layout):
        tree = self.id_data
        layout.prop(self, "preview_channel", text="")
        if tree and getattr(tree, "last_status", ""):
            layout.label(text=tree.last_status, icon="INFO")


# ---------- Blender 4.x / 5.x Shift+A Add Menu ----------


def _add_node_op(layout, bl_idname: str, label: str):
    op = layout.operator("node.add_node", text=label)
    op.type = bl_idname
    op.use_transform = True


class BSUB_MT_add_generators(bpy.types.Menu):
    bl_idname = "BSUB_MT_add_generators"
    bl_label = "Generators"

    def draw(self, context):
        _add_node_op(self.layout, "BSubTileGridNode", "Tile Grid")
        _add_node_op(self.layout, "BSubTileSamplerNode", "Tile Sampler")
        _add_node_op(self.layout, "BSubSplatterNode", "Splatter")
        _add_node_op(self.layout, "BSubShapeNode", "Shape")
        _add_node_op(self.layout, "BSubGradientNode", "Gradient")
        _add_node_op(self.layout, "BSubFbmNode", "FBM Noise")
        _add_node_op(self.layout, "BSubVoronoiNode", "Voronoi")
        _add_node_op(self.layout, "BSubGrungeNode", "Grunge")
        _add_node_op(self.layout, "BSubConstGrayNode", "Constant Gray")
        _add_node_op(self.layout, "BSubConstColorNode", "Constant Color")


class BSUB_MT_add_filters(bpy.types.Menu):
    bl_idname = "BSUB_MT_add_filters"
    bl_label = "Filters & Warps"

    def draw(self, context):
        _add_node_op(self.layout, "BSubBlurNode", "Blur")
        _add_node_op(self.layout, "BSubSlopeBlurNode", "Slope Blur")
        _add_node_op(self.layout, "BSubWarpNode", "Warp")
        _add_node_op(self.layout, "BSubDirWarpNode", "Directional Warp")
        _add_node_op(self.layout, "BSubVectorWarpNode", "Vector Warp")
        _add_node_op(self.layout, "BSubTransformNode", "Transform 2D")
        _add_node_op(self.layout, "BSubQuantizeNode", "Quantize")


class BSUB_MT_add_analysis(bpy.types.Menu):
    bl_idname = "BSUB_MT_add_analysis"
    bl_label = "Analysis & Masks"

    def draw(self, context):
        _add_node_op(self.layout, "BSubFloodFillNode", "Flood Fill")
        _add_node_op(self.layout, "BSubDistanceNode", "Distance")
        _add_node_op(self.layout, "BSubBevelNode", "Bevel")
        _add_node_op(self.layout, "BSubEdgeDetectNode", "Edge Detect")


class BSUB_MT_add_tone(bpy.types.Menu):
    bl_idname = "BSUB_MT_add_tone"
    bl_label = "Tone & Color"

    def draw(self, context):
        _add_node_op(self.layout, "BSubLevelsNode", "Levels")
        _add_node_op(self.layout, "BSubAutoLevelsNode", "Auto Levels")
        _add_node_op(self.layout, "BSubHistScanNode", "Histogram Scan")
        _add_node_op(self.layout, "BSubHistRangeNode", "Histogram Range")
        _add_node_op(self.layout, "BSubInvertNode", "Invert")
        _add_node_op(self.layout, "BSubPowNode", "Power")
        _add_node_op(self.layout, "BSubClampNode", "Clamp")
        _add_node_op(self.layout, "BSubBlendNode", "Blend")
        _add_node_op(self.layout, "BSubHeightBlendNode", "Height Blend")
        _add_node_op(self.layout, "BSubMixNode", "Mix")
        _add_node_op(self.layout, "BSubGradMapNode", "Gradient Map")
        _add_node_op(self.layout, "BSubHslNode", "HSL Adjust")
        _add_node_op(self.layout, "BSubExtractNode", "Channel Extract")
        _add_node_op(self.layout, "BSubRgbMergeNode", "RGB Merge")


class BSUB_MT_add_pbr(bpy.types.Menu):
    bl_idname = "BSUB_MT_add_pbr"
    bl_label = "PBR & Output"

    def draw(self, context):
        _add_node_op(self.layout, "BSubCurvatureNode", "Curvature")
        _add_node_op(self.layout, "BSubHbaoNode", "Ambient Occlusion (HBAO)")
        _add_node_op(self.layout, "BSubOutputNode", "PBR Output")


def draw_add_menu(self, context):
    space = getattr(context, "space_data", None)
    if space and getattr(space, "tree_type", "") == "BSubNodeTree":
        self.layout.menu("BSUB_MT_add_generators")
        self.layout.menu("BSUB_MT_add_filters")
        self.layout.menu("BSUB_MT_add_analysis")
        self.layout.menu("BSUB_MT_add_tone")
        self.layout.menu("BSUB_MT_add_pbr")


OP_TO_NODE_CLASS = {
    "const_gray": "BSubConstGrayNode",
    "const_color": "BSubConstColorNode",
    "tile_grid": "BSubTileGridNode",
    "tile_sampler": "BSubTileSamplerNode",
    "splatter": "BSubSplatterNode",
    "shape": "BSubShapeNode",
    "gradient": "BSubGradientNode",
    "fbm": "BSubFbmNode",
    "voronoi": "BSubVoronoiNode",
    "grunge": "BSubGrungeNode",
    "blur": "BSubBlurNode",
    "slope_blur": "BSubSlopeBlurNode",
    "warp": "BSubWarpNode",
    "dir_warp": "BSubDirWarpNode",
    "vector_warp": "BSubVectorWarpNode",
    "flood_fill": "BSubFloodFillNode",
    "distance": "BSubDistanceNode",
    "bevel": "BSubBevelNode",
    "edge_detect": "BSubEdgeDetectNode",
    "transform": "BSubTransformNode",
    "quantize": "BSubQuantizeNode",
    "levels": "BSubLevelsNode",
    "auto_levels": "BSubAutoLevelsNode",
    "hist_scan": "BSubHistScanNode",
    "hist_range": "BSubHistRangeNode",
    "invert": "BSubInvertNode",
    "pow": "BSubPowNode",
    "clamp": "BSubClampNode",
    "blend": "BSubBlendNode",
    "height_blend": "BSubHeightBlendNode",
    "mix": "BSubMixNode",
    "grad_map": "BSubGradMapNode",
    "hsl": "BSubHslNode",
    "extract": "BSubExtractNode",
    "rgb_merge": "BSubRgbMergeNode",
    "curvature": "BSubCurvatureNode",
    "hbao": "BSubHbaoNode",
}

CLASSES = (
    BSubGradStop,
    BSUB_OT_grad_add_stop,
    BSUB_OT_grad_remove_stop,
    BSubTileGridNode,
    BSubTileSamplerNode,
    BSubSplatterNode,
    BSubShapeNode,
    BSubGradientNode,
    BSubFbmNode,
    BSubVoronoiNode,
    BSubGrungeNode,
    BSubConstGrayNode,
    BSubConstColorNode,
    BSubBlurNode,
    BSubSlopeBlurNode,
    BSubWarpNode,
    BSubDirWarpNode,
    BSubVectorWarpNode,
    BSubFloodFillNode,
    BSubDistanceNode,
    BSubBevelNode,
    BSubEdgeDetectNode,
    BSubTransformNode,
    BSubQuantizeNode,
    BSubLevelsNode,
    BSubAutoLevelsNode,
    BSubHistScanNode,
    BSubHistRangeNode,
    BSubInvertNode,
    BSubPowNode,
    BSubClampNode,
    BSubBlendNode,
    BSubHeightBlendNode,
    BSubMixNode,
    BSubGradMapNode,
    BSubHslNode,
    BSubExtractNode,
    BSubRgbMergeNode,
    BSubCurvatureNode,
    BSubHbaoNode,
    BSubOutputNode,
    BSUB_MT_add_generators,
    BSUB_MT_add_filters,
    BSUB_MT_add_analysis,
    BSUB_MT_add_tone,
    BSUB_MT_add_pbr,
)
