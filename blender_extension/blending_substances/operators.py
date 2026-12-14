"""Operators, MCP entry points, and sidebar panel for BlendingSubstances."""

from __future__ import annotations

from pathlib import Path

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .bridge import get_session
from .dsl_sync import apply_dsl_to_tree, serialize_tree_to_dsl, sync_from_tree_and_eval
from .material_link import material_needs_hydration
from .preview import (
    _tag_redraw_areas,
    get_preview_target_node,
    mark_hot_reload_synced,
    sync_2d_preview,
)


def _get_or_create_tree(context, tree_name: str = "") -> bpy.types.NodeTree:
    space = getattr(context, "space_data", None)
    if not tree_name and space and getattr(space, "tree_type", "") == "BSubNodeTree":
        if space.node_tree is not None:
            return space.node_tree
    name = tree_name or "BlendingSubstances"
    tree = bpy.data.node_groups.get(name)
    if tree is None or tree.bl_idname != "BSubNodeTree":
        tree = bpy.data.node_groups.new(name=name, type="BSubNodeTree")
    if space and getattr(space, "tree_type", "") == "BSubNodeTree":
        space.node_tree = tree
    return tree


class BSUB_OT_apply_dsl(bpy.types.Operator):
    """Parse .bsub DSL, rebuild node graph (auto-laid out if needed), compile, and sync Principled BSDF.
    Designed as the 1-call entry point for both UI and Blender MCP."""

    bl_idname = "bsub.apply_dsl"
    bl_label = "Apply .bsub DSL"
    bl_options = {"REGISTER", "UNDO"}

    dsl: StringProperty(name="DSL", description=".bsub DSL source code", default="")
    filepath: StringProperty(name="Filepath", description="Optional path to a .bsub file", default="")
    tree_name: StringProperty(name="Node Tree", default="")
    res: IntProperty(name="Resolution Override", default=0, min=0, max=4096)
    assign_to_selected: BoolProperty(name="Assign to Selected", default=False)

    def execute(self, context):
        src = self.dsl
        if not src and self.filepath:
            p = Path(bpy.path.abspath(self.filepath))
            if not p.is_file():
                self.report({"ERROR"}, f"DSL file not found: {p}")
                return {"CANCELLED"}
            src = p.read_text(encoding="utf-8")
        if not src.strip():
            self.report({"ERROR"}, "Empty DSL input")
            return {"CANCELLED"}

        tree = _get_or_create_tree(context, self.tree_name)
        if self.filepath:
            tree.dsl_filepath = str(Path(bpy.path.abspath(self.filepath)))
        try:
            stats, mat = apply_dsl_to_tree(tree, src, res_override=self.res)
        except Exception as exc:
            tree.last_error = str(exc)
            self.report({"ERROR"}, f"DSL error: {exc}")
            return {"CANCELLED"}

        if self.assign_to_selected and mat is not None:
            for obj in context.selected_objects:
                if obj.type == "MESH":
                    if obj.data.materials:
                        obj.data.materials[0] = mat
                    else:
                        obj.data.materials.append(mat)

        self.report(
            {"INFO"},
            f"Compiled {tree.material_name} ({stats.width}px) in {stats.elapsed_ms:.1f} ms "
            f"[{stats.evaluated_nodes}/{stats.total_nodes} eval]",
        )
        return {"FINISHED"}


class BSUB_OT_compile(bpy.types.Operator):
    bl_idname = "bsub.compile"
    bl_label = "Compile Graph"

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            self.report({"ERROR"}, "Open a BlendingSubstances node tree first")
            return {"CANCELLED"}
        stats = sync_from_tree_and_eval(tree)
        if stats is None:
            self.report({"ERROR"}, tree.last_error or "Compile failed")
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Compiled {stats.width}px in {stats.elapsed_ms:.1f} ms "
            f"({stats.evaluated_nodes}/{stats.total_nodes} eval)",
        )
        return {"FINISHED"}


class BSUB_OT_pull_from_text(bpy.types.Operator):
    bl_idname = "bsub.pull_from_text"
    bl_label = "Pull From DSL Text"
    bl_description = "Parse linked Text datablock and rebuild the node graph + material"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        if tree.dsl_text is None:
            self.report({"ERROR"}, "No DSL Text datablock linked")
            return {"CANCELLED"}
        try:
            stats, _ = apply_dsl_to_tree(tree, tree.dsl_text.as_string())
            self.report({"INFO"}, f"Synced from {tree.dsl_text.name} ({stats.elapsed_ms:.1f} ms)")
            return {"FINISHED"}
        except Exception as exc:
            tree.last_error = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class BSUB_OT_push_to_text(bpy.types.Operator):
    bl_idname = "bsub.push_to_text"
    bl_label = "Push Graph To Text"
    bl_description = "Serialize current nodes + positions to the linked .bsub Text datablock"

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        dsl = serialize_tree_to_dsl(tree, include_layout=True)
        txt = tree.dsl_text
        if txt is None:
            tname = f"{tree.material_name or tree.name}.bsub"
            txt = bpy.data.texts.get(tname) or bpy.data.texts.new(tname)
            tree.dsl_text = txt
        txt.clear()
        txt.write(dsl)
        self.report({"INFO"}, f"Updated text datablock '{txt.name}'")
        return {"FINISHED"}


class BSUB_OT_toggle_pin(bpy.types.Operator):
    """Pin/unpin a downstream node to the 2D View (BSub_Preview) so you can tweak upstream nodes."""

    bl_idname = "bsub.toggle_pin"
    bl_label = "Pin Node to 2D View"

    node_name: StringProperty(default="")

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        target_name = self.node_name
        if not target_name and tree.nodes.active is not None:
            target_name = tree.nodes.active.name
        if not target_name:
            return {"CANCELLED"}

        if tree.pinned_node_name == target_name:
            tree.pinned_node_name = ""
            self.report({"INFO"}, "2D View unpinned (following selection)")
        else:
            tree.pinned_node_name = target_name
            self.report({"INFO"}, f"Pinned 2D View to '{target_name}'")
        sync_2d_preview(tree, force=True)
        _tag_redraw_areas(("NODE_EDITOR", "IMAGE_EDITOR"))
        return {"FINISHED"}


class BSUB_OT_unpin(bpy.types.Operator):
    """Unpin the 2D View so it follows the active node again."""

    bl_idname = "bsub.unpin"
    bl_label = "Unpin 2D View"

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        tree.pinned_node_name = ""
        sync_2d_preview(tree, force=True)
        _tag_redraw_areas(("NODE_EDITOR", "IMAGE_EDITOR"))
        return {"FINISHED"}


class BSUB_OT_preview_active(bpy.types.Operator):
    bl_idname = "bsub.preview_active"
    bl_label = "Refresh 2D View"
    bl_description = "Force refresh the 'BSub_Preview' image"

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        if sync_2d_preview(tree, force=True):
            self.report({"INFO"}, "Updated 'BSub_Preview' image")
        else:
            sync_from_tree_and_eval(tree)
        return {"FINISHED"}


class BSUB_OT_duplicate_variation(bpy.types.Operator):
    """Duplicate this graph as an independent material variation (new name, fresh linked material, +1 seed)."""

    bl_idname = "bsub.duplicate_variation"
    bl_label = "Duplicate Variation"
    bl_description = "Duplicate the active graph into a new independent variation with its own material and textures"
    bl_options = {"REGISTER", "UNDO"}

    bump_seed: BoolProperty(name="Increment Seed", default=True)

    def execute(self, context):
        space = getattr(context, "space_data", None)
        src_tree = getattr(space, "node_tree", None) if space else None
        if src_tree is None or src_tree.bl_idname != "BSubNodeTree":
            self.report({"ERROR"}, "Open a BlendingSubstances node tree first")
            return {"CANCELLED"}

        dsl = serialize_tree_to_dsl(src_tree, include_layout=True)
        base = src_tree.material_name or src_tree.name or "material"
        # Pick unique variation name: base_v2, base_v3, ...
        idx = 2
        while True:
            cand = f"{base}_v{idx}"
            if cand not in bpy.data.node_groups and cand not in bpy.data.materials:
                break
            idx += 1

        new_tree = bpy.data.node_groups.new(name=cand, type="BSubNodeTree")
        new_tree.preview_res = src_tree.preview_res
        new_tree.export_res = src_tree.export_res
        new_tree.thumb_mode = src_tree.thumb_mode
        new_tree.thumb_size = src_tree.thumb_size
        new_tree.dsl_filepath = ""  # Detach from original file so tweaks don't overwrite it
        new_tree.linked_material = None

        # Rewrite header name (and optionally bump seed) before applying
        lines = dsl.splitlines()
        if lines and lines[0].startswith("bsub "):
            parts = lines[0].split()
            if len(parts) >= 2:
                parts[1] = cand
            if self.bump_seed:
                new_seed = int(src_tree.seed) + idx - 1
                parts = [f"seed={new_seed}" if p.startswith("seed=") else p for p in parts]
            lines[0] = " ".join(parts)
        var_dsl = "\n".join(lines) + "\n"

        if space and getattr(space, "tree_type", "") == "BSubNodeTree":
            space.node_tree = new_tree

        try:
            stats, mat = apply_dsl_to_tree(new_tree, var_dsl)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"Created variation '{cand}' -> material '{mat.name}' ({stats.elapsed_ms:.1f} ms)",
        )
        return {"FINISHED"}


class BSUB_OT_new_graph(bpy.types.Operator):
    bl_idname = "bsub.new_graph"
    bl_label = "New Graph"
    bl_description = "Create a blank BlendingSubstances graph with a PBR Output node"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        tree = bpy.data.node_groups.new(name="BlendingSubstances", type="BSubNodeTree")
        space = getattr(context, "space_data", None)
        if space and getattr(space, "tree_type", "") == "BSubNodeTree":
            space.node_tree = tree
        out_n = tree.nodes.new("BSubOutputNode")
        out_n.name = "out"
        out_n.label = "PBR Output"
        out_n.location = (400.0, 0.0)
        tree.nodes.active = out_n
        sync_from_tree_and_eval(tree)
        self.report({"INFO"}, f"Created new graph '{tree.name}'")
        return {"FINISHED"}


class BSUB_OT_import_file(bpy.types.Operator, ImportHelper):
    bl_idname = "bsub.import_file"
    bl_label = "Import .bsub"
    filename_ext = ".bsub"
    filter_glob: StringProperty(default="*.bsub;*.txt", options={"HIDDEN"})

    def execute(self, context):
        p = Path(self.filepath)
        tree = _get_or_create_tree(context)
        tree.dsl_filepath = str(p)
        try:
            stats, _ = apply_dsl_to_tree(tree, p.read_text(encoding="utf-8"))
            self.report({"INFO"}, f"Imported {p.name} ({stats.elapsed_ms:.1f} ms)")
            return {"FINISHED"}
        except Exception as exc:
            tree.last_error = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class BSUB_OT_export_file(bpy.types.Operator, ExportHelper):
    bl_idname = "bsub.export_file"
    bl_label = "Save .bsub"
    filename_ext = ".bsub"
    filter_glob: StringProperty(default="*.bsub", options={"HIDDEN"})

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        dsl = serialize_tree_to_dsl(tree, include_layout=True)
        Path(self.filepath).write_text(dsl, encoding="utf-8")
        tree.dsl_filepath = self.filepath
        mark_hot_reload_synced(tree.name, self.filepath, dsl)
        self.report({"INFO"}, f"Saved {self.filepath}")
        return {"FINISHED"}


class BSUB_OT_export_pbr(bpy.types.Operator):
    bl_idname = "bsub.export_pbr"
    bl_label = "Export PBR Maps"
    bl_description = "Compile at Export Res and write BaseColor, Normal, Height16, Roughness, AO, and ORM PNGs"

    directory: StringProperty(subtype="DIR_PATH")
    res: IntProperty(name="Export Resolution", default=0, min=0, max=4096)

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            # Allow headless / MCP invocation using first BSubNodeTree
            tree = next(
                (ng for ng in bpy.data.node_groups if ng.bl_idname == "BSubNodeTree"),
                None,
            )
        if tree is None:
            self.report({"ERROR"}, "No BlendingSubstances node tree found")
            return {"CANCELLED"}

        out_dir = bpy.path.abspath(self.directory)
        if not out_dir:
            self.report({"ERROR"}, "No export directory specified")
            return {"CANCELLED"}

        dsl = serialize_tree_to_dsl(tree, include_layout=True)
        engine = get_session(tree.name)
        export_res = self.res or int(tree.export_res)
        prefix = tree.material_name or tree.name
        try:
            stats = engine.export_pbr(dsl, out_dir, prefix, res_override=export_res)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"Exported {prefix}_*.png ({stats.width}px) to {out_dir} in {stats.elapsed_ms:.1f} ms",
        )
        return {"FINISHED"}


class BSUB_OT_create_material(bpy.types.Operator):
    """Compile the graph at the selected Material / Export Resolution and build/update the Principled BSDF material."""

    bl_idname = "bsub.create_material"
    bl_label = "Create Material"
    bl_description = "Compile at the selected Material/Export Resolution and create or update the Blender Principled BSDF material"

    res: IntProperty(name="Resolution Override", default=0, min=0, max=4096)

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            tree = next(
                (ng for ng in bpy.data.node_groups if ng.bl_idname == "BSubNodeTree"),
                None,
            )
        if tree is None:
            self.report({"ERROR"}, "No BlendingSubstances node tree found")
            return {"CANCELLED"}

        target_res = self.res or int(tree.export_res)
        stats = sync_from_tree_and_eval(tree, res_override=target_res, force_material_upload=True)
        if stats is None:
            self.report({"ERROR"}, tree.last_error or "Material creation failed")
            return {"CANCELLED"}

        mat = tree.linked_material
        self.report(
            {"INFO"},
            f"Built material '{mat.name}' at {stats.width}x{stats.height} ({stats.elapsed_ms:.1f} ms)",
        )
        return {"FINISHED"}


class BSUB_OT_assign_material(bpy.types.Operator):
    bl_idname = "bsub.assign_material"
    bl_label = "Assign Material"
    bl_description = "Assign the material to selected mesh(es) (creating it at the selected resolution first if needed)"

    def execute(self, context):
        tree = getattr(context.space_data, "node_tree", None)
        if tree is None or tree.bl_idname != "BSubNodeTree":
            return {"CANCELLED"}
        if material_needs_hydration(tree.linked_material):
            stats = sync_from_tree_and_eval(
                tree, res_override=int(tree.export_res), force_material_upload=True
            )
            if stats is None or tree.linked_material is None:
                self.report({"ERROR"}, tree.last_error or "Could not create material")
                return {"CANCELLED"}

        mat = tree.linked_material
        count = 0
        for obj in context.selected_objects:
            if obj.type == "MESH":
                if obj.data.materials:
                    obj.data.materials[0] = mat
                else:
                    obj.data.materials.append(mat)
                count += 1
        _tag_redraw_areas(("VIEW_3D",))
        if count == 0:
            self.report({"WARNING"}, f"Material '{mat.name}' ready, but no mesh selected")
        else:
            self.report({"INFO"}, f"Assigned '{mat.name}' to {count} mesh(es)")
        return {"FINISHED"}


class BSUB_OT_save_diagnostic_grid(bpy.types.Operator):
    """Export a PNG with a 0.0-1.0 diagnostic UV coordinate grid & ruler baked over a BSub channel or any Blender Image."""

    bl_idname = "bsub.save_diagnostic_grid"
    bl_label = "Save 0-1 Grid PNG"
    bl_description = "Save a PNG with a 0..1 coordinate grid & ruler overlay for reading exact UV/trim/decal rects"

    filepath: StringProperty(name="Filepath", subtype="FILE_PATH", default="")
    image_name: StringProperty(
        name="Blender Image",
        description="Optional bpy.data.images name (if set, overlays grid on this external image instead of a BSub graph)",
        default="",
    )
    tree_name: StringProperty(name="Node Tree", default="")
    channel: StringProperty(name="Channel", default="@albedo")
    res: IntProperty(name="Resolution", default=1024, min=128, max=4096)
    steps: IntProperty(name="Grid Divisions", default=10, min=2, max=20)

    def invoke(self, context, event):
        if not self.filepath:
            space = getattr(context, "space_data", None)
            tree = getattr(space, "node_tree", None) if space else None
            base = self.image_name or (tree.material_name if tree else "diagnostic")
            self.filepath = f"//{base}_uv_grid.png"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        import array

        out_path = bpy.path.abspath(self.filepath)
        if not out_path:
            self.report({"ERROR"}, "No output filepath specified")
            return {"CANCELLED"}

        if self.image_name:
            img = bpy.data.images.get(self.image_name)
            if img is None or not img.has_data or img.size[0] == 0 or img.size[1] == 0:
                self.report({"ERROR"}, f"Image '{self.image_name}' not found or has no pixels")
                return {"CANCELLED"}
            w, h = int(img.size[0]), int(img.size[1])
            try:
                import numpy as np

                buf = np.empty(w * h * 4, dtype=np.float32)
                img.pixels.foreach_get(buf)
            except ImportError:
                buf = array.array("f", [0.0]) * (w * h * 4)
                img.pixels.foreach_get(buf)
            engine = get_session("__diag__")
            engine.overlay_uv_grid_rgba_f32(buf, w, h, major_steps=self.steps, bottom_up=True)
            engine.write_rgba_f32_png(out_path, buf, w, h, bottom_up=True)
            self.report({"INFO"}, f"Saved diagnostic 0-1 grid for image '{img.name}' -> {out_path}")
            return {"FINISHED"}

        # Otherwise render from a BSubNodeTree
        tree = bpy.data.node_groups.get(self.tree_name) if self.tree_name else None
        if tree is None:
            space = getattr(context, "space_data", None)
            if space and getattr(space, "tree_type", "") == "BSubNodeTree":
                tree = space.node_tree
        if tree is None:
            tree = next(
                (ng for ng in bpy.data.node_groups if ng.bl_idname == "BSubNodeTree"),
                None,
            )
        if tree is None:
            self.report({"ERROR"}, "No BlendingSubstances node tree or image specified")
            return {"CANCELLED"}

        engine = get_session(tree.name)
        ch = self.channel or "@albedo"
        if engine.get_channel_hash(ch) == 0:
            dsl = serialize_tree_to_dsl(tree, include_layout=True)
            engine.eval_dsl(dsl, res_override=self.res)
        rgba = engine.get_preview_rgba_f32(
            channel=ch,
            target_size=self.res,
            flip_y=True,
            encode_srgb_color=True,
            tile_2x2=False,
        )
        engine.overlay_uv_grid_rgba_f32(rgba, self.res, self.res, major_steps=self.steps, bottom_up=True)
        engine.write_rgba_f32_png(out_path, rgba, self.res, self.res, bottom_up=True)
        self.report({"INFO"}, f"Saved diagnostic 0-1 grid ({self.res}px) -> {out_path}")
        return {"FINISHED"}


class BSUB_PT_panel(bpy.types.Panel):
    bl_label = "BlendingSubstances"
    bl_idname = "BSUB_PT_panel"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "BlendingSubstances"

    @classmethod
    def poll(cls, context):
        space = getattr(context, "space_data", None)
        return space is not None and getattr(space, "tree_type", "") == "BSubNodeTree"

    def draw(self, context):
        layout = self.layout
        tree = context.space_data.node_tree

        if tree is None:
            layout.label(text="Create or load a graph:")
            layout.operator("bsub.new_graph", icon="ADD")
            layout.operator("bsub.import_file", icon="FILEBROWSER")
            return

        # Status
        box = layout.box()
        box.label(text=tree.last_status or "Ready", icon="TIME")
        if tree.last_error:
            box.label(text=tree.last_error[:90], icon="ERROR")

        # Quick actions
        row = layout.row(align=True)
        row.operator("bsub.compile", text="Compile", icon="PLAY")
        target, is_pinned = get_preview_target_node(tree)
        op = row.operator(
            "bsub.toggle_pin",
            text="Unpin" if is_pinned else "Pin 2D",
            icon="PINNED" if is_pinned else "UNPINNED",
            depress=is_pinned,
        )
        op.node_name = target.name if (is_pinned and target) else ""

        # Preview controls
        prev_box = layout.box()
        prev_box.label(text="2D & Node Previews", icon="HIDE_OFF")
        if is_pinned and target:
            row = prev_box.row(align=True)
            row.label(text=f"Pinned: {target.label or target.name}", icon="PINNED")
            row.operator("bsub.unpin", text="", icon="X")
        elif target:
            prev_box.label(text=f"Viewing: {target.label or target.name}", icon="RESTRICT_SELECT_OFF")
        prev_box.prop(tree, "thumb_mode", text="Thumbs")
        if tree.thumb_mode != "OFF":
            prev_box.prop(tree, "thumb_size")
        row = prev_box.row(align=True)
        row.prop(tree, "preview_tile_2x2", toggle=True)
        row.prop(tree, "preview_grid_overlay", text="Grid 0-1", toggle=True)
        if tree.preview_grid_overlay:
            prev_box.prop(tree, "preview_grid_steps")
        prev_box.operator("bsub.save_diagnostic_grid", text="Save 0-1 Grid PNG", icon="IMAGE_DATA")

        # Graph settings
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(tree, "material_name", text="Name")
        row.operator("bsub.duplicate_variation", text="", icon="DUPLICATE")
        col.prop(tree, "preview_res")
        col.prop(tree, "auto_compile")
        row = col.row(align=True)
        row.prop(tree, "tile_w")
        row.prop(tree, "tile_h")
        col.prop(tree, "depth")
        col.prop(tree, "wrap_mode")
        col.prop(tree, "normal_conv")
        col.prop(tree, "seed")

        # DSL sync & Hot Reload
        dsl_box = layout.box()
        row = dsl_box.row(align=True)
        row.label(text="DSL Source", icon="TEXT")
        row.prop(tree, "hot_reload_dsl", text="Hot Reload", toggle=True, icon="FILE_REFRESH")
        dsl_box.prop(tree, "dsl_filepath", text="File")
        dsl_box.prop(tree, "dsl_text", text="Text")
        row = dsl_box.row(align=True)
        row.operator("bsub.pull_from_text", text="Pull Text", icon="IMPORT")
        row.operator("bsub.push_to_text", text="Push Text", icon="EXPORT")
        row = dsl_box.row(align=True)
        row.operator("bsub.import_file", text="Open .bsub", icon="FILEBROWSER")
        row.operator("bsub.export_file", text="Save .bsub", icon="FILE_TICK")

        # Material & PBR Export (resolution at top governs both Create Material & Export PBR)
        mat_box = layout.box()
        mat_box.label(text="Material & PBR Export", icon="MATERIAL")
        mat_box.prop(tree, "export_res", text="Resolution")
        row = mat_box.row(align=True)
        row.prop(tree, "projection_mode", text="Proj")
        if tree.projection_mode == "TRIPLANAR":
            row.prop(tree, "triplanar_blend", text="Blend", slider=True)
        row = mat_box.row(align=True)
        row.prop(tree, "contact_ao", text="Contact AO", slider=True)
        if tree.contact_ao > 0.001:
            row.prop(tree, "contact_ao_dist", text="Dist")
        mat_box.prop(tree, "linked_material", text="")
        row = mat_box.row(align=True)
        row.operator("bsub.create_material", text="Create Material", icon="MATERIAL_DATA")
        row.operator("bsub.assign_material", text="Assign Material", icon="OBJECT_DATAMODE")
        mat_box.operator("bsub.export_pbr", icon="RENDER_RESULT")


def draw_editor_header(self, context):
    """Quick preview & downstream pin controls right in the Node Editor header."""
    space = getattr(context, "space_data", None)
    if space is None or getattr(space, "tree_type", "") != "BSubNodeTree":
        return
    tree = getattr(space, "node_tree", None)
    if tree is None:
        return

    layout = self.layout
    layout.separator_spacer()

    row = layout.row(align=True)
    row.prop(tree, "thumb_mode", text="")
    row.prop(tree, "preview_tile_2x2", text="2x2", toggle=True, icon="GRID")
    row.prop(tree, "preview_grid_overlay", text="0-1", toggle=True, icon="MESH_GRID")

    target, is_pinned = get_preview_target_node(tree)
    if is_pinned and target is not None:
        row.operator("bsub.unpin", text=f"Pinned: {target.label or target.name}", icon="PINNED", depress=True)
    else:
        op = row.operator("bsub.toggle_pin", text="Pin Active", icon="UNPINNED")
        op.node_name = ""


CLASSES = (
    BSUB_OT_apply_dsl,
    BSUB_OT_compile,
    BSUB_OT_pull_from_text,
    BSUB_OT_push_to_text,
    BSUB_OT_toggle_pin,
    BSUB_OT_unpin,
    BSUB_OT_preview_active,
    BSUB_OT_duplicate_variation,
    BSUB_OT_new_graph,
    BSUB_OT_import_file,
    BSUB_OT_export_file,
    BSUB_OT_export_pbr,
    BSUB_OT_create_material,
    BSUB_OT_assign_material,
    BSUB_OT_save_diagnostic_grid,
    BSUB_PT_panel,
)
