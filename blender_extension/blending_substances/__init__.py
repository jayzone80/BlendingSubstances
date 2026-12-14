"""BlendingSubstances — DSL-driven procedural PBR material editor for Blender 4.2+/5.x."""

from __future__ import annotations

import bpy

from . import bridge, material_link, nodes, nodetree, operators, preview, spatial_bake, spatial_ops

_ALL_CLASSES = (
    *nodetree.CLASSES,
    *nodes.CLASSES,
    *operators.CLASSES,
    *spatial_ops.CLASSES,
    *spatial_bake.CLASSES,
)


def register():
    for cls in _ALL_CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bsub_spatial_ui = bpy.props.PointerProperty(type=spatial_ops.BSubSpatialUIState)
    bpy.types.NODE_MT_add.append(nodes.draw_add_menu)
    bpy.types.NODE_HT_header.append(operators.draw_editor_header)
    preview.register_preview_handlers()
    spatial_ops.register_spatial_handlers()


def unregister():
    spatial_ops.unregister_spatial_handlers()
    preview.unregister_preview_handlers()
    material_link.clear_material_upload_cache()
    if hasattr(bpy.types.Scene, "bsub_spatial_ui"):
        del bpy.types.Scene.bsub_spatial_ui
    try:
        bpy.types.NODE_HT_header.remove(operators.draw_editor_header)
    except ValueError:
        pass
    try:
        bpy.types.NODE_MT_add.remove(nodes.draw_add_menu)
    except ValueError:
        pass
    bridge.clear_sessions()
    for cls in reversed(_ALL_CLASSES):
        bpy.utils.unregister_class(cls)
