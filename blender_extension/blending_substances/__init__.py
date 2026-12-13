"""BlendingSubstances — DSL-driven procedural PBR material editor for Blender 4.2+/5.x."""

from __future__ import annotations

import bpy

from . import bridge, material_link, nodes, nodetree, operators, preview

_ALL_CLASSES = (
    *nodetree.CLASSES,
    *nodes.CLASSES,
    *operators.CLASSES,
)


def register():
    for cls in _ALL_CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.NODE_MT_add.append(nodes.draw_add_menu)
    bpy.types.NODE_HT_header.append(operators.draw_editor_header)
    preview.register_preview_handlers()


def unregister():
    preview.unregister_preview_handlers()
    material_link.clear_material_upload_cache()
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
