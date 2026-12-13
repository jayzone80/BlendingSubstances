"""Bi-directional .bsub DSL <-> Blender BSubNodeTree sync and topological auto-layout."""

from __future__ import annotations

import re
from collections import defaultdict, deque

import bpy

from .bridge import get_session
from .material_link import ensure_linked_material
from .nodes import OP_TO_NODE_CLASS
from .nodetree import record_link_signature, set_sync_locked
from .preview import _tag_redraw_areas, mark_hot_reload_synced, sync_2d_preview


def _linear_to_srgb_u8(x: float) -> int:
    c = max(0.0, min(1.0, float(x)))
    s = c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return max(0, min(255, int(round(s * 255.0))))


def _linear_rgb_to_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        _linear_to_srgb_u8(rgb[0]),
        _linear_to_srgb_u8(rgb[1]),
        _linear_to_srgb_u8(rgb[2]),
    )


def _fmt(v: float) -> str:
    s = f"{round(float(v), 4):.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _sanitize_ident(name: str, used: set[str], fallback: str = "n") -> str:
    base = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip())
    if not base or base[0].isdigit():
        base = f"{fallback}_{base}" if base else fallback
    cand = base
    i = 2
    while cand in used:
        cand = f"{base}_{i}"
        i += 1
    used.add(cand)
    return cand


def _ensure_dsl_text(tree: bpy.types.NodeTree) -> bpy.types.Text:
    txt = tree.dsl_text
    if txt is None:
        tname = f"{tree.material_name or tree.name}.bsub"
        txt = bpy.data.texts.get(tname) or bpy.data.texts.new(tname)
        tree.dsl_text = txt
    return txt


# ---------- NodeTree -> DSL ----------


def serialize_tree_to_dsl(tree: bpy.types.NodeTree, include_layout: bool = True) -> str:
    """Topologically sort `tree` and emit canonical `.bsub` DSL (with optional `layout` block)."""
    out_node = next((n for n in tree.nodes if n.bl_idname == "BSubOutputNode"), None)
    op_nodes = [n for n in tree.nodes if getattr(n, "bsub_op", "") not in ("", "out")]

    # Assign stable unique variable names for every output socket
    used_names: set[str] = set()
    node_vars: dict[bpy.types.Node, tuple[str, str | None]] = {}
    socket_var: dict[bpy.types.NodeSocket, str] = {}

    for n in op_nodes:
        v1 = _sanitize_ident(n.var_name or n.label or n.bsub_op, used_names, n.bsub_op)
        v2 = None
        if len(n.outputs) > 1:
            v2 = _sanitize_ident(
                n.var_name2 or f"{v1}_2",
                used_names,
                f"{v1}_2",
            )
        node_vars[n] = (v1, v2)
        if n.outputs:
            socket_var[n.outputs[0]] = v1
        if len(n.outputs) > 1 and v2:
            socket_var[n.outputs[1]] = v2

    # Build dependency graph among op_nodes
    deps: dict[bpy.types.Node, set[bpy.types.Node]] = {n: set() for n in op_nodes}
    rdeps: dict[bpy.types.Node, list[bpy.types.Node]] = {n: [] for n in op_nodes}
    for n in op_nodes:
        for sock in n.inputs:
            if sock.is_linked:
                src_node = sock.links[0].from_node
                if src_node in deps and src_node != n and src_node not in deps[n]:
                    deps[n].add(src_node)
                    rdeps[src_node].append(n)

    # Kahn's topological sort (tie-broken by X then -Y for deterministic output)
    in_deg = {n: len(deps[n]) for n in op_nodes}
    ready = sorted(
        [n for n, d in in_deg.items() if d == 0],
        key=lambda n: (n.location.x, -n.location.y, node_vars[n][0]),
    )
    ordered: list[bpy.types.Node] = []
    q = deque(ready)
    while q:
        cur = q.popleft()
        ordered.append(cur)
        next_ready = []
        for nxt in rdeps[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                next_ready.append(nxt)
        if next_ready:
            next_ready.sort(key=lambda n: (n.location.x, -n.location.y, node_vars[n][0]))
            q.extend(next_ready)
    # Append any remaining nodes (e.g. if cycle) so nothing is silently lost
    for n in op_nodes:
        if n not in ordered:
            ordered.append(n)

    def valref_for_socket(sock: bpy.types.NodeSocket) -> str:
        if sock.is_linked:
            from_sock = sock.links[0].from_socket
            if from_sock in socket_var:
                return socket_var[from_sock]
        if sock.bl_idname == "BSubColorSocket":
            return _linear_rgb_to_hex(sock.default_value)
        if sock.bl_idname == "BSubAnySocket":
            if sock.literal_kind == "COLOR":
                return _linear_rgb_to_hex(sock.default_color)
            return _fmt(sock.default_scalar)
        return _fmt(getattr(sock, "default_value", 0.5))

    def buf_for_socket(sock: bpy.types.NodeSocket) -> str | None:
        if sock.is_linked:
            return socket_var.get(sock.links[0].from_socket)
        return None

    lines: list[str] = [
        (
            f"bsub {tree.material_name or 'material'} "
            f"res={int(tree.preview_res)} "
            f"tile={_fmt(tree.tile_w)},{_fmt(tree.tile_h)} "
            f"depth={_fmt(tree.depth)} "
            f"wrap={tree.wrap_mode} "
            f"normal={tree.normal_conv} "
            f"seed={int(tree.seed)}"
        ),
        "",
    ]

    for n in ordered:
        v1, v2 = node_vars[n]
        lhs = f"{v1}, {v2}" if v2 else v1
        op = n.bsub_op

        if op == "const_gray":
            rhs = f"const {_fmt(n.value)}"
        elif op == "const_color":
            rhs = f"const {_linear_rgb_to_hex(n.color_val)}"
        elif op == "tile_grid":
            rhs = (
                f"tile_grid rows={n.rows} cols={n.cols} stagger={_fmt(n.stagger)} "
                f"gap={_fmt(n.gap)} bevel={_fmt(n.bevel)} rand_h={_fmt(n.rand_h)} "
                f"tilt={_fmt(n.tilt)} seed={n.seed}"
            )
        elif op == "tile_sampler":
            pat = buf_for_socket(n.inputs["Pattern"])
            if not pat:
                continue
            rhs = (
                f"tile_sampler {pat} rows={n.rows} cols={n.cols} stagger={_fmt(n.stagger)} "
                f"scale={_fmt(n.scale)} scale_rand={_fmt(n.scale_rand)} scale_map_str={_fmt(n.scale_map_str)} "
                f"rot={_fmt(n.rot)} rot_rand={_fmt(n.rot_rand)} rot_map_str={_fmt(n.rot_map_str)} "
                f"pos_rand={_fmt(n.pos_rand)} h_rand={_fmt(n.h_rand)} mask_thresh={_fmt(n.mask_thresh)} "
                f"mode={n.mode} seed={n.seed}"
            )
            sm = buf_for_socket(n.inputs["Scale Map"])
            rm = buf_for_socket(n.inputs["Rot Map"])
            mm = buf_for_socket(n.inputs["Mask"])
            if sm:
                rhs += f" scale_map={sm}"
            if rm:
                rhs += f" rot_map={rm}"
            if mm:
                rhs += f" mask={mm}"
        elif op == "splatter":
            src = buf_for_socket(n.inputs["Stamp"])
            if not src:
                continue
            rhs = (
                f"splatter {src} count={n.count} scale={_fmt(n.scale_min)}..{_fmt(n.scale_max)} "
                f"aspect={_fmt(n.aspect)} rot={_fmt(n.rot_min)}..{_fmt(n.rot_max)} "
                f"h={_fmt(n.h_min)}..{_fmt(n.h_max)} mode={n.mode} seed={n.seed}"
            )
            m = buf_for_socket(n.inputs["Mask"])
            if m:
                rhs += f" mask={m}"
        elif op == "shape":
            rhs = (
                f"shape {n.kind} size={_fmt(n.sx)},{_fmt(n.sy)} pos={_fmt(n.cx)},{_fmt(n.cy)} "
                f"bevel={_fmt(n.bevel)} rot={_fmt(n.rot)} curve={_fmt(n.curve)} sides={n.sides}"
            )
        elif op == "gradient":
            rhs = (
                f"gradient angle={_fmt(n.angle)} freq={_fmt(n.freq)} "
                f"radial={1 if n.radial else 0} wave={1 if n.wave else 0}"
            )
        elif op == "fbm":
            rhs = (
                f"fbm scale={_fmt(n.scale_x)},{_fmt(n.scale_y)} oct={n.octaves} "
                f"lac={_fmt(n.lacunarity)} gain={_fmt(n.gain)} "
                f"ridge={1 if n.ridged else 0} seed={n.seed}"
            )
        elif op == "voronoi":
            rhs = (
                f"voronoi scale={_fmt(n.scale_x)},{_fmt(n.scale_y)} "
                f"jitter={_fmt(n.jitter)} mode={n.mode} seed={n.seed}"
            )
        elif op == "grunge":
            rhs = (
                f"grunge {n.style} scale={_fmt(n.scale)} balance={_fmt(n.balance)} "
                f"contrast={_fmt(n.contrast)} detail={_fmt(n.detail)} seed={n.seed}"
            )
        elif op == "blur":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"blur {src} rad={_fmt(n.rad)} aniso={_fmt(n.aniso)} angle={_fmt(n.angle)}"
        elif op == "slope_blur":
            src = buf_for_socket(n.inputs["In"])
            by = buf_for_socket(n.inputs["Slope"])
            if not src or not by:
                continue
            rhs = f"slope_blur {src} by={by} str={_fmt(n.strength)} samples={n.samples} mode={n.mode}"
        elif op == "warp":
            src = buf_for_socket(n.inputs["In"])
            by = buf_for_socket(n.inputs["Guide"])
            if not src or not by:
                continue
            rhs = f"warp {src} by={by} str={_fmt(n.strength)}"
        elif op == "dir_warp":
            src = buf_for_socket(n.inputs["In"])
            by = buf_for_socket(n.inputs["Guide"])
            if not src or not by:
                continue
            rhs = f"dir_warp {src} by={by} str={_fmt(n.strength)} angle={_fmt(n.angle)}"
        elif op == "vector_warp":
            src = buf_for_socket(n.inputs["In"])
            by = buf_for_socket(n.inputs["Vector"])
            if not src or not by:
                continue
            rhs = f"vector_warp {src} by={by} str={_fmt(n.strength)}"
        elif op == "flood_fill":
            src = buf_for_socket(n.inputs["Mask"])
            if not src:
                continue
            rhs = f"flood_fill {src} thresh={_fmt(n.thresh)} mode={n.mode} seed={n.seed}"
        elif op == "distance":
            src = buf_for_socket(n.inputs["Mask"])
            if not src:
                continue
            rhs = f"distance {src} thresh={_fmt(n.thresh)} max={_fmt(n.max_dist)} inside={1 if n.inside else 0}"
        elif op == "bevel":
            src = buf_for_socket(n.inputs["Mask"])
            if not src:
                continue
            rhs = f"bevel {src} dist={_fmt(n.dist)} smooth={_fmt(n.smooth)} thresh={_fmt(n.thresh)}"
        elif op == "edge_detect":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"edge_detect {src} width={_fmt(n.width)} roundness={_fmt(n.roundness)} tol={_fmt(n.tol)}"
        elif op == "transform":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = (
                f"transform {src} tile={_fmt(n.tile_x)},{_fmt(n.tile_y)} "
                f"off={_fmt(n.off_x)},{_fmt(n.off_y)} rot={_fmt(n.rot)}"
            )
            if n.wrap_override != "inherit":
                rhs += f" wrap={n.wrap_override}"
        elif op == "quantize":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"quantize {src} steps={n.steps} smooth={_fmt(n.smooth)}"
        elif op == "auto_levels":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"auto_levels {src}"
        elif op == "hist_range":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"hist_range {src} pos={_fmt(n.pos)} range={_fmt(n.range)}"
        elif op == "pow":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"pow {src} exp={_fmt(n.exp)}"
        elif op == "clamp":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"clamp {src} range={_fmt(n.lo)}..{_fmt(n.hi)}"
        elif op == "hsl":
            src = buf_for_socket(n.inputs["Color"])
            if not src:
                continue
            rhs = f"hsl {src} h={_fmt(n.h)} s={_fmt(n.s)} l={_fmt(n.l)}"
        elif op == "extract":
            src = buf_for_socket(n.inputs["Color"])
            if not src:
                continue
            rhs = f"extract {src} ch={n.ch}"
        elif op == "rgb_merge":
            r = valref_for_socket(n.inputs["R"])
            g = valref_for_socket(n.inputs["G"])
            b = valref_for_socket(n.inputs["B"])
            rhs = f"rgb_merge {r} {g} {b}"
        elif op == "levels":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = (
                f"levels {src} in={_fmt(n.in_lo)}..{_fmt(n.in_hi)} "
                f"out={_fmt(n.out_lo)}..{_fmt(n.out_hi)} gamma={_fmt(n.gamma)}"
            )
        elif op == "hist_scan":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"hist_scan {src} pos={_fmt(n.pos)} contrast={_fmt(n.contrast)}"
        elif op == "invert":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            rhs = f"invert {src}"
        elif op == "blend":
            a = valref_for_socket(n.inputs["A"])
            b = valref_for_socket(n.inputs["B"])
            m = buf_for_socket(n.inputs["Mask"])
            rhs = f"blend {a} {b} mode={n.mode} str={_fmt(n.strength)}"
            if m:
                rhs += f" mask={m}"
        elif op == "height_blend":
            bot = buf_for_socket(n.inputs["Bottom"])
            top = buf_for_socket(n.inputs["Top"])
            if not bot or not top:
                continue
            rhs = f"height_blend {bot} {top} offset={_fmt(n.offset)} contrast={_fmt(n.contrast)}"
        elif op == "mix":
            a = valref_for_socket(n.inputs["A"])
            b = valref_for_socket(n.inputs["B"])
            by = buf_for_socket(n.inputs["By"])
            if not by:
                continue
            rhs = f"mix {a} {b} by={by}"
        elif op == "grad_map":
            src = buf_for_socket(n.inputs["In"])
            if not src:
                continue
            stops = " ".join(f"{_linear_rgb_to_hex(st.color)}@{_fmt(st.pos)}" for st in n.stops)
            if not stops:
                stops = "#000000@0 #ffffff@1"
            rhs = f"grad_map {src} {stops}"
        elif op == "curvature":
            src = buf_for_socket(n.inputs["Height"])
            if not src:
                continue
            rhs = f"curvature {src} rad={_fmt(n.rad)} str={_fmt(n.strength)}"
        elif op == "hbao":
            src = buf_for_socket(n.inputs["Height"])
            if not src:
                continue
            rhs = f"hbao {src} rad={_fmt(n.rad)} str={_fmt(n.strength)} dirs={n.dirs}"
        else:
            continue

        lines.append(f"{lhs} = {rhs}")

    lines.append("")
    if out_node is not None:
        parts = []
        for key, sock_name in (
            ("albedo", "Albedo"),
            ("height", "Height"),
            ("rough", "Roughness"),
            ("metal", "Metallic"),
            ("ao", "AO"),
        ):
            sock = out_node.inputs.get(sock_name)
            if sock is not None:
                parts.append(f"{key}={valref_for_socket(sock)}")
        lines.append("out " + " ".join(parts))
    else:
        lines.append("out")

    if include_layout:
        lines.append("")
        lines.append("layout {")
        for n in ordered:
            v1 = node_vars[n][0]
            lines.append(f"  {v1} {int(round(n.location.x))}, {int(round(n.location.y))}")
        if out_node is not None:
            lines.append(
                f"  out {int(round(out_node.location.x))}, {int(round(out_node.location.y))}"
            )
        lines.append("}")

    return "\n".join(lines) + "\n"


# ---------- DSL -> NodeTree (with topological auto-layout) ----------


def _compute_auto_layout(stmts: list[dict], out_spec: dict) -> dict[str, tuple[float, float]]:
    """Assign clean left-to-right layered DAG coordinates for unpositioned nodes."""
    # Map each produced buffer name -> primary statement dst
    buf_owner: dict[str, str] = {}
    for st in stmts:
        buf_owner[st["dst"]] = st["dst"]
        if st.get("dst2"):
            buf_owner[st["dst2"]] = st["dst"]

    def input_bufs(st: dict) -> list[str]:
        p = st["params"]
        refs: list[str] = []
        for k in ("src", "by", "bot", "top", "mask", "pattern", "scale_map", "rot_map", "mask_map"):
            v = p.get(k)
            if isinstance(v, str) and v in buf_owner:
                refs.append(buf_owner[v])
        for k in ("a", "b", "r", "g"):
            v = p.get(k)
            if isinstance(v, dict) and v.get("kind") == "buf" and v["value"] in buf_owner:
                refs.append(buf_owner[v["value"]])
        return refs

    layer: dict[str, int] = {}
    for st in stmts:
        deps = input_bufs(st)
        layer[st["dst"]] = 0 if not deps else max(layer.get(d, 0) for d in deps) + 1

    max_layer = max(layer.values(), default=0)
    layer["out"] = max_layer + 1

    columns: dict[int, list[str]] = defaultdict(list)
    for st in stmts:
        columns[layer[st["dst"]]].append(st["dst"])
    columns[layer["out"]].append("out")

    x_step = 290.0
    y_step = 380.0
    coords: dict[str, tuple[float, float]] = {}
    for col_idx, names in columns.items():
        y_center = (len(names) - 1) * 0.5 * y_step
        for row_idx, name in enumerate(names):
            coords[name] = (col_idx * x_step, y_center - row_idx * y_step)
    return coords


def _apply_valref_to_socket(
    tree: bpy.types.NodeTree,
    sock: bpy.types.NodeSocket,
    vr: dict | None,
    out_sockets: dict[str, bpy.types.NodeSocket],
) -> None:
    if vr is None:
        return
    kind = vr["kind"]
    if kind == "buf":
        src_sock = out_sockets.get(vr["value"])
        if src_sock is not None:
            tree.links.new(src_sock, sock)
    elif kind == "scalar":
        val = float(vr["value"])
        if sock.bl_idname == "BSubAnySocket":
            sock.literal_kind = "SCALAR"
            sock.default_scalar = val
        elif sock.bl_idname == "BSubGraySocket":
            sock.default_value = val
    elif kind == "color":
        lin = tuple(float(c) for c in vr["linear"])
        if sock.bl_idname == "BSubAnySocket":
            sock.literal_kind = "COLOR"
            sock.default_color = lin
        elif sock.bl_idname == "BSubColorSocket":
            sock.default_value = lin


def apply_dsl_to_tree(
    tree: bpy.types.NodeTree,
    dsl: str,
    res_override: int = 0,
    preserve_existing_layout: bool = False,
):
    """Parse `.bsub` DSL via Rust engine, rebuild `tree` as a pure view, compile, and sync material."""
    # Ensure Blender never purges this custom NodeTree on .blend save!
    tree.use_fake_user = True
    engine = get_session(tree.name)
    ast = engine.parse_dsl_ast(dsl)

    # Snapshot existing node positions & active/preview choices so LLM hot-reloads don't scramble the canvas
    existing_coords: dict[str, tuple[float, float]] = {}
    prev_active_name = tree.nodes.active.name if tree.nodes.active else ""
    if preserve_existing_layout:
        for n in tree.nodes:
            existing_coords[n.name] = (float(n.location.x), float(n.location.y))

    set_sync_locked(True)
    try:
        mat_name = ast["name"]
        tree.material_name = mat_name
        # Mirror graph name to the imported material name when using a fresh/default tree
        if tree.name.startswith("BlendingSubstances") or not existing_coords:
            tree.name = mat_name
        res_str = str(ast["res"])
        if res_str in ("128", "256", "512", "1024", "2048"):
            tree.preview_res = res_str
        tree.tile_w = float(ast["tile"][0])
        tree.tile_h = float(ast["tile"][1])
        tree.depth = float(ast["depth"])
        if ast["wrap"] in ("xy", "x", "y", "none"):
            tree.wrap_mode = ast["wrap"]
        if ast["normal"] in ("gl", "dx"):
            tree.normal_conv = ast["normal"]
        tree.seed = int(ast["seed"])

        tree.nodes.clear()

        explicit_layout = {e["node"]: (float(e["x"]), float(e["y"])) for e in ast.get("layout", [])}
        if preserve_existing_layout:
            # Explicit layout in file wins; otherwise keep previous user-arranged coordinates
            merged_layout = dict(existing_coords)
            merged_layout.update(explicit_layout)
            explicit_layout = merged_layout
        auto_layout = _compute_auto_layout(ast["stmts"], ast["output"])

        out_sockets: dict[str, bpy.types.NodeSocket] = {}

        for st in ast["stmts"]:
            op = st["op"]
            p = st["params"]
            if op == "copy":
                # Alias buffer directly to source output socket
                if p["src"] in out_sockets:
                    out_sockets[st["dst"]] = out_sockets[p["src"]]
                continue

            cls_name = OP_TO_NODE_CLASS.get(op)
            if not cls_name:
                raise ValueError(f"Unsupported op '{op}' in Blender UI")

            n = tree.nodes.new(cls_name)
            n.name = st["dst"]
            n.label = st["dst"]
            n.var_name = st["dst"]
            if st.get("dst2"):
                n.var_name2 = st["dst2"]
            n.location = explicit_layout.get(st["dst"], auto_layout.get(st["dst"], (0.0, 0.0)))

            # Populate parameters & inputs
            if op == "const_gray":
                n.value = float(p["value"])
            elif op == "const_color":
                n.color_val = tuple(float(c) for c in p["linear"])
            elif op == "tile_grid":
                n.rows = int(p["rows"])
                n.cols = int(p["cols"])
                n.stagger = float(p["stagger"])
                n.gap = float(p["gap"])
                n.bevel = float(p["bevel"])
                n.rand_h = float(p["rand_h"])
                n.tilt = float(p["tilt"])
                n.seed = int(p["seed"])
            elif op == "tile_sampler":
                n.rows = int(p["rows"])
                n.cols = int(p["cols"])
                n.stagger = float(p["stagger"])
                n.scale = float(p["scale"])
                n.scale_rand = float(p["scale_rand"])
                n.scale_map_str = float(p["scale_map_str"])
                n.rot = float(p["rot"])
                n.rot_rand = float(p["rot_rand"])
                n.rot_map_str = float(p["rot_map_str"])
                n.pos_rand = float(p["pos_rand"])
                n.h_rand = float(p["h_rand"])
                n.mask_thresh = float(p["mask_thresh"])
                n.mode = p["mode"]
                n.seed = int(p["seed"])
                if p["pattern"] in out_sockets:
                    tree.links.new(out_sockets[p["pattern"]], n.inputs["Pattern"])
                if p.get("scale_map") and p["scale_map"] in out_sockets:
                    tree.links.new(out_sockets[p["scale_map"]], n.inputs["Scale Map"])
                if p.get("rot_map") and p["rot_map"] in out_sockets:
                    tree.links.new(out_sockets[p["rot_map"]], n.inputs["Rot Map"])
                if p.get("mask_map") and p["mask_map"] in out_sockets:
                    tree.links.new(out_sockets[p["mask_map"]], n.inputs["Mask"])
            elif op == "splatter":
                n.count = int(p["count"])
                n.scale_min = float(p["scale_min"])
                n.scale_max = float(p["scale_max"])
                n.aspect = float(p["aspect"])
                n.rot_min = float(p["rot_min"])
                n.rot_max = float(p["rot_max"])
                n.h_min = float(p["h_min"])
                n.h_max = float(p["h_max"])
                n.mode = p["mode"]
                n.seed = int(p["seed"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Stamp"])
                if p.get("mask") and p["mask"] in out_sockets:
                    tree.links.new(out_sockets[p["mask"]], n.inputs["Mask"])
            elif op == "shape":
                n.kind = p["kind"]
                n.sx = float(p["sx"])
                n.sy = float(p["sy"])
                n.cx = float(p["cx"])
                n.cy = float(p["cy"])
                n.bevel = float(p["bevel"])
                n.rot = float(p["rot"])
                n.curve = float(p["curve"])
                n.sides = int(p["sides"])
            elif op == "gradient":
                n.angle = float(p["angle"])
                n.freq = float(p["freq"])
                n.radial = bool(p["radial"])
                n.wave = bool(p["wave"])
            elif op == "fbm":
                n.scale_x = float(p["scale_x"])
                n.scale_y = float(p["scale_y"])
                n.octaves = int(p["octaves"])
                n.lacunarity = float(p["lacunarity"])
                n.gain = float(p["gain"])
                n.ridged = bool(p["ridged"])
                n.seed = int(p["seed"])
            elif op == "voronoi":
                n.scale_x = float(p["scale_x"])
                n.scale_y = float(p["scale_y"])
                n.jitter = float(p["jitter"])
                n.mode = p["mode"]
                n.seed = int(p["seed"])
            elif op == "grunge":
                n.style = p["style"]
                n.scale = float(p["scale"])
                n.balance = float(p["balance"])
                n.contrast = float(p["contrast"])
                n.detail = float(p["detail"])
                n.seed = int(p["seed"])
            elif op == "blur":
                n.rad = float(p["rad"])
                n.aniso = float(p["aniso"])
                n.angle = float(p["angle"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "slope_blur":
                n.strength = float(p["str"])
                n.samples = int(p["samples"])
                n.mode = p["mode"]
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
                if p["by"] in out_sockets:
                    tree.links.new(out_sockets[p["by"]], n.inputs["Slope"])
            elif op == "warp":
                n.strength = float(p["str"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
                if p["by"] in out_sockets:
                    tree.links.new(out_sockets[p["by"]], n.inputs["Guide"])
            elif op == "dir_warp":
                n.strength = float(p["str"])
                n.angle = float(p["angle"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
                if p["by"] in out_sockets:
                    tree.links.new(out_sockets[p["by"]], n.inputs["Guide"])
            elif op == "vector_warp":
                n.strength = float(p["str"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
                if p["by"] in out_sockets:
                    tree.links.new(out_sockets[p["by"]], n.inputs["Vector"])
            elif op == "flood_fill":
                n.thresh = float(p["thresh"])
                n.mode = p["mode"]
                n.seed = int(p["seed"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Mask"])
            elif op == "distance":
                n.thresh = float(p["thresh"])
                n.max_dist = float(p["max"])
                n.inside = bool(p["inside"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Mask"])
            elif op == "bevel":
                n.dist = float(p["dist"])
                n.smooth = float(p["smooth"])
                n.thresh = float(p["thresh"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Mask"])
            elif op == "edge_detect":
                n.width = float(p["width"])
                n.roundness = float(p["roundness"])
                n.tol = float(p["tol"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "transform":
                n.tile_x = float(p["tile_x"])
                n.tile_y = float(p["tile_y"])
                n.off_x = float(p["off_x"])
                n.off_y = float(p["off_y"])
                n.rot = float(p["rot"])
                n.wrap_override = p.get("wrap", "inherit")
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "quantize":
                n.steps = int(p["steps"])
                n.smooth = float(p["smooth"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "auto_levels":
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "hist_range":
                n.pos = float(p["pos"])
                n.range = float(p["range"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "pow":
                n.exp = float(p["exp"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "clamp":
                n.lo = float(p["lo"])
                n.hi = float(p["hi"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "hsl":
                n.h = float(p["h"])
                n.s = float(p["s"])
                n.l = float(p["l"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Color"])
            elif op == "extract":
                n.ch = p["ch"]
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Color"])
            elif op == "rgb_merge":
                _apply_valref_to_socket(tree, n.inputs["R"], p["r"], out_sockets)
                _apply_valref_to_socket(tree, n.inputs["G"], p["g"], out_sockets)
                _apply_valref_to_socket(tree, n.inputs["B"], p["b"], out_sockets)
            elif op == "levels":
                n.in_lo = float(p["in_lo"])
                n.in_hi = float(p["in_hi"])
                n.out_lo = float(p["out_lo"])
                n.out_hi = float(p["out_hi"])
                n.gamma = float(p["gamma"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "hist_scan":
                n.pos = float(p["pos"])
                n.contrast = float(p["contrast"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "invert":
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "blend":
                n.mode = p["mode"]
                n.strength = float(p["str"])
                _apply_valref_to_socket(tree, n.inputs["A"], p["a"], out_sockets)
                _apply_valref_to_socket(tree, n.inputs["B"], p["b"], out_sockets)
                if p.get("mask") and p["mask"] in out_sockets:
                    tree.links.new(out_sockets[p["mask"]], n.inputs["Mask"])
            elif op == "height_blend":
                n.offset = float(p["offset"])
                n.contrast = float(p["contrast"])
                if p["bot"] in out_sockets:
                    tree.links.new(out_sockets[p["bot"]], n.inputs["Bottom"])
                if p["top"] in out_sockets:
                    tree.links.new(out_sockets[p["top"]], n.inputs["Top"])
            elif op == "mix":
                _apply_valref_to_socket(tree, n.inputs["A"], p["a"], out_sockets)
                _apply_valref_to_socket(tree, n.inputs["B"], p["b"], out_sockets)
                if p["by"] in out_sockets:
                    tree.links.new(out_sockets[p["by"]], n.inputs["By"])
            elif op == "grad_map":
                n.stops.clear()
                for st_def in p["stops"]:
                    item = n.stops.add()
                    item.pos = float(st_def["pos"])
                    item.color = tuple(float(c) for c in st_def["linear"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["In"])
            elif op == "curvature":
                n.rad = float(p["rad"])
                n.strength = float(p["str"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Height"])
            elif op == "hbao":
                n.rad = float(p["rad"])
                n.strength = float(p["str"])
                n.dirs = int(p["dirs"])
                if p["src"] in out_sockets:
                    tree.links.new(out_sockets[p["src"]], n.inputs["Height"])

            if n.outputs:
                out_sockets[st["dst"]] = n.outputs[0]
            if st.get("dst2") and len(n.outputs) > 1:
                out_sockets[st["dst2"]] = n.outputs[1]

        # Output node
        out_n = tree.nodes.new("BSubOutputNode")
        out_n.name = "out"
        out_n.label = "PBR Output"
        out_n.location = explicit_layout.get("out", auto_layout.get("out", (1200.0, 0.0)))
        out_spec = ast["output"]
        _apply_valref_to_socket(tree, out_n.inputs["Albedo"], out_spec.get("albedo"), out_sockets)
        _apply_valref_to_socket(tree, out_n.inputs["Height"], out_spec.get("height"), out_sockets)
        _apply_valref_to_socket(tree, out_n.inputs["Roughness"], out_spec.get("rough"), out_sockets)
        _apply_valref_to_socket(tree, out_n.inputs["Metallic"], out_spec.get("metal"), out_sockets)
        _apply_valref_to_socket(tree, out_n.inputs["AO"], out_spec.get("ao"), out_sockets)
        prev_active = tree.nodes.get(prev_active_name) if prev_active_name else None
        tree.nodes.active = prev_active or out_n

        # Store DSL in linked Text datablock
        txt = _ensure_dsl_text(tree)
        txt.clear()
        txt.write(dsl)
        record_link_signature(tree)
        mark_hot_reload_synced(tree.name, getattr(tree, "dsl_filepath", ""), dsl)
    finally:
        set_sync_locked(False)

    # Evaluate and sync material + live previews
    eval_res = res_override or int(tree.preview_res)
    stats = engine.eval_dsl(dsl, res_override=eval_res)
    mat = ensure_linked_material(tree, stats, engine)
    sync_2d_preview(tree, force=True)
    _tag_redraw_areas(("NODE_EDITOR", "IMAGE_EDITOR"))
    tree.last_error = ""
    tree.last_status = (
        f"{stats.width}px | {stats.evaluated_nodes}/{stats.total_nodes} eval "
        f"({stats.elapsed_ms:.1f} ms)"
    )
    return stats, mat


def sync_from_tree_and_eval(
    tree: bpy.types.NodeTree,
    res_override: int = 0,
    force_material_upload: bool = False,
):
    """Serialize `tree` -> `.bsub` Text datablock -> Rust eval -> live Principled BSDF."""
    try:
        tree.use_fake_user = True
        dsl = serialize_tree_to_dsl(tree, include_layout=True)
        txt = _ensure_dsl_text(tree)
        if txt.as_string() != dsl:
            txt.clear()
            txt.write(dsl)
        record_link_signature(tree)
        mark_hot_reload_synced(tree.name, getattr(tree, "dsl_filepath", ""), dsl)

        engine = get_session(tree.name)
        eval_res = res_override or int(tree.preview_res)
        stats = engine.eval_dsl(dsl, res_override=eval_res)
        ensure_linked_material(tree, stats, engine, force_upload=force_material_upload)
        sync_2d_preview(tree, force=False)
        _tag_redraw_areas(("NODE_EDITOR", "IMAGE_EDITOR", "VIEW_3D"))
        tree.last_error = ""
        tree.last_status = (
            f"{stats.width}px | {stats.evaluated_nodes}/{stats.total_nodes} eval "
            f"({stats.elapsed_ms:.1f} ms)"
        )
        return stats
    except Exception as exc:
        tree.last_error = str(exc)
        tree.last_status = "Error (see panel)"
        return None
