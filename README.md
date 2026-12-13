# BlendingSubstances

A **DSL-driven, Merkle-cached procedural PBR texture engine** in zero-dependency Rust paired with a **Blender 4.2+ / 5.x custom Node Editor extension**.

The `.bsub` text DSL is the single source of truth — the Blender node graph is a pure visual view over it (with an optional `layout { ... }` block so AI agents / Blender MCP never have to compute node coordinates).

## Quick Start (Blender 5.x Live Extension Folder)

### 1. Build the Rust Engine
```sh
cargo build --release
```
This builds `target/release/libbsub_engine.so` (which the Blender extension loads automatically via `ctypes`) and the `target/release/bsub` CLI.

### 2. Point Blender directly at this repo (live updates!)
1. In Blender: **Edit → Preferences → Get Extensions**.
2. Click the **Repositories** dropdown (top-right) → **+ → Add Local Repository**.
3. Set **Name** to `BlendingSubstances Dev` and check **Custom Directory**, pointing it to:
   ```text
   <path-to-repo>/blender_extension
   ```
4. Enable **BlendingSubstances** in the Extensions list.

Whenever Python files change here, press **F3 → Reload Scripts** in Blender to pick up changes immediately. Whenever Rust code changes, run `cargo build --release` and restart Blender.

### 3. Workflow & Previews
1. Switch any Editor area to **BlendingSubstances** and open the N-panel (**BlendingSubstances** tab).
2. Click **New Graph** (to start from scratch with `Shift+A`) or **Import .bsub** (e.g. `examples/stylized_brick_wall.bsub`).
3. **Live GPU Node Thumbnails** render directly above every node in the graph (toggle `All Nodes` / `Selected & Pinned` / `Off` in the Node Editor top bar).
4. **2D View (`BSub_Preview`) & Pinning:**
   * Open an Image Editor pane showing `BSub_Preview` for a full-resolution 2D view — clicking any node automatically displays it there (with a **2x2** tile toggle in the top bar for seam inspection).
   * **Why Pin?** When a graph gets large and you're zoomed way into an upstream node on the left (e.g. `tile_grid` or `slope_blur`), click **Pin Active** on a downstream node (`height`, `edge_wear`, or `PBR Output`) to lock `BSub_Preview` onto that downstream result while you freely tweak upstream sliders.
5. **Material & PBR Export:**
   * Choose your target **Resolution** (`512`–`4096`) at the top of the **Material & PBR Export** box.
   * Click **Create Material** to bake/update the linked `Principled BSDF` material at that resolution, **Assign Material** to apply it to selected meshes, or **Export PBR Maps** to save BaseColor, Normal, 16-bit Height, Roughness, AO, and ORM PNGs.

## LLM & Hot-Reload Workflow

* **Hot Reload (`.bsub` file or Blender Text):** Enable **Hot Reload** in the **DSL Source** box (on by default). Whenever an LLM or external editor edits the linked `.bsub` file on disk (or you edit the Blender Text datablock), BlendingSubstances automatically reloads the graph, updates previews & the 3D material, and preserves your existing node layout for untouched nodes.
* **Blender MCP 1-Line Entry Point:**
  ```python
  import bpy

  bpy.ops.bsub.apply_dsl(
      filepath="<path-to-repo>/examples/stylized_brick_wall.bsub",
      assign_to_selected=True,
  )
  # Or pass inline DSL text directly:
  # bpy.ops.bsub.apply_dsl(dsl="bsub my_mat res=512\n...", assign_to_selected=True)
  ```

## Node Library (36 Nodes)

| Category | Nodes |
| :--- | :--- |
| **Generators** | `tile_grid`, `tile_sampler`, `splatter`, `shape` (`disc\|box\|paraboloid\|cone\|pyramid\|polygon\|blade`), `gradient`, `fbm`, `voronoi`, `const_gray`, `const_color` |
| **Filters & Warps** | `blur` (isotropic + anisotropic), `slope_blur`, `warp`, `dir_warp`, `vector_warp`, `transform`, `quantize` |
| **Analysis & Masks** | `flood_fill` (`id\|grad_x\|grad_y\|rand_grad\|size`), `distance` (exact periodic EDT), `bevel`, `edge_detect` |
| **Tone & Color** | `levels`, `auto_levels`, `hist_scan`, `hist_range`, `invert`, `pow`, `clamp`, `blend` (`copy\|add\|sub\|mul\|screen\|max\|min\|overlay\|soft_light`), `height_blend`, `mix`, `grad_map`, `hsl`, `extract`, `rgb_merge` |
| **PBR & Output** | `curvature`, `hbao`, `out` (Scharr Normal + live `Principled BSDF` + 1K–4K PNG export) |

## CLI & Tests
```sh
cargo test --workspace
./target/release/bsub examples/stylized_brick_wall.bsub --res 512 --bench -o out/
```
