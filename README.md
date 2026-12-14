# BlendingSubstances

**Node-based procedural PBR material authoring natively inside Blender — powered by a zero-dependency, Merkle-cached Rust compiler and a human- & AI-friendly `.bsub` text DSL.**

![BlendingSubstances Stylized Dungeon Showcase — 100% Procedural .bsub Materials rendered in Blender Cycles with Adaptive Subdivision](docs/images/dungeon_showcase_hero.jpg)

> **100% procedural, zero packed image textures:** Every stone block, carved trim-sheet rune, polygonal cobble floor, hammered iron bar, antique gold Suzanne, and nailed wooden door plank in the scene above is generated live from `.bsub` node graphs. The entire showcase scene ([`examples/dungeon_showcase.blend`](examples/dungeon_showcase.blend)) is **~405 KB** and automatically compiles & hydrates all 6 PBR materials on open.

---

## UV-Free 3D Spatial Texturing (`.bsub3d`)

![BlendingSubstances UV-Free 3D Spatial Texturing — Stylized Dungeon Battle Axe](docs/images/spatial_axe_showcase.jpg)

> **Zero manual UVs, one 8-node `Principled BSDF`:** All 6 UV-less meshes (`Axe_Blade`, `Socket_Collar`, `Oak_Haft`, `Brass_Rings`, `Pommel_Cap`, `Pommel_Spikes`) in [`examples/spatial/fantasy_axe.blend`](examples/spatial/fantasy_axe.blend) (**~167 KB**) are textured from a single 9-layer [`.bsub3d`](examples/spatial/fantasy_axe.bsub3d) stack. The multi-threaded Rust spatial compiler auto-packs `BSub_AutoUV`, bakes mesh geometry (`WorldPos`, `WorldNormal`, dihedral **Curvature**, and BVH **AO**) once, and composites every layer into 4 live PBR textures (~55–80 ms live edits at `512px`, ~550 ms at `2048px`).

* **Unified Neutral Layer Stack:** Mix any combination of **Fill** (`.bsub` graphs, existing Blender materials, or quick solid PBR colors with layer-level Blend Modes: `Normal`, `Multiply`, `Screen`, `Overlay`, `Soft Light`, `Add`, `Darken`, `Lighten`), **Adjust** (HSV + Roughness/Metallic shifts), and **3D Projected Decal** layers with per-layer visibility toggles and influence sliders.
* **Mesh Scopes + Neutral 3D Volumes:** Filter layers by mesh name (or leave empty for all meshes), then shape regions spatially with reusable `BSub_Volumes` Empties (`Box`, `Sphere`, `Capsule`, `Cylinder`, `Plane`) using top-to-bottom **`+ Add` / `- Sub`** rules and per-layer inward **`Feather`** (`0.0 m` = razor-sharp). Volumes never distort texture scale and stay accurate even after `Ctrl+A → Apply Scale`.
* **Smart Surface Masks & Decoupled Projections:** Stack `edge_wear`, `cavity`, `convexity`, `slope`, `height`, 3D `noise`, seamless triplanar `grunge`, and custom `tex` masks independently of selection. Project materials via real-world-meter **Triplanar**, seamless **360° Cylindrical**, or **UV** mapping.
* **Live Workflow & Instant Export:** Dragging sliders or transforming Volume/Decal Empties triggers a smooth `0.5 s` retriggerable debounce rebuild in Rust, while **Export PBR PNGs** writes `BaseColor`, `Normal`, `Roughness`, `Metallic`, `AO`, and packed `ORM` maps directly from Rust in milliseconds. Includes a **`0–1` Diagnostic UV Grid** overlay and **Projector Guide PNG** export for exact trim-sheet & decal placement.

---

## Material Gallery (`examples/*.bsub`)

All 9 example materials below ship in [`examples/`](examples/) as compact, readable `.bsub` graphs (1–4 KB each) and render natively with Cycles Adaptive Subdivision displacement and PBR maps:

![BlendingSubstances 3x3 Procedural Material Gallery](docs/images/materials_gallery.jpg)

| Example | Highlights |
| :--- | :--- |
| [`tarnished_gold.bsub`](examples/tarnished_gold.bsub) | Antique hammered 22k gold with `grunge smudges`, `scratches`, and crevice tarnish |
| [`worn_metal_panels.bsub`](examples/worn_metal_panels.bsub) | Brushed gunmetal steel hull plates, `tile_sampler` hex bolts, micro-scratches & oily seam streaks |
| [`forged_iron.bsub`](examples/forged_iron.bsub) | Hand-hammered blackened wrought iron with rust oxidation pockets & bright scraped edges |
| [`stylized_brick_wall.bsub`](examples/stylized_brick_wall.bsub) | Chipped staggered masonry, mortar `height_blend`, curvature edge wear, `grunge dirt` & rain streaks |
| [`stylized_planks.bsub`](examples/stylized_planks.bsub) | Flowing wood grain swirled around `splatter` knots + **auto-anchored forged iron nails** that track `rows`/`cols`/`stagger` |
| [`mossy_cobblestone.bsub`](examples/mossy_cobblestone.bsub) | Voronoi cobbles, `flood_fill` random height & 3D tilt, scattered pebbles, crevice moss & `water_stains` |
| [`dungeon_stone_wall.bsub`](examples/dungeon_stone_wall.bsub) | Irregular 3/4/5-block hand-laid medieval courses, selective cracks, multi-scale rock relief & grime |
| [`dungeon_flagstones.bsub`](examples/dungeon_flagstones.bsub) | Dual-scale polygonal flagstones & wedge cobbles, rough granite pitting, dirt & glossy rain puddles |
| [`dungeon_stone_trim.bsub`](examples/dungeon_stone_trim.bsub) | Horizontally-tileable (`wrap=x`) **4-band architectural stone trim sheet** (voussoir arches, dentils, carved X-rune panels, stepped molding) |

---

## Why BlendingSubstances?

* **Text DSL as Single Source of Truth:** Every Blender `BSubNodeTree` is a lossless, 1:1 visual view over a concise `.bsub` script (with an optional `layout { ... }` block). Version-control materials in Git, diff tweaks cleanly, or co-edit live with an AI agent via hot-reload.
* **Zero-Dependency Rust Engine + Merkle Caching:** Pure multi-threaded Rust (`cdylib` loaded via `ctypes` + native `numpy.float32` buffers, zero external crates). Only downstream nodes affected by an edit re-evaluate (~3–6 ms for downstream tweaks at 512px), and per-channel Merkle hashes skip re-uploading unchanged PBR maps in Blender.
* **Tiny `.blend` Files with Auto-Hydration:** Saved `.blend` files store only the lightweight `BSubNodeTree` datablocks (not 100 MB of packed PNGs). Reopening or CLI-rendering a `.blend` automatically recompiles and hydrates every linked material via `load_post` / `render_pre`.
* **Built for Cycles & EEVEE:** Automatically wires `Base Color × AO`, `Roughness`, `Metallic`, OpenGL `Normal`, 16-bit/float `Displacement`, and an optional **3D Geometry Contact AO** (`ShaderNodeAmbientOcclusion`) slider to ground room corners and crevices.

---

## Quick Start (Blender 4.2+ / 5.x)

### 1. Build the Rust Engine
Requires a standard Rust toolchain (`cargo`):

```sh
cargo build --release
```

This builds `target/release/libbsub_engine.so` (or `.dll` / `.dylib`), which the Blender extension discovers automatically, plus the standalone `target/release/bsub` CLI.

### 2. Add the Extension in Blender (Live Dev Repository)
1. In Blender: **Edit → Preferences → Get Extensions**.
2. Click the **Repositories** dropdown (top-right) → **+ → Add Local Repository**.
3. Set **Name** to `BlendingSubstances Dev`, enable **Custom Directory**, and point it to:
   ```text
   <path-to-repo>/blender_extension
   ```
4. Enable **BlendingSubstances** in the Extensions list.

> **Live updates:** After editing Python files, press **F3 → Reload Scripts**. After rebuilding Rust (`cargo build --release`), restart Blender once to reload the shared library.

### 3. Try the Showcase Scenes
* **Procedural Materials Scene:** Open [`examples/dungeon_showcase.blend`](examples/dungeon_showcase.blend) in Blender (Cycles GPU + Adaptive Subdivision). All 6 procedural materials auto-compile on load — switch any editor to **BlendingSubstances** to inspect or live-edit the stone walls, trim sheet, flagstones, door planks, forged iron, or tarnished gold.
* **UV-Free 3D Spatial Texturing Scene:** Open [`examples/spatial/fantasy_axe.blend`](examples/spatial/fantasy_axe.blend) and press **N → BlendingSubstances** in the 3D Viewport. Toggle layers, adjust volume feathering, drag the neutral `BSub_Volumes` Empties (`blade_edge`, `grip_zone`, `rune_front`), switch resolution (`512` / `1024` / `2048`), or click **Export PBR PNGs** to save the compiled 2K texture set.

---

## Artist Workflow & UI Guide

1. **Create or Import:** Open a **BlendingSubstances** Node Editor and press **N** for the sidebar. Click **New Graph** (build from scratch with `Shift+A`) or **Import .bsub** from `examples/`.
2. **Live GPU Node Thumbnails:** Cached GPU thumbnails draw directly above every node (`All Nodes` / `Selected & Pinned` / `Off` in the Node Editor header).
3. **2D View (`BSub_Preview`) & Pinning:**
   * Open an Image Editor area and select `BSub_Preview` for a crisp 1:1 2D view (with a **2x2** tile toggle in the header to check seamless tiling). Clicking any node displays its output there immediately.
   * **Why Pin?** When a graph grows large and you zoom far left into an upstream generator (e.g., `tile_grid` or `slope_blur`), click **Pin Active** while a downstream node (`height`, `edge_wear`, or `PBR Output`) is selected. `BSub_Preview` stays locked on that downstream result while you freely tweak upstream sliders.
4. **Graph ↔ Material Naming & Variations:** Editing **Name** keeps the node tree, linked Material, and Text datablock in sync. Click the **Duplicate Variation** icon next to **Name** to clone a graph (`<name>_v2`) with a bumped seed and independent material/textures.
5. **Material, Contact AO & PBR Export:**
   * Choose your target **Resolution** (`512`–`4096`) in **Material & PBR Export**.
   * Dial **Contact AO** (`0..1` + ray distance) to blend 3D Cycles/EEVEE geometry occlusion into corners and contact creases.
   * Click **Create Material**, **Assign Material**, or **Export PBR Maps** (writes BaseColor, Normal, 16-bit Height, Roughness, Metallic, AO, and packed ORM PNGs).

---

## Using with AI Agents & Blender MCP

Because `.bsub` is a concise, self-contained text language, LLMs can author and iterate on complex multi-layer procedural PBR materials directly — **without needing to calculate node positions or manually wire dozens of Blender shader sockets.**

### Companion Agent Skill (`skills/blending-substances/`)
This repo includes a ready-to-use **Agent Skill** at [`skills/blending-substances/SKILL.md`](skills/blending-substances/SKILL.md) documenting the complete 37-node `.bsub` grammar, the `.bsub3d` UV-free spatial layering DSL, the `0–1` diagnostic grid & decal projector guide workflow, Blender MCP recipes, and PBR best practices.

* Copy or symlink `skills/blending-substances/` into your agent's skills directory (works with **Antigravity**, **Claude Code**, **Cursor**, **Codex**, **Gemini CLI**, etc.), or point your agent directly at `skills/blending-substances/SKILL.md`.

### AI Workflows
1. **Blender MCP 1-Line Apply (`.bsub` & `.bsub3d`):**
   ```python
   import bpy

   # Apply a 2D procedural PBR graph (.bsub)
   bpy.ops.bsub.apply_dsl(
       dsl="bsub gold res=1024 tile=1,1 depth=0.01\n...",
       tree_name="gold",
       res=1024,
       create_material=True,
       assign_to_selected=True,
   )

   # Apply a UV-free 3D spatial layer stack (.bsub3d) across UV-less meshes
   bpy.ops.bsub.apply_spatial_dsl(
       filepath="<path-to-repo>/examples/spatial/fantasy_axe.bsub3d",
   )
   ```
2. **Collaborative Live File Hot-Reload:** Keep **Hot Reload** toggled on in the **DSL Source** panel. Ask your AI assistant to tweak your `.bsub` file on disk (e.g., *"make the mortar tighter and add rusty iron nails"*); BlendingSubstances reloads the edit automatically, preserves your existing canvas layout, and updates the 3D viewport in milliseconds.

---

## Node Library (37 Nodes)

| Category | Nodes |
| :--- | :--- |
| **Generators** | `tile_grid`, `tile_sampler`, `splatter`, `shape` (`disc\|box\|paraboloid\|cone\|pyramid\|polygon\|blade`), `gradient`, `fbm`, `voronoi` (`f1\|f2\|f2_minus_f1\|edge\|id`), `grunge` (`smudges\|scratches\|water_stains\|streaks\|dirt`), `const_gray`, `const_color` |
| **Filters & Warps** | `blur` (isotropic + anisotropic), `slope_blur` (`min\|max\|avg`), `warp`, `dir_warp`, `vector_warp`, `transform`, `quantize` |
| **Analysis & Masks** | `flood_fill` (`id\|rand_grad\|bbox_size`), `distance` (exact periodic EDT), `bevel`, `edge_detect` |
| **Tone & Color** | `levels`, `auto_levels`, `hist_scan`, `hist_range`, `invert`, `pow`, `clamp`, `blend` (`copy\|add\|sub\|mul\|screen\|max\|min\|overlay\|soft_light`), `height_blend`, `mix`, `grad_map`, `hsl`, `extract`, `rgb_merge` |
| **PBR & Output** | `curvature`, `hbao`, `out` (Scharr Normal + live `Principled BSDF` + 1K–4K PNG export) |

---

## Standalone CLI & Tests

```sh
# Run the full Rust unit & round-trip test suite
cargo test --workspace

# Render any .bsub graph directly to PBR PNGs + seam diagnostics
./target/release/bsub examples/stylized_planks.bsub --res 1024 --bench -o out/

# Format or inspect AST JSON
./target/release/bsub --format examples/tarnished_gold.bsub
./target/release/bsub --ast-json examples/tarnished_gold.bsub
```

## License

See [LICENSE](LICENSE).
