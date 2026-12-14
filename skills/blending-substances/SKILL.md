---
name: blending-substances
description: Author, edit, and apply procedural PBR materials in Blender using the BlendingSubstances extension and its .bsub DSL via Blender MCP or local .bsub hot-reload. Use whenever creating or tweaking procedural textures, tileable PBR materials, trim sheets, grunge roughness breakup, or displaced Cycles/EEVEE materials in Blender with BlendingSubstances installed.
---

# BlendingSubstances — Procedural PBR Material Authoring (.bsub DSL + Blender MCP)

**BlendingSubstances** pairs a zero-dependency, Merkle-cached Rust procedural texture compiler with a custom Blender Node Editor (`BSubNodeTree`). Every node graph is a pure 1:1 representation of a concise text **`.bsub` DSL** — which means you can write or edit materials directly as text and apply them live into Blender via MCP or file hot-reload.

---

## 1. Applying a `.bsub` Material in Blender (via Blender MCP)

When connected to Blender via MCP (`execute_blender_code`), use the built-in `bpy.ops.bsub.apply_dsl` operator to compile a `.bsub` string, build/update the `BSubNodeTree`, upload PBR textures to a Principled BSDF material, and optionally assign it to selected meshes:

```python
import bpy

dsl = """
bsub antique_gold res=1024 tile=1,1 depth=0.012 wrap=xy normal=gl seed=42

hammer = voronoi scale=12,12 jitter=0.85 mode=f1 seed=42
dents  = levels hammer in=0.05..0.85 out=0.25..0.78 gamma=0.85
smudge = grunge smudges scale=3 balance=0.5 contrast=0.5 detail=0.6 seed=11
scr    = grunge scratches scale=6 balance=0.45 contrast=0.65 detail=0.35 seed=22
height = blend dents scr mode=sub str=0.08
ao     = hbao height rad=0.05 str=1.15 dirs=8

gold   = grad_map smudge #9c7227@0 #c99c3c@0.45 #e8c35f@0.8 #f6da84@1
albedo = blend gold #fae59e mode=copy str=0.45 mask=scr
r_base = levels smudge in=0.1..0.9 out=0.16..0.38 gamma=1
rough  = blend r_base 0.11 mode=copy str=0.65 mask=scr
metal  = mix 0.94 1.0 by=scr

out albedo=albedo height=height rough=rough metal=metal ao=ao
"""

# Compile, create/update BSubNodeTree + Principled BSDF material, and assign to active/selected meshes
bpy.ops.bsub.apply_dsl(
    dsl=dsl,
    tree_name="antique_gold",
    res=1024,                  # 0 = use header res; or override 512 / 1024 / 2048
    create_material=True,
    assign_to_selected=True,
)
```

### Direct Python API (when editing a specific object or tweaking Cycles displacement & Contact AO)

```python
import sys, bpy

dsl_sync = next(m for k, m in sys.modules.items() if k.endswith("blending_substances.dsl_sync"))
tree = bpy.data.node_groups.get("antique_gold") or bpy.data.node_groups.new("antique_gold", "BSubNodeTree")
tree.preview_res = "1024"
tree.export_res = "2048"
tree.contact_ao = 0.65        # Optional 3D Cycles/EEVEE Geometry Contact AO (0..1)
tree.contact_ao_dist = 0.45   # Ray distance in meters for corner/crevice contact shadows

stats, mat = dsl_sync.apply_dsl_to_tree(tree, dsl, res_override=1024, preserve_existing_layout=True)

# Enable true Cycles Adaptive Subdivision displacement
mat.displacement_method = "BOTH"
obj = bpy.data.objects["Suzanne"]
if obj.data.materials:
    obj.data.materials[0] = mat
else:
    obj.data.materials.append(mat)
```

### Collaborative File Hot-Reload Workflow
If the user has a `.bsub` file open in BlendingSubstances with **Hot Reload** enabled (on by default), simply edit that `.bsub` file on disk. The Blender extension polls file mtime every ~0.25s, preserves the artist's node layout, incrementally recomputes only changed downstream nodes via Merkle caching, and refreshes thumbnails and the 3D viewport automatically.

### Exporting Final PBR Maps to Disk
```python
import sys
bridge = next(m for k, m in sys.modules.items() if k.endswith("blending_substances.bridge"))
dsl_sync = next(m for k, m in sys.modules.items() if k.endswith("blending_substances.dsl_sync"))

tree = bpy.data.node_groups["antique_gold"]
eng = bridge.get_session(tree.name)
dsl = dsl_sync.serialize_tree_to_dsl(tree)
eng.export_pbr(dsl, "/path/to/output_dir", prefix="antique_gold", res=2048)
# Writes: _basecolor.png, _normal.png, _height.png (16-bit), _roughness.png, _metallic.png, _ao.png, _orm.png
```

---

## 2. `.bsub` DSL Grammar

### Header (Line 1)
```text
bsub <name> res=512 tile=2,2 depth=0.08 wrap=xy normal=gl seed=42
```
- `res`: default resolution (`128`..`4096`, power of 2 recommended)
- `tile`: physical tile size `W,H` in meters (used for physically scaled normal-map derivatives)
- `depth`: physical height relief depth in meters (also drives Cycles `Displacement` scale)
- `wrap`: `xy` (full 2D tileable), `x` (horizontal trim sheets), `y`, or `none`
- `normal`: `gl` (OpenGL `+Y`, standard for Blender) or `dx` (DirectX `-Y`)
- `seed`: default graph seed

### Statements & Value References
- Single output: `dst = <op> <args...>`
- Dual output (2-output ops): `h, id = tile_grid ...` | `h, id = tile_sampler ...` | `h, id = splatter ...` | `h, mask = height_blend ...`
- Literals can be passed inline as `ValRef` anywhere a buffer or scalar/color is accepted (`blend`, `mix`, `rgb_merge`, `out`):
  - Grayscale scalar: `0.0`..`1.0` (e.g. `mix 0.92 wood_rough by=mask`)
  - sRGB hex color (auto-converted to linear): `#rrggbb` (e.g. `blend wood #b87e4d mode=copy str=0.2 mask=wear`)
- Comments start with `#`.
- Optional trailing `layout { node_name x, y ... }` block stores Blender canvas positions (omit when writing from scratch so Blender auto-layouts cleanly into columns).

### Output Line (Required)
```text
out albedo=<buf|#hex> height=<buf|scalar> rough=<buf|scalar> metal=<buf|scalar> ao=<buf|scalar>
```

---

## 3. Complete 37-Node Reference

### Generators
| Op | Outputs | Syntax & Key Arguments |
| :--- | :--- | :--- |
| `tile_grid` | `height, id` | `h, id = tile_grid rows=8 cols=3 stagger=0.5 gap=0.005 bevel=0.012 rand_h=0.18 tilt=0.06 seed=42` |
| `tile_sampler` | `height, id` | `h, id = tile_sampler <pat> [scale_map=s] [rot_map=r] [mask=m] rows=6 cols=6 stagger=0.5 scale=0.85 scale_rand=0.15 scale_map_str=0 rot=0 rot_rand=0 rot_map_str=0 pos_rand=0.1 h_rand=0.15 mask_thresh=0.1 mode=max\|add\|over seed=42` |
| `splatter` | `height, id` | `h, id = splatter <stamp> [mask=m] count=64 scale=0.06..0.14 aspect=1.0 rot=0..360 h=0.6..1.0 mode=max\|add\|over seed=42` |
| `shape` | `out` | `s = shape disc\|box\|paraboloid\|cone\|pyramid\|polygon\|blade size=0.8,0.8 pos=0.5,0.5 bevel=0.15 rot=0 curve=0 sides=6` |
| `gradient` | `out` | `g = gradient angle=0 freq=1 radial=0 wave=0` (or `dir=x\|y\|radial`) |
| `fbm` | `out` | `n = fbm scale=8,8 oct=4 lac=2 gain=0.55 ridge=0 seed=42` |
| `voronoi` | `out` | `v = voronoi scale=6,6 jitter=0.85 mode=f1\|f2\|f2_minus_f1\|edge\|id seed=42` |
| `grunge` | `out` | `g = grunge smudges\|scratches\|water_stains\|streaks\|dirt scale=4 balance=0.5 contrast=0.5 detail=0.5 seed=42` |
| `const_gray` / literal | `out` | `c = 0.5` |
| `const_color` / literal | `out` | `c = #aabbcc` |

### Filters & Warps
| Op | Outputs | Syntax & Key Arguments |
| :--- | :--- | :--- |
| `blur` | `out` | `b = blur <src> rad=4 aniso=0 angle=0` (`aniso=1` = directional 1D blur, great for brushed metal!) |
| `slope_blur` | `out` | `sb = slope_blur <src> by=<slope> str=0.006 samples=8 mode=min\|max\|avg` (`min` chips/erodes stone/wood edges!) |
| `warp` | `out` | `w = warp <src> by=<guide> str=0.02` |
| `dir_warp` | `out` | `dw = dir_warp <src> by=<guide> str=0.4 angle=0` (great for per-tile grain offset using `tile_id`!) |
| `vector_warp` | `out` | `vw = vector_warp <src> by=<rgb_vec> str=0.03` |
| `transform` | `out` | `xf = transform <src> tile=1,1 off=0,0 rot=0 [wrap=xy\|x\|y\|none]` |
| `quantize` | `out` | `q = quantize <src> steps=6 smooth=0.25` (great for stylized wood grain rings & terraced stone!) |

### Analysis & Masks
| Op | Outputs | Syntax & Key Arguments |
| :--- | :--- | :--- |
| `flood_fill` | `out` | `ff = flood_fill <mask> thresh=0.5 mode=id\|rand_grad\|bbox_size seed=42` |
| `distance` | `out` | `d = distance <mask> thresh=0.5 max=0.04 inside=0\|1` (exact periodic EDT; UV-space resolution-independent!) |
| `bevel` | `out` | `bv = bevel <mask> dist=0.025 smooth=0.75 thresh=0.5` |
| `edge_detect` | `out` | `ed = edge_detect <src> width=0.012 roundness=0.5 tol=0.1` |

### Tone, Blend & Color
| Op | Outputs | Syntax & Key Arguments |
| :--- | :--- | :--- |
| `levels` | `out` | `lv = levels <src> in=0.1..0.9 out=0.2..0.8 gamma=1.0` (supports inverted `out=1..0`!) |
| `auto_levels` | `out` | `al = auto_levels <src>` |
| `hist_scan` | `out` | `hs = hist_scan <src> pos=0.5 contrast=0.75` (high `pos` keeps bright peaks; `pos=0.95` isolates thin bright masks) |
| `hist_range` | `out` | `hr = hist_range <src> pos=0.5 range=0.4` |
| `invert` | `out` | `iv = invert <src>` |
| `pow` | `out` | `pw = pow <src> exp=1.5` |
| `clamp` | `out` | `cl = clamp <src> range=0.0..1.0` |
| `blend` | `out` | `bl = blend <a> <b> mode=copy\|add\|sub\|mul\|screen\|max\|min\|overlay\|soft_light str=0.5 [mask=m]` |
| `height_blend` | `height, mask` | `h, m = height_blend <bot> <top> offset=0 contrast=0.85` (essential for bricks/stones over mortar/moss!) |
| `mix` | `out` | `mx = mix <a> <b> by=<mask>` (works on gray or color; `by=0` -> `a`, `by=1` -> `b`) |
| `grad_map` | `out` | `col = grad_map <gray> #221100@0 #774422@0.5 #ddaa77@1` |
| `hsl` | `out` | `c = hsl <color> h=0 s=1.05 l=1.0` |
| `extract` | `out` | `g = extract <color> ch=r\|g\|b\|lum` |
| `rgb_merge` | `out` | `rgb = rgb_merge <r> <g> <b>` |

### PBR Derivation
| Op | Outputs | Syntax & Key Arguments |
| :--- | :--- | :--- |
| `curvature` | `out` | `cv = curvature <height> rad=2.4 str=1.15` (`0.5` = flat, `>0.5` = convex ridge for edge wear) |
| `hbao` | `out` | `ao = hbao <height> rad=0.05 str=1.2 dirs=8` |

---

## 4. Pro Recipes & PBR Best Practices

1. **Always break up Roughness with `grunge`:**
   - Bare metals / gold / glass: combine `grunge smudges` (broad oily sheen variation `0.14–0.38`) + `grunge scratches` (glossy micro-scratches `0.11`).
   - Stone / brick / plaster: combine `grunge dirt` + `grunge streaks` in both albedo (crevice grime mixed with inverted `ao`) and roughness (`0.50–0.88`).
   - Wet floors / puddles: use `grunge water_stains` in roughness (`0.24–0.30`) and flatten `height` inside low puddle masks (`rough=0.04`).
2. **True PBR Metallic values:**
   - Bare metals (`metal = 0.88..1.0`) need **brighter reflectance albedos** (`#707e8a`–`#c0cbd4` for steel, `#c99c3c`–`#f6da84` for gold) and low roughness (`0.14–0.36`). Drop `metal` down to `0.18–0.30` only inside rust or oily grime masks.
   - Dielectrics (brick, wood, stone, moss) stay strictly `metal = 0`.
3. **Cycles Adaptive Subdivision displacement heights:**
   - Keep recessed mortar/crevice heights around `0.26–0.44` (not `0.02`) so displaced joints stay tight and sculpted instead of tearing deep black trenches.
   - Layer medium-scale rock planes (`fbm scale=6–8`, `overlay str=0.35–0.44`) + fine stone grain on stone faces so grazing light catches tactile relief.
4. **Trim Sheet UV Orientation (`wrap=x`):**
   - Engine `y = 0.0` maps to **Blender UV `V = 1.0` (top)** and engine `y = 1.0` maps to **Blender UV `V = 0.0` (bottom)** (`flip_y=True`).
   - Keep per-band masks strictly non-overlapping and mask each band's tile `id` buffer before combining so colors never bleed across bands.
5. **Quick CLI Validation (outside Blender):**
   - `./target/release/bsub path/to/mat.bsub --res 512 -o /tmp/preview` prints exact compile time and `seam_a / seam_n / seam_h` ratios (`< 1.5x` confirms seamless tiling!).

---

## 5. UV-Free 3D Spatial Texturing (`.bsub3d`)

Use `.bsub3d` when texturing multi-part 3D props or assemblies **without manual UV unwrapping**. One `.bsub3d` compiles in multi-threaded Rust into **one 8-node `Principled BSDF`** material backed by an automatic `BSub_AutoUV` atlas + Rust-baked `WorldPos`, `WorldNormal`, dihedral `Curvature`, and BVH `AO`.

### Quick Blender MCP Apply
```python
import bpy

# Apply from file (or pass `dsl="..."` inline):
bpy.ops.bsub.apply_spatial_dsl(
    filepath="/path/to/fantasy_axe.bsub3d",
)

# Export BaseColor, Normal, Roughness, Metallic, AO, and packed ORM PNGs directly from Rust:
bpy.ops.bsub.export_spatial_pbr_pngs(directory="/path/to/out")
```

### `.bsub3d` Grammar & Clean 4-Slot Layers
```bsub3d
bsub3d my_prop meshes=[Head,Haft,Trim] res=1024 contact_ao=0.30 contact_ao_dist=0.14

# Neutral reusable 3D volumes (created as wireframe Empties in `BSub_Volumes`)
volume edge_zone box loc=(0,0,0.15) rot=(0,0,0) size=(0.10,0.08,0.28) feather=0.002
volume grip_zone box loc=(0,0,-0.14) rot=(0,0,0) size=(0.08,0.08,0.17) feather=0.002

# Layer 1 is the base (no separate `base` block needed)
layer forged_iron {
  fill forged_dark_iron.bsub proj=triplanar scale=1.0 bump=0.65
}

# Fill with solid PBR color + layer-level blend mode + Mesh & Volume Selection
layer honed_edge {
  fill #8b95a4:r=0.22:m=0.95 proj=triplanar mode=normal
  influence 0.80
  select {
    meshes [Head]
    + edge_zone feather=0.012
  }
}

# Seamless 360-degree cylindrical projection (decoupled from volume scale!)
layer leather_grip {
  fill wrapped_leather.bsub proj=cylindrical axis=z proj_vol=grip_zone scale=1.15 bump=0.88
  select {
    meshes [Haft]
    + grip_zone feather=0.0018
  }
}

# 3D Projected Decal (rect=(u0,v0,u1,v1) supports trim/decal sheets!)
layer emblem {
  decal rune.png rect=(0,0,1,1) loc=(0,-0.02,0.15) rot=(90,0,0) size=(0.09,0.09,0.04) angle_cutoff=65 rough=0.22 metal=0.85 wear=0.04 alpha_mode=alpha
  select { meshes [Head] }
}

# Neutral Adjust layer (HSV + roughness/metallic shift) + Surface Mask
layer edge_wear {
  adjust h=0.50 s=0.78 v=1.62 rough_add=-0.14
  influence 0.52
  mask {
    edge_wear contrast=2.1 bias=0.04 weight=1.0
    * grunge scratches style=scratches scale=5 tile=0.24 balance=0.58 contrast=0.45 detail=0.45 seed=404 out=0.55..1.0
  }
}

# Cavity grime (Rust BVH cavity + triplanar grunge dirt)
layer grime {
  fill #110e0b:r=0.88:m=0.0 proj=triplanar mode=normal
  influence 0.55
  mask {
    cavity contrast=1.75 bias=0.02 weight=1.0
    + grunge dirt style=dirt scale=4 tile=0.30 balance=0.42 contrast=0.50 detail=0.50 seed=707 weight=0.20
  }
}
```

### Key `.bsub3d` Rules
- **Layer Content Types:**
  - `fill <ref>` — `.bsub` path, any Blender material name in the file, or `#rrggbb:r=0.5:m=0.0`. Supports `mode=normal|multiply|screen|overlay|soft_light|add|darken|lighten`, `proj=triplanar|cylindrical|uv`, `axis=x|y|z`, `proj_vol=<vol>`, `scale`, `blend`, `bump`, `height_blend`, `height_offset`.
  - `adjust h=0.5 s=1.0 v=1.0 rough_add=0 rough_mul=1 metal_add=0`
  - `decal <img_or_bsub> rect=(u0,v0,u1,v1) loc=(...) rot=(...) size=(...) angle_cutoff=55 rough=-1 metal=-1 height=0 wear=0 alpha_mode=auto|alpha|height|luma|inv_luma`
- **Selection (`WHERE`):** `meshes [...]` (empty = all meshes) + top-to-bottom volume stack (`+ vol` / `- vol`, per-layer `feather=` strictly inward from the wireframe, `0.0` = hard edge). If any `+` volume exists, the volume mask starts at `0` (empty); if all are `-`, it starts at `1` (full mesh scope).
- **Mask (`HOW`):** Combined independently as `Selection × Mask × Influence`. Supports `edge_wear`, `cavity`, `convexity`, `slope`, `height`, `noise`, `grunge <dirt|smudges|scratches|water_stains|streaks>`, and `tex <src>`. Each term supports `op` (`+`/`-`/`*`), `weight=0..1`, `out=lo..hi`, `invert=1`.
- **Mute a layer:** `enabled 0` inside any `layer { ... }` block.

### Diagnostic `0–1` UV Grid & Orthographic Decal Projector Guide
- **Read exact `(u0,v0,u1,v1)` sub-rectangles** from any trim sheet or decal sheet:
  ```python
  bpy.ops.bsub.save_diagnostic_grid(filepath="/tmp/sheet_grid.png", image_name="my_sheet.png", major_steps=10)
  ```
- **Render a 1:1 orthographic guide PNG** of any decal projector Empty (`BSubDecal_*`) so an external 2D painter or image model can paint a pixel-aligned overlay:
  ```python
  bpy.ops.bsub.export_projector_guide(empty_name="BSubDecal_my_prop_emblem", filepath="/tmp/guide.png", draw_grid=True)
  ```
