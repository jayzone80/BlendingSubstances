"""Declarative .bsub3d Spatial Material Stack DSL parser, data model, and serializer.

One `.bsub3d` file = One compiled Blender Material (assigned to one or many meshes via
OBJECT-attribute mesh selection, with zero duplicate shader trees).

Clean 4-keyword grammar:
  1. `bsub3d <name> [res=1024] [contact_ao=0.3] [disp=0.003]`
  2. `volume <name> <box|sphere|capsule|cylinder|plane> loc=(...) rot=(...) size=(...) feather=...`
  3. `base <material> [proj=triplanar|cylindrical|uv] [axis=x|y|z] [scale=1.0] [bump=0.65]`
  4. `layer <name> {`
       Content (pick one):
         `fill <material> [proj=...] [axis=...] [scale=...] [bump=...] [height_blend=...] [height_offset=...]`
         `adjust [h=0.5] [s=1.0] [v=1.0] [rough_add=0.0] [rough_mul=1.0] [metal_add=0.0]`
         `decal <source> [rect=(u0,v0,u1,v1)] [loc=(...)] [rot=(...)] [size=(...)] [angle_cutoff=55] [rough=-1] [metal=-1] [height=0] [wear=0] [alpha_mode=auto|height|luma]`
       Strength:
         `influence <0..1>`
       WHERE (optional — omitted means everywhere):
         `select { meshes [MeshA, Bolt_*]; + vol_a; - vol_b; * vol_c }`
       HOW (optional — omitted means solid 1.0):
         `mask { cavity dist=0.035 contrast=2.0; + noise scale=18; * edge_wear radius=0.0025 }`
     `}`

Final layer blend factor is ALWAYS strictly: `Selection (WHERE) * Mask (HOW) * Influence`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass
class VolumeSpec:
    name: str
    shape: str = "box"  # box | sphere | capsule | cylinder | plane
    empty_name: str = ""
    loc: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: tuple[float, float, float] = (0.2, 0.2, 0.2)
    feather: float = 0.001
    invert: bool = False
    noise: float = 0.0
    noise_scale: float = 12.0


@dataclass
class VolumeOpSpec:
    """Boolean volume term inside a layer's `select { ... }` block."""

    volume_name: str
    op: str = "add"  # add | subtract | intersect
    invert: bool = False
    feather: float | None = None  # Per-layer feather override (meters); None = inherit volume default


@dataclass
class SelectionSpec:
    """WHERE a layer applies: mesh list (empty = Global) + shared volume boolean ops."""

    meshes: list[str] = field(default_factory=list)
    volumes: list[VolumeOpSpec] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.meshes and not self.volumes


@dataclass
class MaskTermSpec:
    """One procedural/geometric/texture surface mask generator inside `mask { ... }`."""

    kind: str = "cavity"  # edge_wear | cavity | convexity | slope | height | noise | grunge | tex
    op: str = "add"  # add | subtract | intersect
    weight: float = 1.0  # Per-mask influence (0..1) so e.g. grunge overlay can be subtle while cavity stays strong
    out_min: float = 0.0  # Optional explicit output range floor (0..1)
    out_max: float = 1.0  # Optional explicit output range ceiling (0..1)
    radius: float = 0.003  # edge_wear bevel radius (m)
    dist: float = 0.04  # cavity / convexity AO distance (m)
    contrast: float = 2.0
    bias: float = 0.0
    min_val: float = 0.0  # height / slope lower bound
    max_val: float = 1.0  # height / slope upper bound
    scale: float = 16.0  # 3D noise scale OR grunge pattern scale
    detail: float = 5.0
    space: str = "object"  # object | world
    invert: bool = False
    # For `grunge` (built-in Rust grunge projected triplanar) and `tex` (any .bsub or image projected triplanar):
    style: str = "dirt"  # smudges | scratches | water_stains | streaks | dirt
    source: str = ""  # .bsub path/name or image path/name (for `tex`)
    channel: str = "@height"  # channel to sample when `tex` points to a .bsub graph
    tile: float = 0.5  # physical triplanar tile size in meters
    blend: float = 0.22  # triplanar box blend
    balance: float = 0.5  # grunge balance
    seed: int = 42  # grunge seed


@dataclass
class FillContent:
    material: str
    blend_mode: str = "normal"  # normal | multiply | screen | overlay | soft_light | add | darken | lighten
    proj: str = "triplanar"  # triplanar | cylindrical | uv
    axis: str = "z"  # x | y | z (for cylindrical)
    proj_volume: str = ""
    scale: float = 1.0
    blend: float = 0.22
    bump: float = 0.65
    height_blend: float = 0.0
    height_offset: float = 0.0


@dataclass
class AdjustContent:
    """HSV + Roughness/Metallic adjustment layer operating on the underlying composited PBR stack."""

    hue: float = 0.5  # Blender HSV Hue (0.5 = identity)
    sat: float = 1.0  # Saturation multiplier (1.0 = identity)
    val: float = 1.0  # Value / brightness multiplier (1.0 = identity)
    rough_add: float = 0.0  # Additive roughness shift (e.g. -0.10 = glossier worn edges)
    rough_mul: float = 1.0  # Multiplicative roughness scale
    metal_add: float = 0.0  # Additive metallic shift


@dataclass
class DecalContent:
    source: str
    channel: str = "@albedo"
    rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    empty_name: str = ""
    loc: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: tuple[float, float, float] = (0.1, 0.1, 0.02)
    angle_cutoff: float = 55.0
    roughness: float = -1.0
    metallic: float = -1.0
    height: float = 0.0
    wear: float = 0.0
    wear_scale: float = 24.0
    alpha_mode: str = "auto"  # auto | alpha | height | luma | inv_luma


LayerContent = FillContent | AdjustContent | DecalContent


@dataclass
class LayerSpec:
    name: str
    content: LayerContent
    influence: float = 1.0
    enabled: bool = True
    select: SelectionSpec = field(default_factory=SelectionSpec)
    mask: list[MaskTermSpec] = field(default_factory=list)


@dataclass
class SpatialStackSpec:
    name: str = "spatial_material"
    meshes: list[str] = field(default_factory=list)  # Optional explicit mesh scope (empty = all referenced/scene meshes)
    res: int = 1024
    contact_ao: float = 0.0
    contact_ao_dist: float = 0.20
    disp_scale: float = 0.003
    base_material: str = ""
    base_proj: str = "triplanar"
    base_axis: str = "z"
    base_scale: float = 1.0
    base_blend: float = 0.22
    base_bump: float = 0.65
    volumes: dict[str, VolumeSpec] = field(default_factory=dict)
    layers: list[LayerSpec] = field(default_factory=list)


_TOKEN_RE = re.compile(
    r'[^\s={}\[\]()]+=(?:"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\([^)]*\)|\[[^\]]*\]|[^\s{}]+)'
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\([^)]*\)|\[[^\]]*\]|[{}]|[^\s{}]+'
)


def _tokenize_line(line: str) -> list[str]:
    out_chars: list[str] = []
    in_q: str | None = None
    for idx, ch in enumerate(line):
        if in_q:
            out_chars.append(ch)
            if ch == in_q:
                in_q = None
        else:
            if ch in ('"', "'"):
                in_q = ch
                out_chars.append(ch)
            elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
                rest_after = line[idx + 1 :]
                is_hex3 = (
                    len(rest_after) >= 3
                    and all(c in "0123456789abcdefABCDEF" for c in rest_after[:3])
                    and (len(rest_after) == 3 or not rest_after[3].isalnum())
                )
                is_hex6 = len(rest_after) >= 6 and all(
                    c in "0123456789abcdefABCDEF" for c in rest_after[:6]
                )
                if not (is_hex3 or is_hex6):
                    break
                out_chars.append(ch)
            else:
                out_chars.append(ch)
    clean = "".join(out_chars).strip()
    if not clean:
        return []
    raw = _TOKEN_RE.findall(clean)
    merged: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok.endswith("=") and i + 1 < len(raw):
            merged.append(tok + raw[i + 1])
            i += 2
        else:
            merged.append(tok)
            i += 1
    return merged


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1]
    return s


def _parse_kv(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    pos: list[str] = []
    kv: dict[str, str] = {}
    for tok in tokens:
        if "=" in tok and not tok.startswith("=") and not tok.startswith("#"):
            k, v = tok.split("=", 1)
            kv[k.strip().lower()] = _unquote(v.strip())
        else:
            pos.append(_unquote(tok))
    return pos, kv


def _parse_vec(s: str, n: int, default: tuple[float, ...]) -> tuple[float, ...]:
    if not s:
        return default
    inner = s.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    parts = [p.strip() for p in inner.split(",") if p.strip()]
    if len(parts) == 1 and n > 1:
        val = float(parts[0])
        return tuple(val for _ in range(n))
    if len(parts) != n:
        raise ValueError(f"Expected {n} floats in '{s}', got {len(parts)}")
    return tuple(float(p) for p in parts)


def _parse_str_list(s: str) -> list[str]:
    if not s:
        return []
    inner = s.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1].strip()
    if not inner:
        return []
    return [_unquote(p.strip()) for p in inner.split(",") if p.strip()]


def _parse_bool(s: str | None, default: bool = False) -> bool:
    if s is None:
        return default
    return s.strip().lower() in ("1", "true", "yes", "on")


def _parse_float(kv: dict[str, str], *keys: str, default: float) -> float:
    for k in keys:
        if k in kv:
            return float(kv[k])
    return default


def _normalize_op(raw: str) -> str:
    s = raw.strip().lower()
    if s in ("add", "+", "include", "union"):
        return "add"
    if s in ("subtract", "sub", "-", "exclude"):
        return "subtract"
    if s in ("intersect", "mul", "multiply", "*"):
        return "intersect"
    raise ValueError(f"Unknown op '{raw}' (expected +/add, -/subtract, */intersect)")


def _make_inline_material(pos: list[str], kv: dict[str, str]) -> str:
    """Allow `fill #0a0908 r=0.96 m=0.0` shorthand OR `fill #0a0908:r=0.96:m=0.0` OR `fill foo.bsub`."""
    mat = kv.get("mat") or (pos[0] if pos else "")
    if not mat:
        raise ValueError("fill requires a material reference or #hex color")
    if mat.startswith("#") and ":" not in mat:
        r = kv.get("r", kv.get("rough", kv.get("roughness")))
        m = kv.get("m", kv.get("metal", kv.get("metallic")))
        parts = [mat]
        if r is not None:
            parts.append(f"r={r}")
        if m is not None:
            parts.append(f"m={m}")
        return ":".join(parts)
    return mat


def parse_spatial_dsl(text: str) -> SpatialStackSpec:
    """Parse a `.bsub3d` spatial material specification (clean Layer = Content + Select + Mask + Influence)."""
    spec = SpatialStackSpec()
    # State stack: "TOP" | "LAYER" | "SELECT" | "MASK"
    state = "TOP"
    cur_layer: LayerSpec | None = None
    inline_vol_counter = 0

    for line_no, raw_line in enumerate(text.splitlines(), 1):
        tokens = _tokenize_line(raw_line)
        if not tokens:
            continue

        has_open = "{" in tokens
        has_close = "}" in tokens
        clean = [t for t in tokens if t not in ("{", "}")]

        if not clean:
            if has_close:
                if state in ("SELECT", "MASK"):
                    state = "LAYER"
                elif state == "LAYER":
                    cur_layer = None
                    state = "TOP"
            continue

        head = clean[0].lower()
        rest = clean[1:]
        pos, kv = _parse_kv(rest)

        try:
            if state == "TOP":
                if head == "bsub3d":
                    if pos:
                        spec.name = pos[0]
                    if "meshes" in kv:
                        spec.meshes = _parse_str_list(kv["meshes"])
                    elif "target" in kv:
                        spec.meshes = [kv["target"]]
                    if "res" in kv:
                        spec.res = int(kv["res"])
                    spec.contact_ao = _parse_float(kv, "contact_ao", "ao", default=spec.contact_ao)
                    spec.contact_ao_dist = _parse_float(
                        kv, "contact_ao_dist", "ao_dist", default=spec.contact_ao_dist
                    )
                    spec.disp_scale = _parse_float(kv, "disp", "disp_scale", default=spec.disp_scale)

                elif head == "volume":
                    if len(pos) < 2:
                        raise ValueError("volume requires `<name> <shape>`")
                    vname, shape = pos[0], pos[1].lower()
                    if shape not in ("box", "sphere", "capsule", "cylinder", "plane"):
                        raise ValueError(f"Unknown volume shape '{shape}'")
                    spec.volumes[vname] = VolumeSpec(
                        name=vname,
                        shape=shape,
                        empty_name=kv.get("empty", f"BSubVol_{vname}"),
                        loc=_parse_vec(kv.get("loc", ""), 3, (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                        rot_deg=_parse_vec(kv.get("rot", ""), 3, (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                        size=_parse_vec(kv.get("size", ""), 3, (0.2, 0.2, 0.2)),  # type: ignore[arg-type]
                        feather=_parse_float(kv, "feather", "soft", default=0.005),
                        invert=_parse_bool(kv.get("invert"), False),
                        noise=_parse_float(kv, "noise", "warp", default=0.0),
                        noise_scale=_parse_float(kv, "noise_scale", default=12.0),
                    )

                elif head == "base":
                    spec.base_material = _make_inline_material(pos, kv)
                    spec.base_proj = kv.get("proj", spec.base_proj).lower()
                    spec.base_axis = kv.get("axis", spec.base_axis).lower()
                    spec.base_scale = _parse_float(kv, "scale", default=spec.base_scale)
                    spec.base_blend = _parse_float(kv, "blend", default=spec.base_blend)
                    spec.base_bump = _parse_float(kv, "bump", default=spec.base_bump)

                elif head == "layer":
                    if not pos:
                        raise ValueError("layer requires a name")
                    lname = pos[0]
                    # Placeholder FillContent until fill/adjust/decal is read inside block
                    default_content: LayerContent = FillContent(material="")
                    if "mat" in kv:
                        default_content = FillContent(
                            material=_make_inline_material([], kv),
                            blend_mode=kv.get("blend_mode", kv.get("mode", "normal")).lower(),
                            proj=kv.get("proj", "triplanar").lower(),
                            axis=kv.get("axis", "z").lower(),
                            proj_volume=kv.get("proj_vol", kv.get("proj_volume", "")),
                            scale=_parse_float(kv, "scale", default=1.0),
                            blend=_parse_float(kv, "blend", default=0.22),
                            bump=_parse_float(kv, "bump", default=0.65),
                            height_blend=_parse_float(kv, "height_blend", "hb", default=0.0),
                            height_offset=_parse_float(kv, "height_offset", "hoff", default=0.0),
                        )
                    sel = SelectionSpec(meshes=_parse_str_list(kv.get("meshes", kv.get("mesh", ""))))
                    layer = LayerSpec(
                        name=lname,
                        content=default_content,
                        influence=_parse_float(kv, "influence", "opacity", default=1.0),
                        select=sel,
                    )
                    spec.layers.append(layer)
                    if has_open and not has_close:
                        cur_layer = layer
                        state = "LAYER"
                else:
                    raise ValueError(f"Unknown top-level directive '{head}'")

            elif state == "LAYER":
                assert cur_layer is not None
                if head == "fill":
                    mat = _make_inline_material(pos, kv)
                    cur_layer.content = FillContent(
                        material=mat,
                        blend_mode=kv.get("blend_mode", kv.get("mode", "normal")).lower(),
                        proj=kv.get("proj", "triplanar").lower(),
                        axis=kv.get("axis", "z").lower(),
                        proj_volume=kv.get("proj_vol", kv.get("proj_volume", "")),
                        scale=_parse_float(kv, "scale", default=1.0),
                        blend=_parse_float(kv, "blend", default=0.22),
                        bump=_parse_float(kv, "bump", default=0.65),
                        height_blend=_parse_float(kv, "height_blend", "hb", default=0.0),
                        height_offset=_parse_float(kv, "height_offset", "hoff", default=0.0),
                    )
                elif head == "adjust":
                    cur_layer.content = AdjustContent(
                        hue=_parse_float(kv, "h", "hue", default=0.5),
                        sat=_parse_float(kv, "s", "sat", "saturation", default=1.0),
                        val=_parse_float(kv, "v", "val", "value", default=1.0),
                        rough_add=_parse_float(kv, "rough_add", "r_add", default=0.0),
                        rough_mul=_parse_float(kv, "rough_mul", "r_mul", default=1.0),
                        metal_add=_parse_float(kv, "metal_add", "m_add", default=0.0),
                    )
                elif head == "decal":
                    src = kv.get("source") or kv.get("src") or (pos[0] if pos else "")
                    if not src:
                        raise ValueError("decal requires a source image or .bsub")
                    cur_layer.content = DecalContent(
                        source=src,
                        channel=kv.get("channel", "@albedo"),
                        rect=_parse_vec(kv.get("rect", ""), 4, (0.0, 0.0, 1.0, 1.0)),  # type: ignore[arg-type]
                        empty_name=kv.get("empty", ""),
                        loc=_parse_vec(kv.get("loc", ""), 3, (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                        rot_deg=_parse_vec(kv.get("rot", ""), 3, (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                        size=_parse_vec(kv.get("size", ""), 3, (0.1, 0.1, 0.02)),  # type: ignore[arg-type]
                        angle_cutoff=_parse_float(kv, "angle_cutoff", "angle", default=55.0),
                        roughness=_parse_float(kv, "rough", "roughness", default=-1.0),
                        metallic=_parse_float(kv, "metal", "metallic", default=-1.0),
                        height=_parse_float(kv, "height", "bump", default=0.0),
                        wear=_parse_float(kv, "wear", default=0.0),
                        wear_scale=_parse_float(kv, "wear_scale", default=24.0),
                        alpha_mode=kv.get("alpha_mode", "auto").lower(),
                    )
                elif head in ("influence", "opacity"):
                    if pos:
                        cur_layer.influence = float(pos[0])
                    elif kv:
                        cur_layer.influence = float(next(iter(kv.values())))
                elif head in ("enabled", "visible"):
                    if pos:
                        cur_layer.enabled = _parse_bool(pos[0], True)
                    elif kv:
                        cur_layer.enabled = _parse_bool(next(iter(kv.values())), True)
                elif head == "select":
                    if "meshes" in kv:
                        cur_layer.select.meshes = _parse_str_list(kv["meshes"])
                    if has_open and not has_close:
                        state = "SELECT"
                elif head == "mask":
                    if has_open and not has_close:
                        state = "MASK"
                    elif pos:
                        # Single-line shorthand `mask cavity dist=0.03`
                        cur_layer.mask.append(_parse_mask_term(pos, kv, default_op="add"))
                else:
                    raise ValueError(f"Unknown directive inside layer '{cur_layer.name}': '{head}'")

            elif state == "SELECT":
                assert cur_layer is not None
                if head in ("meshes", "mesh"):
                    if pos:
                        cur_layer.select.meshes = _parse_str_list(pos[0])
                    elif "meshes" in kv:
                        cur_layer.select.meshes = _parse_str_list(kv["meshes"])
                elif head in ("+", "-", "*", "add", "sub", "subtract", "intersect", "use"):
                    if head == "use":
                        if not pos:
                            raise ValueError("use requires a volume name")
                        vname = pos[0]
                        op = _normalize_op(kv.get("op", "add"))
                    else:
                        if not pos:
                            raise ValueError(f"'{head}' requires a volume name")
                        vname = pos[0]
                        op = _normalize_op(head)
                    f_override: float | None = None
                    if "feather" in kv or "soft" in kv:
                        f_override = max(0.0, _parse_float(kv, "feather", "soft", default=0.001))
                    cur_layer.select.volumes.append(
                        VolumeOpSpec(
                            volume_name=vname,
                            op=op,
                            invert=_parse_bool(kv.get("invert"), False),
                            feather=f_override,
                        )
                    )
                elif head == "volume":
                    # Auto-promote inline volume inside select {} into a named volume!
                    shape = (pos[0] if pos else kv.get("shape", "box")).lower()
                    inline_vol_counter += 1
                    vname = f"{cur_layer.name}_vol{inline_vol_counter}"
                    spec.volumes[vname] = VolumeSpec(
                        name=vname,
                        shape=shape,
                        empty_name=kv.get("empty", f"BSubVol_{vname}"),
                        loc=_parse_vec(kv.get("loc", ""), 3, (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                        rot_deg=_parse_vec(kv.get("rot", ""), 3, (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                        size=_parse_vec(kv.get("size", ""), 3, (0.2, 0.2, 0.2)),  # type: ignore[arg-type]
                        feather=_parse_float(kv, "feather", "soft", default=0.005),
                        invert=_parse_bool(kv.get("invert"), False),
                        noise=_parse_float(kv, "noise", "warp", default=0.0),
                        noise_scale=_parse_float(kv, "noise_scale", default=12.0),
                    )
                    cur_layer.select.volumes.append(
                        VolumeOpSpec(volume_name=vname, op=_normalize_op(kv.get("op", "add")))
                    )
                else:
                    raise ValueError(f"Unknown directive inside select {{}}: '{head}'")

            elif state == "MASK":
                assert cur_layer is not None
                if head in ("+", "-", "*", "add", "sub", "subtract", "intersect"):
                    op = _normalize_op(head)
                    cur_layer.mask.append(_parse_mask_term(pos, kv, default_op=op))
                else:
                    # First term or bare generator name: `cavity dist=0.03`
                    cur_layer.mask.append(_parse_mask_term([head, *pos], kv, default_op="add"))

        except Exception as exc:
            raise ValueError(f".bsub3d line {line_no}: {exc}") from exc

        if has_close:
            if state in ("SELECT", "MASK"):
                state = "LAYER"
            elif state == "LAYER":
                cur_layer = None
                state = "TOP"

    # Unify legacy `base <mat>` directive into Layer 1 of the stack so there is
    # no separate base outside the layer list.
    if spec.base_material:
        base_layer = LayerSpec(
            name="base",
            content=FillContent(
                material=spec.base_material,
                blend_mode="normal",
                proj=spec.base_proj,
                axis=spec.base_axis,
                scale=spec.base_scale,
                blend=spec.base_blend,
                bump=spec.base_bump,
            ),
            influence=1.0,
        )
        spec.layers.insert(0, base_layer)
        spec.base_material = ""

    return spec


def _parse_range(s: str, default: tuple[float, float] = (0.0, 1.0)) -> tuple[float, float]:
    if not s:
        return default
    raw = s.strip()
    if raw.startswith("(") and raw.endswith(")"):
        raw = raw[1:-1]
    if ".." in raw:
        a, b = raw.split("..", 1)
        return (float(a.strip()), float(b.strip()))
    if "," in raw:
        a, b = raw.split(",", 1)
        return (float(a.strip()), float(b.strip()))
    return (0.0, float(raw))


def _parse_mask_term(pos: list[str], kv: dict[str, str], default_op: str) -> MaskTermSpec:
    if not pos:
        raise ValueError(
            "mask term requires a generator kind (edge_wear|cavity|convexity|slope|height|noise|grunge|tex)"
        )
    kind = pos[0].lower()
    if kind not in ("edge_wear", "cavity", "convexity", "slope", "height", "noise", "grunge", "tex"):
        raise ValueError(f"Unknown mask generator '{kind}'")
    op = _normalize_op(kv["op"]) if "op" in kv else default_op
    out_min, out_max = _parse_range(kv.get("out", ""), (0.0, 1.0))

    style = kv.get("style", "dirt").lower()
    source = kv.get("source", kv.get("src", ""))
    if kind == "grunge" and len(pos) >= 2:
        style = pos[1].lower()
    elif kind == "tex" and len(pos) >= 2 and not source:
        source = pos[1]

    default_scale = 4.0 if kind == "grunge" else (1.0 if kind == "tex" else 16.0)
    default_contrast = 0.55 if kind == "grunge" else (1.0 if kind == "tex" else 2.0)
    default_detail = 0.5 if kind == "grunge" else 5.0

    return MaskTermSpec(
        kind=kind,
        op=op,
        weight=_parse_float(kv, "weight", "w", "str", "strength", default=1.0),
        out_min=out_min,
        out_max=out_max,
        radius=_parse_float(kv, "radius", "rad", default=0.003),
        dist=_parse_float(kv, "dist", default=0.04),
        contrast=_parse_float(kv, "contrast", default=default_contrast),
        bias=_parse_float(kv, "bias", default=0.0),
        min_val=_parse_float(kv, "min", "from", default=0.0),
        max_val=_parse_float(kv, "max", "to", default=1.0),
        scale=_parse_float(kv, "scale", default=default_scale),
        detail=_parse_float(kv, "detail", default=default_detail),
        space=kv.get("space", "object").lower(),
        invert=_parse_bool(kv.get("invert"), False),
        style=style,
        source=source,
        channel=kv.get("channel", "@height"),
        tile=_parse_float(kv, "tile", default=0.5),
        blend=_parse_float(kv, "blend", default=0.22),
        balance=_parse_float(kv, "balance", "bal", default=0.5),
        seed=int(kv.get("seed", "42")),
    )


def _fmt_vec(v: tuple[float, ...]) -> str:
    return "(" + ",".join(f"{x:.4g}" for x in v) + ")"


def _quote_if_needed(s: str) -> str:
    if any(c.isspace() for c in s):
        return f'"{s}"'
    return s


def _fmt_meshes(meshes: list[str]) -> str:
    return "[" + ",".join(_quote_if_needed(m) for m in meshes) + "]"


def _op_symbol(op: str) -> str:
    return {"add": "+", "subtract": "-", "intersect": "*"}.get(op, "+")


def format_spatial_dsl(spec: SpatialStackSpec) -> str:
    """Serialize a SpatialStackSpec into clean canonical `.bsub3d` DSL."""
    lines: list[str] = []
    hdr = f"bsub3d {_quote_if_needed(spec.name)}"
    if spec.meshes:
        hdr += f" meshes={_fmt_meshes(spec.meshes)}"
    hdr += f" res={spec.res}"
    if spec.contact_ao > 0.0:
        hdr += f" contact_ao={spec.contact_ao:.3g} contact_ao_dist={spec.contact_ao_dist:.3g}"
    if abs(spec.disp_scale - 0.003) > 1e-6:
        hdr += f" disp={spec.disp_scale:.4g}"
    lines.append(hdr)
    lines.append("")

    if spec.volumes:
        for vname, vol in spec.volumes.items():
            vstr = (
                f"volume {_quote_if_needed(vname)} {vol.shape} loc={_fmt_vec(vol.loc)} "
                f"rot={_fmt_vec(vol.rot_deg)} size={_fmt_vec(vol.size)} feather={vol.feather:.4g}"
            )
            if vol.empty_name and vol.empty_name != f"BSubVol_{vname}":
                vstr += f" empty={_quote_if_needed(vol.empty_name)}"
            if vol.invert:
                vstr += " invert=1"
            if vol.noise > 0.0:
                vstr += f" noise={vol.noise:.3g} noise_scale={vol.noise_scale:.3g}"
            lines.append(vstr)
        lines.append("")

    if spec.base_material:
        bline = (
            f"base {_quote_if_needed(spec.base_material)} proj={spec.base_proj} "
            f"scale={spec.base_scale:.4g} bump={spec.base_bump:.3g}"
        )
        if spec.base_proj == "cylindrical":
            bline += f" axis={spec.base_axis}"
        elif abs(spec.base_blend - 0.22) > 1e-4:
            bline += f" blend={spec.base_blend:.3g}"
        lines.append(bline)
        lines.append("")

    for layer in spec.layers:
        lines.append(f"layer {_quote_if_needed(layer.name)} {{")
        c = layer.content
        if isinstance(c, FillContent):
            fl = f"  fill {_quote_if_needed(c.material)} proj={c.proj}"
            if c.blend_mode and c.blend_mode != "normal":
                fl += f" mode={c.blend_mode}"
            if c.proj == "cylindrical":
                fl += f" axis={c.axis}"
            if c.proj_volume:
                fl += f" proj_vol={_quote_if_needed(c.proj_volume)}"
            if abs(c.scale - 1.0) > 1e-4:
                fl += f" scale={c.scale:.4g}"
            if abs(c.bump - 0.65) > 1e-4:
                fl += f" bump={c.bump:.3g}"
            if c.height_blend > 0.0:
                fl += f" height_blend={c.height_blend:.3g}"
            if abs(c.height_offset) > 1e-6:
                fl += f" height_offset={c.height_offset:.4g}"
            lines.append(fl)
        elif isinstance(c, AdjustContent):
            al = f"  adjust h={c.hue:.3g} s={c.sat:.3g} v={c.val:.3g}"
            if abs(c.rough_add) > 1e-5:
                al += f" rough_add={c.rough_add:.3g}"
            if abs(c.rough_mul - 1.0) > 1e-4:
                al += f" rough_mul={c.rough_mul:.3g}"
            if abs(c.metal_add) > 1e-5:
                al += f" metal_add={c.metal_add:.3g}"
            lines.append(al)
        elif isinstance(c, DecalContent):
            dl = (
                f"  decal {_quote_if_needed(c.source)} rect={_fmt_vec(c.rect)} "
                f"loc={_fmt_vec(c.loc)} rot={_fmt_vec(c.rot_deg)} size={_fmt_vec(c.size)} "
                f"angle_cutoff={c.angle_cutoff:.3g}"
            )
            if c.channel != "@albedo":
                dl += f" channel={c.channel}"
            if c.empty_name:
                dl += f" empty={_quote_if_needed(c.empty_name)}"
            if c.roughness >= 0.0:
                dl += f" rough={c.roughness:.3g}"
            if c.metallic >= 0.0:
                dl += f" metal={c.metallic:.3g}"
            if abs(c.height) > 1e-6:
                dl += f" height={c.height:.4g}"
            if c.wear > 0.0:
                dl += f" wear={c.wear:.3g} wear_scale={c.wear_scale:.3g}"
            if c.alpha_mode != "auto":
                dl += f" alpha_mode={c.alpha_mode}"
            lines.append(dl)

        if not layer.enabled:
            lines.append("  enabled 0")
        if abs(layer.influence - 1.0) > 1e-4:
            lines.append(f"  influence {layer.influence:.3g}")

        if not layer.select.is_empty():
            lines.append("  select {")
            if layer.select.meshes:
                lines.append(f"    meshes {_fmt_meshes(layer.select.meshes)}")
            for vop in layer.select.volumes:
                vs = f"    {_op_symbol(vop.op)} {_quote_if_needed(vop.volume_name)}"
                if vop.feather is not None:
                    vs += f" feather={vop.feather:.4g}"
                if vop.invert:
                    vs += " invert=1"
                lines.append(vs)
            lines.append("  }")

        if layer.mask:
            lines.append("  mask {")
            for idx, m in enumerate(layer.mask):
                pfx = "" if (idx == 0 and m.op == "add") else f"{_op_symbol(m.op)} "
                ms = f"    {pfx}{m.kind}"
                if m.kind == "edge_wear":
                    ms += f" radius={m.radius:.4g} contrast={m.contrast:.3g}"
                elif m.kind in ("cavity", "convexity"):
                    ms += f" dist={m.dist:.4g} contrast={m.contrast:.3g}"
                elif m.kind in ("slope", "height"):
                    ms += f" min={m.min_val:.4g} max={m.max_val:.4g} space={m.space}"
                elif m.kind == "noise":
                    ms += f" scale={m.scale:.4g} detail={m.detail:.3g} contrast={m.contrast:.3g}"
                elif m.kind == "grunge":
                    ms += (
                        f" {m.style} scale={m.scale:.4g} tile={m.tile:.4g} "
                        f"balance={m.balance:.3g} contrast={m.contrast:.3g} detail={m.detail:.3g} seed={m.seed}"
                    )
                elif m.kind == "tex":
                    ms += f" {_quote_if_needed(m.source)} tile={m.tile:.4g} contrast={m.contrast:.3g}"
                    if m.channel != "@height":
                        ms += f" channel={m.channel}"
                if abs(m.bias) > 1e-5:
                    ms += f" bias={m.bias:.3g}"
                if abs(m.weight - 1.0) > 1e-4:
                    ms += f" weight={m.weight:.3g}"
                if abs(m.out_min) > 1e-4 or abs(m.out_max - 1.0) > 1e-4:
                    ms += f" out={m.out_min:.3g}..{m.out_max:.3g}"
                if m.invert:
                    ms += " invert=1"
                lines.append(ms)
            lines.append("  }")

        lines.append("}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
