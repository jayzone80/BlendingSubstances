use std::fmt::Write as _;

use crate::buffer::{format_hex_linear, parse_hex_linear, NormalConvention, WrapMode};
use crate::ops::filters::SlopeBlurMode;
use crate::ops::generators::VoronoiMode;
use crate::ops::tone::BlendMode;

#[derive(Debug, Clone, PartialEq)]
pub enum ValRef {
    Buf(String),
    Scalar(f32),
    Color([f32; 3]),
}

impl ValRef {
    pub fn parse(tok: &str) -> Result<Self, String> {
        if tok.starts_with('#') {
            Ok(ValRef::Color(parse_hex_linear(tok)?))
        } else if let Ok(v) = tok.parse::<f32>() {
            Ok(ValRef::Scalar(v))
        } else {
            Ok(ValRef::Buf(tok.to_string()))
        }
    }

    pub fn format(&self) -> String {
        match self {
            ValRef::Buf(name) => name.clone(),
            ValRef::Scalar(v) => fmt_f32(*v),
            ValRef::Color(c) => format_hex_linear(*c),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    ConstGray(f32),
    ConstColor([f32; 3]),
    Copy(String),
    TileGrid {
        rows: usize,
        cols: usize,
        stagger: f32,
        gap: f32,
        bevel: f32,
        rand_h: f32,
        tilt: f32,
        seed: u64,
    },
    Fbm {
        scale_x: f32,
        scale_y: f32,
        octaves: usize,
        lacunarity: f32,
        gain: f32,
        ridged: bool,
        seed: u64,
    },
    Voronoi {
        scale_x: f32,
        scale_y: f32,
        jitter: f32,
        mode: VoronoiMode,
        seed: u64,
    },
    Blur {
        src: String,
        rad: f32,
        aniso: f32,
        angle_deg: f32,
    },
    SlopeBlur {
        src: String,
        by: String,
        strength: f32,
        samples: usize,
        mode: SlopeBlurMode,
    },
    Warp {
        src: String,
        by: String,
        strength: f32,
    },
    Levels {
        src: String,
        in_lo: f32,
        in_hi: f32,
        out_lo: f32,
        out_hi: f32,
        gamma: f32,
    },
    HistScan {
        src: String,
        pos: f32,
        contrast: f32,
    },
    Invert {
        src: String,
    },
    Blend {
        a: ValRef,
        b: ValRef,
        mode: BlendMode,
        strength: f32,
        mask: Option<String>,
    },
    HeightBlend {
        bot: String,
        top: String,
        offset: f32,
        contrast: f32,
    },
    Mix {
        a: ValRef,
        b: ValRef,
        by: String,
    },
    GradMap {
        src: String,
        stops: Vec<(f32, [f32; 3])>,
    },
    Curvature {
        src: String,
        rad: f32,
        strength: f32,
    },
    Hbao {
        src: String,
        rad: f32,
        strength: f32,
        dirs: usize,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
    pub line: usize,
    pub dst: String,
    pub dst2: Option<String>,
    pub op: Op,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputSpec {
    pub albedo: Option<ValRef>,
    pub height: Option<ValRef>,
    pub rough: Option<ValRef>,
    pub metal: Option<ValRef>,
    pub ao: Option<ValRef>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutEntry {
    pub node: String,
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphSpec {
    pub name: String,
    pub res: usize,
    pub tile_w: f32,
    pub tile_h: f32,
    pub depth: f32,
    pub wrap: WrapMode,
    pub normal_conv: NormalConvention,
    pub seed: u64,
    pub stmts: Vec<Stmt>,
    pub output: OutputSpec,
    pub layout: Vec<LayoutEntry>,
}

fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'#' {
            let preceded_by_ws = i == 0 || bytes[i - 1].is_ascii_whitespace();
            if preceded_by_ws {
                // Check if this is a 6-digit hex color literal (#rrggbb)
                let is_hex_color = i + 7 <= bytes.len()
                    && bytes[i + 1..i + 7].iter().all(|c| c.is_ascii_hexdigit())
                    && (i + 7 == bytes.len() || !bytes[i + 7].is_ascii_alphanumeric());
                if !is_hex_color {
                    return &line[..i];
                }
            }
        }
    }
    line
}

fn parse_f32(s: &str, ctx: &str) -> Result<f32, String> {
    s.parse::<f32>()
        .map_err(|_| format!("{ctx}: invalid number '{s}'"))
}

fn parse_usize(s: &str, ctx: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|_| format!("{ctx}: invalid integer '{s}'"))
}

fn parse_u64(s: &str, ctx: &str) -> Result<u64, String> {
    s.parse::<u64>()
        .map_err(|_| format!("{ctx}: invalid seed '{s}'"))
}

fn parse_bool(s: &str, ctx: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("{ctx}: invalid bool '{s}'")),
    }
}

fn parse_pair_f32(s: &str, ctx: &str) -> Result<(f32, f32), String> {
    if let Some((a, b)) = s.split_once(',') {
        Ok((parse_f32(a, ctx)?, parse_f32(b, ctx)?))
    } else {
        let v = parse_f32(s, ctx)?;
        Ok((v, v))
    }
}

fn parse_range_f32(s: &str, ctx: &str) -> Result<(f32, f32), String> {
    let (a, b) = s
        .split_once("..")
        .ok_or_else(|| format!("{ctx}: expected range 'lo..hi', got '{s}'"))?;
    Ok((parse_f32(a, ctx)?, parse_f32(b, ctx)?))
}

fn split_pos_kv<'a>(tokens: &[&'a str]) -> (Vec<&'a str>, Vec<(&'a str, &'a str)>) {
    let mut pos = Vec::new();
    let mut kv = Vec::new();
    for &t in tokens {
        if let Some((k, v)) = t.split_once('=') {
            kv.push((k, v));
        } else {
            pos.push(t);
        }
    }
    (pos, kv)
}

pub fn parse_dsl(src: &str) -> Result<GraphSpec, String> {
    let mut spec = GraphSpec {
        name: "material".to_string(),
        res: 512,
        tile_w: 2.0,
        tile_h: 2.0,
        depth: 0.12,
        wrap: WrapMode::XY,
        normal_conv: NormalConvention::OpenGL,
        seed: 42,
        stmts: Vec::new(),
        output: OutputSpec::default(),
        layout: Vec::new(),
    };

    let mut in_layout = false;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if in_layout {
            if line == "}" {
                in_layout = false;
                continue;
            }
            let cleaned = line.replace(',', " ");
            let parts: Vec<&str> = cleaned.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(format!(
                    "line {line_no}: layout entry must be '<node> <x>, <y>', got '{line}'"
                ));
            }
            let x = parse_f32(parts[1], &format!("line {line_no} layout x"))?;
            let y = parse_f32(parts[2], &format!("line {line_no} layout y"))?;
            spec.layout.push(LayoutEntry {
                node: parts[0].to_string(),
                x,
                y,
            });
            continue;
        }

        if line == "layout {" || line == "layout{" {
            in_layout = true;
            continue;
        }

        let ctx = format!("line {line_no}");

        // Header line: `bsub <name> ...`
        if line.starts_with("bsub ") || line == "bsub" {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let (pos, kv) = split_pos_kv(&tokens[1..]);
            if let Some(name) = pos.first() {
                spec.name = (*name).to_string();
            }
            for (k, v) in kv {
                match k {
                    "res" | "size" => spec.res = parse_usize(v, &ctx)?.clamp(16, 4096),
                    "tile" => {
                        let (tw, th) = parse_pair_f32(v, &ctx)?;
                        spec.tile_w = tw.max(0.01);
                        spec.tile_h = th.max(0.01);
                    }
                    "depth" => spec.depth = parse_f32(v, &ctx)?.max(0.0001),
                    "wrap" => {
                        spec.wrap = WrapMode::parse(v)
                            .ok_or_else(|| format!("{ctx}: invalid wrap '{v}'"))?;
                    }
                    "normal" => {
                        spec.normal_conv = NormalConvention::parse(v)
                            .ok_or_else(|| format!("{ctx}: invalid normal '{v}'"))?;
                    }
                    "seed" => spec.seed = parse_u64(v, &ctx)?,
                    _ => return Err(format!("{ctx}: unknown header key '{k}'")),
                }
            }
            continue;
        }

        // Output line: `out albedo=... height=... rough=... metal=... ao=...`
        if line.starts_with("out ") || line == "out" {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let (_, kv) = split_pos_kv(&tokens[1..]);
            for (k, v) in kv {
                let vr = ValRef::parse(v).map_err(|e| format!("{ctx}: {e}"))?;
                match k {
                    "albedo" | "basecolor" => spec.output.albedo = Some(vr),
                    "height" => spec.output.height = Some(vr),
                    "rough" | "roughness" => spec.output.rough = Some(vr),
                    "metal" | "metallic" => spec.output.metal = Some(vr),
                    "ao" => spec.output.ao = Some(vr),
                    _ => return Err(format!("{ctx}: unknown out channel '{k}'")),
                }
            }
            continue;
        }

        // Statement: `dst[, dst2] = <op> ...`
        let (lhs_raw, rhs_raw) = line
            .split_once('=')
            .ok_or_else(|| format!("{ctx}: expected assignment '<dst> = <op> ...'"))?;
        let lhs_parts: Vec<&str> = lhs_raw
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if lhs_parts.is_empty() || lhs_parts.len() > 2 {
            return Err(format!(
                "{ctx}: expected 1 or 2 destination names on left of '='"
            ));
        }
        let dst = lhs_parts[0].to_string();
        let mut dst2 = lhs_parts.get(1).map(|s| (*s).to_string());

        let rhs_tokens: Vec<&str> = rhs_raw.split_whitespace().collect();
        if rhs_tokens.is_empty() {
            return Err(format!("{ctx}: empty expression after '='"));
        }

        let op_name = rhs_tokens[0];
        let (pos, kv) = split_pos_kv(&rhs_tokens[1..]);
        let default_seed = spec.seed.wrapping_add((spec.stmts.len() as u64 + 1) * 1009);

        let op = match op_name {
            "const" | "fill" => {
                let tok = pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: const requires scalar or #hex"))?;
                match ValRef::parse(tok)? {
                    ValRef::Scalar(v) => Op::ConstGray(v),
                    ValRef::Color(c) => Op::ConstColor(c),
                    ValRef::Buf(b) => Op::Copy(b),
                }
            }
            "copy" => {
                let src = pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: copy requires source buffer"))?;
                Op::Copy((*src).to_string())
            }
            "tile_grid" | "tile" | "bricks" => {
                let mut rows = 6usize;
                let mut cols = 4usize;
                let mut stagger = 0.5f32;
                let mut gap = 0.02f32;
                let mut bevel = 0.03f32;
                let mut rand_h = 0.15f32;
                let mut tilt = 0.06f32;
                let mut seed = default_seed;
                for (k, v) in kv {
                    match k {
                        "rows" => rows = parse_usize(v, &ctx)?.max(1),
                        "cols" => cols = parse_usize(v, &ctx)?.max(1),
                        "stagger" => stagger = parse_f32(v, &ctx)?,
                        "gap" => gap = parse_f32(v, &ctx)?,
                        "bevel" | "bev" => bevel = parse_f32(v, &ctx)?,
                        "rand_h" => rand_h = parse_f32(v, &ctx)?,
                        "tilt" => tilt = parse_f32(v, &ctx)?,
                        "seed" => seed = parse_u64(v, &ctx)?,
                        "out_id" => dst2 = Some(v.to_string()),
                        _ => return Err(format!("{ctx}: unknown tile_grid arg '{k}'")),
                    }
                }
                Op::TileGrid {
                    rows,
                    cols,
                    stagger,
                    gap,
                    bevel,
                    rand_h,
                    tilt,
                    seed,
                }
            }
            "fbm" | "noise" | "perlin" => {
                let mut scale_x = 4.0f32;
                let mut scale_y = 4.0f32;
                let mut octaves = 4usize;
                let mut lacunarity = 2.0f32;
                let mut gain = 0.5f32;
                let mut ridged = false;
                let mut seed = default_seed;
                if let Some(p) = pos.first() {
                    let (sx, sy) = parse_pair_f32(p, &ctx)?;
                    scale_x = sx;
                    scale_y = sy;
                }
                for (k, v) in kv {
                    match k {
                        "scale" => {
                            let (sx, sy) = parse_pair_f32(v, &ctx)?;
                            scale_x = sx;
                            scale_y = sy;
                        }
                        "oct" | "octaves" => octaves = parse_usize(v, &ctx)?.clamp(1, 12),
                        "lac" | "lacunarity" => lacunarity = parse_f32(v, &ctx)?,
                        "gain" => gain = parse_f32(v, &ctx)?,
                        "ridge" | "ridged" => ridged = parse_bool(v, &ctx)?,
                        "seed" => seed = parse_u64(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown fbm arg '{k}'")),
                    }
                }
                Op::Fbm {
                    scale_x,
                    scale_y,
                    octaves,
                    lacunarity,
                    gain,
                    ridged,
                    seed,
                }
            }
            "voronoi" | "cells" => {
                let mut scale_x = 6.0f32;
                let mut scale_y = 6.0f32;
                let mut jitter = 0.9f32;
                let mut mode = VoronoiMode::F1;
                let mut seed = default_seed;
                if let Some(p) = pos.first() {
                    let (sx, sy) = parse_pair_f32(p, &ctx)?;
                    scale_x = sx;
                    scale_y = sy;
                }
                for (k, v) in kv {
                    match k {
                        "scale" => {
                            let (sx, sy) = parse_pair_f32(v, &ctx)?;
                            scale_x = sx;
                            scale_y = sy;
                        }
                        "jitter" => jitter = parse_f32(v, &ctx)?,
                        "mode" => {
                            mode = VoronoiMode::parse(v)
                                .ok_or_else(|| format!("{ctx}: invalid voronoi mode '{v}'"))?;
                        }
                        "seed" => seed = parse_u64(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown voronoi arg '{k}'")),
                    }
                }
                Op::Voronoi {
                    scale_x,
                    scale_y,
                    jitter,
                    mode,
                    seed,
                }
            }
            "blur" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: blur requires <src>"))?)
                .to_string();
                let mut rad = 2.0f32;
                let mut aniso = 0.0f32;
                let mut angle_deg = 0.0f32;
                for (k, v) in kv {
                    match k {
                        "rad" | "radius" => rad = parse_f32(v, &ctx)?,
                        "aniso" => aniso = parse_f32(v, &ctx)?,
                        "angle" => angle_deg = parse_f32(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown blur arg '{k}'")),
                    }
                }
                Op::Blur {
                    src,
                    rad,
                    aniso,
                    angle_deg,
                }
            }
            "slope_blur" | "sblur" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: slope_blur requires <src>"))?)
                .to_string();
                let mut by = pos.get(1).map(|s| (*s).to_string());
                let mut strength = 0.02f32;
                let mut samples = 8usize;
                let mut mode = SlopeBlurMode::Min;
                for (k, v) in kv {
                    match k {
                        "by" | "slope" => by = Some(v.to_string()),
                        "str" | "strength" => strength = parse_f32(v, &ctx)?,
                        "samples" => samples = parse_usize(v, &ctx)?.clamp(1, 32),
                        "mode" => {
                            mode = SlopeBlurMode::parse(v)
                                .ok_or_else(|| format!("{ctx}: invalid slope_blur mode '{v}'"))?;
                        }
                        _ => return Err(format!("{ctx}: unknown slope_blur arg '{k}'")),
                    }
                }
                let by = by.ok_or_else(|| format!("{ctx}: slope_blur requires by=<guide>"))?;
                Op::SlopeBlur {
                    src,
                    by,
                    strength,
                    samples,
                    mode,
                }
            }
            "warp" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: warp requires <src>"))?)
                .to_string();
                let mut by = pos.get(1).map(|s| (*s).to_string());
                let mut strength = 0.05f32;
                for (k, v) in kv {
                    match k {
                        "by" => by = Some(v.to_string()),
                        "str" | "strength" => strength = parse_f32(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown warp arg '{k}'")),
                    }
                }
                let by = by.ok_or_else(|| format!("{ctx}: warp requires by=<guide>"))?;
                Op::Warp { src, by, strength }
            }
            "levels" | "remap" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: levels requires <src>"))?)
                .to_string();
                let mut in_lo = 0.0f32;
                let mut in_hi = 1.0f32;
                let mut out_lo = 0.0f32;
                let mut out_hi = 1.0f32;
                let mut gamma = 1.0f32;
                for (k, v) in kv {
                    match k {
                        "in" => {
                            let (a, b) = parse_range_f32(v, &ctx)?;
                            in_lo = a;
                            in_hi = b;
                        }
                        "out" => {
                            let (a, b) = parse_range_f32(v, &ctx)?;
                            out_lo = a;
                            out_hi = b;
                        }
                        "gamma" => gamma = parse_f32(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown levels arg '{k}'")),
                    }
                }
                Op::Levels {
                    src,
                    in_lo,
                    in_hi,
                    out_lo,
                    out_hi,
                    gamma,
                }
            }
            "hist_scan" | "hscan" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: hist_scan requires <src>"))?)
                .to_string();
                let mut pos_v = 0.5f32;
                let mut contrast = 0.5f32;
                for (k, v) in kv {
                    match k {
                        "pos" => pos_v = parse_f32(v, &ctx)?,
                        "contrast" => contrast = parse_f32(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown hist_scan arg '{k}'")),
                    }
                }
                Op::HistScan {
                    src,
                    pos: pos_v,
                    contrast,
                }
            }
            "invert" | "inv" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: invert requires <src>"))?)
                .to_string();
                Op::Invert { src }
            }
            "blend" => {
                if pos.len() < 2 {
                    return Err(format!("{ctx}: blend requires <a> <b>"));
                }
                let a = ValRef::parse(pos[0]).map_err(|e| format!("{ctx}: {e}"))?;
                let b = ValRef::parse(pos[1]).map_err(|e| format!("{ctx}: {e}"))?;
                let mut mode = BlendMode::Copy;
                let mut strength = 1.0f32;
                let mut mask = None;
                for (k, v) in kv {
                    match k {
                        "mode" => {
                            mode = BlendMode::parse(v)
                                .ok_or_else(|| format!("{ctx}: invalid blend mode '{v}'"))?;
                        }
                        "str" | "strength" | "opacity" => strength = parse_f32(v, &ctx)?,
                        "mask" => mask = Some(v.to_string()),
                        _ => return Err(format!("{ctx}: unknown blend arg '{k}'")),
                    }
                }
                Op::Blend {
                    a,
                    b,
                    mode,
                    strength,
                    mask,
                }
            }
            "height_blend" | "hblend" => {
                if pos.len() < 2 {
                    return Err(format!("{ctx}: height_blend requires <bot> <top>"));
                }
                let bot = pos[0].to_string();
                let top = pos[1].to_string();
                let mut offset = 0.0f32;
                let mut contrast = 0.65f32;
                for (k, v) in kv {
                    match k {
                        "offset" => offset = parse_f32(v, &ctx)?,
                        "contrast" => contrast = parse_f32(v, &ctx)?,
                        "out_mask" => dst2 = Some(v.to_string()),
                        _ => return Err(format!("{ctx}: unknown height_blend arg '{k}'")),
                    }
                }
                Op::HeightBlend {
                    bot,
                    top,
                    offset,
                    contrast,
                }
            }
            "mix" | "lerp" => {
                if pos.len() < 2 {
                    return Err(format!("{ctx}: mix requires <a> <b> by=<mask>"));
                }
                let a = ValRef::parse(pos[0]).map_err(|e| format!("{ctx}: {e}"))?;
                let b = ValRef::parse(pos[1]).map_err(|e| format!("{ctx}: {e}"))?;
                let mut by = pos.get(2).map(|s| (*s).to_string());
                for (k, v) in kv {
                    match k {
                        "by" | "mask" | "fac" => by = Some(v.to_string()),
                        _ => return Err(format!("{ctx}: unknown mix arg '{k}'")),
                    }
                }
                let by = by.ok_or_else(|| format!("{ctx}: mix requires by=<mask>"))?;
                Op::Mix { a, b, by }
            }
            "grad_map" | "gmap" => {
                if pos.len() < 2 {
                    return Err(format!("{ctx}: grad_map requires <src> and color stops"));
                }
                let src = pos[0].to_string();
                let raw_stops = &pos[1..];
                let mut stops = Vec::with_capacity(raw_stops.len());
                let n = raw_stops.len();
                for (si, tok) in raw_stops.iter().enumerate() {
                    if let Some((col_s, p_s)) = tok.split_once('@') {
                        let col = parse_hex_linear(col_s).map_err(|e| format!("{ctx}: {e}"))?;
                        let p = parse_f32(p_s, &ctx)?.clamp(0.0, 1.0);
                        stops.push((p, col));
                    } else {
                        let col = parse_hex_linear(tok).map_err(|e| format!("{ctx}: {e}"))?;
                        let p = if n <= 1 {
                            0.0
                        } else {
                            si as f32 / (n - 1) as f32
                        };
                        stops.push((p, col));
                    }
                }
                Op::GradMap { src, stops }
            }
            "curvature" | "curv" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: curvature requires <src>"))?)
                .to_string();
                let mut rad = 2.5f32;
                let mut strength = 1.0f32;
                for (k, v) in kv {
                    match k {
                        "rad" | "radius" => rad = parse_f32(v, &ctx)?,
                        "str" | "strength" => strength = parse_f32(v, &ctx)?,
                        _ => return Err(format!("{ctx}: unknown curvature arg '{k}'")),
                    }
                }
                Op::Curvature { src, rad, strength }
            }
            "hbao" | "ao" => {
                let src = (*pos
                    .first()
                    .ok_or_else(|| format!("{ctx}: hbao requires <src>"))?)
                .to_string();
                let mut rad = 0.08f32;
                let mut strength = 1.2f32;
                let mut dirs = 8usize;
                for (k, v) in kv {
                    match k {
                        "rad" | "radius" => rad = parse_f32(v, &ctx)?,
                        "str" | "strength" => strength = parse_f32(v, &ctx)?,
                        "dirs" => dirs = parse_usize(v, &ctx)?.clamp(4, 32),
                        _ => return Err(format!("{ctx}: unknown hbao arg '{k}'")),
                    }
                }
                Op::Hbao {
                    src,
                    rad,
                    strength,
                    dirs,
                }
            }
            // Shorthand literal or buffer copy: `x = 0.5`, `c = #ff00aa`, `y = x`
            other if rhs_tokens.len() == 1 => match ValRef::parse(other)? {
                ValRef::Scalar(v) => Op::ConstGray(v),
                ValRef::Color(c) => Op::ConstColor(c),
                ValRef::Buf(b) => Op::Copy(b),
            },
            unknown => return Err(format!("{ctx}: unknown op '{unknown}'")),
        };

        spec.stmts.push(Stmt {
            line: line_no,
            dst,
            dst2,
            op,
        });
    }

    if in_layout {
        return Err("unclosed 'layout {' block".into());
    }

    Ok(spec)
}

fn fmt_f32(v: f32) -> String {
    let rounded = (v * 10000.0).round() / 10000.0;
    let s = format!("{rounded:.4}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn format_dsl(spec: &GraphSpec) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "bsub {} res={} tile={},{} depth={} wrap={} normal={} seed={}",
        spec.name,
        spec.res,
        fmt_f32(spec.tile_w),
        fmt_f32(spec.tile_h),
        fmt_f32(spec.depth),
        spec.wrap.as_str(),
        spec.normal_conv.as_str(),
        spec.seed
    );
    out.push('\n');

    for st in &spec.stmts {
        let lhs = match &st.dst2 {
            Some(d2) => format!("{}, {}", st.dst, d2),
            None => st.dst.clone(),
        };
        let rhs = match &st.op {
            Op::ConstGray(v) => format!("const {}", fmt_f32(*v)),
            Op::ConstColor(c) => format!("const {}", format_hex_linear(*c)),
            Op::Copy(s) => format!("copy {s}"),
            Op::TileGrid {
                rows,
                cols,
                stagger,
                gap,
                bevel,
                rand_h,
                tilt,
                seed,
            } => format!(
                "tile_grid rows={rows} cols={cols} stagger={} gap={} bevel={} rand_h={} tilt={} seed={seed}",
                fmt_f32(*stagger),
                fmt_f32(*gap),
                fmt_f32(*bevel),
                fmt_f32(*rand_h),
                fmt_f32(*tilt)
            ),
            Op::Fbm {
                scale_x,
                scale_y,
                octaves,
                lacunarity,
                gain,
                ridged,
                seed,
            } => format!(
                "fbm scale={},{} oct={octaves} lac={} gain={} ridge={} seed={seed}",
                fmt_f32(*scale_x),
                fmt_f32(*scale_y),
                fmt_f32(*lacunarity),
                fmt_f32(*gain),
                if *ridged { 1 } else { 0 }
            ),
            Op::Voronoi {
                scale_x,
                scale_y,
                jitter,
                mode,
                seed,
            } => format!(
                "voronoi scale={},{} jitter={} mode={} seed={seed}",
                fmt_f32(*scale_x),
                fmt_f32(*scale_y),
                fmt_f32(*jitter),
                mode.as_str()
            ),
            Op::Blur {
                src,
                rad,
                aniso,
                angle_deg,
            } => format!(
                "blur {src} rad={} aniso={} angle={}",
                fmt_f32(*rad),
                fmt_f32(*aniso),
                fmt_f32(*angle_deg)
            ),
            Op::SlopeBlur {
                src,
                by,
                strength,
                samples,
                mode,
            } => format!(
                "slope_blur {src} by={by} str={} samples={samples} mode={}",
                fmt_f32(*strength),
                mode.as_str()
            ),
            Op::Warp { src, by, strength } => {
                format!("warp {src} by={by} str={}", fmt_f32(*strength))
            }
            Op::Levels {
                src,
                in_lo,
                in_hi,
                out_lo,
                out_hi,
                gamma,
            } => format!(
                "levels {src} in={}..{} out={}..{} gamma={}",
                fmt_f32(*in_lo),
                fmt_f32(*in_hi),
                fmt_f32(*out_lo),
                fmt_f32(*out_hi),
                fmt_f32(*gamma)
            ),
            Op::HistScan { src, pos, contrast } => {
                format!("hist_scan {src} pos={} contrast={}", fmt_f32(*pos), fmt_f32(*contrast))
            }
            Op::Invert { src } => format!("invert {src}"),
            Op::Blend {
                a,
                b,
                mode,
                strength,
                mask,
            } => {
                let mut s = format!(
                    "blend {} {} mode={} str={}",
                    a.format(),
                    b.format(),
                    mode.as_str(),
                    fmt_f32(*strength)
                );
                if let Some(m) = mask {
                    let _ = write!(s, " mask={m}");
                }
                s
            }
            Op::HeightBlend {
                bot,
                top,
                offset,
                contrast,
            } => format!(
                "height_blend {bot} {top} offset={} contrast={}",
                fmt_f32(*offset),
                fmt_f32(*contrast)
            ),
            Op::Mix { a, b, by } => format!("mix {} {} by={by}", a.format(), b.format()),
            Op::GradMap { src, stops } => {
                let mut s = format!("grad_map {src}");
                for &(p, c) in stops {
                    let _ = write!(s, " {}@{}", format_hex_linear(c), fmt_f32(p));
                }
                s
            }
            Op::Curvature { src, rad, strength } => {
                format!("curvature {src} rad={} str={}", fmt_f32(*rad), fmt_f32(*strength))
            }
            Op::Hbao {
                src,
                rad,
                strength,
                dirs,
            } => format!(
                "hbao {src} rad={} str={} dirs={dirs}",
                fmt_f32(*rad),
                fmt_f32(*strength)
            ),
        };
        let _ = writeln!(out, "{lhs} = {rhs}");
    }

    out.push('\n');
    let mut out_parts = Vec::new();
    if let Some(v) = &spec.output.albedo {
        out_parts.push(format!("albedo={}", v.format()));
    }
    if let Some(v) = &spec.output.height {
        out_parts.push(format!("height={}", v.format()));
    }
    if let Some(v) = &spec.output.rough {
        out_parts.push(format!("rough={}", v.format()));
    }
    if let Some(v) = &spec.output.metal {
        out_parts.push(format!("metal={}", v.format()));
    }
    if let Some(v) = &spec.output.ao {
        out_parts.push(format!("ao={}", v.format()));
    }
    let _ = writeln!(out, "out {}", out_parts.join(" "));

    if !spec.layout.is_empty() {
        out.push_str("\nlayout {\n");
        for e in &spec.layout {
            let _ = writeln!(out, "  {} {}, {}", e.node, fmt_f32(e.x), fmt_f32(e.y));
        }
        out.push_str("}\n");
    }

    out
}
