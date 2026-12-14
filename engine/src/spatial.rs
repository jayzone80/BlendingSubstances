//! Multi-threaded Rust `.bsub3d` Spatial Layer Stack Compositor.
//!
//! Composites unlimited Fill / Adjust / Decal layers with neutral 3D Volumes
//! (`+ Add` / `- Sub`, inward per-layer feather, `Apply Scale`-safe), smart surface Masks
//! (`edge_wear`, `cavity`, `convexity`, `slope`, `height`, `noise`, `grunge`, `tex`),
//! layer-level Blend Modes, Height Blending, and decoupled Triplanar / Cylindrical / UV
//! projections directly into 4 lightweight PBR textures (`Albedo`, `Roughness`, `Metallic`, `Normal`)
//! for a 6-node `Principled BSDF` in Blender.

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::buffer::{linear_to_srgb_f32, srgb_to_linear_f32, thread_count, GrayBuf, WrapMode};
use crate::cache::PbrMaps;
use crate::ops::generators::{gen_grunge, GrungeStyle};
use crate::png::{encode_gray8, encode_rgb};
use crate::spatial_mesh::{
    bake_mesh_geometry, v3_cross, v3_dot, v3_len, v3_mul, v3_norm, SpatialMeshBake,
};

// ---------------------------------------------------------------------------
// Material Tile Cache
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct MaterialTile {
    pub w: usize,
    pub h: usize,
    pub tile_w: f32,
    pub tile_h: f32,
    /// Linear RGBA (`a` used for decal transparency).
    pub albedo: Vec<[f32; 4]>,
    /// Tangent-space unit normal `(tx, ty, tz)` OpenGL (+Y up).
    pub normal: Vec<[f32; 3]>,
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
    pub height: Vec<f32>,
    pub ao: Vec<f32>,
}

#[derive(Clone, Copy)]
struct SampledPbr {
    albedo: [f32; 4],
    normal_ts: [f32; 3],
    rough: f32,
    metal: f32,
    height: f32,
    ao: f32,
}

impl MaterialTile {
    pub fn from_pbr_output(pbr: &PbrMaps, tile_w: f32, tile_h: f32) -> Self {
        let w = pbr.width;
        let h = pbr.height;
        let n = w * h;
        let mut albedo = Vec::with_capacity(n);
        for i in 0..n {
            let c = pbr.albedo[i];
            albedo.push([c[0], c[1], c[2], 1.0]);
        }
        Self {
            w,
            h,
            tile_w: tile_w.max(1e-4),
            tile_h: tile_h.max(1e-4),
            albedo,
            normal: pbr.normal.clone(),
            roughness: pbr.roughness.clone(),
            metallic: pbr.metallic.clone(),
            height: pbr.height_map.clone(),
            ao: pbr.ao.clone(),
        }
    }

    /// Build a `MaterialTile` from flat RGBA float arrays (top-down or bottom-up; `flip_y=true` for Blender Image.pixels).
    pub fn from_raw_maps(
        w: usize,
        h: usize,
        tile_w: f32,
        tile_h: f32,
        albedo_rgba: &[f32],
        albedo_is_srgb: bool,
        rough_f: Option<&[f32]>,
        metal_f: Option<&[f32]>,
        normal_rgb: Option<&[f32]>,
        height_f: Option<&[f32]>,
        default_rough: f32,
        default_metal: f32,
        flip_y: bool,
    ) -> Result<Self, String> {
        let n = w * h;
        if n == 0 || albedo_rgba.len() != n * 4 {
            return Err("invalid albedo_rgba dimensions".into());
        }
        let mut albedo = vec![[0.5, 0.5, 0.5, 1.0]; n];
        let mut normal = vec![[0.0, 0.0, 1.0]; n];
        let mut roughness = vec![default_rough; n];
        let mut metallic = vec![default_metal; n];
        let mut height = vec![0.5; n];
        let ao = vec![1.0; n];

        for y in 0..h {
            let sy = if flip_y { h - 1 - y } else { y };
            for x in 0..w {
                let dst = y * w + x;
                let src = sy * w + x;
                let s4 = src * 4;
                let (r, g, b, a) = (
                    albedo_rgba[s4],
                    albedo_rgba[s4 + 1],
                    albedo_rgba[s4 + 2],
                    albedo_rgba[s4 + 3],
                );
                albedo[dst] = if albedo_is_srgb {
                    [
                        srgb_to_linear_f32(r),
                        srgb_to_linear_f32(g),
                        srgb_to_linear_f32(b),
                        a.clamp(0.0, 1.0),
                    ]
                } else {
                    [r.max(0.0), g.max(0.0), b.max(0.0), a.clamp(0.0, 1.0)]
                };
                if let Some(rf) = rough_f {
                    if src < rf.len() {
                        roughness[dst] = rf[src].clamp(0.0, 1.0);
                    }
                }
                if let Some(mf) = metal_f {
                    if src < mf.len() {
                        metallic[dst] = mf[src].clamp(0.0, 1.0);
                    }
                }
                if let Some(hf) = height_f {
                    if src < hf.len() {
                        height[dst] = hf[src].clamp(0.0, 1.0);
                    }
                }
                if let Some(nf) = normal_rgb {
                    let s3 = src * 3;
                    if s3 + 2 < nf.len() {
                        let nx = nf[s3] * 2.0 - 1.0;
                        let ny = nf[s3 + 1] * 2.0 - 1.0;
                        let nz = (nf[s3 + 2] * 2.0 - 1.0).max(0.05);
                        normal[dst] = v3_norm([nx, ny, nz]);
                    }
                }
            }
        }
        Ok(Self {
            w,
            h,
            tile_w: tile_w.max(1e-4),
            tile_h: tile_h.max(1e-4),
            albedo,
            normal,
            roughness,
            metallic,
            height,
            ao,
        })
    }

    #[inline]
    fn sample(&self, u: f32, v: f32, wrap: bool) -> SampledPbr {
        let wf = self.w as f32;
        let hf = self.h as f32;
        // Internal tile storage is top-down (`y=0` is `v=1`), so flip v when sampling standard UV (`v=0` bottom).
        let (fu, fv) = if wrap {
            (u.rem_euclid(1.0) * wf - 0.5, (1.0 - v.rem_euclid(1.0)) * hf - 0.5)
        } else {
            (
                u.clamp(0.0, 1.0) * (wf - 1.0),
                (1.0 - v.clamp(0.0, 1.0)) * (hf - 1.0),
            )
        };
        let x0_i = fu.floor() as i32;
        let y0_i = fv.floor() as i32;
        let tx = fu - x0_i as f32;
        let ty = fv - y0_i as f32;

        let idx = |xi: i32, yi: i32| -> usize {
            let x = if wrap {
                xi.rem_euclid(self.w as i32) as usize
            } else {
                xi.clamp(0, self.w as i32 - 1) as usize
            };
            let y = if wrap {
                yi.rem_euclid(self.h as i32) as usize
            } else {
                yi.clamp(0, self.h as i32 - 1) as usize
            };
            y * self.w + x
        };

        let i00 = idx(x0_i, y0_i);
        let i10 = idx(x0_i + 1, y0_i);
        let i01 = idx(x0_i, y0_i + 1);
        let i11 = idx(x0_i + 1, y0_i + 1);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let a00 = self.albedo[i00];
        let a10 = self.albedo[i10];
        let a01 = self.albedo[i01];
        let a11 = self.albedo[i11];
        let albedo = [
            a00[0] * w00 + a10[0] * w10 + a01[0] * w01 + a11[0] * w11,
            a00[1] * w00 + a10[1] * w10 + a01[1] * w01 + a11[1] * w11,
            a00[2] * w00 + a10[2] * w10 + a01[2] * w01 + a11[2] * w11,
            a00[3] * w00 + a10[3] * w10 + a01[3] * w01 + a11[3] * w11,
        ];

        let n00 = self.normal[i00];
        let n10 = self.normal[i10];
        let n01 = self.normal[i01];
        let n11 = self.normal[i11];
        let normal_ts = v3_norm([
            n00[0] * w00 + n10[0] * w10 + n01[0] * w01 + n11[0] * w11,
            n00[1] * w00 + n10[1] * w10 + n01[1] * w01 + n11[1] * w11,
            n00[2] * w00 + n10[2] * w10 + n01[2] * w01 + n11[2] * w11,
        ]);

        let rough = self.roughness[i00] * w00
            + self.roughness[i10] * w10
            + self.roughness[i01] * w01
            + self.roughness[i11] * w11;
        let metal = self.metallic[i00] * w00
            + self.metallic[i10] * w10
            + self.metallic[i01] * w01
            + self.metallic[i11] * w11;
        let height = self.height[i00] * w00
            + self.height[i10] * w10
            + self.height[i01] * w01
            + self.height[i11] * w11;
        let ao = self.ao[i00] * w00 + self.ao[i10] * w10 + self.ao[i01] * w01 + self.ao[i11] * w11;

        SampledPbr {
            albedo,
            normal_ts,
            rough,
            metal,
            height,
            ao,
        }
    }

    #[inline]
    fn sample_channel(&self, u: f32, v: f32, ch: u8) -> f32 {
        let s = self.sample(u, v, true);
        match ch {
            0 => s.height,
            1 => s.rough,
            2 => s.metal,
            3 => s.ao,
            _ => 0.2126 * s.albedo[0] + 0.7152 * s.albedo[1] + 0.0722 * s.albedo[2],
        }
    }
}

// ---------------------------------------------------------------------------
// Fast 3D World-Space Value/Gradient FBM Noise (Zero Dependencies)
// ---------------------------------------------------------------------------

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add((iz as u32).wrapping_mul(2_147_483_647));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 * (1.0 / 16_777_215.0)
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn noise3d(p: [f32; 3]) -> f32 {
    let ix = p[0].floor() as i32;
    let iy = p[1].floor() as i32;
    let iz = p[2].floor() as i32;
    let fx = smooth(p[0] - ix as f32);
    let fy = smooth(p[1] - iy as f32);
    let fz = smooth(p[2] - iz as f32);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;

    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

fn fbm3d(p: [f32; 3], scale: f32, octaves: usize) -> f32 {
    let oct = octaves.clamp(1, 6);
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = scale;
    for _ in 0..oct {
        sum += amp * noise3d([p[0] * freq, p[1] * freq, p[2] * freq]);
        norm += amp;
        amp *= 0.5;
        freq *= 2.02;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.5
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sample_gray_triplanar(g: &GrayBuf, pos: [f32; 3], norm: [f32; 3], tile: f32, blend: f32) -> f32 {
    let inv_t = 1.0 / tile.max(1e-4);
    let sharp = (1.0 / blend.max(0.05)).clamp(1.0, 24.0);
    let mut wx = norm[0].abs().powf(sharp);
    let mut wy = norm[1].abs().powf(sharp);
    let mut wz = norm[2].abs().powf(sharp);
    let ws = (wx + wy + wz).max(1e-6);
    wx /= ws;
    wy /= ws;
    wz /= ws;

    let sample_uv = |u: f32, v: f32| -> f32 {
        let fu = u.rem_euclid(1.0) * g.w as f32 - 0.5;
        let fv = (1.0 - v.rem_euclid(1.0)) * g.h as f32 - 0.5;
        let x0 = fu.floor() as i32;
        let y0 = fv.floor() as i32;
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let v00 = g.get_wrapped(x0, y0, WrapMode::XY);
        let v10 = g.get_wrapped(x0 + 1, y0, WrapMode::XY);
        let v01 = g.get_wrapped(x0, y0 + 1, WrapMode::XY);
        let v11 = g.get_wrapped(x0 + 1, y0 + 1, WrapMode::XY);
        (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
    };

    let sx = sample_uv(pos[1] * inv_t, pos[2] * inv_t);
    let sy = sample_uv(pos[0] * inv_t, pos[2] * inv_t);
    let sz = sample_uv(pos[0] * inv_t, pos[1] * inv_t);
    sx * wx + sy * wy + sz * wz
}

// ---------------------------------------------------------------------------
// Blend Modes & HSV Math
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    Normal,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    Add,
    Darken,
    Lighten,
}

impl BlendMode {
    fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "multiply" => Self::Multiply,
            "screen" => Self::Screen,
            "overlay" => Self::Overlay,
            "soft_light" | "softlight" => Self::SoftLight,
            "add" => Self::Add,
            "darken" => Self::Darken,
            "lighten" => Self::Lighten,
            _ => Self::Normal,
        }
    }

    #[inline]
    fn blend_channel(self, base: f32, top: f32) -> f32 {
        match self {
            Self::Normal => top,
            Self::Multiply => base * top,
            Self::Screen => 1.0 - (1.0 - base) * (1.0 - top),
            Self::Overlay => {
                if base < 0.5 {
                    2.0 * base * top
                } else {
                    1.0 - 2.0 * (1.0 - base) * (1.0 - top)
                }
            }
            Self::SoftLight => (1.0 - 2.0 * top) * base * base + 2.0 * top * base,
            Self::Add => (base + top).min(1.0),
            Self::Darken => base.min(top),
            Self::Lighten => base.max(top),
        }
    }
}

#[inline]
fn rgb_to_hsv(c: [f32; 3]) -> [f32; 3] {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let d = max - min;
    let s = if max > 1e-6 { d / max } else { 0.0 };
    let h = if d < 1e-6 {
        0.0
    } else if max == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0) / 6.0
    } else if max == c[1] {
        ((c[2] - c[0]) / d + 2.0) / 6.0
    } else {
        ((c[0] - c[1]) / d + 4.0) / 6.0
    };
    [h, s, max]
}

#[inline]
fn hsv_to_rgb(hsv: [f32; 3]) -> [f32; 3] {
    let h = hsv[0].rem_euclid(1.0) * 6.0;
    let s = hsv[1].clamp(0.0, 2.0);
    let v = hsv[2].max(0.0);
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s).max(0.0);
    let q = v * (1.0 - s * f).max(0.0);
    let t = v * (1.0 - s * (1.0 - f)).max(0.0);
    match i % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

// ---------------------------------------------------------------------------
// Spatial Program IR (Parsed from flat normalized program string)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum VolShape {
    Box,
    Sphere,
    Cylinder,
    Capsule,
    Plane,
}

#[derive(Clone, Copy)]
struct VolumeDef {
    shape: VolShape,
    /// Inverse of effective world transform (`scale * empty_display_size` baked in!) -> maps world pos into `[-1, +1]^3`.
    inv_mat: [f32; 16],
    /// Exact world half-extents `(hx, hy, hz)` in meters (`|scale * display_size|`).
    half_ext: [f32; 3],
    /// Orthonormal world-to-local rotation + translation ONLY (NO scale!) for decoupled cylindrical projection.
    ortho_inv: [f32; 16],
    default_feather: f32,
    invert: bool,
    noise: f32,
    noise_scale: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoolOp {
    Add,
    Sub,
    Int,
}

#[derive(Clone, Copy)]
struct VolRef {
    vol_idx: usize,
    op: BoolOp,
    invert: bool,
    feather: f32,
}

#[derive(Clone)]
enum MaskKind {
    EdgeWear { contrast: f32, bias: f32 },
    Cavity { contrast: f32, bias: f32 },
    Convexity { contrast: f32, bias: f32 },
    Slope { min_v: f32, max_v: f32 },
    Height { min_v: f32, max_v: f32 },
    Noise { scale: f32, detail: usize, contrast: f32, bias: f32 },
    Grunge { grunge_idx: usize, tile: f32, blend: f32, contrast: f32, bias: f32 },
    Tex { tile_key: String, ch: u8, tile: f32, blend: f32, contrast: f32, bias: f32 },
}

#[derive(Clone)]
struct MaskTerm {
    op: BoolOp,
    weight: f32,
    out_min: f32,
    out_max: f32,
    invert: bool,
    kind: MaskKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjMode {
    Triplanar,
    Cylindrical,
    Uv,
}

#[derive(Clone)]
enum LayerContent {
    Fill {
        tile_key: String,
        solid: Option<([f32; 3], f32, f32)>,
        blend_mode: BlendMode,
        proj: ProjMode,
        axis: u8, // 0=x, 1=y, 2=z
        proj_vol_idx: Option<usize>,
        scale: f32,
        blend: f32,
        bump: f32,
        height_blend: f32,
        height_offset: f32,
    },
    Adjust {
        hue: f32,
        sat: f32,
        val: f32,
        rough_add: f32,
        rough_mul: f32,
        metal_add: f32,
    },
    Decal {
        tile_key: String,
        rect: [f32; 4],
        inv_mat: [f32; 16],
        fwd_world: [f32; 3],
        cos_cutoff: f32,
        rough_override: f32,
        metal_override: f32,
        bump_height: f32,
        wear: f32,
        wear_scale: f32,
        alpha_mode: u8, // 0=alpha, 1=height, 2=luma, 3=inv_luma
    },
}

#[derive(Clone)]
struct SpatialLayer {
    influence: f32,
    meshes: Vec<u16>,
    volumes: Vec<VolRef>,
    masks: Vec<MaskTerm>,
    content: LayerContent,
}

struct SpatialProgram {
    contact_ao: f32,
    volumes: Vec<VolumeDef>,
    layers: Vec<SpatialLayer>,
}

// ---------------------------------------------------------------------------
// Matrix helpers (row-major 4x4)
// ---------------------------------------------------------------------------

#[inline]
fn mul_m4_pt(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

fn parse_f32_list(s: &str) -> Vec<f32> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .filter_map(|x| x.trim().parse::<f32>().ok())
        .collect()
}

fn parse_m16(s: &str) -> [f32; 16] {
    let v = parse_f32_list(s);
    let mut out = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    for i in 0..16.min(v.len()) {
        out[i] = v[i];
    }
    out
}

fn parse_kv_line(line: &str) -> (&str, HashMap<&str, &str>) {
    let mut parts = line.split('\t');
    let head = parts.next().unwrap_or("");
    let mut kv = HashMap::new();
    for tok in parts {
        if let Some((k, v)) = tok.split_once('=') {
            kv.insert(k, v);
        }
    }
    (head, kv)
}

fn parse_op(s: &str) -> BoolOp {
    match s.to_ascii_lowercase().as_str() {
        "subtract" | "sub" | "-" => BoolOp::Sub,
        "intersect" | "int" | "*" => BoolOp::Int,
        _ => BoolOp::Add,
    }
}

fn parse_f(kv: &HashMap<&str, &str>, k: &str, d: f32) -> f32 {
    kv.get(k).and_then(|v| v.parse::<f32>().ok()).unwrap_or(d)
}

fn parse_u(kv: &HashMap<&str, &str>, k: &str, d: usize) -> usize {
    kv.get(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(d)
}

// ---------------------------------------------------------------------------
// Volume SDF, Triplanar & Cylindrical Samplers
// ---------------------------------------------------------------------------

#[inline]
fn eval_volume_sdf(vol: &VolumeDef, pos: [f32; 3], feather: f32, extra_invert: bool) -> f32 {
    let p = mul_m4_pt(&vol.inv_mat, pos);
    let hx = vol.half_ext[0].max(1e-4);
    let hy = vol.half_ext[1].max(1e-4);
    let hz = vol.half_ext[2].max(1e-4);
    let avg_h = (hx + hy + hz) / 3.0;

    let mut sdf = match vol.shape {
        VolShape::Box => {
            let dx = (p[0].abs() - 1.0) * hx;
            let dy = (p[1].abs() - 1.0) * hy;
            let dz = (p[2].abs() - 1.0) * hz;
            dx.max(dy).max(dz)
        }
        VolShape::Sphere => (v3_len(p) - 1.0) * avg_h,
        VolShape::Cylinder => {
            let dr = (p[0].hypot(p[1]) - 1.0) * (0.5 * (hx + hy));
            let dz = (p[2].abs() - 1.0) * hz;
            dr.max(dz)
        }
        VolShape::Capsule => {
            let r_xy = 0.5 * (hx + hy);
            let half_seg = (hz - r_xy).max(0.0);
            let lz_m = p[2] * hz;
            let clamped_z = lz_m.clamp(-half_seg, half_seg);
            let dx = p[0] * hx;
            let dy = p[1] * hy;
            let dz = lz_m - clamped_z;
            (dx * dx + dy * dy + dz * dz).sqrt() - r_xy
        }
        VolShape::Plane => -p[2] * hz,
    };

    if vol.noise > 1e-4 {
        let n = fbm3d(pos, vol.noise_scale, 4) * 2.0 - 1.0;
        sdf += n * vol.noise * avg_h;
    }

    // Strictly inward feather: outside wireframe (sdf >= 0) -> 0.0, inside by feather -> 1.0!
    let f = feather.max(1e-5);
    let mut m = 1.0 - smoothstep(-f, 0.0, sdf);
    if vol.invert ^ extra_invert {
        m = 1.0 - m;
    }
    m
}

/// Reorient a tangent-space normal `(tx, ty, tz)` onto an explicit world-space `(T, B, N)` basis.
#[inline]
fn ts_to_world(ts: [f32; 3], t: [f32; 3], b: [f32; 3], n: [f32; 3], bump_str: f32) -> [f32; 3] {
    let tx = ts[0] * bump_str;
    let ty = ts[1] * bump_str;
    let tz = ts[2].max(0.05);
    v3_norm([
        t[0] * tx + b[0] * ty + n[0] * tz,
        t[1] * tx + b[1] * ty + n[1] * tz,
        t[2] * tx + b[2] * ty + n[2] * tz,
    ])
}

fn sample_tile_triplanar(
    tile: &MaterialTile,
    pos: [f32; 3],
    wnorm: [f32; 3],
    scale: f32,
    blend: f32,
    bump_str: f32,
) -> ([f32; 4], [f32; 3], f32, f32, f32, f32) {
    let sx = scale / tile.tile_w;
    let sy = scale / tile.tile_h;
    let sharp = (1.0 / blend.max(0.05)).clamp(1.0, 24.0);
    let mut wx = wnorm[0].abs().powf(sharp);
    let mut wy = wnorm[1].abs().powf(sharp);
    let mut wz = wnorm[2].abs().powf(sharp);
    let ws = (wx + wy + wz).max(1e-6);
    wx /= ws;
    wy /= ws;
    wz /= ws;

    let px = tile.sample(pos[1] * sx, pos[2] * sy, true);
    let py = tile.sample(pos[0] * sx, pos[2] * sy, true);
    let pz = tile.sample(pos[0] * sx, pos[1] * sy, true);

    let albedo = [
        px.albedo[0] * wx + py.albedo[0] * wy + pz.albedo[0] * wz,
        px.albedo[1] * wx + py.albedo[1] * wy + pz.albedo[1] * wz,
        px.albedo[2] * wx + py.albedo[2] * wy + pz.albedo[2] * wz,
        px.albedo[3] * wx + py.albedo[3] * wy + pz.albedo[3] * wz,
    ];
    let rough = px.rough * wx + py.rough * wy + pz.rough * wz;
    let metal = px.metal * wx + py.metal * wy + pz.metal * wz;
    let height = px.height * wx + py.height * wy + pz.height * wz;
    let ao = px.ao * wx + py.ao * wy + pz.ao * wz;

    // Whiteout triplanar normal blending in world space
    let sign_x = if wnorm[0] >= 0.0 { 1.0 } else { -1.0 };
    let sign_y = if wnorm[1] >= 0.0 { 1.0 } else { -1.0 };
    let sign_z = if wnorm[2] >= 0.0 { 1.0 } else { -1.0 };

    let nx_w = [
        wnorm[0] + px.normal_ts[2] * sign_x * 0.0,
        wnorm[1] + px.normal_ts[0] * bump_str * sign_x,
        wnorm[2] + px.normal_ts[1] * bump_str,
    ];
    let ny_w = [
        wnorm[0] + py.normal_ts[0] * bump_str * sign_y,
        wnorm[1],
        wnorm[2] + py.normal_ts[1] * bump_str,
    ];
    let nz_w = [
        wnorm[0] + pz.normal_ts[0] * bump_str * sign_z,
        wnorm[1] + pz.normal_ts[1] * bump_str,
        wnorm[2],
    ];
    let n_out = v3_norm([
        nx_w[0] * wx + ny_w[0] * wy + nz_w[0] * wz,
        nx_w[1] * wx + ny_w[1] * wy + nz_w[1] * wz,
        nx_w[2] * wx + ny_w[2] * wy + nz_w[2] * wz,
    ]);

    (albedo, n_out, rough, metal, height, ao)
}

/// Decoupled 360-degree seamless cylindrical projection in real-world meters.
/// Uses ONLY the origin & rotation of `ortho_inv` — NEVER stretched by any selection volume's scale!
fn sample_tile_cylindrical(
    tile: &MaterialTile,
    pos: [f32; 3],
    wnorm: [f32; 3],
    axis: u8,
    ortho_inv: Option<&[f32; 16]>,
    scale: f32,
    bump_str: f32,
) -> ([f32; 4], [f32; 3], f32, f32, f32, f32) {
    let p_loc = match ortho_inv {
        Some(m) => mul_m4_pt(m, pos),
        None => pos,
    };
    let (rx, ry, ax_m, ax_dir_loc) = match axis {
        0 => (p_loc[1], p_loc[2], p_loc[0], [1.0, 0.0, 0.0]),
        1 => (p_loc[0], p_loc[2], p_loc[1], [0.0, 1.0, 0.0]),
        _ => (p_loc[0], p_loc[1], p_loc[2], [0.0, 0.0, 1.0]),
    };

    let theta = ry.atan2(rx); // -pi..pi
    let radius = rx.hypot(ry).max(0.005);
    // Snap circumferential tiling to nearest integer so theta = +-pi wraps with ZERO seam!
    let circ_m = TAU * radius;
    let n_wrap = (circ_m * scale / tile.tile_w).round().max(1.0);
    let u = (theta / TAU + 0.5) * n_wrap;
    let v = ax_m * (scale / tile.tile_h);

    let s = tile.sample(u, v, true);

    // Build world-space cylindrical tangent frame (B along axis, T circumferential)
    let ax_world = match ortho_inv {
        Some(m) => {
            // Transpose of upper 3x3 of orthonormal inverse = forward rotation
            v3_norm([
                m[0] * ax_dir_loc[0] + m[4] * ax_dir_loc[1] + m[8] * ax_dir_loc[2],
                m[1] * ax_dir_loc[0] + m[5] * ax_dir_loc[1] + m[9] * ax_dir_loc[2],
                m[2] * ax_dir_loc[0] + m[6] * ax_dir_loc[1] + m[10] * ax_dir_loc[2],
            ])
        }
        None => ax_dir_loc,
    };
    let t_dir = v3_norm(v3_cross(ax_world, wnorm));
    let b_dir = v3_norm(v3_cross(wnorm, t_dir));
    let n_out = ts_to_world(s.normal_ts, t_dir, b_dir, wnorm, bump_str);

    (s.albedo, n_out, s.rough, s.metal, s.height, s.ao)
}

// ---------------------------------------------------------------------------
// Output Buffers & Persistent Rust Spatial Engine
// ---------------------------------------------------------------------------

pub struct SpatialOutput {
    pub res: usize,
    pub elapsed_ms: f64,
    /// Bottom-up RGBA float buffers (`y = 0` is UV `v = 0`) — ready for zero-copy Blender `Image.pixels.foreach_set`!
    pub albedo_srgb_rgba: Vec<f32>,
    pub rough_rgba: Vec<f32>,
    pub metal_rgba: Vec<f32>,
    pub normal_rgba: Vec<f32>,
    pub ao_rgba: Vec<f32>,
}

impl SpatialOutput {
    pub fn export_pngs(&self, out_dir: &Path, prefix: &str) -> Result<(), String> {
        fs::create_dir_all(out_dir)
            .map_err(|e| format!("failed to create '{}': {e}", out_dir.display()))?;
        let res = self.res;
        let n = res * res;

        let mut bc_rgb = vec![0u8; n * 3];
        let mut nm_rgb = vec![0u8; n * 3];
        let mut orm_rgb = vec![0u8; n * 3];
        let mut r_g = vec![0u8; n];
        let mut m_g = vec![0u8; n];
        let mut ao_g = vec![0u8; n];

        // Flip Y back to top-down for standard PNG files
        for y in 0..res {
            let src_y = res - 1 - y;
            for x in 0..res {
                let dst = y * res + x;
                let src = src_y * res + x;
                let s4 = src * 4;
                let d3 = dst * 3;
                bc_rgb[d3] = (self.albedo_srgb_rgba[s4].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                bc_rgb[d3 + 1] =
                    (self.albedo_srgb_rgba[s4 + 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                bc_rgb[d3 + 2] =
                    (self.albedo_srgb_rgba[s4 + 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

                nm_rgb[d3] = (self.normal_rgba[s4].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                nm_rgb[d3 + 1] = (self.normal_rgba[s4 + 1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                nm_rgb[d3 + 2] = (self.normal_rgba[s4 + 2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

                let rv = (self.rough_rgba[s4].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let mv = (self.metal_rgba[s4].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let av = (self.ao_rgba[s4].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                r_g[dst] = rv;
                m_g[dst] = mv;
                ao_g[dst] = av;
                orm_rgb[d3] = av;
                orm_rgb[d3 + 1] = rv;
                orm_rgb[d3 + 2] = mv;
            }
        }

        let write = |suffix: &str, bytes: Vec<u8>| -> Result<(), String> {
            let p = out_dir.join(format!("{prefix}_{suffix}.png"));
            fs::write(&p, bytes).map_err(|e| format!("failed to write '{}': {e}", p.display()))
        };
        write("BaseColor", encode_rgb(res as u32, res as u32, &bc_rgb))?;
        write("Normal", encode_rgb(res as u32, res as u32, &nm_rgb))?;
        write("Roughness", encode_gray8(res as u32, res as u32, &r_g))?;
        write("Metallic", encode_gray8(res as u32, res as u32, &m_g))?;
        write("AO", encode_gray8(res as u32, res as u32, &ao_g))?;
        write("ORM", encode_rgb(res as u32, res as u32, &orm_rgb))?;
        Ok(())
    }
}

pub struct SpatialEngine {
    pub mesh_bakes: HashMap<(u64, usize), SpatialMeshBake>,
    pub tiles: HashMap<String, MaterialTile>,
    pub grunge_cache: HashMap<String, GrayBuf>,
    pub last_output: Option<SpatialOutput>,
}

impl Default for SpatialEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialEngine {
    pub fn new() -> Self {
        Self {
            mesh_bakes: HashMap::new(),
            tiles: HashMap::new(),
            grunge_cache: HashMap::new(),
            last_output: None,
        }
    }

    pub fn has_mesh_bake(&self, mesh_hash: u64, res: usize) -> bool {
        self.mesh_bakes.contains_key(&(mesh_hash, res))
    }

    pub fn upload_and_bake_mesh(
        &mut self,
        verts: &[f32],
        normals: &[f32],
        uvs: &[f32],
        orig_uvs: &[f32],
        mesh_ids: &[u32],
        res: usize,
        mesh_hash: u64,
        ao_rays: usize,
    ) -> Result<f64, String> {
        let t0 = Instant::now();
        let bake = bake_mesh_geometry(verts, normals, uvs, orig_uvs, mesh_ids, res, mesh_hash, ao_rays)?;
        // Keep cache bounded (most recent 4 mesh/res pairs)
        if self.mesh_bakes.len() >= 4 {
            self.mesh_bakes.clear();
        }
        self.mesh_bakes.insert((mesh_hash, res), bake);
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn register_tile(&mut self, key: String, tile: MaterialTile) {
        self.tiles.insert(key, tile);
    }

    pub fn has_tile(&self, key: &str) -> bool {
        self.tiles.contains_key(key)
    }

    fn get_or_build_grunge(
        &mut self,
        style: &str,
        scale: f32,
        balance: f32,
        contrast: f32,
        detail: f32,
        seed: u32,
    ) -> GrayBuf {
        let key = format!("{style}_{scale:.2}_{balance:.2}_{contrast:.2}_{detail:.2}_{seed}");
        if let Some(g) = self.grunge_cache.get(&key) {
            return g.clone();
        }
        let gs = GrungeStyle::parse(style).unwrap_or(GrungeStyle::Dirt);
        let g = gen_grunge(256, 256, gs, scale, balance, contrast, detail, seed as u64, WrapMode::XY);
        if self.grunge_cache.len() > 32 {
            self.grunge_cache.clear();
        }
        self.grunge_cache.insert(key, g.clone());
        g
    }

    fn parse_program(
        &mut self,
        prog_str: &str,
    ) -> Result<(SpatialProgram, Vec<GrayBuf>), String> {
        let mut contact_ao = 0.0f32;
        let mut volumes: Vec<VolumeDef> = Vec::new();
        let mut layers: Vec<SpatialLayer> = Vec::new();
        let mut grunges: Vec<GrayBuf> = Vec::new();

        for raw in prog_str.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            let (head, kv) = parse_kv_line(line);
            match head {
                "HDR" => {
                    contact_ao = parse_f(&kv, "contact_ao", 0.0);
                }
                "VOL" => {
                    let shape = match kv.get("shape").copied().unwrap_or("box") {
                        "sphere" => VolShape::Sphere,
                        "cylinder" => VolShape::Cylinder,
                        "capsule" => VolShape::Capsule,
                        "plane" => VolShape::Plane,
                        _ => VolShape::Box,
                    };
                    let inv_mat = parse_m16(kv.get("inv").copied().unwrap_or(""));
                    let ortho_inv = parse_m16(kv.get("ortho").copied().unwrap_or(""));
                    let he = parse_f32_list(kv.get("he").copied().unwrap_or("0.1,0.1,0.1"));
                    let half_ext = [
                        he.first().copied().unwrap_or(0.1).max(1e-4),
                        he.get(1).copied().unwrap_or(0.1).max(1e-4),
                        he.get(2).copied().unwrap_or(0.1).max(1e-4),
                    ];
                    volumes.push(VolumeDef {
                        shape,
                        inv_mat,
                        half_ext,
                        ortho_inv,
                        default_feather: parse_f(&kv, "feather", 0.001),
                        invert: kv.get("invert").copied().unwrap_or("0") == "1",
                        noise: parse_f(&kv, "noise", 0.0),
                        noise_scale: parse_f(&kv, "noise_scale", 12.0),
                    });
                }
                "FILL" => {
                    let solid = kv.get("solid").map(|s| {
                        let v = parse_f32_list(s);
                        (
                            [
                                v.first().copied().unwrap_or(0.5),
                                v.get(1).copied().unwrap_or(0.5),
                                v.get(2).copied().unwrap_or(0.5),
                            ],
                            v.get(3).copied().unwrap_or(0.5),
                            v.get(4).copied().unwrap_or(0.0),
                        )
                    });
                    let proj = match kv.get("proj").copied().unwrap_or("triplanar") {
                        "cylindrical" => ProjMode::Cylindrical,
                        "uv" => ProjMode::Uv,
                        _ => ProjMode::Triplanar,
                    };
                    let axis = match kv.get("axis").copied().unwrap_or("z") {
                        "x" => 0,
                        "y" => 1,
                        _ => 2,
                    };
                    let proj_vol_idx = kv
                        .get("pvol")
                        .and_then(|s| s.parse::<usize>().ok());
                    let meshes = kv
                        .get("meshes")
                        .map(|s| {
                            s.split(',')
                                .filter(|x| !x.is_empty())
                                .filter_map(|x| x.parse::<u16>().ok())
                                .collect()
                        })
                        .unwrap_or_default();
                    layers.push(SpatialLayer {
                        influence: parse_f(&kv, "inf", 1.0).clamp(0.0, 1.0),
                        meshes,
                        volumes: Vec::new(),
                        masks: Vec::new(),
                        content: LayerContent::Fill {
                            tile_key: kv.get("tile").copied().unwrap_or("").to_string(),
                            solid,
                            blend_mode: BlendMode::parse(kv.get("mode").copied().unwrap_or("normal")),
                            proj,
                            axis,
                            proj_vol_idx,
                            scale: parse_f(&kv, "scale", 1.0),
                            blend: parse_f(&kv, "blend", 0.22),
                            bump: parse_f(&kv, "bump", 0.65),
                            height_blend: parse_f(&kv, "hb", 0.0),
                            height_offset: parse_f(&kv, "hoff", 0.0),
                        },
                    });
                }
                "ADJ" => {
                    let meshes = kv
                        .get("meshes")
                        .map(|s| {
                            s.split(',')
                                .filter(|x| !x.is_empty())
                                .filter_map(|x| x.parse::<u16>().ok())
                                .collect()
                        })
                        .unwrap_or_default();
                    layers.push(SpatialLayer {
                        influence: parse_f(&kv, "inf", 1.0).clamp(0.0, 1.0),
                        meshes,
                        volumes: Vec::new(),
                        masks: Vec::new(),
                        content: LayerContent::Adjust {
                            hue: parse_f(&kv, "h", 0.5),
                            sat: parse_f(&kv, "s", 1.0),
                            val: parse_f(&kv, "v", 1.0),
                            rough_add: parse_f(&kv, "radd", 0.0),
                            rough_mul: parse_f(&kv, "rmul", 1.0),
                            metal_add: parse_f(&kv, "madd", 0.0),
                        },
                    });
                }
                "DECAL" => {
                    let meshes = kv
                        .get("meshes")
                        .map(|s| {
                            s.split(',')
                                .filter(|x| !x.is_empty())
                                .filter_map(|x| x.parse::<u16>().ok())
                                .collect()
                        })
                        .unwrap_or_default();
                    let rv = parse_f32_list(kv.get("rect").copied().unwrap_or("0,0,1,1"));
                    let rect = [
                        rv.first().copied().unwrap_or(0.0),
                        rv.get(1).copied().unwrap_or(0.0),
                        rv.get(2).copied().unwrap_or(1.0),
                        rv.get(3).copied().unwrap_or(1.0),
                    ];
                    let fv = parse_f32_list(kv.get("fwd").copied().unwrap_or("0,0,1"));
                    let fwd_world = v3_norm([
                        fv.first().copied().unwrap_or(0.0),
                        fv.get(1).copied().unwrap_or(0.0),
                        fv.get(2).copied().unwrap_or(1.0),
                    ]);
                    let amode = match kv.get("amode").copied().unwrap_or("alpha") {
                        "height" => 1,
                        "luma" => 2,
                        "inv_luma" => 3,
                        _ => 0,
                    };
                    let cutoff_deg = parse_f(&kv, "cutoff", 55.0).clamp(5.0, 89.0);
                    layers.push(SpatialLayer {
                        influence: parse_f(&kv, "inf", 1.0).clamp(0.0, 1.0),
                        meshes,
                        volumes: Vec::new(),
                        masks: Vec::new(),
                        content: LayerContent::Decal {
                            tile_key: kv.get("tile").copied().unwrap_or("").to_string(),
                            rect,
                            inv_mat: parse_m16(kv.get("inv").copied().unwrap_or("")),
                            fwd_world,
                            cos_cutoff: cutoff_deg.to_radians().cos(),
                            rough_override: parse_f(&kv, "rough", -1.0),
                            metal_override: parse_f(&kv, "metal", -1.0),
                            bump_height: parse_f(&kv, "height", 0.0),
                            wear: parse_f(&kv, "wear", 0.0),
                            wear_scale: parse_f(&kv, "wscale", 24.0),
                            alpha_mode: amode,
                        },
                    });
                }
                "VOP" => {
                    if let Some(lyr) = layers.last_mut() {
                        let vi = parse_u(&kv, "v", 0);
                        if vi < volumes.len() {
                            let f = kv
                                .get("feather")
                                .and_then(|s| s.parse::<f32>().ok())
                                .unwrap_or(volumes[vi].default_feather);
                            lyr.volumes.push(VolRef {
                                vol_idx: vi,
                                op: parse_op(kv.get("op").copied().unwrap_or("add")),
                                invert: kv.get("invert").copied().unwrap_or("0") == "1",
                                feather: f.max(0.0),
                            });
                        }
                    }
                }
                "MASK" => {
                    if let Some(lyr) = layers.last_mut() {
                        let kstr = kv.get("kind").copied().unwrap_or("cavity");
                        let kind = match kstr {
                            "edge_wear" => MaskKind::EdgeWear {
                                contrast: parse_f(&kv, "contrast", 2.0),
                                bias: parse_f(&kv, "bias", 0.0),
                            },
                            "convexity" => MaskKind::Convexity {
                                contrast: parse_f(&kv, "contrast", 1.5),
                                bias: parse_f(&kv, "bias", 0.0),
                            },
                            "slope" => MaskKind::Slope {
                                min_v: parse_f(&kv, "min", 0.0),
                                max_v: parse_f(&kv, "max", 1.0),
                            },
                            "height" => MaskKind::Height {
                                min_v: parse_f(&kv, "min", 0.0),
                                max_v: parse_f(&kv, "max", 1.0),
                            },
                            "noise" => MaskKind::Noise {
                                scale: parse_f(&kv, "scale", 16.0),
                                detail: parse_f(&kv, "detail", 5.0).round().clamp(1.0, 6.0) as usize,
                                contrast: parse_f(&kv, "contrast", 2.0),
                                bias: parse_f(&kv, "bias", 0.0),
                            },
                            "grunge" => {
                                let style = kv.get("style").copied().unwrap_or("dirt");
                                let g = self.get_or_build_grunge(
                                    style,
                                    parse_f(&kv, "scale", 4.0),
                                    parse_f(&kv, "balance", 0.5),
                                    parse_f(&kv, "contrast", 0.55),
                                    parse_f(&kv, "detail", 0.5),
                                    parse_u(&kv, "seed", 42) as u32,
                                );
                                let gi = grunges.len();
                                grunges.push(g);
                                MaskKind::Grunge {
                                    grunge_idx: gi,
                                    tile: parse_f(&kv, "tile", 0.5),
                                    blend: parse_f(&kv, "blend", 0.22),
                                    contrast: parse_f(&kv, "mcontrast", 1.0),
                                    bias: parse_f(&kv, "bias", 0.0),
                                }
                            }
                            "tex" => {
                                let ch = match kv.get("ch").copied().unwrap_or("@height") {
                                    "@roughness" => 1,
                                    "@metallic" => 2,
                                    "@ao" => 3,
                                    "@albedo" => 4,
                                    _ => 0,
                                };
                                MaskKind::Tex {
                                    tile_key: kv.get("tile").copied().unwrap_or("").to_string(),
                                    ch,
                                    tile: parse_f(&kv, "tsize", 0.5),
                                    blend: parse_f(&kv, "blend", 0.22),
                                    contrast: parse_f(&kv, "contrast", 1.0),
                                    bias: parse_f(&kv, "bias", 0.0),
                                }
                            }
                            _ => MaskKind::Cavity {
                                contrast: parse_f(&kv, "contrast", 1.5),
                                bias: parse_f(&kv, "bias", 0.0),
                            },
                        };
                        lyr.masks.push(MaskTerm {
                            op: parse_op(kv.get("op").copied().unwrap_or("add")),
                            weight: parse_f(&kv, "w", 1.0).clamp(0.0, 1.0),
                            out_min: parse_f(&kv, "omin", 0.0),
                            out_max: parse_f(&kv, "omax", 1.0),
                            invert: kv.get("invert").copied().unwrap_or("0") == "1",
                            kind,
                        });
                    }
                }
                _ => {}
            }
        }

        Ok((
            SpatialProgram {
                contact_ao,
                volumes,
                layers,
            },
            grunges,
        ))
    }

    pub fn compile_stack(
        &mut self,
        mesh_hash: u64,
        res: usize,
        program_str: &str,
    ) -> Result<f64, String> {
        let t0 = Instant::now();
        let (prog, grunges) = self.parse_program(program_str)?;
        let bake = self
            .mesh_bakes
            .get(&(mesh_hash, res))
            .ok_or_else(|| format!("mesh geometry not baked for hash={mesh_hash} res={res}"))?;

        let n_px = res * res;
        let mut albedo_out = vec![0.0f32; n_px * 4];
        let mut rough_out = vec![0.5f32; n_px * 4];
        let mut metal_out = vec![0.0f32; n_px * 4];
        let mut normal_out = vec![0.5f32; n_px * 4];
        let mut ao_out = vec![1.0f32; n_px * 4];

        let tiles_ref = &self.tiles;
        let prog_ref = &prog;
        let grunges_ref = &grunges;

        let eval_rows = |y0: usize,
                         a_chunk: &mut [f32],
                         r_chunk: &mut [f32],
                         m_chunk: &mut [f32],
                         n_chunk: &mut [f32],
                         ao_chunk: &mut [f32]| {
            let rows = a_chunk.len() / (res * 4);
            for ry in 0..rows {
                let y = y0 + ry;
                for x in 0..res {
                    let idx = y * res + x;
                    let o4 = (ry * res + x) * 4;
                    if bake.valid[idx] == 0 {
                        a_chunk[o4] = 0.2;
                        a_chunk[o4 + 1] = 0.2;
                        a_chunk[o4 + 2] = 0.2;
                        a_chunk[o4 + 3] = 1.0;
                        r_chunk[o4] = 0.5;
                        r_chunk[o4 + 1] = 0.5;
                        r_chunk[o4 + 2] = 0.5;
                        r_chunk[o4 + 3] = 1.0;
                        m_chunk[o4] = 0.0;
                        m_chunk[o4 + 1] = 0.0;
                        m_chunk[o4 + 2] = 0.0;
                        m_chunk[o4 + 3] = 1.0;
                        n_chunk[o4] = 0.5;
                        n_chunk[o4 + 1] = 0.5;
                        n_chunk[o4 + 2] = 1.0;
                        n_chunk[o4 + 3] = 1.0;
                        ao_chunk[o4] = 1.0;
                        ao_chunk[o4 + 1] = 1.0;
                        ao_chunk[o4 + 2] = 1.0;
                        ao_chunk[o4 + 3] = 1.0;
                        continue;
                    }

                    let pos = bake.pos[idx];
                    let base_wn = bake.norm[idx];
                    let base_wt = bake.tan[idx];
                    let bsign = bake.bsign[idx];
                    let orig_uv = bake.orig_uv[idx];
                    let mid = bake.mesh_id[idx];
                    let conv = bake.convex[idx];
                    let conc = bake.concave[idx];
                    let ao_s = bake.ao_short[idx];
                    let ao_w = bake.ao_wide[idx];

                    // Running PBR state in linear space + world-space normal
                    let mut cur_albedo = [0.08f32, 0.09, 0.10];
                    let mut cur_rough = 0.55f32;
                    let mut cur_metal = 0.0f32;
                    let mut cur_norm = base_wn;
                    let mut cur_height = 0.5f32;
                    let mut cur_ao = 1.0f32;

                    for lyr in &prog_ref.layers {
                        if lyr.influence <= 1e-5 {
                            continue;
                        }
                        // 1. Selection: Meshes (empty = all)
                        if !lyr.meshes.is_empty() && !lyr.meshes.contains(&mid) {
                            continue;
                        }

                        // 2. Selection: Volumes (top -> bottom; starts at 0 if any +Add exists, 1 only if all -Sub!)
                        let mut sel = 1.0f32;
                        if !lyr.volumes.is_empty() {
                            let has_add = lyr.volumes.iter().any(|v| v.op == BoolOp::Add);
                            let mut acc = if has_add { 0.0f32 } else { 1.0f32 };
                            for vop in &lyr.volumes {
                                let v = eval_volume_sdf(
                                    &prog_ref.volumes[vop.vol_idx],
                                    pos,
                                    vop.feather,
                                    vop.invert,
                                );
                                acc = match vop.op {
                                    BoolOp::Add => acc.max(v),
                                    BoolOp::Sub => (acc - v).clamp(0.0, 1.0),
                                    BoolOp::Int => (acc * v).clamp(0.0, 1.0),
                                };
                            }
                            sel = acc;
                        }
                        if sel <= 1e-5 {
                            continue;
                        }

                        // 3. Surface Mask Stack (independent of Selection!)
                        let mut mask_val = 1.0f32;
                        if !lyr.masks.is_empty() {
                            let mut m_acc: Option<f32> = None;
                            for mt in &lyr.masks {
                                let raw_m = match &mt.kind {
                                    MaskKind::EdgeWear { contrast, bias } => {
                                        // Convex dihedral edge curvature remapped with contrast & bias
                                        let v = (conv + *bias).clamp(0.0, 1.0);
                                        smoothstep(0.05, (0.95 / contrast.max(0.1)).min(1.0), v)
                                    }
                                    MaskKind::Cavity { contrast, bias } => {
                                        let raw_cav = ((1.0 - ao_s).max(conc * 0.85) + *bias).clamp(0.0, 1.0);
                                        (raw_cav * *contrast).clamp(0.0, 1.0)
                                    }
                                    MaskKind::Convexity { contrast, bias } => {
                                        let raw_cx = (conv.max((ao_s - 0.5) * 1.4) + *bias).clamp(0.0, 1.0);
                                        (raw_cx * *contrast).clamp(0.0, 1.0)
                                    }
                                    MaskKind::Slope { min_v, max_v } => {
                                        smoothstep(*min_v, *max_v, base_wn[2])
                                    }
                                    MaskKind::Height { min_v, max_v } => {
                                        smoothstep(*min_v, *max_v, pos[2])
                                    }
                                    MaskKind::Noise {
                                        scale,
                                        detail,
                                        contrast,
                                        bias,
                                    } => {
                                        let n = fbm3d(pos, *scale, *detail);
                                        let hw = 0.22 / contrast.max(0.1);
                                        let ctr = 0.5 - *bias * 0.25;
                                        smoothstep(ctr - hw, ctr + hw, n)
                                    }
                                    MaskKind::Grunge {
                                        grunge_idx,
                                        tile,
                                        blend,
                                        contrast,
                                        bias,
                                    } => {
                                        let g = sample_gray_triplanar(
                                            &grunges_ref[*grunge_idx],
                                            pos,
                                            base_wn,
                                            *tile,
                                            *blend,
                                        );
                                        ((g - 0.5) * *contrast + 0.5 + *bias).clamp(0.0, 1.0)
                                    }
                                    MaskKind::Tex {
                                        tile_key,
                                        ch,
                                        tile,
                                        blend,
                                        contrast,
                                        bias,
                                    } => {
                                        let v = if let Some(t) = tiles_ref.get(tile_key) {
                                            let inv_t = 1.0 / tile.max(1e-4);
                                            let sharp = (1.0 / blend.max(0.05)).clamp(1.0, 24.0);
                                            let mut wx = base_wn[0].abs().powf(sharp);
                                            let mut wy = base_wn[1].abs().powf(sharp);
                                            let mut wz = base_wn[2].abs().powf(sharp);
                                            let ws = (wx + wy + wz).max(1e-6);
                                            wx /= ws;
                                            wy /= ws;
                                            wz /= ws;
                                            t.sample_channel(pos[1] * inv_t, pos[2] * inv_t, *ch) * wx
                                                + t.sample_channel(pos[0] * inv_t, pos[2] * inv_t, *ch) * wy
                                                + t.sample_channel(pos[0] * inv_t, pos[1] * inv_t, *ch) * wz
                                        } else {
                                            0.5
                                        };
                                        ((v - 0.5) * *contrast + 0.5 + *bias).clamp(0.0, 1.0)
                                    }
                                };
                                let mut m = if mt.invert { 1.0 - raw_m } else { raw_m };
                                m = (mt.out_min + (mt.out_max - mt.out_min) * m).clamp(0.0, 1.0) * mt.weight;

                                m_acc = Some(match (m_acc, mt.op) {
                                    (None, BoolOp::Sub) => (1.0 - m).clamp(0.0, 1.0),
                                    (None, _) => m,
                                    (Some(a), BoolOp::Add) => a.max(m),
                                    (Some(a), BoolOp::Sub) => (a - m).clamp(0.0, 1.0),
                                    (Some(a), BoolOp::Int) => (a * m).clamp(0.0, 1.0),
                                });
                            }
                            mask_val = m_acc.unwrap_or(1.0);
                        }

                        let mut alpha = (sel * mask_val * lyr.influence).clamp(0.0, 1.0);
                        if alpha <= 1e-5 {
                            continue;
                        }

                        // 4. Evaluate Layer Content
                        match &lyr.content {
                            LayerContent::Fill {
                                tile_key,
                                solid,
                                blend_mode,
                                proj,
                                axis,
                                proj_vol_idx,
                                scale,
                                blend,
                                bump,
                                height_blend,
                                height_offset,
                            } => {
                                let (top_a, top_n, top_r, top_m, top_h, top_ao) =
                                    if let Some((col, r, m)) = solid {
                                        ([col[0], col[1], col[2], 1.0], base_wn, *r, *m, 0.5, 1.0)
                                    } else if let Some(tile) = tiles_ref.get(tile_key) {
                                        match proj {
                                            ProjMode::Cylindrical => {
                                                let ortho = proj_vol_idx
                                                    .and_then(|vi| prog_ref.volumes.get(vi))
                                                    .map(|v| &v.ortho_inv);
                                                sample_tile_cylindrical(
                                                    tile, pos, base_wn, *axis, ortho, *scale, *bump,
                                                )
                                            }
                                            ProjMode::Uv => {
                                                let s = tile.sample(
                                                    orig_uv[0] * *scale,
                                                    orig_uv[1] * *scale,
                                                    true,
                                                );
                                                let b_vec = v3_mul(v3_cross(base_wn, base_wt), bsign);
                                                let wn = ts_to_world(
                                                    s.normal_ts, base_wt, b_vec, base_wn, *bump,
                                                );
                                                (s.albedo, wn, s.rough, s.metal, s.height, s.ao)
                                            }
                                            ProjMode::Triplanar => sample_tile_triplanar(
                                                tile, pos, base_wn, *scale, *blend, *bump,
                                            ),
                                        }
                                    } else {
                                        ([0.5, 0.5, 0.5, 1.0], base_wn, 0.5, 0.0, 0.5, 1.0)
                                    };

                                // Optional height-based transition sharpening
                                if *height_blend > 1e-4 && alpha > 1e-4 && alpha < 0.9999 {
                                    let h_top = top_h + *height_offset;
                                    let diff = (h_top - cur_height) * *height_blend;
                                    let edge = (0.5 - alpha) * 2.0;
                                    alpha = smoothstep(edge - 0.15, edge + 0.15, diff + 0.5);
                                }

                                // Single layer-level color Blend Mode
                                let blended_rgb = [
                                    blend_mode.blend_channel(cur_albedo[0], top_a[0]),
                                    blend_mode.blend_channel(cur_albedo[1], top_a[1]),
                                    blend_mode.blend_channel(cur_albedo[2], top_a[2]),
                                ];

                                let inv_a = 1.0 - alpha;
                                cur_albedo = [
                                    cur_albedo[0] * inv_a + blended_rgb[0] * alpha,
                                    cur_albedo[1] * inv_a + blended_rgb[1] * alpha,
                                    cur_albedo[2] * inv_a + blended_rgb[2] * alpha,
                                ];
                                cur_rough = cur_rough * inv_a + top_r * alpha;
                                cur_metal = cur_metal * inv_a + top_m * alpha;
                                cur_height = cur_height * inv_a + top_h * alpha;
                                cur_ao = cur_ao * inv_a + top_ao * alpha;
                                cur_norm = v3_norm([
                                    cur_norm[0] * inv_a + top_n[0] * alpha,
                                    cur_norm[1] * inv_a + top_n[1] * alpha,
                                    cur_norm[2] * inv_a + top_n[2] * alpha,
                                ]);
                            }
                            LayerContent::Adjust {
                                hue,
                                sat,
                                val,
                                rough_add,
                                rough_mul,
                                metal_add,
                            } => {
                                let mut hsv = rgb_to_hsv(cur_albedo);
                                hsv[0] = (hsv[0] + (*hue - 0.5)).rem_euclid(1.0);
                                hsv[1] = (hsv[1] * *sat).clamp(0.0, 2.0);
                                hsv[2] = (hsv[2] * *val).max(0.0);
                                let adj_rgb = hsv_to_rgb(hsv);
                                let inv_a = 1.0 - alpha;
                                cur_albedo = [
                                    cur_albedo[0] * inv_a + adj_rgb[0] * alpha,
                                    cur_albedo[1] * inv_a + adj_rgb[1] * alpha,
                                    cur_albedo[2] * inv_a + adj_rgb[2] * alpha,
                                ];
                                let new_r = (cur_rough * *rough_mul + *rough_add).clamp(0.02, 1.0);
                                let new_m = (cur_metal + *metal_add).clamp(0.0, 1.0);
                                cur_rough = cur_rough * inv_a + new_r * alpha;
                                cur_metal = cur_metal * inv_a + new_m * alpha;
                            }
                            LayerContent::Decal {
                                tile_key,
                                rect,
                                inv_mat,
                                fwd_world,
                                cos_cutoff,
                                rough_override,
                                metal_override,
                                bump_height,
                                wear,
                                wear_scale,
                                alpha_mode,
                            } => {
                                let lp = mul_m4_pt(inv_mat, pos);
                                if lp[0].abs() > 1.0 || lp[1].abs() > 1.0 || lp[2].abs() > 1.0 {
                                    continue;
                                }
                                // Grazing-angle cutoff (only project onto surfaces facing the projector)
                                let ndf = v3_dot(base_wn, *fwd_world);
                                let angle_fade = smoothstep(*cos_cutoff - 0.08, *cos_cutoff + 0.08, ndf);
                                if angle_fade <= 1e-4 {
                                    continue;
                                }
                                let depth_fade = 1.0 - smoothstep(0.85, 1.0, lp[2].abs());

                                // Map local [-1..1] -> [0..1] -> rect=(u0, v0, u1, v1)
                                let u_loc = lp[0] * 0.5 + 0.5;
                                let v_loc = lp[1] * 0.5 + 0.5;
                                let u = rect[0] + (rect[2] - rect[0]) * u_loc;
                                let v = rect[1] + (rect[3] - rect[1]) * v_loc;

                                if let Some(tile) = tiles_ref.get(tile_key) {
                                    let s = tile.sample(u, v, false);
                                    let mut da = match *alpha_mode {
                                        1 => smoothstep(0.08, 0.25, s.height),
                                        2 => {
                                            let lum = 0.2126 * s.albedo[0]
                                                + 0.7152 * s.albedo[1]
                                                + 0.0722 * s.albedo[2];
                                            smoothstep(0.08, 0.25, lum)
                                        }
                                        3 => {
                                            let lum = 0.2126 * s.albedo[0]
                                                + 0.7152 * s.albedo[1]
                                                + 0.0722 * s.albedo[2];
                                            1.0 - smoothstep(0.75, 0.92, lum)
                                        }
                                        _ => s.albedo[3],
                                    };
                                    if *wear > 1e-4 {
                                        let wn = fbm3d(pos, *wear_scale, 4);
                                        let wmask = smoothstep(*wear * 0.75, *wear * 0.75 + 0.12, wn);
                                        da *= wmask;
                                    }
                                    let eff_a = (da * angle_fade * depth_fade * alpha).clamp(0.0, 1.0);
                                    if eff_a > 1e-4 {
                                        let inv_a = 1.0 - eff_a;
                                        cur_albedo = [
                                            cur_albedo[0] * inv_a + s.albedo[0] * eff_a,
                                            cur_albedo[1] * inv_a + s.albedo[1] * eff_a,
                                            cur_albedo[2] * inv_a + s.albedo[2] * eff_a,
                                        ];
                                        let dr = if *rough_override >= 0.0 {
                                            *rough_override
                                        } else {
                                            s.rough
                                        };
                                        let dm = if *metal_override >= 0.0 {
                                            *metal_override
                                        } else {
                                            s.metal
                                        };
                                        cur_rough = cur_rough * inv_a + dr * eff_a;
                                        cur_metal = cur_metal * inv_a + dm * eff_a;
                                        if *bump_height > 1e-5 {
                                            let b_vec = v3_mul(v3_cross(base_wn, base_wt), bsign);
                                            let dn = ts_to_world(
                                                s.normal_ts,
                                                base_wt,
                                                b_vec,
                                                base_wn,
                                                (*bump_height * 400.0).min(1.5),
                                            );
                                            cur_norm = v3_norm([
                                                cur_norm[0] * inv_a + dn[0] * eff_a,
                                                cur_norm[1] * inv_a + dn[1] * eff_a,
                                                cur_norm[2] * inv_a + dn[2] * eff_a,
                                            ]);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Contact AO + material AO
                    let final_ao = (cur_ao * (1.0 - prog_ref.contact_ao * (1.0 - ao_w))).clamp(0.0, 1.0);
                    let ao_mul = 1.0 - prog_ref.contact_ao * (1.0 - ao_w);
                    let final_alb = [
                        (cur_albedo[0] * ao_mul).clamp(0.0, 1.0),
                        (cur_albedo[1] * ao_mul).clamp(0.0, 1.0),
                        (cur_albedo[2] * ao_mul).clamp(0.0, 1.0),
                    ];

                    // Project world-space normal into mesh OpenGL tangent space (T, B, N)
                    let base_wb = v3_mul(v3_cross(base_wn, base_wt), bsign);
                    let tn = v3_norm([
                        v3_dot(cur_norm, base_wt),
                        v3_dot(cur_norm, base_wb),
                        v3_dot(cur_norm, base_wn).max(0.05),
                    ]);

                    a_chunk[o4] = linear_to_srgb_f32(final_alb[0]);
                    a_chunk[o4 + 1] = linear_to_srgb_f32(final_alb[1]);
                    a_chunk[o4 + 2] = linear_to_srgb_f32(final_alb[2]);
                    a_chunk[o4 + 3] = 1.0;

                    let r = cur_rough.clamp(0.02, 1.0);
                    r_chunk[o4] = r;
                    r_chunk[o4 + 1] = r;
                    r_chunk[o4 + 2] = r;
                    r_chunk[o4 + 3] = 1.0;

                    let m = cur_metal.clamp(0.0, 1.0);
                    m_chunk[o4] = m;
                    m_chunk[o4 + 1] = m;
                    m_chunk[o4 + 2] = m;
                    m_chunk[o4 + 3] = 1.0;

                    n_chunk[o4] = tn[0] * 0.5 + 0.5;
                    n_chunk[o4 + 1] = tn[1] * 0.5 + 0.5;
                    n_chunk[o4 + 2] = tn[2] * 0.5 + 0.5;
                    n_chunk[o4 + 3] = 1.0;

                    ao_chunk[o4] = final_ao;
                    ao_chunk[o4 + 1] = final_ao;
                    ao_chunk[o4 + 2] = final_ao;
                    ao_chunk[o4 + 3] = 1.0;
                }
            }
        };

        let nt = thread_count(res);
        if nt <= 1 {
            eval_rows(
                0,
                &mut albedo_out,
                &mut rough_out,
                &mut metal_out,
                &mut normal_out,
                &mut ao_out,
            );
        } else {
            let chunk_rows = (res + nt - 1) / nt;
            let stride = chunk_rows * res * 4;
            std::thread::scope(|s| {
                let mut a_it = albedo_out.chunks_mut(stride);
                let mut r_it = rough_out.chunks_mut(stride);
                let mut m_it = metal_out.chunks_mut(stride);
                let mut n_it = normal_out.chunks_mut(stride);
                let mut ao_it = ao_out.chunks_mut(stride);
                let mut ti = 0usize;
                while let (Some(ac), Some(rc), Some(mc), Some(nc), Some(aoc)) =
                    (a_it.next(), r_it.next(), m_it.next(), n_it.next(), ao_it.next())
                {
                    let y0 = ti * chunk_rows;
                    ti += 1;
                    s.spawn(move || eval_rows(y0, ac, rc, mc, nc, aoc));
                }
            });
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_output = Some(SpatialOutput {
            res,
            elapsed_ms,
            albedo_srgb_rgba: albedo_out,
            rough_rgba: rough_out,
            metal_rgba: metal_out,
            normal_rgba: normal_out,
            ao_rgba: ao_out,
        });
        Ok(elapsed_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_box_add_and_sub_with_inward_feather() {
        // Single quad on XY plane [-1..1]x[-1..1], z=0, UV [0..1]x[0..1]
        let verts = [
            -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0,
            -1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
        ];
        let normals = [
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let uvs = [
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
            0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        ];
        let mesh_ids = [0u32, 0u32];

        let mut eng = SpatialEngine::new();
        eng.upload_and_bake_mesh(&verts, &normals, &uvs, &[], &mesh_ids, 64, 42, 4)
            .expect("bake mesh");

        // Vol 0: Box centered at (0,0,0), half-extent 0.5 -> inv scale = 2.0
        // Vol 1: Box centered at (0.25,0.25,0), half-extent 0.25 -> inv scale = 4.0, trans = (-1,-1,0)
        let prog = "\
HDR\tcontact_ao=0.0
VOL\tshape=box\tinv=2,0,0,0,0,2,0,0,0,0,2,0,0,0,0,1\the=0.5,0.5,0.5\tfeather=0.001
VOL\tshape=box\tinv=4,0,0,-1,0,4,0,-1,0,0,4,0,0,0,0,1\the=0.25,0.25,0.25\tfeather=0.001
FILL\tsolid=0.0,0.0,0.0,0.5,0.0\tinf=1.0
FILL\tsolid=1.0,0.0,0.0,0.3,0.0\tinf=1.0\tmode=normal
VOP\tv=0\top=add\tfeather=0.001
VOP\tv=1\top=subtract\tfeather=0.001
";
        let ms = eng.compile_stack(42, 64, prog).expect("compile stack");
        assert!(ms >= 0.0);
        let out = eng.last_output.as_ref().unwrap();
        // Outside Vol 0: (-0.8, -0.8) -> pixel (6, 6) should be black (0.0)
        let outside = (6 * 64 + 6) * 4;
        assert!(out.albedo_srgb_rgba[outside] < 0.02, "outside box bled!");
        // Inside Vol 0, outside Vol 1: (-0.25, -0.25) -> pixel (24, 24) should be red (1.0)
        let inside = (24 * 64 + 24) * 4;
        assert!(out.albedo_srgb_rgba[inside] > 0.95, "inside box missing!");
        // Inside Vol 1 (subtracted notch!): (+0.25, +0.25) -> pixel (40, 40) should be black (0.0)
        let notch = (40 * 64 + 40) * 4;
        assert!(out.albedo_srgb_rgba[notch] < 0.02, "subtract notch failed!");
    }
}
