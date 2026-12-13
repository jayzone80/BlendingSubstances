use crate::buffer::{Buf, ColorBuf, GrayBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendMode {
    Copy,
    Add,
    Sub,
    Mul,
    Screen,
    Max,
    Min,
    Overlay,
    SoftLight,
}

impl BlendMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "copy" | "normal" => Some(BlendMode::Copy),
            "add" => Some(BlendMode::Add),
            "sub" | "subtract" => Some(BlendMode::Sub),
            "mul" | "multiply" => Some(BlendMode::Mul),
            "screen" => Some(BlendMode::Screen),
            "max" | "lighten" => Some(BlendMode::Max),
            "min" | "darken" => Some(BlendMode::Min),
            "overlay" => Some(BlendMode::Overlay),
            "soft_light" | "softlight" => Some(BlendMode::SoftLight),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            BlendMode::Copy => "copy",
            BlendMode::Add => "add",
            BlendMode::Sub => "sub",
            BlendMode::Mul => "mul",
            BlendMode::Screen => "screen",
            BlendMode::Max => "max",
            BlendMode::Min => "min",
            BlendMode::Overlay => "overlay",
            BlendMode::SoftLight => "soft_light",
        }
    }
}

#[inline]
fn blend_scalar(a: f32, b: f32, mode: BlendMode) -> f32 {
    match mode {
        BlendMode::Copy => b,
        BlendMode::Add => (a + b).clamp(0.0, 1.0),
        BlendMode::Sub => (a - b).clamp(0.0, 1.0),
        BlendMode::Mul => (a * b).clamp(0.0, 1.0),
        BlendMode::Screen => (1.0 - (1.0 - a) * (1.0 - b)).clamp(0.0, 1.0),
        BlendMode::Max => a.max(b),
        BlendMode::Min => a.min(b),
        BlendMode::Overlay => {
            if a < 0.5 {
                (2.0 * a * b).clamp(0.0, 1.0)
            } else {
                (1.0 - 2.0 * (1.0 - a) * (1.0 - b)).clamp(0.0, 1.0)
            }
        }
        BlendMode::SoftLight => ((1.0 - 2.0 * b) * a * a + 2.0 * b * a).clamp(0.0, 1.0),
    }
}

pub fn op_levels(
    src: &GrayBuf,
    in_lo: f32,
    in_hi: f32,
    out_lo: f32,
    out_hi: f32,
    gamma: f32,
) -> GrayBuf {
    let denom = if (in_hi - in_lo).abs() < 1e-6 {
        1e-6
    } else {
        in_hi - in_lo
    };
    let g = gamma.clamp(0.05, 20.0);
    let data = src
        .data
        .iter()
        .map(|&v| {
            let t = ((v - in_lo) / denom).clamp(0.0, 1.0).powf(g);
            (out_lo + (out_hi - out_lo) * t).clamp(0.0, 1.0)
        })
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_hist_scan(src: &GrayBuf, pos: f32, contrast: f32) -> GrayBuf {
    let p = pos.clamp(0.0, 1.0);
    let c = contrast.clamp(0.0, 0.999);
    let half_w = (1.0 - c) * 0.5;
    let center = 1.0 - p;
    let lo = center - half_w;
    let hi = center + half_w;
    let inv = 1.0 / (hi - lo).max(1e-5);
    let data = src
        .data
        .iter()
        .map(|&v| {
            if p <= 0.0001 {
                0.0
            } else if p >= 0.9999 {
                1.0
            } else {
                ((v - lo) * inv).clamp(0.0, 1.0)
            }
        })
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_invert(src: &GrayBuf) -> GrayBuf {
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect(),
    }
}

pub fn op_blend(
    a: &Buf,
    b: &Buf,
    mode: BlendMode,
    strength: f32,
    mask: Option<&GrayBuf>,
) -> Buf {
    let str_c = strength.clamp(0.0, 1.0);
    match (a, b) {
        (Buf::Gray(ga), Buf::Gray(gb)) => {
            let mut data = Vec::with_capacity(ga.data.len());
            for i in 0..ga.data.len() {
                let t = str_c * mask.map_or(1.0, |m| m.data[i].clamp(0.0, 1.0));
                let blended = blend_scalar(ga.data[i], gb.data[i], mode);
                data.push((ga.data[i] + (blended - ga.data[i]) * t).clamp(0.0, 1.0));
            }
            Buf::Gray(GrayBuf {
                w: ga.w,
                h: ga.h,
                data,
            })
        }
        _ => {
            let ca = a.to_color();
            let cb = b.to_color();
            let mut data = Vec::with_capacity(ca.data.len());
            for i in 0..ca.data.len() {
                let t = str_c * mask.map_or(1.0, |m| m.data[i].clamp(0.0, 1.0));
                let mut out = [0.0f32; 3];
                for ch in 0..3 {
                    let bl = blend_scalar(ca.data[i][ch], cb.data[i][ch], mode);
                    out[ch] = (ca.data[i][ch] + (bl - ca.data[i][ch]) * t).clamp(0.0, 1.0);
                }
                data.push(out);
            }
            Buf::Color(ColorBuf {
                w: ca.w,
                h: ca.h,
                data,
            })
        }
    }
}

/// Height-aware blend returning `(blended_height, top_mask)`.
pub fn op_height_blend(
    bot: &GrayBuf,
    top: &GrayBuf,
    offset: f32,
    contrast: f32,
) -> (GrayBuf, GrayBuf) {
    let w = bot.w;
    let h = bot.h;
    let half_band = ((1.0 - contrast.clamp(0.0, 0.995)) * 0.5).max(1e-4);
    let mut out_h = Vec::with_capacity(w * h);
    let mut out_m = Vec::with_capacity(w * h);
    for i in 0..(w * h) {
        let hb = bot.data[i];
        let ht = (top.data[i] + offset).clamp(0.0, 1.0);
        let diff = ht - hb;
        let t = ((diff + half_band) / (2.0 * half_band)).clamp(0.0, 1.0);
        let m = t * t * (3.0 - 2.0 * t);
        let h_val = (hb * (1.0 - m) + ht * m).clamp(0.0, 1.0);
        out_h.push(h_val);
        out_m.push(m);
    }
    (
        GrayBuf { w, h, data: out_h },
        GrayBuf { w, h, data: out_m },
    )
}

pub fn op_mix(a: &Buf, b: &Buf, by: &GrayBuf) -> Buf {
    match (a, b) {
        (Buf::Gray(ga), Buf::Gray(gb)) => {
            let mut data = Vec::with_capacity(ga.data.len());
            for i in 0..ga.data.len() {
                let t = by.data[i].clamp(0.0, 1.0);
                data.push((ga.data[i] * (1.0 - t) + gb.data[i] * t).clamp(0.0, 1.0));
            }
            Buf::Gray(GrayBuf {
                w: ga.w,
                h: ga.h,
                data,
            })
        }
        _ => {
            let ca = a.to_color();
            let cb = b.to_color();
            let mut data = Vec::with_capacity(ca.data.len());
            for i in 0..ca.data.len() {
                let t = by.data[i].clamp(0.0, 1.0);
                data.push([
                    (ca.data[i][0] * (1.0 - t) + cb.data[i][0] * t).clamp(0.0, 1.0),
                    (ca.data[i][1] * (1.0 - t) + cb.data[i][1] * t).clamp(0.0, 1.0),
                    (ca.data[i][2] * (1.0 - t) + cb.data[i][2] * t).clamp(0.0, 1.0),
                ]);
            }
            Buf::Color(ColorBuf {
                w: ca.w,
                h: ca.h,
                data,
            })
        }
    }
}

pub fn op_grad_map(src: &GrayBuf, stops: &[(f32, [f32; 3])]) -> ColorBuf {
    if stops.is_empty() {
        return ColorBuf::new(src.w, src.h, [0.5, 0.5, 0.5]);
    }
    let mut sorted = stops.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let data = src
        .data
        .iter()
        .map(|&v| {
            let t = v.clamp(0.0, 1.0);
            if t <= sorted[0].0 {
                return sorted[0].1;
            }
            let last = sorted.len() - 1;
            if t >= sorted[last].0 {
                return sorted[last].1;
            }
            for i in 0..last {
                let (p0, c0) = sorted[i];
                let (p1, c1) = sorted[i + 1];
                if t >= p0 && t <= p1 {
                    let f = if (p1 - p0).abs() < 1e-6 {
                        0.0
                    } else {
                        (t - p0) / (p1 - p0)
                    };
                    return [
                        c0[0] + (c1[0] - c0[0]) * f,
                        c0[1] + (c1[1] - c0[1]) * f,
                        c0[2] + (c1[2] - c0[2]) * f,
                    ];
                }
            }
            sorted[last].1
        })
        .collect();

    ColorBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_auto_levels(src: &GrayBuf) -> GrayBuf {
    let (lo, hi) = src.min_max();
    let span = hi - lo;
    if span < 1e-6 {
        return GrayBuf::new(src.w, src.h, 0.5);
    }
    let inv = 1.0 / span;
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| ((v - lo) * inv).clamp(0.0, 1.0)).collect(),
    }
}

pub fn op_hist_range(src: &GrayBuf, pos: f32, range: f32) -> GrayBuf {
    let r = range.clamp(0.0, 1.0);
    let p = pos.clamp(0.0, 1.0);
    let lo = (p - r * 0.5).clamp(0.0, 1.0);
    let hi = (p + r * 0.5).clamp(0.0, 1.0);
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src
            .data
            .iter()
            .map(|&v| (lo + v.clamp(0.0, 1.0) * (hi - lo)).clamp(0.0, 1.0))
            .collect(),
    }
}

pub fn op_pow(src: &GrayBuf, exp: f32) -> GrayBuf {
    let e = exp.clamp(0.01, 32.0);
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| v.clamp(0.0, 1.0).powf(e)).collect(),
    }
}

pub fn op_clamp(src: &GrayBuf, lo: f32, hi: f32) -> GrayBuf {
    let a = lo.min(hi);
    let b = lo.max(hi);
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| v.clamp(a, b)).collect(),
    }
}

fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) * 0.5;
    let d = max - min;
    if d < 1e-6 {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(1e-6)
    } else {
        d / (max + min).max(1e-6)
    };
    let h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } / 6.0;
    [h, s, l]
}

fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let h = hsl[0].rem_euclid(1.0);
    let s = hsl[1].clamp(0.0, 1.0);
    let l = hsl[2].clamp(0.0, 1.0);
    if s < 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    let hue2rgb = |mut t: f32| -> f32 {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    [
        hue2rgb(h + 1.0 / 3.0),
        hue2rgb(h),
        hue2rgb(h - 1.0 / 3.0),
    ]
}

pub fn op_hsl(src: &ColorBuf, h_shift: f32, s_mul: f32, l_mul: f32) -> ColorBuf {
    let data = src
        .data
        .iter()
        .map(|&lin| {
            // Adjust in perceptual sRGB/gamma space for intuitive artist control
            let p = [
                lin[0].clamp(0.0, 1.0).powf(1.0 / 2.2),
                lin[1].clamp(0.0, 1.0).powf(1.0 / 2.2),
                lin[2].clamp(0.0, 1.0).powf(1.0 / 2.2),
            ];
            let mut hsl = rgb_to_hsl(p);
            hsl[0] = (hsl[0] + h_shift).rem_euclid(1.0);
            hsl[1] = (hsl[1] * s_mul).clamp(0.0, 1.0);
            hsl[2] = (hsl[2] * l_mul).clamp(0.0, 1.0);
            let adj = hsl_to_rgb(hsl);
            [
                adj[0].clamp(0.0, 1.0).powf(2.2),
                adj[1].clamp(0.0, 1.0).powf(2.2),
                adj[2].clamp(0.0, 1.0).powf(2.2),
            ]
        })
        .collect();
    ColorBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtractChannel {
    R,
    G,
    B,
    Lum,
}

impl ExtractChannel {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "r" | "red" => Some(ExtractChannel::R),
            "g" | "green" => Some(ExtractChannel::G),
            "b" | "blue" => Some(ExtractChannel::B),
            "lum" | "gray" | "luma" => Some(ExtractChannel::Lum),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ExtractChannel::R => "r",
            ExtractChannel::G => "g",
            ExtractChannel::B => "b",
            ExtractChannel::Lum => "lum",
        }
    }
}

pub fn op_extract(src: &ColorBuf, ch: ExtractChannel) -> GrayBuf {
    let data = src
        .data
        .iter()
        .map(|&c| match ch {
            ExtractChannel::R => c[0].clamp(0.0, 1.0),
            ExtractChannel::G => c[1].clamp(0.0, 1.0),
            ExtractChannel::B => c[2].clamp(0.0, 1.0),
            ExtractChannel::Lum => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.0, 1.0),
        })
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_rgb_merge(r: &GrayBuf, g: &GrayBuf, b: &GrayBuf) -> ColorBuf {
    let n = r.w * r.h;
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        data.push([
            r.data[i].clamp(0.0, 1.0),
            g.data[i].clamp(0.0, 1.0),
            b.data[i].clamp(0.0, 1.0),
        ]);
    }
    ColorBuf {
        w: r.w,
        h: r.h,
        data,
    }
}
