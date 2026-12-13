use crate::buffer::{Buf, ColorBuf, GrayBuf, WrapMode};

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let rad = (sigma * 3.0).ceil().clamp(1.0, 64.0) as i32;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma).max(1e-6);
    let mut k = Vec::with_capacity((rad * 2 + 1) as usize);
    let mut sum = 0.0f32;
    for i in -rad..=rad {
        let w = (-(i * i) as f32 * inv2s2).exp();
        k.push(w);
        sum += w;
    }
    let inv = 1.0 / sum.max(1e-6);
    for v in &mut k {
        *v *= inv;
    }
    k
}

pub fn op_blur_gray(
    src: &GrayBuf,
    radius_px: f32,
    aniso: f32,
    angle_deg: f32,
    wrap: WrapMode,
) -> GrayBuf {
    if radius_px < 0.05 {
        return src.clone();
    }
    let sigma = (radius_px * 0.5).max(0.25);
    let kernel = gaussian_kernel(sigma);
    let half = (kernel.len() / 2) as i32;

    if aniso > 0.01 {
        let rad = angle_deg.to_radians();
        let (sy, cx) = rad.sin_cos();
        let inv_w = 1.0 / src.w as f32;
        let inv_h = 1.0 / src.h as f32;
        return GrayBuf::from_fn(src.w, src.h, |x, y| {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let d = (ki as i32 - half) as f32;
                let u = (x as f32 + 0.5 + cx * d) * inv_w;
                let v = (y as f32 + 0.5 + sy * d) * inv_h;
                acc += src.sample_bilinear(u, v, wrap) * kw;
            }
            acc
        });
    }

    // Separable X then Y pass
    let tmp = GrayBuf::from_fn(src.w, src.h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = 0.0f32;
        for (ki, &kw) in kernel.iter().enumerate() {
            let d = ki as i32 - half;
            acc += src.get_wrapped(ix + d, iy, wrap) * kw;
        }
        acc
    });
    GrayBuf::from_fn(src.w, src.h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = 0.0f32;
        for (ki, &kw) in kernel.iter().enumerate() {
            let d = ki as i32 - half;
            acc += tmp.get_wrapped(ix, iy + d, wrap) * kw;
        }
        acc
    })
}

pub fn op_blur_color(
    src: &ColorBuf,
    radius_px: f32,
    aniso: f32,
    angle_deg: f32,
    wrap: WrapMode,
) -> ColorBuf {
    if radius_px < 0.05 {
        return src.clone();
    }
    let sigma = (radius_px * 0.5).max(0.25);
    let kernel = gaussian_kernel(sigma);
    let half = (kernel.len() / 2) as i32;

    if aniso > 0.01 {
        let rad = angle_deg.to_radians();
        let (sy, cx) = rad.sin_cos();
        let inv_w = 1.0 / src.w as f32;
        let inv_h = 1.0 / src.h as f32;
        return ColorBuf::from_fn(src.w, src.h, |x, y| {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in kernel.iter().enumerate() {
                let d = (ki as i32 - half) as f32;
                let u = (x as f32 + 0.5 + cx * d) * inv_w;
                let v = (y as f32 + 0.5 + sy * d) * inv_h;
                let s = src.sample_bilinear(u, v, wrap);
                acc[0] += s[0] * kw;
                acc[1] += s[1] * kw;
                acc[2] += s[2] * kw;
            }
            acc
        });
    }

    let tmp = ColorBuf::from_fn(src.w, src.h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = [0.0f32; 3];
        for (ki, &kw) in kernel.iter().enumerate() {
            let d = ki as i32 - half;
            let s = src.get_wrapped(ix + d, iy, wrap);
            acc[0] += s[0] * kw;
            acc[1] += s[1] * kw;
            acc[2] += s[2] * kw;
        }
        acc
    });
    ColorBuf::from_fn(src.w, src.h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = [0.0f32; 3];
        for (ki, &kw) in kernel.iter().enumerate() {
            let d = ki as i32 - half;
            let s = tmp.get_wrapped(ix, iy + d, wrap);
            acc[0] += s[0] * kw;
            acc[1] += s[1] * kw;
            acc[2] += s[2] * kw;
        }
        acc
    })
}

pub fn op_warp(src: &Buf, guide: &GrayBuf, strength: f32, wrap: WrapMode) -> Buf {
    let (w, h) = src.dims();
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let bound = strength.abs();

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let (gx, gy) = guide.gradient(x, y, wrap);
            // Resolution-independent UV gradient scaling
            let du = (gx * w as f32 * 0.04 * strength).clamp(-bound, bound);
            let dv = (gy * h as f32 * 0.04 * strength).clamp(-bound, bound);
            let u = (x as f32 + 0.5) * inv_w + du;
            let v = (y as f32 + 0.5) * inv_h + dv;
            g.sample_bilinear(u, v, wrap)
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let (gx, gy) = guide.gradient(x, y, wrap);
            let du = (gx * w as f32 * 0.04 * strength).clamp(-bound, bound);
            let dv = (gy * h as f32 * 0.04 * strength).clamp(-bound, bound);
            let u = (x as f32 + 0.5) * inv_w + du;
            let v = (y as f32 + 0.5) * inv_h + dv;
            c.sample_bilinear(u, v, wrap)
        })),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlopeBlurMode {
    Min,
    Max,
    Avg,
}

impl SlopeBlurMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "min" | "erode" | "chip" => Some(SlopeBlurMode::Min),
            "max" | "dilate" => Some(SlopeBlurMode::Max),
            "avg" | "blur" | "mean" => Some(SlopeBlurMode::Avg),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SlopeBlurMode::Min => "min",
            SlopeBlurMode::Max => "max",
            SlopeBlurMode::Avg => "avg",
        }
    }
}

/// Iterative advection along the gradient of `guide` (Substance Designer Slope Blur).
/// Precomputes an interleaved unit gradient field in parallel for fast cache-friendly advection.
pub fn op_slope_blur(
    src: &Buf,
    guide: &GrayBuf,
    strength: f32,
    samples: usize,
    mode: SlopeBlurMode,
    wrap: WrapMode,
) -> Buf {
    let (w, h) = src.dims();
    let n = samples.clamp(1, 32);
    let step_uv = strength / n as f32;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    // Precompute interleaved normalized gradient field (single cache line per sample, parallelized)
    let gw = guide.w;
    let gh = guide.h;
    let mut grad = vec![[0.0f32; 2]; gw * gh];
    let nt = crate::buffer::thread_count(gh);
    if nt <= 1 {
        for y in 0..gh {
            let row = &mut grad[y * gw..(y + 1) * gw];
            for x in 0..gw {
                let (gx, gy) = guide.gradient(x, y, wrap);
                let l2 = gx * gx + gy * gy;
                if l2 > 1e-12 {
                    let inv = 1.0 / l2.sqrt();
                    row[x] = [gx * inv, gy * inv];
                }
            }
        }
    } else {
        let chunk_rows = (gh + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ti, chunk) in grad.chunks_mut(chunk_rows * gw).enumerate() {
                let y0 = ti * chunk_rows;
                s.spawn(move || {
                    let nrows = chunk.len() / gw;
                    for ry in 0..nrows {
                        let y = y0 + ry;
                        let row = &mut chunk[ry * gw..(ry + 1) * gw];
                        for x in 0..gw {
                            let (gx, gy) = guide.gradient(x, y, wrap);
                            let l2 = gx * gx + gy * gy;
                            if l2 > 1e-12 {
                                let inv = 1.0 / l2.sqrt();
                                row[x] = [gx * inv, gy * inv];
                            }
                        }
                    }
                });
            }
        });
    }

    let gw_f = gw as f32;
    let gh_f = gh as f32;
    let wrap_x = wrap.wrap_x();
    let wrap_y = wrap.wrap_y();
    let sample_grad = |u: f32, v: f32| -> (f32, f32) {
        let ix = crate::buffer::wrap_coord((u * gw_f).floor() as i32, gw, wrap_x);
        let iy = crate::buffer::wrap_coord((v * gh_f).floor() as i32, gh, wrap_y);
        let g = grad[iy * gw + ix];
        (g[0], g[1])
    };

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let mut u = (x as f32 + 0.5) * inv_w;
            let mut v = (y as f32 + 0.5) * inv_h;
            let v0 = g.get(x, y);
            let mut acc = v0;
            let mut best = v0;
            for _ in 0..n {
                let (dx, dy) = sample_grad(u, v);
                u += dx * step_uv;
                v += dy * step_uv;
                let s = g.sample_bilinear(u, v, wrap);
                match mode {
                    SlopeBlurMode::Min => best = best.min(s),
                    SlopeBlurMode::Max => best = best.max(s),
                    SlopeBlurMode::Avg => acc += s,
                }
            }
            match mode {
                SlopeBlurMode::Min | SlopeBlurMode::Max => best,
                SlopeBlurMode::Avg => acc / (n as f32 + 1.0),
            }
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let mut u = (x as f32 + 0.5) * inv_w;
            let mut v = (y as f32 + 0.5) * inv_h;
            let v0 = c.get(x, y);
            let mut acc = v0;
            let mut best = v0;
            for _ in 0..n {
                let (dx, dy) = sample_grad(u, v);
                u += dx * step_uv;
                v += dy * step_uv;
                let s = c.sample_bilinear(u, v, wrap);
                match mode {
                    SlopeBlurMode::Min => {
                        best[0] = best[0].min(s[0]);
                        best[1] = best[1].min(s[1]);
                        best[2] = best[2].min(s[2]);
                    }
                    SlopeBlurMode::Max => {
                        best[0] = best[0].max(s[0]);
                        best[1] = best[1].max(s[1]);
                        best[2] = best[2].max(s[2]);
                    }
                    SlopeBlurMode::Avg => {
                        acc[0] += s[0];
                        acc[1] += s[1];
                        acc[2] += s[2];
                    }
                }
            }
            match mode {
                SlopeBlurMode::Min | SlopeBlurMode::Max => best,
                SlopeBlurMode::Avg => {
                    let inv = 1.0 / (n as f32 + 1.0);
                    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
                }
            }
        })),
    }
}
