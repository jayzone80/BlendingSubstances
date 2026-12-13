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

/// Directional warp along a fixed angle driven by `(guide - 0.5) * strength` UV.
pub fn op_dir_warp(
    src: &Buf,
    guide: &GrayBuf,
    strength: f32,
    angle_deg: f32,
    wrap: WrapMode,
) -> Buf {
    let (w, h) = src.dims();
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let rad = angle_deg.to_radians();
    let (dy, dx) = rad.sin_cos();

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let d = (guide.get(x, y) - 0.5) * strength;
            let u = (x as f32 + 0.5) * inv_w + dx * d;
            let v = (y as f32 + 0.5) * inv_h + dy * d;
            g.sample_bilinear(u, v, wrap)
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let d = (guide.get(x, y) - 0.5) * strength;
            let u = (x as f32 + 0.5) * inv_w + dx * d;
            let v = (y as f32 + 0.5) * inv_h + dy * d;
            c.sample_bilinear(u, v, wrap)
        })),
    }
}

/// Vector warp driven by R (`dx`) and G (`dy`) channels of a Color map centered at `0.5`.
pub fn op_vector_warp(src: &Buf, vec_map: &ColorBuf, strength: f32, wrap: WrapMode) -> Buf {
    let (w, h) = src.dims();
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let rgb = vec_map.get(x, y);
            let du = (rgb[0] - 0.5) * 2.0 * strength;
            let dv = (rgb[1] - 0.5) * 2.0 * strength;
            let u = (x as f32 + 0.5) * inv_w + du;
            let v = (y as f32 + 0.5) * inv_h + dv;
            g.sample_bilinear(u, v, wrap)
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let rgb = vec_map.get(x, y);
            let du = (rgb[0] - 0.5) * 2.0 * strength;
            let dv = (rgb[1] - 0.5) * 2.0 * strength;
            let u = (x as f32 + 0.5) * inv_w + du;
            let v = (y as f32 + 0.5) * inv_h + dv;
            c.sample_bilinear(u, v, wrap)
        })),
    }
}

/// 2D affine transform (tile, offset, rotate) with configurable wrap mode.
pub fn op_transform(
    src: &Buf,
    tile_x: f32,
    tile_y: f32,
    off_x: f32,
    off_y: f32,
    rot_deg: f32,
    wrap: WrapMode,
) -> Buf {
    let (w, h) = src.dims();
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let rad = rot_deg.to_radians();
    let (sr, cr) = rad.sin_cos();

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let u = (x as f32 + 0.5) * inv_w - 0.5;
            let v = (y as f32 + 0.5) * inv_h - 0.5;
            let ru = (u * cr + v * sr) * tile_x + 0.5 + off_x;
            let rv = (-u * sr + v * cr) * tile_y + 0.5 + off_y;
            g.sample_bilinear(ru, rv, wrap)
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let u = (x as f32 + 0.5) * inv_w - 0.5;
            let v = (y as f32 + 0.5) * inv_h - 0.5;
            let ru = (u * cr + v * sr) * tile_x + 0.5 + off_x;
            let rv = (-u * sr + v * cr) * tile_y + 0.5 + off_y;
            c.sample_bilinear(ru, rv, wrap)
        })),
    }
}

/// Quantize grayscale into `steps` terraces with smoothstep blending.
pub fn op_quantize(src: &GrayBuf, steps: usize, smooth: f32) -> GrayBuf {
    let n = steps.max(2) as f32;
    let sm = smooth.clamp(0.0, 0.5);
    let data = src
        .data
        .iter()
        .map(|&v| {
            let scaled = v.clamp(0.0, 0.9999) * n;
            let idx = scaled.floor();
            let frac = scaled - idx;
            let t = if sm <= 1e-4 {
                0.0
            } else {
                let s = ((frac - (1.0 - sm)) / sm).clamp(0.0, 1.0);
                s * s * (3.0 - 2.0 * s)
            };
            ((idx + t) / (n - 1.0)).clamp(0.0, 1.0)
        })
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

// ---------- Linear-time Exact Periodic 2D Euclidean Distance Transform ----------

/// Felzenszwalb-Huttenlocher 1D squared Euclidean distance transform in O(n).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut k = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f32;
        out[q] = d * d + f[v[k]];
    }
}

/// Exact 2D Euclidean distance in pixel units from pixels where `is_seed(i) == true`.
fn edt_2d_pixels(w: usize, h: usize, is_seed: &[bool], wrap: WrapMode) -> Vec<f32> {
    const INF: f32 = 1e14;
    let mut tmp = vec![0.0f32; w * h];
    let wrap_x = wrap.wrap_x();
    let wrap_y = wrap.wrap_y();

    // Pass 1: horizontal 1D EDT per row (parallelized)
    let nt = crate::buffer::thread_count(h);
    let run_rows = |y0: usize, rows: usize, chunk: &mut [f32]| {
        let ext = if wrap_x { w * 3 } else { w };
        let mut f = vec![INF; ext];
        let mut out = vec![0.0f32; ext];
        let mut v = vec![0usize; ext];
        let mut z = vec![0.0f32; ext + 1];
        for ry in 0..rows {
            let y = y0 + ry;
            let row_seed = &is_seed[y * w..(y + 1) * w];
            if wrap_x {
                for x in 0..w {
                    let val = if row_seed[x] { 0.0 } else { INF };
                    f[x] = val;
                    f[x + w] = val;
                    f[x + 2 * w] = val;
                }
                edt_1d(&f, &mut out, &mut v, &mut z);
                chunk[ry * w..(ry + 1) * w].copy_from_slice(&out[w..2 * w]);
            } else {
                for x in 0..w {
                    f[x] = if row_seed[x] { 0.0 } else { INF };
                }
                edt_1d(&f, &mut out, &mut v, &mut z);
                chunk[ry * w..(ry + 1) * w].copy_from_slice(&out[..w]);
            }
        }
    };

    if nt <= 1 {
        run_rows(0, h, &mut tmp);
    } else {
        let chunk_rows = (h + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ti, chunk) in tmp.chunks_mut(chunk_rows * w).enumerate() {
                let y0 = ti * chunk_rows;
                let rows = chunk.len() / w;
                s.spawn(move || run_rows(y0, rows, chunk));
            }
        });
    }

    // Pass 2: vertical 1D EDT per column (store transposed or direct stride)
    let mut dist = vec![0.0f32; w * h];
    let ext = if wrap_y { h * 3 } else { h };
    let mut f = vec![INF; ext];
    let mut out = vec![0.0f32; ext];
    let mut v = vec![0usize; ext];
    let mut z = vec![0.0f32; ext + 1];
    for x in 0..w {
        if wrap_y {
            for y in 0..h {
                let val = tmp[y * w + x];
                f[y] = val;
                f[y + h] = val;
                f[y + 2 * h] = val;
            }
            edt_1d(&f, &mut out, &mut v, &mut z);
            for y in 0..h {
                dist[y * w + x] = out[y + h].sqrt();
            }
        } else {
            for y in 0..h {
                f[y] = tmp[y * w + x];
            }
            edt_1d(&f, &mut out, &mut v, &mut z);
            for y in 0..h {
                dist[y * w + x] = out[y].sqrt();
            }
        }
    }
    dist
}

/// Exact periodic 2D Euclidean distance transform normalized over `max_dist` UV units.
pub fn op_distance(
    mask: &GrayBuf,
    thresh: f32,
    max_dist: f32,
    inside: bool,
    wrap: WrapMode,
) -> GrayBuf {
    let w = mask.w;
    let h = mask.h;
    let max_px = (max_dist.max(1e-4) * w.max(h) as f32).max(1.0);
    let seeds: Vec<bool> = mask
        .data
        .iter()
        .map(|&v| if inside { v < thresh } else { v >= thresh })
        .collect();
    let dist_px = edt_2d_pixels(w, h, &seeds, wrap);
    let data = dist_px
        .iter()
        .map(|&d| {
            if inside {
                (d / max_px).clamp(0.0, 1.0)
            } else {
                (1.0 - d / max_px).clamp(0.0, 1.0)
            }
        })
        .collect();
    GrayBuf { w, h, data }
}

/// Substance-style Bevel (signed Euclidean distance + smooth profile).
pub fn op_bevel(mask: &GrayBuf, dist: f32, smooth: f32, thresh: f32, wrap: WrapMode) -> GrayBuf {
    let w = mask.w;
    let h = mask.h;
    let max_px = (dist.abs().max(1e-4) * w.max(h) as f32).max(1.0);
    let bg_seeds: Vec<bool> = mask.data.iter().map(|&v| v < thresh).collect();
    let fg_seeds: Vec<bool> = mask.data.iter().map(|&v| v >= thresh).collect();
    let d_in = edt_2d_pixels(w, h, &bg_seeds, wrap);
    let d_out = edt_2d_pixels(w, h, &fg_seeds, wrap);
    let sm = smooth.clamp(0.0, 1.0);

    let data = (0..w * h)
        .map(|i| {
            let sd = if dist >= 0.0 {
                (d_in[i] - d_out[i]) / max_px
            } else {
                (d_out[i] - d_in[i]) / max_px
            };
            let lin = (sd * 0.5 + 0.5).clamp(0.0, 1.0);
            let s = lin * lin * (3.0 - 2.0 * lin);
            lin * (1.0 - sm) + s * sm
        })
        .collect();
    GrayBuf { w, h, data }
}

/// Substance-style Edge Detect: finds borders between distinct grayscale regions and outputs
/// white islands separated by black grooves of UV width `width`.
pub fn op_edge_detect(
    src: &GrayBuf,
    width: f32,
    roundness: f32,
    tol: f32,
    wrap: WrapMode,
) -> GrayBuf {
    let w = src.w;
    let h = src.h;
    let t = tol.clamp(0.001, 0.99);
    let mut is_edge = vec![false; w * h];
    for y in 0..h {
        let iy = y as i32;
        for x in 0..w {
            let ix = x as i32;
            let c = src.get(x, y);
            let r = src.get_wrapped(ix + 1, iy, wrap);
            let d = src.get_wrapped(ix, iy + 1, wrap);
            let l = src.get_wrapped(ix - 1, iy, wrap);
            let u = src.get_wrapped(ix, iy - 1, wrap);
            if (c - r).abs() > t
                || (c - d).abs() > t
                || (c - l).abs() > t
                || (c - u).abs() > t
            {
                is_edge[y * w + x] = true;
            }
        }
    }

    let dist_px = edt_2d_pixels(w, h, &is_edge, wrap);
    let half_w_px = (width.max(0.001) * 0.5 * w.max(h) as f32).max(0.5);
    let soft = (0.5 + roundness.clamp(0.0, 1.0) * half_w_px).max(0.5);

    let data = dist_px
        .iter()
        .map(|&d| {
            let x = ((d - half_w_px) / soft + 0.5).clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        })
        .collect();
    GrayBuf { w, h, data }
}

// ---------- Periodic 4-Connected Flood Fill ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloodFillMode {
    Id,
    GradX,
    GradY,
    RandGrad,
    Size,
}

impl FloodFillMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "id" | "random" => Some(FloodFillMode::Id),
            "grad_x" | "gx" => Some(FloodFillMode::GradX),
            "grad_y" | "gy" => Some(FloodFillMode::GradY),
            "rand_grad" | "rgrad" => Some(FloodFillMode::RandGrad),
            "size" | "area" => Some(FloodFillMode::Size),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            FloodFillMode::Id => "id",
            FloodFillMode::GradX => "grad_x",
            FloodFillMode::GradY => "grad_y",
            FloodFillMode::RandGrad => "rand_grad",
            FloodFillMode::Size => "size",
        }
    }
}

/// Periodic 4-connected island analysis on foreground pixels (`mask >= thresh`).
pub fn op_flood_fill(
    mask: &GrayBuf,
    thresh: f32,
    mode: FloodFillMode,
    seed: u64,
    wrap: WrapMode,
) -> GrayBuf {
    let w = mask.w;
    let h = mask.h;
    let n = w * h;
    let wrap_x = wrap.wrap_x();
    let wrap_y = wrap.wrap_y();

    let mut visited = vec![false; n];
    let mut out = vec![0.0f32; n];
    let mut islands: Vec<Vec<(usize, i32, i32)>> = Vec::new();
    let mut queue: Vec<(usize, usize, i32, i32)> = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let start = sy * w + sx;
            if visited[start] || mask.data[start] < thresh {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push((sx, sy, 0, 0));
            let mut pixels: Vec<(usize, i32, i32)> = Vec::new();
            let mut head = 0;

            while head < queue.len() {
                let (cx, cy, ux, uy) = queue[head];
                head += 1;
                pixels.push((cy * w + cx, ux, uy));

                const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
                for &(dx, dy) in &DIRS {
                    let nx_i = cx as i32 + dx;
                    let ny_i = cy as i32 + dy;
                    if (!wrap_x && (nx_i < 0 || nx_i >= w as i32))
                        || (!wrap_y && (ny_i < 0 || ny_i >= h as i32))
                    {
                        continue;
                    }
                    let nx = crate::buffer::wrap_coord(nx_i, w, wrap_x);
                    let ny = crate::buffer::wrap_coord(ny_i, h, wrap_y);
                    let nidx = ny * w + nx;
                    if !visited[nidx] && mask.data[nidx] >= thresh {
                        visited[nidx] = true;
                        queue.push((nx, ny, ux + dx, uy + dy));
                    }
                }
            }
            islands.push(pixels);
        }
    }

    let max_area = islands.iter().map(|v| v.len()).max().unwrap_or(1).max(1) as f32;

    for (i_idx, pixels) in islands.iter().enumerate() {
        let h_val = crate::buffer::hash_2d_f32(i_idx as i32, pixels.len() as i32, seed);
        match mode {
            FloodFillMode::Id => {
                let v = 0.05 + 0.95 * h_val;
                for &(pidx, _, _) in pixels {
                    out[pidx] = v;
                }
            }
            FloodFillMode::Size => {
                let v = (pixels.len() as f32 / max_area).clamp(0.0, 1.0);
                for &(pidx, _, _) in pixels {
                    out[pidx] = v;
                }
            }
            FloodFillMode::GradX => {
                let mut lo = i32::MAX;
                let mut hi = i32::MIN;
                for &(_, ux, _) in pixels {
                    lo = lo.min(ux);
                    hi = hi.max(ux);
                }
                let span = (hi - lo).max(1) as f32;
                for &(pidx, ux, _) in pixels {
                    out[pidx] = ((ux - lo) as f32 / span).clamp(0.0, 1.0);
                }
            }
            FloodFillMode::GradY => {
                let mut lo = i32::MAX;
                let mut hi = i32::MIN;
                for &(_, _, uy) in pixels {
                    lo = lo.min(uy);
                    hi = hi.max(uy);
                }
                let span = (hi - lo).max(1) as f32;
                for &(pidx, _, uy) in pixels {
                    out[pidx] = ((uy - lo) as f32 / span).clamp(0.0, 1.0);
                }
            }
            FloodFillMode::RandGrad => {
                let ang_idx = (crate::buffer::hash_2d(i_idx as i32, 777, seed) & 63) as usize;
                let [ca, sa] = crate::buffer::UNIT_CIRCLE_64[ang_idx];
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &(_, ux, uy) in pixels {
                    let p = ux as f32 * ca + uy as f32 * sa;
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                let span = (hi - lo).max(1e-4);
                for &(pidx, ux, uy) in pixels {
                    let p = ux as f32 * ca + uy as f32 * sa;
                    out[pidx] = ((p - lo) / span).clamp(0.0, 1.0);
                }
            }
        }
    }

    GrayBuf { w, h, data: out }
}
