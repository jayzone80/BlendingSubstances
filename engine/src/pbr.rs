use std::f32::consts::TAU;

use crate::buffer::{thread_count, GrayBuf, WrapMode};
use crate::ops::filters::op_blur_gray;

/// Derive tangent-space unit normals (`+X` right, `+Y` up, `+Z` out — OpenGL convention)
/// from a normalized `0..=1` heightmap using a 3x3 Scharr kernel.
pub fn normal_from_height(
    height: &GrayBuf,
    tile_w: f32,
    tile_h: f32,
    depth: f32,
    wrap: WrapMode,
) -> Vec<[f32; 3]> {
    let w = height.w;
    let h = height.h;
    let dx_world = (tile_w / w as f32).max(1e-6);
    let dy_world = (tile_h / h as f32).max(1e-6);

    let mut out = vec![[0.0f32, 0.0, 1.0]; w * h];
    let nt = thread_count(h);
    let compute_row = |y: usize, row: &mut [[f32; 3]]| {
        let iy = y as i32;
        for x in 0..w {
            let ix = x as i32;
            let tl = height.get_wrapped(ix - 1, iy - 1, wrap) * depth;
            let tc = height.get_wrapped(ix, iy - 1, wrap) * depth;
            let tr = height.get_wrapped(ix + 1, iy - 1, wrap) * depth;
            let ml = height.get_wrapped(ix - 1, iy, wrap) * depth;
            let mr = height.get_wrapped(ix + 1, iy, wrap) * depth;
            let bl = height.get_wrapped(ix - 1, iy + 1, wrap) * depth;
            let bc = height.get_wrapped(ix, iy + 1, wrap) * depth;
            let br = height.get_wrapped(ix + 1, iy + 1, wrap) * depth;

            let dh_dx = ((3.0 * tr + 10.0 * mr + 3.0 * br) - (3.0 * tl + 10.0 * ml + 3.0 * bl))
                / (32.0 * dx_world);
            // Image Y increases downward; OpenGL +Y points upward.
            let dh_dy_img =
                ((3.0 * bl + 10.0 * bc + 3.0 * br) - (3.0 * tl + 10.0 * tc + 3.0 * tr))
                    / (32.0 * dy_world);
            let nx = -dh_dx;
            let ny = dh_dy_img;
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            row[x] = [nx * inv, ny * inv, nz * inv];
        }
    };

    if nt <= 1 {
        for y in 0..h {
            compute_row(y, &mut out[y * w..(y + 1) * w]);
        }
    } else {
        let chunk_rows = (h + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ti, chunk) in out.chunks_mut(chunk_rows * w).enumerate() {
                let y0 = ti * chunk_rows;
                s.spawn(move || {
                    let rows = chunk.len() / w;
                    for ry in 0..rows {
                        compute_row(y0 + ry, &mut chunk[ry * w..(ry + 1) * w]);
                    }
                });
            }
        });
    }
    out
}

/// Curvature map centered at `0.5` (`>0.5` convex highlights/edges, `<0.5` concave cavities).
pub fn curvature_from_height(
    height: &GrayBuf,
    radius_px: f32,
    strength: f32,
    wrap: WrapMode,
) -> GrayBuf {
    let blurred = op_blur_gray(height, radius_px.max(0.5), 0.0, 0.0, wrap);
    let mut data = Vec::with_capacity(height.w * height.h);
    let scale = strength * 4.0;
    for i in 0..height.data.len() {
        let diff = height.data[i] - blurred.data[i];
        data.push((0.5 + diff * scale).clamp(0.0, 1.0));
    }
    GrayBuf {
        w: height.w,
        h: height.h,
        data,
    }
}

/// Periodic Horizon-Based Ambient Occlusion (HBAO) from a normalized `0..=1` heightmap.
/// Precomputes `(dx_px, dy_px, inv_dist_w, atten)` tap offsets per direction/step for high throughput.
pub fn hbao_from_height(
    height: &GrayBuf,
    tile_w: f32,
    tile_h: f32,
    depth: f32,
    radius_uv: f32,
    strength: f32,
    dirs: usize,
    wrap: WrapMode,
) -> GrayBuf {
    let w = height.w;
    let h = height.h;
    let n_dirs = dirs.clamp(4, 32);
    let max_px = (radius_uv * w.max(h) as f32).clamp(2.0, (w.max(h) as f32) * 0.25);
    let steps = (max_px.sqrt() * 1.6).round().clamp(4.0, 9.0) as usize;
    let dx_world = tile_w / w as f32;
    let dy_world = tile_h / h as f32;

    #[derive(Clone, Copy)]
    struct Tap {
        ox: i32,
        oy: i32,
        depth_over_dist: f32,
        atten: f32,
    }

    let mut dir_taps: Vec<Vec<Tap>> = Vec::with_capacity(n_dirs);
    for d in 0..n_dirs {
        let ang = (d as f32 + 0.37) * TAU / n_dirs as f32;
        let (dy, dx) = ang.sin_cos();
        let mut taps = Vec::with_capacity(steps);
        let mut prev = (0i32, 0i32);
        for st in 1..=steps {
            let frac = (st as f32) / (steps as f32);
            let r_px = (frac * frac * max_px).max(1.0);
            let ox = (dx * r_px).round() as i32;
            let oy = (dy * r_px).round() as i32;
            if (ox == 0 && oy == 0) || (ox, oy) == prev {
                continue;
            }
            prev = (ox, oy);
            let dist_w = ((ox as f32 * dx_world).powi(2) + (oy as f32 * dy_world).powi(2)).sqrt();
            if dist_w > 1e-6 {
                taps.push(Tap {
                    ox,
                    oy,
                    depth_over_dist: depth / dist_w,
                    atten: 1.0 - frac * frac,
                });
            }
        }
        dir_taps.push(taps);
    }

    let inv_dirs = 1.0 / n_dirs as f32;
    let wrap_x = wrap.wrap_x();
    let wrap_y = wrap.wrap_y();
    let pow2 = w.is_power_of_two() && h.is_power_of_two() && wrap_x && wrap_y;
    let w_mask = w.wrapping_sub(1);
    let h_mask = h.wrapping_sub(1);
    let data = &height.data;

    GrayBuf::from_fn(w, h, |x, y| {
        let h0 = data[y * w + x];
        let ix = x as i32;
        let iy = y as i32;
        let mut occ = 0.0f32;
        for taps in &dir_taps {
            let mut max_sin = 0.0f32;
            for tap in taps {
                let sample = if pow2 {
                    let sx = ((ix + tap.ox) as usize) & w_mask;
                    let sy = ((iy + tap.oy) as usize) & h_mask;
                    data[sy * w + sx]
                } else {
                    height.get_wrapped(ix + tap.ox, iy + tap.oy, wrap)
                };
                let dh = sample - h0;
                if dh > 1e-4 {
                    let slope = dh * tap.depth_over_dist;
                    // sin(atan(slope)) = slope / sqrt(1 + slope^2)
                    let sin_h = slope / (1.0 + slope * slope).sqrt();
                    let val = sin_h * tap.atten;
                    if val > max_sin {
                        max_sin = val;
                    }
                }
            }
            occ += max_sin;
        }
        let ao = 1.0 - (occ * inv_dirs) * strength;
        ao.clamp(0.05, 1.0)
    })
}

fn axis_seam_ratio(edge_mean: f32, inner_mean: f32) -> f32 {
    if edge_mean < 1e-6 && inner_mean < 1e-6 {
        1.0
    } else if inner_mean < 1e-6 {
        (edge_mean / 1e-6).min(999.0)
    } else {
        edge_mean / inner_mean
    }
}

pub fn measure_seam_gray(buf: &GrayBuf, wrap: WrapMode) -> f32 {
    let w = buf.w;
    let h = buf.h;
    let mut ratio: Option<f32> = None;
    if wrap.wrap_x() && w >= 4 {
        let mut edge_sum = 0.0f64;
        let mut inner_sum = 0.0f64;
        for y in 0..h {
            let row = y * w;
            edge_sum += (buf.data[row] - buf.data[row + w - 1]).abs() as f64;
            for x in 0..(w - 1) {
                inner_sum += (buf.data[row + x + 1] - buf.data[row + x]).abs() as f64;
            }
        }
        let r = axis_seam_ratio(
            (edge_sum / h as f64) as f32,
            (inner_sum / (h * (w - 1)) as f64) as f32,
        );
        ratio = Some(ratio.map_or(r, |prev| prev.max(r)));
    }
    if wrap.wrap_y() && h >= 4 {
        let mut edge_sum = 0.0f64;
        let mut inner_sum = 0.0f64;
        let last = (h - 1) * w;
        for x in 0..w {
            edge_sum += (buf.data[x] - buf.data[last + x]).abs() as f64;
        }
        for y in 0..(h - 1) {
            let r0 = y * w;
            let r1 = (y + 1) * w;
            for x in 0..w {
                inner_sum += (buf.data[r1 + x] - buf.data[r0 + x]).abs() as f64;
            }
        }
        let r = axis_seam_ratio(
            (edge_sum / w as f64) as f32,
            (inner_sum / ((h - 1) * w) as f64) as f32,
        );
        ratio = Some(ratio.map_or(r, |prev| prev.max(r)));
    }
    ratio.unwrap_or(0.0)
}

pub fn measure_seam_vec3(buf: &[[f32; 3]], w: usize, h: usize, wrap: WrapMode) -> f32 {
    let dist = |a: [f32; 3], b: [f32; 3]| -> f64 {
        let dx = (a[0] - b[0]) as f64;
        let dy = (a[1] - b[1]) as f64;
        let dz = (a[2] - b[2]) as f64;
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let mut ratio: Option<f32> = None;
    if wrap.wrap_x() && w >= 4 {
        let mut edge_sum = 0.0f64;
        let mut inner_sum = 0.0f64;
        for y in 0..h {
            let row = y * w;
            edge_sum += dist(buf[row], buf[row + w - 1]);
            for x in 0..(w - 1) {
                inner_sum += dist(buf[row + x + 1], buf[row + x]);
            }
        }
        let r = axis_seam_ratio(
            (edge_sum / h as f64) as f32,
            (inner_sum / (h * (w - 1)) as f64) as f32,
        );
        ratio = Some(ratio.map_or(r, |prev| prev.max(r)));
    }
    if wrap.wrap_y() && h >= 4 {
        let mut edge_sum = 0.0f64;
        let mut inner_sum = 0.0f64;
        let last = (h - 1) * w;
        for x in 0..w {
            edge_sum += dist(buf[x], buf[last + x]);
        }
        for y in 0..(h - 1) {
            let r0 = y * w;
            let r1 = (y + 1) * w;
            for x in 0..w {
                inner_sum += dist(buf[r1 + x], buf[r0 + x]);
            }
        }
        let r = axis_seam_ratio(
            (edge_sum / w as f64) as f32,
            (inner_sum / ((h - 1) * w) as f64) as f32,
        );
        ratio = Some(ratio.map_or(r, |prev| prev.max(r)));
    }
    ratio.unwrap_or(0.0)
}
