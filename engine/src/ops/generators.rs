use crate::buffer::{hash_2d, hash_2d_f32, GrayBuf, WrapMode, UNIT_CIRCLE_64};

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn grad_dot(ix: i32, iy: i32, dx: f32, dy: f32, seed: u64) -> f32 {
    let h = hash_2d(ix, iy, seed);
    let g = UNIT_CIRCLE_64[(h & 63) as usize];
    g[0] * dx + g[1] * dy
}

#[inline]
fn sample_perlin_periodic(u: f32, v: f32, px: i32, py: i32, wrap: WrapMode, seed: u64) -> f32 {
    let fx = u * px as f32;
    let fy = v * py as f32;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let dx = fx - x0 as f32;
    let dy = fy - y0 as f32;

    let (ix0, ix1) = if wrap.wrap_x() {
        (x0.rem_euclid(px), (x0 + 1).rem_euclid(px))
    } else {
        (x0, x0 + 1)
    };
    let (iy0, iy1) = if wrap.wrap_y() {
        (y0.rem_euclid(py), (y0 + 1).rem_euclid(py))
    } else {
        (y0, y0 + 1)
    };

    let n00 = grad_dot(ix0, iy0, dx, dy, seed);
    let n10 = grad_dot(ix1, iy0, dx - 1.0, dy, seed);
    let n01 = grad_dot(ix0, iy1, dx, dy - 1.0, seed);
    let n11 = grad_dot(ix1, iy1, dx - 1.0, dy - 1.0, seed);

    let ux = fade(dx);
    let uy = fade(dy);
    let nx0 = lerp(n00, n10, ux);
    let nx1 = lerp(n01, n11, ux);
    (lerp(nx0, nx1, uy) * 0.7071 + 0.5).clamp(0.0, 1.0)
}

pub fn gen_fbm(
    w: usize,
    h: usize,
    scale_x: f32,
    scale_y: f32,
    octaves: usize,
    lacunarity: f32,
    gain: f32,
    ridged: bool,
    seed: u64,
    wrap: WrapMode,
) -> GrayBuf {
    let base_px = scale_x.round().max(1.0) as i32;
    let base_py = scale_y.round().max(1.0) as i32;
    let octs = octaves.clamp(1, 12);
    let lac = lacunarity.round().max(1.0) as i32;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    GrayBuf::from_fn(w, h, |x, y| {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;
        let mut amp = 1.0f32;
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        let mut px = base_px;
        let mut py = base_py;
        for o in 0..octs {
            let n = sample_perlin_periodic(u, v, px, py, wrap, seed.wrapping_add(o as u64 * 997));
            let val = if ridged {
                let r = 1.0 - (n * 2.0 - 1.0).abs();
                r * r
            } else {
                n
            };
            sum += val * amp;
            norm += amp;
            amp *= gain;
            px = px.saturating_mul(lac).max(1);
            py = py.saturating_mul(lac).max(1);
        }
        (sum / norm.max(1e-6)).clamp(0.0, 1.0)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoronoiMode {
    F1,
    F2,
    F2MinusF1,
    Edge,
    Id,
}

impl VoronoiMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f1" | "dist" => Some(VoronoiMode::F1),
            "f2" => Some(VoronoiMode::F2),
            "f2_minus_f1" | "f2-f1" | "cracks" => Some(VoronoiMode::F2MinusF1),
            "edge" | "border" => Some(VoronoiMode::Edge),
            "id" | "cell" => Some(VoronoiMode::Id),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            VoronoiMode::F1 => "f1",
            VoronoiMode::F2 => "f2",
            VoronoiMode::F2MinusF1 => "f2_minus_f1",
            VoronoiMode::Edge => "edge",
            VoronoiMode::Id => "id",
        }
    }
}

pub fn gen_voronoi(
    w: usize,
    h: usize,
    scale_x: f32,
    scale_y: f32,
    jitter: f32,
    mode: VoronoiMode,
    seed: u64,
    wrap: WrapMode,
) -> GrayBuf {
    let sx = scale_x.round().max(1.0) as i32;
    let sy = scale_y.round().max(1.0) as i32;
    let jit = jitter.clamp(0.0, 1.0);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    GrayBuf::from_fn(w, h, |x, y| {
        let px = (x as f32 + 0.5) * inv_w * sx as f32;
        let py = (y as f32 + 0.5) * inv_h * sy as f32;
        let cx = px.floor() as i32;
        let cy = py.floor() as i32;

        let mut d1 = f32::INFINITY;
        let mut d2 = f32::INFINITY;
        let mut best_rx = 0.0f32;
        let mut best_ry = 0.0f32;
        let mut best_cell = (0i32, 0i32);

        for oy in -1..=1 {
            for ox in -1..=1 {
                let nx = cx + ox;
                let ny = cy + oy;
                let wx = if wrap.wrap_x() { nx.rem_euclid(sx) } else { nx };
                let wy = if wrap.wrap_y() { ny.rem_euclid(sy) } else { ny };
                let jx = (hash_2d_f32(wx, wy, seed) - 0.5) * jit + 0.5;
                let jy = (hash_2d_f32(wx, wy, seed.wrapping_add(1337)) - 0.5) * jit + 0.5;
                let rx = nx as f32 + jx - px;
                let ry = ny as f32 + jy - py;
                let d = (rx * rx + ry * ry).sqrt();
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    best_rx = rx;
                    best_ry = ry;
                    best_cell = (wx, wy);
                } else if d < d2 {
                    d2 = d;
                }
            }
        }

        match mode {
            VoronoiMode::F1 => d1.clamp(0.0, 1.0),
            VoronoiMode::F2 => (d2 * 0.7071).clamp(0.0, 1.0),
            VoronoiMode::F2MinusF1 => (d2 - d1).clamp(0.0, 1.0),
            VoronoiMode::Id => hash_2d_f32(best_cell.0, best_cell.1, seed.wrapping_add(4242)),
            VoronoiMode::Edge => {
                let mut min_edge = f32::INFINITY;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let nx = cx + ox;
                        let ny = cy + oy;
                        let wx = if wrap.wrap_x() { nx.rem_euclid(sx) } else { nx };
                        let wy = if wrap.wrap_y() { ny.rem_euclid(sy) } else { ny };
                        let jx = (hash_2d_f32(wx, wy, seed) - 0.5) * jit + 0.5;
                        let jy = (hash_2d_f32(wx, wy, seed.wrapping_add(1337)) - 0.5) * jit + 0.5;
                        let rx = nx as f32 + jx - px;
                        let ry = ny as f32 + jy - py;
                        let dx = rx - best_rx;
                        let dy = ry - best_ry;
                        let len = (dx * dx + dy * dy).sqrt();
                        if len > 1e-5 {
                            let mx = 0.5 * (best_rx + rx);
                            let my = 0.5 * (best_ry + ry);
                            let ed = (mx * dx + my * dy) / len;
                            if ed < min_edge {
                                min_edge = ed;
                            }
                        }
                    }
                }
                (min_edge * 2.0).clamp(0.0, 1.0)
            }
        }
    })
}

/// Periodic staggered brick/tile grid producing `(height, id)` buffers.
/// `gap` and `bevel` are in UV space (`0..1`), scaled uniformly across X and Y so joints
/// have equal physical thickness horizontally and vertically.
pub fn gen_tile_grid(
    w: usize,
    h: usize,
    rows: usize,
    cols: usize,
    stagger: f32,
    gap: f32,
    bevel: f32,
    rand_h: f32,
    tilt: f32,
    seed: u64,
    wrap: WrapMode,
) -> (GrayBuf, GrayBuf) {
    let rows = rows.max(1);
    let cols = cols.max(1);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let cell_w = 1.0 / cols as f32;
    let cell_h = 1.0 / rows as f32;
    let half_gap = (gap * 0.5).max(0.0);
    let bev = bevel.max(1e-5);

    let mut h_data = vec![0.0f32; w * h];
    let mut id_data = vec![0.0f32; w * h];

    let compute_pixel = |x: usize, y: usize| -> (f32, f32) {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;

        let fy = v * rows as f32;
        let row_i = fy.floor() as i32;
        let ly = (fy - row_i as f32) * cell_h; // local y in UV units `[0, cell_h)`
        let row_w = if wrap.wrap_y() {
            row_i.rem_euclid(rows as i32)
        } else {
            row_i
        };

        let shift = if row_w.rem_euclid(2) != 0 {
            stagger
        } else {
            0.0
        };
        let fx = u * cols as f32 + shift;
        let col_i = fx.floor() as i32;
        let lx = (fx - col_i as f32) * cell_w; // local x in UV units `[0, cell_w)`
        let col_w = if wrap.wrap_x() {
            col_i.rem_euclid(cols as i32)
        } else {
            col_i
        };

        let dx = lx.min(cell_w - lx) - half_gap;
        let dy = ly.min(cell_h - ly) - half_gap;
        let d = dx.min(dy);
        if d <= 0.0 {
            return (0.0, 0.0);
        }

        // Smooth rounded bevel profile (quarter-circle blend with smoothstep for organic brick edges)
        let t = (d / bev).clamp(0.0, 1.0);
        let profile = t * t * (3.0 - 2.0 * t);

        let id_raw = hash_2d_f32(col_w, row_w, seed);
        let id_val = 0.05 + 0.95 * id_raw;

        let h_jitter = (hash_2d_f32(col_w, row_w, seed.wrapping_add(101)) - 0.5) * 2.0 * rand_h;
        let tilt_idx = (hash_2d(col_w, row_w, seed.wrapping_add(202)) & 63) as usize;
        let [tc, ts] = UNIT_CIRCLE_64[tilt_idx];
        let nx = (lx / cell_w) - 0.5;
        let ny = (ly / cell_h) - 0.5;
        let tilt_off = (nx * tc + ny * ts) * tilt;

        // Subtle crown in the middle of each brick so stylized bricks catch light nicely
        let crown = (1.0 - (nx * nx + ny * ny) * 0.4).clamp(0.85, 1.0);
        let base_h = (0.78 + h_jitter + tilt_off) * crown;
        let height = (base_h * profile).clamp(0.0, 1.0);
        (height, id_val)
    };

    let nt = crate::buffer::thread_count(h);
    if nt <= 1 {
        for y in 0..h {
            for x in 0..w {
                let (hv, iv) = compute_pixel(x, y);
                let idx = y * w + x;
                h_data[idx] = hv;
                id_data[idx] = iv;
            }
        }
    } else {
        let chunk_rows = (h + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ti, (h_chunk, id_chunk)) in h_data
                .chunks_mut(chunk_rows * w)
                .zip(id_data.chunks_mut(chunk_rows * w))
                .enumerate()
            {
                let y0 = ti * chunk_rows;
                s.spawn(move || {
                    let nrows = h_chunk.len() / w;
                    for ry in 0..nrows {
                        let y = y0 + ry;
                        for x in 0..w {
                            let (hv, iv) = compute_pixel(x, y);
                            let idx = ry * w + x;
                            h_chunk[idx] = hv;
                            id_chunk[idx] = iv;
                        }
                    }
                });
            }
        });
    }

    (
        GrayBuf { w, h, data: h_data },
        GrayBuf {
            w,
            h,
            data: id_data,
        },
    )
}
