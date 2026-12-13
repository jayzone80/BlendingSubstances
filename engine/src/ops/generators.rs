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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShapeKind {
    Disc,
    Box,
    Paraboloid,
    Cone,
    Pyramid,
    Blade,
    Polygon,
}

impl ShapeKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "disc" | "circle" | "sphere" => Some(ShapeKind::Disc),
            "box" | "rect" | "square" => Some(ShapeKind::Box),
            "paraboloid" | "dome" | "bell" => Some(ShapeKind::Paraboloid),
            "cone" | "spike" => Some(ShapeKind::Cone),
            "pyramid" | "diamond" => Some(ShapeKind::Pyramid),
            "blade" | "grass" | "leaf" => Some(ShapeKind::Blade),
            "polygon" | "poly" | "hex" => Some(ShapeKind::Polygon),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ShapeKind::Disc => "disc",
            ShapeKind::Box => "box",
            ShapeKind::Paraboloid => "paraboloid",
            ShapeKind::Cone => "cone",
            ShapeKind::Pyramid => "pyramid",
            ShapeKind::Blade => "blade",
            ShapeKind::Polygon => "polygon",
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gen_shape(
    w: usize,
    h: usize,
    kind: ShapeKind,
    sx: f32,
    sy: f32,
    cx: f32,
    cy: f32,
    bevel: f32,
    rot_deg: f32,
    curve: f32,
    sides: usize,
    wrap: WrapMode,
) -> GrayBuf {
    let rad = rot_deg.to_radians();
    let (sr, cr) = rad.sin_cos();
    let hw = (sx * 0.5).max(1e-4);
    let hh = (sy * 0.5).max(1e-4);
    let bev = bevel.max(1e-4);
    let n_sides = sides.clamp(3, 16) as f32;
    let sector = std::f32::consts::TAU / n_sides;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    GrayBuf::from_fn(w, h, |x, y| {
        let mut px = (x as f32 + 0.5) * inv_w - cx;
        let mut py = (y as f32 + 0.5) * inv_h - cy;
        if wrap.wrap_x() {
            px -= px.round();
        }
        if wrap.wrap_y() {
            py -= py.round();
        }
        let rx = px * cr + py * sr;
        let ry = -px * sr + py * cr;

        match kind {
            ShapeKind::Disc => {
                let r = ((rx / hw).powi(2) + (ry / hh).powi(2)).sqrt();
                ((1.0 - r) / bev).clamp(0.0, 1.0)
            }
            ShapeKind::Paraboloid => {
                let r2 = (rx / hw).powi(2) + (ry / hh).powi(2);
                (1.0 - r2).clamp(0.0, 1.0)
            }
            ShapeKind::Cone => {
                let r = ((rx / hw).powi(2) + (ry / hh).powi(2)).sqrt();
                (1.0 - r).clamp(0.0, 1.0)
            }
            ShapeKind::Box => {
                let dx = hw - rx.abs();
                let dy = hh - ry.abs();
                (dx.min(dy) / bev).clamp(0.0, 1.0)
            }
            ShapeKind::Pyramid => {
                let nx = 1.0 - (rx.abs() / hw);
                let ny = 1.0 - (ry.abs() / hh);
                nx.min(ny).clamp(0.0, 1.0)
            }
            ShapeKind::Polygon => {
                let nx = rx / hw;
                let ny = ry / hh;
                let ang = ny.atan2(nx) + std::f32::consts::PI;
                let r = (nx * nx + ny * ny).sqrt();
                let d_poly = ((0.5 + (ang / sector).floor()) * sector - ang).cos() * r;
                let apothem = (sector * 0.5).cos();
                ((apothem - d_poly) / bev).clamp(0.0, 1.0)
            }
            ShapeKind::Blade => {
                let t = (0.5 - ry / (2.0 * hh)).clamp(0.0, 1.0);
                if ry.abs() > hh {
                    return 0.0;
                }
                let bend = curve * t * t * hw * 2.5;
                let bx = rx - bend;
                let width_t =
                    hw * (1.0 - t * t).powf(0.75) * (0.35 + 0.65 * (t * 4.0).min(1.0));
                if width_t <= 1e-5 {
                    return 0.0;
                }
                let profile = 1.0 - (bx.abs() / width_t);
                if profile <= 0.0 {
                    return 0.0;
                }
                let ridge = profile.powf(0.65);
                let base_fade = (t * 6.0).min(1.0);
                let tip_fade = ((1.0 - t) * 5.0).min(1.0);
                (ridge * base_fade * tip_fade * (0.45 + 0.55 * t)).clamp(0.0, 1.0)
            }
        }
    })
}

pub fn gen_gradient(
    w: usize,
    h: usize,
    angle_deg: f32,
    freq: f32,
    radial: bool,
    wave: bool,
) -> GrayBuf {
    let rad = angle_deg.to_radians();
    let (sy, cx) = rad.sin_cos();
    let f = freq.max(0.01);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    GrayBuf::from_fn(w, h, |x, y| {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;
        let p = if radial {
            let dx = u - 0.5;
            let dy = v - 0.5;
            ((dx * dx + dy * dy).sqrt() * 2.0) * f
        } else {
            ((u - 0.5) * cx + (v - 0.5) * sy + 0.5) * f
        };
        if wave {
            (0.5 + 0.5 * (p * std::f32::consts::TAU).sin()).clamp(0.0, 1.0)
        } else {
            p.rem_euclid(1.0)
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StampMode {
    Max,
    Add,
    Over,
}

impl StampMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "max" => Some(StampMode::Max),
            "add" => Some(StampMode::Add),
            "over" | "alpha" => Some(StampMode::Over),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            StampMode::Max => "max",
            StampMode::Add => "add",
            StampMode::Over => "over",
        }
    }
}

struct StampInstance {
    cx: f32,
    cy: f32,
    sx: f32,
    sy: f32,
    cos_r: f32,
    sin_r: f32,
    h_scale: f32,
    id: f32,
}

fn rasterize_stamps(
    stamp: &GrayBuf,
    w: usize,
    h: usize,
    instances: &[StampInstance],
    mode: StampMode,
    wrap: WrapMode,
) -> (GrayBuf, GrayBuf) {
    let mut h_data = vec![0.0f32; w * h];
    let mut id_data = vec![0.0f32; w * h];
    let wf = w as f32;
    let hf = h as f32;
    let inv_w = 1.0 / wf;
    let inv_h = 1.0 / hf;
    let wrap_x = wrap.wrap_x();
    let wrap_y = wrap.wrap_y();

    for inst in instances {
        let half_x = (inst.sx * 0.5).max(1e-4);
        let half_y = (inst.sy * 0.5).max(1e-4);
        let bound_u = half_x * inst.cos_r.abs() + half_y * inst.sin_r.abs();
        let bound_v = half_x * inst.sin_r.abs() + half_y * inst.cos_r.abs();

        let x0 = ((inst.cx - bound_u) * wf).floor() as i32;
        let x1 = ((inst.cx + bound_u) * wf).ceil() as i32;
        let y0 = ((inst.cy - bound_v) * hf).floor() as i32;
        let y1 = ((inst.cy + bound_v) * hf).ceil() as i32;

        let inv_sx = 1.0 / inst.sx.max(1e-4);
        let inv_sy = 1.0 / inst.sy.max(1e-4);

        for iy in y0..=y1 {
            if !wrap_y && (iy < 0 || iy >= h as i32) {
                continue;
            }
            let py = crate::buffer::wrap_coord(iy, h, wrap_y);
            let dv = (iy as f32 + 0.5) * inv_h - inst.cy;
            for ix in x0..=x1 {
                if !wrap_x && (ix < 0 || ix >= w as i32) {
                    continue;
                }
                let px = crate::buffer::wrap_coord(ix, w, wrap_x);
                let du = (ix as f32 + 0.5) * inv_w - inst.cx;

                let lu = (du * inst.cos_r + dv * inst.sin_r) * inv_sx + 0.5;
                let lv = (-du * inst.sin_r + dv * inst.cos_r) * inv_sy + 0.5;
                if !(0.0..=1.0).contains(&lu) || !(0.0..=1.0).contains(&lv) {
                    continue;
                }
                let s_val = stamp.sample_bilinear(lu, lv, WrapMode::None);
                if s_val <= 1e-4 {
                    continue;
                }
                let val = (s_val * inst.h_scale).clamp(0.0, 1.0);
                let idx = py * w + px;
                match mode {
                    StampMode::Max => {
                        if val > h_data[idx] {
                            h_data[idx] = val;
                            id_data[idx] = inst.id;
                        }
                    }
                    StampMode::Add => {
                        h_data[idx] = (h_data[idx] + val).clamp(0.0, 1.0);
                        if val > 0.05 {
                            id_data[idx] = inst.id;
                        }
                    }
                    StampMode::Over => {
                        let a = s_val.clamp(0.0, 1.0);
                        h_data[idx] = h_data[idx] * (1.0 - a) + val * a;
                        if a > 0.2 {
                            id_data[idx] = inst.id;
                        }
                    }
                }
            }
        }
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

#[derive(Debug, Clone, Copy)]
pub struct SplatterParams {
    pub count: usize,
    pub scale_min: f32,
    pub scale_max: f32,
    pub aspect: f32,
    pub rot_min: f32,
    pub rot_max: f32,
    pub h_min: f32,
    pub h_max: f32,
    pub mode: StampMode,
    pub seed: u64,
}

/// Toroidally wrapped stratified stamp scatter returning `(height, id)`.
pub fn op_splatter(
    stamp: &GrayBuf,
    mask: Option<&GrayBuf>,
    w: usize,
    h: usize,
    params: &SplatterParams,
    wrap: WrapMode,
) -> (GrayBuf, GrayBuf) {
    let count = params.count.clamp(1, 10_000);
    let grid = (count as f32).sqrt().ceil() as usize;
    let inv_grid = 1.0 / grid as f32;
    let mut instances = Vec::with_capacity(count);

    let mut idx = 0usize;
    'outer: for gy in 0..grid {
        for gx in 0..grid {
            if idx >= count {
                break 'outer;
            }
            let s = params.seed.wrapping_add(idx as u64 * 17389);
            let jx = hash_2d_f32(gx as i32, gy as i32, s);
            let jy = hash_2d_f32(gx as i32, gy as i32, s.wrapping_add(11));
            let cx = (gx as f32 + jx) * inv_grid;
            let cy = (gy as f32 + jy) * inv_grid;

            if let Some(m) = mask {
                let prob = m.sample_bilinear(cx, cy, wrap);
                let roll = hash_2d_f32(gx as i32, gy as i32, s.wrapping_add(23));
                if roll > prob {
                    idx += 1;
                    continue;
                }
            }

            let sc_t = hash_2d_f32(gx as i32, gy as i32, s.wrapping_add(37));
            let rot_t = hash_2d_f32(gx as i32, gy as i32, s.wrapping_add(53));
            let h_t = hash_2d_f32(gx as i32, gy as i32, s.wrapping_add(71));
            let id_t = hash_2d_f32(gx as i32, gy as i32, s.wrapping_add(97));

            let sc = params.scale_min + (params.scale_max - params.scale_min) * sc_t;
            let sx = sc.max(0.005);
            let sy = (sc * params.aspect.max(0.05)).max(0.005);
            let rot = (params.rot_min + (params.rot_max - params.rot_min) * rot_t).to_radians();
            let (sin_r, cos_r) = rot.sin_cos();
            let h_scale = params.h_min + (params.h_max - params.h_min) * h_t;

            instances.push(StampInstance {
                cx,
                cy,
                sx,
                sy,
                cos_r,
                sin_r,
                h_scale,
                id: 0.05 + 0.95 * id_t,
            });
            idx += 1;
        }
    }

    rasterize_stamps(stamp, w, h, &instances, params.mode, wrap)
}

#[derive(Debug, Clone, Copy)]
pub struct TileSamplerParams {
    pub rows: usize,
    pub cols: usize,
    pub stagger: f32,
    pub scale: f32,
    pub scale_rand: f32,
    pub scale_map_str: f32,
    pub rot_deg: f32,
    pub rot_rand: f32,
    pub rot_map_str: f32,
    pub pos_rand: f32,
    pub h_rand: f32,
    pub mask_thresh: f32,
    pub mode: StampMode,
    pub seed: u64,
}

/// Substance Designer-style map-driven Tile Sampler returning `(height, id)`.
pub fn op_tile_sampler(
    pattern: &GrayBuf,
    scale_map: Option<&GrayBuf>,
    rot_map: Option<&GrayBuf>,
    mask_map: Option<&GrayBuf>,
    w: usize,
    h: usize,
    p: &TileSamplerParams,
    wrap: WrapMode,
) -> (GrayBuf, GrayBuf) {
    let rows = p.rows.clamp(1, 64);
    let cols = p.cols.clamp(1, 64);
    let cell_w = 1.0 / cols as f32;
    let cell_h = 1.0 / rows as f32;
    let mut instances = Vec::with_capacity(rows * cols);

    for r in 0..rows {
        let row_shift = if r % 2 != 0 { p.stagger } else { 0.0 };
        for c in 0..cols {
            let ri = r as i32;
            let ci = c as i32;
            let jx = (hash_2d_f32(ci, ri, p.seed.wrapping_add(13)) - 0.5) * p.pos_rand;
            let jy = (hash_2d_f32(ci, ri, p.seed.wrapping_add(29)) - 0.5) * p.pos_rand;
            let cx = ((c as f32 + 0.5 + row_shift + jx) * cell_w).rem_euclid(1.0);
            let cy = ((r as f32 + 0.5 + jy) * cell_h).rem_euclid(1.0);

            if let Some(m) = mask_map {
                let mv = m.sample_bilinear(cx, cy, wrap);
                if mv < p.mask_thresh {
                    continue;
                }
            }

            let s_rnd = 1.0 + (hash_2d_f32(ci, ri, p.seed.wrapping_add(47)) - 0.5) * 2.0 * p.scale_rand;
            let s_map = scale_map
                .map(|m| 1.0 + (m.sample_bilinear(cx, cy, wrap) - 0.5) * 2.0 * p.scale_map_str)
                .unwrap_or(1.0);
            let sc = (p.scale * s_rnd * s_map).max(0.05);
            let sx = cell_w * sc;
            let sy = cell_h * sc;

            let r_rnd = (hash_2d_f32(ci, ri, p.seed.wrapping_add(61)) - 0.5) * 360.0 * p.rot_rand;
            let r_map = rot_map
                .map(|m| (m.sample_bilinear(cx, cy, wrap) - 0.5) * 360.0 * p.rot_map_str)
                .unwrap_or(0.0);
            let rot = (p.rot_deg + r_rnd + r_map).to_radians();
            let (sin_r, cos_r) = rot.sin_cos();

            let h_rnd =
                1.0 - hash_2d_f32(ci, ri, p.seed.wrapping_add(79)) * p.h_rand.clamp(0.0, 0.95);
            let id = 0.05 + 0.95 * hash_2d_f32(ci, ri, p.seed.wrapping_add(107));

            instances.push(StampInstance {
                cx,
                cy,
                sx,
                sy,
                cos_r,
                sin_r,
                h_scale: h_rnd.clamp(0.05, 1.0),
                id,
            });
        }
    }

    rasterize_stamps(pattern, w, h, &instances, p.mode, wrap)
}
