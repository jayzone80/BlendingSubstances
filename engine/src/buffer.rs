#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WrapMode {
    XY,
    X,
    Y,
    None,
}

impl WrapMode {
    #[inline]
    pub fn wrap_x(self) -> bool {
        matches!(self, WrapMode::XY | WrapMode::X)
    }

    #[inline]
    pub fn wrap_y(self) -> bool {
        matches!(self, WrapMode::XY | WrapMode::Y)
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "xy" | "both" | "tile" => Some(WrapMode::XY),
            "x" | "h" | "horiz" => Some(WrapMode::X),
            "y" | "v" | "vert" => Some(WrapMode::Y),
            "none" | "clamp" => Some(WrapMode::None),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            WrapMode::XY => "xy",
            WrapMode::X => "x",
            WrapMode::Y => "y",
            WrapMode::None => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormalConvention {
    OpenGL,
    DirectX,
}

impl NormalConvention {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gl" | "opengl" => Some(NormalConvention::OpenGL),
            "dx" | "directx" => Some(NormalConvention::DirectX),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            NormalConvention::OpenGL => "gl",
            NormalConvention::DirectX => "dx",
        }
    }
}

#[inline]
pub fn wrap_coord(i: i32, len: usize, wrap: bool) -> usize {
    if wrap {
        if len.is_power_of_two() {
            (i as usize) & (len - 1)
        } else {
            i.rem_euclid(len as i32) as usize
        }
    } else {
        i.clamp(0, len as i32 - 1) as usize
    }
}

/// 64-entry precomputed unit circle LUT `(cos, sin)` — avoids per-pixel `sin_cos()` in noise/tile kernels.
pub const UNIT_CIRCLE_64: [[f32; 2]; 64] = [
    [1.0000000, 0.0000000], [0.9951847, 0.0980171], [0.9807853, 0.1950903], [0.9569403, 0.2902847],
    [0.9238795, 0.3826834], [0.8819213, 0.4713967], [0.8314696, 0.5555702], [0.7730105, 0.6343933],
    [0.7071068, 0.7071068], [0.6343933, 0.7730105], [0.5555702, 0.8314696], [0.4713967, 0.8819213],
    [0.3826834, 0.9238795], [0.2902847, 0.9569403], [0.1950903, 0.9807853], [0.0980171, 0.9951847],
    [0.0000000, 1.0000000], [-0.0980171, 0.9951847], [-0.1950903, 0.9807853], [-0.2902847, 0.9569403],
    [-0.3826834, 0.9238795], [-0.4713967, 0.8819213], [-0.5555702, 0.8314696], [-0.6343933, 0.7730105],
    [-0.7071068, 0.7071068], [-0.7730105, 0.6343933], [-0.8314696, 0.5555702], [-0.8819213, 0.4713967],
    [-0.9238795, 0.3826834], [-0.9569403, 0.2902847], [-0.9807853, 0.1950903], [-0.9951847, 0.0980171],
    [-1.0000000, 0.0000000], [-0.9951847, -0.0980171], [-0.9807853, -0.1950903], [-0.9569403, -0.2902847],
    [-0.9238795, -0.3826834], [-0.8819213, -0.4713967], [-0.8314696, -0.5555702], [-0.7730105, -0.6343933],
    [-0.7071068, -0.7071068], [-0.6343933, -0.7730105], [-0.5555702, -0.8314696], [-0.4713967, -0.8819213],
    [-0.3826834, -0.9238795], [-0.2902847, -0.9569403], [-0.1950903, -0.9807853], [-0.0980171, -0.9951847],
    [0.0000000, -1.0000000], [0.0980171, -0.9951847], [0.1950903, -0.9807853], [0.2902847, -0.9569403],
    [0.3826834, -0.9238795], [0.4713967, -0.8819213], [0.5555702, -0.8314696], [0.6343933, -0.7730105],
    [0.7071068, -0.7071068], [0.7730105, -0.6343933], [0.8314696, -0.5555702], [0.8819213, -0.4713967],
    [0.9238795, -0.3826834], [0.9569403, -0.2902847], [0.9807853, -0.1950903], [0.9951847, -0.0980171],
];

#[inline]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_f32(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_linear_u8(u: u8) -> f32 {
    srgb_to_linear_f32(u as f32 / 255.0)
}

#[inline]
pub fn linear_to_srgb_u8(x: f32) -> u8 {
    (linear_to_srgb_f32(x) * 255.0).round().clamp(0.0, 255.0) as u8
}

pub fn parse_hex_linear(s: &str) -> Result<[f32; 3], String> {
    let hex = s.strip_prefix('#').ok_or_else(|| format!("invalid hex color '{s}'"))?;
    if hex.len() != 6 {
        return Err(format!("expected 6-digit #rrggbb color, got '{s}'"));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| format!("invalid hex color '{s}'"))?;
    let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| format!("invalid hex color '{s}'"))?;
    let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| format!("invalid hex color '{s}'"))?;
    Ok([srgb_to_linear_u8(r), srgb_to_linear_u8(g), srgb_to_linear_u8(b)])
}

pub fn format_hex_linear(rgb: [f32; 3]) -> String {
    format!(
        "#{:02x}{:02x}{:02x}",
        linear_to_srgb_u8(rgb[0]),
        linear_to_srgb_u8(rgb[1]),
        linear_to_srgb_u8(rgb[2])
    )
}

#[inline]
pub fn hash_2d(x: i32, y: i32, seed: u64) -> u64 {
    let mut z = (x as u32 as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (y as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn hash_2d_f32(x: i32, y: i32, seed: u64) -> f32 {
    ((hash_2d(x, y, seed) >> 40) as f32) * (1.0 / 16_777_216.0)
}

/// Deterministic fast 64-bit Merkle hasher (no external crates).
#[derive(Debug, Clone)]
pub struct MerkleHasher(u64);

impl MerkleHasher {
    pub fn new(tag: &str) -> Self {
        let mut h = Self(0xCBF2_9CE4_8422_2325);
        h.write_str(tag);
        h
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        let mut x = self.0 ^ v.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = x ^ (x >> 31);
    }

    #[inline]
    pub fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.write_u64(if v { 1 } else { 0 });
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        // Normalize -0.0 to +0.0 for deterministic hashing.
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        self.write_u64(bits as u64);
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        for chunk in s.as_bytes().chunks(8) {
            let mut acc = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                acc |= (b as u64) << (i * 8);
            }
            self.write_u64(acc);
        }
    }

    #[inline]
    pub fn finish(&self) -> u64 {
        self.0
    }
}

pub fn thread_count(h: usize) -> usize {
    if h < 64 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(h)
        .max(1)
}

#[derive(Debug, Clone)]
pub struct GrayBuf {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl GrayBuf {
    pub fn new(w: usize, h: usize, val: f32) -> Self {
        Self {
            w,
            h,
            data: vec![val; w * h],
        }
    }

    pub fn from_fn<F>(w: usize, h: usize, f: F) -> Self
    where
        F: Fn(usize, usize) -> f32 + Sync,
    {
        let mut data = vec![0.0f32; w * h];
        let nt = thread_count(h);
        if nt <= 1 {
            for y in 0..h {
                let row = &mut data[y * w..(y + 1) * w];
                for x in 0..w {
                    row[x] = f(x, y);
                }
            }
        } else {
            let chunk_rows = (h + nt - 1) / nt;
            let f_ref = &f;
            std::thread::scope(|s| {
                for (ti, chunk) in data.chunks_mut(chunk_rows * w).enumerate() {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || {
                        let rows = chunk.len() / w;
                        for ry in 0..rows {
                            let y = y0 + ry;
                            let row = &mut chunk[ry * w..(ry + 1) * w];
                            for x in 0..w {
                                row[x] = f_ref(x, y);
                            }
                        }
                    });
                }
            });
        }
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn get_wrapped(&self, x: i32, y: i32, wrap: WrapMode) -> f32 {
        let wx = wrap_coord(x, self.w, wrap.wrap_x());
        let wy = wrap_coord(y, self.h, wrap.wrap_y());
        self.data[wy * self.w + wx]
    }

    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap: WrapMode) -> f32 {
        let fx = u * self.w as f32 - 0.5;
        let fy = v * self.h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.get_wrapped(x0, y0, wrap);
        let c10 = self.get_wrapped(x0 + 1, y0, wrap);
        let c01 = self.get_wrapped(x0, y0 + 1, wrap);
        let c11 = self.get_wrapped(x0 + 1, y0 + 1, wrap);

        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        a + (b - a) * ty
    }

    #[inline]
    pub fn gradient(&self, x: usize, y: usize, wrap: WrapMode) -> (f32, f32) {
        let ix = x as i32;
        let iy = y as i32;
        let gx = (self.get_wrapped(ix + 1, iy, wrap) - self.get_wrapped(ix - 1, iy, wrap)) * 0.5;
        let gy = (self.get_wrapped(ix, iy + 1, wrap) - self.get_wrapped(ix, iy - 1, wrap)) * 0.5;
        (gx, gy)
    }

    pub fn min_max(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.data {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        (lo, hi)
    }
}

#[derive(Debug, Clone)]
pub struct ColorBuf {
    pub w: usize,
    pub h: usize,
    /// Linear RGB in `0..=1`
    pub data: Vec<[f32; 3]>,
}

impl ColorBuf {
    pub fn new(w: usize, h: usize, rgb: [f32; 3]) -> Self {
        Self {
            w,
            h,
            data: vec![rgb; w * h],
        }
    }

    pub fn from_fn<F>(w: usize, h: usize, f: F) -> Self
    where
        F: Fn(usize, usize) -> [f32; 3] + Sync,
    {
        let mut data = vec![[0.0f32; 3]; w * h];
        let nt = thread_count(h);
        if nt <= 1 {
            for y in 0..h {
                let row = &mut data[y * w..(y + 1) * w];
                for x in 0..w {
                    row[x] = f(x, y);
                }
            }
        } else {
            let chunk_rows = (h + nt - 1) / nt;
            let f_ref = &f;
            std::thread::scope(|s| {
                for (ti, chunk) in data.chunks_mut(chunk_rows * w).enumerate() {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || {
                        let rows = chunk.len() / w;
                        for ry in 0..rows {
                            let y = y0 + ry;
                            let row = &mut chunk[ry * w..(ry + 1) * w];
                            for x in 0..w {
                                row[x] = f_ref(x, y);
                            }
                        }
                    });
                }
            });
        }
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn get_wrapped(&self, x: i32, y: i32, wrap: WrapMode) -> [f32; 3] {
        let wx = wrap_coord(x, self.w, wrap.wrap_x());
        let wy = wrap_coord(y, self.h, wrap.wrap_y());
        self.data[wy * self.w + wx]
    }

    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap: WrapMode) -> [f32; 3] {
        let fx = u * self.w as f32 - 0.5;
        let fy = v * self.h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.get_wrapped(x0, y0, wrap);
        let c10 = self.get_wrapped(x0 + 1, y0, wrap);
        let c01 = self.get_wrapped(x0, y0 + 1, wrap);
        let c11 = self.get_wrapped(x0 + 1, y0 + 1, wrap);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let a = c00[c] + (c10[c] - c00[c]) * tx;
            let b = c01[c] + (c11[c] - c01[c]) * tx;
            out[c] = a + (b - a) * ty;
        }
        out
    }
}

#[derive(Debug, Clone)]
pub enum Buf {
    Gray(GrayBuf),
    Color(ColorBuf),
}

impl Buf {
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Buf::Gray(g) => (g.w, g.h),
            Buf::Color(c) => (c.w, c.h),
        }
    }

    pub fn as_gray(&self) -> Result<&GrayBuf, String> {
        match self {
            Buf::Gray(g) => Ok(g),
            Buf::Color(_) => Err("expected grayscale buffer, got color buffer".into()),
        }
    }

    pub fn to_color(&self) -> ColorBuf {
        match self {
            Buf::Color(c) => c.clone(),
            Buf::Gray(g) => ColorBuf {
                w: g.w,
                h: g.h,
                data: g.data.iter().map(|&v| [v, v, v]).collect(),
            },
        }
    }

    pub fn to_gray(&self) -> GrayBuf {
        match self {
            Buf::Gray(g) => g.clone(),
            Buf::Color(c) => GrayBuf {
                w: c.w,
                h: c.h,
                data: c
                    .data
                    .iter()
                    .map(|&rgb| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                    .collect(),
            },
        }
    }
}
