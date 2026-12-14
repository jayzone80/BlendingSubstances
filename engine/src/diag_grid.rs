//! Diagnostic 0..1 UV coordinate grid & ruler overlay for texture/trim/decal inspection.
//!
//! Renders high-contrast major/minor gridlines and crisp `0.0..1.0` UV ruler badges
//! directly onto an RGBA f32 buffer with zero external dependencies.

/// 5x7 bitmap glyphs (each byte's low 5 bits = row pixels, MSB on left).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0; 7],
    }
}

struct Canvas<'a> {
    rgba: &'a mut [f32],
    w: usize,
    h: usize,
    bottom_up: bool,
}

impl<'a> Canvas<'a> {
    #[inline]
    fn blend_px(&mut self, sx: i32, sy: i32, col: [f32; 3], alpha: f32) {
        if sx < 0 || sy < 0 || sx >= self.w as i32 || sy >= self.h as i32 {
            return;
        }
        let by = if self.bottom_up {
            self.h - 1 - sy as usize
        } else {
            sy as usize
        };
        let i = (by * self.w + sx as usize) * 4;
        if i + 3 >= self.rgba.len() {
            return;
        }
        let inv = 1.0 - alpha;
        self.rgba[i] = self.rgba[i] * inv + col[0] * alpha;
        self.rgba[i + 1] = self.rgba[i + 1] * inv + col[1] * alpha;
        self.rgba[i + 2] = self.rgba[i + 2] * inv + col[2] * alpha;
        self.rgba[i + 3] = self.rgba[i + 3].max(alpha);
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, col: [f32; 3], alpha: f32) {
        let xa = x0.max(0);
        let xb = x1.min(self.w as i32 - 1);
        let ya = y0.max(0);
        let yb = y1.min(self.h as i32 - 1);
        for sy in ya..=yb {
            for sx in xa..=xb {
                self.blend_px(sx, sy, col, alpha);
            }
        }
    }

    fn draw_vline(&mut self, x: i32, col: [f32; 3], alpha: f32, shadow: bool) {
        for sy in 0..self.h as i32 {
            if shadow {
                self.blend_px(x - 1, sy, [0.02, 0.02, 0.02], alpha * 0.65);
                self.blend_px(x + 1, sy, [0.02, 0.02, 0.02], alpha * 0.65);
            }
            self.blend_px(x, sy, col, alpha);
        }
    }

    fn draw_hline(&mut self, y: i32, col: [f32; 3], alpha: f32, shadow: bool) {
        for sx in 0..self.w as i32 {
            if shadow {
                self.blend_px(sx, y - 1, [0.02, 0.02, 0.02], alpha * 0.65);
                self.blend_px(sx, y + 1, [0.02, 0.02, 0.02], alpha * 0.65);
            }
            self.blend_px(sx, y, col, alpha);
        }
    }

    fn draw_text_badge(
        &mut self,
        cx: i32,
        cy: i32,
        text: &str,
        scale: i32,
        fg: [f32; 3],
        bg: [f32; 3],
        bg_alpha: f32,
    ) {
        let n_chars = text.chars().count() as i32;
        if n_chars == 0 {
            return;
        }
        let glyph_w = 5 * scale;
        let glyph_h = 7 * scale;
        let gap = scale;
        let total_w = n_chars * glyph_w + (n_chars - 1) * gap;
        let pad = (2 * scale).max(2);

        let mut bx0 = cx - total_w / 2 - pad;
        let mut by0 = cy - glyph_h / 2 - pad;
        let bw = total_w + pad * 2;
        let bh = glyph_h + pad * 2;

        // Clamp inside canvas so edge labels never clip off-screen
        if bx0 < 2 {
            bx0 = 2;
        } else if bx0 + bw > self.w as i32 - 2 {
            bx0 = (self.w as i32 - 2 - bw).max(0);
        }
        if by0 < 2 {
            by0 = 2;
        } else if by0 + bh > self.h as i32 - 2 {
            by0 = (self.h as i32 - 2 - bh).max(0);
        }

        self.fill_rect(bx0, by0, bx0 + bw - 1, by0 + bh - 1, bg, bg_alpha);

        let mut gx = bx0 + pad;
        let gy = by0 + pad;
        for ch in text.chars() {
            let bits = glyph_5x7(ch);
            for (row_idx, &row_bits) in bits.iter().enumerate() {
                for col_idx in 0..5 {
                    if (row_bits >> (4 - col_idx)) & 1 != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                self.blend_px(
                                    gx + col_idx * scale + dx,
                                    gy + (row_idx as i32) * scale + dy,
                                    fg,
                                    0.98,
                                );
                            }
                        }
                    }
                }
            }
            gx += glyph_w + gap;
        }
    }
}

/// Draw a diagnostic `0.0 .. 1.0` UV coordinate grid and edge ruler badges onto an RGBA f32 buffer.
///
/// - `major_steps`: number of major divisions across `[0, 1]` (e.g. `10` -> ticks every `0.1`).
/// - `bottom_up`: `true` for Blender `bpy.data.images` (`y=0` is bottom / `V=0.0`),
///   `false` for standard top-down image buffers (`y=0` is top / `V=1.0`).
pub fn overlay_uv_grid_rgba_f32(
    rgba: &mut [f32],
    w: usize,
    h: usize,
    major_steps: usize,
    bottom_up: bool,
) -> Result<(), String> {
    if w < 16 || h < 16 {
        return Err("image too small for diagnostic grid overlay".into());
    }
    let expected = w * h * 4;
    if rgba.len() < expected {
        return Err(format!(
            "rgba buffer too small: got {}, need {}",
            rgba.len(),
            expected
        ));
    }
    let steps = major_steps.clamp(2, 20);
    let min_dim = w.min(h);
    let font_scale = (min_dim / 420).clamp(1, 3) as i32;

    let mut c = Canvas {
        rgba,
        w,
        h,
        bottom_up,
    };

    let minor_col = [0.22, 0.88, 0.96];
    let major_col = [0.18, 0.95, 1.0];
    let mid_col = [1.0, 0.84, 0.22]; // 0.5 centerline highlight
    let badge_bg = [0.05, 0.06, 0.09];
    let u_fg = [0.35, 0.96, 1.0]; // Cyan for U (horizontal)
    let v_fg = [1.0, 0.86, 0.30]; // Amber for V (vertical)

    // 1. Minor gridlines (half-step subdivisions)
    let minor_steps = steps * 2;
    for i in 1..minor_steps {
        if i % 2 == 0 {
            continue;
        }
        let t = i as f32 / minor_steps as f32;
        let sx = (t * (w - 1) as f32).round() as i32;
        let sy = ((1.0 - t) * (h - 1) as f32).round() as i32;
        c.draw_vline(sx, minor_col, 0.26, false);
        c.draw_hline(sy, minor_col, 0.26, false);
    }

    // 2. Major gridlines (0.0 .. 1.0)
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let sx = (t * (w - 1) as f32).round() as i32;
        let sy = ((1.0 - t) * (h - 1) as f32).round() as i32;
        let is_mid = steps % 2 == 0 && i == steps / 2;
        let col = if is_mid { mid_col } else { major_col };
        let alpha = if is_mid { 0.85 } else { 0.62 };
        c.draw_vline(sx, col, alpha, true);
        c.draw_hline(sy, col, alpha, true);
    }

    // 3. Edge ruler badges: U along bottom & top, V along left & right
    let margin_y = 10 * font_scale;
    let margin_x = 18 * font_scale;
    for i in 1..steps {
        let t = i as f32 / steps as f32;
        let label = format!("{t:.1}");
        let sx = (t * (w - 1) as f32).round() as i32;
        let sy = ((1.0 - t) * (h - 1) as f32).round() as i32;

        // Bottom & top U labels
        c.draw_text_badge(sx, h as i32 - margin_y, &label, font_scale, u_fg, badge_bg, 0.82);
        if min_dim >= 384 {
            c.draw_text_badge(sx, margin_y, &label, font_scale, u_fg, badge_bg, 0.72);
        }

        // Left & right V labels (V=0 at bottom, V=1 at top)
        c.draw_text_badge(margin_x, sy, &label, font_scale, v_fg, badge_bg, 0.82);
        if min_dim >= 384 {
            c.draw_text_badge(w as i32 - margin_x, sy, &label, font_scale, v_fg, badge_bg, 0.72);
        }
    }

    // 4. Corner origin & max badges so orientation is 100% unambiguous
    c.draw_text_badge(
        margin_x + 8 * font_scale,
        h as i32 - margin_y,
        "0,0",
        font_scale,
        [1.0, 1.0, 1.0],
        badge_bg,
        0.90,
    );
    c.draw_text_badge(
        w as i32 - margin_x - 8 * font_scale,
        h as i32 - margin_y,
        "U=1",
        font_scale,
        u_fg,
        badge_bg,
        0.90,
    );
    c.draw_text_badge(
        margin_x + 8 * font_scale,
        margin_y,
        "V=1",
        font_scale,
        v_fg,
        badge_bg,
        0.90,
    );
    c.draw_text_badge(
        w as i32 - margin_x - 8 * font_scale,
        margin_y,
        "1,1",
        font_scale,
        [1.0, 1.0, 1.0],
        badge_bg,
        0.90,
    );

    Ok(())
}
