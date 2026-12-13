pub mod buffer;
pub mod cache;
pub mod dsl;
pub mod ops;
pub mod pbr;
pub mod png;

use std::ffi::{CStr, CString};
use std::fmt::Write as _;
use std::fs;
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use crate::buffer::format_hex_linear;
use crate::cache::{EvalStats, GraphSession};
use crate::dsl::{format_dsl, parse_dsl, GraphSpec, Op, ValRef};

pub struct BSubSession {
    session: GraphSession,
    last_error: CString,
}

impl BSubSession {
    fn set_error(&mut self, msg: &str) {
        let sanitized = msg.replace('\0', " ");
        self.last_error = CString::new(sanitized).unwrap_or_else(|_| CString::new("error").unwrap());
    }

    fn clear_error(&mut self) {
        self.last_error = CString::new("").unwrap();
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BSubEvalStats {
    pub width: u32,
    pub height: u32,
    pub total_nodes: u32,
    pub evaluated_nodes: u32,
    pub cached_nodes: u32,
    pub elapsed_ms: f64,
    pub seam_albedo: f32,
    pub seam_normal: f32,
    pub seam_height: f32,
}

impl From<EvalStats> for BSubEvalStats {
    fn from(s: EvalStats) -> Self {
        Self {
            width: s.width as u32,
            height: s.height as u32,
            total_nodes: s.total_nodes as u32,
            evaluated_nodes: s.evaluated_nodes as u32,
            cached_nodes: s.cached_nodes as u32,
            elapsed_ms: s.elapsed_ms,
            seam_albedo: s.seam_albedo,
            seam_normal: s.seam_normal,
            seam_height: s.seam_height,
        }
    }
}

pub fn export_pbr_to_dir(
    session: &mut GraphSession,
    spec: &GraphSpec,
    res_override: Option<usize>,
    out_dir: &Path,
    prefix: &str,
) -> Result<EvalStats, String> {
    let stats = session.eval(spec, res_override)?;
    let pbr = session
        .last_pbr()
        .ok_or_else(|| "missing PBR output after eval".to_string())?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create '{}': {e}", out_dir.display()))?;

    let write_file = |suffix: &str, bytes: Vec<u8>| -> Result<(), String> {
        let path = out_dir.join(format!("{prefix}_{suffix}.png"));
        fs::write(&path, bytes)
            .map_err(|e| format!("failed to write '{}': {e}", path.display()))
    };

    write_file("basecolor", pbr.encode_basecolor_png())?;
    write_file("normal", pbr.encode_normal_png())?;
    write_file("height", pbr.encode_height16_png())?;
    write_file("roughness", pbr.encode_roughness_png())?;
    write_file("ao", pbr.encode_ao_png())?;
    write_file("orm", pbr.encode_orm_png())?;
    Ok(stats)
}

// ---------- Minimal JSON serializer for GraphSpec (for Blender NodeTree sync) ----------

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn valref_to_json(vr: &ValRef) -> String {
    match vr {
        ValRef::Buf(b) => format!("{{\"kind\":\"buf\",\"value\":{}}}", json_escape(b)),
        ValRef::Scalar(v) => format!("{{\"kind\":\"scalar\",\"value\":{v}}}"),
        ValRef::Color(c) => format!(
            "{{\"kind\":\"color\",\"hex\":{},\"linear\":[{},{},{}]}}",
            json_escape(&format_hex_linear(*c)),
            c[0],
            c[1],
            c[2]
        ),
    }
}

pub fn spec_to_json(spec: &GraphSpec) -> String {
    let mut s = String::new();
    let _ = write!(
        s,
        "{{\"name\":{},\"res\":{},\"tile\":[{},{}],\"depth\":{},\"wrap\":{},\"normal\":{},\"seed\":{},\"stmts\":[",
        json_escape(&spec.name),
        spec.res,
        spec.tile_w,
        spec.tile_h,
        spec.depth,
        json_escape(spec.wrap.as_str()),
        json_escape(spec.normal_conv.as_str()),
        spec.seed
    );

    for (i, st) in spec.stmts.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let dst2_json = match &st.dst2 {
            Some(d2) => json_escape(d2),
            None => "null".to_string(),
        };
        let _ = write!(
            s,
            "{{\"line\":{},\"dst\":{},\"dst2\":{},",
            st.line,
            json_escape(&st.dst),
            dst2_json
        );
        match &st.op {
            Op::ConstGray(v) => {
                let _ = write!(s, "\"op\":\"const_gray\",\"params\":{{\"value\":{v}}}");
            }
            Op::ConstColor(c) => {
                let _ = write!(
                    s,
                    "\"op\":\"const_color\",\"params\":{{\"hex\":{},\"linear\":[{},{},{}]}}",
                    json_escape(&format_hex_linear(*c)),
                    c[0],
                    c[1],
                    c[2]
                );
            }
            Op::Copy(src) => {
                let _ = write!(s, "\"op\":\"copy\",\"params\":{{\"src\":{}}}", json_escape(src));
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
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"tile_grid\",\"params\":{{\"rows\":{rows},\"cols\":{cols},\"stagger\":{stagger},\"gap\":{gap},\"bevel\":{bevel},\"rand_h\":{rand_h},\"tilt\":{tilt},\"seed\":{seed}}}"
                );
            }
            Op::TileSampler {
                pattern,
                scale_map,
                rot_map,
                mask_map,
                rows,
                cols,
                stagger,
                scale,
                scale_rand,
                scale_map_str,
                rot_deg,
                rot_rand,
                rot_map_str,
                pos_rand,
                h_rand,
                mask_thresh,
                mode,
                seed,
            } => {
                let opt_s = |o: &Option<String>| match o {
                    Some(v) => json_escape(v),
                    None => "null".to_string(),
                };
                let _ = write!(
                    s,
                    "\"op\":\"tile_sampler\",\"params\":{{\"pattern\":{},\"scale_map\":{},\"rot_map\":{},\"mask_map\":{},\"rows\":{rows},\"cols\":{cols},\"stagger\":{stagger},\"scale\":{scale},\"scale_rand\":{scale_rand},\"scale_map_str\":{scale_map_str},\"rot\":{rot_deg},\"rot_rand\":{rot_rand},\"rot_map_str\":{rot_map_str},\"pos_rand\":{pos_rand},\"h_rand\":{h_rand},\"mask_thresh\":{mask_thresh},\"mode\":{},\"seed\":{seed}}}",
                    json_escape(pattern),
                    opt_s(scale_map),
                    opt_s(rot_map),
                    opt_s(mask_map),
                    json_escape(mode.as_str())
                );
            }
            Op::Splatter {
                src,
                mask,
                count,
                scale_min,
                scale_max,
                aspect,
                rot_min,
                rot_max,
                h_min,
                h_max,
                mode,
                seed,
            } => {
                let mask_j = mask.as_deref().map(json_escape).unwrap_or_else(|| "null".into());
                let _ = write!(
                    s,
                    "\"op\":\"splatter\",\"params\":{{\"src\":{},\"mask\":{mask_j},\"count\":{count},\"scale_min\":{scale_min},\"scale_max\":{scale_max},\"aspect\":{aspect},\"rot_min\":{rot_min},\"rot_max\":{rot_max},\"h_min\":{h_min},\"h_max\":{h_max},\"mode\":{},\"seed\":{seed}}}",
                    json_escape(src),
                    json_escape(mode.as_str())
                );
            }
            Op::Shape {
                kind,
                sx,
                sy,
                cx,
                cy,
                bevel,
                rot_deg,
                curve,
                sides,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"shape\",\"params\":{{\"kind\":{},\"sx\":{sx},\"sy\":{sy},\"cx\":{cx},\"cy\":{cy},\"bevel\":{bevel},\"rot\":{rot_deg},\"curve\":{curve},\"sides\":{sides}}}",
                    json_escape(kind.as_str())
                );
            }
            Op::Gradient {
                angle_deg,
                freq,
                radial,
                wave,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"gradient\",\"params\":{{\"angle\":{angle_deg},\"freq\":{freq},\"radial\":{radial},\"wave\":{wave}}}"
                );
            }
            Op::Fbm {
                scale_x,
                scale_y,
                octaves,
                lacunarity,
                gain,
                ridged,
                seed,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"fbm\",\"params\":{{\"scale_x\":{scale_x},\"scale_y\":{scale_y},\"octaves\":{octaves},\"lacunarity\":{lacunarity},\"gain\":{gain},\"ridged\":{ridged},\"seed\":{seed}}}"
                );
            }
            Op::Voronoi {
                scale_x,
                scale_y,
                jitter,
                mode,
                seed,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"voronoi\",\"params\":{{\"scale_x\":{scale_x},\"scale_y\":{scale_y},\"jitter\":{jitter},\"mode\":{},\"seed\":{seed}}}",
                    json_escape(mode.as_str())
                );
            }
            Op::Grunge {
                style,
                scale,
                balance,
                contrast,
                detail,
                seed,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"grunge\",\"params\":{{\"style\":{},\"scale\":{scale},\"balance\":{balance},\"contrast\":{contrast},\"detail\":{detail},\"seed\":{seed}}}",
                    json_escape(style.as_str())
                );
            }
            Op::Blur {
                src,
                rad,
                aniso,
                angle_deg,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"blur\",\"params\":{{\"src\":{},\"rad\":{rad},\"aniso\":{aniso},\"angle\":{angle_deg}}}",
                    json_escape(src)
                );
            }
            Op::SlopeBlur {
                src,
                by,
                strength,
                samples,
                mode,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"slope_blur\",\"params\":{{\"src\":{},\"by\":{},\"str\":{strength},\"samples\":{samples},\"mode\":{}}}",
                    json_escape(src),
                    json_escape(by),
                    json_escape(mode.as_str())
                );
            }
            Op::Warp { src, by, strength } => {
                let _ = write!(
                    s,
                    "\"op\":\"warp\",\"params\":{{\"src\":{},\"by\":{},\"str\":{strength}}}",
                    json_escape(src),
                    json_escape(by)
                );
            }
            Op::DirWarp {
                src,
                by,
                strength,
                angle_deg,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"dir_warp\",\"params\":{{\"src\":{},\"by\":{},\"str\":{strength},\"angle\":{angle_deg}}}",
                    json_escape(src),
                    json_escape(by)
                );
            }
            Op::VectorWarp { src, by, strength } => {
                let _ = write!(
                    s,
                    "\"op\":\"vector_warp\",\"params\":{{\"src\":{},\"by\":{},\"str\":{strength}}}",
                    json_escape(src),
                    json_escape(by)
                );
            }
            Op::FloodFill {
                src,
                thresh,
                mode,
                seed,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"flood_fill\",\"params\":{{\"src\":{},\"thresh\":{thresh},\"mode\":{},\"seed\":{seed}}}",
                    json_escape(src),
                    json_escape(mode.as_str())
                );
            }
            Op::Distance {
                src,
                thresh,
                max_dist,
                inside,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"distance\",\"params\":{{\"src\":{},\"thresh\":{thresh},\"max\":{max_dist},\"inside\":{inside}}}",
                    json_escape(src)
                );
            }
            Op::Bevel {
                src,
                dist,
                smooth,
                thresh,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"bevel\",\"params\":{{\"src\":{},\"dist\":{dist},\"smooth\":{smooth},\"thresh\":{thresh}}}",
                    json_escape(src)
                );
            }
            Op::EdgeDetect {
                src,
                width,
                roundness,
                tol,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"edge_detect\",\"params\":{{\"src\":{},\"width\":{width},\"roundness\":{roundness},\"tol\":{tol}}}",
                    json_escape(src)
                );
            }
            Op::Transform {
                src,
                tile_x,
                tile_y,
                off_x,
                off_y,
                rot_deg,
                wrap_override,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"transform\",\"params\":{{\"src\":{},\"tile_x\":{tile_x},\"tile_y\":{tile_y},\"off_x\":{off_x},\"off_y\":{off_y},\"rot\":{rot_deg},\"wrap\":{}}}",
                    json_escape(src),
                    json_escape(wrap_override.map_or("inherit", |w| w.as_str()))
                );
            }
            Op::Quantize { src, steps, smooth } => {
                let _ = write!(
                    s,
                    "\"op\":\"quantize\",\"params\":{{\"src\":{},\"steps\":{steps},\"smooth\":{smooth}}}",
                    json_escape(src)
                );
            }
            Op::AutoLevels { src } => {
                let _ = write!(
                    s,
                    "\"op\":\"auto_levels\",\"params\":{{\"src\":{}}}",
                    json_escape(src)
                );
            }
            Op::HistRange { src, pos, range } => {
                let _ = write!(
                    s,
                    "\"op\":\"hist_range\",\"params\":{{\"src\":{},\"pos\":{pos},\"range\":{range}}}",
                    json_escape(src)
                );
            }
            Op::Pow { src, exp } => {
                let _ = write!(
                    s,
                    "\"op\":\"pow\",\"params\":{{\"src\":{},\"exp\":{exp}}}",
                    json_escape(src)
                );
            }
            Op::Clamp { src, lo, hi } => {
                let _ = write!(
                    s,
                    "\"op\":\"clamp\",\"params\":{{\"src\":{},\"lo\":{lo},\"hi\":{hi}}}",
                    json_escape(src)
                );
            }
            Op::Hsl {
                src,
                h_shift,
                s_mul,
                l_mul,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"hsl\",\"params\":{{\"src\":{},\"h\":{h_shift},\"s\":{s_mul},\"l\":{l_mul}}}",
                    json_escape(src)
                );
            }
            Op::Extract { src, ch } => {
                let _ = write!(
                    s,
                    "\"op\":\"extract\",\"params\":{{\"src\":{},\"ch\":{}}}",
                    json_escape(src),
                    json_escape(ch.as_str())
                );
            }
            Op::RgbMerge { r, g, b } => {
                let _ = write!(
                    s,
                    "\"op\":\"rgb_merge\",\"params\":{{\"r\":{},\"g\":{},\"b\":{}}}",
                    valref_to_json(r),
                    valref_to_json(g),
                    valref_to_json(b)
                );
            }
            Op::Levels {
                src,
                in_lo,
                in_hi,
                out_lo,
                out_hi,
                gamma,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"levels\",\"params\":{{\"src\":{},\"in_lo\":{in_lo},\"in_hi\":{in_hi},\"out_lo\":{out_lo},\"out_hi\":{out_hi},\"gamma\":{gamma}}}",
                    json_escape(src)
                );
            }
            Op::HistScan { src, pos, contrast } => {
                let _ = write!(
                    s,
                    "\"op\":\"hist_scan\",\"params\":{{\"src\":{},\"pos\":{pos},\"contrast\":{contrast}}}",
                    json_escape(src)
                );
            }
            Op::Invert { src } => {
                let _ = write!(
                    s,
                    "\"op\":\"invert\",\"params\":{{\"src\":{}}}",
                    json_escape(src)
                );
            }
            Op::Blend {
                a,
                b,
                mode,
                strength,
                mask,
            } => {
                let mask_j = match mask {
                    Some(m) => json_escape(m),
                    None => "null".to_string(),
                };
                let _ = write!(
                    s,
                    "\"op\":\"blend\",\"params\":{{\"a\":{},\"b\":{},\"mode\":{},\"str\":{strength},\"mask\":{mask_j}}}",
                    valref_to_json(a),
                    valref_to_json(b),
                    json_escape(mode.as_str())
                );
            }
            Op::HeightBlend {
                bot,
                top,
                offset,
                contrast,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"height_blend\",\"params\":{{\"bot\":{},\"top\":{},\"offset\":{offset},\"contrast\":{contrast}}}",
                    json_escape(bot),
                    json_escape(top)
                );
            }
            Op::Mix { a, b, by } => {
                let _ = write!(
                    s,
                    "\"op\":\"mix\",\"params\":{{\"a\":{},\"b\":{},\"by\":{}}}",
                    valref_to_json(a),
                    valref_to_json(b),
                    json_escape(by)
                );
            }
            Op::GradMap { src, stops } => {
                let _ = write!(
                    s,
                    "\"op\":\"grad_map\",\"params\":{{\"src\":{},\"stops\":[",
                    json_escape(src)
                );
                for (si, &(p, c)) in stops.iter().enumerate() {
                    if si > 0 {
                        s.push(',');
                    }
                    let _ = write!(
                        s,
                        "{{\"pos\":{p},\"hex\":{},\"linear\":[{},{},{}]}}",
                        json_escape(&format_hex_linear(c)),
                        c[0],
                        c[1],
                        c[2]
                    );
                }
                s.push_str("]}");
            }
            Op::Curvature { src, rad, strength } => {
                let _ = write!(
                    s,
                    "\"op\":\"curvature\",\"params\":{{\"src\":{},\"rad\":{rad},\"str\":{strength}}}",
                    json_escape(src)
                );
            }
            Op::Hbao {
                src,
                rad,
                strength,
                dirs,
            } => {
                let _ = write!(
                    s,
                    "\"op\":\"hbao\",\"params\":{{\"src\":{},\"rad\":{rad},\"str\":{strength},\"dirs\":{dirs}}}",
                    json_escape(src)
                );
            }
        }
        s.push('}');
    }

    s.push_str("],\"output\":{");
    let opt_vr = |v: &Option<ValRef>| match v {
        Some(vr) => valref_to_json(vr),
        None => "null".to_string(),
    };
    let _ = write!(
        s,
        "\"albedo\":{},\"height\":{},\"rough\":{},\"metal\":{},\"ao\":{}",
        opt_vr(&spec.output.albedo),
        opt_vr(&spec.output.height),
        opt_vr(&spec.output.rough),
        opt_vr(&spec.output.metal),
        opt_vr(&spec.output.ao)
    );
    s.push_str("},\"layout\":[");
    for (i, e) in spec.layout.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"node\":{},\"x\":{},\"y\":{}}}",
            json_escape(&e.node),
            e.x,
            e.y
        );
    }
    s.push_str("]}");
    s
}

// ---------- C-ABI FFI for Blender Python ctypes ----------

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err("null string pointer".into());
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|e| format!("invalid UTF-8: {e}"))
}

#[no_mangle]
pub extern "C" fn bsub_session_new() -> *mut BSubSession {
    let sess = Box::new(BSubSession {
        session: GraphSession::new(),
        last_error: CString::new("").unwrap(),
    });
    Box::into_raw(sess)
}

#[no_mangle]
pub unsafe extern "C" fn bsub_session_free(ptr: *mut BSubSession) {
    if !ptr.is_null() {
        let _ = Box::from_raw(ptr);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bsub_session_last_error(ptr: *const BSubSession) -> *const c_char {
    if ptr.is_null() {
        return c"null session pointer".as_ptr();
    }
    (*ptr).last_error.as_ptr()
}

/// Evaluate a `.bsub` DSL string. Pass `res_override == 0` to use the DSL's own `res`.
/// Returns `0` on success, `-1` on error (inspect via `bsub_session_last_error`).
#[no_mangle]
pub unsafe extern "C" fn bsub_session_eval_dsl(
    ptr: *mut BSubSession,
    dsl_utf8: *const c_char,
    res_override: u32,
    stats_out: *mut BSubEvalStats,
) -> c_int {
    if ptr.is_null() {
        return -1;
    }
    let sess = &mut *ptr;
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<EvalStats, String> {
        let dsl = cstr_to_str(dsl_utf8)?;
        let spec = parse_dsl(dsl)?;
        let ro = if res_override == 0 {
            None
        } else {
            Some(res_override as usize)
        };
        sess.session.eval_fast(&spec, ro)
    }));

    match res {
        Ok(Ok(stats)) => {
            sess.clear_error();
            if !stats_out.is_null() {
                *stats_out = BSubEvalStats::from(stats);
            }
            0
        }
        Ok(Err(e)) => {
            sess.set_error(&e);
            -1
        }
        Err(_) => {
            sess.set_error("internal panic during bsub_session_eval_dsl");
            -1
        }
    }
}

/// Copy RGBA `f32` pixels (`width * height * 4` floats) for `@albedo`, `@normal`, `@height`,
/// `@roughness`, `@metallic`, `@ao`, `@orm`, or any intermediate named buffer.
#[no_mangle]
pub unsafe extern "C" fn bsub_session_copy_channel_rgba_f32(
    ptr: *mut BSubSession,
    channel_utf8: *const c_char,
    flip_y: c_int,
    encode_srgb_color: c_int,
    out_buf: *mut f32,
    out_len_floats: usize,
) -> c_int {
    if ptr.is_null() || out_buf.is_null() {
        return -1;
    }
    let sess = &mut *ptr;
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let ch = cstr_to_str(channel_utf8)?;
        let slice = std::slice::from_raw_parts_mut(out_buf, out_len_floats);
        sess.session
            .copy_channel_rgba_f32(ch, flip_y != 0, encode_srgb_color != 0, slice)?;
        Ok(())
    }));

    match res {
        Ok(Ok(())) => {
            sess.clear_error();
            0
        }
        Ok(Err(e)) => {
            sess.set_error(&e);
            -1
        }
        Err(_) => {
            sess.set_error("internal panic during bsub_session_copy_channel_rgba_f32");
            -1
        }
    }
}

/// Copy a full-res, 2x2-tiled, or downsampled RGBA `f32` preview for any `@channel` (including `@sheet`)
/// or named intermediate buffer. Pass `target_size == 0` for native eval resolution.
#[no_mangle]
pub unsafe extern "C" fn bsub_session_copy_preview_rgba_f32(
    ptr: *mut BSubSession,
    channel_utf8: *const c_char,
    target_size: u32,
    flip_y: c_int,
    encode_srgb_color: c_int,
    tile_2x2: c_int,
    out_buf: *mut f32,
    out_len_floats: usize,
) -> c_int {
    if ptr.is_null() || out_buf.is_null() {
        return -1;
    }
    let sess = &mut *ptr;
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let ch = cstr_to_str(channel_utf8)?;
        let slice = std::slice::from_raw_parts_mut(out_buf, out_len_floats);
        sess.session.copy_preview_rgba_f32(
            ch,
            target_size as usize,
            flip_y != 0,
            encode_srgb_color != 0,
            tile_2x2 != 0,
            slice,
        )?;
        Ok(())
    }));

    match res {
        Ok(Ok(())) => {
            sess.clear_error();
            0
        }
        Ok(Err(e)) => {
            sess.set_error(&e);
            -1
        }
        Err(_) => {
            sess.set_error("internal panic during bsub_session_copy_preview_rgba_f32");
            -1
        }
    }
}

/// Return the Merkle content hash (`0` if unavailable) for a channel or named node buffer.
#[no_mangle]
pub unsafe extern "C" fn bsub_session_get_channel_hash(
    ptr: *const BSubSession,
    channel_utf8: *const c_char,
) -> u64 {
    if ptr.is_null() || channel_utf8.is_null() {
        return 0;
    }
    let sess = &*ptr;
    catch_unwind(AssertUnwindSafe(|| {
        cstr_to_str(channel_utf8)
            .map(|ch| sess.session.get_channel_hash(ch))
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Compile DSL at `res` (0 = use DSL res) and write PBR PNGs to `out_dir/prefix_*.png`.
#[no_mangle]
pub unsafe extern "C" fn bsub_session_export_pbr(
    ptr: *mut BSubSession,
    dsl_utf8: *const c_char,
    res_override: u32,
    out_dir_utf8: *const c_char,
    prefix_utf8: *const c_char,
    stats_out: *mut BSubEvalStats,
) -> c_int {
    if ptr.is_null() {
        return -1;
    }
    let sess = &mut *ptr;
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<EvalStats, String> {
        let dsl = cstr_to_str(dsl_utf8)?;
        let out_dir = cstr_to_str(out_dir_utf8)?;
        let prefix = cstr_to_str(prefix_utf8)?;
        let spec = parse_dsl(dsl)?;
        let ro = if res_override == 0 {
            None
        } else {
            Some(res_override as usize)
        };
        export_pbr_to_dir(&mut sess.session, &spec, ro, Path::new(out_dir), prefix)
    }));

    match res {
        Ok(Ok(stats)) => {
            sess.clear_error();
            if !stats_out.is_null() {
                *stats_out = BSubEvalStats::from(stats);
            }
            0
        }
        Ok(Err(e)) => {
            sess.set_error(&e);
            -1
        }
        Err(_) => {
            sess.set_error("internal panic during bsub_session_export_pbr");
            -1
        }
    }
}

/// Parse `.bsub` DSL into a JSON AST string (caller must free via `bsub_free_string`).
/// Returns null on parse error (sets `session` error if `ptr` is non-null).
#[no_mangle]
pub unsafe extern "C" fn bsub_parse_dsl_json(
    ptr: *mut BSubSession,
    dsl_utf8: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let dsl = cstr_to_str(dsl_utf8)?;
        let spec = parse_dsl(dsl)?;
        Ok(spec_to_json(&spec))
    }));
    match res {
        Ok(Ok(json)) => {
            if !ptr.is_null() {
                (*ptr).clear_error();
            }
            CString::new(json)
                .map(|c| c.into_raw())
                .unwrap_or(std::ptr::null_mut())
        }
        Ok(Err(e)) => {
            if !ptr.is_null() {
                (*ptr).set_error(&e);
            }
            std::ptr::null_mut()
        }
        Err(_) => {
            if !ptr.is_null() {
                (*ptr).set_error("internal panic during bsub_parse_dsl_json");
            }
            std::ptr::null_mut()
        }
    }
}

/// Canonicalize a `.bsub` DSL string (caller must free via `bsub_free_string`).
#[no_mangle]
pub unsafe extern "C" fn bsub_format_dsl(
    ptr: *mut BSubSession,
    dsl_utf8: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let dsl = cstr_to_str(dsl_utf8)?;
        let spec = parse_dsl(dsl)?;
        Ok(format_dsl(&spec))
    }));
    match res {
        Ok(Ok(formatted)) => {
            if !ptr.is_null() {
                (*ptr).clear_error();
            }
            CString::new(formatted)
                .map(|c| c.into_raw())
                .unwrap_or(std::ptr::null_mut())
        }
        Ok(Err(e)) => {
            if !ptr.is_null() {
                (*ptr).set_error(&e);
            }
            std::ptr::null_mut()
        }
        Err(_) => {
            if !ptr.is_null() {
                (*ptr).set_error("internal panic during bsub_format_dsl");
            }
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn bsub_free_string(s: *mut c_char) {
    if !s.is_null() {
        let _ = CString::from_raw(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BRICK_DSL: &str = r#"
bsub stylized_brick_wall res=128 tile=2,2 depth=0.12 wrap=xy normal=gl seed=42

bricks, brick_id = tile_grid rows=8 cols=4 stagger=0.5 gap=0.035 bevel=0.05 rand_h=0.22 tilt=0.08
chip_noise = fbm scale=10,10 oct=4 lac=2 gain=0.55
fine_grain = fbm scale=24,24 oct=3 lac=2 gain=0.5
chipped = slope_blur bricks by=chip_noise str=0.022 samples=8 mode=min
mortar_noise = fbm scale=14,14 oct=3 lac=2 gain=0.5
mortar = levels mortar_noise in=0.2..0.8 out=0.06..0.16
height_base, brick_mask = height_blend mortar chipped offset=0 contrast=0.75
height = blend height_base fine_grain mode=overlay str=0.14

curv = curvature height rad=3 str=1.2
edge_wear = hist_scan curv pos=0.62 contrast=0.75
ao = hbao height rad=0.07 str=1.15 dirs=8

brick_col = grad_map brick_id #6b3428@0 #8c4433@0.45 #a6573f@0.8 #b86c4b@1
brick_worn = mix brick_col #c99272 by=edge_wear
mortar_col = grad_map mortar_noise #4f4b46@0 #6e6962@1
albedo = mix mortar_col brick_worn by=brick_mask

brick_rough = levels fine_grain in=0.2..0.8 out=0.62..0.82
rough = mix 0.92 brick_rough by=brick_mask

out albedo=albedo height=height rough=rough metal=0 ao=ao

layout {
  bricks 0, 0
  out 1600, 0
}
"#;

    #[test]
    fn dsl_roundtrip_preserves_ast_and_layout() {
        let spec1 = parse_dsl(BRICK_DSL).expect("parse 1");
        let text = format_dsl(&spec1);
        let spec2 = parse_dsl(&text).expect("parse 2");
        assert_eq!(spec1.name, spec2.name);
        assert_eq!(spec1.res, spec2.res);
        assert_eq!(spec1.stmts.len(), spec2.stmts.len());
        assert_eq!(spec1.layout, spec2.layout);
        for (a, b) in spec1.stmts.iter().zip(spec2.stmts.iter()) {
            assert_eq!(a.dst, b.dst);
            assert_eq!(a.dst2, b.dst2);
            assert_eq!(a.op, b.op);
        }
    }

    #[test]
    fn merkle_cache_skips_upstream_and_layout_edits() {
        let mut sess = GraphSession::new();
        let spec1 = parse_dsl(BRICK_DSL).unwrap();

        // Cold eval: all nodes run
        let s1 = sess.eval(&spec1, None).unwrap();
        assert_eq!(s1.evaluated_nodes, spec1.stmts.len());
        assert_eq!(s1.cached_nodes, 0);

        // Layout-only edit: 0 nodes evaluated!
        let mut spec_moved = spec1.clone();
        spec_moved.layout[0].x = 250.0;
        let s_layout = sess.eval(&spec_moved, None).unwrap();
        assert_eq!(s_layout.evaluated_nodes, 0);
        assert_eq!(s_layout.cached_nodes, spec1.stmts.len());

        // Downstream tweak: change brick_rough output range -> only brick_rough and rough recompute (2 nodes!)
        let tweaked_dsl = BRICK_DSL.replace("out=0.62..0.82", "out=0.50..0.75");
        let spec_tweaked = parse_dsl(&tweaked_dsl).unwrap();
        let s_warm = sess.eval(&spec_tweaked, None).unwrap();
        assert_eq!(s_warm.evaluated_nodes, 2);
        assert_eq!(s_warm.cached_nodes, spec1.stmts.len() - 2);
    }

    #[test]
    fn seamless_brick_wall_and_valid_pngs() {
        let mut sess = GraphSession::new();
        let spec = parse_dsl(BRICK_DSL).unwrap();
        let stats = sess.eval(&spec, None).unwrap();
        assert!(stats.seam_height < 2.0, "seam_height too high: {}", stats.seam_height);
        assert!(stats.seam_albedo < 2.0, "seam_albedo too high: {}", stats.seam_albedo);

        let pbr = sess.last_pbr().unwrap();
        let bc = pbr.encode_basecolor_png();
        let nm = pbr.encode_normal_png();
        let h16 = pbr.encode_height16_png();
        assert_eq!(&bc[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&nm[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&h16[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Verify RGBA buffer copy for final and intermediate nodes
        let mut rgba = vec![0.0f32; 128 * 128 * 4];
        sess.copy_channel_rgba_f32("@albedo", true, true, &mut rgba).unwrap();
        sess.copy_channel_rgba_f32("bricks", true, false, &mut rgba).unwrap();
        sess.copy_channel_rgba_f32("brick_mask", true, false, &mut rgba).unwrap();
    }

    #[test]
    fn json_ast_is_valid_structure() {
        let spec = parse_dsl(BRICK_DSL).unwrap();
        let json = spec_to_json(&spec);
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"op\":\"tile_grid\""));
        assert!(json.contains("\"dst2\":\"brick_id\""));
        assert!(json.contains("\"op\":\"height_blend\""));
        assert!(json.contains("\"dst2\":\"brick_mask\""));
    }

    #[test]
    fn full_node_suite_parse_roundtrip_and_eval() {
        let dsl = r#"
bsub full_suite res=64 tile=2,2 depth=0.1 wrap=xy normal=gl seed=7

disc = shape disc size=0.6,0.6 pos=0.5,0.5 bevel=0.15 rot=15 curve=0 sides=6
poly = shape polygon size=0.7,0.7 bevel=0.1 sides=6
grad = gradient angle=45 freq=2 radial=0 wave=1
n1 = fbm scale=4,4 oct=3 lac=2 gain=0.5
v1 = voronoi scale=4,4 jitter=0.8 mode=edge
g1 = grunge smudges scale=4 balance=0.5 contrast=0.5 detail=0.5 seed=11
g2 = grunge scratches scale=4 balance=0.5 contrast=0.6 detail=0.4 seed=12
g3 = grunge water_stains scale=3 balance=0.45 contrast=0.5 detail=0.5 seed=13
g4 = grunge streaks scale=4 balance=0.5 contrast=0.5 detail=0.5 seed=14
g5 = grunge dirt scale=4 balance=0.5 contrast=0.5 detail=0.5 seed=15

s_h, s_id = splatter disc mask=grad count=32 scale=0.12..0.22 aspect=1 rot=0..360 h=0.6..1 mode=max
t_h, t_id = tile_sampler poly scale_map=n1 rot_map=grad mask=grad rows=4 cols=4 stagger=0.5 scale=0.8 scale_rand=0.1 scale_map_str=0.3 rot=0 rot_rand=0.2 rot_map_str=0.5 pos_rand=0.1 h_rand=0.2 mask_thresh=0.1 mode=max

edges = edge_detect v1 width=0.04 roundness=0.5 tol=0.08
ff_id = flood_fill edges thresh=0.5 mode=id
ff_grad = flood_fill edges thresh=0.5 mode=rand_grad
dist = distance edges thresh=0.5 max=0.15 inside=1
bev = bevel edges dist=0.05 smooth=0.5 thresh=0.5

dw = dir_warp t_h by=n1 str=0.04 angle=30
xf = transform dw tile=2,2 off=0.1,0.1 rot=10 wrap=xy
qt = quantize xf steps=5 smooth=0.15
al = auto_levels qt
hr = hist_range al pos=0.5 range=0.6
pw = pow hr exp=1.2
cl = clamp pw range=0.1..0.9
bl = blend cl bev mode=soft_light str=0.5

rgb = rgb_merge n1 grad 0.5
vw = vector_warp bl by=rgb str=0.03
col = grad_map ff_id #334455@0 #aabbcc@1
col_hsl = hsl col h=0.05 s=1.1 l=0.95
lum = extract col_hsl ch=lum

out albedo=col_hsl height=vw rough=g1 metal=g2 ao=dist
"#;
        let spec1 = parse_dsl(dsl).expect("parse full suite");
        let formatted = format_dsl(&spec1);
        let spec2 = parse_dsl(&formatted).expect("reparse full suite");
        assert_eq!(spec1.stmts.len(), spec2.stmts.len());
        for (a, b) in spec1.stmts.iter().zip(spec2.stmts.iter()) {
            assert_eq!(a.op, b.op);
        }

        let mut sess = GraphSession::new();
        let st1 = sess.eval(&spec2, None).expect("eval full suite");
        assert_eq!(st1.evaluated_nodes, spec2.stmts.len());
        let st2 = sess.eval(&spec2, None).expect("cached full suite");
        assert_eq!(st2.evaluated_nodes, 0);

        let json = spec_to_json(&spec2);
        assert!(json.contains("\"op\":\"tile_sampler\""));
        assert!(json.contains("\"op\":\"flood_fill\""));
        assert!(json.contains("\"op\":\"edge_detect\""));
        assert!(json.contains("\"op\":\"bevel\""));
        assert!(json.contains("\"op\":\"vector_warp\""));
        assert!(json.contains("\"op\":\"hsl\""));
    }
}
