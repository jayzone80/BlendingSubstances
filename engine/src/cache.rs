use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::buffer::{
    linear_to_srgb_f32, linear_to_srgb_u8, Buf, ColorBuf, GrayBuf, MerkleHasher, NormalConvention,
    WrapMode,
};
use crate::dsl::{GraphSpec, Op, ValRef};
use crate::ops::filters::{
    op_bevel, op_blur_color, op_blur_gray, op_dir_warp, op_distance, op_edge_detect,
    op_flood_fill, op_quantize, op_slope_blur, op_transform, op_vector_warp, op_warp,
};
use crate::ops::generators::{
    gen_fbm, gen_gradient, gen_grunge, gen_shape, gen_tile_grid, gen_voronoi, op_splatter,
    op_tile_sampler, SplatterParams, TileSamplerParams,
};
use crate::ops::tone::{
    op_auto_levels, op_blend, op_clamp, op_extract, op_grad_map, op_height_blend, op_hist_range,
    op_hist_scan, op_hsl, op_invert, op_levels, op_mix, op_pow, op_rgb_merge,
};
use crate::pbr::{
    curvature_from_height, hbao_from_height, measure_seam_gray, measure_seam_vec3,
    normal_from_height,
};
use crate::png::{encode_gray16, encode_gray8, encode_rgb};

#[derive(Debug, Clone, Copy, Default)]
pub struct EvalStats {
    pub width: usize,
    pub height: usize,
    pub total_nodes: usize,
    pub evaluated_nodes: usize,
    pub cached_nodes: usize,
    pub elapsed_ms: f64,
    pub seam_albedo: f32,
    pub seam_normal: f32,
    pub seam_height: f32,
}

#[derive(Debug, Clone)]
pub struct PbrMaps {
    pub width: usize,
    pub height: usize,
    pub normal_conv: NormalConvention,
    /// Linear RGB `[r, g, b]` in `0..=1`
    pub albedo: Vec<[f32; 3]>,
    /// Tangent-space unit normal in OpenGL convention (`+X` right, `+Y` up, `+Z` out)
    pub normal: Vec<[f32; 3]>,
    pub height_map: Vec<f32>,
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
    pub ao: Vec<f32>,
    pub seam_albedo: f32,
    pub seam_normal: f32,
    pub seam_height: f32,
}

impl PbrMaps {
    pub fn encode_basecolor_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        for &c in &self.albedo {
            rgb.push(linear_to_srgb_u8(c[0]));
            rgb.push(linear_to_srgb_u8(c[1]));
            rgb.push(linear_to_srgb_u8(c[2]));
        }
        encode_rgb(self.width as u32, self.height as u32, &rgb)
    }

    pub fn encode_normal_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        let flip_y = self.normal_conv == NormalConvention::DirectX;
        for &n in &self.normal {
            let ny = if flip_y { -n[1] } else { n[1] };
            let enc = |v: f32| {
                ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            rgb.push(enc(n[0]));
            rgb.push(enc(ny));
            rgb.push(enc(n[2].max(0.0)));
        }
        encode_rgb(self.width as u32, self.height as u32, &rgb)
    }

    pub fn encode_height16_png(&self) -> Vec<u8> {
        let gray: Vec<u16> = self
            .height_map
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect();
        encode_gray16(self.width as u32, self.height as u32, &gray)
    }

    pub fn encode_roughness_png(&self) -> Vec<u8> {
        let gray: Vec<u8> = self
            .roughness
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        encode_gray8(self.width as u32, self.height as u32, &gray)
    }

    pub fn encode_ao_png(&self) -> Vec<u8> {
        let gray: Vec<u8> = self
            .ao
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        encode_gray8(self.width as u32, self.height as u32, &gray)
    }

    pub fn encode_orm_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        for i in 0..(self.width * self.height) {
            rgb.push((self.ao[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb.push((self.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb.push((self.metallic[i].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        encode_rgb(self.width as u32, self.height as u32, &rgb)
    }
}

struct CacheEntry {
    buf: Arc<Buf>,
    last_used_gen: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PbrHashes {
    albedo: u64,
    height: u64,
    normal: u64,
    roughness: u64,
    metallic: u64,
    ao: u64,
    orm: u64,
    sheet: u64,
}

/// Persistent session with content-addressed Merkle caching across edits.
pub struct GraphSession {
    gen: u64,
    max_entries: usize,
    cache: HashMap<u64, CacheEntry>,
    /// Buffer name -> Merkle hash from most recent eval
    last_env: HashMap<String, u64>,
    last_pbr_hashes: PbrHashes,
    last_has_seams: bool,
    last_pbr: Option<PbrMaps>,
    pub last_stats: EvalStats,
}

impl Default for GraphSession {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphSession {
    pub fn new() -> Self {
        Self {
            gen: 0,
            max_entries: 192,
            cache: HashMap::new(),
            last_env: HashMap::new(),
            last_pbr_hashes: PbrHashes::default(),
            last_has_seams: false,
            last_pbr: None,
            last_stats: EvalStats::default(),
        }
    }

    pub fn last_pbr(&self) -> Option<&PbrMaps> {
        self.last_pbr.as_ref()
    }

    pub fn get_named_buffer(&self, name: &str) -> Option<&Buf> {
        let h = self.last_env.get(name)?;
        self.cache.get(h).map(|e| e.buf.as_ref())
    }

    /// Return a per-channel Merkle content hash for any final `@channel` or named intermediate buffer.
    /// Returns `0` if unavailable. Used by Blender to skip unchanged image & GPU thumbnail uploads.
    pub fn get_channel_hash(&self, channel: &str) -> u64 {
        match channel {
            "@albedo" => self.last_pbr_hashes.albedo,
            "@height" => self.last_pbr_hashes.height,
            "@normal" => self.last_pbr_hashes.normal,
            "@roughness" => self.last_pbr_hashes.roughness,
            "@metallic" => self.last_pbr_hashes.metallic,
            "@ao" => self.last_pbr_hashes.ao,
            "@orm" => self.last_pbr_hashes.orm,
            "@sheet" => self.last_pbr_hashes.sheet,
            other => self.last_env.get(other).copied().unwrap_or(0),
        }
    }

    pub fn eval(&mut self, spec: &GraphSpec, res_override: Option<usize>) -> Result<EvalStats, String> {
        self.eval_opts(spec, res_override, true)
    }

    pub fn eval_fast(&mut self, spec: &GraphSpec, res_override: Option<usize>) -> Result<EvalStats, String> {
        self.eval_opts(spec, res_override, false)
    }

    pub fn eval_opts(
        &mut self,
        spec: &GraphSpec,
        res_override: Option<usize>,
        compute_seams: bool,
    ) -> Result<EvalStats, String> {
        let t0 = Instant::now();
        self.gen += 1;
        let gen = self.gen;

        let res = res_override.unwrap_or(spec.res).clamp(16, 4096);
        let w = res;
        let h = res;
        let wrap = spec.wrap;

        let mut env_hash: HashMap<String, u64> = HashMap::new();
        let mut live_hashes: HashSet<u64> = HashSet::new();
        let mut evaluated_nodes = 0usize;
        let mut cached_nodes = 0usize;

        for stmt in &spec.stmts {
            let line = stmt.line;
            let (h1, h2_opt) = compute_op_hashes(
                &stmt.op,
                w,
                h,
                spec.tile_w,
                spec.tile_h,
                spec.depth,
                wrap,
                &env_hash,
                line,
            )?;

            let hit1 = self.cache.contains_key(&h1);
            let hit2 = h2_opt.map_or(true, |h2| self.cache.contains_key(&h2));

            if hit1 && hit2 {
                cached_nodes += 1;
                if let Some(e) = self.cache.get_mut(&h1) {
                    e.last_used_gen = gen;
                }
                if let Some(h2) = h2_opt {
                    if let Some(e) = self.cache.get_mut(&h2) {
                        e.last_used_gen = gen;
                    }
                }
            } else {
                evaluated_nodes += 1;
                let (buf1, buf2_opt) = self.exec_op(
                    &stmt.op,
                    w,
                    h,
                    spec.tile_w,
                    spec.tile_h,
                    spec.depth,
                    wrap,
                    &env_hash,
                    line,
                )?;
                self.cache.insert(
                    h1,
                    CacheEntry {
                        buf: Arc::new(buf1),
                        last_used_gen: gen,
                    },
                );
                if let (Some(h2), Some(buf2)) = (h2_opt, buf2_opt) {
                    self.cache.insert(
                        h2,
                        CacheEntry {
                            buf: Arc::new(buf2),
                            last_used_gen: gen,
                        },
                    );
                }
            }

            env_hash.insert(stmt.dst.clone(), h1);
            live_hashes.insert(h1);
            if let (Some(d2), Some(h2)) = (&stmt.dst2, h2_opt) {
                env_hash.insert(d2.clone(), h2);
                live_hashes.insert(h2);
            }
        }

        // Compute per-channel Merkle hashes so editing one PBR channel never recomputes/re-uploads others
        let hash_chan = |tag: &str, opt: &Option<ValRef>| -> Result<u64, String> {
            let mut mh = MerkleHasher::new(tag);
            mh.write_usize(w);
            mh.write_usize(h);
            hash_opt_valref(&mut mh, opt, &env_hash, 0)?;
            Ok(mh.finish())
        };

        let h_height = hash_chan("ch_height", &spec.output.height)?;
        let h_albedo = if spec.output.albedo.is_some() {
            hash_chan("ch_albedo", &spec.output.albedo)?
        } else {
            let mut mh = MerkleHasher::new("ch_albedo_from_h");
            mh.write_u64(h_height);
            mh.finish()
        };
        let h_normal = {
            let mut mh = MerkleHasher::new("ch_normal");
            mh.write_u64(h_height);
            mh.write_bool(spec.output.height.is_some());
            mh.write_f32(spec.tile_w);
            mh.write_f32(spec.tile_h);
            mh.write_f32(spec.depth);
            mh.write_str(wrap.as_str());
            mh.write_str(spec.normal_conv.as_str());
            mh.finish()
        };
        let h_rough = hash_chan("ch_rough", &spec.output.rough)?;
        let h_metal = hash_chan("ch_metal", &spec.output.metal)?;
        let h_ao = if spec.output.ao.is_some() {
            hash_chan("ch_ao", &spec.output.ao)?
        } else {
            let mut mh = MerkleHasher::new("ch_ao_auto");
            mh.write_u64(h_height);
            mh.write_bool(spec.output.height.is_some());
            mh.write_f32(spec.tile_w);
            mh.write_f32(spec.tile_h);
            mh.write_f32(spec.depth);
            mh.write_str(wrap.as_str());
            mh.finish()
        };
        let h_orm = {
            let mut mh = MerkleHasher::new("ch_orm");
            mh.write_u64(h_ao);
            mh.write_u64(h_rough);
            mh.write_u64(h_metal);
            mh.finish()
        };
        let h_sheet = {
            let mut mh = MerkleHasher::new("ch_sheet");
            mh.write_u64(h_albedo);
            mh.write_u64(h_normal);
            mh.write_u64(h_height);
            mh.write_u64(h_ao);
            mh.finish()
        };

        let new_hashes = PbrHashes {
            albedo: h_albedo,
            height: h_height,
            normal: h_normal,
            roughness: h_rough,
            metallic: h_metal,
            ao: h_ao,
            orm: h_orm,
            sheet: h_sheet,
        };

        let prev_h = self.last_pbr_hashes;
        let same_dims = self
            .last_pbr
            .as_ref()
            .map_or(false, |p| p.width == w && p.height == h);

        let need_seams = compute_seams && !self.last_has_seams;
        if !same_dims || self.last_pbr.is_none() || prev_h != new_hashes || need_seams {
            let mut prev = if same_dims {
                self.last_pbr.take()
            } else {
                None
            };

            let height_map = if prev.is_some() && prev_h.height == h_height {
                prev.as_mut().unwrap().height_map.clone()
            } else {
                match &spec.output.height {
                    Some(r) => self.resolve_valref(r, &env_hash, w, h, 0)?.to_gray().data,
                    None => vec![0.5; w * h],
                }
            };

            let albedo = if prev.is_some() && prev_h.albedo == h_albedo {
                prev.as_mut().unwrap().albedo.clone()
            } else {
                match &spec.output.albedo {
                    Some(r) => self.resolve_valref(r, &env_hash, w, h, 0)?.to_color().data,
                    None => height_map.iter().map(|&v| [v, v, v]).collect(),
                }
            };

            let normal = if prev.is_some() && prev_h.normal == h_normal {
                prev.as_mut().unwrap().normal.clone()
            } else if spec.output.height.is_some() {
                let h_buf = GrayBuf {
                    w,
                    h,
                    data: height_map.clone(),
                };
                normal_from_height(&h_buf, spec.tile_w, spec.tile_h, spec.depth, wrap)
            } else {
                vec![[0.0, 0.0, 1.0]; w * h]
            };

            let ao = if prev.is_some() && prev_h.ao == h_ao {
                prev.as_mut().unwrap().ao.clone()
            } else {
                match &spec.output.ao {
                    Some(r) => self.resolve_valref(r, &env_hash, w, h, 0)?.to_gray().data,
                    None => {
                        if spec.output.height.is_some() {
                            let h_buf = GrayBuf {
                                w,
                                h,
                                data: height_map.clone(),
                            };
                            hbao_from_height(
                                &h_buf,
                                spec.tile_w,
                                spec.tile_h,
                                spec.depth,
                                0.08,
                                1.15,
                                8,
                                wrap,
                            )
                            .data
                        } else {
                            vec![1.0; w * h]
                        }
                    }
                }
            };

            let roughness = if prev.is_some() && prev_h.roughness == h_rough {
                prev.as_mut().unwrap().roughness.clone()
            } else {
                match &spec.output.rough {
                    Some(r) => self.resolve_valref(r, &env_hash, w, h, 0)?.to_gray().data,
                    None => vec![0.78; w * h],
                }
            };

            let metallic = if prev.is_some() && prev_h.metallic == h_metal {
                prev.as_mut().unwrap().metallic.clone()
            } else {
                match &spec.output.metal {
                    Some(r) => self.resolve_valref(r, &env_hash, w, h, 0)?.to_gray().data,
                    None => vec![0.0; w * h],
                }
            };

            let (seam_albedo, seam_normal, seam_height) = if compute_seams {
                let h_buf = GrayBuf {
                    w,
                    h,
                    data: height_map.clone(),
                };
                (
                    measure_seam_vec3(&albedo, w, h, wrap),
                    measure_seam_vec3(&normal, w, h, wrap),
                    measure_seam_gray(&h_buf, wrap),
                )
            } else {
                (0.0, 0.0, 0.0)
            };

            self.last_pbr = Some(PbrMaps {
                width: w,
                height: h,
                normal_conv: spec.normal_conv,
                albedo,
                normal,
                height_map,
                roughness,
                metallic,
                ao,
                seam_albedo,
                seam_normal,
                seam_height,
            });
            self.last_pbr_hashes = new_hashes;
            self.last_has_seams = compute_seams;
        }

        self.last_env = env_hash;
        self.evict_if_needed(&live_hashes);

        let pbr = self.last_pbr.as_ref().unwrap();
        let stats = EvalStats {
            width: w,
            height: h,
            total_nodes: spec.stmts.len(),
            evaluated_nodes,
            cached_nodes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            seam_albedo: pbr.seam_albedo,
            seam_normal: pbr.seam_normal,
            seam_height: pbr.seam_height,
        };
        self.last_stats = stats;
        Ok(stats)
    }

    fn evict_if_needed(&mut self, live: &HashSet<u64>) {
        if self.cache.len() <= self.max_entries {
            return;
        }
        let mut victims: Vec<(u64, u64)> = self
            .cache
            .iter()
            .filter(|(k, _)| !live.contains(k))
            .map(|(k, v)| (*k, v.last_used_gen))
            .collect();
        victims.sort_by_key(|&(_, g)| g);
        let to_remove = self.cache.len().saturating_sub(self.max_entries);
        for (k, _) in victims.into_iter().take(to_remove) {
            self.cache.remove(&k);
        }
    }

    fn get_cached(&self, env: &HashMap<String, u64>, name: &str, line: usize) -> Result<&Buf, String> {
        let h = env
            .get(name)
            .ok_or_else(|| format!("line {line}: undefined buffer '{name}'"))?;
        self.cache
            .get(h)
            .map(|e| e.buf.as_ref())
            .ok_or_else(|| format!("line {line}: internal cache miss for '{name}'"))
    }

    fn get_cached_gray(
        &self,
        env: &HashMap<String, u64>,
        name: &str,
        line: usize,
    ) -> Result<&GrayBuf, String> {
        self.get_cached(env, name, line)?
            .as_gray()
            .map_err(|e| format!("line {line}: buffer '{name}': {e}"))
    }

    fn resolve_valref(
        &self,
        r: &ValRef,
        env: &HashMap<String, u64>,
        w: usize,
        h: usize,
        line: usize,
    ) -> Result<Buf, String> {
        match r {
            ValRef::Buf(name) => Ok(self.get_cached(env, name, line)?.clone()),
            ValRef::Scalar(v) => Ok(Buf::Gray(GrayBuf::new(w, h, *v))),
            ValRef::Color(c) => Ok(Buf::Color(ColorBuf::new(w, h, *c))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_op(
        &self,
        op: &Op,
        w: usize,
        h: usize,
        tile_w: f32,
        tile_h: f32,
        depth: f32,
        wrap: WrapMode,
        env: &HashMap<String, u64>,
        line: usize,
    ) -> Result<(Buf, Option<Buf>), String> {
        let res = match op {
            Op::ConstGray(v) => (Buf::Gray(GrayBuf::new(w, h, *v)), None),
            Op::ConstColor(c) => (Buf::Color(ColorBuf::new(w, h, *c)), None),
            Op::Copy(s) => (self.get_cached(env, s, line)?.clone(), None),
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
                let (hg, id) = gen_tile_grid(
                    w, h, *rows, *cols, *stagger, *gap, *bevel, *rand_h, *tilt, *seed, wrap,
                );
                (Buf::Gray(hg), Some(Buf::Gray(id)))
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
                let pat = self.get_cached_gray(env, pattern, line)?;
                let sm = match scale_map {
                    Some(n) => Some(self.get_cached_gray(env, n, line)?),
                    None => None,
                };
                let rm = match rot_map {
                    Some(n) => Some(self.get_cached_gray(env, n, line)?),
                    None => None,
                };
                let mm = match mask_map {
                    Some(n) => Some(self.get_cached_gray(env, n, line)?),
                    None => None,
                };
                let params = TileSamplerParams {
                    rows: *rows,
                    cols: *cols,
                    stagger: *stagger,
                    scale: *scale,
                    scale_rand: *scale_rand,
                    scale_map_str: *scale_map_str,
                    rot_deg: *rot_deg,
                    rot_rand: *rot_rand,
                    rot_map_str: *rot_map_str,
                    pos_rand: *pos_rand,
                    h_rand: *h_rand,
                    mask_thresh: *mask_thresh,
                    mode: *mode,
                    seed: *seed,
                };
                let (hg, id) = op_tile_sampler(pat, sm, rm, mm, w, h, &params, wrap);
                (Buf::Gray(hg), Some(Buf::Gray(id)))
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
                let stamp = self.get_cached_gray(env, src, line)?;
                let m = match mask {
                    Some(mn) => Some(self.get_cached_gray(env, mn, line)?),
                    None => None,
                };
                let params = SplatterParams {
                    count: *count,
                    scale_min: *scale_min,
                    scale_max: *scale_max,
                    aspect: *aspect,
                    rot_min: *rot_min,
                    rot_max: *rot_max,
                    h_min: *h_min,
                    h_max: *h_max,
                    mode: *mode,
                    seed: *seed,
                };
                let (hg, id) = op_splatter(stamp, m, w, h, &params, wrap);
                (Buf::Gray(hg), Some(Buf::Gray(id)))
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
            } => (
                Buf::Gray(gen_shape(
                    w, h, *kind, *sx, *sy, *cx, *cy, *bevel, *rot_deg, *curve, *sides, wrap,
                )),
                None,
            ),
            Op::Gradient {
                angle_deg,
                freq,
                radial,
                wave,
            } => (
                Buf::Gray(gen_gradient(w, h, *angle_deg, *freq, *radial, *wave)),
                None,
            ),
            Op::Fbm {
                scale_x,
                scale_y,
                octaves,
                lacunarity,
                gain,
                ridged,
                seed,
            } => (
                Buf::Gray(gen_fbm(
                    w,
                    h,
                    *scale_x,
                    *scale_y,
                    *octaves,
                    *lacunarity,
                    *gain,
                    *ridged,
                    *seed,
                    wrap,
                )),
                None,
            ),
            Op::Voronoi {
                scale_x,
                scale_y,
                jitter,
                mode,
                seed,
            } => (
                Buf::Gray(gen_voronoi(
                    w, h, *scale_x, *scale_y, *jitter, *mode, *seed, wrap,
                )),
                None,
            ),
            Op::Grunge {
                style,
                scale,
                balance,
                contrast,
                detail,
                seed,
            } => (
                Buf::Gray(gen_grunge(
                    w, h, *style, *scale, *balance, *contrast, *detail, *seed, wrap,
                )),
                None,
            ),
            Op::Blur {
                src,
                rad,
                aniso,
                angle_deg,
            } => {
                let px_rad = *rad * (w as f32 / 512.0);
                let out = match self.get_cached(env, src, line)? {
                    Buf::Gray(g) => Buf::Gray(op_blur_gray(g, px_rad, *aniso, *angle_deg, wrap)),
                    Buf::Color(c) => {
                        Buf::Color(op_blur_color(c, px_rad, *aniso, *angle_deg, wrap))
                    }
                };
                (out, None)
            }
            Op::SlopeBlur {
                src,
                by,
                strength,
                samples,
                mode,
            } => {
                let s = self.get_cached(env, src, line)?;
                let g = self.get_cached_gray(env, by, line)?;
                (op_slope_blur(s, g, *strength, *samples, *mode, wrap), None)
            }
            Op::Warp { src, by, strength } => {
                let s = self.get_cached(env, src, line)?;
                let g = self.get_cached_gray(env, by, line)?;
                (op_warp(s, g, *strength, wrap), None)
            }
            Op::DirWarp {
                src,
                by,
                strength,
                angle_deg,
            } => {
                let s = self.get_cached(env, src, line)?;
                let g = self.get_cached_gray(env, by, line)?;
                (op_dir_warp(s, g, *strength, *angle_deg, wrap), None)
            }
            Op::VectorWarp { src, by, strength } => {
                let s = self.get_cached(env, src, line)?;
                let c = self.get_cached(env, by, line)?.to_color();
                (op_vector_warp(s, &c, *strength, wrap), None)
            }
            Op::FloodFill {
                src,
                thresh,
                mode,
                seed,
            } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_flood_fill(g, *thresh, *mode, *seed, wrap)), None)
            }
            Op::Distance {
                src,
                thresh,
                max_dist,
                inside,
            } => {
                let g = self.get_cached_gray(env, src, line)?;
                (
                    Buf::Gray(op_distance(g, *thresh, *max_dist, *inside, wrap)),
                    None,
                )
            }
            Op::Bevel {
                src,
                dist,
                smooth,
                thresh,
            } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_bevel(g, *dist, *smooth, *thresh, wrap)), None)
            }
            Op::EdgeDetect {
                src,
                width,
                roundness,
                tol,
            } => {
                let g = self.get_cached_gray(env, src, line)?;
                (
                    Buf::Gray(op_edge_detect(g, *width, *roundness, *tol, wrap)),
                    None,
                )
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
                let s = self.get_cached(env, src, line)?;
                (
                    op_transform(
                        s,
                        *tile_x,
                        *tile_y,
                        *off_x,
                        *off_y,
                        *rot_deg,
                        wrap_override.unwrap_or(wrap),
                    ),
                    None,
                )
            }
            Op::Quantize { src, steps, smooth } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_quantize(g, *steps, *smooth)), None)
            }
            Op::AutoLevels { src } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_auto_levels(g)), None)
            }
            Op::HistRange { src, pos, range } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_hist_range(g, *pos, *range)), None)
            }
            Op::Pow { src, exp } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_pow(g, *exp)), None)
            }
            Op::Clamp { src, lo, hi } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_clamp(g, *lo, *hi)), None)
            }
            Op::Hsl {
                src,
                h_shift,
                s_mul,
                l_mul,
            } => {
                let c = self.get_cached(env, src, line)?.to_color();
                (Buf::Color(op_hsl(&c, *h_shift, *s_mul, *l_mul)), None)
            }
            Op::Extract { src, ch } => {
                let c = self.get_cached(env, src, line)?.to_color();
                (Buf::Gray(op_extract(&c, *ch)), None)
            }
            Op::RgbMerge { r, g, b } => {
                let br = self.resolve_valref(r, env, w, h, line)?.to_gray();
                let bg = self.resolve_valref(g, env, w, h, line)?.to_gray();
                let bb = self.resolve_valref(b, env, w, h, line)?.to_gray();
                (Buf::Color(op_rgb_merge(&br, &bg, &bb)), None)
            }
            Op::Levels {
                src,
                in_lo,
                in_hi,
                out_lo,
                out_hi,
                gamma,
            } => {
                let g = self.get_cached_gray(env, src, line)?;
                (
                    Buf::Gray(op_levels(g, *in_lo, *in_hi, *out_lo, *out_hi, *gamma)),
                    None,
                )
            }
            Op::HistScan { src, pos, contrast } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_hist_scan(g, *pos, *contrast)), None)
            }
            Op::Invert { src } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Gray(op_invert(g)), None)
            }
            Op::Blend {
                a,
                b,
                mode,
                strength,
                mask,
            } => {
                let ba = self.resolve_valref(a, env, w, h, line)?;
                let bb = self.resolve_valref(b, env, w, h, line)?;
                let m = match mask {
                    Some(mn) => Some(self.get_cached_gray(env, mn, line)?),
                    None => None,
                };
                (op_blend(&ba, &bb, *mode, *strength, m), None)
            }
            Op::HeightBlend {
                bot,
                top,
                offset,
                contrast,
            } => {
                let gb = self.get_cached_gray(env, bot, line)?;
                let gt = self.get_cached_gray(env, top, line)?;
                let (hg, mk) = op_height_blend(gb, gt, *offset, *contrast);
                (Buf::Gray(hg), Some(Buf::Gray(mk)))
            }
            Op::Mix { a, b, by } => {
                let ba = self.resolve_valref(a, env, w, h, line)?;
                let bb = self.resolve_valref(b, env, w, h, line)?;
                let g = self.get_cached_gray(env, by, line)?;
                (op_mix(&ba, &bb, g), None)
            }
            Op::GradMap { src, stops } => {
                let g = self.get_cached_gray(env, src, line)?;
                (Buf::Color(op_grad_map(g, stops)), None)
            }
            Op::Curvature { src, rad, strength } => {
                let g = self.get_cached_gray(env, src, line)?;
                let px_rad = *rad * (w as f32 / 512.0);
                (
                    Buf::Gray(curvature_from_height(g, px_rad, *strength, wrap)),
                    None,
                )
            }
            Op::Hbao {
                src,
                rad,
                strength,
                dirs,
            } => {
                let g = self.get_cached_gray(env, src, line)?;
                (
                    Buf::Gray(hbao_from_height(
                        g, tile_w, tile_h, depth, *rad, *strength, *dirs, wrap,
                    )),
                    None,
                )
            }
        };
        Ok(res)
    }

    /// Copy any final channel (`@albedo`, `@normal`, `@height`, `@roughness`, `@metallic`, `@ao`, `@orm`, `@sheet`)
    /// or any named intermediate buffer into a flat RGBA `f32` slice (`dst_w * dst_h * 4` floats).
    /// - `target_size == 0` uses the evaluated resolution; `target_size > 0` box/nearest-downsamples to `target_size x target_size`.
    /// - `flip_y` emits rows bottom-to-top (matching Blender `bpy.data.images` and `GPUTexture`).
    /// - `encode_srgb_color` applies sRGB transfer to color channels (`@albedo`, `@sheet` albedo quadrant, Color buffers).
    /// - `tile_2x2` repeats the channel 2x2 for seam inspection.
    pub fn copy_preview_rgba_f32(
        &self,
        channel: &str,
        target_size: usize,
        flip_y: bool,
        encode_srgb_color: bool,
        tile_2x2: bool,
        out: &mut [f32],
    ) -> Result<(usize, usize), String> {
        let pbr = self
            .last_pbr
            .as_ref()
            .ok_or_else(|| "no evaluated graph in session".to_string())?;
        let sw = pbr.width;
        let sh = pbr.height;
        let dw = if target_size == 0 { sw } else { target_size.clamp(16, 4096) };
        let dh = dw;
        if out.len() < dw * dh * 4 {
            return Err(format!(
                "output buffer too small: need {} floats, got {}",
                dw * dh * 4,
                out.len()
            ));
        }

        let encode_rgb = |c: [f32; 3]| -> [f32; 4] {
            if encode_srgb_color {
                [
                    linear_to_srgb_f32(c[0]),
                    linear_to_srgb_f32(c[1]),
                    linear_to_srgb_f32(c[2]),
                    1.0,
                ]
            } else {
                [
                    c[0].clamp(0.0, 1.0),
                    c[1].clamp(0.0, 1.0),
                    c[2].clamp(0.0, 1.0),
                    1.0,
                ]
            }
        };

        let flip_ny = pbr.normal_conv == NormalConvention::DirectX;
        let encode_norm = |n: [f32; 3]| -> [f32; 4] {
            let ny = if flip_ny { -n[1] } else { n[1] };
            [
                (n[0] * 0.5 + 0.5).clamp(0.0, 1.0),
                (ny * 0.5 + 0.5).clamp(0.0, 1.0),
                (n[2].max(0.0) * 0.5 + 0.5).clamp(0.0, 1.0),
                1.0,
            ]
        };

        // 2x2 PBR contact sheet: TL=Albedo, TR=Normal, BL=Height, BR=AO
        if channel == "@sheet" {
            let half_w = dw / 2;
            let half_h = dh / 2;
            for y in 0..dh {
                let vy = if flip_y { dh - 1 - y } else { y }; // top-to-bottom visual y
                let is_bottom = vy >= half_h;
                let qy = if is_bottom { vy - half_h } else { vy };
                let sy = ((qy * sh) / half_h.max(1)).min(sh - 1);
                for x in 0..dw {
                    let is_right = x >= half_w;
                    let qx = if is_right { x - half_w } else { x };
                    let sx = ((qx * sw) / half_w.max(1)).min(sw - 1);
                    let idx = sy * sw + sx;
                    let px = match (is_bottom, is_right) {
                        (false, false) => encode_rgb(pbr.albedo[idx]),
                        (false, true) => encode_norm(pbr.normal[idx]),
                        (true, false) => {
                            let v = pbr.height_map[idx].clamp(0.0, 1.0);
                            [v, v, v, 1.0]
                        }
                        (true, true) => {
                            let v = pbr.ao[idx].clamp(0.0, 1.0);
                            [v, v, v, 1.0]
                        }
                    };
                    let dst = (y * dw + x) * 4;
                    out[dst] = px[0];
                    out[dst + 1] = px[1];
                    out[dst + 2] = px[2];
                    out[dst + 3] = px[3];
                }
            }
            return Ok((dw, dh));
        }

        // Fast path when 1:1 size and not tiled
        if dw == sw && dh == sh && !tile_2x2 {
            return self.copy_channel_rgba_f32(channel, flip_y, encode_srgb_color, out);
        }

        // Resampled / 2x2-tiled sampling
        let named_buf = if !channel.starts_with('@') {
            Some(
                self.get_named_buffer(channel)
                    .ok_or_else(|| format!("unknown channel or buffer '{channel}'"))?,
            )
        } else {
            None
        };

        let sample_px = |sx: usize, sy: usize| -> [f32; 4] {
            let idx = sy * sw + sx;
            match channel {
                "@albedo" => encode_rgb(pbr.albedo[idx]),
                "@normal" => encode_norm(pbr.normal[idx]),
                "@height" => {
                    let v = pbr.height_map[idx].clamp(0.0, 1.0);
                    [v, v, v, 1.0]
                }
                "@roughness" => {
                    let v = pbr.roughness[idx].clamp(0.0, 1.0);
                    [v, v, v, 1.0]
                }
                "@metallic" => {
                    let v = pbr.metallic[idx].clamp(0.0, 1.0);
                    [v, v, v, 1.0]
                }
                "@ao" => {
                    let v = pbr.ao[idx].clamp(0.0, 1.0);
                    [v, v, v, 1.0]
                }
                "@orm" => [
                    pbr.ao[idx].clamp(0.0, 1.0),
                    pbr.roughness[idx].clamp(0.0, 1.0),
                    pbr.metallic[idx].clamp(0.0, 1.0),
                    1.0,
                ],
                _ => match named_buf.unwrap() {
                    Buf::Gray(g) => {
                        let v = g.data[idx].clamp(0.0, 1.0);
                        [v, v, v, 1.0]
                    }
                    Buf::Color(c) => encode_rgb(c.data[idx]),
                },
            }
        };

        let tile_mul = if tile_2x2 { 2 } else { 1 };
        // Simple 2x2 box average when downsampling >= 2x so thumbnails are anti-aliased
        let do_box = (sw * tile_mul) >= dw * 2 && (sh * tile_mul) >= dh * 2;
        for y in 0..dh {
            let vy = if flip_y { dh - 1 - y } else { y };
            let sy0 = ((vy * sh * tile_mul) / dh) % sh;
            let sy1 = (sy0 + (sh * tile_mul / (dh * 2)).max(1)) % sh;
            for x in 0..dw {
                let sx0 = ((x * sw * tile_mul) / dw) % sw;
                let px = if do_box {
                    let sx1 = (sx0 + (sw * tile_mul / (dw * 2)).max(1)) % sw;
                    let a = sample_px(sx0, sy0);
                    let b = sample_px(sx1, sy0);
                    let c = sample_px(sx0, sy1);
                    let d = sample_px(sx1, sy1);
                    [
                        0.25 * (a[0] + b[0] + c[0] + d[0]),
                        0.25 * (a[1] + b[1] + c[1] + d[1]),
                        0.25 * (a[2] + b[2] + c[2] + d[2]),
                        1.0,
                    ]
                } else {
                    sample_px(sx0, sy0)
                };
                let dst = (y * dw + x) * 4;
                out[dst] = px[0];
                out[dst + 1] = px[1];
                out[dst + 2] = px[2];
                out[dst + 3] = px[3];
            }
        }
        Ok((dw, dh))
    }

    /// Copy any final channel (`@albedo`, `@normal`, `@height`, `@roughness`, `@metallic`, `@ao`, `@orm`)
    /// or any named intermediate buffer into a flat RGBA `f32` slice (`w * h * 4` floats).
    /// When `flip_y` is true, rows are emitted bottom-to-top (matching Blender `bpy.data.images`).
    /// When `encode_srgb_color` is true, color channels (`@albedo` and Color buffers) are sRGB-encoded
    /// (for Blender byte-backed sRGB `bpy.data.images`); when false, linear floats are written.
    pub fn copy_channel_rgba_f32(
        &self,
        channel: &str,
        flip_y: bool,
        encode_srgb_color: bool,
        out: &mut [f32],
    ) -> Result<(usize, usize), String> {
        let pbr = self
            .last_pbr
            .as_ref()
            .ok_or_else(|| "no evaluated graph in session".to_string())?;
        let w = pbr.width;
        let h = pbr.height;
        if out.len() < w * h * 4 {
            return Err(format!(
                "output buffer too small: need {} floats, got {}",
                w * h * 4,
                out.len()
            ));
        }

        let row_src = |y_dst: usize| if flip_y { h - 1 - y_dst } else { y_dst };

        match channel {
            "@albedo" => {
                for y in 0..h {
                    let sy = row_src(y);
                    for x in 0..w {
                        let c = pbr.albedo[sy * w + x];
                        let dst = (y * w + x) * 4;
                        if encode_srgb_color {
                            out[dst] = linear_to_srgb_f32(c[0]);
                            out[dst + 1] = linear_to_srgb_f32(c[1]);
                            out[dst + 2] = linear_to_srgb_f32(c[2]);
                        } else {
                            out[dst] = c[0].clamp(0.0, 1.0);
                            out[dst + 1] = c[1].clamp(0.0, 1.0);
                            out[dst + 2] = c[2].clamp(0.0, 1.0);
                        }
                        out[dst + 3] = 1.0;
                    }
                }
            }
            "@normal" => {
                let flip_ny = pbr.normal_conv == NormalConvention::DirectX;
                for y in 0..h {
                    let sy = row_src(y);
                    for x in 0..w {
                        let n = pbr.normal[sy * w + x];
                        let ny = if flip_ny { -n[1] } else { n[1] };
                        let dst = (y * w + x) * 4;
                        out[dst] = (n[0] * 0.5 + 0.5).clamp(0.0, 1.0);
                        out[dst + 1] = (ny * 0.5 + 0.5).clamp(0.0, 1.0);
                        out[dst + 2] = (n[2].max(0.0) * 0.5 + 0.5).clamp(0.0, 1.0);
                        out[dst + 3] = 1.0;
                    }
                }
            }
            "@height" => copy_gray_slice(&pbr.height_map, w, h, flip_y, out),
            "@roughness" => copy_gray_slice(&pbr.roughness, w, h, flip_y, out),
            "@metallic" => copy_gray_slice(&pbr.metallic, w, h, flip_y, out),
            "@ao" => copy_gray_slice(&pbr.ao, w, h, flip_y, out),
            "@orm" => {
                for y in 0..h {
                    let sy = row_src(y);
                    for x in 0..w {
                        let idx = sy * w + x;
                        let dst = (y * w + x) * 4;
                        out[dst] = pbr.ao[idx].clamp(0.0, 1.0);
                        out[dst + 1] = pbr.roughness[idx].clamp(0.0, 1.0);
                        out[dst + 2] = pbr.metallic[idx].clamp(0.0, 1.0);
                        out[dst + 3] = 1.0;
                    }
                }
            }
            buf_name => {
                let buf = self
                    .get_named_buffer(buf_name)
                    .ok_or_else(|| format!("unknown channel or buffer '{buf_name}'"))?;
                match buf {
                    Buf::Gray(g) => copy_gray_slice(&g.data, w, h, flip_y, out),
                    Buf::Color(c) => {
                        for y in 0..h {
                            let sy = row_src(y);
                            for x in 0..w {
                                let rgb = c.data[sy * w + x];
                                let dst = (y * w + x) * 4;
                                if encode_srgb_color {
                                    out[dst] = linear_to_srgb_f32(rgb[0]);
                                    out[dst + 1] = linear_to_srgb_f32(rgb[1]);
                                    out[dst + 2] = linear_to_srgb_f32(rgb[2]);
                                } else {
                                    out[dst] = rgb[0].clamp(0.0, 1.0);
                                    out[dst + 1] = rgb[1].clamp(0.0, 1.0);
                                    out[dst + 2] = rgb[2].clamp(0.0, 1.0);
                                }
                                out[dst + 3] = 1.0;
                            }
                        }
                    }
                }
            }
        }
        Ok((w, h))
    }
}

fn copy_gray_slice(src: &[f32], w: usize, h: usize, flip_y: bool, out: &mut [f32]) {
    for y in 0..h {
        let sy = if flip_y { h - 1 - y } else { y };
        for x in 0..w {
            let v = src[sy * w + x].clamp(0.0, 1.0);
            let dst = (y * w + x) * 4;
            out[dst] = v;
            out[dst + 1] = v;
            out[dst + 2] = v;
            out[dst + 3] = 1.0;
        }
    }
}

fn lookup_hash(env: &HashMap<String, u64>, name: &str, line: usize) -> Result<u64, String> {
    env.get(name)
        .copied()
        .ok_or_else(|| format!("line {line}: undefined buffer '{name}'"))
}

fn hash_valref(
    h: &mut MerkleHasher,
    r: &ValRef,
    env: &HashMap<String, u64>,
    line: usize,
) -> Result<(), String> {
    match r {
        ValRef::Buf(name) => {
            h.write_u64(1);
            h.write_u64(lookup_hash(env, name, line)?);
        }
        ValRef::Scalar(v) => {
            h.write_u64(2);
            h.write_f32(*v);
        }
        ValRef::Color(c) => {
            h.write_u64(3);
            h.write_f32(c[0]);
            h.write_f32(c[1]);
            h.write_f32(c[2]);
        }
    }
    Ok(())
}

fn hash_opt_valref(
    h: &mut MerkleHasher,
    r: &Option<ValRef>,
    env: &HashMap<String, u64>,
    line: usize,
) -> Result<(), String> {
    match r {
        Some(vr) => {
            h.write_u64(1);
            hash_valref(h, vr, env, line)?;
        }
        None => h.write_u64(0),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compute_op_hashes(
    op: &Op,
    w: usize,
    h: usize,
    tile_w: f32,
    tile_h: f32,
    depth: f32,
    wrap: WrapMode,
    env: &HashMap<String, u64>,
    line: usize,
) -> Result<(u64, Option<u64>), String> {
    let mut mh = MerkleHasher::new("op");
    mh.write_usize(w);
    mh.write_usize(h);
    mh.write_str(wrap.as_str());

    let mut has_second = false;

    match op {
        Op::ConstGray(v) => {
            mh.write_str("const_gray");
            mh.write_f32(*v);
        }
        Op::ConstColor(c) => {
            mh.write_str("const_color");
            mh.write_f32(c[0]);
            mh.write_f32(c[1]);
            mh.write_f32(c[2]);
        }
        Op::Copy(s) => {
            return Ok((lookup_hash(env, s, line)?, None));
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
            has_second = true;
            mh.write_str("tile_grid");
            mh.write_usize(*rows);
            mh.write_usize(*cols);
            mh.write_f32(*stagger);
            mh.write_f32(*gap);
            mh.write_f32(*bevel);
            mh.write_f32(*rand_h);
            mh.write_f32(*tilt);
            mh.write_u64(*seed);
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
            has_second = true;
            mh.write_str("tile_sampler");
            mh.write_u64(lookup_hash(env, pattern, line)?);
            for opt in [scale_map, rot_map, mask_map] {
                if let Some(m) = opt {
                    mh.write_u64(1);
                    mh.write_u64(lookup_hash(env, m, line)?);
                } else {
                    mh.write_u64(0);
                }
            }
            mh.write_usize(*rows);
            mh.write_usize(*cols);
            mh.write_f32(*stagger);
            mh.write_f32(*scale);
            mh.write_f32(*scale_rand);
            mh.write_f32(*scale_map_str);
            mh.write_f32(*rot_deg);
            mh.write_f32(*rot_rand);
            mh.write_f32(*rot_map_str);
            mh.write_f32(*pos_rand);
            mh.write_f32(*h_rand);
            mh.write_f32(*mask_thresh);
            mh.write_str(mode.as_str());
            mh.write_u64(*seed);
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
            has_second = true;
            mh.write_str("splatter");
            mh.write_u64(lookup_hash(env, src, line)?);
            if let Some(m) = mask {
                mh.write_u64(1);
                mh.write_u64(lookup_hash(env, m, line)?);
            } else {
                mh.write_u64(0);
            }
            mh.write_usize(*count);
            mh.write_f32(*scale_min);
            mh.write_f32(*scale_max);
            mh.write_f32(*aspect);
            mh.write_f32(*rot_min);
            mh.write_f32(*rot_max);
            mh.write_f32(*h_min);
            mh.write_f32(*h_max);
            mh.write_str(mode.as_str());
            mh.write_u64(*seed);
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
            mh.write_str("shape");
            mh.write_str(kind.as_str());
            mh.write_f32(*sx);
            mh.write_f32(*sy);
            mh.write_f32(*cx);
            mh.write_f32(*cy);
            mh.write_f32(*bevel);
            mh.write_f32(*rot_deg);
            mh.write_f32(*curve);
            mh.write_usize(*sides);
        }
        Op::Gradient {
            angle_deg,
            freq,
            radial,
            wave,
        } => {
            mh.write_str("gradient");
            mh.write_f32(*angle_deg);
            mh.write_f32(*freq);
            mh.write_bool(*radial);
            mh.write_bool(*wave);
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
            mh.write_str("fbm");
            mh.write_f32(*scale_x);
            mh.write_f32(*scale_y);
            mh.write_usize(*octaves);
            mh.write_f32(*lacunarity);
            mh.write_f32(*gain);
            mh.write_bool(*ridged);
            mh.write_u64(*seed);
        }
        Op::Voronoi {
            scale_x,
            scale_y,
            jitter,
            mode,
            seed,
        } => {
            mh.write_str("voronoi");
            mh.write_f32(*scale_x);
            mh.write_f32(*scale_y);
            mh.write_f32(*jitter);
            mh.write_str(mode.as_str());
            mh.write_u64(*seed);
        }
        Op::Grunge {
            style,
            scale,
            balance,
            contrast,
            detail,
            seed,
        } => {
            mh.write_str("grunge");
            mh.write_str(style.as_str());
            mh.write_f32(*scale);
            mh.write_f32(*balance);
            mh.write_f32(*contrast);
            mh.write_f32(*detail);
            mh.write_u64(*seed);
        }
        Op::Blur {
            src,
            rad,
            aniso,
            angle_deg,
        } => {
            mh.write_str("blur");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*rad);
            mh.write_f32(*aniso);
            mh.write_f32(*angle_deg);
        }
        Op::SlopeBlur {
            src,
            by,
            strength,
            samples,
            mode,
        } => {
            mh.write_str("slope_blur");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_u64(lookup_hash(env, by, line)?);
            mh.write_f32(*strength);
            mh.write_usize(*samples);
            mh.write_str(mode.as_str());
        }
        Op::Warp { src, by, strength } => {
            mh.write_str("warp");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_u64(lookup_hash(env, by, line)?);
            mh.write_f32(*strength);
        }
        Op::DirWarp {
            src,
            by,
            strength,
            angle_deg,
        } => {
            mh.write_str("dir_warp");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_u64(lookup_hash(env, by, line)?);
            mh.write_f32(*strength);
            mh.write_f32(*angle_deg);
        }
        Op::VectorWarp { src, by, strength } => {
            mh.write_str("vector_warp");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_u64(lookup_hash(env, by, line)?);
            mh.write_f32(*strength);
        }
        Op::FloodFill {
            src,
            thresh,
            mode,
            seed,
        } => {
            mh.write_str("flood_fill");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*thresh);
            mh.write_str(mode.as_str());
            mh.write_u64(*seed);
        }
        Op::Distance {
            src,
            thresh,
            max_dist,
            inside,
        } => {
            mh.write_str("distance");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*thresh);
            mh.write_f32(*max_dist);
            mh.write_bool(*inside);
        }
        Op::Bevel {
            src,
            dist,
            smooth,
            thresh,
        } => {
            mh.write_str("bevel");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*dist);
            mh.write_f32(*smooth);
            mh.write_f32(*thresh);
        }
        Op::EdgeDetect {
            src,
            width,
            roundness,
            tol,
        } => {
            mh.write_str("edge_detect");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*width);
            mh.write_f32(*roundness);
            mh.write_f32(*tol);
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
            mh.write_str("transform");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*tile_x);
            mh.write_f32(*tile_y);
            mh.write_f32(*off_x);
            mh.write_f32(*off_y);
            mh.write_f32(*rot_deg);
            mh.write_str(wrap_override.map_or("inherit", |w| w.as_str()));
        }
        Op::Quantize { src, steps, smooth } => {
            mh.write_str("quantize");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_usize(*steps);
            mh.write_f32(*smooth);
        }
        Op::AutoLevels { src } => {
            mh.write_str("auto_levels");
            mh.write_u64(lookup_hash(env, src, line)?);
        }
        Op::HistRange { src, pos, range } => {
            mh.write_str("hist_range");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*pos);
            mh.write_f32(*range);
        }
        Op::Pow { src, exp } => {
            mh.write_str("pow");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*exp);
        }
        Op::Clamp { src, lo, hi } => {
            mh.write_str("clamp");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*lo);
            mh.write_f32(*hi);
        }
        Op::Hsl {
            src,
            h_shift,
            s_mul,
            l_mul,
        } => {
            mh.write_str("hsl");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*h_shift);
            mh.write_f32(*s_mul);
            mh.write_f32(*l_mul);
        }
        Op::Extract { src, ch } => {
            mh.write_str("extract");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_str(ch.as_str());
        }
        Op::RgbMerge { r, g, b } => {
            mh.write_str("rgb_merge");
            hash_valref(&mut mh, r, env, line)?;
            hash_valref(&mut mh, g, env, line)?;
            hash_valref(&mut mh, b, env, line)?;
        }
        Op::Levels {
            src,
            in_lo,
            in_hi,
            out_lo,
            out_hi,
            gamma,
        } => {
            mh.write_str("levels");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*in_lo);
            mh.write_f32(*in_hi);
            mh.write_f32(*out_lo);
            mh.write_f32(*out_hi);
            mh.write_f32(*gamma);
        }
        Op::HistScan { src, pos, contrast } => {
            mh.write_str("hist_scan");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*pos);
            mh.write_f32(*contrast);
        }
        Op::Invert { src } => {
            mh.write_str("invert");
            mh.write_u64(lookup_hash(env, src, line)?);
        }
        Op::Blend {
            a,
            b,
            mode,
            strength,
            mask,
        } => {
            mh.write_str("blend");
            hash_valref(&mut mh, a, env, line)?;
            hash_valref(&mut mh, b, env, line)?;
            mh.write_str(mode.as_str());
            mh.write_f32(*strength);
            if let Some(m) = mask {
                mh.write_u64(1);
                mh.write_u64(lookup_hash(env, m, line)?);
            } else {
                mh.write_u64(0);
            }
        }
        Op::HeightBlend {
            bot,
            top,
            offset,
            contrast,
        } => {
            has_second = true;
            mh.write_str("height_blend");
            mh.write_u64(lookup_hash(env, bot, line)?);
            mh.write_u64(lookup_hash(env, top, line)?);
            mh.write_f32(*offset);
            mh.write_f32(*contrast);
        }
        Op::Mix { a, b, by } => {
            mh.write_str("mix");
            hash_valref(&mut mh, a, env, line)?;
            hash_valref(&mut mh, b, env, line)?;
            mh.write_u64(lookup_hash(env, by, line)?);
        }
        Op::GradMap { src, stops } => {
            mh.write_str("grad_map");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_usize(stops.len());
            for &(p, c) in stops {
                mh.write_f32(p);
                mh.write_f32(c[0]);
                mh.write_f32(c[1]);
                mh.write_f32(c[2]);
            }
        }
        Op::Curvature { src, rad, strength } => {
            mh.write_str("curvature");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(*rad);
            mh.write_f32(*strength);
        }
        Op::Hbao {
            src,
            rad,
            strength,
            dirs,
        } => {
            mh.write_str("hbao");
            mh.write_u64(lookup_hash(env, src, line)?);
            mh.write_f32(tile_w);
            mh.write_f32(tile_h);
            mh.write_f32(depth);
            mh.write_f32(*rad);
            mh.write_f32(*strength);
            mh.write_usize(*dirs);
        }
    }

    let base = mh.finish();
    if has_second {
        let mut mh2 = mh;
        mh2.write_u64(0x2222_2222_2222_2222);
        Ok((base, Some(mh2.finish())))
    } else {
        Ok((base, None))
    }
}
