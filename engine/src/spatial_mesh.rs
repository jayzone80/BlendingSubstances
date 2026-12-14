//! Fast multi-threaded mesh triangle rasterizer, dihedral curvature extractor,
//! and BVH ray-traced Ambient Occlusion baker for UV-free `.bsub3d` Spatial Texturing.
//!
//! Zero external dependencies; parallelized with `std::thread::scope`.

use std::collections::HashMap;
use std::f32::consts::TAU;

use crate::buffer::thread_count;

#[inline]
pub fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v3_len(a: [f32; 3]) -> f32 {
    v3_dot(a, a).sqrt()
}

#[inline]
pub fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v3_len(a);
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn quantize_pos(p: [f32; 3]) -> (i32, i32, i32) {
    (
        (p[0] * 10000.0).round() as i32,
        (p[1] * 10000.0).round() as i32,
        (p[2] * 10000.0).round() as i32,
    )
}

#[derive(Clone, Copy)]
pub struct TriGeom {
    pub p: [[f32; 3]; 3],
    pub n: [[f32; 3]; 3],
    pub uv: [[f32; 2]; 3],
    pub orig_uv: [[f32; 2]; 3],
    pub mesh_id: u16,
    pub face_n: [f32; 3],
    pub tangent: [f32; 3],
    pub bitan_sign: f32,
    pub convex: [f32; 3],
    pub concave: [f32; 3],
}

/// Cached baked geometry maps for a mesh set at a specific resolution (`y = 0` is UV `v = 0`, matching Blender Image.pixels).
pub struct SpatialMeshBake {
    pub res: usize,
    pub mesh_hash: u64,
    pub valid: Vec<u8>,       // 0 = empty gutter, 1 = rasterized surface, 2 = dilated margin
    pub pos: Vec<[f32; 3]>,   // world-space position (meters)
    pub norm: Vec<[f32; 3]>,  // world-space unit shading normal
    pub tan: Vec<[f32; 3]>,   // world-space unit tangent (+U)
    pub bsign: Vec<f32>,      // +1 or -1 bitangent sign (B = bsign * cross(N, T))
    pub orig_uv: Vec<[f32; 2]>,
    pub mesh_id: Vec<u16>,
    pub convex: Vec<f32>,     // 0..1 outer edge / bevel curvature
    pub concave: Vec<f32>,    // 0..1 inner corner / crevice curvature
    pub ao_short: Vec<f32>,   // 0..1 short-range cavity AO (1 = open, 0 = occluded)
    pub ao_wide: Vec<f32>,    // 0..1 wide contact AO (1 = open, 0 = occluded)
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

// ---------------------------------------------------------------------------
// Minimal flat AABB BVH for fast multi-threaded ray-traced AO
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    #[inline]
    fn grow_pt(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            if p[k] < self.min[k] {
                self.min[k] = p[k];
            }
            if p[k] > self.max[k] {
                self.max[k] = p[k];
            }
        }
    }

    #[inline]
    fn hit(&self, ro: [f32; 3], inv_d: [f32; 3], t_min: f32, t_max: f32) -> bool {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for k in 0..3 {
            let a = (self.min[k] - ro[k]) * inv_d[k];
            let b = (self.max[k] - ro[k]) * inv_d[k];
            let lo = a.min(b);
            let hi = a.max(b);
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            if t1 < t0 {
                return false;
            }
        }
        true
    }
}

struct BvhNode {
    aabb: Aabb,
    left: u32,  // child node index if count == 0, else first tri index in `tri_indices`
    right: u32, // right child node index if count == 0
    count: u32, // 0 = internal node, >0 = leaf tri count
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    tri_indices: Vec<u32>,
    tris: Vec<[[f32; 3]; 3]>,
}

impl TriBvh {
    fn build(geoms: &[TriGeom]) -> Self {
        let n = geoms.len();
        let tris: Vec<[[f32; 3]; 3]> = geoms.iter().map(|g| g.p).collect();
        let mut tri_indices: Vec<u32> = (0..n as u32).collect();
        let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(n);
        let mut tri_aabbs: Vec<Aabb> = Vec::with_capacity(n);
        for t in &tris {
            let mut b = Aabb::empty();
            b.grow_pt(t[0]);
            b.grow_pt(t[1]);
            b.grow_pt(t[2]);
            tri_aabbs.push(b);
            centroids.push([
                (t[0][0] + t[1][0] + t[2][0]) / 3.0,
                (t[0][1] + t[1][1] + t[2][1]) / 3.0,
                (t[0][2] + t[1][2] + t[2][2]) / 3.0,
            ]);
        }

        let mut nodes = Vec::with_capacity((n * 2).max(1));
        if n > 0 {
            Self::build_node(&mut nodes, &mut tri_indices, &centroids, &tri_aabbs, 0, n);
        }
        Self {
            nodes,
            tri_indices,
            tris,
        }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        tri_indices: &mut [u32],
        centroids: &[[f32; 3]],
        tri_aabbs: &[Aabb],
        start: usize,
        end: usize,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        let mut bounds = Aabb::empty();
        let mut c_bounds = Aabb::empty();
        for &ti in &tri_indices[start..end] {
            let b = tri_aabbs[ti as usize];
            bounds.grow_pt(b.min);
            bounds.grow_pt(b.max);
            c_bounds.grow_pt(centroids[ti as usize]);
        }
        let count = end - start;
        nodes.push(BvhNode {
            aabb: bounds,
            left: start as u32,
            right: 0,
            count: count as u32,
        });

        if count <= 6 {
            return node_idx;
        }

        let ext = [
            c_bounds.max[0] - c_bounds.min[0],
            c_bounds.max[1] - c_bounds.min[1],
            c_bounds.max[2] - c_bounds.min[2],
        ];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        if ext[axis] < 1e-7 {
            return node_idx;
        }

        let mid_val = 0.5 * (c_bounds.min[axis] + c_bounds.max[axis]);
        let mut i = start;
        let mut j = end;
        while i < j {
            if centroids[tri_indices[i] as usize][axis] < mid_val {
                i += 1;
            } else {
                j -= 1;
                tri_indices.swap(i, j);
            }
        }
        let split = if i == start || i == end {
            start + count / 2
        } else {
            i
        };

        let left = Self::build_node(nodes, tri_indices, centroids, tri_aabbs, start, split);
        let right = Self::build_node(nodes, tri_indices, centroids, tri_aabbs, split, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].count = 0;
        node_idx
    }

    /// Closest hit distance in `(t_min, t_max)`, or `t_max` if no hit.
    #[inline]
    fn trace_closest(&self, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> f32 {
        if self.nodes.is_empty() {
            return t_max;
        }
        let inv_d = [
            if rd[0].abs() > 1e-10 { 1.0 / rd[0] } else { 1e10 },
            if rd[1].abs() > 1e-10 { 1.0 / rd[1] } else { 1e10 },
            if rd[2].abs() > 1e-10 { 1.0 / rd[2] } else { 1e10 },
        ];
        let mut best = t_max;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if !n.aabb.hit(ro, inv_d, t_min, best) {
                continue;
            }
            if n.count > 0 {
                let s = n.left as usize;
                let e = s + n.count as usize;
                for &ti in &self.tri_indices[s..e] {
                    let t = self.tris[ti as usize];
                    let e1 = v3_sub(t[1], t[0]);
                    let e2 = v3_sub(t[2], t[0]);
                    let pvec = v3_cross(rd, e2);
                    let det = v3_dot(e1, pvec);
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let tvec = v3_sub(ro, t[0]);
                    let u = v3_dot(tvec, pvec) * inv_det;
                    if u < 0.0 || u > 1.0 {
                        continue;
                    }
                    let qvec = v3_cross(tvec, e1);
                    let v = v3_dot(rd, qvec) * inv_det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let hit_t = v3_dot(e2, qvec) * inv_det;
                    if hit_t > t_min && hit_t < best {
                        best = hit_t;
                    }
                }
            } else if sp + 2 <= 64 {
                stack[sp] = n.left;
                stack[sp + 1] = n.right;
                sp += 2;
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Dihedral Curvature + Tangent Frame precomputation
// ---------------------------------------------------------------------------

fn compute_curvature_and_tangents(geoms: &mut [TriGeom]) {
    // Weld 3D vertices by quantized position so split-normal bevel edges share connectivity.
    let mut pos_to_vid: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(geoms.len());
    let mut vert_positions: Vec<[f32; 3]> = Vec::new();
    let mut tri_vids: Vec<[u32; 3]> = Vec::with_capacity(geoms.len());

    for g in geoms.iter() {
        let mut vids = [0u32; 3];
        for k in 0..3 {
            let key = quantize_pos(g.p[k]);
            let id = *pos_to_vid.entry(key).or_insert_with(|| {
                let nid = vert_positions.len() as u32;
                vert_positions.push(g.p[k]);
                nid
            });
            vids[k] = id;
        }
        tri_vids.push(vids);
    }

    // Build undirected edge -> incident triangles
    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(geoms.len() * 2);
    let mut tri_centers: Vec<[f32; 3]> = Vec::with_capacity(geoms.len());

    for (ti, g) in geoms.iter_mut().enumerate() {
        let e1 = v3_sub(g.p[1], g.p[0]);
        let e2 = v3_sub(g.p[2], g.p[0]);
        g.face_n = v3_norm(v3_cross(e1, e2));

        // UV tangent frame (OpenGL: +U = T, +V = B)
        let du1 = g.uv[1][0] - g.uv[0][0];
        let dv1 = g.uv[1][1] - g.uv[0][1];
        let du2 = g.uv[2][0] - g.uv[0][0];
        let dv2 = g.uv[2][1] - g.uv[0][1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() > 1e-10 {
            let inv = 1.0 / det;
            let t_raw = [
                (e1[0] * dv2 - e2[0] * dv1) * inv,
                (e1[1] * dv2 - e2[1] * dv1) * inv,
                (e1[2] * dv2 - e2[2] * dv1) * inv,
            ];
            let b_raw = [
                (e2[0] * du1 - e1[0] * du2) * inv,
                (e2[1] * du1 - e1[1] * du2) * inv,
                (e2[2] * du1 - e1[2] * du2) * inv,
            ];
            let n = g.face_n;
            // Gram-Schmidt orthogonalize T against face_n
            let t_orth = v3_norm(v3_sub(t_raw, v3_mul(n, v3_dot(n, t_raw))));
            let sign = if v3_dot(v3_cross(n, t_orth), b_raw) < 0.0 {
                -1.0
            } else {
                1.0
            };
            g.tangent = t_orth;
            g.bitan_sign = sign;
        } else {
            let n = g.face_n;
            let up = if n[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            g.tangent = v3_norm(v3_cross(up, n));
            g.bitan_sign = 1.0;
        }

        tri_centers.push([
            (g.p[0][0] + g.p[1][0] + g.p[2][0]) / 3.0,
            (g.p[0][1] + g.p[1][1] + g.p[2][1]) / 3.0,
            (g.p[0][2] + g.p[1][2] + g.p[2][2]) / 3.0,
        ]);

        let v = tri_vids[ti];
        for &(a, b) in &[(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
            if a == b {
                continue;
            }
            let ek = if a < b { (a, b) } else { (b, a) };
            edge_tris.entry(ek).or_default().push(ti);
        }
    }

    // Accumulate max convex/concave dihedral curvature per welded vertex
    let nv = vert_positions.len();
    let mut v_conv = vec![0.0f32; nv];
    let mut v_conc = vec![0.0f32; nv];

    for (&(va, vb), tris) in &edge_tris {
        if tris.len() < 2 {
            continue;
        }
        let ta = tris[0];
        let tb = tris[1];
        let na = geoms[ta].face_n;
        let nb = geoms[tb].face_n;
        let d = v3_dot(na, nb).clamp(-1.0, 1.0);
        // Angle in [0, pi]; ignore coplanar faces (< ~6 deg)
        let angle = d.acos();
        if angle < 0.10 {
            continue;
        }
        // Normalize so 45-deg bevel chamfer = ~0.65, 90-deg corner = 1.0
        let strength = (angle / 1.25).clamp(0.0, 1.0);
        let dir_ab = v3_sub(tri_centers[tb], tri_centers[ta]);
        // If tb sits behind ta's plane (dot < 0), the edge bends outward (CONVEX)
        let bend = v3_dot(dir_ab, na);
        if bend < -1e-6 {
            v_conv[va as usize] = v_conv[va as usize].max(strength);
            v_conv[vb as usize] = v_conv[vb as usize].max(strength);
        } else if bend > 1e-6 {
            v_conc[va as usize] = v_conc[va as usize].max(strength);
            v_conc[vb as usize] = v_conc[vb as usize].max(strength);
        }
    }

    for (ti, g) in geoms.iter_mut().enumerate() {
        let v = tri_vids[ti];
        for k in 0..3 {
            g.convex[k] = v_conv[v[k] as usize];
            g.concave[k] = v_conc[v[k] as usize];
        }
    }
}

// ---------------------------------------------------------------------------
// Rasterization + Island Margin Dilation + Multi-Threaded BVH AO
// ---------------------------------------------------------------------------

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn build_onb(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t = v3_norm(v3_cross(up, n));
    let b = v3_cross(n, t);
    (t, b)
}

fn dilate_fields(bake: &mut SpatialMeshBake, passes: usize) {
    let res = bake.res;
    let mut cur_valid = bake.valid.clone();
    for _ in 0..passes {
        let mut next_valid = cur_valid.clone();
        let mut updates: Vec<(usize, usize)> = Vec::new();
        for y in 0..res {
            for x in 0..res {
                let idx = y * res + x;
                if cur_valid[idx] != 0 {
                    continue;
                }
                // Check 4-neighbors first, then diagonals
                let mut src = None;
                const OFFS: [(i32, i32); 8] = [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, -1),
                    (-1, 1),
                    (1, 1),
                ];
                for &(ox, oy) in &OFFS {
                    let nx = x as i32 + ox;
                    let ny = y as i32 + oy;
                    if nx >= 0 && nx < res as i32 && ny >= 0 && ny < res as i32 {
                        let nidx = ny as usize * res + nx as usize;
                        if cur_valid[nidx] != 0 {
                            src = Some(nidx);
                            break;
                        }
                    }
                }
                if let Some(sidx) = src {
                    updates.push((idx, sidx));
                    next_valid[idx] = 2;
                }
            }
        }
        if updates.is_empty() {
            break;
        }
        for (dst, src) in updates {
            bake.pos[dst] = bake.pos[src];
            bake.norm[dst] = bake.norm[src];
            bake.tan[dst] = bake.tan[src];
            bake.bsign[dst] = bake.bsign[src];
            bake.orig_uv[dst] = bake.orig_uv[src];
            bake.mesh_id[dst] = bake.mesh_id[src];
            bake.convex[dst] = bake.convex[src];
            bake.concave[dst] = bake.concave[src];
            bake.ao_short[dst] = bake.ao_short[src];
            bake.ao_wide[dst] = bake.ao_wide[src];
        }
        cur_valid = next_valid;
    }
    bake.valid = cur_valid;
}

/// Smooth a scalar map across valid texels of the same mesh (kills 16-ray AO noise cleanly).
fn smooth_scalar_valid(src: &[f32], valid: &[u8], mesh_id: &[u16], res: usize) -> Vec<f32> {
    let mut dst = src.to_vec();
    for y in 0..res {
        for x in 0..res {
            let idx = y * res + x;
            if valid[idx] != 1 {
                continue;
            }
            let mid = mesh_id[idx];
            let mut sum = src[idx] * 4.0;
            let mut wsum = 4.0f32;
            const K: [(i32, i32, f32); 8] = [
                (-1, 0, 2.0),
                (1, 0, 2.0),
                (0, -1, 2.0),
                (0, 1, 2.0),
                (-1, -1, 1.0),
                (1, -1, 1.0),
                (-1, 1, 1.0),
                (1, 1, 1.0),
            ];
            for &(ox, oy, w) in &K {
                let nx = x as i32 + ox;
                let ny = y as i32 + oy;
                if nx >= 0 && nx < res as i32 && ny >= 0 && ny < res as i32 {
                    let nidx = ny as usize * res + nx as usize;
                    if valid[nidx] == 1 && mesh_id[nidx] == mid {
                        sum += src[nidx] * w;
                        wsum += w;
                    }
                }
            }
            dst[idx] = sum / wsum;
        }
    }
    dst
}

/// Build `SpatialMeshBake` from evaluated world-space triangles + `BSub_AutoUV` UVs.
pub fn bake_mesh_geometry(
    verts: &[f32],
    normals: &[f32],
    uvs: &[f32],
    orig_uvs: &[f32],
    mesh_ids: &[u32],
    res: usize,
    mesh_hash: u64,
    ao_rays: usize,
) -> Result<SpatialMeshBake, String> {
    let tri_count = mesh_ids.len();
    if tri_count == 0 {
        return Err("mesh bake requires at least 1 triangle".into());
    }
    if verts.len() != tri_count * 9 || normals.len() != tri_count * 9 || uvs.len() != tri_count * 6
    {
        return Err("mismatched triangle buffer lengths".into());
    }
    let has_orig_uv = orig_uvs.len() == tri_count * 6;

    let mut geoms = Vec::with_capacity(tri_count);
    let mut bounds_min = [f32::INFINITY; 3];
    let mut bounds_max = [f32::NEG_INFINITY; 3];

    for i in 0..tri_count {
        let v9 = i * 9;
        let u6 = i * 6;
        let p = [
            [verts[v9], verts[v9 + 1], verts[v9 + 2]],
            [verts[v9 + 3], verts[v9 + 4], verts[v9 + 5]],
            [verts[v9 + 6], verts[v9 + 7], verts[v9 + 8]],
        ];
        for pt in &p {
            for k in 0..3 {
                if pt[k] < bounds_min[k] {
                    bounds_min[k] = pt[k];
                }
                if pt[k] > bounds_max[k] {
                    bounds_max[k] = pt[k];
                }
            }
        }
        let n = [
            v3_norm([normals[v9], normals[v9 + 1], normals[v9 + 2]]),
            v3_norm([normals[v9 + 3], normals[v9 + 4], normals[v9 + 5]]),
            v3_norm([normals[v9 + 6], normals[v9 + 7], normals[v9 + 8]]),
        ];
        let uv = [
            [uvs[u6], uvs[u6 + 1]],
            [uvs[u6 + 2], uvs[u6 + 3]],
            [uvs[u6 + 4], uvs[u6 + 5]],
        ];
        let ouv = if has_orig_uv {
            [
                [orig_uvs[u6], orig_uvs[u6 + 1]],
                [orig_uvs[u6 + 2], orig_uvs[u6 + 3]],
                [orig_uvs[u6 + 4], orig_uvs[u6 + 5]],
            ]
        } else {
            uv
        };
        geoms.push(TriGeom {
            p,
            n,
            uv,
            orig_uv: ouv,
            mesh_id: mesh_ids[i].min(u16::MAX as u32) as u16,
            face_n: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitan_sign: 1.0,
            convex: [0.0; 3],
            concave: [0.0; 3],
        });
    }

    compute_curvature_and_tangents(&mut geoms);

    let n_px = res * res;
    let mut bake = SpatialMeshBake {
        res,
        mesh_hash,
        valid: vec![0u8; n_px],
        pos: vec![[0.0; 3]; n_px],
        norm: vec![[0.0, 0.0, 1.0]; n_px],
        tan: vec![[1.0, 0.0, 0.0]; n_px],
        bsign: vec![1.0; n_px],
        orig_uv: vec![[0.0; 2]; n_px],
        mesh_id: vec![0u16; n_px],
        convex: vec![0.0; n_px],
        concave: vec![0.0; n_px],
        ao_short: vec![1.0; n_px],
        ao_wide: vec![1.0; n_px],
        bounds_min,
        bounds_max,
    };

    // Rasterize all triangles into UV space (y = 0 is v = 0, matching Blender Image.pixels)
    let rf = res as f32;
    for g in &geoms {
        let x0 = g.uv[0][0] * rf;
        let y0 = g.uv[0][1] * rf;
        let x1 = g.uv[1][0] * rf;
        let y1 = g.uv[1][1] * rf;
        let x2 = g.uv[2][0] * rf;
        let y2 = g.uv[2][1] * rf;

        let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_x = x0.min(x1).min(x2).floor().max(0.0) as usize;
        let max_x = x0.max(x1).max(x2).ceil().min(rf - 1.0) as usize;
        let min_y = y0.min(y1).min(y2).floor().max(0.0) as usize;
        let max_y = y0.max(y1).max(y2).ceil().min(rf - 1.0) as usize;

        for py in min_y..=max_y {
            let cy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let cx = px as f32 + 0.5;
                let w0 = ((x1 - cx) * (y2 - cy) - (y1 - cy) * (x2 - cx)) * inv_area;
                let w1 = ((x2 - cx) * (y0 - cy) - (y2 - cy) * (x0 - cx)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let idx = py * res + px;
                bake.valid[idx] = 1;
                bake.pos[idx] = [
                    w0 * g.p[0][0] + w1 * g.p[1][0] + w2 * g.p[2][0],
                    w0 * g.p[0][1] + w1 * g.p[1][1] + w2 * g.p[2][1],
                    w0 * g.p[0][2] + w1 * g.p[1][2] + w2 * g.p[2][2],
                ];
                let nn = v3_norm([
                    w0 * g.n[0][0] + w1 * g.n[1][0] + w2 * g.n[2][0],
                    w0 * g.n[0][1] + w1 * g.n[1][1] + w2 * g.n[2][1],
                    w0 * g.n[0][2] + w1 * g.n[1][2] + w2 * g.n[2][2],
                ]);
                bake.norm[idx] = nn;
                // Re-orthogonalize tangent against interpolated shading normal
                let t_orth = v3_norm(v3_sub(g.tangent, v3_mul(nn, v3_dot(nn, g.tangent))));
                bake.tan[idx] = t_orth;
                bake.bsign[idx] = g.bitan_sign;
                bake.orig_uv[idx] = [
                    w0 * g.orig_uv[0][0] + w1 * g.orig_uv[1][0] + w2 * g.orig_uv[2][0],
                    w0 * g.orig_uv[0][1] + w1 * g.orig_uv[1][1] + w2 * g.orig_uv[2][1],
                ];
                bake.mesh_id[idx] = g.mesh_id;
                bake.convex[idx] = (w0 * g.convex[0] + w1 * g.convex[1] + w2 * g.convex[2]).clamp(0.0, 1.0);
                bake.concave[idx] = (w0 * g.concave[0] + w1 * g.concave[1] + w2 * g.concave[2]).clamp(0.0, 1.0);
            }
        }
    }

    // Multi-threaded BVH ray-traced short-range cavity AO + wide contact AO
    if ao_rays > 0 {
        let bvh = TriBvh::build(&geoms);
        let rays = ao_rays.clamp(4, 32);
        let short_dist = 0.045f32;
        let wide_dist = 0.25f32;
        let diag = v3_len(v3_sub(bounds_max, bounds_min)).max(0.05);
        let eps = (diag * 1e-4).clamp(1e-5, 5e-4);

        let nt = thread_count(res);
        let valid_ref = &bake.valid;
        let pos_ref = &bake.pos;
        let norm_ref = &bake.norm;
        let bvh_ref = &bvh;

        let mut ao_s = vec![1.0f32; n_px];
        let mut ao_w = vec![1.0f32; n_px];

        let trace_rows = |y0: usize, s_chunk: &mut [f32], w_chunk: &mut [f32]| {
            let rows = s_chunk.len() / res;
            for ry in 0..rows {
                let y = y0 + ry;
                for x in 0..res {
                    let idx = y * res + x;
                    if valid_ref[idx] != 1 {
                        continue;
                    }
                    let n = norm_ref[idx];
                    let ro = v3_add(pos_ref[idx], v3_mul(n, eps));
                    let (t_ax, b_ax) = build_onb(n);
                    let seed = hash_u32((x as u32).wrapping_mul(73856093) ^ (y as u32).wrapping_mul(19349663));
                    let ang_off = (seed & 0xffff) as f32 * (TAU / 65536.0);

                    let mut occ_s = 0.0f32;
                    let mut occ_w = 0.0f32;
                    for r in 0..rays {
                        let u1 = (r as f32
                            + ((hash_u32(seed ^ (r as u32).wrapping_mul(2_654_435_761)) & 0xfff)
                                as f32
                                / 4096.0))
                            / rays as f32;
                        let phi = ang_off + (r as f32) * 2.399_963_2; // golden angle
                        let r_disk = u1.sqrt();
                        let z = (1.0 - u1).max(0.0).sqrt();
                        let (sp, cp) = phi.sin_cos();
                        let lx = r_disk * cp;
                        let ly = r_disk * sp;
                        let rd = [
                            t_ax[0] * lx + b_ax[0] * ly + n[0] * z,
                            t_ax[1] * lx + b_ax[1] * ly + n[1] * z,
                            t_ax[2] * lx + b_ax[2] * ly + n[2] * z,
                        ];
                        let hit = bvh_ref.trace_closest(ro, rd, eps * 0.5, wide_dist);
                        if hit < wide_dist {
                            let fw = 1.0 - hit / wide_dist;
                            occ_w += fw * fw;
                            if hit < short_dist {
                                let fs = 1.0 - hit / short_dist;
                                occ_s += fs;
                            }
                        }
                    }
                    let inv_r = 1.0 / rays as f32;
                    s_chunk[ry * res + x] = (1.0 - occ_s * inv_r).clamp(0.0, 1.0);
                    w_chunk[ry * res + x] = (1.0 - occ_w * inv_r).clamp(0.0, 1.0);
                }
            }
        };

        if nt <= 1 {
            trace_rows(0, &mut ao_s, &mut ao_w);
        } else {
            let chunk_rows = (res + nt - 1) / nt;
            std::thread::scope(|s| {
                for (ti, (sc, wc)) in ao_s
                    .chunks_mut(chunk_rows * res)
                    .zip(ao_w.chunks_mut(chunk_rows * res))
                    .enumerate()
                {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || trace_rows(y0, sc, wc));
                }
            });
        }

        // Smooth 1 pass over valid texels to remove Monte Carlo speckle
        bake.ao_short = smooth_scalar_valid(&ao_s, &bake.valid, &bake.mesh_id, res);
        bake.ao_wide = smooth_scalar_valid(&ao_w, &bake.valid, &bake.mesh_id, res);
    }

    // Smooth curvature slightly so bevel edges read cleanly without triangle staircasing
    bake.convex = smooth_scalar_valid(&bake.convex, &bake.valid, &bake.mesh_id, res);
    bake.concave = smooth_scalar_valid(&bake.concave, &bake.valid, &bake.mesh_id, res);

    // Flood-fill 6 pixels outward into UV margins so mipmaps never bleed black seams
    dilate_fields(&mut bake, 6);

    Ok(bake)
}
