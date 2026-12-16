//! RSX 2D/2.5D textured & vertex-colored triangle/quad rasterizer with alpha blending and scissor.

use cellforge_memory::MemoryBus;

use crate::{RsxEngine, RSX_VRAM_APERTURE_SIZE, RSX_VRAM_BASE};

pub const CELL_GCM_PRIMITIVE_TRIANGLES: u32 = 5;
pub const CELL_GCM_PRIMITIVE_TRIANGLE_STRIP: u32 = 6;
pub const CELL_GCM_PRIMITIVE_TRIANGLE_FAN: u32 = 7;
pub const CELL_GCM_PRIMITIVE_QUADS: u32 = 8;

// Standard GL/NV40 blend factors
pub const NV40_BLEND_ZERO: u32 = 0x0000;
pub const NV40_BLEND_ONE: u32 = 0x0001;
pub const NV40_BLEND_SRC_COLOR: u32 = 0x0300;
pub const NV40_BLEND_ONE_MINUS_SRC_COLOR: u32 = 0x0301;
pub const NV40_BLEND_SRC_ALPHA: u32 = 0x0302;
pub const NV40_BLEND_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
pub const NV40_BLEND_DST_ALPHA: u32 = 0x0304;
pub const NV40_BLEND_ONE_MINUS_DST_ALPHA: u32 = 0x0305;
pub const NV40_BLEND_DST_COLOR: u32 = 0x0306;
pub const NV40_BLEND_ONE_MINUS_DST_COLOR: u32 = 0x0307;

#[derive(Debug, Clone, Copy)]
pub struct RsxVertex {
    pub pos: [f32; 4],
    pub color: [f32; 4],
    pub uv: [f32; 2],
}

impl Default for RsxVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
            uv: [0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RsxTextureUnit {
    pub enabled: bool,
    pub offset: u32,
    pub location: u8, // 0 = Local VRAM, 1 = Main RAM IO
    pub format: u8,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub remap: u32,
    pub wrap_s: u8,
    pub wrap_t: u8,
}

impl Default for RsxTextureUnit {
    fn default() -> Self {
        Self {
            enabled: false,
            offset: 0,
            location: 0,
            format: 0,
            width: 0,
            height: 0,
            pitch: 0,
            remap: 0x0000_AAE4, // Identity ARGB remap (A<-A, R<-R, G<-G, B<-B)
            wrap_s: 1,          // WRAP
            wrap_t: 1,          // WRAP
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RsxAlphaTest {
    pub enabled: bool,
    pub func: u32,
    pub ref_val: u8,
}

impl Default for RsxAlphaTest {
    fn default() -> Self {
        Self {
            enabled: false,
            func: 0x0207, // ALWAYS
            ref_val: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RsxBlendState {
    pub enabled: bool,
    pub sfactor: u32,
    pub dfactor: u32,
}

impl Default for RsxBlendState {
    fn default() -> Self {
        Self {
            enabled: false,
            sfactor: NV40_BLEND_SRC_ALPHA,
            dfactor: NV40_BLEND_ONE_MINUS_SRC_ALPHA,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RsxScissor {
    pub enabled: bool,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

pub fn draw_primitives(
    rsx: &RsxEngine,
    mem: &MemoryBus,
    mode: u32,
    verts: &[RsxVertex],
) {
    static DUMP_FLIP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let dump_target = *DUMP_FLIP.get_or_init(|| {
        std::env::var("CELLFORGE_DUMP_FLIP")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
    });
    if dump_target == Some(rsx.stats.flip_count) {
        let v0 = verts.first().copied().unwrap_or_default();
        let v1 = verts.get(1).copied().unwrap_or_default();
        let v2 = verts.get(2).copied().unwrap_or_default();
        let tc0 = sample_tex0(rsx, mem, v0.uv[0], v0.uv[1]);
        let t0 = &rsx.textures[0];
        let mut nz = 0usize;
        if t0.enabled {
            let base = if t0.location == 1 && rsx.io_base != 0 {
                rsx.io_base
            } else {
                RSX_VRAM_BASE
            };
            let mut probe = [0u8; 4096];
            if mem.read_bytes(base.wrapping_add(t0.offset), &mut probe).is_ok() {
                nz = probe.iter().filter(|&&b| b != 0).count();
            }
        }
        eprintln!(
            "[AUDIT #{}] m={} n={} surf=0x{:X}({}x{}) t0=(en={} off=0x{:X} loc={} fmt=0x{:02X} {}x{} p={} rm=0x{:04X} nz4k={}) bl=({},{:X},{:X}) at=({},{:X},{}) v0=({:.0},{:.0} uv={:.3},{:.3}) v1=({:.0},{:.0} uv={:.3},{:.3}) v2=({:.0},{:.0} uv={:.3},{:.3}) tc0={:.2},{:.2},{:.2},{:.2}",
            rsx.stats.draw_calls,
            mode,
            verts.len(),
            rsx.surface_color_offset,
            rsx.surface_clip_w,
            rsx.surface_clip_h,
            t0.enabled,
            t0.offset,
            t0.location,
            t0.format,
            t0.width,
            t0.height,
            t0.pitch,
            t0.remap & 0xFFFF,
            nz,
            rsx.blend.enabled,
            rsx.blend.sfactor,
            rsx.blend.dfactor,
            rsx.alpha_test.enabled,
            rsx.alpha_test.func,
            rsx.alpha_test.ref_val,
            v0.pos[0],
            v0.pos[1],
            v0.uv[0],
            v0.uv[1],
            v1.pos[0],
            v1.pos[1],
            v1.uv[0],
            v1.uv[1],
            v2.pos[0],
            v2.pos[1],
            v2.uv[0],
            v2.uv[1],
            tc0[0],
            tc0[1],
            tc0[2],
            tc0[3],
        );
    }
    match mode {
        CELL_GCM_PRIMITIVE_TRIANGLES => {
            for tri in verts.chunks_exact(3) {
                raster_triangle(rsx, mem, tri[0], tri[1], tri[2]);
            }
        }
        CELL_GCM_PRIMITIVE_TRIANGLE_STRIP => {
            for i in 0..verts.len().saturating_sub(2) {
                if i % 2 == 0 {
                    raster_triangle(rsx, mem, verts[i], verts[i + 1], verts[i + 2]);
                } else {
                    raster_triangle(rsx, mem, verts[i + 1], verts[i], verts[i + 2]);
                }
            }
        }
        CELL_GCM_PRIMITIVE_TRIANGLE_FAN => {
            if verts.len() >= 3 {
                for i in 1..(verts.len() - 1) {
                    raster_triangle(rsx, mem, verts[0], verts[i], verts[i + 1]);
                }
            }
        }
        CELL_GCM_PRIMITIVE_QUADS => {
            for quad in verts.chunks_exact(4) {
                raster_triangle(rsx, mem, quad[0], quad[1], quad[2]);
                raster_triangle(rsx, mem, quad[0], quad[2], quad[3]);
            }
        }
        _ => {}
    }
}

#[inline]
fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

#[inline]
fn is_top_left(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    let dx = bx - ax;
    let dy = by - ay;
    (dy == 0.0 && dx > 0.0) || dy < 0.0
}

fn sample_tex0(rsx: &RsxEngine, mem: &MemoryBus, u: f32, v: f32) -> [f32; 4] {
    crate::texture::sample_texture(&rsx.textures[0], rsx.io_base, mem, u, v)
}

#[inline]
fn passes_alpha_test(alpha_u8: u8, at: &RsxAlphaTest) -> bool {
    if !at.enabled {
        return true;
    }
    match at.func {
        0x0200 => false,                  // NEVER
        0x0201 => alpha_u8 < at.ref_val,  // LESS
        0x0202 => alpha_u8 == at.ref_val, // EQUAL
        0x0203 => alpha_u8 <= at.ref_val, // LEQUAL
        0x0204 => alpha_u8 > at.ref_val,  // GREATER
        0x0205 => alpha_u8 != at.ref_val, // NOTEQUAL
        0x0206 => alpha_u8 >= at.ref_val, // GEQUAL
        _ => true,                        // ALWAYS (0x0207)
    }
}

#[inline]
fn blend_channel(factor: u32, src: [f32; 4], dst: [f32; 4], c: usize) -> f32 {
    match factor & 0xFFFF {
        NV40_BLEND_ZERO => 0.0,
        NV40_BLEND_ONE => 1.0,
        NV40_BLEND_SRC_COLOR => src[c],
        NV40_BLEND_ONE_MINUS_SRC_COLOR => 1.0 - src[c],
        NV40_BLEND_SRC_ALPHA => src[3],
        NV40_BLEND_ONE_MINUS_SRC_ALPHA => 1.0 - src[3],
        NV40_BLEND_DST_ALPHA => dst[3],
        NV40_BLEND_ONE_MINUS_DST_ALPHA => 1.0 - dst[3],
        NV40_BLEND_DST_COLOR => dst[c],
        NV40_BLEND_ONE_MINUS_DST_COLOR => 1.0 - dst[c],
        _ => 1.0,
    }
}

fn raster_triangle(rsx: &RsxEngine, mem: &MemoryBus, v0: RsxVertex, v1: RsxVertex, v2: RsxVertex) {
    // Skip color rasterization completely when color writes are masked off (e.g. Z-prepass)
    if (rsx.color_mask & 0x0101_0101) == 0 {
        return;
    }
    // Reject NaN/Inf vertex coordinates immediately
    if !v0.pos[0].is_finite()
        || !v0.pos[1].is_finite()
        || !v1.pos[0].is_finite()
        || !v1.pos[1].is_finite()
        || !v2.pos[0].is_finite()
        || !v2.pos[1].is_finite()
    {
        return;
    }

    let surf_w = rsx.surface_clip_w.min(1920);
    let surf_h = rsx.surface_clip_h.min(1080);
    let pitch = rsx.surface_color_pitch;
    let clip_end_x = u64::from(rsx.surface_clip_x).saturating_add(u64::from(surf_w));
    let clip_end_y = u64::from(rsx.surface_clip_y).saturating_add(u64::from(surf_h));
    if surf_w == 0
        || surf_h == 0
        || clip_end_x.saturating_mul(4) > u64::from(pitch)
        || clip_end_x > i32::MAX as u64
        || clip_end_y > i32::MAX as u64
    {
        return;
    }

    // Active clip bounds (intersection of surface clip and optional scissor)
    let mut clip_min_x = rsx.surface_clip_x as i32;
    let mut clip_min_y = rsx.surface_clip_y as i32;
    let mut clip_max_x = clip_end_x as i32;
    let mut clip_max_y = clip_end_y as i32;
    if rsx.scissor.enabled {
        clip_min_x = clip_min_x.max((rsx.scissor.x as u64).min(i32::MAX as u64) as i32);
        clip_min_y = clip_min_y.max((rsx.scissor.y as u64).min(i32::MAX as u64) as i32);
        clip_max_x = clip_max_x.min(
            u64::from(rsx.scissor.x)
                .saturating_add(u64::from(rsx.scissor.w))
                .min(i32::MAX as u64) as i32,
        );
        clip_max_y = clip_max_y.min(
            u64::from(rsx.scissor.y)
                .saturating_add(u64::from(rsx.scissor.h))
                .min(i32::MAX as u64) as i32,
        );
    }
    if clip_min_x >= clip_max_x || clip_min_y >= clip_max_y {
        return;
    }

    let area = edge(v0.pos[0], v0.pos[1], v1.pos[0], v1.pos[1], v2.pos[0], v2.pos[1]);
    if !area.is_finite() || area.abs() < 1e-6 {
        return;
    }
    // Canonicalize winding to positive area so top-left fill rule prevents double-blending shared edges
    let (v0, v1, v2, area) = if area < 0.0 {
        (v0, v2, v1, -area)
    } else {
        (v0, v1, v2, area)
    };
    let inv_area = 1.0 / area;
    let tl0 = is_top_left(v1.pos[0], v1.pos[1], v2.pos[0], v2.pos[1]);
    let tl1 = is_top_left(v2.pos[0], v2.pos[1], v0.pos[0], v0.pos[1]);
    let tl2 = is_top_left(v0.pos[0], v0.pos[1], v1.pos[0], v1.pos[1]);

    let min_x = v0.pos[0]
        .min(v1.pos[0])
        .min(v2.pos[0])
        .floor()
        .max(clip_min_x as f32) as i32;
    let min_y = v0.pos[1]
        .min(v1.pos[1])
        .min(v2.pos[1])
        .floor()
        .max(clip_min_y as f32) as i32;
    let max_x = v0.pos[0]
        .max(v1.pos[0])
        .max(v2.pos[0])
        .ceil()
        .min(clip_max_x as f32) as i32;
    let max_y = v0.pos[1]
        .max(v1.pos[1])
        .max(v2.pos[1])
        .ceil()
        .min(clip_max_y as f32) as i32;

    for py in min_y..max_y {
        for px in min_x..max_x {
            let fx = (px as f32) + 0.5;
            let fy = (py as f32) + 0.5;
            let w0 = edge(v1.pos[0], v1.pos[1], v2.pos[0], v2.pos[1], fx, fy);
            let w1 = edge(v2.pos[0], v2.pos[1], v0.pos[0], v0.pos[1], fx, fy);
            let w2 = edge(v0.pos[0], v0.pos[1], v1.pos[0], v1.pos[1], fx, fy);
            let in0 = w0 > 0.0 || (w0 == 0.0 && tl0);
            let in1 = w1 > 0.0 || (w1 == 0.0 && tl1);
            let in2 = w2 > 0.0 || (w2 == 0.0 && tl2);
            if !in0 || !in1 || !in2 {
                continue;
            }
            let b0 = w0 * inv_area;
            let b1 = w1 * inv_area;
            let b2 = w2 * inv_area;

            // Perspective-correct interpolation using inv_w stored in pos[3]
            let iw0 = v0.pos[3];
            let iw1 = v1.pos[3];
            let iw2 = v2.pos[3];
            let (p0, p1, p2) = if iw0 > 0.0 && iw1 > 0.0 && iw2 > 0.0 {
                let k0 = b0 * iw0;
                let k1 = b1 * iw1;
                let k2 = b2 * iw2;
                let sum = k0 + k1 + k2;
                if sum > 1e-12 {
                    let inv_sum = 1.0 / sum;
                    (k0 * inv_sum, k1 * inv_sum, k2 * inv_sum)
                } else {
                    (b0, b1, b2)
                }
            } else {
                (b0, b1, b2)
            };

            let u = v0.uv[0] * p0 + v1.uv[0] * p1 + v2.uv[0] * p2;
            let v = v0.uv[1] * p0 + v1.uv[1] * p1 + v2.uv[1] * p2;
            let vc = [
                v0.color[0] * p0 + v1.color[0] * p1 + v2.color[0] * p2,
                v0.color[1] * p0 + v1.color[1] * p1 + v2.color[1] * p2,
                v0.color[2] * p0 + v1.color[2] * p1 + v2.color[2] * p2,
                v0.color[3] * p0 + v1.color[3] * p1 + v2.color[3] * p2,
            ];
            let tc = sample_tex0(rsx, mem, u, v);
            let clamp01 = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
            let mut src = [
                clamp01(vc[0] * tc[0]),
                clamp01(vc[1] * tc[1]),
                clamp01(vc[2] * tc[2]),
                clamp01(vc[3] * tc[3]),
            ];
            let alpha_u8 = (src[3] * 255.0).round() as u8;
            if !passes_alpha_test(alpha_u8, &rsx.alpha_test) {
                continue;
            }

            let vram_off = u64::from(rsx.surface_color_offset)
                .saturating_add(u64::from(py as u32).saturating_mul(u64::from(pitch)))
                .saturating_add(u64::from(px as u32).saturating_mul(4));
            if vram_off.saturating_add(4) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                continue;
            }
            let addr = RSX_VRAM_BASE + (vram_off as u32);

            // UbiArt fullscreen bloom/lightmap composite (blend=false, half-res tex0 over full-res color buffer):
            // sample full-res scene from tex1 (if bound) or existing dst, and add bloom/lightmap from tex0.
            let is_lightmap_composite = !rsx.blend.enabled
                && rsx.textures[0].enabled
                && rsx.textures[0].width > 0
                && rsx.textures[0].width * 2 == surf_w
                && rsx.textures[0].height * 2 == surf_h
                && rsx.textures[0].offset != rsx.surface_color_offset;
            if is_lightmap_composite {
                let scene = if rsx.textures[1].enabled
                    && rsx.textures[1].width == surf_w
                    && rsx.textures[1].height == surf_h
                {
                    crate::texture::sample_texture(&rsx.textures[1], rsx.io_base, mem, u, v)
                } else if let Ok(dst_argb) = mem.read_u32(addr) {
                    let [da, dr, dg, db] = dst_argb.to_be_bytes();
                    [
                        f32::from(dr) / 255.0,
                        f32::from(dg) / 255.0,
                        f32::from(db) / 255.0,
                        f32::from(da) / 255.0,
                    ]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                };
                src[0] = clamp01(scene[0] + src[0] * 0.45);
                src[1] = clamp01(scene[1] + src[1] * 0.45);
                src[2] = clamp01(scene[2] + src[2] * 0.45);
                src[3] = scene[3];
            }

            if rsx.blend.enabled {
                if let Ok(dst_argb) = mem.read_u32(addr) {
                    let [da, dr, dg, db] = dst_argb.to_be_bytes();
                    let dst = [
                        f32::from(dr) / 255.0,
                        f32::from(dg) / 255.0,
                        f32::from(db) / 255.0,
                        f32::from(da) / 255.0,
                    ];
                    let s_rgb = rsx.blend.sfactor & 0xFFFF;
                    let d_rgb = rsx.blend.dfactor & 0xFFFF;
                    let s_a = if (rsx.blend.sfactor >> 16) != 0 {
                        rsx.blend.sfactor >> 16
                    } else {
                        s_rgb
                    };
                    let d_a = if (rsx.blend.dfactor >> 16) != 0 {
                        rsx.blend.dfactor >> 16
                    } else {
                        d_rgb
                    };
                    let orig_src = src;
                    let eq_rgb = rsx.blend_equation & 0xFFFF;
                    let eq_a = if (rsx.blend_equation >> 16) != 0 {
                        rsx.blend_equation >> 16
                    } else {
                        eq_rgb
                    };
                    let combine = |eq: u32, s: f32, d: f32| -> f32 {
                        match eq {
                            0x8007 => s.min(d),        // MIN
                            0x8008 => s.max(d),        // MAX
                            0x800A => clamp01(s - d),  // SUBTRACT
                            0x800B => clamp01(d - s),  // REVERSE_SUBTRACT
                            _ => clamp01(s + d),       // ADD (0x8006)
                        }
                    };
                    for c in 0..3 {
                        let sf = blend_channel(s_rgb, orig_src, dst, c);
                        let df = blend_channel(d_rgb, orig_src, dst, c);
                        src[c] = combine(eq_rgb, orig_src[c] * sf, dst[c] * df);
                    }
                    let sf_a = blend_channel(s_a, orig_src, dst, 3);
                    let df_a = blend_channel(d_a, orig_src, dst, 3);
                    src[3] = combine(eq_a, orig_src[3] * sf_a, dst[3] * df_a);
                }
            }

            let mut out_bytes = [
                (src[3] * 255.0).round() as u8,
                (src[0] * 255.0).round() as u8,
                (src[1] * 255.0).round() as u8,
                (src[2] * 255.0).round() as u8,
            ];
            let mask = rsx.color_mask;
            if (mask & 0x0101_0101) != 0x0101_0101 {
                if let Ok(cur) = mem.read_u32(addr) {
                    let cur_b = cur.to_be_bytes();
                    if (mask & 0x0100_0000) == 0 { out_bytes[0] = cur_b[0]; } // A
                    if (mask & 0x0001_0000) == 0 { out_bytes[1] = cur_b[1]; } // R
                    if (mask & 0x0000_0100) == 0 { out_bytes[2] = cur_b[2]; } // G
                    if (mask & 0x0000_0001) == 0 { out_bytes[3] = cur_b[3]; } // B
                }
            }
            let _ = mem.write_u32(addr, u32::from_be_bytes(out_bytes));
        }
    }
}
