//! RSX 2D/2.5D textured & vertex-colored triangle/quad rasterizer with alpha blending and scissor.

use std::sync::atomic::{AtomicU8, Ordering};

use cellforge_memory::MemoryBus;
use rayon::prelude::*;

use crate::texture::TexBlockCache;
use crate::{RsxEngine, RSX_VRAM_BASE, RSX_VRAM_INITIAL_SIZE};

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
    let _ = mem.with_mapped_atomic(RSX_VRAM_BASE, RSX_VRAM_INITIAL_SIZE, |vram| {
        let mut cache0 = TexBlockCache::default();
        let mut cache1 = TexBlockCache::default();
        match mode {
            CELL_GCM_PRIMITIVE_TRIANGLES => {
                for tri in verts.chunks_exact(3) {
                    raster_triangle(rsx, mem, vram, &mut cache0, &mut cache1, tri[0], tri[1], tri[2]);
                }
            }
            CELL_GCM_PRIMITIVE_TRIANGLE_STRIP => {
                for i in 0..verts.len().saturating_sub(2) {
                    if i % 2 == 0 {
                        raster_triangle(
                            rsx, mem, vram, &mut cache0, &mut cache1, verts[i], verts[i + 1], verts[i + 2],
                        );
                    } else {
                        raster_triangle(
                            rsx, mem, vram, &mut cache0, &mut cache1, verts[i + 1], verts[i], verts[i + 2],
                        );
                    }
                }
            }
            CELL_GCM_PRIMITIVE_TRIANGLE_FAN => {
                if verts.len() >= 3 {
                    for i in 1..(verts.len() - 1) {
                        raster_triangle(
                            rsx, mem, vram, &mut cache0, &mut cache1, verts[0], verts[i], verts[i + 1],
                        );
                    }
                }
            }
            CELL_GCM_PRIMITIVE_QUADS => {
                for quad in verts.chunks_exact(4) {
                    raster_triangle(rsx, mem, vram, &mut cache0, &mut cache1, quad[0], quad[1], quad[2]);
                    raster_triangle(rsx, mem, vram, &mut cache0, &mut cache1, quad[0], quad[2], quad[3]);
                }
            }
            _ => {}
        }
    });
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

#[allow(clippy::too_many_arguments)]
fn raster_triangle(
    rsx: &RsxEngine,
    mem: &MemoryBus,
    vram: &[AtomicU8],
    cache0: &mut TexBlockCache,
    cache1: &mut TexBlockCache,
    v0: RsxVertex,
    v1: RsxVertex,
    v2: RsxVertex,
) {
    // Skip color rasterization completely when color writes are masked off (e.g. Z-prepass)
    if (rsx.color_mask & 0x0101_0101) == 0 {
        return;
    }
    // Reject NaN/Inf or behind-camera (w <= 0 -> inv_w <= 0) vertices immediately
    if !v0.pos[0].is_finite()
        || !v0.pos[1].is_finite()
        || !v1.pos[0].is_finite()
        || !v1.pos[1].is_finite()
        || !v2.pos[0].is_finite()
        || !v2.pos[1].is_finite()
        || v0.pos[3] <= 0.0
        || v1.pos[3] <= 0.0
        || v2.pos[3] <= 0.0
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
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    // Hoist per-draw invariants outside pixel loop
    let tex0 = &rsx.textures[0];
    let tex1 = &rsx.textures[1];
    let tex0_in_vram = tex0.location == 0 || rsx.io_base == 0;
    let is_lightmap_composite = !rsx.blend.enabled
        && tex0.enabled
        && tex0.width > 0
        && tex0.width * 2 == surf_w
        && tex0.height * 2 == surf_h
        && tex0.offset != rsx.surface_color_offset;
    let use_tex1_scene = is_lightmap_composite
        && tex1.enabled
        && tex1.width == surf_w
        && tex1.height == surf_h;
    let tex1_in_vram = tex1.location == 0 || rsx.io_base == 0;

    let s_rgb = rsx.blend.sfactor & 0xFFFF;
    let d_rgb = rsx.blend.dfactor & 0xFFFF;
    let eq_rgb = rsx.blend_equation & 0xFFFF;
    let is_std_alpha_blend = rsx.blend.enabled
        && s_rgb == NV40_BLEND_SRC_ALPHA
        && d_rgb == NV40_BLEND_ONE_MINUS_SRC_ALPHA
        && eq_rgb == 0x8006;

    let mask = rsx.color_mask;
    let write_a = (mask & 0x0100_0000) != 0;
    let write_r = (mask & 0x0001_0000) != 0;
    let write_g = (mask & 0x0000_0100) != 0;
    let write_b = (mask & 0x0000_0001) != 0;
    let full_mask = write_a && write_r && write_g && write_b;

    let iw0 = v0.pos[3];
    let iw1 = v1.pos[3];
    let iw2 = v2.pos[3];
    let use_persp = iw0 > 0.0
        && iw1 > 0.0
        && iw2 > 0.0
        && ((iw0 - iw1).abs() > 1e-4 || (iw0 - iw2).abs() > 1e-4);

    // Incremental edge steps along +X
    let dw0_dx = v2.pos[1] - v1.pos[1];
    let dw1_dx = v0.pos[1] - v2.pos[1];
    let dw2_dx = v1.pos[1] - v0.pos[1];
    let du_dx = (v0.uv[0] * dw0_dx + v1.uv[0] * dw1_dx + v2.uv[0] * dw2_dx) * inv_area;
    let dv_dx = (v0.uv[1] * dw0_dx + v1.uv[1] * dw1_dx + v2.uv[1] * dw2_dx) * inv_area;

    let uniform_white = v0.color == [1.0; 4] && v1.color == [1.0; 4] && v2.color == [1.0; 4];

    let vram_len = vram.len();
    let surf_off = rsx.surface_color_offset as usize;
    let pitch_usize = pitch as usize;
    let start_fx = (min_x as f32) + 0.5;

    let raster_row = |py: i32, c0: &mut TexBlockCache, c1: &mut TexBlockCache| {
        let fy = (py as f32) + 0.5;
        let mut w0 = edge(v1.pos[0], v1.pos[1], v2.pos[0], v2.pos[1], start_fx, fy);
        let mut w1 = edge(v2.pos[0], v2.pos[1], v0.pos[0], v0.pos[1], start_fx, fy);
        let mut w2 = edge(v0.pos[0], v0.pos[1], v1.pos[0], v1.pos[1], start_fx, fy);
        let mut cur_u = (v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2) * inv_area;
        let mut cur_v = (v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2) * inv_area;
        let row_base = surf_off.saturating_add((py as usize).saturating_mul(pitch_usize));
        let mut entered = false;

        for px in min_x..max_x {
            let inside = (w0 > 0.0 || (w0 == 0.0 && tl0))
                && (w1 > 0.0 || (w1 == 0.0 && tl1))
                && (w2 > 0.0 || (w2 == 0.0 && tl2));
            if !inside {
                if entered {
                    break;
                }
                w0 += dw0_dx;
                w1 += dw1_dx;
                w2 += dw2_dx;
                cur_u += du_dx;
                cur_v += dv_dx;
                continue;
            }
            entered = true;

            let (p0, p1, p2, u, v) = if use_persp {
                let b0 = w0 * inv_area;
                let b1 = w1 * inv_area;
                let b2 = w2 * inv_area;
                let k0 = b0 * iw0;
                let k1 = b1 * iw1;
                let k2 = b2 * iw2;
                let sum = k0 + k1 + k2;
                let (p0, p1, p2) = if sum > 1e-12 {
                    let inv_sum = 1.0 / sum;
                    (k0 * inv_sum, k1 * inv_sum, k2 * inv_sum)
                } else {
                    (b0, b1, b2)
                };
                (
                    p0,
                    p1,
                    p2,
                    v0.uv[0] * p0 + v1.uv[0] * p1 + v2.uv[0] * p2,
                    v0.uv[1] * p0 + v1.uv[1] * p1 + v2.uv[1] * p2,
                )
            } else if uniform_white {
                (0.0, 0.0, 0.0, cur_u, cur_v)
            } else {
                (w0 * inv_area, w1 * inv_area, w2 * inv_area, cur_u, cur_v)
            };
            w0 += dw0_dx;
            w1 += dw1_dx;
            w2 += dw2_dx;
            cur_u += du_dx;
            cur_v += dv_dx;

            let tc_u8 = if tex0_in_vram {
                crate::texture::sample_texture_vram_u8(tex0, vram, u, v, c0)
            } else {
                let tc = crate::texture::sample_texture(tex0, rsx.io_base, mem, u, v);
                [
                    (tc[0] * 255.0) as u8,
                    (tc[1] * 255.0) as u8,
                    (tc[2] * 255.0) as u8,
                    (tc[3] * 255.0) as u8,
                ]
            };

            let sa = if uniform_white {
                tc_u8[3]
            } else {
                let vc_a = (v0.color[3] * p0 + v1.color[3] * p1 + v2.color[3] * p2).clamp(0.0, 1.0);
                (vc_a * f32::from(tc_u8[3]) + 0.5) as u8
            };
            if !passes_alpha_test(sa, &rsx.alpha_test) {
                continue;
            }
            // Fast reject completely transparent pixels under standard alpha blending
            if is_std_alpha_blend && sa == 0 {
                continue;
            }

            let vram_off = row_base.saturating_add((px as usize) << 2);
            if vram_off + 4 > vram_len {
                continue;
            }

            let (mut sr, mut sg, mut sb) = if uniform_white {
                (tc_u8[0], tc_u8[1], tc_u8[2])
            } else {
                let vc_r = (v0.color[0] * p0 + v1.color[0] * p1 + v2.color[0] * p2).clamp(0.0, 1.0);
                let vc_g = (v0.color[1] * p0 + v1.color[1] * p1 + v2.color[1] * p2).clamp(0.0, 1.0);
                let vc_b = (v0.color[2] * p0 + v1.color[2] * p1 + v2.color[2] * p2).clamp(0.0, 1.0);
                (
                    (vc_r * f32::from(tc_u8[0]) + 0.5) as u8,
                    (vc_g * f32::from(tc_u8[1]) + 0.5) as u8,
                    (vc_b * f32::from(tc_u8[2]) + 0.5) as u8,
                )
            };
            let mut out_a = sa;

            if is_lightmap_composite {
                let scene = if use_tex1_scene {
                    if tex1_in_vram {
                        crate::texture::sample_texture_vram_u8(tex1, vram, u, v, c1)
                    } else {
                        let s = crate::texture::sample_texture(tex1, rsx.io_base, mem, u, v);
                        [
                            (s[0] * 255.0) as u8,
                            (s[1] * 255.0) as u8,
                            (s[2] * 255.0) as u8,
                            (s[3] * 255.0) as u8,
                        ]
                    }
                } else {
                    [
                        vram[vram_off + 1].load(Ordering::Relaxed),
                        vram[vram_off + 2].load(Ordering::Relaxed),
                        vram[vram_off + 3].load(Ordering::Relaxed),
                        vram[vram_off].load(Ordering::Relaxed),
                    ]
                };
                // Additive bloom: scene + bloom * 0.45 (~115/256)
                sr = (u16::from(scene[0]) + ((u16::from(sr) * 115) >> 8)).min(255) as u8;
                sg = (u16::from(scene[1]) + ((u16::from(sg) * 115) >> 8)).min(255) as u8;
                sb = (u16::from(scene[2]) + ((u16::from(sb) * 115) >> 8)).min(255) as u8;
                out_a = scene[3];
            } else if is_std_alpha_blend {
                if sa < 255 {
                    let dr = u16::from(vram[vram_off + 1].load(Ordering::Relaxed));
                    let dg = u16::from(vram[vram_off + 2].load(Ordering::Relaxed));
                    let db = u16::from(vram[vram_off + 3].load(Ordering::Relaxed));
                    let a = u16::from(sa);
                    let inv_a = 255 - a;
                    sr = ((u16::from(sr) * a + dr * inv_a + 127) / 255) as u8;
                    sg = ((u16::from(sg) * a + dg * inv_a + 127) / 255) as u8;
                    sb = ((u16::from(sb) * a + db * inv_a + 127) / 255) as u8;
                    if write_a {
                        let da = u16::from(vram[vram_off].load(Ordering::Relaxed));
                        out_a = ((a * a + da * inv_a + 127) / 255) as u8;
                    }
                }
            } else if rsx.blend.enabled {
                let da = vram[vram_off].load(Ordering::Relaxed);
                let dr = vram[vram_off + 1].load(Ordering::Relaxed);
                let dg = vram[vram_off + 2].load(Ordering::Relaxed);
                let db = vram[vram_off + 3].load(Ordering::Relaxed);
                let dst = [
                    f32::from(dr) / 255.0,
                    f32::from(dg) / 255.0,
                    f32::from(db) / 255.0,
                    f32::from(da) / 255.0,
                ];
                let orig_src = [
                    f32::from(sr) / 255.0,
                    f32::from(sg) / 255.0,
                    f32::from(sb) / 255.0,
                    f32::from(sa) / 255.0,
                ];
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
                let eq_a = if (rsx.blend_equation >> 16) != 0 {
                    rsx.blend_equation >> 16
                } else {
                    eq_rgb
                };
                let combine = |eq: u32, s: f32, d: f32| -> f32 {
                    match eq {
                        0x8007 => s.min(d),
                        0x8008 => s.max(d),
                        0x800A => (s - d).clamp(0.0, 1.0),
                        0x800B => (d - s).clamp(0.0, 1.0),
                        _ => (s + d).clamp(0.0, 1.0),
                    }
                };
                let mut res = [0.0f32; 4];
                for c in 0..3 {
                    let sf = blend_channel(s_rgb, orig_src, dst, c);
                    let df = blend_channel(d_rgb, orig_src, dst, c);
                    res[c] = combine(eq_rgb, orig_src[c] * sf, dst[c] * df);
                }
                let sf_a = blend_channel(s_a, orig_src, dst, 3);
                let df_a = blend_channel(d_a, orig_src, dst, 3);
                res[3] = combine(eq_a, orig_src[3] * sf_a, dst[3] * df_a);
                sr = (res[0] * 255.0 + 0.5) as u8;
                sg = (res[1] * 255.0 + 0.5) as u8;
                sb = (res[2] * 255.0 + 0.5) as u8;
                out_a = (res[3] * 255.0 + 0.5) as u8;
            }

            if full_mask {
                vram[vram_off].store(out_a, Ordering::Relaxed);
                vram[vram_off + 1].store(sr, Ordering::Relaxed);
                vram[vram_off + 2].store(sg, Ordering::Relaxed);
                vram[vram_off + 3].store(sb, Ordering::Relaxed);
            } else {
                if write_a {
                    vram[vram_off].store(out_a, Ordering::Relaxed);
                }
                if write_r {
                    vram[vram_off + 1].store(sr, Ordering::Relaxed);
                }
                if write_g {
                    vram[vram_off + 2].store(sg, Ordering::Relaxed);
                }
                if write_b {
                    vram[vram_off + 3].store(sb, Ordering::Relaxed);
                }
            }
        }
    };

    if (max_y - min_y) >= 48 && (max_x - min_x) >= 48 {
        (min_y..max_y).into_par_iter().for_each_init(
            || (TexBlockCache::default(), TexBlockCache::default()),
            |(c0, c1), py| raster_row(py, c0, c1),
        );
    } else {
        for py in min_y..max_y {
            raster_row(py, cache0, cache1);
        }
    }
}
