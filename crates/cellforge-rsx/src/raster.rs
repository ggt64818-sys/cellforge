//! RSX 2D/2.5D textured & vertex-colored triangle/quad rasterizer with alpha blending and scissor.

use cellforge_memory::MemoryBus;

use crate::{RsxEngine, RSX_VRAM_APERTURE_SIZE, RSX_VRAM_BASE};

pub const CELL_GCM_PRIMITIVE_TRIANGLES: u32 = 5;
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

#[derive(Debug, Clone, Copy, Default)]
pub struct RsxTextureUnit {
    pub enabled: bool,
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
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
    match mode {
        CELL_GCM_PRIMITIVE_TRIANGLES => {
            for tri in verts.chunks_exact(3) {
                raster_triangle(rsx, mem, tri[0], tri[1], tri[2]);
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

fn sample_tex0(tex: &RsxTextureUnit, mem: &MemoryBus, u: f32, v: f32) -> [f32; 4] {
    if !tex.enabled || tex.width == 0 || tex.height == 0 || tex.pitch < tex.width * 4 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let tx = ((u.clamp(0.0, 0.9999) * (tex.width as f32)) as u32).min(tex.width - 1);
    let ty = ((v.clamp(0.0, 0.9999) * (tex.height as f32)) as u32).min(tex.height - 1);
    let off = u64::from(tex.offset)
        .saturating_add(u64::from(ty).saturating_mul(u64::from(tex.pitch)))
        .saturating_add(u64::from(tx).saturating_mul(4));
    if off.saturating_add(4) > u64::from(RSX_VRAM_APERTURE_SIZE) {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let Ok(argb) = mem.read_u32(RSX_VRAM_BASE + (off as u32)) else {
        return [1.0, 1.0, 1.0, 1.0];
    };
    let [a, r, g, b] = argb.to_be_bytes();
    [
        f32::from(r) / 255.0,
        f32::from(g) / 255.0,
        f32::from(b) / 255.0,
        f32::from(a) / 255.0,
    ]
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

            let u = v0.uv[0] * b0 + v1.uv[0] * b1 + v2.uv[0] * b2;
            let v = v0.uv[1] * b0 + v1.uv[1] * b1 + v2.uv[1] * b2;
            let vc = [
                v0.color[0] * b0 + v1.color[0] * b1 + v2.color[0] * b2,
                v0.color[1] * b0 + v1.color[1] * b1 + v2.color[1] * b2,
                v0.color[2] * b0 + v1.color[2] * b1 + v2.color[2] * b2,
                v0.color[3] * b0 + v1.color[3] * b1 + v2.color[3] * b2,
            ];
            let tc = sample_tex0(&rsx.tex0, mem, u, v);
            let clamp01 = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
            let mut src = [
                clamp01(vc[0] * tc[0]),
                clamp01(vc[1] * tc[1]),
                clamp01(vc[2] * tc[2]),
                clamp01(vc[3] * tc[3]),
            ];

            let vram_off = u64::from(rsx.surface_color_offset)
                .saturating_add(u64::from(py as u32).saturating_mul(u64::from(pitch)))
                .saturating_add(u64::from(px as u32).saturating_mul(4));
            if vram_off.saturating_add(4) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                continue;
            }
            let addr = RSX_VRAM_BASE + (vram_off as u32);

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
                    for c in 0..3 {
                        let sf = blend_channel(s_rgb, orig_src, dst, c);
                        let df = blend_channel(d_rgb, orig_src, dst, c);
                        src[c] = clamp01(orig_src[c] * sf + dst[c] * df);
                    }
                    let sf_a = blend_channel(s_a, orig_src, dst, 3);
                    let df_a = blend_channel(d_a, orig_src, dst, 3);
                    src[3] = clamp01(orig_src[3] * sf_a + dst[3] * df_a);
                }
            }

            let out_argb = u32::from_be_bytes([
                (src[3] * 255.0).round() as u8,
                (src[0] * 255.0).round() as u8,
                (src[1] * 255.0).round() as u8,
                (src[2] * 255.0).round() as u8,
            ]);
            let _ = mem.write_u32(addr, out_argb);
        }
    }
}
