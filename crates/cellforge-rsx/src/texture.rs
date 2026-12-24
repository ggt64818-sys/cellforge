//! PS3 RSX texture format decoders (A8R8G8B8, R5G6B5, A1R5G5B5, B8, DXT1, DXT3, DXT5)
//! with both Linear (`LN` bit 0x20) and Morton-Swizzled layout support.

use std::sync::atomic::{AtomicU8, Ordering};

use cellforge_memory::MemoryBus;

use crate::raster::RsxTextureUnit;
use crate::{RSX_VRAM_APERTURE_SIZE, RSX_VRAM_BASE};

pub const CELL_GCM_TEXTURE_B8: u8 = 0x81;
pub const CELL_GCM_TEXTURE_A1R5G5B5: u8 = 0x82;
pub const CELL_GCM_TEXTURE_A4R4G4B4: u8 = 0x83;
pub const CELL_GCM_TEXTURE_R5G6B5: u8 = 0x84;
pub const CELL_GCM_TEXTURE_A8R8G8B8: u8 = 0x85;
pub const CELL_GCM_TEXTURE_COMPRESSED_DXT1: u8 = 0x86;
pub const CELL_GCM_TEXTURE_COMPRESSED_DXT23: u8 = 0x87;
pub const CELL_GCM_TEXTURE_COMPRESSED_DXT45: u8 = 0x88;
pub const CELL_GCM_TEXTURE_LN: u8 = 0x20;

#[inline]
fn rgb565_to_rgb8(c: u16) -> [u8; 3] {
    let r = (((c >> 11) & 0x1F) as u32 * 255 / 31) as u8;
    let g = (((c >> 5) & 0x3F) as u32 * 255 / 63) as u8;
    let b = ((c & 0x1F) as u32 * 255 / 31) as u8;
    [r, g, b]
}

#[inline(always)]
fn part1by1(mut n: u32) -> u32 {
    n &= 0x0000_FFFF;
    n = (n ^ (n << 8)) & 0x00FF_00FF;
    n = (n ^ (n << 4)) & 0x0F0F_0F0F;
    n = (n ^ (n << 2)) & 0x3333_3333;
    n = (n ^ (n << 1)) & 0x5555_5555;
    n
}

/// Computes the Morton (Z-order) swizzled texel index for a 2D texture of size `w x h`.
#[inline]
fn morton_index(x: u32, y: u32, w: u32, h: u32) -> u32 {
    let log_w = w.next_power_of_two().trailing_zeros().min(16);
    let log_h = h.next_power_of_two().trailing_zeros().min(16);
    let common = log_w.min(log_h);
    let mask = if common >= 32 { u32::MAX } else { (1u32 << common) - 1 };
    let mut idx = part1by1(x & mask) | (part1by1(y & mask) << 1);
    if log_w > common {
        let rem_mask = (1u32 << (log_w - common)) - 1;
        idx |= ((x >> common) & rem_mask) << (2 * common);
    } else if log_h > common {
        let rem_mask = (1u32 << (log_h - common)) - 1;
        idx |= ((y >> common) & rem_mask) << (2 * common);
    }
    idx
}

/// Decodes a single texel `(lx, ly)` in `0..4` from an 8-byte DXT1 block into `[R, G, B, A]`.
pub fn decode_dxt1_texel(block: &[u8; 8], lx: usize, ly: usize) -> [u8; 4] {
    let c0_raw = u16::from_le_bytes([block[0], block[1]]);
    let c1_raw = u16::from_le_bytes([block[2], block[3]]);
    let c0 = rgb565_to_rgb8(c0_raw);
    let c1 = rgb565_to_rgb8(c1_raw);
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let code = (bits >> ((ly * 4 + lx) * 2)) & 0x3;

    match (c0_raw > c1_raw, code) {
        (_, 0) => [c0[0], c0[1], c0[2], 255],
        (_, 1) => [c1[0], c1[1], c1[2], 255],
        (true, 2) => [
            ((2 * u16::from(c0[0]) + u16::from(c1[0])) / 3) as u8,
            ((2 * u16::from(c0[1]) + u16::from(c1[1])) / 3) as u8,
            ((2 * u16::from(c0[2]) + u16::from(c1[2])) / 3) as u8,
            255,
        ],
        (true, 3) => [
            ((u16::from(c0[0]) + 2 * u16::from(c1[0])) / 3) as u8,
            ((u16::from(c0[1]) + 2 * u16::from(c1[1])) / 3) as u8,
            ((u16::from(c0[2]) + 2 * u16::from(c1[2])) / 3) as u8,
            255,
        ],
        (false, 2) => [
            ((u16::from(c0[0]) + u16::from(c1[0])) / 2) as u8,
            ((u16::from(c0[1]) + u16::from(c1[1])) / 2) as u8,
            ((u16::from(c0[2]) + u16::from(c1[2])) / 2) as u8,
            255,
        ],
        (false, 3) => [0, 0, 0, 0],
        _ => unreachable!(),
    }
}

/// Decodes a single texel `(lx, ly)` in `0..4` from an 8-byte DXT3/DXT5 color block
/// (always 4-color interpolation mode; alpha is stored separately).
fn decode_dxt_color_4(block: &[u8; 8], lx: usize, ly: usize) -> [u8; 3] {
    let c0_raw = u16::from_le_bytes([block[0], block[1]]);
    let c1_raw = u16::from_le_bytes([block[2], block[3]]);
    let c0 = rgb565_to_rgb8(c0_raw);
    let c1 = rgb565_to_rgb8(c1_raw);
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let code = (bits >> ((ly * 4 + lx) * 2)) & 0x3;

    match code {
        0 => c0,
        1 => c1,
        2 => [
            ((2 * u16::from(c0[0]) + u16::from(c1[0])) / 3) as u8,
            ((2 * u16::from(c0[1]) + u16::from(c1[1])) / 3) as u8,
            ((2 * u16::from(c0[2]) + u16::from(c1[2])) / 3) as u8,
        ],
        _ => [
            ((u16::from(c0[0]) + 2 * u16::from(c1[0])) / 3) as u8,
            ((u16::from(c0[1]) + 2 * u16::from(c1[1])) / 3) as u8,
            ((u16::from(c0[2]) + 2 * u16::from(c1[2])) / 3) as u8,
        ],
    }
}

/// Decodes a single texel `(lx, ly)` in `0..4` from a 16-byte DXT3 block into `[R, G, B, A]`.
pub fn decode_dxt3_texel(block: &[u8; 16], lx: usize, ly: usize) -> [u8; 4] {
    let idx = ly * 4 + lx;
    let byte = block[idx / 2];
    let nibble = if (idx & 1) == 0 { byte & 0xF } else { byte >> 4 };
    let alpha = (nibble << 4) | nibble;
    let color_block: &[u8; 8] = block[8..16].try_into().unwrap();
    let rgb = decode_dxt_color_4(color_block, lx, ly);
    [rgb[0], rgb[1], rgb[2], alpha]
}

/// Decodes a single texel `(lx, ly)` in `0..4` from a 16-byte DXT5 block into `[R, G, B, A]`.
pub fn decode_dxt5_texel(block: &[u8; 16], lx: usize, ly: usize) -> [u8; 4] {
    let a0 = u16::from(block[0]);
    let a1 = u16::from(block[1]);
    let mut a_bits: u64 = 0;
    for i in 0..6 {
        a_bits |= u64::from(block[2 + i]) << (i * 8);
    }
    let a_code = ((a_bits >> ((ly * 4 + lx) * 3)) & 0x7) as u16;
    let alpha = match (a0 > a1, a_code) {
        (_, 0) => a0 as u8,
        (_, 1) => a1 as u8,
        (true, c) => (((8 - c) * a0 + (c - 1) * a1) / 7) as u8,
        (false, 6) => 0,
        (false, 7) => 255,
        (false, c) => (((6 - c) * a0 + (c - 1) * a1) / 5) as u8,
    };

    let color_block: &[u8; 8] = block[8..16].try_into().unwrap();
    let rgb = decode_dxt_color_4(color_block, lx, ly);
    [rgb[0], rgb[1], rgb[2], alpha]
}

/// Applies PS3 RSX `NV4097_SET_TEXTURE_CONTROL1` (`0x1A10`) ARGB channel remap.
/// Input/output order here is `[R, G, B, A]`.
/// PS3 remap bit layout:
/// - bits 0..1 = from_a, 2..3 = from_r, 4..5 = from_g, 6..7 = from_b (0=A, 1=R, 2=G, 3=B)
/// - bits 8..9 = out_a, 10..11 = out_r, 12..13 = out_g, 14..15 = out_b (0=ZERO, 1=ONE, 2=REMAP)
#[inline]
pub fn apply_texture_remap(rgba: [u8; 4], remap: u32) -> [u8; 4] {
    if (remap & 0xFFFF) == 0xAAE4 {
        return rgba;
    }
    // Map PS3 channel index (0=A, 1=R, 2=G, 3=B) to our [R, G, B, A]
    let argb = [rgba[3], rgba[0], rgba[1], rgba[2]];
    let select = |from_shift: u32, out_shift: u32| -> u8 {
        match (remap >> out_shift) & 3 {
            0 => 0,
            1 => 255,
            _ => argb[((remap >> from_shift) & 3) as usize],
        }
    };
    let a = select(0, 8);
    let r = select(2, 10);
    let g = select(4, 12);
    let b = select(6, 14);
    [r, g, b, a]
}

#[inline(always)]
fn wrap_uv(coord: f32, wrap: u8) -> f32 {
    if coord >= 0.0 && coord < 1.0 {
        return coord;
    }
    if !coord.is_finite() {
        return 0.0;
    }
    match wrap {
        // 3 = CLAMP_TO_EDGE, 4 = BORDER, 5 = CLAMP
        3 | 4 | 5 => coord.clamp(0.0, 0.999_999),
        // 2 = MIRROR
        2 => {
            let t = coord - (coord * 0.5).floor() * 2.0;
            if t > 1.0 { 2.0 - t } else { t }.clamp(0.0, 0.999_999)
        }
        // 1 = WRAP (default): fast fractional part without fmodf
        _ => {
            let f = coord - coord.floor();
            if f >= 1.0 { 0.0 } else { f }
        }
    }
}

/// Single-block decoded DXT palette cache for fast scanline sampling.
#[derive(Clone, Copy)]
pub struct TexBlockCache {
    pub last_off: u32,
    pub is_dxt1: bool,
    pub dxt1_transparent: bool,
    pub palette: [[u8; 3]; 4],
    pub color_bits: u32,
    pub alpha_bytes: [u8; 8],
    pub dxt5_alpha_lut: [u8; 8],
    pub dxt5_alpha_bits: u64,
}

impl Default for TexBlockCache {
    fn default() -> Self {
        Self {
            last_off: u32::MAX,
            is_dxt1: false,
            dxt1_transparent: false,
            palette: [[0; 3]; 4],
            color_bits: 0,
            alpha_bytes: [0; 8],
            dxt5_alpha_lut: [255; 8],
            dxt5_alpha_bits: 0,
        }
    }
}

impl TexBlockCache {
    #[inline]
    fn load_dxt5_alpha(&mut self) {
        let a0 = u16::from(self.alpha_bytes[0]);
        let a1 = u16::from(self.alpha_bytes[1]);
        self.dxt5_alpha_lut[0] = a0 as u8;
        self.dxt5_alpha_lut[1] = a1 as u8;
        if a0 > a1 {
            for c in 2..8u16 {
                self.dxt5_alpha_lut[c as usize] = (((8 - c) * a0 + (c - 1) * a1) / 7) as u8;
            }
        } else {
            for c in 2..6u16 {
                self.dxt5_alpha_lut[c as usize] = (((6 - c) * a0 + (c - 1) * a1) / 5) as u8;
            }
            self.dxt5_alpha_lut[6] = 0;
            self.dxt5_alpha_lut[7] = 255;
        }
        let mut bits: u64 = 0;
        for i in 0..6 {
            bits |= u64::from(self.alpha_bytes[2 + i]) << (i * 8);
        }
        self.dxt5_alpha_bits = bits;
    }
    #[inline]
    fn load_color_block(&mut self, blk: &[u8; 8], is_dxt1: bool) {
        let c0_raw = u16::from_le_bytes([blk[0], blk[1]]);
        let c1_raw = u16::from_le_bytes([blk[2], blk[3]]);
        let c0 = rgb565_to_rgb8(c0_raw);
        let c1 = rgb565_to_rgb8(c1_raw);
        self.is_dxt1 = is_dxt1;
        self.dxt1_transparent = is_dxt1 && c0_raw <= c1_raw;
        self.palette[0] = c0;
        self.palette[1] = c1;
        if self.dxt1_transparent {
            self.palette[2] = [
                ((u16::from(c0[0]) + u16::from(c1[0])) >> 1) as u8,
                ((u16::from(c0[1]) + u16::from(c1[1])) >> 1) as u8,
                ((u16::from(c0[2]) + u16::from(c1[2])) >> 1) as u8,
            ];
            self.palette[3] = [0, 0, 0];
        } else {
            self.palette[2] = [
                ((2 * u16::from(c0[0]) + u16::from(c1[0])) / 3) as u8,
                ((2 * u16::from(c0[1]) + u16::from(c1[1])) / 3) as u8,
                ((2 * u16::from(c0[2]) + u16::from(c1[2])) / 3) as u8,
            ];
            self.palette[3] = [
                ((u16::from(c0[0]) + 2 * u16::from(c1[0])) / 3) as u8,
                ((u16::from(c0[1]) + 2 * u16::from(c1[1])) / 3) as u8,
                ((u16::from(c0[2]) + 2 * u16::from(c1[2])) / 3) as u8,
            ];
        }
        self.color_bits = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
    }

    #[inline]
    fn sample_color(&self, lx: usize, ly: usize) -> [u8; 4] {
        let code = ((self.color_bits >> ((ly * 4 + lx) * 2)) & 0x3) as usize;
        if self.dxt1_transparent && code == 3 {
            return [0, 0, 0, 0];
        }
        let rgb = self.palette[code];
        [rgb[0], rgb[1], rgb[2], 255]
    }
}

/// Fast zero-lock VRAM texture sampler returning `[R, G, B, A]` bytes.
/// Uses `cache` to avoid re-reading the same 4x4 DXT block across adjacent scanline pixels.
#[inline]
pub fn sample_texture_vram_u8(
    tex: &RsxTextureUnit,
    vram: &[AtomicU8],
    u: f32,
    v: f32,
    cache: &mut TexBlockCache,
) -> [u8; 4] {
    if !tex.enabled || tex.width == 0 || tex.height == 0 {
        return [255, 255, 255, 255];
    }
    let u_c = wrap_uv(u, tex.wrap_s);
    let v_c = wrap_uv(v, tex.wrap_t);
    let tx = ((u_c * (tex.width as f32)) as u32).min(tex.width - 1);
    let ty = ((v_c * (tex.height as f32)) as u32).min(tex.height - 1);

    let is_linear = (tex.format & CELL_GCM_TEXTURE_LN) != 0;
    let base_fmt = tex.format & 0x9F;
    let vram_len = vram.len();

    let rgba = match base_fmt {
        CELL_GCM_TEXTURE_COMPRESSED_DXT1 => {
            let bx = tx >> 2;
            let by = ty >> 2;
            let row_blocks = tex.width.div_ceil(4);
            let pitch = if is_linear && tex.pitch >= row_blocks * 8 {
                tex.pitch
            } else {
                row_blocks * 8
            };
            let off = (tex.offset as usize)
                .saturating_add((by as usize).saturating_mul(pitch as usize))
                .saturating_add((bx as usize) << 3);
            if off + 8 > vram_len {
                return [255, 255, 255, 255];
            }
            if cache.last_off != off as u32 {
                let mut blk8 = [0u8; 8];
                for i in 0..8 {
                    blk8[i] = vram[off + i].load(Ordering::Relaxed);
                }
                cache.load_color_block(&blk8, true);
                cache.last_off = off as u32;
            }
            cache.sample_color((tx & 3) as usize, (ty & 3) as usize)
        }
        CELL_GCM_TEXTURE_COMPRESSED_DXT23 | CELL_GCM_TEXTURE_COMPRESSED_DXT45 => {
            let bx = tx >> 2;
            let by = ty >> 2;
            let row_blocks = tex.width.div_ceil(4);
            let pitch = if is_linear && tex.pitch >= row_blocks * 16 {
                tex.pitch
            } else {
                row_blocks * 16
            };
            let off = (tex.offset as usize)
                .saturating_add((by as usize).saturating_mul(pitch as usize))
                .saturating_add((bx as usize) << 4);
            if off + 16 > vram_len {
                return [255, 255, 255, 255];
            }
            if cache.last_off != off as u32 {
                for i in 0..8 {
                    cache.alpha_bytes[i] = vram[off + i].load(Ordering::Relaxed);
                }
                if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT45 {
                    cache.load_dxt5_alpha();
                }
                let mut blk8 = [0u8; 8];
                for i in 0..8 {
                    blk8[i] = vram[off + 8 + i].load(Ordering::Relaxed);
                }
                cache.load_color_block(&blk8, false);
                cache.last_off = off as u32;
            }
            let lx = (tx & 3) as usize;
            let ly = (ty & 3) as usize;
            let idx = ly * 4 + lx;
            let alpha = if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT23 {
                let byte = cache.alpha_bytes[idx >> 1];
                let nibble = if (idx & 1) == 0 { byte & 0xF } else { byte >> 4 };
                (nibble << 4) | nibble
            } else {
                let a_code = ((cache.dxt5_alpha_bits >> (idx * 3)) & 0x7) as usize;
                cache.dxt5_alpha_lut[a_code]
            };
            let mut rgba = cache.sample_color(lx, ly);
            rgba[3] = alpha;
            rgba
        }
        CELL_GCM_TEXTURE_B8 => {
            let off = if is_linear {
                let pitch = tex.pitch.max(tex.width) as usize;
                (tex.offset as usize) + (ty as usize) * pitch + (tx as usize)
            } else {
                (tex.offset as usize) + morton_index(tx, ty, tex.width, tex.height) as usize
            };
            if off >= vram_len {
                return [255, 255, 255, 255];
            }
            let v = vram[off].load(Ordering::Relaxed);
            [v, v, v, v]
        }
        CELL_GCM_TEXTURE_R5G6B5 | CELL_GCM_TEXTURE_A1R5G5B5 | CELL_GCM_TEXTURE_A4R4G4B4 => {
            let off = if is_linear {
                let pitch = tex.pitch.max(tex.width.saturating_mul(2)) as usize;
                (tex.offset as usize) + (ty as usize) * pitch + (tx as usize) * 2
            } else {
                (tex.offset as usize) + (morton_index(tx, ty, tex.width, tex.height) as usize) * 2
            };
            if off + 2 > vram_len {
                return [255, 255, 255, 255];
            }
            let px = u16::from_be_bytes([
                vram[off].load(Ordering::Relaxed),
                vram[off + 1].load(Ordering::Relaxed),
            ]);
            match base_fmt {
                CELL_GCM_TEXTURE_R5G6B5 => {
                    let rgb = rgb565_to_rgb8(px);
                    [rgb[0], rgb[1], rgb[2], 255]
                }
                CELL_GCM_TEXTURE_A1R5G5B5 => {
                    let a = if (px & 0x8000) != 0 { 255 } else { 0 };
                    let r = (((px >> 10) & 0x1F) as u32 * 255 / 31) as u8;
                    let g = (((px >> 5) & 0x1F) as u32 * 255 / 31) as u8;
                    let b = ((px & 0x1F) as u32 * 255 / 31) as u8;
                    [r, g, b, a]
                }
                _ => {
                    let a = (((px >> 12) & 0xF) * 17) as u8;
                    let r = (((px >> 8) & 0xF) * 17) as u8;
                    let g = (((px >> 4) & 0xF) * 17) as u8;
                    let b = ((px & 0xF) * 17) as u8;
                    [r, g, b, a]
                }
            }
        }
        _ => {
            let off = if is_linear {
                let pitch = tex.pitch.max(tex.width.saturating_mul(4)) as usize;
                (tex.offset as usize) + (ty as usize) * pitch + ((tx as usize) << 2)
            } else {
                (tex.offset as usize) + ((morton_index(tx, ty, tex.width, tex.height) as usize) << 2)
            };
            if off + 4 > vram_len {
                return [255, 255, 255, 255];
            }
            let a = vram[off].load(Ordering::Relaxed);
            let r = vram[off + 1].load(Ordering::Relaxed);
            let g = vram[off + 2].load(Ordering::Relaxed);
            let b = vram[off + 3].load(Ordering::Relaxed);
            [r, g, b, a]
        }
    };
    apply_texture_remap(rgba, tex.remap)
}

/// Decodes an entire RSX texture into tightly-packed `RGBA8` bytes (width * height * 4)
/// for one-time upload into a Vulkan `vk::Image` on the host GPU.
pub fn decode_texture_rgba8(tex: &RsxTextureUnit, io_base: u32, mem: &MemoryBus) -> Option<Vec<u8>> {
    if !tex.enabled || tex.width == 0 || tex.height == 0 || tex.width > 4096 || tex.height > 4096 {
        return None;
    }
    let w = tex.width;
    let h = tex.height;
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let is_linear = (tex.format & CELL_GCM_TEXTURE_LN) != 0;
    let base_fmt = tex.format & 0x9F;

    if tex.location == 0 || io_base == 0 {
        let _ = mem.with_mapped_atomic(RSX_VRAM_BASE, crate::RSX_VRAM_INITIAL_SIZE, |vram| {
            use rayon::prelude::*;
            let vram_len = vram.len();
            let identity_remap = (tex.remap & 0xFFFF) == 0xAAE4;
            // Fast 4-row block-wise DXT1/DXT3/DXT5 decode: decodes each 4x4 block ONCE (4x faster!)
            if (w & 3) == 0
                && (h & 3) == 0
                && matches!(
                    base_fmt,
                    CELL_GCM_TEXTURE_COMPRESSED_DXT1
                        | CELL_GCM_TEXTURE_COMPRESSED_DXT23
                        | CELL_GCM_TEXTURE_COMPRESSED_DXT45
                )
            {
                let blocks_x = (w >> 2) as usize;
                let row_stride = (w as usize) * 4;
                let block_bytes: usize = if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT1 { 8 } else { 16 };
                let row_blocks_bytes = blocks_x * block_bytes;
                let pitch = if is_linear && (tex.pitch as usize) >= row_blocks_bytes {
                    tex.pitch as usize
                } else {
                    row_blocks_bytes
                };
                out.par_chunks_exact_mut(row_stride * 4)
                    .enumerate()
                    .for_each(|(by, band)| {
                        let row_off = (tex.offset as usize).saturating_add(by.saturating_mul(pitch));
                        let mut cache = TexBlockCache::default();
                        for bx in 0..blocks_x {
                            let off = row_off.saturating_add(bx * block_bytes);
                            if off + block_bytes > vram_len {
                                continue;
                            }
                            if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT1 {
                                let mut blk8 = [0u8; 8];
                                for i in 0..8 {
                                    blk8[i] = vram[off + i].load(Ordering::Relaxed);
                                }
                                cache.load_color_block(&blk8, true);
                                for ly in 0..4 {
                                    let dst_row = ly * row_stride + bx * 16;
                                    for lx in 0..4 {
                                        let c = cache.sample_color(lx, ly);
                                        let mapped = if identity_remap { c } else { apply_texture_remap(c, tex.remap) };
                                        band[dst_row + lx * 4..dst_row + lx * 4 + 4].copy_from_slice(&mapped);
                                    }
                                }
                            } else {
                                for i in 0..8 {
                                    cache.alpha_bytes[i] = vram[off + i].load(Ordering::Relaxed);
                                }
                                if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT45 {
                                    cache.load_dxt5_alpha();
                                }
                                let mut blk8 = [0u8; 8];
                                for i in 0..8 {
                                    blk8[i] = vram[off + 8 + i].load(Ordering::Relaxed);
                                }
                                cache.load_color_block(&blk8, false);
                                for ly in 0..4 {
                                    let dst_row = ly * row_stride + bx * 16;
                                    for lx in 0..4 {
                                        let idx = ly * 4 + lx;
                                        let alpha = if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT23 {
                                            let byte = cache.alpha_bytes[idx >> 1];
                                            let nibble = if (idx & 1) == 0 { byte & 0xF } else { byte >> 4 };
                                            (nibble << 4) | nibble
                                        } else {
                                            let a_code = ((cache.dxt5_alpha_bits >> (idx * 3)) & 0x7) as usize;
                                            cache.dxt5_alpha_lut[a_code]
                                        };
                                        let mut c = cache.sample_color(lx, ly);
                                        c[3] = alpha;
                                        let mapped = if identity_remap { c } else { apply_texture_remap(c, tex.remap) };
                                        band[dst_row + lx * 4..dst_row + lx * 4 + 4].copy_from_slice(&mapped);
                                    }
                                }
                            }
                        }
                    });
                return;
            }
            let log_w = w.next_power_of_two().trailing_zeros().min(16);
            let log_h = h.next_power_of_two().trailing_zeros().min(16);
            let common = log_w.min(log_h);
            let common_mask = if common >= 32 { u32::MAX } else { (1u32 << common) - 1 };
            let x_rem_mask = if log_w > common { (1u32 << (log_w - common)) - 1 } else { 0 };
            let y_rem_mask = if log_h > common { (1u32 << (log_h - common)) - 1 } else { 0 };
            let morton_fast = |tx: u32, y_part: u32, y_high: u32| -> u32 {
                let mut idx = part1by1(tx & common_mask) | y_part;
                if log_w > common {
                    idx |= ((tx >> common) & x_rem_mask) << (2 * common);
                } else {
                    idx |= y_high;
                }
                idx
            };
            out.par_chunks_exact_mut((w as usize) * 4)
                .enumerate()
                .for_each(|(ty_usize, row)| {
                    let ty = ty_usize as u32;
                    let y_part = part1by1(ty & common_mask) << 1;
                    let y_high = if log_h > common {
                        ((ty >> common) & y_rem_mask) << (2 * common)
                    } else {
                        0
                    };
                    // Fast path for linear A8R8G8B8 with identity remap
                    if is_linear && base_fmt == CELL_GCM_TEXTURE_A8R8G8B8 && identity_remap {
                        let pitch = tex.pitch.max(w.saturating_mul(4)) as usize;
                        let row_off = (tex.offset as usize) + (ty as usize) * pitch;
                        if row_off + (w as usize) * 4 <= vram_len {
                            for tx in 0..(w as usize) {
                                let o = row_off + tx * 4;
                                let d = tx * 4;
                                row[d] = vram[o + 1].load(Ordering::Relaxed);
                                row[d + 1] = vram[o + 2].load(Ordering::Relaxed);
                                row[d + 2] = vram[o + 3].load(Ordering::Relaxed);
                                row[d + 3] = vram[o].load(Ordering::Relaxed);
                            }
                            return;
                        }
                    }
                    let mut cache = TexBlockCache::default();
                    for tx in 0..w {
                        let rgba = match base_fmt {
                            CELL_GCM_TEXTURE_COMPRESSED_DXT1 => {
                                let bx = tx >> 2;
                                let by = ty >> 2;
                                let row_blocks = w.div_ceil(4);
                                let pitch = if is_linear && tex.pitch >= row_blocks * 8 {
                                    tex.pitch
                                } else {
                                    row_blocks * 8
                                };
                                let off = (tex.offset as usize)
                                    .saturating_add((by as usize).saturating_mul(pitch as usize))
                                    .saturating_add((bx as usize) << 3);
                                if off + 8 <= vram_len {
                                    if cache.last_off != off as u32 {
                                        let mut blk8 = [0u8; 8];
                                        for i in 0..8 {
                                            blk8[i] = vram[off + i].load(Ordering::Relaxed);
                                        }
                                        cache.load_color_block(&blk8, true);
                                        cache.last_off = off as u32;
                                    }
                                    cache.sample_color((tx & 3) as usize, (ty & 3) as usize)
                                } else {
                                    [255, 255, 255, 255]
                                }
                            }
                            CELL_GCM_TEXTURE_COMPRESSED_DXT23 | CELL_GCM_TEXTURE_COMPRESSED_DXT45 => {
                                let bx = tx >> 2;
                                let by = ty >> 2;
                                let row_blocks = w.div_ceil(4);
                                let pitch = if is_linear && tex.pitch >= row_blocks * 16 {
                                    tex.pitch
                                } else {
                                    row_blocks * 16
                                };
                                let off = (tex.offset as usize)
                                    .saturating_add((by as usize).saturating_mul(pitch as usize))
                                    .saturating_add((bx as usize) << 4);
                                if off + 16 <= vram_len {
                                    if cache.last_off != off as u32 {
                                        for i in 0..8 {
                                            cache.alpha_bytes[i] = vram[off + i].load(Ordering::Relaxed);
                                        }
                                        if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT45 {
                                            cache.load_dxt5_alpha();
                                        }
                                        let mut blk8 = [0u8; 8];
                                        for i in 0..8 {
                                            blk8[i] = vram[off + 8 + i].load(Ordering::Relaxed);
                                        }
                                        cache.load_color_block(&blk8, false);
                                        cache.last_off = off as u32;
                                    }
                                    let lx = (tx & 3) as usize;
                                    let ly = (ty & 3) as usize;
                                    let idx = ly * 4 + lx;
                                    let alpha = if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT23 {
                                        let byte = cache.alpha_bytes[idx >> 1];
                                        let nibble = if (idx & 1) == 0 { byte & 0xF } else { byte >> 4 };
                                        (nibble << 4) | nibble
                                    } else {
                                        let a_code = ((cache.dxt5_alpha_bits >> (idx * 3)) & 0x7) as usize;
                                        cache.dxt5_alpha_lut[a_code]
                                    };
                                    let mut c = cache.sample_color(lx, ly);
                                    c[3] = alpha;
                                    c
                                } else {
                                    [255, 255, 255, 255]
                                }
                            }
                            CELL_GCM_TEXTURE_B8 => {
                                let off = if is_linear {
                                    let pitch = tex.pitch.max(w) as usize;
                                    (tex.offset as usize) + (ty as usize) * pitch + (tx as usize)
                                } else {
                                    (tex.offset as usize) + morton_fast(tx, y_part, y_high) as usize
                                };
                                if off < vram_len {
                                    let v = vram[off].load(Ordering::Relaxed);
                                    [v, v, v, v]
                                } else {
                                    [255, 255, 255, 255]
                                }
                            }
                            CELL_GCM_TEXTURE_R5G6B5 | CELL_GCM_TEXTURE_A1R5G5B5 | CELL_GCM_TEXTURE_A4R4G4B4 => {
                                let off = if is_linear {
                                    let pitch = tex.pitch.max(w.saturating_mul(2)) as usize;
                                    (tex.offset as usize) + (ty as usize) * pitch + (tx as usize) * 2
                                } else {
                                    (tex.offset as usize) + (morton_fast(tx, y_part, y_high) as usize) * 2
                                };
                                if off + 2 <= vram_len {
                                    let px = u16::from_be_bytes([
                                        vram[off].load(Ordering::Relaxed),
                                        vram[off + 1].load(Ordering::Relaxed),
                                    ]);
                                    match base_fmt {
                                        CELL_GCM_TEXTURE_R5G6B5 => {
                                            let rgb = rgb565_to_rgb8(px);
                                            [rgb[0], rgb[1], rgb[2], 255]
                                        }
                                        CELL_GCM_TEXTURE_A1R5G5B5 => {
                                            let a = if (px & 0x8000) != 0 { 255 } else { 0 };
                                            let r = (((px >> 10) & 0x1F) as u32 * 255 / 31) as u8;
                                            let g = (((px >> 5) & 0x1F) as u32 * 255 / 31) as u8;
                                            let b = ((px & 0x1F) as u32 * 255 / 31) as u8;
                                            [r, g, b, a]
                                        }
                                        _ => {
                                            let a = (((px >> 12) & 0xF) * 17) as u8;
                                            let r = (((px >> 8) & 0xF) * 17) as u8;
                                            let g = (((px >> 4) & 0xF) * 17) as u8;
                                            let b = ((px & 0xF) * 17) as u8;
                                            [r, g, b, a]
                                        }
                                    }
                                } else {
                                    [255, 255, 255, 255]
                                }
                            }
                            _ => {
                                let off = if is_linear {
                                    let pitch = tex.pitch.max(w.saturating_mul(4)) as usize;
                                    (tex.offset as usize) + (ty as usize) * pitch + ((tx as usize) << 2)
                                } else {
                                    (tex.offset as usize) + ((morton_fast(tx, y_part, y_high) as usize) << 2)
                                };
                                if off + 4 <= vram_len {
                                    [
                                        vram[off + 1].load(Ordering::Relaxed),
                                        vram[off + 2].load(Ordering::Relaxed),
                                        vram[off + 3].load(Ordering::Relaxed),
                                        vram[off].load(Ordering::Relaxed),
                                    ]
                                } else {
                                    [255, 255, 255, 255]
                                }
                            }
                        };
                        let mapped = if identity_remap {
                            rgba
                        } else {
                            apply_texture_remap(rgba, tex.remap)
                        };
                        let d = (tx as usize) * 4;
                        row[d..d + 4].copy_from_slice(&mapped);
                    }
                });
        });
    } else {
        // Fast parallel Main RAM (`location == 1`) path for linear B8 (e.g. LBP3 1024x2048 font atlas)
        // and linear A8R8G8B8: single bulk `mem.read_bytes` + rayon (~0.4 ms vs 45 ms per-pixel!).
        let base_addr = if tex.offset >= 0x1000_0000 {
            tex.offset
        } else {
            io_base.wrapping_add(tex.offset)
        };
        let identity_remap = (tex.remap & 0xFFFF) == 0xAAE4;
        if is_linear && base_fmt == CELL_GCM_TEXTURE_B8 {
            let pitch = (tex.pitch as usize).max(w as usize);
            if let Some(total) = pitch.checked_mul(h as usize) {
                let mut src = vec![0u8; total];
                if mem.read_bytes(base_addr, &mut src).is_ok() {
                    use rayon::prelude::*;
                    let remap = tex.remap;
                    out.par_chunks_exact_mut((w as usize) * 4)
                        .enumerate()
                        .for_each(|(ty, row)| {
                            let row_off = ty * pitch;
                            for tx in 0..(w as usize) {
                                let v = src[row_off + tx];
                                let rgba = [v, v, v, v];
                                let mapped = if identity_remap {
                                    rgba
                                } else {
                                    apply_texture_remap(rgba, remap)
                                };
                                let d = tx * 4;
                                row[d..d + 4].copy_from_slice(&mapped);
                            }
                        });
                    return Some(out);
                }
            }
        } else if is_linear && base_fmt == CELL_GCM_TEXTURE_A8R8G8B8 {
            let pitch = (tex.pitch as usize).max((w as usize) * 4);
            if let Some(total) = pitch.checked_mul(h as usize) {
                let mut src = vec![0u8; total];
                if mem.read_bytes(base_addr, &mut src).is_ok() {
                    use rayon::prelude::*;
                    let remap = tex.remap;
                    out.par_chunks_exact_mut((w as usize) * 4)
                        .enumerate()
                        .for_each(|(ty, row)| {
                            let row_off = ty * pitch;
                            for tx in 0..(w as usize) {
                                let o = row_off + tx * 4;
                                let rgba = [src[o + 1], src[o + 2], src[o + 3], src[o]];
                                let mapped = if identity_remap {
                                    rgba
                                } else {
                                    apply_texture_remap(rgba, remap)
                                };
                                let d = tx * 4;
                                row[d..d + 4].copy_from_slice(&mapped);
                            }
                        });
                    return Some(out);
                }
            }
        }
        for ty in 0..h {
            for tx in 0..w {
                let u = (tx as f32 + 0.5) / (w as f32);
                let v = (ty as f32 + 0.5) / (h as f32);
                let c = sample_texture(tex, io_base, mem, u, v);
                let d = ((ty as usize) * (w as usize) + (tx as usize)) * 4;
                out[d] = (c[0] * 255.0 + 0.5) as u8;
                out[d + 1] = (c[1] * 255.0 + 0.5) as u8;
                out[d + 2] = (c[2] * 255.0 + 0.5) as u8;
                out[d + 3] = (c[3] * 255.0 + 0.5) as u8;
            }
        }
    }
    Some(out)
}

/// Decodes a 3-plane planar YUV420 video frame (e.g. PS3 Bink video: `Y` at `w x h` B8 linear,
/// `cR` and `cB` at `(w/2) x (h/2)` B8 linear) into full-color BT.601 RGBA8 using `rayon`.
pub fn decode_yuv420_rgba8(
    y_tex: &RsxTextureUnit,
    v_tex: &RsxTextureUnit,
    u_tex: &RsxTextureUnit,
    io_base: u32,
    mem: &MemoryBus,
) -> Option<Vec<u8>> {
    let w = y_tex.width as usize;
    let h = y_tex.height as usize;
    if w < 16 || h < 16 || w > 4096 || h > 4096 {
        return None;
    }
    let cw = v_tex.width as usize;
    let ch = v_tex.height as usize;
    if cw == 0 || ch == 0 {
        return None;
    }
    let read_plane = |t: &RsxTextureUnit, pw: usize, ph: usize| -> Option<(Vec<u8>, usize)> {
        let pitch = (t.pitch as usize).max(pw);
        let total = pitch.checked_mul(ph)?;
        let base = if t.location == 1 {
            if t.offset >= 0x1000_0000 {
                t.offset
            } else if io_base != 0 {
                io_base.wrapping_add(t.offset)
            } else {
                RSX_VRAM_BASE.wrapping_add(t.offset)
            }
        } else {
            RSX_VRAM_BASE.wrapping_add(t.offset)
        };
        let mut buf = vec![0u8; total];
        mem.read_bytes(base, &mut buf).ok()?;
        Some((buf, pitch))
    };
    let (y_buf, y_pitch) = read_plane(y_tex, w, h)?;
    let (v_buf, v_pitch) = read_plane(v_tex, cw, ch)?;
    let (u_buf, u_pitch) = read_plane(u_tex, cw, ch)?;

    use rayon::prelude::*;
    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(py, row)| {
            let cy = (py >> 1).min(ch - 1);
            let y_row = py * y_pitch;
            let v_row = cy * v_pitch;
            let u_row = cy * u_pitch;
            for px in 0..w {
                let cx = (px >> 1).min(cw - 1);
                let yv = (y_buf[y_row + px] as f32 - 16.0) * 1.164383;
                let cv = v_buf[v_row + cx] as f32 - 128.0;
                let cu = u_buf[u_row + cx] as f32 - 128.0;
                let r = (yv + 1.596027 * cv).clamp(0.0, 255.0) as u8;
                let g = (yv - 0.391762 * cu - 0.812968 * cv).clamp(0.0, 255.0) as u8;
                let b = (yv + 2.017232 * cu).clamp(0.0, 255.0) as u8;
                let d = px * 4;
                row[d] = r;
                row[d + 1] = g;
                row[d + 2] = b;
                row[d + 3] = 255;
            }
        });
    Some(out)
}

pub fn sample_texture(tex: &RsxTextureUnit, io_base: u32, mem: &MemoryBus, u: f32, v: f32) -> [f32; 4] {
    if !tex.enabled || tex.width == 0 || tex.height == 0 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let base_addr = if tex.location == 1 {
        if tex.offset >= 0x1000_0000 {
            0
        } else if io_base != 0 {
            io_base
        } else {
            RSX_VRAM_BASE
        }
    } else {
        RSX_VRAM_BASE
    };
    let u_c = wrap_uv(u, tex.wrap_s);
    let v_c = wrap_uv(v, tex.wrap_t);
    let tx = ((u_c * (tex.width as f32)) as u32).min(tex.width - 1);
    let ty = ((v_c * (tex.height as f32)) as u32).min(tex.height - 1);

    let is_linear = (tex.format & CELL_GCM_TEXTURE_LN) != 0;
    let base_fmt = tex.format & 0x9F; // strip LN/UN flags
    let rgba = match base_fmt {
        CELL_GCM_TEXTURE_COMPRESSED_DXT1 => {
            let bx = tx / 4;
            let by = ty / 4;
            let row_blocks = tex.width.div_ceil(4);
            let pitch = if is_linear && tex.pitch >= row_blocks * 8 {
                tex.pitch
            } else {
                row_blocks * 8
            };
            let off = u64::from(tex.offset)
                .saturating_add(u64::from(by).saturating_mul(u64::from(pitch)))
                .saturating_add(u64::from(bx).saturating_mul(8));
            if tex.location == 0 && off.saturating_add(8) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let mut blk = [0u8; 8];
            if mem.read_bytes(base_addr.wrapping_add(off as u32), &mut blk).is_err() {
                return [1.0, 1.0, 1.0, 1.0];
            }
            decode_dxt1_texel(&blk, (tx % 4) as usize, (ty % 4) as usize)
        }
        CELL_GCM_TEXTURE_COMPRESSED_DXT23 | CELL_GCM_TEXTURE_COMPRESSED_DXT45 => {
            let bx = tx / 4;
            let by = ty / 4;
            let row_blocks = tex.width.div_ceil(4);
            let pitch = if is_linear && tex.pitch >= row_blocks * 16 {
                tex.pitch
            } else {
                row_blocks * 16
            };
            let off = u64::from(tex.offset)
                .saturating_add(u64::from(by).saturating_mul(u64::from(pitch)))
                .saturating_add(u64::from(bx).saturating_mul(16));
            if tex.location == 0 && off.saturating_add(16) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let mut blk = [0u8; 16];
            if mem.read_bytes(base_addr.wrapping_add(off as u32), &mut blk).is_err() {
                return [1.0, 1.0, 1.0, 1.0];
            }
            if base_fmt == CELL_GCM_TEXTURE_COMPRESSED_DXT23 {
                decode_dxt3_texel(&blk, (tx % 4) as usize, (ty % 4) as usize)
            } else {
                decode_dxt5_texel(&blk, (tx % 4) as usize, (ty % 4) as usize)
            }
        }
        CELL_GCM_TEXTURE_B8 => {
            let off = if is_linear {
                let pitch = tex.pitch.max(tex.width);
                u64::from(tex.offset) + u64::from(ty) * u64::from(pitch) + u64::from(tx)
            } else {
                u64::from(tex.offset) + u64::from(morton_index(tx, ty, tex.width, tex.height))
            };
            let Ok(v) = mem.read_u8(base_addr.wrapping_add(off as u32)) else {
                return [1.0, 1.0, 1.0, 1.0];
            };
            [v, v, v, v]
        }
        CELL_GCM_TEXTURE_R5G6B5 | CELL_GCM_TEXTURE_A1R5G5B5 | CELL_GCM_TEXTURE_A4R4G4B4 => {
            let off = if is_linear {
                let pitch = tex.pitch.max(tex.width.saturating_mul(2));
                u64::from(tex.offset) + u64::from(ty) * u64::from(pitch) + u64::from(tx) * 2
            } else {
                u64::from(tex.offset) + u64::from(morton_index(tx, ty, tex.width, tex.height)) * 2
            };
            let Ok(px) = mem.read_u16(base_addr.wrapping_add(off as u32)) else {
                return [1.0, 1.0, 1.0, 1.0];
            };
            match base_fmt {
                CELL_GCM_TEXTURE_R5G6B5 => {
                    let rgb = rgb565_to_rgb8(px);
                    [rgb[0], rgb[1], rgb[2], 255]
                }
                CELL_GCM_TEXTURE_A1R5G5B5 => {
                    let a = if (px & 0x8000) != 0 { 255 } else { 0 };
                    let r = (((px >> 10) & 0x1F) as u32 * 255 / 31) as u8;
                    let g = (((px >> 5) & 0x1F) as u32 * 255 / 31) as u8;
                    let b = ((px & 0x1F) as u32 * 255 / 31) as u8;
                    [r, g, b, a]
                }
                _ => {
                    let a = (((px >> 12) & 0xF) * 17) as u8;
                    let r = (((px >> 8) & 0xF) * 17) as u8;
                    let g = (((px >> 4) & 0xF) * 17) as u8;
                    let b = ((px & 0xF) * 17) as u8;
                    [r, g, b, a]
                }
            }
        }
        _ => {
            // Default: A8R8G8B8 Big-Endian (Linear or Morton-Swizzled)
            let off = if is_linear {
                let pitch = tex.pitch.max(tex.width.saturating_mul(4));
                u64::from(tex.offset)
                    .saturating_add(u64::from(ty).saturating_mul(u64::from(pitch)))
                    .saturating_add(u64::from(tx).saturating_mul(4))
            } else {
                u64::from(tex.offset)
                    .saturating_add(u64::from(morton_index(tx, ty, tex.width, tex.height)) * 4)
            };
            if tex.location == 0 && off.saturating_add(4) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let Ok(argb) = mem.read_u32(base_addr.wrapping_add(off as u32)) else {
                return [1.0, 1.0, 1.0, 1.0];
            };
            let [a, r, g, b] = argb.to_be_bytes();
            [r, g, b, a]
        }
    };
    let rgba = apply_texture_remap(rgba, tex.remap);
    [
        f32::from(rgba[0]) / 255.0,
        f32::from(rgba[1]) / 255.0,
        f32::from(rgba[2]) / 255.0,
        f32::from(rgba[3]) / 255.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_texture_remap() {
        let px = [10, 20, 30, 40]; // R=10, G=20, B=30, A=40
        // Identity 0xAAE4
        assert_eq!(apply_texture_remap(px, 0x0000_AAE4), [10, 20, 30, 40]);
        // Font mask: RGB = ONE (1,1,1), A = REMAP from B (3):
        // out: b=1(14..15), g=1(12..13), r=1(10..11), a=2(8..9) => 0x5600
        // from_a = 3 (B) => 0x0003
        assert_eq!(apply_texture_remap(px, 0x0000_5603), [255, 255, 255, 30]);
    }

    #[test]
    fn test_dxt1_and_dxt5_block_decode() {
        // DXT1: c0 = pure red (0xF800), c1 = pure blue (0x001F), pixel (0,0)=code 0 (red), (1,0)=code 1 (blue), (2,0)=code 2 (2/3 red + 1/3 blue)
        let dxt1: [u8; 8] = [0x00, 0xF8, 0x1F, 0x00, 0b00_10_01_00, 0, 0, 0];
        assert_eq!(decode_dxt1_texel(&dxt1, 0, 0), [255, 0, 0, 255]);
        assert_eq!(decode_dxt1_texel(&dxt1, 1, 0), [0, 0, 255, 255]);
        assert_eq!(decode_dxt1_texel(&dxt1, 2, 0), [170, 0, 85, 255]);

        // DXT5: a0 = 200, a1 = 50, pixel (0,0)=alpha code 0 (200), (1,0)=alpha code 1 (50)
        let mut dxt5 = [0u8; 16];
        dxt5[0] = 200;
        dxt5[1] = 50;
        dxt5[2] = 0b00_001_000; // texel 0 -> code 0, texel 1 -> code 1
        dxt5[8..16].copy_from_slice(&dxt1);
        assert_eq!(decode_dxt5_texel(&dxt5, 0, 0), [255, 0, 0, 200]);
        assert_eq!(decode_dxt5_texel(&dxt5, 1, 0), [0, 0, 255, 50]);
    }
}
