//! PS3 RSX texture format decoders (A8R8G8B8, DXT1, DXT5) for 2D/2.5D sprites (UbiArt / Rayman Legends).

use cellforge_memory::MemoryBus;

use crate::raster::RsxTextureUnit;
use crate::{RSX_VRAM_APERTURE_SIZE, RSX_VRAM_BASE};

pub const CELL_GCM_TEXTURE_A8R8G8B8: u8 = 0x85;
pub const CELL_GCM_TEXTURE_COMPRESSED_DXT1: u8 = 0x86;
pub const CELL_GCM_TEXTURE_COMPRESSED_DXT45: u8 = 0x88;

#[inline]
fn rgb565_to_rgb8(c: u16) -> [u8; 3] {
    let r = (((c >> 11) & 0x1F) as u32 * 255 / 31) as u8;
    let g = (((c >> 5) & 0x3F) as u32 * 255 / 63) as u8;
    let b = ((c & 0x1F) as u32 * 255 / 31) as u8;
    [r, g, b]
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
    let mut rgba = decode_dxt1_texel(color_block, lx, ly);
    rgba[3] = alpha;
    rgba
}

pub fn sample_texture(tex: &RsxTextureUnit, io_base: u32, mem: &MemoryBus, u: f32, v: f32) -> [f32; 4] {
    if !tex.enabled || tex.width == 0 || tex.height == 0 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let base_addr = if tex.location == 1 && io_base != 0 {
        io_base
    } else {
        RSX_VRAM_BASE
    };
    let u_c = if u.is_finite() { u.clamp(0.0, 0.9999) } else { 0.0 };
    let v_c = if v.is_finite() { v.clamp(0.0, 0.9999) } else { 0.0 };
    let tx = ((u_c * (tex.width as f32)) as u32).min(tex.width - 1);
    let ty = ((v_c * (tex.height as f32)) as u32).min(tex.height - 1);

    let base_fmt = tex.format & 0x9F; // strip LN/UN flags
    let rgba = match base_fmt {
        CELL_GCM_TEXTURE_COMPRESSED_DXT1 => {
            let bx = tx / 4;
            let by = ty / 4;
            let row_blocks = tex.width.div_ceil(4);
            let pitch = if tex.pitch >= row_blocks * 8 {
                tex.pitch
            } else {
                row_blocks * 8
            };
            let off = u64::from(tex.offset)
                .saturating_add(u64::from(by).saturating_mul(u64::from(pitch)))
                .saturating_add(u64::from(bx).saturating_mul(8));
            if off.saturating_add(8) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let mut blk = [0u8; 8];
            if mem.read_bytes(base_addr.wrapping_add(off as u32), &mut blk).is_err() {
                return [1.0, 1.0, 1.0, 1.0];
            }
            decode_dxt1_texel(&blk, (tx % 4) as usize, (ty % 4) as usize)
        }
        CELL_GCM_TEXTURE_COMPRESSED_DXT45 => {
            let bx = tx / 4;
            let by = ty / 4;
            let row_blocks = tex.width.div_ceil(4);
            let pitch = if tex.pitch >= row_blocks * 16 {
                tex.pitch
            } else {
                row_blocks * 16
            };
            let off = u64::from(tex.offset)
                .saturating_add(u64::from(by).saturating_mul(u64::from(pitch)))
                .saturating_add(u64::from(bx).saturating_mul(16));
            if off.saturating_add(16) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let mut blk = [0u8; 16];
            if mem.read_bytes(base_addr.wrapping_add(off as u32), &mut blk).is_err() {
                return [1.0, 1.0, 1.0, 1.0];
            }
            decode_dxt5_texel(&blk, (tx % 4) as usize, (ty % 4) as usize)
        }
        _ => {
            // Default: A8R8G8B8 Big-Endian
            if tex.pitch < tex.width.saturating_mul(4) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let off = u64::from(tex.offset)
                .saturating_add(u64::from(ty).saturating_mul(u64::from(tex.pitch)))
                .saturating_add(u64::from(tx).saturating_mul(4));
            if off.saturating_add(4) > u64::from(RSX_VRAM_APERTURE_SIZE) {
                return [1.0, 1.0, 1.0, 1.0];
            }
            let Ok(argb) = mem.read_u32(base_addr.wrapping_add(off as u32)) else {
                return [1.0, 1.0, 1.0, 1.0];
            };
            let [a, r, g, b] = argb.to_be_bytes();
            [r, g, b, a]
        }
    };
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
    fn test_dxt1_and_dxt5_block_decode() {
        // DXT1 block: c0 = pure red (0xF800), c1 = pure blue (0x001F), index 0 => red, index 1 => blue
        let dxt1: [u8; 8] = [0x00, 0xF8, 0x1F, 0x00, 0x04, 0x00, 0x00, 0x00];
        assert_eq!(decode_dxt1_texel(&dxt1, 0, 0), [255, 0, 0, 255]);
        assert_eq!(decode_dxt1_texel(&dxt1, 1, 0), [0, 0, 255, 255]);

        // DXT5 block: alpha a0=255, a1=0, texel(0,0)=code 0 (255), texel(1,0)=code 1 (0)
        let mut dxt5 = [0u8; 16];
        dxt5[0] = 255;
        dxt5[1] = 0;
        dxt5[2] = 0b00_001_000; // texel 0 = 0 (255), texel 1 = 1 (0)
        dxt5[8..16].copy_from_slice(&dxt1);
        assert_eq!(decode_dxt5_texel(&dxt5, 0, 0), [255, 0, 0, 255]);
        assert_eq!(decode_dxt5_texel(&dxt5, 1, 0), [0, 0, 255, 0]);
    }
}
