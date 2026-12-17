//! NV40 / PS3 RSX Fragment Program (FP) bytecode decoder and interpreter.
//!
//! Decodes microcode bound via `NV4097_SET_SHADER_PROGRAM` (`0x08E4`), applying
//! the PS3 RSX 16-bit halfword swap (`rotate_left(16)` on big-endian 32-bit words)
//! and modelling physical 128-bit register aliasing (`R(n)` <-> `H(2n)` / `H(2n+1)`).

use cellforge_memory::MemoryBus;

use crate::raster::RsxTextureUnit;
use crate::texture::{sample_texture, sample_texture_vram_u8, TexBlockCache};

pub const FP_MAX_REGS: usize = 32;
pub const FP_MAX_INSNS: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct FpSrc {
    pub reg_type: u8, // 0=TEMP, 1=INPUT, 2=CONST
    pub reg_idx: u8,
    pub fp16: bool,
    pub swz: [u8; 4],
    pub neg: bool,
    pub abs: bool,
}

#[derive(Debug, Clone)]
pub struct FpInsn {
    pub opcode: u8,
    pub nops: u8,
    pub dst_reg: u8,
    pub dst_half: bool,
    pub no_dest: bool,
    pub write_mask: u8,
    pub set_cond: bool,
    pub saturate: bool,
    pub scale: f32,
    pub tex_unit: u8,
    pub tex_expand: bool,
    pub input_attr: u8,
    pub cond: u8,
    pub cond_swz: [u8; 4],
    pub cond_reg: usize,
    pub cond_mod_reg: usize,
    pub s0: FpSrc,
    pub s1: FpSrc,
    pub s2: FpSrc,
    pub s0_ident: bool,
    pub s1_ident: bool,
    pub s2_ident: bool,
    pub s0_const: [f32; 4],
    pub s1_const: [f32; 4],
    pub s2_const: [f32; 4],
    pub has_const: bool,
    pub inline_const: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct FpProgram {
    pub first_word: u32,
    pub ctrl: u32,
    pub insns: Vec<FpInsn>,
    pub tex_mask: u16,
    pub uses_tex0_zw: bool,
    pub uses_tex1: bool,
    pub uses_wpos: bool,
    pub use_packed_regs: bool,
    pub is_simple_tex0_mul_col0: bool,
    pub early_alpha_from_t0: bool,
    pub early_alpha_from_t4_zw: bool,
}

/// Interpolated per-pixel fragment inputs supplied by the rasterizer.
#[derive(Debug, Clone, Copy)]
pub struct FpInputs {
    pub wpos: [f32; 4],
    pub col0: [f32; 4],
    pub tex0: [f32; 4],
    pub tex1: [f32; 4],
}

fn decode_src(word: u32, abs_flag: bool) -> FpSrc {
    FpSrc {
        reg_type: (word & 3) as u8,
        reg_idx: ((word >> 2) & 0x3F) as u8,
        fp16: ((word >> 8) & 1) != 0,
        swz: [
            ((word >> 9) & 3) as u8,
            ((word >> 11) & 3) as u8,
            ((word >> 13) & 3) as u8,
            ((word >> 15) & 3) as u8,
        ],
        neg: ((word >> 17) & 1) != 0,
        abs: abs_flag,
    }
}

#[inline]
fn num_operands(opcode: u8) -> u8 {
    match opcode {
        0x00 | 0x12 | 0x20 | 0x21 | 0x3D | 0x3E => 0,
        0x01 | 0x10 | 0x11 | 0x13..=0x18 | 0x1A..=0x1E | 0x22..=0x25 | 0x27..=0x2A
        | 0x2C..=0x2D | 0x39 => 1,
        0x04 | 0x19 | 0x1F | 0x2E => 3,
        _ => 2,
    }
}

#[inline]
fn apply_src_mods(raw: [f32; 4], src: &FpSrc) -> [f32; 4] {
    let mut out = [
        raw[src.swz[0] as usize],
        raw[src.swz[1] as usize],
        raw[src.swz[2] as usize],
        raw[src.swz[3] as usize],
    ];
    if src.abs {
        out[0] = out[0].abs();
        out[1] = out[1].abs();
        out[2] = out[2].abs();
        out[3] = out[3].abs();
    }
    if src.neg {
        out[0] = -out[0];
        out[1] = -out[1];
        out[2] = -out[2];
        out[3] = -out[3];
    }
    out
}

/// Decodes an NV40 fragment program starting at `base + offset`.
pub fn decode_fp(mem: &MemoryBus, base: u32, offset: u32, ctrl: u32) -> Option<FpProgram> {
    let addr = base.wrapping_add(offset);
    let first_word = mem.read_u32(addr).ok()?;
    let read_w = |off: u32| -> Option<u32> {
        mem.read_u32(addr.wrapping_add(off))
            .ok()
            .map(|w| w.rotate_left(16))
    };

    let mut insns = Vec::with_capacity(16);
    let mut tex_mask = 0u16;
    let mut uses_tex0_zw = false;
    let mut uses_tex1 = false;
    let mut uses_wpos = false;
    let mut has_branch = false;
    let mut byte_off = 0u32;

    for _ in 0..FP_MAX_INSNS {
        let d = read_w(byte_off)?;
        let w1 = read_w(byte_off + 4)?;
        let w2 = read_w(byte_off + 8)?;
        let w3 = read_w(byte_off + 12)?;
        byte_off += 16;

        let end = (d & 1) != 0;
        let is_branch = (w2 >> 31) != 0;
        if is_branch {
            has_branch = true;
            if end {
                break;
            }
            continue;
        }

        let opcode = ((d >> 24) & 0x3F) as u8;
        let nops = num_operands(opcode);
        let s0 = decode_src(w1, ((w1 >> 29) & 1) != 0);
        let s1 = decode_src(w2, ((w2 >> 18) & 1) != 0);
        let s2 = decode_src(w3, ((w3 >> 18) & 1) != 0);
        let input_attr = ((d >> 13) & 0xF) as u8;
        let tex_unit = ((d >> 17) & 0xF) as u8;

        let has_const = (nops >= 1 && s0.reg_type == 2)
            || (nops >= 2 && s1.reg_type == 2)
            || (nops >= 3 && s2.reg_type == 2);
        let inline_const = if has_const {
            let c = [
                f32::from_bits(read_w(byte_off).unwrap_or(0)),
                f32::from_bits(read_w(byte_off + 4).unwrap_or(0)),
                f32::from_bits(read_w(byte_off + 8).unwrap_or(0)),
                f32::from_bits(read_w(byte_off + 12).unwrap_or(0)),
            ];
            byte_off += 16;
            c
        } else {
            [0.0; 4]
        };

        // Strip side-effect-free NOP / FENCT / FENCB synchronization instructions
        if matches!(opcode, 0x00 | 0x3D | 0x3E) {
            if end {
                break;
            }
            continue;
        }

        if matches!(opcode, 0x17..=0x19 | 0x2F | 0x31) {
            tex_mask |= 1u16 << (tex_unit as u16);
        }
        for (op_idx, src) in [(1, &s0), (2, &s1), (3, &s2)] {
            if nops >= op_idx && src.reg_type == 1 {
                match input_attr {
                    0 => uses_wpos = true,
                    4 => {
                        if src.swz.iter().any(|&s| s >= 2) {
                            uses_tex0_zw = true;
                        }
                    }
                    5 => uses_tex1 = true,
                    _ => {}
                }
            }
        }

        let scale = match (w2 >> 28) & 7 {
            1 => 2.0,
            2 => 4.0,
            3 => 8.0,
            5 => 0.5,
            6 => 0.25,
            7 => 0.125,
            _ => 1.0,
        };

        let is_ident = |s: &FpSrc| s.swz == [0, 1, 2, 3] && !s.abs && !s.neg;
        insns.push(FpInsn {
            opcode,
            nops,
            dst_reg: ((d >> 1) & 0x3F) as u8,
            dst_half: ((d >> 7) & 1) != 0,
            no_dest: ((d >> 30) & 1) != 0,
            write_mask: ((d >> 9) & 0xF) as u8,
            set_cond: ((d >> 8) & 1) != 0,
            saturate: (d >> 31) != 0,
            scale,
            tex_unit,
            tex_expand: ((d >> 21) & 1) != 0,
            input_attr,
            cond: ((w1 >> 18) & 7) as u8,
            cond_swz: [
                ((w1 >> 21) & 3) as u8,
                ((w1 >> 23) & 3) as u8,
                ((w1 >> 25) & 3) as u8,
                ((w1 >> 27) & 3) as u8,
            ],
            cond_reg: ((w1 >> 31) & 1) as usize,
            cond_mod_reg: ((w1 >> 30) & 1) as usize,
            s0,
            s1,
            s2,
            s0_ident: is_ident(&s0),
            s1_ident: is_ident(&s1),
            s2_ident: is_ident(&s2),
            s0_const: apply_src_mods(inline_const, &s0),
            s1_const: apply_src_mods(inline_const, &s1),
            s2_const: apply_src_mods(inline_const, &s2),
            has_const,
            inline_const,
        });

        if end {
            break;
        }
    }

    let is_simple_tex0_mul_col0 = (ctrl & 0x40) != 0
        && insns.len() == 2
        && is_simple_passthrough(&insns[0], &insns[1]);
    let use_packed_regs = detect_cross_width_aliasing(&insns, ctrl, has_branch);

    let mut prog = FpProgram {
        first_word,
        ctrl,
        insns,
        tex_mask,
        uses_tex0_zw,
        uses_tex1,
        uses_wpos,
        use_packed_regs,
        is_simple_tex0_mul_col0,
        early_alpha_from_t0: false,
        early_alpha_from_t4_zw: false,
    };
    if !is_simple_tex0_mul_col0 {
        if !uses_tex0_zw && (tex_mask & 1) != 0 && (tex_mask & (1 << 4)) == 0 {
            prog.early_alpha_from_t0 = probe_early_alpha(&prog, 0);
        } else if uses_tex0_zw && (tex_mask & (1 << 4)) != 0 {
            prog.early_alpha_from_t4_zw = probe_early_alpha(&prog, 4);
        }
    }

    Some(prog)
}

fn detect_cross_width_aliasing(insns: &[FpInsn], ctrl: u32, has_branch: bool) -> bool {
    if has_branch {
        return true;
    }
    let mut last_r = [0u8; 16];
    let mut last_h = [0u8; 16];

    for insn in insns {
        if matches!(insn.opcode, 0x25 | 0x28 | 0x2A) {
            return true;
        }
        let chan_mask: u8 = if !insn.set_cond
            && matches!(
                insn.opcode,
                0x01..=0x04 | 0x08..=0x11 | 0x1F
            ) {
            insn.write_mask
        } else if insn.opcode == 0x05 {
            0b0111
        } else if matches!(insn.opcode, 0x17 | 0x2F | 0x31) {
            0b0011
        } else {
            0b1111
        };

        for (op_idx, src) in [(1, &insn.s0), (2, &insn.s1), (3, &insn.s2)] {
            if insn.nops < op_idx || src.reg_type != 0 {
                continue;
            }
            if src.fp16 {
                let phys = (src.reg_idx >> 1) as usize;
                let half_off = 4 * (src.reg_idx & 1);
                if phys < 16 {
                    let mut read_bits = 0u8;
                    for c in 0..4 {
                        if ((chan_mask >> c) & 1) != 0 {
                            read_bits |= 1u8 << (half_off + src.swz[c]);
                        }
                    }
                    if (last_r[phys] & read_bits) != 0 {
                        return true;
                    }
                }
            } else {
                let phys = src.reg_idx as usize;
                if phys < 16 {
                    let mut read_bits = 0u8;
                    for c in 0..4 {
                        if ((chan_mask >> c) & 1) != 0 {
                            read_bits |= 0b11u8 << (src.swz[c] * 2);
                        }
                    }
                    if (last_h[phys] & read_bits) != 0 {
                        return true;
                    }
                }
            }
        }

        if !insn.no_dest && insn.write_mask != 0 {
            if insn.dst_half {
                let phys = (insn.dst_reg >> 1) as usize;
                if phys < 16 {
                    let bits = insn.write_mask << (4 * (insn.dst_reg & 1));
                    last_h[phys] |= bits;
                    if insn.cond == 7 {
                        last_r[phys] &= !bits;
                    }
                }
            } else {
                let phys = insn.dst_reg as usize;
                if phys < 16 {
                    let mut bits = 0u8;
                    for c in 0..4 {
                        if ((insn.write_mask >> c) & 1) != 0 {
                            bits |= 0b11u8 << (c * 2);
                        }
                    }
                    last_r[phys] |= bits;
                    if insn.cond == 7 {
                        last_h[phys] &= !bits;
                    }
                }
            }
        }
    }

    if (ctrl & 0x40) != 0 {
        last_h[0] != 0
    } else {
        (last_r[0] & 0x0F) != 0
    }
}

fn probe_early_alpha(prog: &FpProgram, unit: u8) -> bool {
    let uses_kil = prog.insns.iter().any(|i| i.opcode == 0x12);
    if uses_kil {
        return false;
    }
    let matches_coords = prog.insns.iter().any(|i| {
        matches!(i.opcode, 0x17 | 0x2F | 0x31)
            && i.tex_unit == unit
            && i.input_attr == 4
            && i.s0.reg_type == 1
            && ((unit == 0 && i.s0.swz[0] == 0 && i.s0.swz[1] == 1)
                || (unit == 4 && i.s0.swz[0] == 2 && i.s0.swz[1] == 3))
    });
    if !matches_coords {
        return false;
    }
    let eval = |probe_c: [f32; 4], col0: [f32; 4]| -> f32 {
        execute_fp_with_sampler(
            prog,
            &FpInputs {
                wpos: [640.0, 360.0, 0.0, 1.0],
                col0,
                tex0: [0.5, 0.5, 0.5, 0.5],
                tex1: [0.25, 0.25, 0.25, 1.0],
            },
            |tu, _u, _v| if tu == unit as usize { probe_c } else { [1.0; 4] },
        )
        .map_or(1.0, |o| o[3])
    };
    eval([0.0, 0.0, 0.0, 0.0], [1.0; 4]).abs() < 1e-3
        && eval([1.0, 1.0, 1.0, 0.0], [1.0; 4]).abs() < 1e-3
        && eval([1.0; 4], [1.0, 1.0, 1.0, 0.0]).abs() < 1e-3
        && (eval([1.0, 1.0, 1.0, 0.5], [1.0; 4]) - 0.5).abs() < 2e-2
}

fn is_simple_passthrough(i0: &FpInsn, i1: &FpInsn) -> bool {
    let identity_swz = [0u8, 1, 2, 3];
    let trivial_flags = |i: &FpInsn| {
        !i.no_dest
            && !i.dst_half
            && i.dst_reg == 0
            && i.write_mask == 0xF
            && !i.saturate
            && i.scale == 1.0
            && i.cond == 7
    };
    let clean_src = |s: &FpSrc| !s.neg && !s.abs && s.swz == identity_swz;
    i0.opcode == 0x17
        && i0.tex_unit == 0
        && !i0.tex_expand
        && i0.input_attr == 4
        && i0.s0.reg_type == 1
        && clean_src(&i0.s0)
        && trivial_flags(i0)
        && i1.opcode == 0x02
        && trivial_flags(i1)
        && ((i1.input_attr == 1
            && i1.s0.reg_type == 1
            && clean_src(&i1.s0)
            && i1.s1.reg_type == 0
            && !i1.s1.fp16
            && i1.s1.reg_idx == 0
            && clean_src(&i1.s1))
            || (i1.input_attr == 1
                && i1.s1.reg_type == 1
                && clean_src(&i1.s1)
                && i1.s0.reg_type == 0
                && !i1.s0.fp16
                && i1.s0.reg_idx == 0
                && clean_src(&i1.s0)))
}

const fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let new_exp = 127 - 14 - shift;
            let new_mant = (mant << (shift + 13)) & 0x007F_FFFF;
            sign | (new_exp << 23) | new_mant
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    }
}

static F16_BITS_LUT: [u32; 65536] = {
    let mut table = [0u32; 65536];
    let mut i = 0;
    while i < 65536 {
        table[i] = f16_to_f32_bits(i as u16);
        i += 1;
    }
    table
};

static U8_TO_F32_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32) / 255.0;
        i += 1;
    }
    table
};

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    f32::from_bits(F16_BITS_LUT[h as usize])
}

#[inline(always)]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) + 13;
        return sign | ((full_mant >> shift) as u16);
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    let hexp = ((unbiased + 15) as u16) << 10;
    let hmant = (mant >> 13) as u16;
    sign | hexp | hmant
}

#[inline(always)]
fn read_r(regs: &[[u32; 4]; FP_MAX_REGS], idx: u8) -> [f32; 4] {
    let r = &regs[(idx as usize) & (FP_MAX_REGS - 1)];
    [
        f32::from_bits(r[0]),
        f32::from_bits(r[1]),
        f32::from_bits(r[2]),
        f32::from_bits(r[3]),
    ]
}

#[inline(always)]
fn write_r(regs: &mut [[u32; 4]; FP_MAX_REGS], idx: u8, val: [f32; 4], mask: u8) {
    let r = &mut regs[(idx as usize) & (FP_MAX_REGS - 1)];
    for c in 0..4 {
        if ((mask >> c) & 1) != 0 {
            r[c] = val[c].to_bits();
        }
    }
}

#[inline(always)]
fn read_h(regs: &[[u32; 4]; FP_MAX_REGS], idx: u8) -> [f32; 4] {
    let phys = ((idx >> 1) as usize) & (FP_MAX_REGS - 1);
    let base = ((idx & 1) as usize) * 2;
    let w0 = regs[phys][base];
    let w1 = regs[phys][base + 1];
    [
        f16_to_f32(w0 as u16),
        f16_to_f32((w0 >> 16) as u16),
        f16_to_f32(w1 as u16),
        f16_to_f32((w1 >> 16) as u16),
    ]
}

#[inline(always)]
fn write_h(regs: &mut [[u32; 4]; FP_MAX_REGS], idx: u8, val: [f32; 4], mask: u8) {
    let phys = ((idx >> 1) as usize) & (FP_MAX_REGS - 1);
    let base = ((idx & 1) as usize) * 2;
    if (mask & 0b0011) != 0 {
        let mut lo = regs[phys][base] as u16;
        let mut hi = (regs[phys][base] >> 16) as u16;
        if (mask & 1) != 0 {
            lo = f32_to_f16(val[0]);
        }
        if (mask & 2) != 0 {
            hi = f32_to_f16(val[1]);
        }
        regs[phys][base] = u32::from(lo) | (u32::from(hi) << 16);
    }
    if (mask & 0b1100) != 0 {
        let mut lo = regs[phys][base + 1] as u16;
        let mut hi = (regs[phys][base + 1] >> 16) as u16;
        if (mask & 4) != 0 {
            lo = f32_to_f16(val[2]);
        }
        if (mask & 8) != 0 {
            hi = f32_to_f16(val[3]);
        }
        regs[phys][base + 1] = u32::from(lo) | (u32::from(hi) << 16);
    }
}

trait RegFile {
    fn new() -> Self;
    fn read_reg(&self, fp16: bool, idx: u8) -> [f32; 4];
    fn write_reg(&mut self, half: bool, idx: u8, val: [f32; 4], mask: u8);
    fn finish(&self, out_fp32: bool) -> [f32; 4];
}

struct FastF32Regs {
    r: [[f32; 4]; 16],
    h: [[f32; 4]; 32],
}

impl RegFile for FastF32Regs {
    #[inline(always)]
    fn new() -> Self {
        Self {
            r: [[0.0; 4]; 16],
            h: [[0.0; 4]; 32],
        }
    }

    #[inline(always)]
    fn read_reg(&self, fp16: bool, idx: u8) -> [f32; 4] {
        if fp16 {
            self.h[(idx as usize) & 31]
        } else {
            self.r[(idx as usize) & 15]
        }
    }

    #[inline(always)]
    fn write_reg(&mut self, half: bool, idx: u8, val: [f32; 4], mask: u8) {
        let dst = if half {
            &mut self.h[(idx as usize) & 31]
        } else {
            &mut self.r[(idx as usize) & 15]
        };
        if mask == 0xF {
            *dst = val;
        } else {
            if (mask & 1) != 0 {
                dst[0] = val[0];
            }
            if (mask & 2) != 0 {
                dst[1] = val[1];
            }
            if (mask & 4) != 0 {
                dst[2] = val[2];
            }
            if (mask & 8) != 0 {
                dst[3] = val[3];
            }
        }
    }

    #[inline(always)]
    fn finish(&self, out_fp32: bool) -> [f32; 4] {
        if out_fp32 { self.r[0] } else { self.h[0] }
    }
}

struct PackedRegs([[u32; 4]; FP_MAX_REGS]);

impl RegFile for PackedRegs {
    #[inline(always)]
    fn new() -> Self {
        Self([[0u32; 4]; FP_MAX_REGS])
    }

    #[inline(always)]
    fn read_reg(&self, fp16: bool, idx: u8) -> [f32; 4] {
        if fp16 {
            read_h(&self.0, idx)
        } else {
            read_r(&self.0, idx)
        }
    }

    #[inline(always)]
    fn write_reg(&mut self, half: bool, idx: u8, val: [f32; 4], mask: u8) {
        if half {
            write_h(&mut self.0, idx, val, mask);
        } else {
            write_r(&mut self.0, idx, val, mask);
        }
    }

    #[inline(always)]
    fn finish(&self, out_fp32: bool) -> [f32; 4] {
        if out_fp32 {
            read_r(&self.0, 0)
        } else {
            read_h(&self.0, 0)
        }
    }
}

#[inline(always)]
fn load_src_reg<R: RegFile>(
    src: &FpSrc,
    ident: bool,
    prebaked_const: [f32; 4],
    regs: &R,
    inp: &FpInputs,
    input_attr: u8,
) -> [f32; 4] {
    if src.reg_type == 2 {
        return prebaked_const;
    }
    let raw = match src.reg_type {
        0 => regs.read_reg(src.fp16, src.reg_idx),
        1 => match input_attr {
            0 => inp.wpos,
            1 => inp.col0,
            4 => inp.tex0,
            5 => inp.tex1,
            14 => [1.0; 4],
            _ => [0.0, 0.0, 0.0, 1.0],
        },
        _ => [0.0; 4],
    };
    if ident {
        return raw;
    }
    let mut out = [
        raw[src.swz[0] as usize],
        raw[src.swz[1] as usize],
        raw[src.swz[2] as usize],
        raw[src.swz[3] as usize],
    ];
    if src.abs {
        out[0] = out[0].abs();
        out[1] = out[1].abs();
        out[2] = out[2].abs();
        out[3] = out[3].abs();
    }
    if src.neg {
        out[0] = -out[0];
        out[1] = -out[1];
        out[2] = -out[2];
        out[3] = -out[3];
    }
    out
}

#[inline(always)]
fn cc_test(v: f32, cond: u8) -> bool {
    ((cond & 1) != 0 && v < 0.0)
        || ((cond & 2) != 0 && v == 0.0)
        || ((cond & 4) != 0 && v > 0.0)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn execute_fp(
    prog: &FpProgram,
    inp: &FpInputs,
    textures: &[RsxTextureUnit; 16],
    vram: &[std::sync::atomic::AtomicU8],
    io_base: u32,
    mem: &MemoryBus,
    caches: &mut [TexBlockCache; 8],
    pre_t0: Option<[f32; 4]>,
    pre_t4: Option<[f32; 4]>,
) -> Option<[f32; 4]> {
    execute_fp_with_sampler(prog, inp, |tu, u, v| {
        if tu == 0 {
            if let Some(c0) = pre_t0 {
                return c0;
            }
        } else if tu == 4 {
            if let Some(c4) = pre_t4 {
                return c4;
            }
        }
        let tex = &textures[tu];
        if !tex.enabled || tex.width == 0 || tex.height == 0 {
            [1.0, 1.0, 1.0, 1.0]
        } else if tex.location == 0 || io_base == 0 {
            let mut dummy = TexBlockCache::default();
            let cache = caches.get_mut(tu).unwrap_or(&mut dummy);
            let c = sample_texture_vram_u8(tex, vram, u, v, cache);
            [
                U8_TO_F32_LUT[c[0] as usize],
                U8_TO_F32_LUT[c[1] as usize],
                U8_TO_F32_LUT[c[2] as usize],
                U8_TO_F32_LUT[c[3] as usize],
            ]
        } else {
            sample_texture(tex, io_base, mem, u, v)
        }
    })
}

#[inline]
fn execute_fp_with_sampler(
    prog: &FpProgram,
    inp: &FpInputs,
    sample_fn: impl FnMut(usize, f32, f32) -> [f32; 4],
) -> Option<[f32; 4]> {
    if prog.use_packed_regs {
        execute_fp_generic::<PackedRegs>(prog, inp, sample_fn)
    } else {
        execute_fp_generic::<FastF32Regs>(prog, inp, sample_fn)
    }
}

#[inline]
fn execute_fp_generic<R: RegFile>(
    prog: &FpProgram,
    inp: &FpInputs,
    mut sample_fn: impl FnMut(usize, f32, f32) -> [f32; 4],
) -> Option<[f32; 4]> {
    let mut regs = R::new();
    let mut cc = [[0.0f32; 4]; 2];

    for insn in &prog.insns {
        if insn.opcode == 0x12 {
            // KIL: discard pixel if any selected CC component satisfies `cond`
            if insn.cond == 7 {
                return None;
            }
            for c in 0..4 {
                if cc_test(cc[insn.cond_reg][insn.cond_swz[c] as usize], insn.cond) {
                    return None;
                }
            }
            continue;
        }

        let s0 = if insn.nops >= 1 {
            load_src_reg(&insn.s0, insn.s0_ident, insn.s0_const, &regs, inp, insn.input_attr)
        } else {
            [0.0; 4]
        };
        let s1 = if insn.nops >= 2 {
            load_src_reg(&insn.s1, insn.s1_ident, insn.s1_const, &regs, inp, insn.input_attr)
        } else {
            [0.0; 4]
        };
        let s2 = if insn.nops >= 3 {
            load_src_reg(&insn.s2, insn.s2_ident, insn.s2_const, &regs, inp, insn.input_attr)
        } else {
            [0.0; 4]
        };

        let mut res = match insn.opcode {
            0x01 => s0,
            0x02 => [s0[0] * s1[0], s0[1] * s1[1], s0[2] * s1[2], s0[3] * s1[3]],
            0x03 => [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]],
            0x04 => [
                s0[0] * s1[0] + s2[0],
                s0[1] * s1[1] + s2[1],
                s0[2] * s1[2] + s2[2],
                s0[3] * s1[3] + s2[3],
            ],
            0x05 => [s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2]; 4],
            0x06 => [s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2] + s0[3] * s1[3]; 4],
            0x07 => [1.0, s0[1] * s1[1], s0[2], s1[3]],
            0x08 => [
                s0[0].min(s1[0]),
                s0[1].min(s1[1]),
                s0[2].min(s1[2]),
                s0[3].min(s1[3]),
            ],
            0x09 => [
                s0[0].max(s1[0]),
                s0[1].max(s1[1]),
                s0[2].max(s1[2]),
                s0[3].max(s1[3]),
            ],
            0x0A => [
                if s0[0] < s1[0] { 1.0 } else { 0.0 },
                if s0[1] < s1[1] { 1.0 } else { 0.0 },
                if s0[2] < s1[2] { 1.0 } else { 0.0 },
                if s0[3] < s1[3] { 1.0 } else { 0.0 },
            ],
            0x0B => [
                if s0[0] >= s1[0] { 1.0 } else { 0.0 },
                if s0[1] >= s1[1] { 1.0 } else { 0.0 },
                if s0[2] >= s1[2] { 1.0 } else { 0.0 },
                if s0[3] >= s1[3] { 1.0 } else { 0.0 },
            ],
            0x0C => [
                if s0[0] <= s1[0] { 1.0 } else { 0.0 },
                if s0[1] <= s1[1] { 1.0 } else { 0.0 },
                if s0[2] <= s1[2] { 1.0 } else { 0.0 },
                if s0[3] <= s1[3] { 1.0 } else { 0.0 },
            ],
            0x0D => [
                if s0[0] > s1[0] { 1.0 } else { 0.0 },
                if s0[1] > s1[1] { 1.0 } else { 0.0 },
                if s0[2] > s1[2] { 1.0 } else { 0.0 },
                if s0[3] > s1[3] { 1.0 } else { 0.0 },
            ],
            0x0E => [
                if s0[0] != s1[0] { 1.0 } else { 0.0 },
                if s0[1] != s1[1] { 1.0 } else { 0.0 },
                if s0[2] != s1[2] { 1.0 } else { 0.0 },
                if s0[3] != s1[3] { 1.0 } else { 0.0 },
            ],
            0x0F => [
                if s0[0] == s1[0] { 1.0 } else { 0.0 },
                if s0[1] == s1[1] { 1.0 } else { 0.0 },
                if s0[2] == s1[2] { 1.0 } else { 0.0 },
                if s0[3] == s1[3] { 1.0 } else { 0.0 },
            ],
            0x10 => [
                s0[0] - s0[0].floor(),
                s0[1] - s0[1].floor(),
                s0[2] - s0[2].floor(),
                s0[3] - s0[3].floor(),
            ],
            0x11 => [s0[0].floor(), s0[1].floor(), s0[2].floor(), s0[3].floor()],
            0x17 | 0x18 | 0x2F | 0x31 => {
                let (u, v) = if insn.opcode == 0x18 && s0[3].abs() > 1e-12 {
                    (s0[0] / s0[3], s0[1] / s0[3])
                } else {
                    (s0[0], s0[1])
                };
                let mut tc = sample_fn(insn.tex_unit as usize, u, v);
                if insn.tex_expand {
                    tc[0] = 2.0 * tc[0] - 1.0;
                    tc[1] = 2.0 * tc[1] - 1.0;
                    tc[2] = 2.0 * tc[2] - 1.0;
                }
                tc
            }
            0x1A => [if s0[0].abs() > 1e-12 { 1.0 / s0[0] } else { 0.0 }; 4],
            0x1B => {
                let a = s0[0].abs();
                [if a > 1e-12 { 1.0 / a.sqrt() } else { 0.0 }; 4]
            }
            0x1C => [s0[0].exp2(); 4],
            0x1D => [s0[0].abs().max(1e-12).log2(); 4],
            0x1F => [
                s2[0] + s0[0] * (s1[0] - s2[0]),
                s2[1] + s0[1] * (s1[1] - s2[1]),
                s2[2] + s0[2] * (s1[2] - s2[2]),
                s2[3] + s0[3] * (s1[3] - s2[3]),
            ],
            0x20 => [1.0; 4],
            0x21 => [0.0; 4],
            0x22 => [s0[0].cos(); 4],
            0x23 => [s0[0].sin(); 4],
            0x25 => {
                let bits = s0[0].to_bits();
                let a = f16_to_f32(bits as u16);
                let b = f16_to_f32((bits >> 16) as u16);
                [a, b, a, b]
            }
            0x26 => [s0[0].abs().powf(s1[0]); 4],
            0x28 => {
                let b = s0[0].to_bits().to_le_bytes();
                [
                    U8_TO_F32_LUT[b[0] as usize],
                    U8_TO_F32_LUT[b[1] as usize],
                    U8_TO_F32_LUT[b[2] as usize],
                    U8_TO_F32_LUT[b[3] as usize],
                ]
            }
            0x2A => {
                let bits = s0[0].to_bits();
                let a = f32::from((bits & 0xFFFF) as u16) / 65535.0;
                let b = f32::from((bits >> 16) as u16) / 65535.0;
                [a, b, a, b]
            }
            0x2E => [s0[0] * s1[0] + s0[1] * s1[1] + s2[0]; 4],
            0x38 => [s0[0] * s1[0] + s0[1] * s1[1]; 4],
            0x39 => {
                let len = (s0[0] * s0[0] + s0[1] * s0[1] + s0[2] * s0[2]).sqrt();
                if len > 1e-12 {
                    let inv = 1.0 / len;
                    [s0[0] * inv, s0[1] * inv, s0[2] * inv, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                }
            }
            0x3A => {
                let d = s1[0];
                if d.abs() > 1e-12 {
                    [s0[0] / d, s0[1] / d, s0[2] / d, s0[3] / d]
                } else {
                    [0.0; 4]
                }
            }
            0x3B => {
                let d = s1[0].abs().sqrt();
                if d > 1e-12 {
                    let inv = 1.0 / d;
                    [
                        if s0[0] == 0.0 { 0.0 } else { s0[0] * inv },
                        if s0[1] == 0.0 { 0.0 } else { s0[1] * inv },
                        if s0[2] == 0.0 { 0.0 } else { s0[2] * inv },
                        if s0[3] == 0.0 { 0.0 } else { s0[3] * inv },
                    ]
                } else {
                    [0.0; 4]
                }
            }
            _ => s0,
        };

        if insn.scale != 1.0 {
            res[0] *= insn.scale;
            res[1] *= insn.scale;
            res[2] *= insn.scale;
            res[3] *= insn.scale;
        }
        if insn.saturate {
            res[0] = res[0].clamp(0.0, 1.0);
            res[1] = res[1].clamp(0.0, 1.0);
            res[2] = res[2].clamp(0.0, 1.0);
            res[3] = res[3].clamp(0.0, 1.0);
        }

        let write_bits = if insn.cond == 7 {
            insn.write_mask
        } else {
            let mut m = 0u8;
            for c in 0..4 {
                if ((insn.write_mask >> c) & 1) != 0
                    && cc_test(cc[insn.cond_reg][insn.cond_swz[c] as usize], insn.cond)
                {
                    m |= 1 << c;
                }
            }
            m
        };

        if insn.set_cond && write_bits != 0 {
            for c in 0..4 {
                if ((write_bits >> c) & 1) != 0 {
                    cc[insn.cond_mod_reg][c] = res[c];
                }
            }
        }

        if !insn.no_dest && write_bits != 0 {
            regs.write_reg(insn.dst_half, insn.dst_reg, res, write_bits);
        }
    }

    Some(regs.finish((prog.ctrl & 0x40) != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_be_halfswap(w: u32) -> u32 {
        w.rotate_left(16)
    }

    #[test]
    fn test_f16_and_register_aliasing() {
        let mut regs = [[0u32; 4]; FP_MAX_REGS];
        // Write H1 (high half of physical reg 0, bytes 8..16)
        write_h(&mut regs, 1, [0.25, 0.5, 0.75, 0.6], 0xF);
        let h1 = read_h(&regs, 1);
        assert!((h1[0] - 0.25).abs() < 1e-3);
        assert!((h1[3] - 0.6).abs() < 2e-3);

        // Write H0.w (alpha mask) then R0.xyz (color) — both H0.w and H1.w survive R0.xyz!
        write_h(&mut regs, 0, [0.0, 0.0, 0.0, 0.8], 0b1000);
        write_r(&mut regs, 0, [0.9, 0.4, 0.1, 1.0], 0b0111);
        assert!((read_r(&regs, 0)[0] - 0.9).abs() < 1e-6);
        assert!((read_h(&regs, 1)[3] - 0.6).abs() < 2e-3);

        // Now copy H1.w to R0.w
        let w = read_h(&regs, 1)[3];
        write_r(&mut regs, 0, [0.0, 0.0, 0.0, w], 0b1000);
        let out = read_r(&regs, 0);
        assert!((out[0] - 0.9).abs() < 1e-6);
        assert!((out[3] - 0.6).abs() < 2e-3);
    }

    #[test]
    fn test_fp_decode_and_lum_mask_execution() {
        let mem = MemoryBus::new().unwrap();
        let addr = crate::RSX_VRAM_BASE + 0x0010_0000;
        mem.map_region(crate::RSX_VRAM_BASE, 4 * 1024 * 1024).unwrap();

        // Write 2x2 A8R8G8B8 textures: t0 = white, t4 = 25% alpha corner, 100% alpha center
        let t0_off = 0x0020_0000;
        let t4_off = 0x0021_0000;
        for y in 0..2u32 {
            for x in 0..2u32 {
                mem.write_u32(crate::RSX_VRAM_BASE + t0_off + (y * 2 + x) * 4, 0xFFFF_FFFF)
                    .unwrap();
                let a = if x == 0 && y == 0 { 0x00 } else { 0xFF };
                mem.write_u32(
                    crate::RSX_VRAM_BASE + t4_off + (y * 2 + x) * 4,
                    (a << 24) | 0x00FF_FFFF,
                )
                .unwrap();
            }
        }

        // Shader matching Rayman Legends Lum glow shader:
        // [0] TEX [t4] R0.w, TEX0.zwzz
        // [1] TEX [t0] R1.xyz, TEX0.xyzw
        // [2] MOV R0.xyz, R1.xyzw (preserve R0.w)
        // [3] MUL R0.xyzw, COL0, R0 (end)
        let tex0_zwzz = 1u32 | (2 << 9) | (3 << 11) | (2 << 13) | (2 << 15);
        let tex0_xyzw = 1u32 | (1 << 11) | (2 << 13) | (3 << 15);
        let col0_xyzw = 1u32 | (1 << 11) | (2 << 13) | (3 << 15);
        let cond_tr = 7u32 << 18;
        let r0_xyzw = 0u32 | (1 << 11) | (2 << 13) | (3 << 15);
        let r1_xyzw = (1u32 << 2) | (1 << 11) | (2 << 13) | (3 << 15);

        let d0 = (0x17 << 24) | (4 << 17) | (4 << 13) | (1 << 12) | (0 << 1);
        let d1 = (0x17 << 24) | (0 << 17) | (4 << 13) | (0b0111 << 9) | (1 << 1);
        let d2 = (0x01 << 24) | (0b0111 << 9) | (0 << 1);
        let d3 = (0x02 << 24) | (1 << 13) | (0b1111 << 9) | (0 << 1) | 1;

        let words = [
            d0, tex0_zwzz | cond_tr, 0, 0,
            d1, tex0_xyzw | cond_tr, 0, 0,
            d2, r1_xyzw | cond_tr, 0, 0,
            d3, col0_xyzw | cond_tr, r0_xyzw, 0,
        ];
        for (i, &w) in words.iter().enumerate() {
            mem.write_u32(addr + (i as u32) * 4, pack_be_halfswap(w)).unwrap();
        }

        let prog = decode_fp(&mem, crate::RSX_VRAM_BASE, 0x0010_0000, 0x7000440).unwrap();
        assert!(!prog.is_simple_tex0_mul_col0);
        assert!(prog.uses_tex0_zw);
        assert!(prog.early_alpha_from_t4_zw);
        assert!(!prog.use_packed_regs);
        assert_eq!(prog.tex_mask, (1 << 0) | (1 << 4));

        let mut textures = [RsxTextureUnit::default(); 16];
        textures[0] = RsxTextureUnit {
            enabled: true,
            offset: t0_off,
            format: crate::texture::CELL_GCM_TEXTURE_A8R8G8B8 | crate::texture::CELL_GCM_TEXTURE_LN,
            width: 2,
            height: 2,
            pitch: 8,
            ..Default::default()
        };
        textures[4] = RsxTextureUnit {
            enabled: true,
            offset: t4_off,
            format: crate::texture::CELL_GCM_TEXTURE_A8R8G8B8 | crate::texture::CELL_GCM_TEXTURE_LN,
            width: 2,
            height: 2,
            pitch: 8,
            ..Default::default()
        };

        let mut caches = [TexBlockCache::default(); 8];
        mem.with_mapped_atomic(crate::RSX_VRAM_BASE, 4 * 1024 * 1024, |vram| {
            let corner = execute_fp(
                &prog,
                &FpInputs {
                    wpos: [0.0; 4],
                    col0: [1.0, 0.5, 0.0, 0.8],
                    tex0: [0.75, 0.75, 0.1, 0.1],
                    tex1: [0.0; 4],
                },
                &textures,
                vram,
                0,
                &mem,
                &mut caches,
                None,
                None,
            )
            .unwrap();
            assert!(corner[3].abs() < 1e-5, "corner alpha should be 0, got {}", corner[3]);

            let center = execute_fp(
                &prog,
                &FpInputs {
                    wpos: [0.0; 4],
                    col0: [1.0, 0.5, 0.0, 0.8],
                    tex0: [0.75, 0.75, 0.75, 0.75],
                    tex1: [0.0; 4],
                },
                &textures,
                vram,
                0,
                &mem,
                &mut caches,
                None,
                None,
            )
            .unwrap();
            assert!((center[0] - 1.0).abs() < 1e-5);
            assert!((center[1] - 0.5).abs() < 1e-5);
            assert!((center[3] - 0.8).abs() < 1e-5);
        })
        .unwrap();
    }
}
