use cellforge_memory::{MemoryBus, MemoryError};

use crate::{PpuThreadState, StepOutcome};

#[inline]
fn bits(val: u32, start: u32, end: u32) -> u32 {
    let width = end - start + 1;
    let shift = 31 - end;
    let mask = if width == 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    (val >> shift) & mask
}

#[inline]
fn ea_to_u32(addr: u64) -> Result<u32, MemoryError> {
    u32::try_from(addr).map_err(|_| MemoryError::Unmapped(u32::MAX))
}

#[inline]
fn vr_to_bytes(v: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, w) in v.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

#[inline]
fn bytes_to_vr(b: [u8; 16]) -> [u32; 4] {
    [
        u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_be_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_be_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_be_bytes([b[12], b[13], b[14], b[15]]),
    ]
}

#[inline]
fn vr_to_f32(v: [u32; 4]) -> [f32; 4] {
    [
        f32::from_bits(v[0]),
        f32::from_bits(v[1]),
        f32::from_bits(v[2]),
        f32::from_bits(v[3]),
    ]
}

#[inline]
fn f32_to_vr(f: [f32; 4]) -> [u32; 4] {
    [f[0].to_bits(), f[1].to_bits(), f[2].to_bits(), f[3].to_bits()]
}

#[inline]
fn sign_extend5(v: u32) -> i32 {
    ((v << 27) as i32) >> 27
}

#[inline]
fn set_cr6_vec_cmp(state: &mut PpuThreadState, res: [u32; 4]) {
    let all_true = res.iter().all(|&w| w == u32::MAX);
    let all_false = res.iter().all(|&w| w == 0);
    let field = if all_true {
        0b1000
    } else if all_false {
        0b0010
    } else {
        0b0000
    };
    state.set_cr_field(6, field);
}

pub fn exec_mem(
    insn: u32,
    xo: u32,
    state: &mut PpuThreadState,
    mem: &MemoryBus,
) -> Result<StepOutcome, MemoryError> {
    let vr = bits(insn, 6, 10) as usize;
    let ra = bits(insn, 11, 15) as usize;
    let rb = bits(insn, 16, 20) as usize;
    let base = if ra == 0 { 0 } else { state.gpr[ra] };
    let ea64 = base.wrapping_add(state.gpr[rb]);
    let ea = ea_to_u32(ea64)?;
    let aligned_ea = ea & !0xF;

    match xo {
        // lvsl
        6 => {
            let sh = (ea & 0xF) as u8;
            let mut b = [0u8; 16];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = sh + (i as u8);
            }
            state.vr[vr] = bytes_to_vr(b);
        }
        // lvsr
        38 => {
            let sh = 16u8 - ((ea & 0xF) as u8);
            let mut b = [0u8; 16];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = sh + (i as u8);
            }
            state.vr[vr] = bytes_to_vr(b);
        }
        // lvx / lvxl
        103 | 359 => {
            let mut buf = [0u8; 16];
            mem.read_bytes(aligned_ea, &mut buf)?;
            state.vr[vr] = bytes_to_vr(buf);
        }
        // stvx / stvxl
        231 | 487 => {
            let buf = vr_to_bytes(state.vr[vr]);
            mem.write_bytes(aligned_ea, &buf)?;
        }
        // lvebx / lvehx / lvewx (loads element into aligned lane; other lanes undefined, we load full 16B quadword)
        7 | 39 | 71 => {
            let mut buf = [0u8; 16];
            mem.read_bytes(aligned_ea, &mut buf)?;
            state.vr[vr] = bytes_to_vr(buf);
        }
        // stvebx
        135 => {
            let buf = vr_to_bytes(state.vr[vr]);
            mem.write_u8(ea, buf[(ea & 0xF) as usize])?;
        }
        // stvehx
        167 => {
            let buf = vr_to_bytes(state.vr[vr]);
            let a = ea & !1;
            let idx = (a & 0xF) as usize;
            mem.write_bytes(a, &buf[idx..idx + 2])?;
        }
        // stvewx
        199 => {
            let buf = vr_to_bytes(state.vr[vr]);
            let a = ea & !3;
            let idx = (a & 0xF) as usize;
            mem.write_bytes(a, &buf[idx..idx + 4])?;
        }
        // lvlx / lvlxl (Cell PPU unaligned load left)
        519 | 775 => {
            let eb = (ea & 0xF) as usize;
            let n = 16 - eb;
            let mut out = [0u8; 16];
            mem.read_bytes(ea, &mut out[..n])?;
            state.vr[vr] = bytes_to_vr(out);
        }
        // lvrx / lvrxl (Cell PPU unaligned load right)
        551 | 807 => {
            let eb = (ea & 0xF) as usize;
            let mut out = [0u8; 16];
            if eb > 0 {
                mem.read_bytes(aligned_ea, &mut out[16 - eb..16])?;
            }
            state.vr[vr] = bytes_to_vr(out);
        }
        // stvlx / stvlxl (Cell PPU unaligned store left)
        647 | 903 => {
            let eb = (ea & 0xF) as usize;
            let n = 16 - eb;
            let buf = vr_to_bytes(state.vr[vr]);
            mem.write_bytes(ea, &buf[..n])?;
        }
        // stvrx / stvrxl (Cell PPU unaligned store right)
        679 | 935 => {
            let eb = (ea & 0xF) as usize;
            if eb > 0 {
                let buf = vr_to_bytes(state.vr[vr]);
                mem.write_bytes(aligned_ea, &buf[16 - eb..16])?;
            }
        }
        _ => return Ok(StepOutcome::Unimplemented(insn)),
    }
    Ok(StepOutcome::Continue)
}

pub fn exec_op4(insn: u32, state: &mut PpuThreadState) -> StepOutcome {
    let vd = bits(insn, 6, 10) as usize;
    let va = bits(insn, 11, 15) as usize;
    let vb = bits(insn, 16, 20) as usize;
    let vc = bits(insn, 21, 25) as usize;
    let xo6 = bits(insn, 26, 31);

    // VA-form instructions (6-bit opcode in bits 26..31)
    match xo6 {
        // vmladduhm: 8x u16 (a*b + c) mod 2^16
        34 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let c = state.vr[vc];
            state.vr[vd] = std::array::from_fn(|i| {
                let hi = (((a[i] >> 16) as u16).wrapping_mul((b[i] >> 16) as u16))
                    .wrapping_add((c[i] >> 16) as u16);
                let lo = ((a[i] as u16).wrapping_mul(b[i] as u16)).wrapping_add(c[i] as u16);
                (u32::from(hi) << 16) | u32::from(lo)
            });
            return StepOutcome::Continue;
        }
        // vmsumubm / vmsummbm: 4x word sum of 4 byte products + c
        36 | 37 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let c = state.vr[vc];
            state.vr[vd] = std::array::from_fn(|i| {
                let mut acc = c[i] as i32;
                for k in 0..4 {
                    let av = if xo6 == 36 {
                        i32::from(a[i * 4 + k])
                    } else {
                        i32::from(a[i * 4 + k] as i8)
                    };
                    let bv = i32::from(b[i * 4 + k]);
                    acc = acc.wrapping_add(av * bv);
                }
                acc as u32
            });
            return StepOutcome::Continue;
        }
        // vmsumuhm / vmsumuhs: 4x word sum of 2 u16 products + c
        38 | 39 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let c = state.vr[vc];
            state.vr[vd] = std::array::from_fn(|i| {
                let p0 = u64::from(a[i] >> 16) * u64::from(b[i] >> 16);
                let p1 = u64::from(a[i] & 0xFFFF) * u64::from(b[i] & 0xFFFF);
                let sum = p0 + p1 + u64::from(c[i]);
                if xo6 == 39 {
                    sum.min(u64::from(u32::MAX)) as u32
                } else {
                    sum as u32
                }
            });
            return StepOutcome::Continue;
        }
        // vmsumshm / vmsumshs: 4x word sum of 2 i16 products + c
        40 | 41 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let c = state.vr[vc];
            state.vr[vd] = std::array::from_fn(|i| {
                let p0 = i64::from((a[i] >> 16) as i16) * i64::from((b[i] >> 16) as i16);
                let p1 = i64::from(a[i] as i16) * i64::from(b[i] as i16);
                let sum = p0 + p1 + i64::from(c[i] as i32);
                if xo6 == 41 {
                    sum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32 as u32
                } else {
                    sum as i32 as u32
                }
            });
            return StepOutcome::Continue;
        }
        // vsel
        42 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let c = state.vr[vc];
            state.vr[vd] = [
                (a[0] & !c[0]) | (b[0] & c[0]),
                (a[1] & !c[1]) | (b[1] & c[1]),
                (a[2] & !c[2]) | (b[2] & c[2]),
                (a[3] & !c[3]) | (b[3] & c[3]),
            ];
            return StepOutcome::Continue;
        }
        // vperm
        43 => {
            let ab_a = vr_to_bytes(state.vr[va]);
            let ab_b = vr_to_bytes(state.vr[vb]);
            let sel = vr_to_bytes(state.vr[vc]);
            let mut out = [0u8; 16];
            for i in 0..16 {
                let idx = (sel[i] & 0x1F) as usize;
                out[i] = if idx < 16 { ab_a[idx] } else { ab_b[idx - 16] };
            }
            state.vr[vd] = bytes_to_vr(out);
            return StepOutcome::Continue;
        }
        // vsldoi: vD = ((vA || vB) << (SHB * 8))[0..16]
        44 => {
            let shb = vc & 0xF;
            let ab_a = vr_to_bytes(state.vr[va]);
            let ab_b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..16 {
                let idx = shb + i;
                out[i] = if idx < 16 { ab_a[idx] } else { ab_b[idx - 16] };
            }
            state.vr[vd] = bytes_to_vr(out);
            return StepOutcome::Continue;
        }
        // vmaddfp: vD = (vA * vC) + vB
        46 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            let c = vr_to_f32(state.vr[vc]);
            state.vr[vd] = f32_to_vr([
                a[0].mul_add(c[0], b[0]),
                a[1].mul_add(c[1], b[1]),
                a[2].mul_add(c[2], b[2]),
                a[3].mul_add(c[3], b[3]),
            ]);
            return StepOutcome::Continue;
        }
        // vnmsubfp: vD = -((vA * vC) - vB)
        47 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            let c = vr_to_f32(state.vr[vc]);
            state.vr[vd] = f32_to_vr([
                -(a[0].mul_add(c[0], -b[0])),
                -(a[1].mul_add(c[1], -b[1])),
                -(a[2].mul_add(c[2], -b[2])),
                -(a[3].mul_add(c[3], -b[3])),
            ]);
            return StepOutcome::Continue;
        }
        _ => {}
    }

    // VXR-form (vector compares with optional Rc bit at bit 21)
    let xo10 = bits(insn, 22, 31);
    let vxr_rc = bits(insn, 21, 21) != 0;
    match xo10 {
        // vcmpequb (6), vcmpgtub (518), vcmpgtsb (774)
        6 | 518 | 774 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let out: [u8; 16] = std::array::from_fn(|i| {
                let cond = match xo10 {
                    6 => a[i] == b[i],
                    518 => a[i] > b[i],
                    _ => (a[i] as i8) > (b[i] as i8),
                };
                if cond { 0xFF } else { 0 }
            });
            let res = bytes_to_vr(out);
            state.vr[vd] = res;
            if vxr_rc {
                set_cr6_vec_cmp(state, res);
            }
            return StepOutcome::Continue;
        }
        // vcmpequh (70), vcmpgtuh (582), vcmpgtsh (838)
        70 | 582 | 838 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let av = u16::from_be_bytes([a[i * 2], a[i * 2 + 1]]);
                let bv = u16::from_be_bytes([b[i * 2], b[i * 2 + 1]]);
                let cond = match xo10 {
                    70 => av == bv,
                    582 => av > bv,
                    _ => (av as i16) > (bv as i16),
                };
                if cond {
                    out[i * 2] = 0xFF;
                    out[i * 2 + 1] = 0xFF;
                }
            }
            let res = bytes_to_vr(out);
            state.vr[vd] = res;
            if vxr_rc {
                set_cr6_vec_cmp(state, res);
            }
            return StepOutcome::Continue;
        }
        // vcmpequw (134), vcmpgtuw (646), vcmpgtsw (902)
        134 | 646 | 902 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let res: [u32; 4] = std::array::from_fn(|i| {
                let cond = match xo10 {
                    134 => a[i] == b[i],
                    646 => a[i] > b[i],
                    _ => (a[i] as i32) > (b[i] as i32),
                };
                if cond { u32::MAX } else { 0 }
            });
            state.vr[vd] = res;
            if vxr_rc {
                set_cr6_vec_cmp(state, res);
            }
            return StepOutcome::Continue;
        }
        // vcmpbfp (966)
        966 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            let res: [u32; 4] = std::array::from_fn(|i| {
                let mut bits = 0u32;
                if !(a[i] <= b[i]) {
                    bits |= 0x8000_0000;
                }
                if !(a[i] >= -b[i]) {
                    bits |= 0x4000_0000;
                }
                bits
            });
            state.vr[vd] = res;
            if vxr_rc {
                let all_in_bounds = res.iter().all(|&w| w == 0);
                let field = if all_in_bounds { 0b0010 } else { 0b0000 };
                state.cr = (state.cr & !(0xF << 4)) | (field << 4);
            }
            return StepOutcome::Continue;
        }
        // vcmpeqfp / vcmpeqfp.
        198 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            let res = [
                if a[0] == b[0] { u32::MAX } else { 0 },
                if a[1] == b[1] { u32::MAX } else { 0 },
                if a[2] == b[2] { u32::MAX } else { 0 },
                if a[3] == b[3] { u32::MAX } else { 0 },
            ];
            state.vr[vd] = res;
            if vxr_rc {
                set_cr6_vec_cmp(state, res);
            }
            return StepOutcome::Continue;
        }
        // vcmpgefp / vcmpgefp.
        454 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            let res = [
                if a[0] >= b[0] { u32::MAX } else { 0 },
                if a[1] >= b[1] { u32::MAX } else { 0 },
                if a[2] >= b[2] { u32::MAX } else { 0 },
                if a[3] >= b[3] { u32::MAX } else { 0 },
            ];
            state.vr[vd] = res;
            if vxr_rc {
                set_cr6_vec_cmp(state, res);
            }
            return StepOutcome::Continue;
        }
        // vcmpgtfp / vcmpgtfp.
        710 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            let res = [
                if a[0] > b[0] { u32::MAX } else { 0 },
                if a[1] > b[1] { u32::MAX } else { 0 },
                if a[2] > b[2] { u32::MAX } else { 0 },
                if a[3] > b[3] { u32::MAX } else { 0 },
            ];
            state.vr[vd] = res;
            if vxr_rc {
                set_cr6_vec_cmp(state, res);
            }
            return StepOutcome::Continue;
        }
        _ => {}
    }

    // VX-form (11-bit opcode in bits 21..31)
    let xo11 = bits(insn, 21, 31);
    match xo11 {
        // vaddubm
        0 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = a[i].wrapping_add(b[i]);
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vaddfp
        10 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = f32_to_vr([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]);
        }
        // vmrghb
        12 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i * 2] = a[i];
                out[i * 2 + 1] = b[i];
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vpkuhum
        14 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i] = a[i * 2 + 1];
                out[8 + i] = b[i * 2 + 1];
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vmrghh
        76 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..4 {
                out[i * 4..i * 4 + 2].copy_from_slice(&a[i * 2..i * 2 + 2]);
                out[i * 4 + 2..i * 4 + 4].copy_from_slice(&b[i * 2..i * 2 + 2]);
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vpkuwum
        78 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                ((a[0] & 0xFFFF) << 16) | (a[1] & 0xFFFF),
                ((a[2] & 0xFFFF) << 16) | (a[3] & 0xFFFF),
                ((b[0] & 0xFFFF) << 16) | (b[1] & 0xFFFF),
                ((b[2] & 0xFFFF) << 16) | (b[3] & 0xFFFF),
            ];
        }
        // vmrglb
        268 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i * 2] = a[8 + i];
                out[i * 2 + 1] = b[8 + i];
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vmrglh
        332 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..4 {
                out[i * 4..i * 4 + 2].copy_from_slice(&a[8 + i * 2..8 + i * 2 + 2]);
                out[i * 4 + 2..i * 4 + 4].copy_from_slice(&b[8 + i * 2..8 + i * 2 + 2]);
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vadduhm
        64 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let av = u16::from_be_bytes([a[i * 2], a[i * 2 + 1]]);
                let bv = u16::from_be_bytes([b[i * 2], b[i * 2 + 1]]);
                out[i * 2..i * 2 + 2].copy_from_slice(&av.wrapping_add(bv).to_be_bytes());
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vsubfp
        74 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = f32_to_vr([a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]);
        }
        // vadduwm
        128 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                a[0].wrapping_add(b[0]),
                a[1].wrapping_add(b[1]),
                a[2].wrapping_add(b[2]),
                a[3].wrapping_add(b[3]),
            ];
        }
        // vmrghw
        140 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [a[0], b[0], a[1], b[1]];
        }
        // vrefp
        266 => {
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = f32_to_vr([1.0 / b[0], 1.0 / b[1], 1.0 / b[2], 1.0 / b[3]]);
        }
        // vrsqrtefp
        330 => {
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = f32_to_vr([
                1.0 / b[0].sqrt(),
                1.0 / b[1].sqrt(),
                1.0 / b[2].sqrt(),
                1.0 / b[3].sqrt(),
            ]);
        }
        // vmaxub (2), vmaxsb (258), vminub (514), vminsb (770)
        2 | 258 | 514 | 770 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = match xo11 {
                    2 => a[i].max(b[i]),
                    258 => (a[i] as i8).max(b[i] as i8) as u8,
                    514 => a[i].min(b[i]),
                    _ => (a[i] as i8).min(b[i] as i8) as u8,
                };
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vmaxuh (66), vmaxsh (322), vminuh (578), vminsh (834)
        66 | 322 | 578 | 834 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let av = u16::from_be_bytes([a[i * 2], a[i * 2 + 1]]);
                let bv = u16::from_be_bytes([b[i * 2], b[i * 2 + 1]]);
                let r = match xo11 {
                    66 => av.max(bv),
                    322 => (av as i16).max(bv as i16) as u16,
                    578 => av.min(bv),
                    _ => (av as i16).min(bv as i16) as u16,
                };
                out[i * 2..i * 2 + 2].copy_from_slice(&r.to_be_bytes());
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vmaxuw (130), vmaxsw (386), vminuw (642), vminsw (898)
        130 | 386 | 642 | 898 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let mut out = [0u32; 4];
            for i in 0..4 {
                out[i] = match xo11 {
                    130 => a[i].max(b[i]),
                    386 => (a[i] as i32).max(b[i] as i32) as u32,
                    642 => a[i].min(b[i]),
                    _ => (a[i] as i32).min(b[i] as i32) as u32,
                };
            }
            state.vr[vd] = out;
        }
        // vrlb (4), vslb (260), vsrb (516)
        4 | 260 | 516 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let out: [u8; 16] = std::array::from_fn(|i| {
                let sh = u32::from(b[i] & 7);
                match xo11 {
                    4 => a[i].rotate_left(sh),
                    260 => a[i] << sh,
                    _ => a[i] >> sh,
                }
            });
            state.vr[vd] = bytes_to_vr(out);
        }
        // vrlh (68), vslh (324), vsrh (580)
        68 | 324 | 580 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let av = u16::from_be_bytes([a[i * 2], a[i * 2 + 1]]);
                let sh = u32::from(u16::from_be_bytes([b[i * 2], b[i * 2 + 1]]) & 15);
                let r = match xo11 {
                    68 => av.rotate_left(sh),
                    324 => av << sh,
                    _ => av >> sh,
                };
                out[i * 2..i * 2 + 2].copy_from_slice(&r.to_be_bytes());
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vrlw (132)
        132 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                a[0].rotate_left(b[0] & 31),
                a[1].rotate_left(b[1] & 31),
                a[2].rotate_left(b[2] & 31),
                a[3].rotate_left(b[3] & 31),
            ];
        }
        // vslw
        388 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                a[0] << (b[0] & 31),
                a[1] << (b[1] & 31),
                a[2] << (b[2] & 31),
                a[3] << (b[3] & 31),
            ];
        }
        // vmrglw
        396 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [a[2], b[2], a[3], b[3]];
        }
        // vpkuhus (pack unsigned halfword to unsigned byte, saturating 0..255)
        142 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let av = u16::from_be_bytes([a[i * 2], a[i * 2 + 1]]);
                let bv = u16::from_be_bytes([b[i * 2], b[i * 2 + 1]]);
                out[i] = av.min(255) as u8;
                out[8 + i] = bv.min(255) as u8;
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vpkuwus (pack unsigned word to unsigned halfword, saturating 0..65535)
        206 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                ((a[0].min(0xFFFF)) << 16) | a[1].min(0xFFFF),
                ((a[2].min(0xFFFF)) << 16) | a[3].min(0xFFFF),
                ((b[0].min(0xFFFF)) << 16) | b[1].min(0xFFFF),
                ((b[2].min(0xFFFF)) << 16) | b[3].min(0xFFFF),
            ];
        }
        // vupkhsb (unpack high signed byte -> i16)
        526 => {
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let v = i16::from(b[i] as i8).to_be_bytes();
                out[i * 2..i * 2 + 2].copy_from_slice(&v);
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vupkhsh (unpack high signed halfword -> i32)
        590 => {
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u32; 4];
            for i in 0..4 {
                let h = i16::from_be_bytes([b[i * 2], b[i * 2 + 1]]);
                out[i] = i32::from(h) as u32;
            }
            state.vr[vd] = out;
        }
        // vupklsb (unpack low signed byte -> i16)
        654 => {
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let v = i16::from(b[8 + i] as i8).to_be_bytes();
                out[i * 2..i * 2 + 2].copy_from_slice(&v);
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vupklsh (unpack low signed halfword -> i32)
        718 => {
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u32; 4];
            for i in 0..4 {
                let h = i16::from_be_bytes([b[8 + i * 2], b[8 + i * 2 + 1]]);
                out[i] = i32::from(h) as u32;
            }
            state.vr[vd] = out;
        }
        // vspltb
        524 => {
            let uimm = (va & 0xF) as usize;
            let b = vr_to_bytes(state.vr[vb]);
            state.vr[vd] = bytes_to_vr([b[uimm]; 16]);
        }
        // vsplth
        588 => {
            let uimm = (va & 0x7) as usize;
            let b = vr_to_bytes(state.vr[vb]);
            let hi = b[uimm * 2];
            let lo = b[uimm * 2 + 1];
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i * 2] = hi;
                out[i * 2 + 1] = lo;
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vsrw
        644 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                a[0] >> (b[0] & 31),
                a[1] >> (b[1] & 31),
                a[2] >> (b[2] & 31),
                a[3] >> (b[3] & 31),
            ];
        }
        // vspltw
        652 => {
            let uimm = (va & 0x3) as usize;
            let w = state.vr[vb][uimm];
            state.vr[vd] = [w; 4];
        }
        // vsrab
        772 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let out: [u8; 16] = std::array::from_fn(|i| ((a[i] as i8) >> (b[i] & 7)) as u8);
            state.vr[vd] = bytes_to_vr(out);
        }
        // vcfux
        778 => {
            let scale = 2.0f32.powi(-(va as i32));
            let b = state.vr[vb];
            state.vr[vd] = f32_to_vr([
                (b[0] as f32) * scale,
                (b[1] as f32) * scale,
                (b[2] as f32) * scale,
                (b[3] as f32) * scale,
            ]);
        }
        // vspltisb
        780 => {
            let s = sign_extend5(va as u32) as i8 as u8;
            state.vr[vd] = bytes_to_vr([s; 16]);
        }
        // vsrah
        836 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let mut out = [0u8; 16];
            for i in 0..8 {
                let ah = i16::from_be_bytes([a[i * 2], a[i * 2 + 1]]);
                let sh = u16::from_be_bytes([b[i * 2], b[i * 2 + 1]]) & 15;
                let r = (ah >> sh).to_be_bytes();
                out[i * 2] = r[0];
                out[i * 2 + 1] = r[1];
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vcfsx
        842 => {
            let scale = 2.0f32.powi(-(va as i32));
            let b = state.vr[vb];
            state.vr[vd] = f32_to_vr([
                ((b[0] as i32) as f32) * scale,
                ((b[1] as i32) as f32) * scale,
                ((b[2] as i32) as f32) * scale,
                ((b[3] as i32) as f32) * scale,
            ]);
        }
        // vspltish
        844 => {
            let s = (sign_extend5(va as u32) as i16).to_be_bytes();
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i * 2] = s[0];
                out[i * 2 + 1] = s[1];
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        // vsraw
        900 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                ((a[0] as i32) >> (b[0] & 31)) as u32,
                ((a[1] as i32) >> (b[1] & 31)) as u32,
                ((a[2] as i32) >> (b[2] & 31)) as u32,
                ((a[3] as i32) >> (b[3] & 31)) as u32,
            ];
        }
        // vctuxs
        906 => {
            let scale = 2.0f32.powi(va as i32);
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = b.map(|x| {
                let s = x * scale;
                if s.is_nan() || s <= 0.0 {
                    0
                } else if s >= (u32::MAX as f32) {
                    u32::MAX
                } else {
                    s.trunc() as u32
                }
            });
        }
        // vspltisw
        908 => {
            let w = sign_extend5(va as u32) as u32;
            state.vr[vd] = [w; 4];
        }
        // vctsxs
        970 => {
            let scale = 2.0f32.powi(va as i32);
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = b.map(|x| {
                let s = x * scale;
                let v = if s.is_nan() || s <= (i32::MIN as f32) {
                    i32::MIN
                } else if s >= (i32::MAX as f32) {
                    i32::MAX
                } else {
                    s.trunc() as i32
                };
                v as u32
            });
        }
        // vand
        1028 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]];
        }
        // vmaxfp
        1034 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = f32_to_vr([
                a[0].max(b[0]),
                a[1].max(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]);
        }
        // vandc
        1092 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [a[0] & !b[0], a[1] & !b[1], a[2] & !b[2], a[3] & !b[3]];
        }
        // vminfp
        1098 => {
            let a = vr_to_f32(state.vr[va]);
            let b = vr_to_f32(state.vr[vb]);
            state.vr[vd] = f32_to_vr([
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].min(b[2]),
                a[3].min(b[3]),
            ]);
        }
        // vsubuwm
        1152 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [
                a[0].wrapping_sub(b[0]),
                a[1].wrapping_sub(b[1]),
                a[2].wrapping_sub(b[2]),
                a[3].wrapping_sub(b[3]),
            ];
        }
        // vor
        1156 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]];
        }
        // vxor
        1220 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]];
        }
        // vnor
        1284 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            state.vr[vd] = [!(a[0] | b[0]), !(a[1] | b[1]), !(a[2] | b[2]), !(a[3] | b[3])];
        }
        // vmuloub (8), vmulouh (72), vmulosb (136), vmulosh (200),
        // vmuleub (264), vmuleuh (328), vmulesb (392), vmulesh (456)
        8 | 136 | 264 | 392 => {
            let a = vr_to_bytes(state.vr[va]);
            let b = vr_to_bytes(state.vr[vb]);
            let signed = xo11 == 136 || xo11 == 392;
            let odd = xo11 == 8 || xo11 == 136;
            let mut out = [0u8; 16];
            for i in 0..8 {
                let idx = i * 2 + usize::from(odd);
                let prod = if signed {
                    (i16::from(a[idx] as i8) * i16::from(b[idx] as i8)) as u16
                } else {
                    u16::from(a[idx]) * u16::from(b[idx])
                };
                out[i * 2..i * 2 + 2].copy_from_slice(&prod.to_be_bytes());
            }
            state.vr[vd] = bytes_to_vr(out);
        }
        72 | 200 | 328 | 456 => {
            let a = state.vr[va];
            let b = state.vr[vb];
            let signed = xo11 == 200 || xo11 == 456;
            let odd = xo11 == 72 || xo11 == 200;
            state.vr[vd] = std::array::from_fn(|i| {
                let (ah, bh) = if odd {
                    (a[i] as u16, b[i] as u16)
                } else {
                    ((a[i] >> 16) as u16, (b[i] >> 16) as u16)
                };
                if signed {
                    (i32::from(ah as i16) * i32::from(bh as i16)) as u32
                } else {
                    u32::from(ah) * u32::from(bh)
                }
            });
        }
        _ => return StepOutcome::Unimplemented(insn),
    }

    StepOutcome::Continue
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PpuBackend, PpuInterpreter};
    use cellforge_memory::{MemoryBus, PAGE_SIZE};

    #[test]
    fn test_vmx_alignment_and_dot_product() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        for (i, &v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
            mem.write_u32(0x2000_0100 + (i as u32) * 4, v.to_bits()).unwrap();
        }
        for (i, &v) in [5.0f32, 6.0, 7.0, 8.0].iter().enumerate() {
            mem.write_u32(0x2000_0110 + (i as u32) * 4, v.to_bits()).unwrap();
        }
        for (i, &v) in [0.5f32, 0.5, 0.5, 0.5].iter().enumerate() {
            mem.write_u32(0x2000_0120 + (i as u32) * 4, v.to_bits()).unwrap();
        }

        let lvx_v1 = (31u32 << 26) | (1 << 21) | (0 << 16) | (3 << 11) | (103 << 1);
        let lvx_v2 = (31u32 << 26) | (2 << 21) | (0 << 16) | (4 << 11) | (103 << 1);
        let lvx_v3 = (31u32 << 26) | (3 << 21) | (0 << 16) | (5 << 11) | (103 << 1);
        let vmaddfp_v4 = (4u32 << 26) | (4 << 21) | (1 << 16) | (3 << 11) | (2 << 6) | 46;
        let stvx_v4 = (31u32 << 26) | (4 << 21) | (0 << 16) | (6 << 11) | (231 << 1);
        let sc = 0x4400_0002;

        let prog = [lvx_v1, lvx_v2, lvx_v3, vmaddfp_v4, stvx_v4, sc];
        for (i, insn) in prog.iter().enumerate() {
            mem.write_u32(0x2000_0000 + (i as u32) * 4, *insn).unwrap();
        }
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        state.gpr[3] = 0x2000_0107;
        state.gpr[4] = 0x2000_0110;
        state.gpr[5] = 0x2000_0120;
        state.gpr[6] = 0x2000_0135;

        let mut interp = PpuInterpreter;
        let mut outcome = StepOutcome::Continue;
        for _ in 0..20 {
            outcome = interp.step(&mut state, &mem).unwrap();
            if outcome != StepOutcome::Continue {
                break;
            }
        }
        assert_eq!(outcome, StepOutcome::Syscall);
        let expected = [5.5f32, 12.5, 21.5, 32.5];
        for (i, &exp) in expected.iter().enumerate() {
            let got = f32::from_bits(mem.read_u32(0x2000_0130 + (i as u32) * 4).unwrap());
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn test_vmx_vperm_and_bitwise() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        let vspltisw_v1 = (4u32 << 26) | (1 << 21) | (3 << 16) | 908;
        let vspltisw_v2 = (4u32 << 26) | (2 << 21) | (4 << 16) | 908;
        let vadduwm_v3 = (4u32 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | 128;
        let vxor_v4 = (4u32 << 26) | (4 << 21) | (3 << 16) | (3 << 11) | 1220;
        let sc = 0x4400_0002;
        for (i, insn) in [vspltisw_v1, vspltisw_v2, vadduwm_v3, vxor_v4, sc]
            .iter()
            .enumerate()
        {
            mem.write_u32(0x2000_0000 + (i as u32) * 4, *insn).unwrap();
        }
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        let mut interp = PpuInterpreter;
        for _ in 0..10 {
            if interp.step(&mut state, &mem).unwrap() != StepOutcome::Continue {
                break;
            }
        }
        assert_eq!(state.vr[3], [7, 7, 7, 7]);
        assert_eq!(state.vr[4], [0, 0, 0, 0]);
    }
}
