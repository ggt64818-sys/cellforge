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
fn sign_extend16(val: u32) -> i64 {
    (val as u16 as i16) as i64
}

#[inline]
fn ea_to_u32(addr: u64) -> Result<u32, MemoryError> {
    u32::try_from(addr).map_err(|_| MemoryError::Unmapped(u32::MAX))
}

#[inline]
fn update_cr1_from_fpscr(state: &mut PpuThreadState) {
    let top4 = ((state.fpscr >> 28) & 0xF) as u8;
    state.set_cr_field(1, top4);
}

#[inline]
fn fpu_compare(state: &mut PpuThreadState, bf: u8, a: f64, b: f64) {
    let code = if a.is_nan() || b.is_nan() {
        0b0001 // FU / SO (unordered)
    } else if a < b {
        0b1000 // FL / LT
    } else if a > b {
        0b0100 // FG / GT
    } else {
        0b0010 // FE / EQ
    };
    state.set_cr_field(bf, code);
    state.fpscr = (state.fpscr & !(0x1Fu32 << 12)) | (u32::from(code) << 12);
}

pub fn exec_load_store(
    insn: u32,
    state: &mut PpuThreadState,
    mem: &MemoryBus,
) -> Result<StepOutcome, MemoryError> {
    let op = bits(insn, 0, 5);
    let fr = bits(insn, 6, 10) as usize;
    let ra = bits(insn, 11, 15) as usize;
    let d = sign_extend16(bits(insn, 16, 31));
    let base = if ra == 0 { 0 } else { state.gpr[ra] };

    match op {
        // lfs
        48 => {
            let ea = ea_to_u32(base.wrapping_add(d as u64))?;
            state.fpr[fr] = f64::from(f32::from_bits(mem.read_u32(ea)?));
        }
        // lfsu
        49 => {
            if ra == 0 {
                return Ok(StepOutcome::Unimplemented(insn));
            }
            let ea64 = state.gpr[ra].wrapping_add(d as u64);
            let ea = ea_to_u32(ea64)?;
            state.fpr[fr] = f64::from(f32::from_bits(mem.read_u32(ea)?));
            state.gpr[ra] = ea64;
        }
        // lfd
        50 => {
            let ea = ea_to_u32(base.wrapping_add(d as u64))?;
            state.fpr[fr] = f64::from_bits(mem.read_u64(ea)?);
        }
        // lfdu
        51 => {
            if ra == 0 {
                return Ok(StepOutcome::Unimplemented(insn));
            }
            let ea64 = state.gpr[ra].wrapping_add(d as u64);
            let ea = ea_to_u32(ea64)?;
            state.fpr[fr] = f64::from_bits(mem.read_u64(ea)?);
            state.gpr[ra] = ea64;
        }
        // stfs
        52 => {
            let ea = ea_to_u32(base.wrapping_add(d as u64))?;
            mem.write_u32(ea, (state.fpr[fr] as f32).to_bits())?;
        }
        // stfsu
        53 => {
            if ra == 0 {
                return Ok(StepOutcome::Unimplemented(insn));
            }
            let ea64 = state.gpr[ra].wrapping_add(d as u64);
            let ea = ea_to_u32(ea64)?;
            mem.write_u32(ea, (state.fpr[fr] as f32).to_bits())?;
            state.gpr[ra] = ea64;
        }
        // stfd
        54 => {
            let ea = ea_to_u32(base.wrapping_add(d as u64))?;
            mem.write_u64(ea, state.fpr[fr].to_bits())?;
        }
        // stfdu
        55 => {
            if ra == 0 {
                return Ok(StepOutcome::Unimplemented(insn));
            }
            let ea64 = state.gpr[ra].wrapping_add(d as u64);
            let ea = ea_to_u32(ea64)?;
            mem.write_u64(ea, state.fpr[fr].to_bits())?;
            state.gpr[ra] = ea64;
        }
        _ => return Ok(StepOutcome::Unimplemented(insn)),
    }
    Ok(StepOutcome::Continue)
}

pub fn exec_indexed_load_store(
    insn: u32,
    xo: u32,
    state: &mut PpuThreadState,
    mem: &MemoryBus,
) -> Result<StepOutcome, MemoryError> {
    let fr = bits(insn, 6, 10) as usize;
    let ra = bits(insn, 11, 15) as usize;
    let rb = bits(insn, 16, 20) as usize;
    let base = if ra == 0 { 0 } else { state.gpr[ra] };
    let ea = ea_to_u32(base.wrapping_add(state.gpr[rb]))?;
    match xo {
        // lfsx
        535 => state.fpr[fr] = f64::from(f32::from_bits(mem.read_u32(ea)?)),
        // lfdx
        599 => state.fpr[fr] = f64::from_bits(mem.read_u64(ea)?),
        // stfsx
        663 => mem.write_u32(ea, (state.fpr[fr] as f32).to_bits())?,
        // stfdx
        727 => mem.write_u64(ea, state.fpr[fr].to_bits())?,
        // stfiwx
        983 => mem.write_u32(ea, state.fpr[fr].to_bits() as u32)?,
        _ => return Ok(StepOutcome::Unimplemented(insn)),
    }
    Ok(StepOutcome::Continue)
}

pub fn exec_op59(insn: u32, state: &mut PpuThreadState) -> StepOutcome {
    let frt = bits(insn, 6, 10) as usize;
    let fra = bits(insn, 11, 15) as usize;
    let frb = bits(insn, 16, 20) as usize;
    let frc = bits(insn, 21, 25) as usize;
    let xo = bits(insn, 26, 30);
    let rc = bits(insn, 31, 31) != 0;

    let a = state.fpr[fra];
    let b = state.fpr[frb];
    let c = state.fpr[frc];

    let res = match xo {
        18 => (a / b) as f32,                 // fdivs
        20 => (a - b) as f32,                 // fsubs
        21 => (a + b) as f32,                 // fadds
        22 => b.sqrt() as f32,                // fsqrts
        24 => (1.0 / b) as f32,               // fres
        25 => (a * c) as f32,                 // fmuls
        28 => (a.mul_add(c, -b)) as f32,      // fmsubs
        29 => (a.mul_add(c, b)) as f32,       // fmadds
        30 => (-(a.mul_add(c, -b))) as f32,   // fnmsubs
        31 => (-(a.mul_add(c, b))) as f32,    // fnmadds
        _ => return StepOutcome::Unimplemented(insn),
    };
    state.fpr[frt] = f64::from(res);
    if rc {
        update_cr1_from_fpscr(state);
    }
    StepOutcome::Continue
}

pub fn exec_op63(insn: u32, state: &mut PpuThreadState) -> StepOutcome {
    let frt = bits(insn, 6, 10) as usize;
    let fra = bits(insn, 11, 15) as usize;
    let frb = bits(insn, 16, 20) as usize;
    let frc = bits(insn, 21, 25) as usize;
    let xo5 = bits(insn, 26, 30);
    let xo10 = bits(insn, 21, 30);
    let rc = bits(insn, 31, 31) != 0;

    let a = state.fpr[fra];
    let b = state.fpr[frb];
    let c = state.fpr[frc];

    match xo5 {
        18 => state.fpr[frt] = a / b,               // fdiv
        20 => state.fpr[frt] = a - b,               // fsub
        21 => state.fpr[frt] = a + b,               // fadd
        22 => state.fpr[frt] = b.sqrt(),            // fsqrt
        23 => state.fpr[frt] = if a >= 0.0 { c } else { b }, // fsel
        25 => state.fpr[frt] = a * c,               // fmul
        26 => state.fpr[frt] = 1.0 / b.sqrt(),      // frsqrte
        28 => state.fpr[frt] = a.mul_add(c, -b),    // fmsub
        29 => state.fpr[frt] = a.mul_add(c, b),     // fmadd
        30 => state.fpr[frt] = -(a.mul_add(c, -b)), // fnmsub
        31 => state.fpr[frt] = -(a.mul_add(c, b)),  // fnmadd
        _ => match xo10 {
            // fcmpu / fcmpo
            0 | 32 => {
                let bf = bits(insn, 6, 8) as u8;
                fpu_compare(state, bf, a, b);
                return StepOutcome::Continue;
            }
            // frsp
            12 => state.fpr[frt] = f64::from(b as f32),
            // fctiw / fctiwz
            14 | 15 => {
                let rounded = if xo10 == 14 { b.round_ties_even() } else { b.trunc() };
                let v: i32 = if b.is_nan() || rounded <= f64::from(i32::MIN) {
                    i32::MIN
                } else if rounded >= f64::from(i32::MAX) {
                    i32::MAX
                } else {
                    rounded as i32
                };
                state.fpr[frt] = f64::from_bits(u64::from(v as u32));
            }
            // mtfsb1
            38 => {
                let bt = bits(insn, 6, 10);
                state.fpscr |= 1u32 << (31 - bt);
            }
            // fneg
            40 => state.fpr[frt] = -b,
            // mcrfs
            64 => {
                let bf = bits(insn, 6, 8) as u8;
                let bfa = bits(insn, 11, 13);
                let shift = (7 - bfa) * 4;
                let nib = ((state.fpscr >> shift) & 0xF) as u8;
                state.set_cr_field(bf, nib);
            }
            // mtfsb0
            70 => {
                let bt = bits(insn, 6, 10);
                state.fpscr &= !(1u32 << (31 - bt));
            }
            // fmr
            72 => state.fpr[frt] = b,
            // mtfsfi
            134 => {
                let bf = bits(insn, 6, 8);
                let imm = bits(insn, 16, 19);
                let shift = (7 - bf) * 4;
                state.fpscr = (state.fpscr & !(0xFu32 << shift)) | ((imm & 0xF) << shift);
            }
            // fnabs
            136 => state.fpr[frt] = -b.abs(),
            // fabs
            264 => state.fpr[frt] = b.abs(),
            // mffs
            583 => state.fpr[frt] = f64::from_bits(u64::from(state.fpscr)),
            // mtfsf
            711 => {
                let flm = bits(insn, 7, 14);
                let src = b.to_bits() as u32;
                let mut mask = 0u32;
                for i in 0..8u32 {
                    if (flm & (1 << (7 - i))) != 0 {
                        mask |= 0xFu32 << ((7 - i) * 4);
                    }
                }
                state.fpscr = (state.fpscr & !mask) | (src & mask);
            }
            // fctid / fctidz
            814 | 815 => {
                let rounded = if xo10 == 814 { b.round_ties_even() } else { b.trunc() };
                let v: i64 = if b.is_nan() || rounded <= (i64::MIN as f64) {
                    i64::MIN
                } else if rounded >= (i64::MAX as f64) {
                    i64::MAX
                } else {
                    rounded as i64
                };
                state.fpr[frt] = f64::from_bits(v as u64);
            }
            // fcfid
            846 => {
                let v = b.to_bits() as i64;
                state.fpr[frt] = v as f64;
            }
            _ => return StepOutcome::Unimplemented(insn),
        },
    }

    if rc {
        update_cr1_from_fpscr(state);
    }
    StepOutcome::Continue
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PpuBackend, PpuInterpreter};
    use cellforge_memory::{MemoryBus, PAGE_SIZE};

    #[test]
    fn test_fpu_nan_unordered_and_arithmetic() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0100, 2.5f32.to_bits()).unwrap();
        mem.write_u32(0x2000_0104, 4.0f32.to_bits()).unwrap();
        mem.write_u64(0x2000_0108, 1.5f64.to_bits()).unwrap();
        mem.write_u64(0x2000_0110, f64::NAN.to_bits()).unwrap();

        let lfs_f1 = (48u32 << 26) | (1 << 21) | (3 << 16) | 0x0100;
        let lfs_f2 = (48u32 << 26) | (2 << 21) | (3 << 16) | 0x0104;
        let lfd_f3 = (50u32 << 26) | (3 << 21) | (3 << 16) | 0x0108;
        let lfd_f4 = (50u32 << 26) | (4 << 21) | (3 << 16) | 0x0110;
        let fmadd_f5 = (63u32 << 26) | (5 << 21) | (1 << 16) | (3 << 11) | (2 << 6) | (29 << 1);
        let stfs_f5 = (52u32 << 26) | (5 << 21) | (3 << 16) | 0x0120;
        let fcmpu_nan = (63u32 << 26) | (0 << 23) | (5 << 16) | (4 << 11) | (0 << 1);
        let sc = 0x4400_0002;

        let prog = [
            lfs_f1, lfs_f2, lfd_f3, lfd_f4, fmadd_f5, stfs_f5, fcmpu_nan, sc,
        ];
        for (i, insn) in prog.iter().enumerate() {
            mem.write_u32(0x2000_0000 + (i as u32) * 4, *insn).unwrap();
        }
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        state.gpr[3] = 0x2000_0000;
        let mut interp = PpuInterpreter;
        let mut outcome = StepOutcome::Continue;
        for _ in 0..20 {
            outcome = interp.step(&mut state, &mem).unwrap();
            if outcome != StepOutcome::Continue {
                break;
            }
        }
        assert_eq!(outcome, StepOutcome::Syscall);
        let stored = f32::from_bits(mem.read_u32(0x2000_0120).unwrap());
        assert_eq!(stored, 11.5f32);
        assert!(state.cr_bit(3), "CR0[SO/FU] must be set on NaN comparison");
        assert!(!state.cr_bit(0) && !state.cr_bit(1) && !state.cr_bit(2));
    }

    #[test]
    fn test_fpscr_mtfsf_mtfsfi_mtfsb_and_mcrfs() {
        let mut state = PpuThreadState::new(1);
        state.fpscr = 0x1234_5678;
        state.fpr[0] = f64::from_bits(0x0000_0000_ABCD_EF01);

        // Exact Rayman Legends Level 1 opcode: 0xFDFA_058E (mtfsf flm=0xFD, f0)
        assert_eq!(exec_op63(0xFDFA_058E, &mut state), StepOutcome::Continue);
        // flm = 0xFD = 0b1111_1101 -> updates all nibbles except nibble 6 (bits 4..7)
        assert_eq!(state.fpscr, 0xABCD_EF71);

        // mtfsfi 7, 0x3 (set rounding mode nibble 7 to 3)
        let mtfsfi = (63u32 << 26) | (7 << 23) | (3 << 12) | (134 << 1);
        assert_eq!(exec_op63(mtfsfi, &mut state), StepOutcome::Continue);
        assert_eq!(state.fpscr, 0xABCD_EF73);

        // mtfsb0 31 (clear LSB) & mtfsb1 0 (set MSB)
        let mtfsb0 = (63u32 << 26) | (31 << 21) | (70 << 1);
        let mtfsb1 = (63u32 << 26) | (0 << 21) | (38 << 1);
        assert_eq!(exec_op63(mtfsb0, &mut state), StepOutcome::Continue);
        assert_eq!(exec_op63(mtfsb1, &mut state), StepOutcome::Continue);
        assert_eq!(state.fpscr, 0xABCD_EF72);

        // mcrfs cr2, fpscr[0] (copies 0xA into CR2)
        let mcrfs = (63u32 << 26) | (2 << 23) | (0 << 18) | (64 << 1);
        assert_eq!(exec_op63(mcrfs, &mut state), StepOutcome::Continue);
        assert_eq!((state.cr >> 20) & 0xF, 0xA);
    }
}
