use cellforge_memory::{MemoryBus, MemoryError};

use crate::{PpuBackend, PpuThreadState, StepOutcome};

pub struct PpuInterpreter;

#[inline]
fn bits(val: u32, start: u32, end: u32) -> u32 {
    // PowerISA bit numbering: 0 = MSB (bit 31), 31 = LSB (bit 0)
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
fn sign_extend(val: u64, bit_width: u32) -> u64 {
    let shift = 64 - bit_width;
    (((val << shift) as i64) >> shift) as u64
}

#[inline]
fn mask32(mb: u32, me: u32) -> u32 {
    let start_mask = u32::MAX >> mb;
    let end_mask = u32::MAX << (31 - me);
    if mb <= me {
        start_mask & end_mask
    } else {
        start_mask | end_mask
    }
}

#[inline]
fn update_cr0(state: &mut PpuThreadState, result: u64) {
    let s = result as i64;
    let mut field = if s < 0 {
        0b1000
    } else if s > 0 {
        0b0100
    } else {
        0b0010
    };
    if state.xer_so() {
        field |= 0b0001;
    }
    state.set_cr_field(0, field);
}

#[inline]
fn eval_branch_cond(state: &mut PpuThreadState, bo: u32, bi: u32) -> bool {
    // BO bits (0..4): bit 0 = ignore CR, bit 1 = CR expected, bit 2 = ignore CTR, bit 3 = CTR == 0
    let ctr_ok = if (bo & 0b00100) != 0 {
        true
    } else {
        state.ctr = state.ctr.wrapping_sub(1);
        let ctr_zero = state.ctr == 0;
        if (bo & 0b00010) != 0 {
            ctr_zero
        } else {
            !ctr_zero
        }
    };
    let cond_ok = if (bo & 0b10000) != 0 {
        true
    } else {
        let expected = (bo & 0b01000) != 0;
        state.cr_bit(bi as u8) == expected
    };
    ctr_ok && cond_ok
}

#[inline]
fn ea_to_u32(addr: u64) -> Result<u32, MemoryError> {
    u32::try_from(addr).map_err(|_| MemoryError::Unmapped(u32::MAX))
}

#[inline]
fn ea_base(state: &PpuThreadState, ra: usize, disp: i64) -> Result<u32, MemoryError> {
    let base = if ra == 0 { 0 } else { state.gpr[ra] };
    ea_to_u32(base.wrapping_add(disp as u64))
}

#[inline]
fn ea_indexed(state: &PpuThreadState, ra: usize, rb: usize) -> Result<u32, MemoryError> {
    let base = if ra == 0 { 0 } else { state.gpr[ra] };
    ea_to_u32(base.wrapping_add(state.gpr[rb]))
}

impl PpuBackend for PpuInterpreter {
    fn step(
        &mut self,
        state: &mut PpuThreadState,
        mem: &MemoryBus,
    ) -> Result<StepOutcome, MemoryError> {
        let pc = state.pc;
        let insn = mem.read_u32(ea_to_u32(pc)?)?;
        let op = bits(insn, 0, 5);
        let next_pc = pc.wrapping_add(4);

        match op {
            // cmpli
            10 => {
                let bf = bits(insn, 6, 8) as u8;
                let l = bits(insn, 10, 10) != 0;
                let ra = bits(insn, 11, 15) as usize;
                let ui = u64::from(bits(insn, 16, 31));
                let a = if l {
                    state.gpr[ra]
                } else {
                    u64::from(state.gpr[ra] as u32)
                };
                let mut f = if a < ui {
                    0b1000
                } else if a > ui {
                    0b0100
                } else {
                    0b0010
                };
                if state.xer_so() {
                    f |= 0b0001;
                }
                state.set_cr_field(bf, f);
                state.pc = next_pc;
            }
            // cmpi
            11 => {
                let bf = bits(insn, 6, 8) as u8;
                let l = bits(insn, 10, 10) != 0;
                let ra = bits(insn, 11, 15) as usize;
                let si = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let a = if l {
                    state.gpr[ra] as i64
                } else {
                    i64::from(state.gpr[ra] as i32)
                };
                let mut f = if a < si {
                    0b1000
                } else if a > si {
                    0b0100
                } else {
                    0b0010
                };
                if state.xer_so() {
                    f |= 0b0001;
                }
                state.set_cr_field(bf, f);
                state.pc = next_pc;
            }
            // addi
            14 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let si = sign_extend(u64::from(bits(insn, 16, 31)), 16);
                let base = if ra == 0 { 0 } else { state.gpr[ra] };
                state.gpr[rt] = base.wrapping_add(si);
                state.pc = next_pc;
            }
            // addis
            15 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let si = sign_extend(u64::from(bits(insn, 16, 31)) << 16, 32);
                let base = if ra == 0 { 0 } else { state.gpr[ra] };
                state.gpr[rt] = base.wrapping_add(si);
                state.pc = next_pc;
            }
            // bc / bcl / bca / bcla
            16 => {
                let bo = bits(insn, 6, 10);
                let bi = bits(insn, 11, 15);
                let bd = sign_extend(u64::from(bits(insn, 16, 29)) << 2, 16);
                let aa = bits(insn, 30, 30) != 0;
                let lk = bits(insn, 31, 31) != 0;
                if lk {
                    state.lr = next_pc;
                }
                if eval_branch_cond(state, bo, bi) {
                    state.pc = if aa { bd } else { pc.wrapping_add(bd) };
                } else {
                    state.pc = next_pc;
                }
            }
            // sc (syscall)
            17 => {
                if bits(insn, 30, 30) == 1 {
                    state.pc = next_pc;
                    return Ok(StepOutcome::Syscall);
                }
                return Ok(StepOutcome::Unimplemented(insn));
            }
            // b / bl / ba / bla
            18 => {
                let li = sign_extend(u64::from(bits(insn, 6, 29)) << 2, 26);
                let aa = bits(insn, 30, 30) != 0;
                let lk = bits(insn, 31, 31) != 0;
                if lk {
                    state.lr = next_pc;
                }
                state.pc = if aa { li } else { pc.wrapping_add(li) };
            }
            // op 19: bclr, bcctr
            19 => {
                let bo = bits(insn, 6, 10);
                let bi = bits(insn, 11, 15);
                let xo = bits(insn, 21, 30);
                let lk = bits(insn, 31, 31) != 0;
                match xo {
                    // bclr / bclrl
                    16 => {
                        let target = state.lr & !3;
                        let taken = eval_branch_cond(state, bo, bi);
                        if lk {
                            state.lr = next_pc;
                        }
                        state.pc = if taken { target } else { next_pc };
                    }
                    // bcctr / bcctrl
                    528 => {
                        let target = state.ctr & !3;
                        let cond_ok = if (bo & 0b10000) != 0 {
                            true
                        } else {
                            let expected = (bo & 0b01000) != 0;
                            state.cr_bit(bi as u8) == expected
                        };
                        if lk {
                            state.lr = next_pc;
                        }
                        state.pc = if cond_ok { target } else { next_pc };
                    }
                    _ => return Ok(StepOutcome::Unimplemented(insn)),
                }
            }
            // rlwinm / rlwinm.
            21 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let sh = bits(insn, 16, 20);
                let mb = bits(insn, 21, 25);
                let me = bits(insn, 26, 30);
                let rc = bits(insn, 31, 31) != 0;
                let rot = (state.gpr[rs] as u32).rotate_left(sh);
                let lo = u64::from(rot & mask32(mb, me));
                let res = if mb <= me {
                    lo
                } else {
                    (u64::from(rot) << 32) | lo
                };
                state.gpr[ra] = res;
                if rc {
                    update_cr0(state, res);
                }
                state.pc = next_pc;
            }
            // ori
            24 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let ui = u64::from(bits(insn, 16, 31));
                state.gpr[ra] = state.gpr[rs] | ui;
                state.pc = next_pc;
            }
            // oris
            25 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let ui = u64::from(bits(insn, 16, 31)) << 16;
                state.gpr[ra] = state.gpr[rs] | ui;
                state.pc = next_pc;
            }
            // xori
            26 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let ui = u64::from(bits(insn, 16, 31));
                state.gpr[ra] = state.gpr[rs] ^ ui;
                state.pc = next_pc;
            }
            // andi.
            28 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let ui = u64::from(bits(insn, 16, 31));
                let res = state.gpr[rs] & ui;
                state.gpr[ra] = res;
                update_cr0(state, res);
                state.pc = next_pc;
            }
            // op 30: rldicl / rldicr
            30 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let sh = bits(insn, 16, 20) | (bits(insn, 30, 30) << 5);
                let mb_me_raw = bits(insn, 21, 26);
                let m = ((mb_me_raw & 1) << 5) | (mb_me_raw >> 1);
                let xo = bits(insn, 27, 29);
                let rc = bits(insn, 31, 31) != 0;
                let rot = state.gpr[rs].rotate_left(sh);
                let res = match xo {
                    // rldicl
                    0 => {
                        let mask = u64::MAX >> m;
                        rot & mask
                    }
                    // rldicr
                    1 => {
                        let mask = u64::MAX << (63 - m);
                        rot & mask
                    }
                    _ => return Ok(StepOutcome::Unimplemented(insn)),
                };
                state.gpr[ra] = res;
                if rc {
                    update_cr0(state, res);
                }
                state.pc = next_pc;
            }
            // op 31: extended ALU, compare, SPR, LL/SC
            31 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let rb = bits(insn, 16, 20) as usize;
                let xo = bits(insn, 21, 30);
                let rc = bits(insn, 31, 31) != 0;

                match xo {
                    // cmp
                    0 => {
                        let bf = bits(insn, 6, 8) as u8;
                        let l = bits(insn, 10, 10) != 0;
                        let (a, b) = if l {
                            (state.gpr[ra] as i64, state.gpr[rb] as i64)
                        } else {
                            (i64::from(state.gpr[ra] as i32), i64::from(state.gpr[rb] as i32))
                        };
                        let mut f = if a < b {
                            0b1000
                        } else if a > b {
                            0b0100
                        } else {
                            0b0010
                        };
                        if state.xer_so() {
                            f |= 0b0001;
                        }
                        state.set_cr_field(bf, f);
                    }
                    // lwarx
                    20 => {
                        let addr = ea_indexed(state, ra, rb)?;
                        let val = mem.reserve_line(state.thread_id, addr)?;
                        state.gpr[rt] = u64::from(val);
                    }
                    // slw
                    24 => {
                        let sh = state.gpr[rb] & 0x3F;
                        let res = if sh >= 32 {
                            0
                        } else {
                            u64::from((state.gpr[rt] as u32) << sh)
                        };
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // and
                    28 => {
                        let res = state.gpr[rt] & state.gpr[rb];
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // cmpl
                    32 => {
                        let bf = bits(insn, 6, 8) as u8;
                        let l = bits(insn, 10, 10) != 0;
                        let (a, b) = if l {
                            (state.gpr[ra], state.gpr[rb])
                        } else {
                            (u64::from(state.gpr[ra] as u32), u64::from(state.gpr[rb] as u32))
                        };
                        let mut f = if a < b {
                            0b1000
                        } else if a > b {
                            0b0100
                        } else {
                            0b0010
                        };
                        if state.xer_so() {
                            f |= 0b0001;
                        }
                        state.set_cr_field(bf, f);
                    }
                    // subf
                    40 => {
                        let res = state.gpr[rb].wrapping_sub(state.gpr[ra]);
                        state.gpr[rt] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // neg
                    104 => {
                        let res = (state.gpr[ra] as i64).wrapping_neg() as u64;
                        state.gpr[rt] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // stwcx.
                    150 => {
                        let addr = ea_indexed(state, ra, rb)?;
                        let ok =
                            mem.store_conditional_u32(state.thread_id, addr, state.gpr[rt] as u32)?;
                        let mut f = if ok { 0b0010 } else { 0b0000 };
                        if state.xer_so() {
                            f |= 0b0001;
                        }
                        state.set_cr_field(0, f);
                    }
                    // mullw
                    235 => {
                        let a = i64::from(state.gpr[ra] as i32);
                        let b = i64::from(state.gpr[rb] as i32);
                        let res = a.wrapping_mul(b) as u64;
                        state.gpr[rt] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // add
                    266 => {
                        let res = state.gpr[ra].wrapping_add(state.gpr[rb]);
                        state.gpr[rt] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // xor
                    316 => {
                        let res = state.gpr[rt] ^ state.gpr[rb];
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // mfspr
                    339 => {
                        let spr = (bits(insn, 16, 20) << 5) | bits(insn, 11, 15);
                        state.gpr[rt] = match spr {
                            1 => state.xer,
                            8 => state.lr,
                            9 => state.ctr,
                            _ => return Ok(StepOutcome::Unimplemented(insn)),
                        };
                    }
                    // or
                    444 => {
                        let res = state.gpr[rt] | state.gpr[rb];
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // divwu
                    459 => {
                        let a = state.gpr[ra] as u32;
                        let b = state.gpr[rb] as u32;
                        let res = if b == 0 { 0 } else { u64::from(a / b) };
                        state.gpr[rt] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // mtspr
                    467 => {
                        let spr = (bits(insn, 16, 20) << 5) | bits(insn, 11, 15);
                        match spr {
                            1 => state.xer = state.gpr[rt],
                            8 => state.lr = state.gpr[rt],
                            9 => state.ctr = state.gpr[rt],
                            _ => return Ok(StepOutcome::Unimplemented(insn)),
                        }
                    }
                    // divw
                    491 => {
                        let a = state.gpr[ra] as i32;
                        let b = state.gpr[rb] as i32;
                        let res = if b == 0 || (a == i32::MIN && b == -1) {
                            0
                        } else {
                            i64::from(a / b) as u64
                        };
                        state.gpr[rt] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // srw
                    536 => {
                        let sh = state.gpr[rb] & 0x3F;
                        let res = if sh >= 32 {
                            0
                        } else {
                            u64::from((state.gpr[rt] as u32) >> sh)
                        };
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // srawi
                    824 => {
                        let sh = rb as u32;
                        let v = state.gpr[rt] as i32;
                        let res = i64::from(v >> sh) as u64;
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    // extsw
                    986 => {
                        let res = i64::from(state.gpr[rt] as i32) as u64;
                        state.gpr[ra] = res;
                        if rc {
                            update_cr0(state, res);
                        }
                    }
                    _ => return Ok(StepOutcome::Unimplemented(insn)),
                }
                state.pc = next_pc;
            }
            // lwz
            32 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = ea_base(state, ra, d)?;
                state.gpr[rt] = u64::from(mem.read_u32(addr)?);
                state.pc = next_pc;
            }
            // lwzu
            33 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = state.gpr[ra].wrapping_add(d as u64);
                state.gpr[rt] = u64::from(mem.read_u32(ea_to_u32(addr)?)?);
                state.gpr[ra] = addr;
                state.pc = next_pc;
            }
            // lbz
            34 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = ea_base(state, ra, d)?;
                state.gpr[rt] = u64::from(mem.read_u8(addr)?);
                state.pc = next_pc;
            }
            // stw
            36 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = ea_base(state, ra, d)?;
                mem.write_u32(addr, state.gpr[rs] as u32)?;
                state.pc = next_pc;
            }
            // stwu
            37 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = state.gpr[ra].wrapping_add(d as u64);
                mem.write_u32(ea_to_u32(addr)?, state.gpr[rs] as u32)?;
                state.gpr[ra] = addr;
                state.pc = next_pc;
            }
            // stb
            38 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = ea_base(state, ra, d)?;
                mem.write_u8(addr, state.gpr[rs] as u8)?;
                state.pc = next_pc;
            }
            // lhz
            40 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = ea_base(state, ra, d)?;
                state.gpr[rt] = u64::from(mem.read_u16(addr)?);
                state.pc = next_pc;
            }
            // sth
            44 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let d = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i64;
                let addr = ea_base(state, ra, d)?;
                mem.write_u16(addr, state.gpr[rs] as u16)?;
                state.pc = next_pc;
            }
            // ld / ldu (DS-form)
            58 => {
                let rt = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let ds = sign_extend(u64::from(bits(insn, 16, 29)) << 2, 16) as i64;
                let xo = bits(insn, 30, 31);
                match xo {
                    0 => {
                        let addr = ea_base(state, ra, ds)?;
                        state.gpr[rt] = mem.read_u64(addr)?;
                    }
                    1 => {
                        let addr = state.gpr[ra].wrapping_add(ds as u64);
                        state.gpr[rt] = mem.read_u64(ea_to_u32(addr)?)?;
                        state.gpr[ra] = addr;
                    }
                    _ => return Ok(StepOutcome::Unimplemented(insn)),
                }
                state.pc = next_pc;
            }
            // std / stdu (DS-form)
            62 => {
                let rs = bits(insn, 6, 10) as usize;
                let ra = bits(insn, 11, 15) as usize;
                let ds = sign_extend(u64::from(bits(insn, 16, 29)) << 2, 16) as i64;
                let xo = bits(insn, 30, 31);
                match xo {
                    0 => {
                        let addr = ea_base(state, ra, ds)?;
                        mem.write_u64(addr, state.gpr[rs])?;
                    }
                    1 => {
                        let addr = state.gpr[ra].wrapping_add(ds as u64);
                        mem.write_u64(ea_to_u32(addr)?, state.gpr[rs])?;
                        state.gpr[ra] = addr;
                    }
                    _ => return Ok(StepOutcome::Unimplemented(insn)),
                }
                state.pc = next_pc;
            }
            _ => return Ok(StepOutcome::Unimplemented(insn)),
        }

        Ok(StepOutcome::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::{MemoryBus, PAGE_SIZE};

    #[test]
    fn test_arithmetic_loop_and_memory_store() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        let prog: [u32; 10] = [
            0x3860_0000, // li r3, 0
            0x3880_0001, // li r4, 1
            0x38A0_0005, // li r5, 5
            0x7C63_2214, // add r3, r3, r4
            0x3884_0001, // addi r4, r4, 1
            0x7C04_2800, // cmpw cr0, r4, r5
            0x4081_FFF4, // ble loop (-12 bytes)
            0x3CC0_2000, // lis r6, 0x2000
            0x9066_1000, // stw r3, 0x1000(r6)
            0x4400_0002, // sc
        ];
        for (i, insn) in prog.iter().enumerate() {
            mem.write_u32(0x2000_0000 + (i as u32) * 4, *insn).unwrap();
        }
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        let mut interp = PpuInterpreter;
        let mut outcome = StepOutcome::Continue;
        for _ in 0..100 {
            outcome = interp.step(&mut state, &mem).unwrap();
            if outcome != StepOutcome::Continue {
                break;
            }
        }
        assert_eq!(outcome, StepOutcome::Syscall);
        assert_eq!(state.gpr[3], 15);
        assert_eq!(mem.read_u32(0x2000_1000).unwrap(), 15);
    }

    #[test]
    fn test_unimplemented_opcode_returns_outcome() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0000, 0x0000_0000).unwrap();
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        let mut interp = PpuInterpreter;
        let outcome = interp.step(&mut state, &mem).unwrap();
        assert_eq!(outcome, StepOutcome::Unimplemented(0x0000_0000));
        assert_eq!(state.pc, 0x2000_0000);
    }

    #[test]
    fn test_bl_blr_and_lwarx_stwcx() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0100, 10).unwrap();
        // 0x2000_0000: bl +8 (to 0x2000_0008) -> 0x4800_0009
        // 0x2000_0004: sc                       -> 0x4400_0002
        // 0x2000_0008: lwarx r3, 0, r4          -> (31<<26)|(3<<21)|(0<<16)|(4<<11)|(20<<1)
        // 0x2000_000C: addi r3, r3, 7           -> 0x3863_0007
        // 0x2000_0010: stwcx. r3, 0, r4         -> (31<<26)|(3<<21)|(0<<16)|(4<<11)|(150<<1)|1
        // 0x2000_0014: blr                      -> 0x4E80_0020
        let lwarx = (31u32 << 26) | (3 << 21) | (4 << 11) | (20 << 1);
        let stwcx = (31u32 << 26) | (3 << 21) | (4 << 11) | (150 << 1) | 1;
        let prog = [0x4800_0009, 0x4400_0002, lwarx, 0x3863_0007, stwcx, 0x4E80_0020];
        for (i, insn) in prog.iter().enumerate() {
            mem.write_u32(0x2000_0000 + (i as u32) * 4, *insn).unwrap();
        }
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        state.gpr[4] = 0x2000_0100;
        let mut interp = PpuInterpreter;
        let mut outcome = StepOutcome::Continue;
        for _ in 0..20 {
            outcome = interp.step(&mut state, &mem).unwrap();
            if outcome != StepOutcome::Continue {
                break;
            }
        }
        assert_eq!(outcome, StepOutcome::Syscall);
        assert_eq!(mem.read_u32(0x2000_0100).unwrap(), 17);
        assert!(state.cr_bit(2)); // CR0[EQ] set on stwcx. success
    }

    #[test]
    fn test_rlwinm_wrap_mask_preserves_upper_32_bits() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        // rlwinm r4, r3, 0, 28, 3 (MB=28 > ME=3): lower mask = 0xF000_000F, upper 32 bits = rot
        let rlwinm = (21u32 << 26) | (3 << 21) | (4 << 16) | (0 << 11) | (28 << 6) | (3 << 1);
        mem.write_u32(0x2000_0000, rlwinm).unwrap();
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        state.gpr[3] = 0x0000_0000_1234_5678;
        let mut interp = PpuInterpreter;
        interp.step(&mut state, &mem).unwrap();
        assert_eq!(state.gpr[4], 0x1234_5678_1000_0008);
    }

    #[test]
    fn test_divw_record_sets_cr0_lt_for_negative_quotient() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        // divw. r5, r3, r4 (op=31, xo=491, Rc=1)
        let divw_dot = (31u32 << 26) | (5 << 21) | (3 << 16) | (4 << 11) | (491 << 1) | 1;
        mem.write_u32(0x2000_0000, divw_dot).unwrap();
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        state.gpr[3] = (-10i32) as u32 as u64;
        state.gpr[4] = 3;
        let mut interp = PpuInterpreter;
        interp.step(&mut state, &mem).unwrap();
        assert_eq!(state.gpr[5] as i32, -3);
        assert!(state.cr_bit(0), "CR0[LT] must be set for negative quotient");
        assert!(!state.cr_bit(1), "CR0[GT] must be clear for negative quotient");
    }

    #[test]
    fn test_high_64bit_ea_does_not_alias_low_4gb() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0000, 0x8064_0000).unwrap(); // lwz r3, 0(r4)
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        state.gpr[4] = 0x0000_0001_2000_0000; // above 4 GiB
        let mut interp = PpuInterpreter;
        assert!(interp.step(&mut state, &mem).is_err());
    }
}
