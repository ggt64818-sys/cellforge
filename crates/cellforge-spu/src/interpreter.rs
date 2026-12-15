//! Cell SPU 128-bit SIMD instruction decoder and interpreter.

use cellforge_memory::{MemoryBus, MemoryError};

use crate::mfc;
use crate::state::{SpuThreadState, SPU_LS_MASK};
use crate::{SpuBackend, SpuStepOutcome};

pub struct SpuInterpreter;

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
fn sext(val: u32, width: u32) -> i32 {
    let shift = 32 - width;
    ((val << shift) as i32) >> shift
}

impl SpuBackend for SpuInterpreter {
    fn step(
        &mut self,
        state: &mut SpuThreadState,
        mem: &MemoryBus,
    ) -> Result<SpuStepOutcome, MemoryError> {
        if state.stopped {
            return Ok(SpuStepOutcome::Stop(state.stop_code));
        }
        let pc = state.pc & SPU_LS_MASK & !3;
        let insn = state.ls_read_u32(pc);
        let next_pc = (pc.wrapping_add(4)) & SPU_LS_MASK;

        // 1. Check 4-bit RRR-form opcodes first (bits 0..3)
        let op4 = bits(insn, 0, 3);
        match op4 {
            // mpya (0xC), fnms (0xD), fma (0xE), fms (0xF)
            0xC | 0xD | 0xE | 0xF => {
                let rt = bits(insn, 4, 10) as usize;
                let rb = bits(insn, 11, 17) as usize;
                let ra = bits(insn, 18, 24) as usize;
                let rc = bits(insn, 25, 31) as usize;
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                let c = state.gpr[rc];
                state.gpr[rt] = match op4 {
                    0xC => [
                        ((a[0] as i16 as i32).wrapping_mul(b[0] as i16 as i32)).wrapping_add(c[0] as i32) as u32,
                        ((a[1] as i16 as i32).wrapping_mul(b[1] as i16 as i32)).wrapping_add(c[1] as i32) as u32,
                        ((a[2] as i16 as i32).wrapping_mul(b[2] as i16 as i32)).wrapping_add(c[2] as i32) as u32,
                        ((a[3] as i16 as i32).wrapping_mul(b[3] as i16 as i32)).wrapping_add(c[3] as i32) as u32,
                    ],
                    0xD => std::array::from_fn(|i| {
                        (-(f32::from_bits(a[i]).mul_add(f32::from_bits(b[i]), -f32::from_bits(c[i])))).to_bits()
                    }),
                    0xE => std::array::from_fn(|i| {
                        f32::from_bits(a[i]).mul_add(f32::from_bits(b[i]), f32::from_bits(c[i])).to_bits()
                    }),
                    0xF => std::array::from_fn(|i| {
                        f32::from_bits(a[i]).mul_add(f32::from_bits(b[i]), -f32::from_bits(c[i])).to_bits()
                    }),
                    _ => unreachable!(),
                };
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            _ => {}
        }

        // 2. Check 7-bit RI18-form (`ila` = 0x21)
        let op7 = bits(insn, 0, 6);
        if op7 == 0x21 {
            let i18 = bits(insn, 7, 24);
            let rt = bits(insn, 25, 31) as usize;
            state.gpr[rt] = [i18; 4];
            state.pc = next_pc;
            return Ok(SpuStepOutcome::Continue);
        }

        // 3. Check 8-bit RI10-form (bits 0..7)
        let op8 = bits(insn, 0, 7);
        let i10 = sext(bits(insn, 8, 17), 10);
        let ra = bits(insn, 18, 24) as usize;
        let rt = bits(insn, 25, 31) as usize;
        match op8 {
            // sfi
            0x0C => {
                let a = state.gpr[ra];
                state.gpr[rt] = [
                    (i10 as u32).wrapping_sub(a[0]),
                    (i10 as u32).wrapping_sub(a[1]),
                    (i10 as u32).wrapping_sub(a[2]),
                    (i10 as u32).wrapping_sub(a[3]),
                ];
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // ai
            0x1C => {
                let a = state.gpr[ra];
                state.gpr[rt] = [
                    a[0].wrapping_add(i10 as u32),
                    a[1].wrapping_add(i10 as u32),
                    a[2].wrapping_add(i10 as u32),
                    a[3].wrapping_add(i10 as u32),
                ];
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // stqd
            0x24 => {
                let ea = state.gpr[ra][0].wrapping_add((i10 << 4) as u32);
                state.ls_write_qword(ea, state.gpr[rt]);
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // lqd
            0x34 => {
                let ea = state.gpr[ra][0].wrapping_add((i10 << 4) as u32);
                state.gpr[rt] = state.ls_read_qword(ea);
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // cgti
            0x4C => {
                let a = state.gpr[ra];
                state.gpr[rt] = std::array::from_fn(|i| {
                    if (a[i] as i32) > i10 { u32::MAX } else { 0 }
                });
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // ceqi
            0x7C => {
                let a = state.gpr[ra];
                state.gpr[rt] = std::array::from_fn(|i| {
                    if (a[i] as i32) == i10 { u32::MAX } else { 0 }
                });
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            _ => {}
        }

        // 4. Check 9-bit RI16-form (bits 0..8)
        let op9 = bits(insn, 0, 8);
        let i16_u = bits(insn, 9, 24);
        let i16_s = sext(i16_u, 16);
        match op9 {
            // brz
            0x040 => {
                state.pc = if state.gpr[rt][0] == 0 {
                    pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3
                } else {
                    next_pc
                };
                return Ok(SpuStepOutcome::Continue);
            }
            // stqa
            0x041 => {
                let ea = (i16_s << 2) as u32;
                state.ls_write_qword(ea, state.gpr[rt]);
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // brnz
            0x042 => {
                state.pc = if state.gpr[rt][0] != 0 {
                    pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3
                } else {
                    next_pc
                };
                return Ok(SpuStepOutcome::Continue);
            }
            // bra
            0x060 => {
                state.pc = ((i16_s << 2) as u32) & SPU_LS_MASK & !3;
                return Ok(SpuStepOutcome::Continue);
            }
            // lqa
            0x061 => {
                let ea = (i16_s << 2) as u32;
                state.gpr[rt] = state.ls_read_qword(ea);
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // br
            0x064 => {
                state.pc = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
                return Ok(SpuStepOutcome::Continue);
            }
            // brsl
            0x066 => {
                state.gpr[rt] = [next_pc, 0, 0, 0];
                state.pc = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
                return Ok(SpuStepOutcome::Continue);
            }
            // il
            0x081 => {
                state.gpr[rt] = [i16_s as u32; 4];
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // ilhu
            0x082 => {
                state.gpr[rt] = [i16_u << 16; 4];
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // ilh
            0x083 => {
                let w = (i16_u << 16) | i16_u;
                state.gpr[rt] = [w; 4];
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            // iohl
            0x0C1 => {
                let t = state.gpr[rt];
                state.gpr[rt] = [t[0] | i16_u, t[1] | i16_u, t[2] | i16_u, t[3] | i16_u];
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            _ => {}
        }

        // 5. Check 11-bit RR-form (bits 0..10)
        let op11 = bits(insn, 0, 10);
        let rb = bits(insn, 11, 17) as usize;
        match op11 {
            // stop
            0x000 => {
                let code = insn & 0x3FFF;
                state.stopped = true;
                state.stop_code = code;
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Stop(code));
            }
            // lnop / nop
            0x001 | 0x201 => {}
            // rdch
            0x00D => {
                let v = mfc::read_channel(state, ra as u32);
                state.gpr[rt] = [v, 0, 0, 0];
            }
            // rchcnt
            0x00F => {
                let v = mfc::read_channel_count(state, ra as u32);
                state.gpr[rt] = [v, 0, 0, 0];
            }
            // wrch
            0x10D => {
                let v = state.gpr[rt][0];
                mfc::write_channel(state, mem, ra as u32, v)?;
            }
            // sf
            0x040 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| b[i].wrapping_sub(a[i]));
            }
            // or
            0x041 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| a[i] | b[i]);
            }
            // rotm
            0x059 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    let sh = (0u32.wrapping_sub(b[i])) & 0x3F;
                    if sh >= 32 { 0 } else { a[i] >> sh }
                });
            }
            // shl
            0x05B => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    let sh = b[i] & 0x3F;
                    if sh >= 32 { 0 } else { a[i] << sh }
                });
            }
            // a
            0x0C0 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| a[i].wrapping_add(b[i]));
            }
            // and
            0x0C1 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| a[i] & b[i]);
            }
            // stqx
            0x144 => {
                let ea = state.gpr[ra][0].wrapping_add(state.gpr[rb][0]);
                state.ls_write_qword(ea, state.gpr[rt]);
            }
            // bi
            0x1A8 => {
                state.pc = state.gpr[ra][0] & SPU_LS_MASK & !3;
                return Ok(SpuStepOutcome::Continue);
            }
            // lqx
            0x1C4 => {
                let ea = state.gpr[ra][0].wrapping_add(state.gpr[rb][0]);
                state.gpr[rt] = state.ls_read_qword(ea);
            }
            // cgt
            0x240 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    if (a[i] as i32) > (b[i] as i32) { u32::MAX } else { 0 }
                });
            }
            // xor
            0x241 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| a[i] ^ b[i]);
            }
            // fa
            0x2C4 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    (f32::from_bits(a[i]) + f32::from_bits(b[i])).to_bits()
                });
            }
            // fs
            0x2C5 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    (f32::from_bits(a[i]) - f32::from_bits(b[i])).to_bits()
                });
            }
            // fm
            0x2C6 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    (f32::from_bits(a[i]) * f32::from_bits(b[i])).to_bits()
                });
            }
            // ceq
            0x3C0 => {
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                state.gpr[rt] = std::array::from_fn(|i| {
                    if a[i] == b[i] { u32::MAX } else { 0 }
                });
            }
            _ => return Ok(SpuStepOutcome::Unimplemented(insn)),
        }

        state.pc = next_pc;
        Ok(SpuStepOutcome::Continue)
    }
}
