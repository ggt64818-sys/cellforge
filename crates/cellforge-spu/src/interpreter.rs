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

impl SpuInterpreter {
    /// Tight in-crate SPU execution loop avoiding cross-crate dispatch overhead per instruction.
    /// When `stop_on_audio_pair` is true, stops 512 instructions after two `cellAudio` DMA puts
    /// (one full 512-sample Sony MultiStream mix pair + post-DMA bookkeeping).
    pub fn run_batch(
        &mut self,
        state: &mut SpuThreadState,
        mem: &MemoryBus,
        max_steps: usize,
        stop_on_audio_pair: bool,
    ) -> Result<(u64, SpuStepOutcome), MemoryError> {
        let mut ran = 0u64;
        let mut post_put_steps = 0usize;
        for _ in 0..max_steps {
            ran += 1;
            match self.step_inline(state, mem)? {
                SpuStepOutcome::Continue => {
                    if stop_on_audio_pair && state.audio_dma_puts >= 2 {
                        post_put_steps += 1;
                        if post_put_steps >= 4096 {
                            return Ok((ran, SpuStepOutcome::Continue));
                        }
                    }
                }
                other => return Ok((ran, other)),
            }
        }
        Ok((ran, SpuStepOutcome::Continue))
    }

    #[inline(always)]
    fn step_inline(
        &mut self,
        state: &mut SpuThreadState,
        mem: &MemoryBus,
    ) -> Result<SpuStepOutcome, MemoryError> {
        if state.stopped {
            return Ok(SpuStepOutcome::Stop(state.stop_code));
        }
        if state.interrupts_enabled && (state.event_stat & state.event_mask) != 0 {
            state.srr0 = state.pc & SPU_LS_MASK & !3;
            state.interrupts_enabled = false;
            state.pc = 0;
        }
        let pc = state.pc & SPU_LS_MASK & !3;
        let insn = state.ls_read_u32(pc);
        let next_pc = (pc.wrapping_add(4)) & SPU_LS_MASK;

        // 1. Check 4-bit RRR-form opcodes first (bits 0..3)
        let op4 = bits(insn, 0, 3);
        match op4 {
            // selb (0x8), shufb (0xB), mpya (0xC), fnms (0xD), fma (0xE), fms (0xF)
            0x8 | 0xB | 0xC | 0xD | 0xE | 0xF => {
                let rt = bits(insn, 4, 10) as usize;
                let rb = bits(insn, 11, 17) as usize;
                let ra = bits(insn, 18, 24) as usize;
                let rc = bits(insn, 25, 31) as usize;
                let a = state.gpr[ra];
                let b = state.gpr[rb];
                let c = state.gpr[rc];
                state.gpr[rt] = match op4 {
                    0x8 => std::array::from_fn(|i| (a[i] & !c[i]) | (b[i] & c[i])),
                    0xB => spu_shufb(a, b, c),
                    0xC => [
                        ((a[0] as i16 as i32).wrapping_mul(b[0] as i16 as i32)).wrapping_add(c[0] as i32) as u32,
                        ((a[1] as i16 as i32).wrapping_mul(b[1] as i16 as i32)).wrapping_add(c[1] as i32) as u32,
                        ((a[2] as i16 as i32).wrapping_mul(b[2] as i16 as i32)).wrapping_add(c[2] as i32) as u32,
                        ((a[3] as i16 as i32).wrapping_mul(b[3] as i16 as i32)).wrapping_add(c[3] as i32) as u32,
                    ],
                    0xD => [
                        (f32::from_bits(c[0]) - f32::from_bits(a[0]) * f32::from_bits(b[0])).to_bits(),
                        (f32::from_bits(c[1]) - f32::from_bits(a[1]) * f32::from_bits(b[1])).to_bits(),
                        (f32::from_bits(c[2]) - f32::from_bits(a[2]) * f32::from_bits(b[2])).to_bits(),
                        (f32::from_bits(c[3]) - f32::from_bits(a[3]) * f32::from_bits(b[3])).to_bits(),
                    ],
                    0xE => [
                        (f32::from_bits(a[0]) * f32::from_bits(b[0]) + f32::from_bits(c[0])).to_bits(),
                        (f32::from_bits(a[1]) * f32::from_bits(b[1]) + f32::from_bits(c[1])).to_bits(),
                        (f32::from_bits(a[2]) * f32::from_bits(b[2]) + f32::from_bits(c[2])).to_bits(),
                        (f32::from_bits(a[3]) * f32::from_bits(b[3]) + f32::from_bits(c[3])).to_bits(),
                    ],
                    0xF => [
                        (f32::from_bits(a[0]) * f32::from_bits(b[0]) - f32::from_bits(c[0])).to_bits(),
                        (f32::from_bits(a[1]) * f32::from_bits(b[1]) - f32::from_bits(c[1])).to_bits(),
                        (f32::from_bits(a[2]) * f32::from_bits(b[2]) - f32::from_bits(c[2])).to_bits(),
                        (f32::from_bits(a[3]) * f32::from_bits(b[3]) - f32::from_bits(c[3])).to_bits(),
                    ],
                    _ => unreachable!(),
                };
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Continue);
            }
            _ => {}
        }

        // 2. Check 7-bit forms (`ila` = 0x21, `hbra`/`hbrr` = 0x08/0x09 hint no-ops)
        let op7 = bits(insn, 0, 6);
        if op7 == 0x21 {
            let i18 = bits(insn, 7, 24);
            let rt = bits(insn, 25, 31) as usize;
            state.gpr[rt] = [i18; 4];
            state.pc = next_pc;
            return Ok(SpuStepOutcome::Continue);
        }
        if op7 == 0x08 || op7 == 0x09 {
            state.pc = next_pc;
            return Ok(SpuStepOutcome::Continue);
        }

        // 3. Check 8-bit RI10-form (bits 0..7)
        let op8 = bits(insn, 0, 7);
        let i10 = sext(bits(insn, 8, 17), 10);
        let ra = bits(insn, 18, 24) as usize;
        let rt = bits(insn, 25, 31) as usize;
        match op8 {
            0x04 | 0x05 | 0x06 | 0x0D | 0x14 | 0x15 | 0x16 | 0x1D | 0x44 | 0x45 | 0x46 | 0x4D
            | 0x4E | 0x4F | 0x5C | 0x5D | 0x5E | 0x5F | 0x74 | 0x75 | 0x7D | 0x7E | 0x7F => {
                return exec_ri10_ext(op8, i10, ra, rt, pc, next_pc, state);
            }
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
                state.mark_ls_dma_dirty((ea & SPU_LS_MASK & !15) as usize, 16);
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
            // bi (with optional D=bit19 / E=bit18 interrupt flags)
            0x1A8 => {
                if (insn & 0x0008_0000) != 0 {
                    state.interrupts_enabled = false;
                } else if (insn & 0x0004_0000) != 0 {
                    state.interrupts_enabled = true;
                }
                state.pc = state.gpr[ra][0] & SPU_LS_MASK & !3;
                return Ok(SpuStepOutcome::Continue);
            }
            // iret (interrupt return via SRR0)
            0x1AA => {
                if (insn & 0x0008_0000) != 0 {
                    state.interrupts_enabled = false;
                } else if (insn & 0x0004_0000) != 0 {
                    state.interrupts_enabled = true;
                }
                state.pc = state.srr0 & SPU_LS_MASK & !3;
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
            _ => {
                if let Some(outcome) = exec_ext(insn, pc, next_pc, state) {
                    return Ok(outcome);
                }
                return Ok(SpuStepOutcome::Unimplemented(insn));
            }
        }

        state.pc = next_pc;
        Ok(SpuStepOutcome::Continue)
    }
}

impl SpuBackend for SpuInterpreter {
    #[inline]
    fn step(
        &mut self,
        state: &mut SpuThreadState,
        mem: &MemoryBus,
    ) -> Result<SpuStepOutcome, MemoryError> {
        self.step_inline(state, mem)
    }
}

#[inline]
fn gpr_to_bytes(v: [u32; 4]) -> [u8; 16] {
    let mut b = [0u8; 16];
    for i in 0..4 {
        b[i * 4..i * 4 + 4].copy_from_slice(&v[i].to_be_bytes());
    }
    b
}

#[inline]
fn bytes_to_gpr(b: [u8; 16]) -> [u32; 4] {
    [
        u32::from_be_bytes(b[0..4].try_into().unwrap()),
        u32::from_be_bytes(b[4..8].try_into().unwrap()),
        u32::from_be_bytes(b[8..12].try_into().unwrap()),
        u32::from_be_bytes(b[12..16].try_into().unwrap()),
    ]
}

#[inline]
fn map_halfwords(v: [u32; 4], mut f: impl FnMut(u16) -> u16) -> [u32; 4] {
    std::array::from_fn(|i| {
        let hi = f((v[i] >> 16) as u16) as u32;
        let lo = f(v[i] as u16) as u32;
        (hi << 16) | lo
    })
}

#[inline]
fn map_bytes(v: [u32; 4], mut f: impl FnMut(u8) -> u8) -> [u32; 4] {
    let b = gpr_to_bytes(v);
    let out: [u8; 16] = std::array::from_fn(|i| f(b[i]));
    bytes_to_gpr(out)
}

fn spu_shufb(a: [u32; 4], b: [u32; 4], c: [u32; 4]) -> [u32; 4] {
    let ab_hi = gpr_to_bytes(a);
    let ab_lo = gpr_to_bytes(b);
    let cb = gpr_to_bytes(c);
    let out: [u8; 16] = std::array::from_fn(|k| {
        let x = cb[k];
        if (x & 0x80) == 0 {
            let idx = (x & 0x1F) as usize;
            if idx < 16 { ab_hi[idx] } else { ab_lo[idx - 16] }
        } else if (x & 0xE0) == 0xC0 {
            0xFF
        } else if (x & 0xE0) == 0xE0 {
            0x80
        } else {
            0x00
        }
    });
    bytes_to_gpr(out)
}

fn exec_ri10_ext(
    op8: u32,
    i10: i32,
    ra: usize,
    rt: usize,
    _pc: u32,
    next_pc: u32,
    state: &mut SpuThreadState,
) -> Result<SpuStepOutcome, MemoryError> {
    let a = state.gpr[ra];
    let u32_imm = i10 as u32;
    let h16_imm = i10 as i16 as u16;
    let b8_imm = i10 as u8;
    match op8 {
        0x04 => state.gpr[rt] = std::array::from_fn(|i| a[i] | u32_imm),
        0x05 => state.gpr[rt] = map_halfwords(a, |h| h | h16_imm),
        0x06 => state.gpr[rt] = map_bytes(a, |x| x | b8_imm),
        0x0D => state.gpr[rt] = map_halfwords(a, |h| h16_imm.wrapping_sub(h)),
        0x14 => state.gpr[rt] = std::array::from_fn(|i| a[i] & u32_imm),
        0x15 => state.gpr[rt] = map_halfwords(a, |h| h & h16_imm),
        0x16 => state.gpr[rt] = map_bytes(a, |x| x & b8_imm),
        0x1D => state.gpr[rt] = map_halfwords(a, |h| h.wrapping_add(h16_imm)),
        0x44 => state.gpr[rt] = std::array::from_fn(|i| a[i] ^ u32_imm),
        0x45 => state.gpr[rt] = map_halfwords(a, |h| h ^ h16_imm),
        0x46 => state.gpr[rt] = map_bytes(a, |x| x ^ b8_imm),
        0x4D => {
            state.gpr[rt] = map_halfwords(a, |h| {
                if (h as i16) > (i10 as i16) { u16::MAX } else { 0 }
            });
        }
        0x4E => {
            state.gpr[rt] = map_bytes(a, |x| {
                if (x as i8) > (i10 as i8) { u8::MAX } else { 0 }
            });
        }
        0x4F => {
            if (a[0] as i32) > i10 {
                state.stopped = true;
                state.stop_code = 0x3FFF;
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Stop(0x3FFF));
            }
        }
        0x5C => {
            state.gpr[rt] = std::array::from_fn(|i| if a[i] > u32_imm { u32::MAX } else { 0 });
        }
        0x5D => state.gpr[rt] = map_halfwords(a, |h| if h > h16_imm { u16::MAX } else { 0 }),
        0x5E => state.gpr[rt] = map_bytes(a, |x| if x > b8_imm { u8::MAX } else { 0 }),
        0x5F => {
            if a[0] > u32_imm {
                state.stopped = true;
                state.stop_code = 0x3FFF;
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Stop(0x3FFF));
            }
        }
        0x74 => {
            state.gpr[rt] =
                std::array::from_fn(|i| ((a[i] as i16 as i32).wrapping_mul(i10)) as u32);
        }
        0x75 => {
            let imm_u16 = h16_imm as u32;
            state.gpr[rt] = std::array::from_fn(|i| (a[i] & 0xFFFF).wrapping_mul(imm_u16));
        }
        0x7D => state.gpr[rt] = map_halfwords(a, |h| if h == h16_imm { u16::MAX } else { 0 }),
        0x7E => state.gpr[rt] = map_bytes(a, |x| if x == b8_imm { u8::MAX } else { 0 }),
        0x7F => {
            if a[0] == u32_imm {
                state.stopped = true;
                state.stop_code = 0x3FFF;
                state.pc = next_pc;
                return Ok(SpuStepOutcome::Stop(0x3FFF));
            }
        }
        _ => return Ok(SpuStepOutcome::Unimplemented((op8 << 24) | (ra as u32) << 7 | rt as u32)),
    }
    state.pc = next_pc;
    Ok(SpuStepOutcome::Continue)
}

fn gen_ctrl_ins(t: usize, size: usize) -> [u32; 4] {
    let mut pat: [u8; 16] = std::array::from_fn(|i| 0x10 + i as u8);
    let aligned_t = (t & 0xF) & !(size - 1);
    let src_start = if size == 8 { 0 } else { 4 - size };
    for k in 0..size {
        pat[aligned_t + k] = (src_start + k) as u8;
    }
    bytes_to_gpr(pat)
}

#[inline]
fn spu_rotq_bytes(a: [u32; 4], shift_left: usize) -> [u32; 4] {
    let b = gpr_to_bytes(a);
    let s = shift_left & 15;
    let out: [u8; 16] = std::array::from_fn(|i| b[(i + s) & 15]);
    bytes_to_gpr(out)
}

#[inline]
fn spu_shlq_bytes(a: [u32; 4], shift_left: usize) -> [u32; 4] {
    if shift_left >= 16 {
        return [0; 4];
    }
    let b = gpr_to_bytes(a);
    let out: [u8; 16] = std::array::from_fn(|i| if i + shift_left < 16 { b[i + shift_left] } else { 0 });
    bytes_to_gpr(out)
}

#[inline]
fn spu_rotqm_bytes(a: [u32; 4], shift_right: usize) -> [u32; 4] {
    if shift_right >= 16 {
        return [0; 4];
    }
    let b = gpr_to_bytes(a);
    let out: [u8; 16] = std::array::from_fn(|i| if i >= shift_right { b[i - shift_right] } else { 0 });
    bytes_to_gpr(out)
}

#[inline]
fn gpr_to_u128(a: [u32; 4]) -> u128 {
    u128::from_be_bytes(gpr_to_bytes(a))
}

#[inline]
fn u128_to_gpr(v: u128) -> [u32; 4] {
    bytes_to_gpr(v.to_be_bytes())
}

fn exec_ext(insn: u32, pc: u32, next_pc: u32, state: &mut SpuThreadState) -> Option<SpuStepOutcome> {
    let rt = bits(insn, 25, 31) as usize;
    let ra = bits(insn, 18, 24) as usize;
    let rb = bits(insn, 11, 17) as usize;

    // 1. 10-bit RI8 conversions (`cflts`, `cfltu`, `csflt`, `cuflt`)
    let op10 = bits(insn, 0, 9);
    if matches!(op10, 0x1D8 | 0x1D9 | 0x1DA | 0x1DB) {
        let i8_u = bits(insn, 10, 17) as i32;
        let a = state.gpr[ra];
        state.gpr[rt] = std::array::from_fn(|i| match op10 {
            0x1D8 => {
                let f = f32::from_bits(a[i]);
                if f.is_nan() {
                    0
                } else {
                    let s = (f as f64) * 2.0f64.powi(173 - i8_u);
                    if s >= (i32::MAX as f64) {
                        i32::MAX as u32
                    } else if s <= (i32::MIN as f64) {
                        i32::MIN as u32
                    } else {
                        (s as i32) as u32
                    }
                }
            }
            0x1D9 => {
                let f = f32::from_bits(a[i]);
                if f.is_nan() || f <= 0.0 {
                    0
                } else {
                    let s = (f as f64) * 2.0f64.powi(173 - i8_u);
                    if s >= (u32::MAX as f64) { u32::MAX } else { s as u32 }
                }
            }
            0x1DA => ((((a[i] as i32) as f64) * 2.0f64.powi(i8_u - 155)) as f32).to_bits(),
            0x1DB => (((a[i] as f64) * 2.0f64.powi(i8_u - 155)) as f32).to_bits(),
            _ => unreachable!(),
        });
        state.pc = next_pc;
        return Some(SpuStepOutcome::Continue);
    }

    // 2. Remaining 9-bit RI16 instructions
    let op9 = bits(insn, 0, 8);
    let i16_u = bits(insn, 9, 24);
    let i16_s = sext(i16_u, 16);
    match op9 {
        // brhz
        0x044 => {
            state.pc = if (state.gpr[rt][0] as u16) == 0 {
                pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3
            } else {
                next_pc
            };
            return Some(SpuStepOutcome::Continue);
        }
        // brhnz
        0x046 => {
            state.pc = if (state.gpr[rt][0] as u16) != 0 {
                pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3
            } else {
                next_pc
            };
            return Some(SpuStepOutcome::Continue);
        }
        // stqr
        0x047 => {
            let ea = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK;
            state.ls_write_qword(ea, state.gpr[rt]);
            state.pc = next_pc;
            return Some(SpuStepOutcome::Continue);
        }
        // brasl
        0x062 => {
            state.gpr[rt] = [next_pc, 0, 0, 0];
            state.pc = ((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            return Some(SpuStepOutcome::Continue);
        }
        // fsmbi
        0x065 => {
            let out: [u8; 16] = std::array::from_fn(|k| {
                if ((i16_u >> (15 - k)) & 1) != 0 { 0xFF } else { 0x00 }
            });
            state.gpr[rt] = bytes_to_gpr(out);
            state.pc = next_pc;
            return Some(SpuStepOutcome::Continue);
        }
        // lqr
        0x067 => {
            let ea = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK;
            state.gpr[rt] = state.ls_read_qword(ea);
            state.pc = next_pc;
            return Some(SpuStepOutcome::Continue);
        }
        _ => {}
    }

    // 3. Remaining 11-bit RR / RI7 / LBTI instructions
    let op11 = bits(insn, 0, 10);
    let a = state.gpr[ra];
    let b = state.gpr[rb];
    let i7_u = rb as u32;
    let hi16_i = |w: u32| ((w >> 16) as i16) as i32;
    let lo16_i = |w: u32| (w as i16) as i32;

    match op11 {
        // sync, dsync, stopd, hbr (hint)
        0x002 | 0x003 | 0x140 | 0x1AC => {
            if op11 == 0x140 {
                let code = insn & 0x3FFF;
                state.stopped = true;
                state.stop_code = code;
                state.pc = next_pc;
                return Some(SpuStepOutcome::Stop(code));
            }
        }
        // bisl (with optional D=bit19 / E=bit18 interrupt flags)
        0x1A9 => {
            if (insn & 0x0008_0000) != 0 {
                state.interrupts_enabled = false;
            } else if (insn & 0x0004_0000) != 0 {
                state.interrupts_enabled = true;
            }
            let target = a[0] & SPU_LS_MASK & !3;
            state.gpr[rt] = [next_pc, 0, 0, 0];
            state.pc = target;
            return Some(SpuStepOutcome::Continue);
        }
        // biz, binz, bihz, bihnz
        0x128 => {
            state.pc = if state.gpr[rt][0] == 0 { a[0] & SPU_LS_MASK & !3 } else { next_pc };
            return Some(SpuStepOutcome::Continue);
        }
        0x129 => {
            state.pc = if state.gpr[rt][0] != 0 { a[0] & SPU_LS_MASK & !3 } else { next_pc };
            return Some(SpuStepOutcome::Continue);
        }
        0x12A => {
            state.pc = if (state.gpr[rt][0] as u16) == 0 { a[0] & SPU_LS_MASK & !3 } else { next_pc };
            return Some(SpuStepOutcome::Continue);
        }
        0x12B => {
            state.pc = if (state.gpr[rt][0] as u16) != 0 { a[0] & SPU_LS_MASK & !3 } else { next_pc };
            return Some(SpuStepOutcome::Continue);
        }
        // bg, cg, sfh, nor, ah, nand
        0x042 => state.gpr[rt] = std::array::from_fn(|i| if b[i] >= a[i] { 1 } else { 0 }),
        0x0C2 => state.gpr[rt] = std::array::from_fn(|i| (((a[i] as u64) + (b[i] as u64)) >> 32) as u32),
        0x048 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = ((b[i] >> 16) as u16).wrapping_sub((a[i] >> 16) as u16) as u32;
                let lo = (b[i] as u16).wrapping_sub(a[i] as u16) as u32;
                (hi << 16) | lo
            });
        }
        0x049 => state.gpr[rt] = std::array::from_fn(|i| !(a[i] | b[i])),
        // absdb (0x053): 16x u8 absolute difference |a[k] - b[k]|
        0x053 => {
            let ab = gpr_to_bytes(a);
            let bb = gpr_to_bytes(b);
            state.gpr[rt] = bytes_to_gpr(std::array::from_fn(|k| ab[k].abs_diff(bb[k])));
        }
        // avgb (0x0D3): 16x u8 rounded average (a[k] + b[k] + 1) >> 1
        0x0D3 => {
            let ab = gpr_to_bytes(a);
            let bb = gpr_to_bytes(b);
            state.gpr[rt] = bytes_to_gpr(std::array::from_fn(|k| {
                ((u16::from(ab[k]) + u16::from(bb[k]) + 1) >> 1) as u8
            }));
        }
        0x0C8 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = ((a[i] >> 16) as u16).wrapping_add((b[i] >> 16) as u16) as u32;
                let lo = (a[i] as u16).wrapping_add(b[i] as u16) as u32;
                (hi << 16) | lo
            });
        }
        0x0C9 => state.gpr[rt] = std::array::from_fn(|i| !(a[i] & b[i])),
        // RR shifts/rotates: rot, rotma, roth, rothm, rotmah, shlh
        0x058 => state.gpr[rt] = std::array::from_fn(|i| a[i].rotate_left(b[i] & 0x1F)),
        0x05A => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let sh = 0u32.wrapping_sub(b[i]) & 0x3F;
                if sh >= 32 { ((a[i] as i32) >> 31) as u32 } else { ((a[i] as i32) >> sh) as u32 }
            });
        }
        0x05C => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = ((a[i] >> 16) as u16).rotate_left((b[i] >> 16) & 0x0F) as u32;
                let lo = (a[i] as u16).rotate_left(b[i] & 0x0F) as u32;
                (hi << 16) | lo
            });
        }
        0x05D => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let sh_h = 0u32.wrapping_sub(b[i] >> 16) & 0x1F;
                let sh_l = 0u32.wrapping_sub(b[i]) & 0x1F;
                let hi = if sh_h >= 16 { 0 } else { ((a[i] >> 16) as u16 >> sh_h) as u32 };
                let lo = if sh_l >= 16 { 0 } else { ((a[i] as u16) >> sh_l) as u32 };
                (hi << 16) | lo
            });
        }
        0x05E => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let sh_h = 0u32.wrapping_sub(b[i] >> 16) & 0x1F;
                let sh_l = 0u32.wrapping_sub(b[i]) & 0x1F;
                let hi_v = (a[i] >> 16) as i16;
                let lo_v = a[i] as i16;
                let hi = if sh_h >= 16 { (hi_v >> 15) as u16 as u32 } else { (hi_v >> sh_h) as u16 as u32 };
                let lo = if sh_l >= 16 { (lo_v >> 15) as u16 as u32 } else { (lo_v >> sh_l) as u16 as u32 };
                (hi << 16) | lo
            });
        }
        0x05F => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let sh_h = (b[i] >> 16) & 0x1F;
                let sh_l = b[i] & 0x1F;
                let hi = if sh_h >= 16 { 0 } else { ((a[i] >> 16) as u16).wrapping_shl(sh_h) as u32 };
                let lo = if sh_l >= 16 { 0 } else { (a[i] as u16).wrapping_shl(sh_l) as u32 };
                (hi << 16) | lo
            });
        }
        // RI7 shifts/rotates: roti, rotmi, rotmai, shli, rothi, rothmi, rotmahi, shlhi
        0x078 => {
            let sh = i7_u & 0x1F;
            state.gpr[rt] = std::array::from_fn(|i| a[i].rotate_left(sh));
        }
        0x079 => {
            let sh = 0u32.wrapping_sub(i7_u) & 0x3F;
            state.gpr[rt] = std::array::from_fn(|i| if sh >= 32 { 0 } else { a[i] >> sh });
        }
        0x07A => {
            let sh = 0u32.wrapping_sub(i7_u) & 0x3F;
            state.gpr[rt] = std::array::from_fn(|i| {
                if sh >= 32 { ((a[i] as i32) >> 31) as u32 } else { ((a[i] as i32) >> sh) as u32 }
            });
        }
        0x07B => {
            let sh = i7_u & 0x3F;
            state.gpr[rt] = std::array::from_fn(|i| if sh >= 32 { 0 } else { a[i] << sh });
        }
        0x07C => {
            let sh = i7_u & 0x0F;
            state.gpr[rt] = map_halfwords(a, |h| h.rotate_left(sh));
        }
        0x07D => {
            let sh = 0u32.wrapping_sub(i7_u) & 0x1F;
            state.gpr[rt] = map_halfwords(a, |h| if sh >= 16 { 0 } else { h >> sh });
        }
        0x07E => {
            let sh = 0u32.wrapping_sub(i7_u) & 0x1F;
            state.gpr[rt] = map_halfwords(a, |h| {
                let s = h as i16;
                (if sh >= 16 { s >> 15 } else { s >> sh }) as u16
            });
        }
        0x07F => {
            let sh = i7_u & 0x1F;
            state.gpr[rt] = map_halfwords(a, |h| if sh >= 16 { 0 } else { h << sh });
        }
        // gb, gbh, gbb, fsm, fsmh, fsmb, frest, frsqest
        0x1B0 => {
            let m = ((a[0] & 1) << 3) | ((a[1] & 1) << 2) | ((a[2] & 1) << 1) | (a[3] & 1);
            state.gpr[rt] = [m, 0, 0, 0];
        }
        0x1B1 => {
            let mut m = 0u32;
            for i in 0..4 {
                m = (m << 1) | ((a[i] >> 16) & 1);
                m = (m << 1) | (a[i] & 1);
            }
            state.gpr[rt] = [m, 0, 0, 0];
        }
        0x1B2 => {
            let b_arr = gpr_to_bytes(a);
            let mut m = 0u32;
            for byte in b_arr {
                m = (m << 1) | ((byte as u32) & 1);
            }
            state.gpr[rt] = [m, 0, 0, 0];
        }
        0x1B4 => {
            let m = a[0] & 0xF;
            state.gpr[rt] = std::array::from_fn(|i| if ((m >> (3 - i)) & 1) != 0 { u32::MAX } else { 0 });
        }
        0x1B5 => {
            let m = a[0] & 0xFF;
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = if ((m >> (7 - i * 2)) & 1) != 0 { 0xFFFF_0000 } else { 0 };
                let lo = if ((m >> (6 - i * 2)) & 1) != 0 { 0x0000_FFFF } else { 0 };
                hi | lo
            });
        }
        0x1B6 => {
            let m = a[0] & 0xFFFF;
            let out: [u8; 16] = std::array::from_fn(|k| if ((m >> (15 - k)) & 1) != 0 { 0xFF } else { 0 });
            state.gpr[rt] = bytes_to_gpr(out);
        }
        0x1B8 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let f = f32::from_bits(a[i]);
                (1.0f32 / f).to_bits()
            });
        }
        0x1B9 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let f = f32::from_bits(a[i]).abs();
                (1.0f32 / f.sqrt()).to_bits()
            });
        }
        // Quadword rotates & shifts + c*x / c*d / orx
        0x1CC => state.gpr[rt] = spu_rotq_bytes(a, ((b[0] >> 3) & 0xF) as usize),
        0x1CD => state.gpr[rt] = spu_rotqm_bytes(a, (0u32.wrapping_sub(b[0] >> 3) & 0x1F) as usize),
        0x1CF => state.gpr[rt] = spu_shlq_bytes(a, ((b[0] >> 3) & 0x1F) as usize),
        0x1D4 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(b[0]) as usize, 1),
        0x1D5 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(b[0]) as usize, 2),
        0x1D6 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(b[0]) as usize, 4),
        0x1D7 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(b[0]) as usize, 8),
        0x1D8 => state.gpr[rt] = u128_to_gpr(gpr_to_u128(a).rotate_left(b[0] & 7)),
        0x1D9 => {
            let sh = 0u32.wrapping_sub(b[0]) & 7;
            state.gpr[rt] = u128_to_gpr(gpr_to_u128(a) >> sh);
        }
        0x1DB => state.gpr[rt] = u128_to_gpr(gpr_to_u128(a) << (b[0] & 7)),
        0x1DC => state.gpr[rt] = spu_rotq_bytes(a, (b[0] & 0xF) as usize),
        0x1DD => state.gpr[rt] = spu_rotqm_bytes(a, (0u32.wrapping_sub(b[0]) & 0x1F) as usize),
        0x1DF => state.gpr[rt] = spu_shlq_bytes(a, (b[0] & 0x1F) as usize),
        0x1F0 => state.gpr[rt] = [a[0] | a[1] | a[2] | a[3], 0, 0, 0],
        0x1F4 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(i7_u) as usize, 1),
        0x1F5 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(i7_u) as usize, 2),
        0x1F6 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(i7_u) as usize, 4),
        0x1F7 => state.gpr[rt] = gen_ctrl_ins(a[0].wrapping_add(i7_u) as usize, 8),
        0x1F8 => state.gpr[rt] = u128_to_gpr(gpr_to_u128(a).rotate_left(i7_u & 7)),
        0x1F9 => {
            let sh = 0u32.wrapping_sub(i7_u) & 7;
            state.gpr[rt] = u128_to_gpr(gpr_to_u128(a) >> sh);
        }
        0x1FB => state.gpr[rt] = u128_to_gpr(gpr_to_u128(a) << (i7_u & 7)),
        0x1FC => state.gpr[rt] = spu_rotq_bytes(a, (i7_u & 0xF) as usize),
        0x1FD => state.gpr[rt] = spu_rotqm_bytes(a, (0u32.wrapping_sub(i7_u) & 0x1F) as usize),
        0x1FF => state.gpr[rt] = spu_shlq_bytes(a, (i7_u & 0x1F) as usize),
        // Int/Byte/Halfword/Sign-Ext/Popcnt/Compare/Trap
        0x248 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = if ((a[i] >> 16) as i16) > ((b[i] >> 16) as i16) { 0xFFFF_0000 } else { 0 };
                let lo = if (a[i] as i16) > (b[i] as i16) { 0x0000_FFFF } else { 0 };
                hi | lo
            });
        }
        0x249 => state.gpr[rt] = std::array::from_fn(|i| !(a[i] ^ b[i])),
        0x250 => {
            let ab = gpr_to_bytes(a);
            let bb = gpr_to_bytes(b);
            state.gpr[rt] = bytes_to_gpr(std::array::from_fn(|k| {
                if (ab[k] as i8) > (bb[k] as i8) { 0xFF } else { 0 }
            }));
        }
        0x253 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let sb: u32 = b[i].to_be_bytes().iter().map(|&x| x as u32).sum();
                let sa: u32 = a[i].to_be_bytes().iter().map(|&x| x as u32).sum();
                (sb << 16) | sa
            });
        }
        0x258 => {
            if (a[0] as i32) > (b[0] as i32) {
                state.stopped = true;
                state.stop_code = 0x3FFF;
                state.pc = next_pc;
                return Some(SpuStepOutcome::Stop(0x3FFF));
            }
        }
        0x2A5 => state.gpr[rt] = std::array::from_fn(|i| a[i].leading_zeros()),
        0x2A6 => {
            let d0 = (a[1] as i32) as i64;
            let d1 = (a[3] as i32) as i64;
            state.gpr[rt] = [(d0 >> 32) as u32, d0 as u32, (d1 >> 32) as u32, d1 as u32];
        }
        0x2AE => state.gpr[rt] = std::array::from_fn(|i| ((a[i] as i16) as i32) as u32),
        0x2B4 => state.gpr[rt] = map_bytes(a, |x| x.count_ones() as u8),
        0x2B6 => state.gpr[rt] = map_halfwords(a, |h| ((h as i8) as i16) as u16),
        0x2C0 => state.gpr[rt] = std::array::from_fn(|i| if a[i] > b[i] { u32::MAX } else { 0 }),
        0x2C1 => state.gpr[rt] = std::array::from_fn(|i| a[i] & !b[i]),
        // Cell SPU extended-range single-precision float compare (no NaN/Inf; exp=0xFF is largest finite; denormals -> 0).
        0x2C2 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                if spu_f32_key(a[i]) > spu_f32_key(b[i]) { u32::MAX } else { 0 }
            });
        }
        // Double-precision FPD: dfcgt(0x2C3), dfcmgt(0x2CB), dfa(0x2CC), dfs(0x2CD), dfm(0x2CE),
        // dfma(0x35C), dfms(0x35D), dfnms(0x35E), dfnma(0x35F), fesd(0x3B8), frds(0x3B9),
        // dfceq(0x3C3), dfcmeq(0x3CB)
        0x2C3 | 0x2CB | 0x3C3 | 0x3CB => {
            let a0 = f64::from_bits((u64::from(a[0]) << 32) | u64::from(a[1]));
            let a1 = f64::from_bits((u64::from(a[2]) << 32) | u64::from(a[3]));
            let b0 = f64::from_bits((u64::from(b[0]) << 32) | u64::from(b[1]));
            let b1 = f64::from_bits((u64::from(b[2]) << 32) | u64::from(b[3]));
            let cmp = |x: f64, y: f64| -> u32 {
                let ok = match op11 {
                    0x2C3 => x > y,
                    0x2CB => x.abs() > y.abs(),
                    0x3C3 => x == y,
                    0x3CB => x.abs() == y.abs(),
                    _ => false,
                };
                if ok { u32::MAX } else { 0 }
            };
            let m0 = cmp(a0, b0);
            let m1 = cmp(a1, b1);
            state.gpr[rt] = [m0, m0, m1, m1];
        }
        0x2CC | 0x2CD | 0x2CE | 0x35C | 0x35D | 0x35E | 0x35F => {
            let a0 = f64::from_bits((u64::from(a[0]) << 32) | u64::from(a[1]));
            let a1 = f64::from_bits((u64::from(a[2]) << 32) | u64::from(a[3]));
            let b0 = f64::from_bits((u64::from(b[0]) << 32) | u64::from(b[1]));
            let b1 = f64::from_bits((u64::from(b[2]) << 32) | u64::from(b[3]));
            let t = state.gpr[rt];
            let t0 = f64::from_bits((u64::from(t[0]) << 32) | u64::from(t[1]));
            let t1 = f64::from_bits((u64::from(t[2]) << 32) | u64::from(t[3]));
            let eval = |x: f64, y: f64, z: f64| -> u64 {
                let r = match op11 {
                    0x2CC => x + y,
                    0x2CD => x - y,
                    0x2CE => x * y,
                    0x35C => x * y + z,
                    0x35D => x * y - z,
                    0x35E => z - x * y,
                    0x35F => -(x * y + z),
                    _ => 0.0,
                };
                r.to_bits()
            };
            let r0 = eval(a0, b0, t0);
            let r1 = eval(a1, b1, t1);
            state.gpr[rt] = [(r0 >> 32) as u32, r0 as u32, (r1 >> 32) as u32, r1 as u32];
        }
        0x3B8 => {
            // fesd: single (word 0, word 2) -> double (words 0..1, 2..3)
            let d0 = f64::from(f32::from_bits(a[0])).to_bits();
            let d1 = f64::from(f32::from_bits(a[2])).to_bits();
            state.gpr[rt] = [(d0 >> 32) as u32, d0 as u32, (d1 >> 32) as u32, d1 as u32];
        }
        0x3B9 => {
            // frds: double (words 0..1, 2..3) -> single (word 0, word 2; words 1, 3 = 0)
            let s0 = (f64::from_bits((u64::from(a[0]) << 32) | u64::from(a[1])) as f32).to_bits();
            let s1 = (f64::from_bits((u64::from(a[2]) << 32) | u64::from(a[3])) as f32).to_bits();
            state.gpr[rt] = [s0, 0, s1, 0];
        }
        0x2C8 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = if ((a[i] >> 16) as u16) > ((b[i] >> 16) as u16) { 0xFFFF_0000 } else { 0 };
                let lo = if (a[i] as u16) > (b[i] as u16) { 0x0000_FFFF } else { 0 };
                hi | lo
            });
        }
        0x2C9 => state.gpr[rt] = std::array::from_fn(|i| a[i] | !b[i]),
        0x2CA => {
            state.gpr[rt] = std::array::from_fn(|i| {
                if spu_f32_key(a[i]).unsigned_abs() > spu_f32_key(b[i]).unsigned_abs() { u32::MAX } else { 0 }
            });
        }
        0x2D0 => {
            let ab = gpr_to_bytes(a);
            let bb = gpr_to_bytes(b);
            state.gpr[rt] = bytes_to_gpr(std::array::from_fn(|k| if ab[k] > bb[k] { 0xFF } else { 0 }));
        }
        0x2D8 => {
            if a[0] > b[0] {
                state.stopped = true;
                state.stop_code = 0x3FFF;
                state.pc = next_pc;
                return Some(SpuStepOutcome::Stop(0x3FFF));
            }
        }
        // addx, sfx, cgx, bgx
        0x340 => {
            let t = state.gpr[rt];
            state.gpr[rt] = std::array::from_fn(|i| a[i].wrapping_add(b[i]).wrapping_add(t[i] & 1));
        }
        0x341 => {
            let t = state.gpr[rt];
            state.gpr[rt] = std::array::from_fn(|i| b[i].wrapping_sub(a[i]).wrapping_sub(1 - (t[i] & 1)));
        }
        0x342 => {
            let t = state.gpr[rt];
            state.gpr[rt] = std::array::from_fn(|i| {
                let sum = (a[i] as u64) + (b[i] as u64) + ((t[i] & 1) as u64);
                (sum >> 32) as u32
            });
        }
        0x343 => {
            let t = state.gpr[rt];
            state.gpr[rt] = std::array::from_fn(|i| {
                let borrow_in = 1u64 - (t[i] & 1) as u64;
                if (b[i] as u64) >= (a[i] as u64) + borrow_in { 1 } else { 0 }
            });
        }
        // Float cmp/interp & Int multiply & halt eq
        0x3C2 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                if spu_f32_key(a[i]) == spu_f32_key(b[i]) { u32::MAX } else { 0 }
            });
        }
        0x3CA => {
            state.gpr[rt] = std::array::from_fn(|i| {
                if spu_f32_key(a[i]).unsigned_abs() == spu_f32_key(b[i]).unsigned_abs() { u32::MAX } else { 0 }
            });
        }
        0x3C4 => state.gpr[rt] = std::array::from_fn(|i| lo16_i(a[i]).wrapping_mul(lo16_i(b[i])) as u32),
        0x3C5 => state.gpr[rt] = std::array::from_fn(|i| (hi16_i(a[i]).wrapping_mul(lo16_i(b[i])) as u32) << 16),
        0x3C6 => state.gpr[rt] = std::array::from_fn(|i| hi16_i(a[i]).wrapping_mul(hi16_i(b[i])) as u32),
        0x3C7 => {
            state.gpr[rt] = std::array::from_fn(|i| (lo16_i(a[i]).wrapping_mul(lo16_i(b[i])) >> 16) as u32);
        }
        0x3C8 => {
            state.gpr[rt] = std::array::from_fn(|i| {
                let hi = if ((a[i] >> 16) as u16) == ((b[i] >> 16) as u16) { 0xFFFF_0000 } else { 0 };
                let lo = if (a[i] as u16) == (b[i] as u16) { 0x0000_FFFF } else { 0 };
                hi | lo
            });
        }
        0x3CC => state.gpr[rt] = std::array::from_fn(|i| (a[i] & 0xFFFF).wrapping_mul(b[i] & 0xFFFF)),
        0x3CE => state.gpr[rt] = std::array::from_fn(|i| (a[i] >> 16).wrapping_mul(b[i] >> 16)),
        0x3D0 => {
            let ab = gpr_to_bytes(a);
            let bb = gpr_to_bytes(b);
            state.gpr[rt] = bytes_to_gpr(std::array::from_fn(|k| if ab[k] == bb[k] { 0xFF } else { 0 }));
        }
        // fi: frest/frsqest refinement pass-through when frest/frsqest produce full-precision IEEE values
        0x3D4 => state.gpr[rt] = b,
        0x3D8 => {
            if a[0] == b[0] {
                state.stopped = true;
                state.stop_code = 0x3FFF;
                state.pc = next_pc;
                return Some(SpuStepOutcome::Stop(0x3FFF));
            }
        }
        _ => return None,
    }
    state.pc = next_pc;
    Some(SpuStepOutcome::Continue)
}

/// Cell SPU extended-range single-precision float ordering key.
/// SPU single-precision has no NaN/Inf (exponent 0xFF is valid finite extended range,
/// so 0x7FFF_FFFF is the maximum positive float) and flushes denormals (exp == 0) to +0.
#[inline]
fn spu_f32_key(u: u32) -> i32 {
    if (u & 0x7F80_0000) == 0 {
        0
    } else if (u & 0x8000_0000) != 0 {
        -((u & 0x7FFF_FFFF) as i32)
    } else {
        (u & 0x7FFF_FFFF) as i32
    }
}
