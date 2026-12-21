pub mod interpreter;
pub mod jit;
pub mod mfc;
pub mod state;

use cellforge_memory::{MemoryBus, MemoryError};
pub use interpreter::SpuInterpreter;
pub use jit::SpuJit;
pub use state::{SpuThreadState, SPU_LS_MASK, SPU_LS_SIZE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpuStepOutcome {
    Continue,
    Stop(u32),
    Unimplemented(u32),
}

pub trait SpuBackend {
    fn step(
        &mut self,
        state: &mut SpuThreadState,
        mem: &MemoryBus,
    ) -> Result<SpuStepOutcome, MemoryError>;
}

/// Helper encoders for assembling SPU test instructions.
pub mod asm {
    pub fn rr(op11: u32, rb: u32, ra: u32, rt: u32) -> u32 {
        (op11 << 21) | ((rb & 127) << 14) | ((ra & 127) << 7) | (rt & 127)
    }
    pub fn ri16(op9: u32, i16_val: u32, rt: u32) -> u32 {
        (op9 << 23) | ((i16_val & 0xFFFF) << 7) | (rt & 127)
    }
    pub fn ila(i18: u32, rt: u32) -> u32 {
        (0x21 << 25) | ((i18 & 0x3FFFF) << 7) | (rt & 127)
    }
    pub fn stop(code: u32) -> u32 {
        code & 0x3FFF
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::PAGE_SIZE;

    #[test]
    fn test_spu_local_store_dma_and_simd_add() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        // Write 2 float4 vectors in Main RAM at 0x2000_0100 (A) and 0x2000_0110 (B)
        for (i, &v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
            mem.write_u32(0x2000_0100 + (i as u32) * 4, v.to_bits()).unwrap();
        }
        for (i, &v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
            mem.write_u32(0x2000_0110 + (i as u32) * 4, v.to_bits()).unwrap();
        }

        let mut spu = SpuThreadState::new(0);
        // SPU program at LS 0x0000:
        // DMA GET 32 bytes from Main RAM 0x2000_0100 -> LS 0x1000
        // lqa r1, 0x1000; lqa r2, 0x1010; fa r3, r1, r2; stqa r3, 0x1020
        // DMA PUT 16 bytes from LS 0x1020 -> Main RAM 0x2000_0200
        // stop 0x123
        let prog = [
            asm::ila(0x1000, 10),
            asm::rr(0x10D, 0, mfc::CH_MFC_LSA, 10),   // wrch MFC_LSA, r10
            asm::ri16(0x082, 0x2000, 11),              // ilhu r11, 0x2000
            asm::ri16(0x0C1, 0x0100, 11),              // iohl r11, 0x0100
            asm::rr(0x10D, 0, mfc::CH_MFC_EAL, 11),   // wrch MFC_EAL, r11
            asm::ri16(0x081, 32, 12),                  // il r12, 32
            asm::rr(0x10D, 0, mfc::CH_MFC_SIZE, 12),  // wrch MFC_Size, r12
            asm::ri16(0x081, mfc::MFC_GET_CMD, 13),    // il r13, GET
            asm::rr(0x10D, 0, mfc::CH_MFC_CMD, 13),   // wrch MFC_Cmd, r13
            asm::ri16(0x061, 0x1000 >> 2, 1),          // lqa r1, 0x1000
            asm::ri16(0x061, 0x1010 >> 2, 2),          // lqa r2, 0x1010
            asm::rr(0x2C4, 2, 1, 3),                   // fa r3, r1, r2
            asm::ri16(0x041, 0x1020 >> 2, 3),          // stqa r3, 0x1020
            asm::ila(0x1020, 10),
            asm::rr(0x10D, 0, mfc::CH_MFC_LSA, 10),
            asm::ri16(0x082, 0x2000, 11),
            asm::ri16(0x0C1, 0x0200, 11),
            asm::rr(0x10D, 0, mfc::CH_MFC_EAL, 11),
            asm::ri16(0x081, 16, 12),
            asm::rr(0x10D, 0, mfc::CH_MFC_SIZE, 12),
            asm::ri16(0x081, mfc::MFC_PUT_CMD, 13),
            asm::rr(0x10D, 0, mfc::CH_MFC_CMD, 13),
            asm::stop(0x123),
        ];
        for (i, &insn) in prog.iter().enumerate() {
            spu.ls_write_u32((i as u32) * 4, insn);
        }

        let mut interp = SpuInterpreter;
        let mut out = SpuStepOutcome::Continue;
        for _ in 0..100 {
            out = interp.step(&mut spu, &mem).unwrap();
            if out != SpuStepOutcome::Continue {
                break;
            }
        }
        assert_eq!(out, SpuStepOutcome::Stop(0x123));
        for (i, &exp) in [11.0f32, 22.0, 33.0, 44.0].iter().enumerate() {
            let got = f32::from_bits(mem.read_u32(0x2000_0200 + (i as u32) * 4).unwrap());
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn test_spu_stop_and_mailbox_channels() {
        let mem = MemoryBus::new().unwrap();
        let mut spu = SpuThreadState::new(1);
        spu.in_mbox.push_back(40);
        // rdch r1, SPU_RdInMbox; ai r1, r1, 2; wrch SPU_WrOutMbox, r1; stop 0
        let prog = [
            asm::rr(0x00D, 0, mfc::CH_SPU_RD_IN_MBOX, 1),
            (0x1C << 24) | (2 << 14) | (1 << 7) | 1,
            asm::rr(0x10D, 0, mfc::CH_SPU_WR_OUT_MBOX, 1),
            asm::stop(0),
        ];
        for (i, &insn) in prog.iter().enumerate() {
            spu.ls_write_u32((i as u32) * 4, insn);
        }
        let mut interp = SpuInterpreter;
        for _ in 0..10 {
            if interp.step(&mut spu, &mem).unwrap() != SpuStepOutcome::Continue {
                break;
            }
        }
        assert!(spu.stopped);
        assert_eq!(spu.out_mbox.pop_front(), Some(42));
    }

    #[test]
    fn test_spu_event_interrupt_vector_and_iret() {
        let mem = MemoryBus::new().unwrap();
        let mut spu = SpuThreadState::new(2);
        // Interrupt handler at LS 0x0000:
        // rdch r5, SPU_RdEventStat; wrch SPU_WrEventAck, r5; iret (0x1AA)
        spu.ls_write_u32(0x0000, asm::rr(0x00D, 0, mfc::CH_SPU_RD_EVENT_STAT, 5));
        spu.ls_write_u32(0x0004, asm::rr(0x10D, 0, mfc::CH_SPU_WR_EVENT_ACK, 5));
        spu.ls_write_u32(0x0008, asm::rr(0x1AA, 0, 0, 0));

        // Main code at LS 0x0100:
        // il r1, 1; wrch SPU_WrEventMask, r1; wrch MFC_WrTagUpdate, r1 (triggers event 0x01);
        // ila r2, 0x0114; bie r2 (bi with E=1); (at 0x0114) stop 0x77
        let main_prog = [
            asm::ri16(0x081, 1, 1),                                  // 0x0100: il r1, 1
            asm::rr(0x10D, 0, mfc::CH_SPU_WR_EVENT_MASK, 1),         // 0x0104: wrch ch1, r1
            asm::rr(0x10D, 0, mfc::CH_MFC_WR_TAG_UPDATE, 1),         // 0x0108: wrch ch23, r1
            asm::ila(0x0114, 2),                                     // 0x010C: ila r2, 0x0114
            asm::rr(0x1A8, 0, 2, 0) | 0x0004_0000,                   // 0x0110: bie r2
            asm::stop(0x77),                                         // 0x0114: stop 0x77
        ];
        for (i, &insn) in main_prog.iter().enumerate() {
            spu.ls_write_u32(0x0100 + (i as u32) * 4, insn);
        }
        spu.pc = 0x0100;

        let mut interp = SpuInterpreter;
        let mut out = SpuStepOutcome::Continue;
        for _ in 0..32 {
            out = interp.step(&mut spu, &mem).unwrap();
            if out != SpuStepOutcome::Continue {
                break;
            }
        }
        assert_eq!(out, SpuStepOutcome::Stop(0x77));
        assert_eq!(spu.gpr[5][0], 1); // handler observed event bit 0
        assert_eq!(spu.event_stat, 0); // handler acknowledged event bit 0
        assert_eq!(spu.srr0, 0x0114); // interrupt saved return PC 0x0114
    }
}
