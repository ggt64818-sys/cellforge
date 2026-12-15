//! SPU Memory Flow Controller (MFC) DMA and channel I/O.

use cellforge_memory::{MemoryBus, MemoryError};

use crate::state::{SpuThreadState, SPU_LS_MASK, SPU_LS_SIZE};

// MFC DMA command opcodes
pub const MFC_PUT_CMD: u32 = 0x20;
pub const MFC_PUTB_CMD: u32 = 0x21;
pub const MFC_PUTF_CMD: u32 = 0x22;
pub const MFC_GET_CMD: u32 = 0x40;
pub const MFC_GETB_CMD: u32 = 0x41;
pub const MFC_GETF_CMD: u32 = 0x42;
pub const MFC_PUTLLC_CMD: u32 = 0xB4;
pub const MFC_GETLLAR_CMD: u32 = 0xD0;

// SPU channel numbers
pub const CH_MFC_LSA: u32 = 16;
pub const CH_MFC_EAH: u32 = 17;
pub const CH_MFC_EAL: u32 = 18;
pub const CH_MFC_SIZE: u32 = 19;
pub const CH_MFC_TAG_ID: u32 = 20;
pub const CH_MFC_CMD: u32 = 21;
pub const CH_MFC_WR_TAG_MASK: u32 = 22;
pub const CH_MFC_WR_TAG_UPDATE: u32 = 23;
pub const CH_MFC_RD_TAG_STAT: u32 = 24;
pub const CH_MFC_RD_ATOMIC_STAT: u32 = 27;
pub const CH_SPU_WR_OUT_MBOX: u32 = 28;
pub const CH_SPU_RD_IN_MBOX: u32 = 29;

pub fn write_channel(
    state: &mut SpuThreadState,
    mem: &MemoryBus,
    ch: u32,
    val: u32,
) -> Result<(), MemoryError> {
    match ch {
        CH_MFC_LSA => state.mfc_lsa = val & SPU_LS_MASK,
        CH_MFC_EAH => state.mfc_eah = val,
        CH_MFC_EAL => state.mfc_eal = val,
        CH_MFC_SIZE => state.mfc_size = val & 0x7FFF,
        CH_MFC_TAG_ID => state.mfc_tag_id = val & 0x1F,
        CH_MFC_WR_TAG_MASK => state.mfc_tag_mask = val,
        CH_MFC_WR_TAG_UPDATE => {} // Synchronous DMA completes immediately
        CH_SPU_WR_OUT_MBOX => state.out_mbox.push_back(val),
        CH_MFC_CMD => execute_dma(state, mem, val)?,
        _ => {}
    }
    Ok(())
}

pub fn read_channel(state: &mut SpuThreadState, ch: u32) -> u32 {
    match ch {
        CH_MFC_RD_TAG_STAT => state.mfc_tag_mask,
        CH_MFC_RD_ATOMIC_STAT => state.mfc_atomic_stat,
        CH_SPU_RD_IN_MBOX => state.in_mbox.pop_front().unwrap_or(0),
        _ => 0,
    }
}

pub fn read_channel_count(state: &SpuThreadState, ch: u32) -> u32 {
    match ch {
        CH_MFC_RD_TAG_STAT | CH_MFC_RD_ATOMIC_STAT => 1,
        CH_SPU_RD_IN_MBOX => state.in_mbox.len() as u32,
        CH_SPU_WR_OUT_MBOX => 1,
        _ => 1,
    }
}

fn execute_dma(state: &mut SpuThreadState, mem: &MemoryBus, cmd: u32) -> Result<(), MemoryError> {
    let lsa = (state.mfc_lsa & SPU_LS_MASK) as usize;
    let ea = state.mfc_eal;
    let size = (state.mfc_size as usize).min(16 * 1024);

    match cmd {
        MFC_GET_CMD | MFC_GETB_CMD | MFC_GETF_CMD => {
            if size == 0 || lsa.saturating_add(size) > SPU_LS_SIZE {
                return Ok(());
            }
            mem.read_bytes(ea, &mut state.ls[lsa..lsa + size])?;
        }
        MFC_PUT_CMD | MFC_PUTB_CMD | MFC_PUTF_CMD => {
            if size == 0 || lsa.saturating_add(size) > SPU_LS_SIZE {
                return Ok(());
            }
            mem.write_bytes(ea, &state.ls[lsa..lsa + size])?;
        }
        MFC_GETLLAR_CMD => {
            let aligned_lsa = lsa & !0x7F;
            let aligned_ea = ea & !0x7F;
            if aligned_lsa + 128 <= SPU_LS_SIZE {
                let _ = mem.reserve_line(0x1000 + state.spu_id, aligned_ea)?;
                mem.read_bytes(aligned_ea, &mut state.ls[aligned_lsa..aligned_lsa + 128])?;
                state.mfc_atomic_stat = 4; // GETLLAR completed
            }
        }
        MFC_PUTLLC_CMD => {
            let aligned_lsa = lsa & !0x7F;
            let aligned_ea = ea & !0x7F;
            if aligned_lsa + 128 <= SPU_LS_SIZE {
                let first_w = u32::from_be_bytes(
                    state.ls[aligned_lsa..aligned_lsa + 4].try_into().unwrap(),
                );
                let ok = mem.store_conditional_u32(0x1000 + state.spu_id, aligned_ea, first_w)?;
                if ok {
                    mem.write_bytes(aligned_ea + 4, &state.ls[aligned_lsa + 4..aligned_lsa + 128])?;
                    state.mfc_atomic_stat = 0; // PUTLLC succeeded
                } else {
                    state.mfc_atomic_stat = 1; // PUTLLC reservation lost
                }
            }
        }
        _ => {}
    }
    Ok(())
}
