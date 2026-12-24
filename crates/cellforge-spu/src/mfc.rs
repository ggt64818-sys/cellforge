//! SPU Memory Flow Controller (MFC) DMA and channel I/O.

use cellforge_memory::{MemoryBus, MemoryError};

use crate::state::{SpuThreadState, StalledDmaList, SPU_LS_MASK, SPU_LS_SIZE};

// MFC DMA command opcodes
pub const MFC_PUT_CMD: u32 = 0x20;
pub const MFC_PUTB_CMD: u32 = 0x21;
pub const MFC_PUTF_CMD: u32 = 0x22;
pub const MFC_PUTL_CMD: u32 = 0x24;
pub const MFC_PUTLB_CMD: u32 = 0x25;
pub const MFC_PUTLF_CMD: u32 = 0x26;
pub const MFC_GET_CMD: u32 = 0x40;
pub const MFC_GETB_CMD: u32 = 0x41;
pub const MFC_GETF_CMD: u32 = 0x42;
pub const MFC_GETL_CMD: u32 = 0x44;
pub const MFC_GETLB_CMD: u32 = 0x45;
pub const MFC_GETLF_CMD: u32 = 0x46;
pub const MFC_SNDSIG_CMD: u32 = 0xA0;
pub const MFC_SNDSIGB_CMD: u32 = 0xA1;
pub const MFC_SNDSIGF_CMD: u32 = 0xA2;
pub const MFC_PUTLLUC_CMD: u32 = 0xB0;
pub const MFC_PUTLLC_CMD: u32 = 0xB4;
pub const MFC_BARRIER_CMD: u32 = 0xC0;
pub const MFC_EIEIO_CMD: u32 = 0xC8;
pub const MFC_SYNC_CMD: u32 = 0xCC;
pub const MFC_GETLLAR_CMD: u32 = 0xD0;

// SPU channel numbers
pub const CH_SPU_RD_EVENT_STAT: u32 = 0;
pub const CH_SPU_WR_EVENT_MASK: u32 = 1;
pub const CH_SPU_WR_EVENT_ACK: u32 = 2;
pub const CH_SPU_WR_DEC: u32 = 7;
pub const CH_SPU_RD_DEC: u32 = 8;
pub const CH_SPU_RD_EVENT_MASK: u32 = 11;
pub const CH_SPU_RD_TAG_MASK: u32 = 12;
pub const CH_SPU_RD_MACH_STAT: u32 = 13;
pub const CH_SPU_WR_SRR0: u32 = 14;
pub const CH_SPU_RD_SRR0: u32 = 15;
pub const CH_MFC_LSA: u32 = 16;
pub const CH_MFC_EAH: u32 = 17;
pub const CH_MFC_EAL: u32 = 18;
pub const CH_MFC_SIZE: u32 = 19;
pub const CH_MFC_TAG_ID: u32 = 20;
pub const CH_MFC_CMD: u32 = 21;
pub const CH_MFC_WR_TAG_MASK: u32 = 22;
pub const CH_MFC_WR_TAG_UPDATE: u32 = 23;
pub const CH_MFC_RD_TAG_STAT: u32 = 24;
pub const CH_MFC_RD_LIST_STALL_STAT: u32 = 25;
pub const CH_MFC_WR_LIST_STALL_ACK: u32 = 26;
pub const CH_MFC_RD_ATOMIC_STAT: u32 = 27;
pub const CH_SPU_WR_OUT_MBOX: u32 = 28;
pub const CH_SPU_RD_IN_MBOX: u32 = 29;
pub const CH_SPU_WR_OUT_INTR_MBOX: u32 = 30;

pub fn write_channel(
    state: &mut SpuThreadState,
    mem: &MemoryBus,
    ch: u32,
    val: u32,
) -> Result<(), MemoryError> {
    match ch {
        CH_SPU_WR_EVENT_MASK => state.event_mask = val,
        CH_SPU_WR_EVENT_ACK => state.event_stat &= !val,
        CH_SPU_WR_DEC => state.decrementer = val,
        CH_SPU_WR_SRR0 => state.srr0 = val & SPU_LS_MASK & !3,
        CH_MFC_LSA => state.mfc_lsa = val & SPU_LS_MASK,
        CH_MFC_EAH => state.mfc_eah = val,
        CH_MFC_EAL => state.mfc_eal = val,
        CH_MFC_SIZE => state.mfc_size = val & 0x7FFF,
        CH_MFC_TAG_ID => state.mfc_tag_id = val & 0x1F,
        CH_MFC_WR_TAG_MASK => state.mfc_tag_mask = val,
        CH_MFC_WR_TAG_UPDATE => {
            if (state.event_mask & 0x01) != 0 {
                state.event_stat |= 0x01; // MFC_TAG_STATUS_UPDATE_EVENT
            }
        }
        CH_MFC_WR_LIST_STALL_ACK => {
            let tag_id = val & 0x1F;
            state.mfc_list_stall_stat &= !(1u32 << tag_id);
            if state.mfc_list_stall_stat == 0 {
                state.mfc_list_stall_cnt = 0;
            }
            if let Some(pos) = state.stalled_dma_lists.iter().position(|s| s.tag_id == tag_id) {
                let stalled = state.stalled_dma_lists.remove(pos);
                run_dma_list_from(
                    state,
                    mem,
                    stalled.tag_id,
                    stalled.is_put,
                    stalled.cur_lsa,
                    stalled.list_lsa,
                    stalled.next_off,
                    stalled.list_bytes,
                )?;
            }
        }
        CH_SPU_WR_OUT_MBOX | CH_SPU_WR_OUT_INTR_MBOX => state.out_mbox.push_back(val),
        CH_MFC_CMD => execute_dma(state, mem, val)?,
        _ => {}
    }
    Ok(())
}

pub fn read_channel(state: &mut SpuThreadState, ch: u32) -> u32 {
    match ch {
        CH_SPU_RD_EVENT_STAT => state.event_stat & state.event_mask,
        CH_SPU_RD_DEC => {
            state.decrementer = state.decrementer.wrapping_sub(64);
            state.decrementer
        }
        CH_SPU_RD_EVENT_MASK => state.event_mask,
        CH_SPU_RD_TAG_MASK => state.mfc_tag_mask,
        CH_SPU_RD_MACH_STAT => u32::from(state.interrupts_enabled),
        CH_SPU_RD_SRR0 => state.srr0,
        CH_MFC_RD_TAG_STAT => state.mfc_tag_mask,
        CH_MFC_RD_LIST_STALL_STAT => {
            state.mfc_list_stall_cnt = 0;
            state.mfc_list_stall_stat
        }
        CH_MFC_RD_ATOMIC_STAT => state.mfc_atomic_stat,
        CH_SPU_RD_IN_MBOX => state.in_mbox.pop_front().unwrap_or(0),
        _ => 0,
    }
}

pub fn read_channel_count(state: &SpuThreadState, ch: u32) -> u32 {
    match ch {
        CH_SPU_RD_EVENT_STAT => u32::from((state.event_stat & state.event_mask) != 0),
        CH_MFC_RD_LIST_STALL_STAT => state.mfc_list_stall_cnt,
        CH_SPU_RD_EVENT_MASK
        | CH_SPU_RD_TAG_MASK
        | CH_SPU_RD_MACH_STAT
        | CH_SPU_RD_SRR0
        | CH_MFC_RD_TAG_STAT
        | CH_MFC_RD_ATOMIC_STAT => 1,
        CH_SPU_RD_IN_MBOX => state.in_mbox.len() as u32,
        CH_SPU_WR_OUT_MBOX | CH_SPU_WR_OUT_INTR_MBOX => 1,
        _ => 1,
    }
}

fn execute_dma_list(
    state: &mut SpuThreadState,
    mem: &MemoryBus,
    is_put: bool,
) -> Result<(), MemoryError> {
    let cur_lsa = (state.mfc_lsa & SPU_LS_MASK) as usize;
    let list_lsa = (state.mfc_eal & SPU_LS_MASK) & !7;
    let list_bytes = ((state.mfc_size as usize).min(16 * 1024) & !7) as u32;
    let tag_id = state.mfc_tag_id & 0x1F;
    run_dma_list_from(state, mem, tag_id, is_put, cur_lsa, list_lsa, 0, list_bytes)
}

#[allow(clippy::too_many_arguments)]
fn run_dma_list_from(
    state: &mut SpuThreadState,
    mem: &MemoryBus,
    tag_id: u32,
    is_put: bool,
    mut cur_lsa: usize,
    list_lsa: u32,
    start_off: u32,
    list_bytes: u32,
) -> Result<(), MemoryError> {
    let mut off = start_off;
    while off < list_bytes {
        let w0 = state.ls_read_u32(list_lsa.wrapping_add(off));
        let eal = state.ls_read_u32(list_lsa.wrapping_add(off + 4));
        let stall_and_notify = (w0 & 0x8000_0000) != 0;
        let elem_size = (w0 & 0x7FFF) as usize;
        if elem_size > 0 && eal != 0 {
            let target_lsa = if elem_size < 16 {
                (cur_lsa & !0xF) | ((eal as usize) & 0xF)
            } else {
                cur_lsa
            };
            if target_lsa.saturating_add(elem_size) <= SPU_LS_SIZE {
                if is_put {
                    mem.write_bytes(eal, &state.ls[target_lsa..target_lsa + elem_size])?;
                } else {
                    let mut tmp = [0u8; 16 * 1024];
                    mem.read_bytes(eal, &mut tmp[..elem_size])?;
                    let dst = &mut state.ls[target_lsa..target_lsa + elem_size];
                    if dst != &tmp[..elem_size] {
                        dst.copy_from_slice(&tmp[..elem_size]);
                        state.mark_ls_dma_dirty(target_lsa, elem_size);
                    }
                }
            }
            cur_lsa = (cur_lsa & !0xF).saturating_add((elem_size + 15) & !15);
        }
        off += 8;
        if stall_and_notify {
            state.mfc_list_stall_stat |= 1u32 << tag_id;
            state.mfc_list_stall_cnt = 1;
            if (state.event_mask & 0x02) != 0 {
                state.event_stat |= 0x02; // MFC_LIST_STALL_NOTIFY_EVENT
            }
            if off < list_bytes {
                state.stalled_dma_lists.push(StalledDmaList {
                    tag_id,
                    is_put,
                    cur_lsa,
                    list_lsa,
                    next_off: off,
                    list_bytes,
                });
            }
            break;
        }
    }
    Ok(())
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
            if ea < 0x10000 {
                state.ls[lsa..lsa + size].fill(0);
                // If an optional FMOD PIC plugin slot is NULL, place `bi $lr` (`0x35000000`) at entry
                // so calling an unattached DSP plugin acts as a clean no-op instead of `stop 0`.
                if ea == 0 && lsa == 0x1A900 && size >= 4 {
                    state.ls[lsa..lsa + 4].copy_from_slice(&0x3500_0000u32.to_be_bytes());
                }
                state.mark_ls_dma_dirty(lsa, size);
                return Ok(());
            }
            let mut tmp = [0u8; 16 * 1024];
            mem.read_bytes(ea, &mut tmp[..size])?;
            let dst = &mut state.ls[lsa..lsa + size];
            if dst != &tmp[..size] {
                dst.copy_from_slice(&tmp[..size]);
                state.mark_ls_dma_dirty(lsa, size);
            }
        }
        MFC_PUT_CMD | MFC_PUTB_CMD | MFC_PUTF_CMD => {
            if size == 0 || lsa.saturating_add(size) > SPU_LS_SIZE {
                return Ok(());
            }
            if ea == 0 {
                return Ok(());
            }
            if size >= 0x800 && (0xB000_0000..0xB040_0000).contains(&ea) {
                state.audio_dma_puts = state.audio_dma_puts.saturating_add(1);
            }
            mem.write_bytes(ea, &state.ls[lsa..lsa + size])?;
        }
        MFC_GETL_CMD | MFC_GETLB_CMD | MFC_GETLF_CMD => execute_dma_list(state, mem, false)?,
        MFC_PUTL_CMD | MFC_PUTLB_CMD | MFC_PUTLF_CMD => execute_dma_list(state, mem, true)?,
        MFC_SNDSIG_CMD | MFC_SNDSIGB_CMD | MFC_SNDSIGF_CMD => {
            if ea != 0 && lsa + 4 <= SPU_LS_SIZE {
                let sig = state.ls_read_u32(lsa as u32);
                let _ = mem.write_u32(ea, sig);
            }
        }
        MFC_GETLLAR_CMD => {
            let aligned_lsa = lsa & !0x7F;
            let aligned_ea = ea & !0x7F;
            if aligned_lsa + 128 <= SPU_LS_SIZE {
                let mut line = [0u8; 128];
                mem.reserve_line_128(0x8000_0000 | state.spu_id, aligned_ea, &mut line)?;
                state.ls[aligned_lsa..aligned_lsa + 128].copy_from_slice(&line);
                state.mfc_atomic_stat = 4; // GETLLAR completed
            }
        }
        MFC_PUTLLC_CMD => {
            let aligned_lsa = lsa & !0x7F;
            let aligned_ea = ea & !0x7F;
            if aligned_lsa + 128 <= SPU_LS_SIZE {
                let line: [u8; 128] = state.ls[aligned_lsa..aligned_lsa + 128].try_into().unwrap();
                let ok = mem.store_conditional_128(0x8000_0000 | state.spu_id, aligned_ea, &line)?;
                state.mfc_atomic_stat = if ok { 0 } else { 1 };
            }
        }
        MFC_PUTLLUC_CMD => {
            let aligned_lsa = lsa & !0x7F;
            let aligned_ea = ea & !0x7F;
            if aligned_lsa + 128 <= SPU_LS_SIZE {
                let line: [u8; 128] = state.ls[aligned_lsa..aligned_lsa + 128].try_into().unwrap();
                mem.write_bytes(aligned_ea, &line)?;
                state.mfc_atomic_stat = 2; // PUTLLUC completed
            }
        }
        MFC_BARRIER_CMD | MFC_EIEIO_CMD | MFC_SYNC_CMD => {}
        _ => {}
    }
    Ok(())
}
