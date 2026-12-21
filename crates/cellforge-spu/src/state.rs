//! Cell Broadband Engine 128-bit SPU thread state and 256 KiB Local Store.

use std::collections::VecDeque;

pub const SPU_LS_SIZE: usize = 256 * 1024;
pub const SPU_LS_MASK: u32 = (SPU_LS_SIZE as u32) - 1;

#[derive(Debug, Clone, Copy)]
pub struct StalledDmaList {
    pub tag_id: u32,
    pub is_put: bool,
    pub cur_lsa: usize,
    pub list_lsa: u32,
    pub next_off: u32,
    pub list_bytes: u32,
}

#[repr(C, align(16))]
pub struct SpuThreadState {
    pub gpr: [[u32; 4]; 128],
    pub pc: u32,
    pub spu_id: u32,
    pub stop_code: u32,
    pub stopped: bool,
    pub mfc_lsa: u32,
    pub mfc_eah: u32,
    pub mfc_eal: u32,
    pub mfc_size: u32,
    pub mfc_tag_id: u32,
    pub mfc_tag_mask: u32,
    pub mfc_atomic_stat: u32,
    pub mfc_list_stall_stat: u32,
    pub mfc_list_stall_cnt: u32,
    pub decrementer: u32,
    pub srr0: u32,
    pub event_mask: u32,
    pub event_stat: u32,
    pub interrupts_enabled: bool,
    pub audio_dma_puts: u32,
    /// 256-bit bitmap of 1 KiB Local Store pages written by MFC DMA GET (for SPU JIT coherence).
    pub ls_dma_dirty: [u64; 4],
    pub in_mbox: VecDeque<u32>,
    pub out_mbox: VecDeque<u32>,
    pub stalled_dma_lists: Vec<StalledDmaList>,
    pub ls: Box<[u8; SPU_LS_SIZE]>,
}

impl SpuThreadState {
    pub fn new(spu_id: u32) -> Self {
        Self {
            gpr: [[0; 4]; 128],
            pc: 0,
            spu_id,
            stop_code: 0,
            stopped: false,
            mfc_lsa: 0,
            mfc_eah: 0,
            mfc_eal: 0,
            mfc_size: 0,
            mfc_tag_id: 0,
            mfc_tag_mask: 0,
            mfc_atomic_stat: 0,
            mfc_list_stall_stat: 0,
            mfc_list_stall_cnt: 0,
            decrementer: 0xFFFF_FFFF,
            srr0: 0,
            event_mask: 0,
            event_stat: 0,
            interrupts_enabled: false,
            audio_dma_puts: 0,
            ls_dma_dirty: [0; 4],
            in_mbox: VecDeque::new(),
            out_mbox: VecDeque::new(),
            stalled_dma_lists: Vec::new(),
            ls: vec![0u8; SPU_LS_SIZE].into_boxed_slice().try_into().unwrap(),
        }
    }

    #[inline(always)]
    pub fn mark_ls_dma_dirty(&mut self, lsa: usize, size: usize) {
        if size == 0 {
            return;
        }
        let p0 = (lsa >> 10) & 0xFF;
        let p1 = ((lsa.saturating_add(size - 1)) >> 10).min(255);
        for p in p0..=p1 {
            self.ls_dma_dirty[p >> 6] |= 1u64 << (p & 63);
        }
    }

    #[inline(always)]
    pub fn ls_read_u32(&self, addr: u32) -> u32 {
        let a = (addr & SPU_LS_MASK & !3) as usize;
        // SAFETY: `a` is 4-byte aligned and `a + 4 <= SPU_LS_SIZE` (262144).
        unsafe { u32::from_be(self.ls.as_ptr().add(a).cast::<u32>().read_unaligned()) }
    }

    #[inline(always)]
    pub fn ls_write_u32(&mut self, addr: u32, val: u32) {
        let a = (addr & SPU_LS_MASK & !3) as usize;
        // SAFETY: `a` is 4-byte aligned and `a + 4 <= SPU_LS_SIZE` (262144).
        unsafe { self.ls.as_mut_ptr().add(a).cast::<u32>().write_unaligned(val.to_be()) }
    }

    #[inline(always)]
    pub fn ls_read_qword(&self, addr: u32) -> [u32; 4] {
        let a = (addr & SPU_LS_MASK & !0xF) as usize;
        // SAFETY: `a` is 16-byte aligned and `a + 16 <= SPU_LS_SIZE` (262144).
        unsafe {
            let p = self.ls.as_ptr().add(a).cast::<u32>();
            [
                u32::from_be(p.read_unaligned()),
                u32::from_be(p.add(1).read_unaligned()),
                u32::from_be(p.add(2).read_unaligned()),
                u32::from_be(p.add(3).read_unaligned()),
            ]
        }
    }

    #[inline(always)]
    pub fn ls_write_qword(&mut self, addr: u32, val: [u32; 4]) {
        let a = (addr & SPU_LS_MASK & !0xF) as usize;
        // SAFETY: `a` is 16-byte aligned and `a + 16 <= SPU_LS_SIZE` (262144).
        unsafe {
            let p = self.ls.as_mut_ptr().add(a).cast::<u32>();
            p.write_unaligned(val[0].to_be());
            p.add(1).write_unaligned(val[1].to_be());
            p.add(2).write_unaligned(val[2].to_be());
            p.add(3).write_unaligned(val[3].to_be());
        }
    }
}
