//! Cell Broadband Engine 128-bit SPU thread state and 256 KiB Local Store.

use std::collections::VecDeque;

pub const SPU_LS_SIZE: usize = 256 * 1024;
pub const SPU_LS_MASK: u32 = (SPU_LS_SIZE as u32) - 1;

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
    pub decrementer: u32,
    pub audio_dma_puts: u32,
    pub in_mbox: VecDeque<u32>,
    pub out_mbox: VecDeque<u32>,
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
            decrementer: 0xFFFF_FFFF,
            audio_dma_puts: 0,
            in_mbox: VecDeque::new(),
            out_mbox: VecDeque::new(),
            ls: vec![0u8; SPU_LS_SIZE].into_boxed_slice().try_into().unwrap(),
        }
    }

    pub fn ls_read_u32(&self, addr: u32) -> u32 {
        let a = (addr & SPU_LS_MASK & !3) as usize;
        u32::from_be_bytes([self.ls[a], self.ls[a + 1], self.ls[a + 2], self.ls[a + 3]])
    }

    pub fn ls_write_u32(&mut self, addr: u32, val: u32) {
        let a = (addr & SPU_LS_MASK & !3) as usize;
        self.ls[a..a + 4].copy_from_slice(&val.to_be_bytes());
    }

    pub fn ls_read_qword(&self, addr: u32) -> [u32; 4] {
        let a = (addr & SPU_LS_MASK & !0xF) as usize;
        [
            u32::from_be_bytes(self.ls[a..a + 4].try_into().unwrap()),
            u32::from_be_bytes(self.ls[a + 4..a + 8].try_into().unwrap()),
            u32::from_be_bytes(self.ls[a + 8..a + 12].try_into().unwrap()),
            u32::from_be_bytes(self.ls[a + 12..a + 16].try_into().unwrap()),
        ]
    }

    pub fn ls_write_qword(&mut self, addr: u32, val: [u32; 4]) {
        let a = (addr & SPU_LS_MASK & !0xF) as usize;
        for (i, w) in val.iter().enumerate() {
            self.ls[a + i * 4..a + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
    }
}
