#[repr(C, align(16))]
#[derive(Debug, Clone)]
pub struct PpuThreadState {
    pub vr: [[u32; 4]; 32],
    pub gpr: [u64; 32],
    pub fpr: [f64; 32],
    pub cr: u32,
    pub fpscr: u32,
    pub vscr: u32,
    pub thread_id: u32,
    pub xer: u64,
    pub lr: u64,
    pub ctr: u64,
    pub pc: u64,
    pub timebase: u64,
}

impl PpuThreadState {
    pub fn new(thread_id: u32) -> Self {
        Self {
            vr: [[0; 4]; 32],
            gpr: [0; 32],
            fpr: [0.0; 32],
            cr: 0,
            fpscr: 0,
            vscr: 0,
            thread_id,
            xer: 0,
            lr: 0,
            ctr: 0,
            pc: 0,
            timebase: 0,
        }
    }

    pub fn set_cr_field(&mut self, field: u8, val: u8) {
        let shift = (7 - (field & 7)) * 4;
        self.cr = (self.cr & !(0xFu32 << shift)) | ((u32::from(val & 0xF)) << shift);
    }

    pub fn cr_bit(&self, bit: u8) -> bool {
        let shift = 31 - (bit & 31);
        ((self.cr >> shift) & 1) != 0
    }

    pub fn set_cr_bit(&mut self, bit: u8, val: bool) {
        let shift = 31 - (bit & 31);
        if val {
            self.cr |= 1u32 << shift;
        } else {
            self.cr &= !(1u32 << shift);
        }
    }

    pub fn xer_so(&self) -> bool {
        (self.xer & (1u64 << 31)) != 0
    }

    pub fn xer_ca(&self) -> bool {
        (self.xer & (1u64 << 29)) != 0
    }

    pub fn set_xer_ca(&mut self, ca: bool) {
        if ca {
            self.xer |= 1u64 << 29;
        } else {
            self.xer &= !(1u64 << 29);
        }
    }
}
