#[repr(C)]
#[derive(Debug, Clone)]
pub struct PpuThreadState {
    pub gpr: [u64; 32],
    pub fpr: [f64; 32],
    pub vr: [[u32; 4]; 32],
    pub cr: u32,
    pub xer: u64,
    pub lr: u64,
    pub ctr: u64,
    pub pc: u64,
    pub thread_id: u32,
}

impl PpuThreadState {
    pub fn new(thread_id: u32) -> Self {
        Self {
            gpr: [0; 32],
            fpr: [0.0; 32],
            vr: [[0; 4]; 32],
            cr: 0,
            xer: 0,
            lr: 0,
            ctr: 0,
            pc: 0,
            thread_id,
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

    pub fn xer_so(&self) -> bool {
        (self.xer & (1u64 << 31)) != 0
    }
}
