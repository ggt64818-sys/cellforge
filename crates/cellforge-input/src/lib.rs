pub mod xinput;
pub use xinput::XInputPoller;

use std::sync::{Arc, Mutex};

use cellforge_memory::MemoryBus;

pub const CELL_EFAULT: u64 = 0x8001_000D;
pub const CELL_PAD_ERROR_NO_DEVICE: u64 = 0x8012_1104;
pub const CELL_PAD_ERROR_INVALID_PARAMETER: u64 = 0x8012_1107;

pub mod buttons {
    // digital1 (button[2])
    pub const CELL_PAD_CTRL_SELECT: u16 = 0x0001;
    pub const CELL_PAD_CTRL_L3: u16 = 0x0002;
    pub const CELL_PAD_CTRL_R3: u16 = 0x0004;
    pub const CELL_PAD_CTRL_START: u16 = 0x0008;
    pub const CELL_PAD_CTRL_UP: u16 = 0x0010;
    pub const CELL_PAD_CTRL_RIGHT: u16 = 0x0020;
    pub const CELL_PAD_CTRL_DOWN: u16 = 0x0040;
    pub const CELL_PAD_CTRL_LEFT: u16 = 0x0080;

    // digital2 (button[3])
    pub const CELL_PAD_CTRL_L2: u16 = 0x0001;
    pub const CELL_PAD_CTRL_R2: u16 = 0x0002;
    pub const CELL_PAD_CTRL_L1: u16 = 0x0004;
    pub const CELL_PAD_CTRL_R1: u16 = 0x0008;
    pub const CELL_PAD_CTRL_TRIANGLE: u16 = 0x0010;
    pub const CELL_PAD_CTRL_CIRCLE: u16 = 0x0020;
    pub const CELL_PAD_CTRL_CROSS: u16 = 0x0040;
    pub const CELL_PAD_CTRL_SQUARE: u16 = 0x0080;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadState {
    pub connected: bool,
    pub digital1: u16,
    pub digital2: u16,
    pub rx: u16,
    pub ry: u16,
    pub lx: u16,
    pub ly: u16,
}

impl Default for PadState {
    fn default() -> Self {
        Self {
            connected: false,
            digital1: 0,
            digital2: 0,
            rx: 0x80,
            ry: 0x80,
            lx: 0x80,
            ly: 0x80,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PortBacking {
    connected: bool,
    kb_d1: u16,
    kb_d2: u16,
    gp_d1: u16,
    gp_d2: u16,
    rx: u16,
    ry: u16,
    lx: u16,
    ly: u16,
}

impl PortBacking {
    fn new_default() -> Self {
        Self {
            connected: false,
            kb_d1: 0,
            kb_d2: 0,
            gp_d1: 0,
            gp_d2: 0,
            rx: 0x80,
            ry: 0x80,
            lx: 0x80,
            ly: 0x80,
        }
    }

    fn effective(&self) -> PadState {
        PadState {
            connected: self.connected,
            digital1: self.kb_d1 | self.gp_d1,
            digital2: self.kb_d2 | self.gp_d2,
            rx: self.rx,
            ry: self.ry,
            lx: self.lx,
            ly: self.ly,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InputManager {
    ports: Arc<Mutex<[PortBacking; 4]>>,
}

impl Default for InputManager {
    fn default() -> Self {
        Self::new()
    }
}

impl InputManager {
    pub fn new() -> Self {
        let mut ports = [PortBacking::new_default(); 4];
        ports[0].connected = true;
        Self {
            ports: Arc::new(Mutex::new(ports)),
        }
    }

    pub fn set_button(&self, port: usize, is_d2: bool, mask: u16, pressed: bool) {
        if port >= 4 {
            return;
        }
        let mut guard = self.ports.lock().unwrap();
        let target = if is_d2 {
            &mut guard[port].kb_d2
        } else {
            &mut guard[port].kb_d1
        };
        if pressed {
            *target |= mask;
        } else {
            *target &= !mask;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_gamepad_state(
        &self,
        port: usize,
        connected: bool,
        d1: u16,
        d2: u16,
        lx: u16,
        ly: u16,
        rx: u16,
        ry: u16,
    ) {
        if port >= 4 {
            return;
        }
        let mut guard = self.ports.lock().unwrap();
        let p = &mut guard[port];
        p.connected = connected;
        p.gp_d1 = d1;
        p.gp_d2 = d2;
        p.lx = lx;
        p.ly = ly;
        p.rx = rx;
        p.ry = ry;
    }

    pub fn get_state(&self, port: usize) -> PadState {
        if port >= 4 {
            return PadState::default();
        }
        self.ports.lock().unwrap()[port].effective()
    }

    pub fn connected_count(&self) -> u32 {
        self.ports
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.connected)
            .count() as u32
    }

    pub fn clear_all_buttons(&self, port: usize) {
        if port >= 4 {
            return;
        }
        let mut guard = self.ports.lock().unwrap();
        guard[port].kb_d1 = 0;
        guard[port].kb_d2 = 0;
    }

    /// Serializes PS3 Big-Endian `CellPadData`: `len: i32` (4 bytes) + `button: [u16; 64]` (128 bytes).
    pub fn write_cell_pad_data(
        &self,
        port: usize,
        mem: &MemoryBus,
        out_ptr: u64,
    ) -> Result<(), u64> {
        if port >= 4 {
            return Err(CELL_PAD_ERROR_INVALID_PARAMETER);
        }
        let addr = u32::try_from(out_ptr).map_err(|_| CELL_EFAULT)?;
        if addr == 0 || !mem.is_mapped(addr, 132) {
            return Err(CELL_EFAULT);
        }
        let st = self.get_state(port);
        if !st.connected {
            return Err(CELL_PAD_ERROR_NO_DEVICE);
        }
        let mut buf = [0u8; 132];
        let len: i32 = 8;
        buf[0..4].copy_from_slice(&len.to_be_bytes());
        let words: [u16; 8] = [0, 0, st.digital1, st.digital2, st.rx, st.ry, st.lx, st.ly];
        for (i, w) in words.iter().enumerate() {
            let off = 4 + i * 2;
            buf[off..off + 2].copy_from_slice(&w.to_be_bytes());
        }
        mem.write_bytes(addr, &buf).map_err(|_| CELL_EFAULT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::PAGE_SIZE;

    #[test]
    fn test_cell_pad_data_big_endian_layout_and_efault() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        let input = InputManager::new();
        input.set_button(0, false, buttons::CELL_PAD_CTRL_RIGHT, true);
        input.set_button(0, true, buttons::CELL_PAD_CTRL_CROSS, true);

        input.write_cell_pad_data(0, &mem, 0x2000_0100).unwrap();
        assert_eq!(mem.read_u32(0x2000_0100).unwrap(), 8); // len = 8
        assert_eq!(
            mem.read_u16(0x2000_0100 + 4 + 4).unwrap(),
            buttons::CELL_PAD_CTRL_RIGHT
        ); // button[2]
        assert_eq!(
            mem.read_u16(0x2000_0100 + 4 + 6).unwrap(),
            buttons::CELL_PAD_CTRL_CROSS
        ); // button[3]
        assert_eq!(mem.read_u16(0x2000_0100 + 4 + 8).unwrap(), 0x80); // rx center

        // Unmapped output pointer returns CELL_EFAULT; invalid/disconnected ports return PS3 error codes
        assert_eq!(
            input.write_cell_pad_data(0, &mem, 0x5000_0000),
            Err(CELL_EFAULT)
        );
        assert_eq!(
            input.write_cell_pad_data(9, &mem, 0x2000_0100),
            Err(CELL_PAD_ERROR_INVALID_PARAMETER)
        );
        assert_eq!(
            input.write_cell_pad_data(1, &mem, 0x2000_0100),
            Err(CELL_PAD_ERROR_NO_DEVICE)
        );
    }
}
