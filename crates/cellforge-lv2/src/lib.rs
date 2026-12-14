mod syscalls;

use std::collections::HashMap;

use cellforge_memory::{MemoryBus, MAIN_RAM_BASE};
use cellforge_ppu::PpuThreadState;

pub const CELL_OK: u64 = 0;
pub const CELL_EINVAL: u64 = 0x8001_0002;
pub const CELL_ENOMEM: u64 = 0x8001_0004;
pub const CELL_EFAULT: u64 = 0x8001_000D;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallOutcome {
    Continue,
    ProcessExit(i32),
    Unhandled(u64),
}

pub struct Lv2Kernel {
    pub(crate) tty_buffer: String,
    pub(crate) exit_code: Option<i32>,
    pub(crate) next_alloc: u32,
    pub(crate) allocations: HashMap<u32, u32>,
}

impl Default for Lv2Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Lv2Kernel {
    pub fn new() -> Self {
        Self {
            tty_buffer: String::new(),
            exit_code: None,
            next_alloc: MAIN_RAM_BASE,
            allocations: HashMap::new(),
        }
    }

    pub fn handle_syscall(
        &mut self,
        state: &mut PpuThreadState,
        mem: &MemoryBus,
    ) -> SyscallOutcome {
        syscalls::dispatch(self, state, mem)
    }

    pub fn tty_output(&self) -> &str {
        &self.tty_buffer
    }

    pub fn exit_code(&self) -> Option<i32> {
        self.exit_code
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::{MemoryBus, PAGE_SIZE};
    use cellforge_ppu::PpuThreadState;

    #[test]
    fn test_sys_tty_write_and_process_exit() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        let msg = b"Hello LV2\n";
        mem.write_bytes(0x2000_0100, msg).unwrap();

        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);
        state.gpr[11] = 403;
        state.gpr[3] = 1;
        state.gpr[4] = 0x2000_0100;
        state.gpr[5] = msg.len() as u64;
        state.gpr[6] = 0x2000_0200;

        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_OK);
        assert_eq!(mem.read_u32(0x2000_0200).unwrap(), msg.len() as u32);
        assert_eq!(kernel.tty_output(), "Hello LV2\n");

        state.gpr[11] = 3;
        state.gpr[3] = 0;
        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::ProcessExit(0)
        );
        assert_eq!(kernel.exit_code(), Some(0));
    }

    #[test]
    fn test_sys_tty_write_invalid_pointer_returns_efault() {
        let mem = MemoryBus::new().unwrap();
        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);
        state.gpr[11] = 403;
        state.gpr[3] = 1;
        state.gpr[4] = 0x5000_0000;
        state.gpr[5] = 16;
        state.gpr[6] = 0;

        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_EFAULT);
    }

    #[test]
    fn test_sys_memory_allocate_and_free() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);

        state.gpr[11] = 348;
        state.gpr[3] = PAGE_SIZE as u64;
        state.gpr[4] = 0x200;
        state.gpr[5] = 0xD000_0000;
        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_OK);

        let alloc_addr = mem.read_u32(0xD000_0000).unwrap();
        assert!(mem.is_mapped(alloc_addr, PAGE_SIZE));

        state.gpr[11] = 349;
        state.gpr[3] = alloc_addr as u64;
        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_OK);
        assert!(!mem.is_mapped(alloc_addr, PAGE_SIZE));
    }
}
