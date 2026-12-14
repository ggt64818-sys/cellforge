use cellforge_memory::{MemoryBus, MAIN_RAM_BASE, PAGE_SIZE};
use cellforge_ppu::PpuThreadState;

use crate::{Lv2Kernel, SyscallOutcome, CELL_EFAULT, CELL_EINVAL, CELL_ENOMEM, CELL_OK};

const SYS_MEMORY_PAGE_SIZE_64K: u64 = 0x200;
const SYS_MEMORY_PAGE_SIZE_1M: u64 = 0x400;
const MAIN_RAM_LIMIT: u64 = (MAIN_RAM_BASE as u64) + 0x1000_0000; // 256 MiB XDR RAM
const MAX_TTY_WRITE: u64 = 1024 * 1024;

pub fn dispatch(
    kernel: &mut Lv2Kernel,
    state: &mut PpuThreadState,
    mem: &MemoryBus,
) -> SyscallOutcome {
    let num = state.gpr[11];
    match num {
        1 => {
            state.gpr[3] = 1;
            SyscallOutcome::Continue
        }
        3 => {
            let code = state.gpr[3] as i32;
            kernel.exit_code = Some(code);
            SyscallOutcome::ProcessExit(code)
        }
        348 => {
            state.gpr[3] = sys_memory_allocate(kernel, state, mem);
            SyscallOutcome::Continue
        }
        349 => {
            state.gpr[3] = sys_memory_free(kernel, state, mem);
            SyscallOutcome::Continue
        }
        403 => {
            state.gpr[3] = sys_tty_write(kernel, state, mem);
            SyscallOutcome::Continue
        }
        other => SyscallOutcome::Unhandled(other),
    }
}

fn sys_memory_allocate(
    kernel: &mut Lv2Kernel,
    state: &PpuThreadState,
    mem: &MemoryBus,
) -> u64 {
    let size = state.gpr[3];
    let flags = state.gpr[4];
    let out_ptr = state.gpr[5];

    let align: u64 = match flags {
        SYS_MEMORY_PAGE_SIZE_64K => u64::from(PAGE_SIZE),
        SYS_MEMORY_PAGE_SIZE_1M => 0x10_0000,
        _ => return CELL_EINVAL,
    };

    if size == 0 || (size % align) != 0 || size > u64::from(u32::MAX) {
        return CELL_EINVAL;
    }

    let Ok(out_addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if out_addr == 0 || !mem.is_mapped(out_addr, 4) {
        return CELL_EFAULT;
    }

    let aligned_base = (u64::from(kernel.next_alloc) + align - 1) & !(align - 1);
    let end = aligned_base.saturating_add(size);
    if end > MAIN_RAM_LIMIT {
        return CELL_ENOMEM;
    }

    let base_u32 = aligned_base as u32;
    let size_u32 = size as u32;
    if mem.map_region(base_u32, size_u32).is_err() {
        return CELL_ENOMEM;
    }

    if mem.write_u32(out_addr, base_u32).is_err() {
        let _ = mem.unmap_region(base_u32, size_u32);
        return CELL_EFAULT;
    }

    kernel.allocations.insert(base_u32, size_u32);
    kernel.next_alloc = end as u32;
    CELL_OK
}

fn sys_memory_free(kernel: &mut Lv2Kernel, state: &PpuThreadState, mem: &MemoryBus) -> u64 {
    let Ok(addr) = u32::try_from(state.gpr[3]) else {
        return CELL_EINVAL;
    };
    let Some(size) = kernel.allocations.remove(&addr) else {
        return CELL_EINVAL;
    };
    if mem.unmap_region(addr, size).is_err() {
        return CELL_EINVAL;
    }
    CELL_OK
}

fn sys_tty_write(kernel: &mut Lv2Kernel, state: &PpuThreadState, mem: &MemoryBus) -> u64 {
    let _channel = state.gpr[3];
    let buf_ptr = state.gpr[4];
    let len = state.gpr[5];
    let written_ptr = state.gpr[6];

    if len > MAX_TTY_WRITE {
        return CELL_EFAULT;
    }
    let Ok(buf_addr) = u32::try_from(buf_ptr) else {
        return CELL_EFAULT;
    };
    let len_u32 = len as u32;
    if len_u32 > 0 && !mem.is_mapped(buf_addr, len_u32) {
        return CELL_EFAULT;
    }

    let mut data = vec![0u8; len_u32 as usize];
    if len_u32 > 0 && mem.read_bytes(buf_addr, &mut data).is_err() {
        return CELL_EFAULT;
    }

    if written_ptr != 0 {
        let Ok(written_addr) = u32::try_from(written_ptr) else {
            return CELL_EFAULT;
        };
        if mem.write_u32(written_addr, len_u32).is_err() {
            return CELL_EFAULT;
        }
    }

    kernel.tty_buffer.push_str(&String::from_utf8_lossy(&data));
    CELL_OK
}
