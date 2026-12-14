use std::path::PathBuf;

use cellforge_loader::{load_elf64, LoaderError};
use cellforge_lv2::{Lv2Kernel, ScheduleState, SyscallOutcome};
use cellforge_memory::{MemoryBus, MemoryError, STACK_BASE};
use cellforge_ppu::{PpuBackend, PpuInterpreter, StepOutcome};

const STACK_SIZE: u32 = 0x10_0000; // 1 MiB PPU main thread stack
const DEFAULT_SLICE: u64 = 64;

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub trace: bool,
    pub max_steps: u64,
    pub slice_instructions: u64,
    pub mounts: Vec<(String, PathBuf)>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            trace: false,
            max_steps: 1_000_000,
            slice_instructions: DEFAULT_SLICE,
            mounts: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HaltReason {
    ProcessExit(i32),
    AllThreadsExited,
    Deadlock,
    MaxStepsReached,
    UnimplementedOpcode { pc: u64, opcode: u32 },
    UnhandledSyscall { pc: u64, number: u64 },
    MemoryFault { pc: u64, err: MemoryError },
    Trap { pc: u64 },
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub exit_code: Option<i32>,
    pub steps: u64,
    pub tty_output: String,
    pub halt_reason: HaltReason,
}

pub fn run_elf_bytes(elf_bytes: &[u8], cfg: &RunConfig) -> Result<RunResult, LoaderError> {
    let mem = MemoryBus::new()?;
    let image = load_elf64(elf_bytes, &mem)?;
    mem.map_region(STACK_BASE, STACK_SIZE)?;

    let mut kernel = Lv2Kernel::new();
    for (prefix, host_root) in &cfg.mounts {
        kernel.vfs.mount(prefix, host_root.clone());
    }
    kernel.hle.install_default_stubs(&mem)?;
    kernel.spawn_main_thread(image.entry_pc, image.entry_toc, STACK_BASE, STACK_SIZE);

    let mut ppu = PpuInterpreter;
    let mut steps: u64 = 0;
    let mut slice_used: u64 = 0;
    let slice_limit = cfg.slice_instructions.max(1);

    let halt_reason = loop {
        if steps >= cfg.max_steps {
            break HaltReason::MaxStepsReached;
        }

        let tid = match kernel.schedule_next() {
            ScheduleState::Running(tid) => tid,
            ScheduleState::AllExited => break HaltReason::AllThreadsExited,
            ScheduleState::Deadlock => break HaltReason::Deadlock,
        };

        let pc_before = kernel.threads.threads[&tid].state.pc;
        if cfg.trace {
            let opcode = u32::try_from(pc_before)
                .ok()
                .and_then(|a| mem.read_u32(a).ok())
                .unwrap_or(0);
            let st = &kernel.threads.threads[&tid].state;
            eprintln!(
                "[TRACE tid={tid} step={steps}] PC=0x{pc_before:08X} op=0x{opcode:08X} r3=0x{:X} r11={}",
                st.gpr[3], st.gpr[11]
            );
        }

        let outcome = {
            let th = kernel.threads.threads.get_mut(&tid).unwrap();
            match ppu.step(&mut th.state, &mem) {
                Ok(o) => o,
                Err(err) => break HaltReason::MemoryFault { pc: pc_before, err },
            }
        };
        steps += 1;
        slice_used += 1;

        match outcome {
            StepOutcome::Continue => {
                if slice_used >= slice_limit {
                    kernel.threads.yield_current();
                    slice_used = 0;
                }
            }
            StepOutcome::Syscall => {
                let sc_num = kernel.threads.threads[&tid].state.gpr[11];
                if cfg.trace {
                    let st = &kernel.threads.threads[&tid].state;
                    eprintln!(
                        "[LV2 tid={tid}] syscall {sc_num} (r3=0x{:X}, r4=0x{:X}, r5=0x{:X}, r6=0x{:X})",
                        st.gpr[3], st.gpr[4], st.gpr[5], st.gpr[6]
                    );
                }
                match kernel.handle_current_syscall(&mem) {
                    SyscallOutcome::Continue => {
                        if cfg.trace {
                            if let Some(t) = kernel.threads.threads.get(&tid) {
                                eprintln!("[LV2 tid={tid}] -> r3=0x{:X}", t.state.gpr[3]);
                            }
                        }
                        if kernel.current_thread_id() != Some(tid) {
                            slice_used = 0;
                        }
                    }
                    SyscallOutcome::ProcessExit(code) => {
                        break HaltReason::ProcessExit(code);
                    }
                    SyscallOutcome::Unhandled(number) => {
                        break HaltReason::UnhandledSyscall {
                            pc: pc_before,
                            number,
                        };
                    }
                }
            }
            StepOutcome::Trap => break HaltReason::Trap { pc: pc_before },
            StepOutcome::Unimplemented(opcode) => {
                break HaltReason::UnimplementedOpcode {
                    pc: pc_before,
                    opcode,
                };
            }
        }
    };

    Ok(RunResult {
        exit_code: kernel.exit_code(),
        steps,
        tty_output: kernel.tty_output().to_owned(),
        halt_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_loader::test_elf::{
        self, encode_addi, encode_bctrl, encode_ld, encode_li32, encode_lwz, encode_mtctr,
        encode_std, encode_stw,
    };
    use cellforge_lv2::{HleRegistry, HLE_STUB_PAGE};
    use cellforge_memory::MemoryBus;

    #[test]
    fn test_runs_hello_world_elf_end_to_end() {
        let elf = test_elf::build_hello_world_elf();
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                max_steps: 10_000,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(0));
        assert_eq!(res.exit_code, Some(0));
        assert_eq!(res.tty_output, "Hello from PS3 PPU!\n");
    }

    #[test]
    fn test_max_steps_guard_stops_infinite_loop() {
        let elf = test_elf::build_ppc64_elf(0x0001_0000, &[0x4800_0000], &[]);
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                max_steps: 50,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::MaxStepsReached);
        assert_eq!(res.steps, 50);
    }

    #[test]
    fn test_fpu_and_vmx_vector_elf_end_to_end() {
        // Computes VMX [2,2,2,2] + [3,3,3,3] = [5,5,5,5] via vspltisw + vadduwm,
        // stores to stack, loads lane 0 into r3, exits with code 5!
        let mut code = Vec::new();
        code.push((4u32 << 26) | (1 << 21) | (2 << 16) | 908); // vspltisw v1, 2
        code.push((4u32 << 26) | (2 << 21) | (3 << 16) | 908); // vspltisw v2, 3
        code.push((4u32 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | 128); // vadduwm v3, v1, v2
        // stvx v3, 0, r1 (stack ptr is 16-byte aligned)
        code.push((31u32 << 26) | (3 << 21) | (0 << 16) | (1 << 11) | (231 << 1));
        code.push(encode_lwz(3, 1, 0)); // lwz r3, 0(r1) -> 5
        code.push(encode_addi(11, 0, 3)); // sys_process_exit
        code.push(0x4400_0002); // sc

        let elf = test_elf::build_ppc64_elf(0x0001_0000, &code, &[]);
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(5));
        assert_eq!(res.exit_code, Some(5));
    }

    #[test]
    fn test_multithreaded_mutex_condvar_elf_end_to_end() {
        // Main thread:
        // 1. Creates mutex (stored at 0(r1))
        // 2. Locks mutex
        // 3. Spawns worker thread whose OPD is at 16(r1) pointing to worker_pc
        // 4. Writes "M" via tty, unlocks mutex, joins worker (exit status -> 32(r1))
        // 5. Exits process with worker's exit status (42)
        // Worker thread:
        // 1. Locks mutex (blocks until main unlocks!)
        // 2. Writes "W" via tty, unlocks mutex
        // 3. Calls sys_ppu_thread_exit(42)
        let load_vaddr: u32 = 0x0001_0000;
        let code_start = load_vaddr + 16;

        let mut main_code: Vec<u32> = Vec::new();
        // Create mutex -> 0(r1)
        main_code.push(encode_addi(11, 0, 100));
        main_code.push(encode_addi(3, 1, 0));
        main_code.push(encode_addi(4, 0, 0));
        main_code.push(0x4400_0002);
        // Lock mutex
        main_code.push(encode_addi(11, 0, 102));
        main_code.push(encode_lwz(3, 1, 0));
        main_code.push(0x4400_0002);
        // Placeholder (2 insns) for worker_pc into r10 -> patched below
        let patch_worker_pc_idx = main_code.len();
        main_code.push(0);
        main_code.push(0);
        // Write worker OPD at 16(r1): { worker_pc, 0 }
        main_code.push(encode_std(10, 1, 16));
        main_code.push(encode_addi(10, 0, 0));
        main_code.push(encode_std(10, 1, 24));
        // Spawn worker: sys_ppu_thread_create(out=&8(r1), opd=&16(r1), arg=mutex_id, prio=1000, stack=0x10000, flags=1)
        main_code.push(encode_addi(11, 0, 52));
        main_code.push(encode_addi(3, 1, 8));
        main_code.push(encode_addi(4, 1, 16));
        main_code.push(encode_lwz(5, 1, 0)); // arg = mutex_id
        main_code.push(encode_addi(6, 0, 1000));
        main_code.extend_from_slice(&encode_li32(7, 0x10000));
        main_code.push(encode_addi(8, 0, 1));
        main_code.push(0x4400_0002);
        // Yield once so worker runs and blocks on mutex
        main_code.push(encode_addi(11, 0, 43));
        main_code.push(0x4400_0002);
        // Print "M" (rodata offset 0)
        let patch_m_idx = main_code.len();
        main_code.push(0);
        main_code.push(0);
        main_code.push(encode_addi(11, 0, 403));
        main_code.push(encode_addi(3, 0, 1));
        main_code.push(encode_addi(5, 0, 1));
        main_code.push(encode_addi(6, 0, 0));
        main_code.push(0x4400_0002);
        // Unlock mutex -> wakes worker
        main_code.push(encode_addi(11, 0, 104));
        main_code.push(encode_lwz(3, 1, 0));
        main_code.push(0x4400_0002);
        // Join worker (tid at 8(r1), out status at 32(r1))
        main_code.push(encode_addi(11, 0, 44));
        main_code.push(encode_ld(3, 1, 8));
        main_code.push(encode_addi(4, 1, 32));
        main_code.push(0x4400_0002);
        // Exit process with joined status
        main_code.push(encode_addi(11, 0, 3));
        main_code.push(encode_ld(3, 1, 32));
        main_code.push(0x4400_0002);

        let worker_pc = code_start + (main_code.len() as u32) * 4;
        let [w_hi, w_lo] = encode_li32(10, worker_pc);
        main_code[patch_worker_pc_idx] = w_hi;
        main_code[patch_worker_pc_idx + 1] = w_lo;

        // Worker code: r3 = mutex_id
        let mut worker_code: Vec<u32> = Vec::new();
        worker_code.push(encode_stw(3, 1, 0)); // save mutex_id
        // Lock mutex
        worker_code.push(encode_addi(11, 0, 102));
        worker_code.push(encode_lwz(3, 1, 0));
        worker_code.push(0x4400_0002);
        // Print "W" (rodata offset 1)
        let patch_w_idx = main_code.len() + worker_code.len();
        worker_code.push(0);
        worker_code.push(0);
        worker_code.push(encode_addi(11, 0, 403));
        worker_code.push(encode_addi(3, 0, 1));
        worker_code.push(encode_addi(5, 0, 1));
        worker_code.push(encode_addi(6, 0, 0));
        worker_code.push(0x4400_0002);
        // Unlock mutex
        worker_code.push(encode_addi(11, 0, 104));
        worker_code.push(encode_lwz(3, 1, 0));
        worker_code.push(0x4400_0002);
        // Thread exit(42)
        worker_code.push(encode_addi(11, 0, 41));
        worker_code.push(encode_addi(3, 0, 42));
        worker_code.push(0x4400_0002);

        let mut all_code = main_code;
        all_code.extend_from_slice(&worker_code);

        let rodata_addr = code_start + (all_code.len() as u32) * 4;
        let [m_hi, m_lo] = encode_li32(4, rodata_addr);
        all_code[patch_m_idx] = m_hi;
        all_code[patch_m_idx + 1] = m_lo;
        let [wmsg_hi, wmsg_lo] = encode_li32(4, rodata_addr + 1);
        all_code[patch_w_idx] = wmsg_hi;
        all_code[patch_w_idx + 1] = wmsg_lo;

        let elf = test_elf::build_ppc64_elf(load_vaddr, &all_code, b"MW");
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(42));
        assert_eq!(res.tty_output, "MW");
    }

    #[test]
    fn test_deadlock_detected_cleanly() {
        // Main thread creates non-recursive mutex, locks it, then tries to lock it again -> Deadlock
        let code = [
            encode_addi(11, 0, 100), // sys_mutex_create
            encode_addi(3, 1, 0),
            encode_addi(4, 0, 0),
            0x4400_0002,
            encode_addi(11, 0, 102), // lock #1
            encode_lwz(3, 1, 0),
            0x4400_0002,
            encode_addi(11, 0, 102), // lock #2 -> blocks forever
            encode_lwz(3, 1, 0),
            0x4400_0002,
        ];
        let elf = test_elf::build_ppc64_elf(0x0001_0000, &code, &[]);
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::Deadlock);
    }

    #[test]
    fn test_vfs_and_hle_stub_call_elf_end_to_end() {
        let root = std::env::temp_dir().join("cellforge_app_vfs_hle_test");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Discover stub address for cellSysutilCheckCallback
        let tmp_mem = MemoryBus::new().unwrap();
        let mut reg = HleRegistry::new();
        reg.install_default_stubs(&tmp_mem).unwrap();
        let check_cb_addr = reg.lookup_stub_addr("cellSysutil", 0x189A_74DA).unwrap();
        assert_eq!(check_cb_addr, HLE_STUB_PAGE);

        let load_vaddr: u32 = 0x0001_0000;
        let code_start = load_vaddr + 16;
        let mut code: Vec<u32> = Vec::new();
        // 1. Call cellSysutilCheckCallback via mtctr + bctrl -> returns CELL_OK (0) in r3
        code.extend_from_slice(&encode_li32(12, check_cb_addr));
        code.push(encode_mtctr(12));
        code.push(encode_bctrl());
        // 2. Open "/dev_hdd0/hi.txt" with O_RDWR|O_CREAT|O_TRUNC (0x0242)
        let patch_path_idx = code.len();
        code.push(0);
        code.push(0);
        code.push(encode_addi(11, 0, 801)); // sys_fs_open
        code.push(encode_addi(4, 0, 0x0242));
        code.push(encode_addi(5, 1, 0)); // out fd*
        code.push(0x4400_0002);
        // 3. Write "OK" (2 bytes) to fd
        let patch_data_idx = code.len();
        code.push(0);
        code.push(0);
        code.push(encode_addi(11, 0, 803)); // sys_fs_write
        code.push(encode_lwz(3, 1, 0));
        code.push(encode_addi(5, 0, 2));
        code.push(encode_addi(6, 0, 0));
        code.push(0x4400_0002);
        // 4. Close fd
        code.push(encode_addi(11, 0, 804));
        code.push(encode_lwz(3, 1, 0));
        code.push(0x4400_0002);
        // 5. Exit(0)
        code.push(encode_addi(11, 0, 3));
        code.push(encode_addi(3, 0, 0));
        code.push(0x4400_0002);

        let rodata_addr = code_start + (code.len() as u32) * 4;
        let path_bytes = b"/dev_hdd0/hi.txt\0";
        let data_bytes = b"OK";
        let [p_hi, p_lo] = encode_li32(3, rodata_addr);
        code[patch_path_idx] = p_hi;
        code[patch_path_idx + 1] = p_lo;
        let [d_hi, d_lo] = encode_li32(4, rodata_addr + path_bytes.len() as u32);
        code[patch_data_idx] = d_hi;
        code[patch_data_idx + 1] = d_lo;

        let mut rodata = Vec::new();
        rodata.extend_from_slice(path_bytes);
        rodata.extend_from_slice(data_bytes);

        let elf = test_elf::build_ppc64_elf(load_vaddr, &code, &rodata);
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                mounts: vec![("/dev_hdd0".to_owned(), root.clone())],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(0));
        assert_eq!(std::fs::read_to_string(root.join("hi.txt")).unwrap(), "OK");
        let _ = std::fs::remove_dir_all(&root);
    }
}
