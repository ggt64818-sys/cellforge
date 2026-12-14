use cellforge_loader::{load_elf64, LoaderError};
use cellforge_lv2::{Lv2Kernel, SyscallOutcome};
use cellforge_memory::{MemoryBus, MemoryError, STACK_BASE};
use cellforge_ppu::{PpuBackend, PpuInterpreter, PpuThreadState, StepOutcome};

const STACK_SIZE: u32 = 0x10_0000; // 1 MiB PPU main thread stack

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub trace: bool,
    pub max_steps: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HaltReason {
    ProcessExit(i32),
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

    let mut state = PpuThreadState::new(1);
    state.pc = image.entry_pc;
    state.gpr[1] = u64::from(STACK_BASE + STACK_SIZE - 0x100);
    state.gpr[2] = image.entry_toc;

    let mut kernel = Lv2Kernel::new();
    let mut ppu = PpuInterpreter;
    let mut steps: u64 = 0;

    let halt_reason = loop {
        if steps >= cfg.max_steps {
            break HaltReason::MaxStepsReached;
        }
        let pc_before = state.pc;
        if cfg.trace {
            let opcode = u32::try_from(pc_before)
                .ok()
                .and_then(|a| mem.read_u32(a).ok())
                .unwrap_or(0);
            eprintln!(
                "[TRACE step={steps}] PC=0x{pc_before:08X} op=0x{opcode:08X} r3=0x{:X} r11={}",
                state.gpr[3], state.gpr[11]
            );
        }

        let outcome = match ppu.step(&mut state, &mem) {
            Ok(o) => o,
            Err(err) => {
                break HaltReason::MemoryFault { pc: pc_before, err };
            }
        };
        steps += 1;

        match outcome {
            StepOutcome::Continue => {}
            StepOutcome::Syscall => {
                let sc_num = state.gpr[11];
                if cfg.trace {
                    eprintln!(
                        "[LV2] syscall {sc_num} (r3=0x{:X}, r4=0x{:X}, r5=0x{:X}, r6=0x{:X})",
                        state.gpr[3], state.gpr[4], state.gpr[5], state.gpr[6]
                    );
                }
                match kernel.handle_syscall(&mut state, &mem) {
                    SyscallOutcome::Continue => {
                        if cfg.trace {
                            eprintln!("[LV2] -> r3=0x{:X}", state.gpr[3]);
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
    use cellforge_loader::test_elf;

    #[test]
    fn test_runs_hello_world_elf_end_to_end() {
        let elf = test_elf::build_hello_world_elf();
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                trace: false,
                max_steps: 10_000,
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
                trace: false,
                max_steps: 50,
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::MaxStepsReached);
        assert_eq!(res.steps, 50);
    }
}
