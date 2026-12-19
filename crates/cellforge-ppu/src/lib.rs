pub mod fpu;
pub mod interpreter;
pub mod jit;
pub mod state;
pub mod vmx;

use cellforge_memory::{MemoryBus, MemoryError};
pub use interpreter::PpuInterpreter;
pub use jit::PpuJit;
pub use state::PpuThreadState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    Continue,
    Syscall,
    Trap,
    Unimplemented(u32),
}

pub trait PpuBackend {
    fn step(&mut self, state: &mut PpuThreadState, mem: &MemoryBus) -> Result<StepOutcome, MemoryError>;
}
