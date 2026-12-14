# CellForge PS3 Emulator — Phase 0 (Foundation & Bring-up) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Phase 0 foundation of the `cellforge` PS3 emulator in Rust — 4 GB Big-Endian virtual memory bus, core PowerPC64 PPU interpreter, ELF64 BE loader, minimal LV2 syscall kernel, and CLI runner that boots a synthetic PPC64 ELF printing `"Hello from PS3 PPU!\n"` and exiting cleanly.

**Architecture:** Modular Cargo workspace (`cellforge-memory`, `cellforge-ppu`, `cellforge-loader`, `cellforge-lv2`, `cellforge-app`) targeting Windows 11 x86-64. `cellforge-memory` reserves a flat 4 GB virtual address range via Win32 `VirtualAlloc` with page-level commit tracking so raw access stays lock-free while unmapped accesses return safe errors; `cellforge-ppu` exposes a `#[repr(C)] PpuThreadState` and `PpuBackend` trait for future JIT; `cellforge-lv2` dispatches `sc` syscalls and captures TTY output; `cellforge-app` drives execution with optional instruction/syscall tracing.

**Tech Stack:** Rust (Edition 2021, Cargo Workspace), `windows-sys` (Win32 `VirtualAlloc`/`VirtualFree` only), `thiserror`, `clap` (CLI). Zero Vulkan/GUI dependencies in Phase 0 (deferred to Phase 2 per spec).

**Spec:** `docs/superpowers/specs/2026-12-14-ps3-emulator-design.md`

## Global Constraints

- Target host: Windows 11 Pro x86-64 (AMD Ryzen 5 5600X, GTX 1080 Ti, 16 GB RAM).
- Project root: `C:\Users\ggt64\.gemini\antigravity\scratch\ps3-emu`, workspace/project name: `cellforge`.
- Memory bus MUST NOT wrap the 256 MB RAM in a `Mutex`; it uses a single isolated `unsafe` flat 4 GB `VirtualAlloc` reservation with Big-Endian accessors and 128-byte reservation tracking.
- `PpuThreadState` MUST be `#[repr(C)]` so Phase 5 JIT code can index registers by fixed offset.
- Phase 0 MUST be 100% firmware-free and self-testable via `cargo test` without installing an external PS3 SDK (`ps3toolchain`).
- No game-specific hacks; no copyrighted Sony keys or firmware files committed to the repository.

## Review Focus

1. **Unmapped memory access safety:** Reading or writing an uncommitted address inside the 4 GB VA space must return `Err(MemoryError::Unmapped(addr))` instead of triggering a Windows `STATUS_ACCESS_VIOLATION`. (Pinned by `test_unmapped_access_returns_error` in Task 1.)
2. **Cross-page boundary & Big-Endian integrity:** A multi-byte read/write spanning a committed page into an uncommitted page must return `Err(MemoryError::Unmapped)` without partial writes, and all integers must be stored/loaded in strict Big-Endian byte order. (Pinned by `test_cross_page_unmapped_and_big_endian` in Task 1.)
3. **Unimplemented PPU opcode handling:** Executing an unknown opcode must return `Ok(StepOutcome::Unimplemented(raw_opcode))` without panicking or silently advancing past it. (Pinned by `test_unimplemented_opcode_returns_outcome` in Task 2.)
4. **Malformed or non-PPC64 ELF rejection:** Passing a truncated buffer, little-endian x86-64 ELF, or out-of-bounds `PT_LOAD` segment must return a descriptive `LoaderError` without panicking. (Pinned by `test_rejects_malformed_and_non_ppc64_elf` in Task 3.)
5. **Invalid syscall pointers & infinite-loop guard:** Passing an unmapped buffer pointer to `sys_tty_write` must return `CELL_EFAULT` (`0x8001_000D`) in `r3` instead of crashing, and the runner must halt cleanly when `--max-steps` is exceeded. (Pinned by `test_sys_tty_write_invalid_pointer_returns_efault` in Task 4 and `test_max_steps_guard_stops_infinite_loop` in Task 5.)

---

### File Structure

```text
C:\Users\ggt64\.gemini\antigravity\scratch\ps3-emu/
├── Cargo.toml
├── .gitignore
├── crates/
│   ├── cellforge-memory/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # MemoryBus (4 GB VirtualAlloc VA, page table, BE read/write)
│   │       └── reservation.rs    # 128-byte cache-line LL/SC reservation manager
│   ├── cellforge-ppu/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # PpuBackend trait, StepOutcome, PpuError
│   │       ├── state.rs          # #[repr(C)] PpuThreadState (GPR, FPR, VR, CR, LR, CTR, XER, PC)
│   │       └── interpreter.rs    # Core PowerPC64 instruction decoder & interpreter
│   ├── cellforge-loader/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # Elf64Loader, LoadedImage (entry, toc, segments), LoaderError
│   │       └── test_elf.rs       # Synthetic Big-Endian PPC64 ELF builder for tests & --demo
│   ├── cellforge-lv2/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # Lv2Kernel, SyscallOutcome, CELL_* error codes
│   │       └── syscalls.rs       # sys_process_getpid, sys_process_exit, sys_memory_*, sys_tty_write
│   └── cellforge-app/
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs            # Emulator runner (step loop, trace logging, max-steps guard)
│           └── main.rs           # CLI entrypoint (--demo, <elf-path>, --trace, --max-steps)
```

---

### Task 1: Workspace Initialization & `cellforge-memory` (4 GB BE Virtual Memory + LL/SC Reservations)

**Files:**
- Create: `Cargo.toml`
- Create: `.gitignore`
- Create: `crates/cellforge-memory/Cargo.toml`
- Create: `crates/cellforge-memory/src/reservation.rs`
- Create: `crates/cellforge-memory/src/lib.rs`

**Interfaces:**
- Consumes: Win32 `VirtualAlloc` / `VirtualFree` (`windows-sys`), `thiserror`.
- Produces:
  - `pub const PAGE_SIZE: u32 = 0x10000;` (64 KB PS3 page granularity)
  - `pub const MAIN_RAM_BASE: u32 = 0x2000_0000;`
  - `pub const STACK_BASE: u32 = 0xD000_0000;`
  - `pub enum MemoryError { Unmapped(u32), AlreadyMapped(u32), InvalidRange { addr: u32, len: u32 }, OutOfMemory, Win32(u32) }`
  - `pub struct MemoryBus` (`Send + Sync`, `Drop` frees the 4 GB reservation):
    - `pub fn new() -> Result<Self, MemoryError>`
    - `pub fn map_region(&self, addr: u32, size: u32) -> Result<(), MemoryError>` (commits 64 KB-aligned pages)
    - `pub fn unmap_region(&self, addr: u32, size: u32) -> Result<(), MemoryError>`
    - `pub fn is_mapped(&self, addr: u32, len: u32) -> bool`
    - `pub fn read_u8(&self, addr: u32) -> Result<u8, MemoryError>`
    - `pub fn read_u16(&self, addr: u32) -> Result<u16, MemoryError>`
    - `pub fn read_u32(&self, addr: u32) -> Result<u32, MemoryError>`
    - `pub fn read_u64(&self, addr: u32) -> Result<u64, MemoryError>`
    - `pub fn write_u8(&self, addr: u32, val: u8) -> Result<(), MemoryError>`
    - `pub fn write_u16(&self, addr: u32, val: u16) -> Result<(), MemoryError>`
    - `pub fn write_u32(&self, addr: u32, val: u32) -> Result<(), MemoryError>`
    - `pub fn write_u64(&self, addr: u32, val: u64) -> Result<(), MemoryError>`
    - `pub fn read_bytes(&self, addr: u32, out: &mut [u8]) -> Result<(), MemoryError>`
    - `pub fn write_bytes(&self, addr: u32, data: &[u8]) -> Result<(), MemoryError>`
    - `pub fn reserve_line(&self, thread_id: u32, addr: u32) -> Result<u32, MemoryError>` (`lwarx` helper — reserves 128-byte line and returns `read_u32`)
    - `pub fn store_conditional_u32(&self, thread_id: u32, addr: u32, val: u32) -> Result<bool, MemoryError>` (`stwcx.` helper — succeeds iff reservation still valid, invalidates competing reservations on same 128-byte line)

- [ ] **Step 1: Initialize git repo, root `Cargo.toml`, `.gitignore`, and `crates/cellforge-memory/Cargo.toml`**

Initialize git in `C:\Users\ggt64\.gemini\antigravity\scratch\ps3-emu` (if not already initialized). Add workspace root `Cargo.toml` with `members = ["crates/cellforge-memory"]` (extended as each crate is added) and `windows-sys` with `Win32_System_Memory` feature.

- [ ] **Step 2: Write failing tests in `crates/cellforge-memory/src/lib.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unmapped_access_returns_error() {
        let mem = MemoryBus::new().unwrap();
        assert!(matches!(mem.read_u32(0x1000_0000), Err(MemoryError::Unmapped(0x1000_0000))));
        assert!(matches!(mem.write_u32(0x1000_0000, 0xDEAD_BEEF), Err(MemoryError::Unmapped(0x1000_0000))));
    }

    #[test]
    fn test_cross_page_unmapped_and_big_endian() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0000, 0x1234_5678).unwrap();
        let mut raw = [0u8; 4];
        mem.read_bytes(0x2000_0000, &mut raw).unwrap();
        assert_eq!(raw, [0x12, 0x34, 0x56, 0x78]);
        assert_eq!(mem.read_u32(0x2000_0000).unwrap(), 0x1234_5678);

        // Straddling last 2 bytes of mapped page into unmapped next page must fail without partial write
        let boundary = 0x2000_0000 + PAGE_SIZE - 2;
        mem.write_u16(boundary, 0xAAAA).unwrap();
        assert!(matches!(mem.write_u32(boundary, 0x1122_3344), Err(MemoryError::Unmapped(_))));
        assert_eq!(mem.read_u16(boundary).unwrap(), 0xAAAA);
        assert!(matches!(mem.read_u32(boundary), Err(MemoryError::Unmapped(_))));
    }

    #[test]
    fn test_ll_sc_reservation_and_invalidation() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0080, 42).unwrap();

        let v = mem.reserve_line(1, 0x2000_0080).unwrap();
        assert_eq!(v, 42);
        // Another write to the same 128-byte cache line invalidates thread 1's reservation
        mem.write_u32(0x2000_0084, 99).unwrap();
        assert!(!mem.store_conditional_u32(1, 0x2000_0080, 43).unwrap());
        assert_eq!(mem.read_u32(0x2000_0080).unwrap(), 42);

        // Fresh reservation without interference succeeds
        assert_eq!(mem.reserve_line(1, 0x2000_0080).unwrap(), 42);
        assert!(mem.store_conditional_u32(1, 0x2000_0080, 43).unwrap());
        assert_eq!(mem.read_u32(0x2000_0080).unwrap(), 43);
    }
}
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cargo test -p cellforge-memory`
Expected: FAIL (unimplemented stubs / compile error).

- [ ] **Step 4: Implement `ReservationTable` in `reservation.rs` and `MemoryBus` in `lib.rs`**

Use `VirtualAlloc(null_mut(), 1usize << 32, MEM_RESERVE, PAGE_NOACCESS)` for the 4 GB base pointer, a lock-free `Box<[AtomicU8; 65536]>` page-commit bitmap (1 byte per 64 KB PS3 page = 64 KB total) to check `is_mapped` before any raw pointer dereference, and `VirtualAlloc(base + offset, size, MEM_COMMIT, PAGE_READWRITE)` / `VirtualFree(..., MEM_DECOMMIT)` for `map_region`/`unmap_region`. Invalidate matching 128-byte cache lines (`addr & !0x7F`) on writes when reservations are active.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test -p cellforge-memory`
Expected: PASS (3/3 tests pass).

- [ ] **Step 6: Commit**

```powershell
git add Cargo.toml .gitignore docs/superpowers/specs/2026-12-14-ps3-emulator-design.md docs/superpowers/plans/2026-12-14-phase0-foundation.md crates/cellforge-memory
git commit -m "feat(memory): add 4GB big-endian virtual memory bus and LL/SC reservations"
```

---

### Task 2: `cellforge-ppu` (PPU State & Core PowerPC64 Interpreter)

**Files:**
- Modify: `Cargo.toml` (add `crates/cellforge-ppu` to workspace members)
- Create: `crates/cellforge-ppu/Cargo.toml`
- Create: `crates/cellforge-ppu/src/state.rs`
- Create: `crates/cellforge-ppu/src/interpreter.rs`
- Create: `crates/cellforge-ppu/src/lib.rs`

**Interfaces:**
- Consumes: `cellforge_memory::{MemoryBus, MemoryError}`.
- Produces:
  - `#[repr(C)] pub struct PpuThreadState`:
    - `pub gpr: [u64; 32]`
    - `pub fpr: [f64; 32]`
    - `pub vr: [[u32; 4]; 32]`
    - `pub cr: u32`
    - `pub xer: u64`
    - `pub lr: u64`
    - `pub ctr: u64`
    - `pub pc: u64`
    - `pub thread_id: u32`
    - `pub fn new(thread_id: u32) -> Self`
    - `pub fn set_cr_field(&mut self, field: u8, val: u8)` / `pub fn cr_bit(&self, bit: u8) -> bool`
  - `pub enum StepOutcome { Continue, Syscall, Trap, Unimplemented(u32) }`
  - `pub trait PpuBackend { fn step(&mut self, state: &mut PpuThreadState, mem: &MemoryBus) -> Result<StepOutcome, MemoryError>; }`
  - `pub struct PpuInterpreter;` implementing `PpuBackend` supporting Phase 0 PowerPC64 ISA subset:
    - ALU/Imm: `addi`, `addis`, `ori`, `oris`, `xori`, `andi.`, `add`/`add.`, `subf`/`subf.`, `or`/`or.`, `and`/`and.`, `xor`, `neg`, `mullw`, `divw`, `divwu`, `extsw`, `rlwinm`, `rldicl`, `rldicr`, `slw`, `srw`, `srawi`
    - Compare: `cmpi`, `cmpli`, `cmp`, `cmpl` (supporting both 32-bit `L=0` and 64-bit `L=1` modes)
    - Branch: `b`/`bl`/`ba`/`bla`, `bc`/`bcl`, `bclr`/`bclrl` (`blr`), `bcctr`/`bcctrl` (`bctr`)
    - Load/Store: `lbz`, `lhz`, `lwz`, `lwzu`, `ld`, `stb`, `sth`, `stw`, `stwu`, `std`, `lwarx`, `stwcx.`
    - SPR/System: `mfspr` / `mtspr` (XER=1, LR=8, CTR=9), `sc` (`0x4400_0002` advances `pc += 4` and returns `StepOutcome::Syscall`)

- [ ] **Step 1: Add `cellforge-ppu` crate to workspace and write failing tests in `crates/cellforge-ppu/src/interpreter.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::{MemoryBus, PAGE_SIZE};

    #[test]
    fn test_arithmetic_loop_and_memory_store() {
        // Program: sum 1..=5 into r3, store to 0x2000_1000, execute sc
        // li r3, 0        (addi r3, 0, 0)       -> 0x3860_0000
        // li r4, 1        (addi r4, 0, 1)       -> 0x3880_0001
        // li r5, 5        (addi r5, 0, 5)       -> 0x38A0_0005
        // loop:
        // add r3, r3, r4                        -> 0x7C63_2214
        // addi r4, r4, 1                        -> 0x3884_0001
        // cmpw cr0, r4, r5                      -> 0x7C04_2800
        // ble loop (-12 bytes)                  -> 0x4081_FFF4
        // lis r6, 0x2000                        -> 0x3CC0_2000
        // stw r3, 0x1000(r6)                    -> 0x9066_1000
        // sc                                    -> 0x4400_0002
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        let prog: [u32; 10] = [
            0x3860_0000, 0x3880_0001, 0x38A0_0005,
            0x7C63_2214, 0x3884_0001, 0x7C04_2800, 0x4081_FFF4,
            0x3CC0_2000, 0x9066_1000, 0x4400_0002,
        ];
        for (i, insn) in prog.iter().enumerate() {
            mem.write_u32(0x2000_0000 + (i as u32) * 4, *insn).unwrap();
        }
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        let mut interp = PpuInterpreter;
        let mut outcome = StepOutcome::Continue;
        for _ in 0..100 {
            outcome = interp.step(&mut state, &mem).unwrap();
            if outcome != StepOutcome::Continue { break; }
        }
        assert_eq!(outcome, StepOutcome::Syscall);
        assert_eq!(state.gpr[3], 15);
        assert_eq!(mem.read_u32(0x2000_1000).unwrap(), 15);
    }

    #[test]
    fn test_unimplemented_opcode_returns_outcome() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0000, 0x0000_0000).unwrap();
        let mut state = PpuThreadState::new(1);
        state.pc = 0x2000_0000;
        let mut interp = PpuInterpreter;
        let outcome = interp.step(&mut state, &mem).unwrap();
        assert_eq!(outcome, StepOutcome::Unimplemented(0x0000_0000));
        assert_eq!(state.pc, 0x2000_0000);
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p cellforge-ppu`
Expected: FAIL.

- [ ] **Step 3: Implement `PpuThreadState` (`state.rs`), `PpuBackend` (`lib.rs`), and `PpuInterpreter` (`interpreter.rs`)**

Follow PowerISA big-endian bit numbering (bit 0 = MSB `1 << 31`, bit 31 = LSB `1`). Note that for `addi`/`addis`/load/store `rA == 0` means literal `0` (not `gpr[0]`), and `cr0` update (`Rc=1`) compares the 64-bit result against 0 (signed) in 64-bit mode. On `StepOutcome::Unimplemented(raw)`, leave `state.pc` pointing at the failing instruction.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p cellforge-ppu`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add Cargo.toml crates/cellforge-ppu
git commit -m "feat(ppu): add PpuThreadState and core PowerPC64 interpreter"
```

---

### Task 3: `cellforge-loader` (ELF64 Big-Endian PPC64 Loader & Synthetic Test ELF Builder)

**Files:**
- Modify: `Cargo.toml` (add `crates/cellforge-loader` to workspace members)
- Create: `crates/cellforge-loader/Cargo.toml`
- Create: `crates/cellforge-loader/src/lib.rs`
- Create: `crates/cellforge-loader/src/test_elf.rs`

**Interfaces:**
- Consumes: `cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE}`.
- Produces:
  - `pub enum LoaderError { InvalidMagic, NotElf64BigEndian, UnsupportedMachine(u16), TruncatedFile, InvalidSegment, Memory(MemoryError) }`
  - `pub struct LoadedImage { pub entry_pc: u64, pub entry_toc: u64, pub segments: Vec<LoadedSegment> }`
  - `pub struct LoadedSegment { pub vaddr: u32, pub mem_size: u32, pub file_size: u32, pub flags: u32 }`
  - `pub fn load_elf64(bytes: &[u8], mem: &MemoryBus) -> Result<LoadedImage, LoaderError>`:
    - Validates `\x7FELF`, `EI_CLASS == 2` (64-bit), `EI_DATA == 2` (Big-Endian), `e_machine == 21` (`EM_PPC64`).
    - Maps page-aligned regions for each `PT_LOAD` (`p_type == 1`) segment, copies `p_filesz` bytes, zero-fills BSS (`p_memsz - p_filesz`).
    - Reads the OPD (Official Procedure Descriptor) at `e_entry`: `entry_pc = read_u64(e_entry)`, `entry_toc = read_u64(e_entry + 8)`.
  - `pub mod test_elf`:
    - `pub fn build_ppc64_elf(load_vaddr: u32, code: &[u32], rodata: &[u8]) -> Vec<u8>` (builds a valid Big-Endian PPC64 ELF64 binary with an OPD descriptor pointing to `code`, a `PT_LOAD` segment containing OPD + code + rodata, ready for `load_elf64`)
    - `pub fn build_hello_world_elf() -> Vec<u8>` (assembles a PPC64 ELF that calls `sys_tty_write(1, msg_addr, msg_len, written_ptr)` with `"Hello from PS3 PPU!\n"` and then `sys_process_exit(0)`)

- [ ] **Step 1: Add `cellforge-loader` to workspace and write failing tests in `crates/cellforge-loader/src/lib.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::MemoryBus;

    #[test]
    fn test_loads_synthetic_ppc64_elf_and_resolves_opd() {
        let mem = MemoryBus::new().unwrap();
        let elf = test_elf::build_hello_world_elf();
        let img = load_elf64(&elf, &mem).unwrap();
        assert!(img.entry_pc >= 0x0001_0000);
        assert!(!img.segments.is_empty());
        // First instruction at entry_pc should be readable and non-zero
        let first_insn = mem.read_u32(img.entry_pc as u32).unwrap();
        assert_ne!(first_insn, 0);
    }

    #[test]
    fn test_rejects_malformed_and_non_ppc64_elf() {
        let mem = MemoryBus::new().unwrap();
        assert!(matches!(load_elf64(&[0x7F, b'E', b'L'], &mem), Err(LoaderError::TruncatedFile)));
        assert!(matches!(load_elf64(&[0u8; 64], &mem), Err(LoaderError::InvalidMagic)));

        // Valid ELF64 magic, but little-endian (EI_DATA = 1)
        let mut le_elf = [0u8; 64];
        le_elf[0..4].copy_from_slice(b"\x7FELF");
        le_elf[4] = 2; // 64-bit
        le_elf[5] = 1; // Little-Endian
        assert!(matches!(load_elf64(&le_elf, &mem), Err(LoaderError::NotElf64BigEndian)));

        // Big-endian ELF64, but x86-64 machine (62) instead of PPC64 (21)
        let mut x86_elf = [0u8; 64];
        x86_elf[0..4].copy_from_slice(b"\x7FELF");
        x86_elf[4] = 2;
        x86_elf[5] = 2;
        x86_elf[18..20].copy_from_slice(&62u16.to_be_bytes());
        assert!(matches!(load_elf64(&x86_elf, &mem), Err(LoaderError::UnsupportedMachine(62))));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p cellforge-loader`
Expected: FAIL.

- [ ] **Step 3: Implement `load_elf64` in `lib.rs` and `build_ppc64_elf`/`build_hello_world_elf` in `test_elf.rs`**

Parse ELF64 Big-Endian headers directly with safe slice bounds checks (no external ELF parser needed). Round segment mappings down/up to `PAGE_SIZE` (`0x10000`) and skip already-mapped pages if two `PT_LOAD` segments share a 64 KB boundary.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p cellforge-loader`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add Cargo.toml crates/cellforge-loader
git commit -m "feat(loader): add Big-Endian PPC64 ELF64 loader and synthetic test ELF builder"
```

---

### Task 4: `cellforge-lv2` (LV2 Kernel HLE & Minimal Syscall Dispatcher)

**Files:**
- Modify: `Cargo.toml` (add `crates/cellforge-lv2` to workspace members)
- Create: `crates/cellforge-lv2/Cargo.toml`
- Create: `crates/cellforge-lv2/src/syscalls.rs`
- Create: `crates/cellforge-lv2/src/lib.rs`

**Interfaces:**
- Consumes: `cellforge_memory::{MemoryBus, MemoryError, MAIN_RAM_BASE, PAGE_SIZE}`, `cellforge_ppu::PpuThreadState`.
- Produces:
  - `pub const CELL_OK: u64 = 0;`
  - `pub const CELL_EINVAL: u64 = 0x8001_0002;`
  - `pub const CELL_ENOMEM: u64 = 0x8001_0004;`
  - `pub const CELL_EFAULT: u64 = 0x8001_000D;`
  - `pub enum SyscallOutcome { Continue, ProcessExit(i32), Unhandled(u64) }`
  - `pub struct Lv2Kernel`:
    - `pub fn new() -> Self`
    - `pub fn handle_syscall(&mut self, state: &mut PpuThreadState, mem: &MemoryBus) -> SyscallOutcome`
    - `pub fn tty_output(&self) -> &str`
    - `pub fn exit_code(&self) -> Option<i32>`
  - Implemented syscalls (`state.gpr[11]` = syscall number, `gpr[3..=10]` = args, return value written to `state.gpr[3]`):
    - `1` (`sys_process_getpid`): returns `1`
    - `3` (`sys_process_exit`): records `r3 as i32` and returns `SyscallOutcome::ProcessExit(code)`
    - `348` (`sys_memory_allocate`): allocates `r3` bytes (aligned to 64 KB / 1 MB per `r4` flags) from `MAIN_RAM_BASE` bump/free-list allocator, maps pages in `mem`, writes allocated u32 address to `r5`, returns `CELL_OK` or `CELL_EFAULT`/`CELL_ENOMEM`
    - `349` (`sys_memory_free`): unmaps region previously allocated at `r3`, returns `CELL_OK` or `CELL_EINVAL`
    - `403` (`sys_tty_write`): validates `r4` (`buf_addr`) and `r5` (`len`), reads bytes from `mem`, appends UTF-8 lossy text to internal TTY buffer, writes `len as u32` to `r6` (if non-zero), returns `CELL_OK` or `CELL_EFAULT`

- [ ] **Step 1: Add `cellforge-lv2` to workspace and write failing tests in `crates/cellforge-lv2/src/lib.rs`**

```rust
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
        state.gpr[11] = 403; // sys_tty_write
        state.gpr[3] = 1;    // stdout
        state.gpr[4] = 0x2000_0100;
        state.gpr[5] = msg.len() as u64;
        state.gpr[6] = 0x2000_0200;

        assert_eq!(kernel.handle_syscall(&mut state, &mem), SyscallOutcome::Continue);
        assert_eq!(state.gpr[3], CELL_OK);
        assert_eq!(mem.read_u32(0x2000_0200).unwrap(), msg.len() as u32);
        assert_eq!(kernel.tty_output(), "Hello LV2\n");

        state.gpr[11] = 3; // sys_process_exit
        state.gpr[3] = 0;
        assert_eq!(kernel.handle_syscall(&mut state, &mem), SyscallOutcome::ProcessExit(0));
        assert_eq!(kernel.exit_code(), Some(0));
    }

    #[test]
    fn test_sys_tty_write_invalid_pointer_returns_efault() {
        let mem = MemoryBus::new().unwrap();
        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);
        state.gpr[11] = 403;
        state.gpr[3] = 1;
        state.gpr[4] = 0x5000_0000; // unmapped
        state.gpr[5] = 16;
        state.gpr[6] = 0;

        assert_eq!(kernel.handle_syscall(&mut state, &mem), SyscallOutcome::Continue);
        assert_eq!(state.gpr[3], CELL_EFAULT);
    }

    #[test]
    fn test_sys_memory_allocate_and_free() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);

        state.gpr[11] = 348; // sys_memory_allocate
        state.gpr[3] = PAGE_SIZE as u64;
        state.gpr[4] = 0x200; // 64KB page size flag
        state.gpr[5] = 0xD000_0000;
        assert_eq!(kernel.handle_syscall(&mut state, &mem), SyscallOutcome::Continue);
        assert_eq!(state.gpr[3], CELL_OK);

        let alloc_addr = mem.read_u32(0xD000_0000).unwrap();
        assert!(mem.is_mapped(alloc_addr, PAGE_SIZE));

        state.gpr[11] = 349; // sys_memory_free
        state.gpr[3] = alloc_addr as u64;
        assert_eq!(kernel.handle_syscall(&mut state, &mem), SyscallOutcome::Continue);
        assert_eq!(state.gpr[3], CELL_OK);
        assert!(!mem.is_mapped(alloc_addr, PAGE_SIZE));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p cellforge-lv2`
Expected: FAIL.

- [ ] **Step 3: Implement `Lv2Kernel` and `syscalls.rs`**

Track allocated memory regions in a `HashMap<u32, u32>` (`base_addr -> size`) with next-pointer starting at `MAIN_RAM_BASE` (`0x2000_0000`). Cap single `sys_tty_write` reads to a reasonable sanity limit (e.g. 1 MB) or validate `mem.is_mapped(addr, len)` first so bogus lengths return `CELL_EFAULT`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p cellforge-lv2`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add Cargo.toml crates/cellforge-lv2
git commit -m "feat(lv2): add LV2 kernel HLE with tty, memory, and process syscalls"
```

---

### Task 5: `cellforge-app` (CLI Runner, Trace Logger & End-to-End PS3 Hello World)

**Files:**
- Modify: `Cargo.toml` (add `crates/cellforge-app` to workspace members)
- Create: `crates/cellforge-app/Cargo.toml`
- Create: `crates/cellforge-app/src/lib.rs`
- Create: `crates/cellforge-app/src/main.rs`

**Interfaces:**
- Consumes: `cellforge_memory`, `cellforge_ppu`, `cellforge_loader`, `cellforge_lv2`.
- Produces:
  - `pub struct RunConfig { pub trace: bool, pub max_steps: u64 }`
  - `pub struct RunResult { pub exit_code: Option<i32>, pub steps: u64, pub tty_output: String, pub halt_reason: HaltReason }`
  - `pub enum HaltReason { ProcessExit(i32), MaxStepsReached, UnimplementedOpcode { pc: u64, opcode: u32 }, UnhandledSyscall { pc: u64, number: u64 }, MemoryFault { pc: u64, err: MemoryError }, Trap { pc: u64 } }`
  - `pub fn run_elf_bytes(elf_bytes: &[u8], cfg: &RunConfig) -> Result<RunResult, LoaderError>`
  - CLI binary `cellforge`:
    - `cellforge --demo [--trace] [--max-steps N]`
    - `cellforge <path-to-elf> [--trace] [--max-steps N]`

- [ ] **Step 1: Add `cellforge-app` to workspace and write failing end-to-end tests in `crates/cellforge-app/src/lib.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_loader::test_elf;

    #[test]
    fn test_runs_hello_world_elf_end_to_end() {
        let elf = test_elf::build_hello_world_elf();
        let res = run_elf_bytes(&elf, &RunConfig { trace: false, max_steps: 10_000 }).unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(0));
        assert_eq!(res.exit_code, Some(0));
        assert_eq!(res.tty_output, "Hello from PS3 PPU!\n");
    }

    #[test]
    fn test_max_steps_guard_stops_infinite_loop() {
        // Single instruction: `b .` (branch to self: 0x4800_0000)
        let elf = test_elf::build_ppc64_elf(0x0001_0000, &[0x4800_0000], &[]);
        let res = run_elf_bytes(&elf, &RunConfig { trace: false, max_steps: 50 }).unwrap();
        assert_eq!(res.halt_reason, HaltReason::MaxStepsReached);
        assert_eq!(res.steps, 50);
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p cellforge-app`
Expected: FAIL.

- [ ] **Step 3: Implement `run_elf_bytes` in `lib.rs` and CLI in `main.rs`**

Allocate a 1 MB stack at `STACK_BASE` (`0xD000_0000`), initialize `state.gpr[1]` (stack pointer) to `STACK_BASE + 0x10_0000 - 0x100`, set `state.pc = image.entry_pc`, `state.gpr[2] = image.entry_toc`, and run the PPU step + LV2 syscall loop up to `cfg.max_steps`. When `cfg.trace` is true, log `PC`, raw opcode, and syscall number/args/return to stderr. Print `tty_output` to stdout in `main.rs`.

- [ ] **Step 4: Run full workspace test suite and CLI smoke test**

Run: `cargo test --workspace`
Expected: All unit & integration tests across all 5 crates PASS.

Run: `cargo run -p cellforge-app -- --demo --trace`
Expected: Prints `Hello from PS3 PPU!` to stdout and exits with code 0.

- [ ] **Step 5: Commit**

```powershell
git add Cargo.toml crates/cellforge-app
git commit -m "feat(app): add CLI runner, trace logger, and end-to-end Phase 0 PS3 Hello World"
```
