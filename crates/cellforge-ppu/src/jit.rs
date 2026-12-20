//! Native x86-64 basic-block JIT compiler for the Cell Broadband Engine PPU (PowerPC64).
//!
//! Compiles hot PowerPC64 basic blocks directly into Windows x86-64 machine code in an
//! executable `VirtualAlloc` arena. Any instruction not yet lowered, or any memory access
//! that hits an unmapped page, crosses a 64 KiB page boundary, or sees an active LL/SC
//! reservation, exits cleanly with exact `pc` / `timebase` / step count so `PpuInterpreter`
//! handles the instruction with 100% architectural fidelity.

use std::collections::HashMap;
use std::mem::offset_of;
use std::ptr;

use cellforge_memory::MemoryBus;
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE,
};

use crate::PpuThreadState;

const JIT_ARENA_SIZE: usize = 128 * 1024 * 1024; // 128 MiB RWX code cache
const MAX_BLOCK_INSNS: usize = 64;

const OFF_VR: i32 = offset_of!(PpuThreadState, vr) as i32;
const OFF_GPR: i32 = offset_of!(PpuThreadState, gpr) as i32;
const OFF_FPR: i32 = offset_of!(PpuThreadState, fpr) as i32;
const OFF_CR: i32 = offset_of!(PpuThreadState, cr) as i32;
const OFF_XER: i32 = offset_of!(PpuThreadState, xer) as i32;
const OFF_FPSCR: i32 = offset_of!(PpuThreadState, fpscr) as i32;
const OFF_LR: i32 = offset_of!(PpuThreadState, lr) as i32;
const OFF_CTR: i32 = offset_of!(PpuThreadState, ctr) as i32;
const OFF_PC: i32 = offset_of!(PpuThreadState, pc) as i32;
const OFF_TB: i32 = offset_of!(PpuThreadState, timebase) as i32;

/// Native arena trampoline signature (Windows x64 ABI):
/// `rcx = state`, `rdx = mem_base`, `r8 = pages`, `r9 = active_res`,
/// `[rsp+40] = l1_ptr`, `[rsp+48] = max_steps` -> `rax = total steps executed`.
type JitEnterFn = unsafe extern "C" fn(
    state: *mut PpuThreadState,
    mem_base: *mut u8,
    pages: *const u8,
    active_res: *const usize,
    l1_ptr: *const L1Entry,
    max_steps: u64,
) -> u64;

#[derive(Clone, Copy)]
struct CompiledBlock {
    /// `null()` caches a known non-lowerable instruction at `first_word` so we never
    /// re-attempt compilation or allocate a `Vec` on every hit.
    entry: *const u8,
    first_word: u32,
    max_steps: u32,
}

/// 16-byte direct-mapped L1 entry read directly by the native x86-64 arena dispatcher!
#[repr(C)]
#[derive(Clone, Copy)]
struct L1Entry {
    pc: u32,         // offset 0
    max_steps: u32,  // offset 4
    entry: *const u8, // offset 8 (null = exit to Rust)
}

impl L1Entry {
    const EMPTY: Self = Self {
        pc: u32::MAX,
        max_steps: 0,
        entry: ptr::null(),
    };
}

/// Patchable static branch site waiting for `target_pc` to be compiled.
#[derive(Clone, Copy)]
struct ChainSite {
    cmp_imm_off: usize,
    jae_rel_off: usize,
    slow_jmp_off: usize,
}

pub struct PpuJit {
    arena: *mut u8,
    used: usize,
    enter_fn: Option<JitEnterFn>,
    dispatcher_off: usize,
    exit_off: usize,
    blocks: HashMap<u32, CompiledBlock>,
    /// Unresolved static branch/fallthrough sites waiting for `target_pc` compilation.
    pending_chains: HashMap<u32, Vec<ChainSite>>,
    /// Flat direct-mapped L1 lookup cache (`(pc >> 2) & 0xFFFF`), 16 bytes per entry.
    l1: Box<[L1Entry]>,
    stats_enabled: bool,
    jit_steps: u64,
    jit_blocks_run: u64,
    bail_counts: HashMap<u32, u64>,
}

// SAFETY: `PpuJit` is owned exclusively by one `EmulatorSession` and never shared across threads concurrently.
unsafe impl Send for PpuJit {}

impl Drop for PpuJit {
    fn drop(&mut self) {
        if self.stats_enabled {
            let avg = if self.jit_blocks_run > 0 {
                self.jit_steps as f64 / self.jit_blocks_run as f64
            } else {
                0.0
            };
            eprintln!(
                "[JIT STATS] blocks_compiled={} arena_kb={} jit_steps={} block_runs={} avg_insns_per_block={:.2}",
                self.blocks.len(),
                self.used / 1024,
                self.jit_steps,
                self.jit_blocks_run,
                avg
            );
            let mut bails: Vec<(u32, u64)> = self.bail_counts.iter().map(|(&k, &v)| (k, v)).collect();
            bails.sort_by(|a, b| b.1.cmp(&a.1));
            for (key, cnt) in bails.into_iter().take(20) {
                let op = key >> 16;
                let xo = key & 0xFFFF;
                eprintln!("  bail op={op:2} xo={xo:4} (0x{xo:03X}): {cnt}");
            }
        }
        if !self.arena.is_null() {
            unsafe {
                VirtualFree(self.arena.cast(), 0, MEM_RELEASE);
            }
        }
    }
}

impl Default for PpuJit {
    fn default() -> Self {
        Self::new()
    }
}

impl PpuJit {
    const L1_SIZE: usize = 65536;
    const L1_MASK: usize = Self::L1_SIZE - 1;

    pub fn new() -> Self {
        let arena = unsafe {
            VirtualAlloc(
                ptr::null(),
                JIT_ARENA_SIZE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>()
        };
        let mut jit = Self {
            arena,
            used: 0,
            enter_fn: None,
            dispatcher_off: 0,
            exit_off: 0,
            blocks: HashMap::with_capacity(4096),
            pending_chains: HashMap::with_capacity(2048),
            l1: vec![L1Entry::EMPTY; Self::L1_SIZE].into_boxed_slice(),
            stats_enabled: std::env::var_os("CELLFORGE_JIT_STATS").is_some(),
            jit_steps: 0,
            jit_blocks_run: 0,
            bail_counts: HashMap::new(),
        };
        jit.emit_trampoline();
        jit
    }

    pub fn clear(&mut self) {
        self.used = 0;
        self.blocks.clear();
        self.pending_chains.clear();
        self.l1.fill(L1Entry::EMPTY);
        self.emit_trampoline();
    }

    /// Emits `enter_jit`, `dispatcher`, and `exit_to_rust` at offset 0 of `self.arena`.
    /// All compiled blocks tail-jump directly to chained targets or `dispatcher` without returning to Rust!
    /// Hot PowerPC registers pinned across the entire JIT session:
    /// `R13 = gpr[1] (SP)`, `R14 = gpr[2] (TOC)`, `RBP = gpr[3] (arg0/ret)`, `R15d = CR`.
    fn emit_trampoline(&mut self) {
        if self.arena.is_null() {
            return;
        }
        let mut e = X64Emitter::new();
        // Prologue: push rbx, rsi, rdi, rbp, r12, r13, r14, r15 (64B pushed -> Win64 [rsp+40] at +104, [rsp+48] at +112)
        e.push_rbx();
        e.push_rsi();
        e.push_rdi();
        e.push_rbp();
        e.push_r12();
        e.push_r13();
        e.push_r14();
        e.push_r15();
        e.mov_r64_r64(RBX, RCX);    // rbx = state
        e.load_rsp_u64(RSI, 104);   // rsi = l1_ptr
        e.load_rsp_u64(RDI, 112);   // rdi = rem_steps
        e.mov_r64_r64(R12, RDI);    // r12 = initial_budget
        // Load pinned PowerPC registers from state memory
        e.load_state_u64_mem(R13, gpr_off(1));
        e.load_state_u64_mem(R14, gpr_off(2));
        e.load_state_u64_mem(RBP, gpr_off(3));
        e.load_state_u32_mem(R15, OFF_CR);

        // dispatcher:
        let dispatcher_off = e.code.len();
        e.load_state_u64_mem(RAX, OFF_PC);
        // Check (pc >> 32) == 0
        e.mov_r32_r32(RCX, RAX);
        e.cmp_r64_r64(RAX, RCX);
        let j1 = e.jcc_rel32(CC_NE);
        // Check (pc & 3) == 0
        e.test_r32_imm32(RCX, 3);
        let j2 = e.jcc_rel32(CC_NE);
        // rcx = ((eax >> 2) & 0xFFFF) * 16
        e.shr_r32_imm8(RCX, 2);
        e.and_r32_imm32(RCX, Self::L1_MASK as u32);
        e.shl_r64_imm8(RCX, 4);
        // cmp dword [rsi + rcx + 0], eax
        e.cmp_l1_pc_eax();
        let j3 = e.jcc_rel32(CC_NE);
        // mov r10d, dword [rsi + rcx + 4]; cmp r10, rdi; ja exit
        e.load_l1_max_steps_r10();
        e.cmp_r64_r64(R10, RDI);
        let j4 = e.jcc_rel32(CC_A);
        // mov r11, qword [rsi + rcx + 8]; test r11, r11; jz exit; jmp r11
        e.load_l1_entry_r11();
        e.test_r64_r64(R11, R11);
        let j5 = e.jcc_rel32(CC_E);
        e.jmp_r11();

        // exit_to_rust:
        let exit_off = e.code.len();
        for p in [j1, j2, j3, j4, j5] {
            e.patch_rel32(p, exit_off);
        }
        // Flush pinned PowerPC registers back to state memory
        e.store_state_u64_mem(gpr_off(1), R13);
        e.store_state_u64_mem(gpr_off(2), R14);
        e.store_state_u64_mem(gpr_off(3), RBP);
        e.store_state_u32_mem(OFF_CR, R15);
        // rax = r12 - rdi (total steps executed)
        e.mov_r64_r64(RAX, R12);
        e.sub_r64_r64(RAX, RDI);
        // state.timebase += rax * 16
        e.mov_r64_r64(RCX, RAX);
        e.shl_r64_imm8(RCX, 4);
        e.add_m64_r64(OFF_TB, RCX);
        e.pop_r15();
        e.pop_r14();
        e.pop_r13();
        e.pop_r12();
        e.pop_rbp();
        e.pop_rdi();
        e.pop_rsi();
        e.pop_rbx();
        e.ret();

        unsafe {
            ptr::copy_nonoverlapping(e.code.as_ptr(), self.arena, e.code.len());
            self.used = (e.code.len() + 15) & !15;
            self.dispatcher_off = dispatcher_off;
            self.exit_off = exit_off;
            self.enter_fn = Some(std::mem::transmute::<*mut u8, JitEnterFn>(self.arena));
        }
    }

    #[inline]
    fn record_bail(&mut self, word: u32) {
        if self.stats_enabled {
            let op = word >> 26;
            let xo = match op {
                31 | 59 | 63 | 19 => (word >> 1) & 0x3FF,
                30 => (word >> 2) & 0x7,
                4 => word & 0x7FF,
                _ => 0,
            };
            *self.bail_counts.entry((op << 16) | xo).or_insert(0) += 1;
        }
    }

    /// Executes compiled basic blocks back-to-back until `max_steps` is nearly exhausted
    /// or an unsupported/faulting instruction requires falling back to `PpuInterpreter::step`.
    /// Returns total instructions executed (`0` means fall back immediately).
    ///
    /// # Safety
    /// Caller MUST hold `mem.with_batch_read_lock` for the duration of this call.
    #[inline]
    pub unsafe fn run_block(
        &mut self,
        state: &mut PpuThreadState,
        mem: &MemoryBus,
        max_steps: u64,
    ) -> u64 {
        if self.arena.is_null() || max_steps == 0 {
            return 0;
        }
        let Some(enter_fn) = self.enter_fn else {
            return 0;
        };
        let (mem_base, pages_ptr, active_res_ptr) = mem.jit_raw_ptrs();
        let mut total_ran = 0u64;

        while total_ran < max_steps {
            // Clamp budget strictly below `i32::MAX` so unpatched `cmp rdi, i32::MAX; jae` sites never fire!
            let rem = (max_steps - total_ran).min(0x7FFF_FFFE);
            // Enter native x86-64 arena dispatcher — chains hundreds/thousands of blocks without returning!
            let s = enter_fn(
                state,
                mem_base,
                pages_ptr,
                active_res_ptr,
                self.l1.as_ptr(),
                rem,
            );
            total_ran += s;
            if self.stats_enabled && s > 0 {
                self.jit_steps += s;
                self.jit_blocks_run += 1;
            }
            if total_ran >= max_steps {
                break;
            }
            // Dispatcher exited: either L1 miss, unsupported instruction, budget < next block, or memory bailout.
            let pc = state.pc;
            if (pc >> 32) != 0 || (pc & 3) != 0 {
                break;
            }
            let pc32 = pc as u32;
            if *pages_ptr.add((pc32 >> 16) as usize) == 0 {
                break;
            }
            let cur_w0_raw = *mem_base.add(pc32 as usize).cast::<u32>();
            let l1_idx = ((pc32 >> 2) as usize) & Self::L1_MASK;
            let cur_l1 = *self.l1.get_unchecked(l1_idx);
            if cur_l1.pc == pc32 {
                // Already in L1 -> either unsupported (entry.is_null()), budget too small, or memory/res bailout!
                if cur_l1.entry.is_null() && self.stats_enabled {
                    self.record_bail(u32::from_be(cur_w0_raw));
                }
                break;
            }
            // L1 miss -> populate L1 from HashMap or compile new block, then re-enter native dispatcher!
            let blk = self.lookup_or_compile(pc32, cur_w0_raw, l1_idx, mem);
            if blk.entry.is_null() {
                if self.stats_enabled {
                    self.record_bail(u32::from_be(cur_w0_raw));
                }
                break;
            }
            if u64::from(blk.max_steps) > max_steps - total_ran {
                break;
            }
        }
        total_ran
    }

    #[inline(never)]
    fn lookup_or_compile(
        &mut self,
        pc32: u32,
        cur_w0: u32,
        l1_idx: usize,
        mem: &MemoryBus,
    ) -> CompiledBlock {
        if let Some(&blk) = self.blocks.get(&pc32) {
            if blk.first_word == cur_w0 {
                self.l1[l1_idx] = L1Entry {
                    pc: pc32,
                    max_steps: blk.max_steps,
                    entry: blk.entry,
                };
                return blk;
            }
            // Self-modifying code at `pc32`: clear arena so no direct chains point to stale code
            self.clear();
        }
        let blk = self.compile_block(pc32, mem).unwrap_or(CompiledBlock {
            entry: ptr::null(),
            first_word: cur_w0,
            max_steps: 0,
        });
        self.blocks.insert(pc32, blk);
        self.l1[l1_idx] = L1Entry {
            pc: pc32,
            max_steps: blk.max_steps,
            entry: blk.entry,
        };
        blk
    }

    fn compile_block(&mut self, start_pc: u32, mem: &MemoryBus) -> Option<CompiledBlock> {
        // Leave headroom; reset arena if nearly full
        if self.used + 8192 > JIT_ARENA_SIZE {
            self.clear();
        }
        let mut raw_insns = [0u32; MAX_BLOCK_INSNS];
        let mut scan_len = 0usize;
        let mut is_self_loop = false;
        {
            let mut spc = start_pc;
            while scan_len < MAX_BLOCK_INSNS {
                let Ok(w) = mem.read_u32(spc) else { break };
                raw_insns[scan_len] = w;
                scan_len += 1;
                let op = bits(w, 0, 5);
                if op == 16 {
                    let bo = bits(w, 6, 10);
                    let bd = sign_extend(u64::from(bits(w, 16, 29)) << 2, 16);
                    let aa = bits(w, 30, 30) != 0;
                    let lk = bits(w, 31, 31) != 0;
                    let ignore_ctr = (bo & 0b00100) != 0;
                    let ignore_cr = (bo & 0b10000) != 0;
                    let target = if aa { bd } else { u64::from(spc).wrapping_add(bd) };
                    if !lk && (ignore_ctr || ignore_cr) && target == u64::from(start_pc) {
                        is_self_loop = true;
                    }
                    break;
                } else if op == 18 || op == 19 {
                    break;
                }
                spc = spc.wrapping_add(4);
            }
        }
        if scan_len == 0 {
            return None;
        }

        // Zero-prologue block! RBX=state, RDX=mem_base, R8=pages, R9=active_res, RSI=l1, RDI=rem_steps, R12=init_budget
        // Pinned PowerPC regs: R13=gpr[1], R14=gpr[2], RBP=gpr[3], R15d=CR
        let mut e = X64Emitter::new();
        let loop_top = 0usize;
        let loop_ctx = if is_self_loop { Some((start_pc, loop_top)) } else { None };

        let mut insn_count: u32 = 0;
        let first_word: u32 = raw_insns[0];
        let mut terminated_by_branch = false;
        let mut bails: Vec<(usize, u32)> = Vec::new();
        let mut dispatch_jumps: Vec<usize> = Vec::new();
        let mut exit_jumps: Vec<usize> = Vec::new();
        // (rel32_patch_offset, target_arena_offset) for direct block chaining (zero indirect branch!)
        let mut direct_jumps: Vec<(usize, usize)> = Vec::new();
        // Unresolved chain sites emitted by this block: (target_pc, cmp_imm_off, jae_rel_off, slow_jmp_off)
        let mut new_pending: Vec<(u32, usize, usize, usize)> = Vec::new();
        let arena_base = self.arena as usize;

        let mut pc = start_pc;
        while (insn_count as usize) < scan_len {
            let insn = raw_insns[insn_count as usize];
            match lower_insn(
                &mut e,
                pc,
                insn,
                insn_count,
                &mut bails,
                loop_ctx,
                &mut dispatch_jumps,
                &mut exit_jumps,
                &mut direct_jumps,
                &mut new_pending,
                &self.blocks,
                arena_base,
            ) {
                LowerResult::Continue => {
                    insn_count += 1;
                    pc = pc.wrapping_add(4);
                }
                LowerResult::EndBlock => {
                    insn_count += 1;
                    terminated_by_branch = true;
                    break;
                }
                LowerResult::Unsupported => {
                    break;
                }
            }
        }

        if insn_count == 0 {
            return None;
        }

        if !terminated_by_branch {
            e.sub_r64_imm32(RDI, insn_count as i32);
            emit_chain_exit(
                &mut e,
                u64::from(pc),
                &self.blocks,
                arena_base,
                &mut direct_jumps,
                &mut dispatch_jumps,
                &mut exit_jumps,
                &mut new_pending,
            );
        }

        // Emit cold bailout stubs -> jump straight to `exit_off` so Rust interpreter handles the faulting op
        for (patch_off, step_idx) in bails {
            let target = e.code.len();
            e.patch_rel32(patch_off, target);
            let bail_pc = start_pc.wrapping_add(step_idx * 4);
            e.mov_m64_imm64(OFF_PC, u64::from(bail_pc));
            if step_idx > 0 {
                e.sub_r64_imm32(RDI, step_idx as i32);
            }
            exit_jumps.push(e.jmp_rel32_placeholder());
        }

        // Align entry point to 16 bytes
        let aligned = (self.used + 15) & !15;
        if aligned + e.code.len() > JIT_ARENA_SIZE {
            return None;
        }
        // Patch all arena-relative jumps to `dispatcher_off`, `exit_off`, and direct chained blocks
        for patch_off in dispatch_jumps {
            let rel = (self.dispatcher_off as isize) - ((aligned + patch_off + 4) as isize);
            e.code[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        for patch_off in exit_jumps {
            let rel = (self.exit_off as isize) - ((aligned + patch_off + 4) as isize);
            e.code[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
        for (patch_off, target_off) in direct_jumps {
            let rel = (target_off as isize) - ((aligned + patch_off + 4) as isize);
            e.code[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }

        unsafe {
            let dst = self.arena.add(aligned);
            ptr::copy_nonoverlapping(e.code.as_ptr(), dst, e.code.len());
            self.used = aligned + e.code.len();

            // Register unresolved chain sites from this block (handling self-targets immediately too!)
            for (t32, cmp_off, jae_off, slow_off) in new_pending {
                let site = ChainSite {
                    cmp_imm_off: aligned + cmp_off,
                    jae_rel_off: aligned + jae_off,
                    slow_jmp_off: aligned + slow_off,
                };
                if t32 == start_pc {
                    Self::patch_chain_site(self.arena, site, insn_count, aligned, self.exit_off);
                } else {
                    self.pending_chains.entry(t32).or_default().push(site);
                }
            }
            // Backpatch any previously compiled blocks that jump to `start_pc`!
            if let Some(sites) = self.pending_chains.remove(&start_pc) {
                for site in sites {
                    Self::patch_chain_site(self.arena, site, insn_count, aligned, self.exit_off);
                }
            }

            Some(CompiledBlock {
                entry: dst,
                first_word: first_word.to_be(),
                max_steps: insn_count,
            })
        }
    }

    #[inline]
    unsafe fn patch_chain_site(
        arena: *mut u8,
        site: ChainSite,
        target_max_steps: u32,
        target_entry_off: usize,
        exit_off: usize,
    ) {
        ptr::copy_nonoverlapping(
            (target_max_steps as i32).to_le_bytes().as_ptr(),
            arena.add(site.cmp_imm_off),
            4,
        );
        let jae_rel = (target_entry_off as isize) - ((site.jae_rel_off + 4) as isize);
        ptr::copy_nonoverlapping(
            (jae_rel as i32).to_le_bytes().as_ptr(),
            arena.add(site.jae_rel_off),
            4,
        );
        let exit_rel = (exit_off as isize) - ((site.slow_jmp_off + 4) as isize);
        ptr::copy_nonoverlapping(
            (exit_rel as i32).to_le_bytes().as_ptr(),
            arena.add(site.slow_jmp_off),
            4,
        );
    }
}

enum LowerResult {
    Continue,
    EndBlock,
    Unsupported,
}

#[inline]
fn bits(val: u32, start: u32, end: u32) -> u32 {
    let width = end - start + 1;
    let shift = 31 - end;
    let mask = if width == 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    (val >> shift) & mask
}

#[inline]
fn sign_extend(val: u64, bit_width: u32) -> u64 {
    let shift = 64 - bit_width;
    (((val << shift) as i64) >> shift) as u64
}

#[inline]
fn mask32(mb: u32, me: u32) -> u32 {
    let start_mask = u32::MAX >> mb;
    let end_mask = u32::MAX << (31 - me);
    if mb <= me {
        start_mask & end_mask
    } else {
        start_mask | end_mask
    }
}

#[inline]
fn gpr_off(r: usize) -> i32 {
    OFF_GPR + (r as i32) * 8
}

#[inline]
fn fpr_off(r: usize) -> i32 {
    OFF_FPR + (r as i32) * 8
}

// x86-64 register numbers
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

struct X64Emitter {
    code: Vec<u8>,
}

impl X64Emitter {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn emit(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    fn emit_u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let val = 0x40
            | (if w { 8 } else { 0 })
            | ((r >> 3) << 2)
            | ((x >> 3) << 1)
            | (b >> 3);
        if val != 0x40 {
            self.emit(val);
        }
    }

    #[inline]
    fn modrm(&mut self, md: u8, reg: u8, rm: u8) {
        self.emit((md << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    #[inline]
    fn sib(&mut self, scale: u8, idx: u8, base: u8) {
        self.emit((scale << 6) | ((idx & 7) << 3) | (base & 7));
    }

    fn push_rbx(&mut self) {
        self.emit(0x53);
    }

    fn pop_rbx(&mut self) {
        self.emit(0x5B);
    }

    fn push_rsi(&mut self) {
        self.emit(0x56);
    }

    fn pop_rsi(&mut self) {
        self.emit(0x5E);
    }

    fn push_rdi(&mut self) {
        self.emit(0x57);
    }

    fn pop_rdi(&mut self) {
        self.emit(0x5F);
    }

    fn push_rbp(&mut self) {
        self.emit(0x55);
    }

    fn pop_rbp(&mut self) {
        self.emit(0x5D);
    }

    fn push_r12(&mut self) {
        self.emit(0x41);
        self.emit(0x54);
    }

    fn pop_r12(&mut self) {
        self.emit(0x41);
        self.emit(0x5C);
    }

    fn push_r13(&mut self) {
        self.emit(0x41);
        self.emit(0x55);
    }

    fn pop_r13(&mut self) {
        self.emit(0x41);
        self.emit(0x5D);
    }

    fn push_r14(&mut self) {
        self.emit(0x41);
        self.emit(0x56);
    }

    fn pop_r14(&mut self) {
        self.emit(0x41);
        self.emit(0x5E);
    }

    fn push_r15(&mut self) {
        self.emit(0x41);
        self.emit(0x57);
    }

    fn pop_r15(&mut self) {
        self.emit(0x41);
        self.emit(0x5F);
    }

    fn sub_r64_imm32(&mut self, dst: u8, imm: i32) {
        self.rex(true, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 5, dst);
        self.emit_u32(imm as u32);
    }

    fn cmp_r64_imm32(&mut self, dst: u8, imm: i32) {
        self.rex(true, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 7, dst);
        self.emit_u32(imm as u32);
    }

    /// Emits `cmp r64, imm32` and returns the offset of the 4-byte immediate for backpatching.
    fn cmp_r64_imm32_placeholder(&mut self, dst: u8, imm: i32) -> usize {
        self.rex(true, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 7, dst);
        let off = self.code.len();
        self.emit_u32(imm as u32);
        off
    }

    /// `test r32, imm32` (`F7 /0 id`)
    fn test_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0xF7);
        self.modrm(3, 0, dst);
        self.emit_u32(imm);
    }

    /// `cmp ax, imm16` (`66 3D iw`)
    fn cmp_ax_imm16(&mut self, imm: u16) {
        self.emit(0x66);
        self.emit(0x3D);
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    /// `cmp dword [rsi + rcx], eax`
    fn cmp_l1_pc_eax(&mut self) {
        self.emit(0x39);
        self.modrm(0, RAX, 4);
        self.sib(0, RCX, RSI);
    }

    /// `mov r10d, dword [rsi + rcx + 4]` (zero-extends to r10)
    fn load_l1_max_steps_r10(&mut self) {
        self.rex(false, R10, RCX, RSI);
        self.emit(0x8B);
        self.modrm(1, R10, 4);
        self.sib(0, RCX, RSI);
        self.emit(4);
    }

    /// `mov r11, qword [rsi + rcx + 8]`
    fn load_l1_entry_r11(&mut self) {
        self.rex(true, R11, RCX, RSI);
        self.emit(0x8B);
        self.modrm(1, R11, 4);
        self.sib(0, RCX, RSI);
        self.emit(8);
    }

    /// `jmp r11`
    fn jmp_r11(&mut self) {
        self.emit(0x41);
        self.emit(0xFF);
        self.emit(0xE3);
    }

    /// `jmp rel32` placeholder -> returns offset of 4-byte displacement
    fn jmp_rel32_placeholder(&mut self) -> usize {
        self.emit(0xE9);
        let off = self.code.len();
        self.emit_u32(0);
        off
    }

    /// `xorpd xmm1, xmm1`
    fn xorpd_xmm1(&mut self) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x57);
        self.modrm(3, 1, 1);
    }

    /// `cvtsi2sd xmm0, rax`
    fn cvtsi2sd_xmm0_rax(&mut self) {
        self.emit(0xF2);
        self.emit(0x48);
        self.emit(0x0F);
        self.emit(0x2A);
        self.modrm(3, 0, RAX);
    }

    /// `sqrtss xmm0, xmm0`
    fn sqrtss_xmm0(&mut self) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x51);
        self.modrm(3, 0, 0);
    }

    /// `dst = *(u64*)(rsp + disp8)`
    fn load_rsp_u64(&mut self, dst: u8, disp8: i8) {
        self.rex(true, dst, 0, 4);
        self.emit(0x8B);
        self.modrm(1, dst, 4);
        self.sib(0, 4, 4);
        self.emit(disp8 as u8);
    }

    /// `*(u64*)(rbx + disp) += src`
    fn add_m64_r64(&mut self, disp: i32, src: u8) {
        self.rex(true, src, 0, RBX);
        self.emit(0x01);
        self.modrm(2, src, RBX);
        self.emit_u32(disp as u32);
    }

    /// `jcc rel32` backwards to an already-emitted `target` offset.
    fn jcc_rel32_to(&mut self, cc: u8, target: usize) {
        self.emit(0x0F);
        self.emit(0x80 | cc);
        let rel = (target as isize) - ((self.code.len() + 4) as isize);
        self.emit_u32(rel as i32 as u32);
    }

    fn ret(&mut self) {
        self.emit(0xC3);
    }

    fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x89);
        self.modrm(3, src, dst);
    }

    fn mov_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x89);
        self.modrm(3, src, dst);
    }

    fn mov_r64_imm64(&mut self, dst: u8, imm: u64) {
        if imm == 0 {
            self.rex(false, dst, 0, dst);
            self.emit(0x31);
            self.modrm(3, dst, dst);
        } else if imm <= u32::MAX as u64 {
            self.rex(false, 0, 0, dst);
            self.emit(0xB8 + (dst & 7));
            self.emit_u32(imm as u32);
        } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64 {
            self.rex(true, 0, 0, dst);
            self.emit(0xC7);
            self.modrm(3, 0, dst);
            self.emit_u32(imm as i32 as u32);
        } else {
            self.rex(true, 0, 0, dst);
            self.emit(0xB8 + (dst & 7));
            self.emit_u64(imm);
        }
    }

    fn mov_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0xB8 + (dst & 7));
        self.emit_u32(imm);
    }

    /// `dst = *(u64*)(rbx + disp)` (raw memory access, bypasses pinned register map)
    fn load_state_u64_mem(&mut self, dst: u8, disp: i32) {
        self.rex(true, dst, 0, RBX);
        self.emit(0x8B);
        self.modrm(2, dst, RBX);
        self.emit_u32(disp as u32);
    }

    /// `*(u64*)(rbx + disp) = src` (raw memory access, bypasses pinned register map)
    fn store_state_u64_mem(&mut self, disp: i32, src: u8) {
        self.rex(true, src, 0, RBX);
        self.emit(0x89);
        self.modrm(2, src, RBX);
        self.emit_u32(disp as u32);
    }

    /// `dst = *(u32*)(rbx + disp)` (raw memory access, bypasses pinned register map)
    fn load_state_u32_mem(&mut self, dst: u8, disp: i32) {
        self.rex(false, dst, 0, RBX);
        self.emit(0x8B);
        self.modrm(2, dst, RBX);
        self.emit_u32(disp as u32);
    }

    /// `*(u32*)(rbx + disp) = src` (raw memory access, bypasses pinned register map)
    fn store_state_u32_mem(&mut self, disp: i32, src: u8) {
        self.rex(false, src, 0, RBX);
        self.emit(0x89);
        self.modrm(2, src, RBX);
        self.emit_u32(disp as u32);
    }

    /// `dst = state[disp]` (serves pinned `r1 -> R13`, `r2 -> R14`, `r3 -> RBP` directly from host regs!)
    fn load_state_u64(&mut self, dst: u8, disp: i32) {
        if disp == OFF_GPR + 8 {
            self.mov_r64_r64(dst, R13);
        } else if disp == OFF_GPR + 16 {
            self.mov_r64_r64(dst, R14);
        } else if disp == OFF_GPR + 24 {
            self.mov_r64_r64(dst, RBP);
        } else {
            self.load_state_u64_mem(dst, disp);
        }
    }

    /// `state[disp] = src` (writes pinned `r1 -> R13`, `r2 -> R14`, `r3 -> RBP` directly in host regs!)
    fn store_state_u64(&mut self, disp: i32, src: u8) {
        if disp == OFF_GPR + 8 {
            self.mov_r64_r64(R13, src);
        } else if disp == OFF_GPR + 16 {
            self.mov_r64_r64(R14, src);
        } else if disp == OFF_GPR + 24 {
            self.mov_r64_r64(RBP, src);
        } else {
            self.store_state_u64_mem(disp, src);
        }
    }

    /// `dst = state_u32[disp]` (serves pinned `r1/r2/r3` and `CR -> R15d` directly from host regs!)
    fn load_state_u32(&mut self, dst: u8, disp: i32) {
        if disp == OFF_CR {
            self.mov_r32_r32(dst, R15);
        } else if disp == OFF_GPR + 8 {
            self.mov_r32_r32(dst, R13);
        } else if disp == OFF_GPR + 16 {
            self.mov_r32_r32(dst, R14);
        } else if disp == OFF_GPR + 24 {
            self.mov_r32_r32(dst, RBP);
        } else {
            self.load_state_u32_mem(dst, disp);
        }
    }

    /// `state_u32[disp] = src` (writes pinned `CR -> R15d` directly in host regs!)
    fn store_state_u32(&mut self, disp: i32, src: u8) {
        if disp == OFF_CR {
            self.mov_r32_r32(R15, src);
        } else {
            self.store_state_u32_mem(disp, src);
        }
    }

    fn mov_m64_imm64(&mut self, disp: i32, imm: u64) {
        self.mov_r64_imm64(R11, imm);
        self.store_state_u64(disp, R11);
    }

    fn add_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x01);
        self.modrm(3, src, dst);
    }

    fn sub_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x29);
        self.modrm(3, src, dst);
    }

    fn and_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x21);
        self.modrm(3, src, dst);
    }

    fn or_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x09);
        self.modrm(3, src, dst);
    }

    fn xor_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x31);
        self.modrm(3, src, dst);
    }

    fn not_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0xF7);
        self.modrm(3, 2, dst);
    }

    fn neg_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0xF7);
        self.modrm(3, 3, dst);
    }

    fn imul_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xAF);
        self.modrm(3, dst, src);
    }

    fn add_r64_imm32(&mut self, dst: u8, imm: i32) {
        self.rex(true, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 0, dst);
        self.emit_u32(imm as u32);
    }

    fn and_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 4, dst);
        self.emit_u32(imm);
    }

    fn or_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x09);
        self.modrm(3, src, dst);
    }

    fn shl_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 4, dst);
        self.emit(imm);
    }

    fn shr_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 5, dst);
        self.emit(imm);
    }

    fn shl_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 4, dst);
        self.emit(imm);
    }

    fn shr_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 5, dst);
        self.emit(imm);
    }

    fn rol_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 0, dst);
        self.emit(imm);
    }

    fn rol_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 0, dst);
        self.emit(imm);
    }

    fn sar_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 7, dst);
        self.emit(imm);
    }

    fn sar_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 7, dst);
        self.emit(imm);
    }

    fn and_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x21);
        self.modrm(3, src, dst);
    }

    /// `set<cc> cl; movzx ecx, cl`
    fn setcc_ecx(&mut self, cc: u8) {
        self.emit(0x0F);
        self.emit(0x90 | cc);
        self.modrm(3, 0, RCX);
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm(3, RCX, RCX);
    }

    fn rol_r16_8(&mut self, dst: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 0, dst);
        self.emit(8);
    }

    fn shl_r32_cl(&mut self, dst: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xD3);
        self.modrm(3, 4, dst);
    }

    fn shr_r32_cl(&mut self, dst: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xD3);
        self.modrm(3, 5, dst);
    }

    fn movsxd_r64_r32(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.emit(0x63);
        self.modrm(3, dst, src);
    }

    fn movsx_r64_r16(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm(3, dst, src);
    }

    fn movsx_r64_r8(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xBE);
        self.modrm(3, dst, src);
    }

    fn bsr_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xBD);
        self.modrm(3, dst, src);
    }

    fn bsr_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xBD);
        self.modrm(3, dst, src);
    }

    fn xor_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0x83);
        self.modrm(3, 6, dst);
        self.emit(imm);
    }

    fn xor_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x31);
        self.modrm(3, src, dst);
    }

    fn test_r32_r32(&mut self, a: u8, b: u8) {
        self.rex(false, b, 0, a);
        self.emit(0x85);
        self.modrm(3, b, a);
    }

    fn and_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0x83);
        self.modrm(3, 4, dst);
        self.emit(imm);
    }

    fn add_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0x83);
        self.modrm(3, 0, dst);
        self.emit(imm);
    }

    fn div_r32(&mut self, src: u8) {
        self.rex(false, 0, 0, src);
        self.emit(0xF7);
        self.modrm(3, 6, src);
    }

    fn idiv_r32(&mut self, src: u8) {
        self.rex(false, 0, 0, src);
        self.emit(0xF7);
        self.modrm(3, 7, src);
    }

    fn cdq(&mut self) {
        self.emit(0x99);
    }

    fn cvttsd2si_eax_xmm0(&mut self) {
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x2C, 0xC0]);
    }

    fn cvttsd2si_rax_xmm0(&mut self) {
        self.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]);
    }

    fn cvtsd2si_rax_xmm0(&mut self) {
        self.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2D, 0xC0]);
    }

    /// `movups xmm, [rbx + disp]`
    fn load_state_v128(&mut self, xmm: u8, disp: i32) {
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// `movups [rbx + disp], xmm`
    fn store_state_v128(&mut self, disp: i32, xmm: u8) {
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// 4-lane SSE2 packed single / bitwise op: `0x58`=addps, `0x5C`=subps, `0x59`=mulps, `0x54`=andps, `0x56`=orps, `0x57`=xorps
    fn sse_ps_op(&mut self, op_byte: u8, dst: u8, src: u8) {
        self.emit(0x0F);
        self.emit(op_byte);
        self.modrm(3, dst, src);
    }

    /// `pshufd dst, src, imm8`
    fn pshufd(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm(3, dst, src);
        self.emit(imm8);
    }

    fn bswap_r32(&mut self, dst: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0x0F);
        self.emit(0xC8 + (dst & 7));
    }

    fn bswap_r64(&mut self, dst: u8) {
        self.rex(true, 0, 0, dst);
        self.emit(0x0F);
        self.emit(0xC8 + (dst & 7));
    }

    fn test_r64_r64(&mut self, a: u8, b: u8) {
        self.rex(true, b, 0, a);
        self.emit(0x85);
        self.modrm(3, b, a);
    }

    fn cmp_r64_r64(&mut self, a: u8, b: u8) {
        self.rex(true, b, 0, a);
        self.emit(0x39);
        self.modrm(3, b, a);
    }

    fn cmp_r32_r32(&mut self, a: u8, b: u8) {
        self.rex(false, b, 0, a);
        self.emit(0x39);
        self.modrm(3, b, a);
    }

    fn cmp_r32_imm32(&mut self, a: u8, imm: u32) {
        self.rex(false, 0, 0, a);
        self.emit(0x81);
        self.modrm(3, 7, a);
        self.emit_u32(imm);
    }

    /// `cmov<cc> dst, src` (32-bit)
    fn cmov_r32_r32(&mut self, cc: u8, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x40 | cc);
        self.modrm(3, dst, src);
    }

    /// `cmov<cc> dst, src` (64-bit)
    fn cmov_r64_r64(&mut self, cc: u8, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x40 | cc);
        self.modrm(3, dst, src);
    }

    /// `j<cc> rel32` — returns offset of rel32 field to patch later.
    fn jcc_rel32(&mut self, cc: u8) -> usize {
        self.emit(0x0F);
        self.emit(0x80 | cc);
        let pos = self.code.len();
        self.emit_u32(0);
        pos
    }

    fn patch_rel32(&mut self, patch_off: usize, target: usize) {
        let rel = (target as isize) - ((patch_off + 4) as isize);
        self.code[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }

    /// `cmp byte ptr [r8 + r10], 0`
    fn cmp_page_zero(&mut self) {
        self.rex(false, 0, R10, R8);
        self.emit(0x80);
        self.modrm(0, 7, 4); // SIB
        self.sib(0, R10, R8);
        self.emit(0);
    }

    /// `cmp qword ptr [r9], 0`
    fn cmp_active_res_zero(&mut self) {
        self.rex(true, 0, 0, R9);
        self.emit(0x83);
        self.modrm(0, 7, R9);
        self.emit(0);
    }

    /// `mov eax, dword ptr [rdx + rax]`
    fn load_mem_u32_rdx_rax(&mut self) {
        self.emit(0x8B);
        self.modrm(0, RAX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `mov rax, qword ptr [rdx + rax]`
    fn load_mem_u64_rdx_rax(&mut self) {
        self.rex(true, RAX, RAX, RDX);
        self.emit(0x8B);
        self.modrm(0, RAX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `movzx eax, byte ptr [rdx + rax]`
    fn load_mem_u8_rdx_rax(&mut self) {
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm(0, RAX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `movzx eax, word ptr [rdx + rax]`
    fn load_mem_u16_rdx_rax(&mut self) {
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm(0, RAX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `mov dword ptr [rdx + rax], ecx`
    fn store_mem_u32_rdx_rax_rcx(&mut self) {
        self.emit(0x89);
        self.modrm(0, RCX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `mov qword ptr [rdx + rax], rcx`
    fn store_mem_u64_rdx_rax_rcx(&mut self) {
        self.rex(true, RCX, RAX, RDX);
        self.emit(0x89);
        self.modrm(0, RCX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `mov byte ptr [rdx + rax], cl`
    fn store_mem_u8_rdx_rax_cl(&mut self) {
        self.emit(0x88);
        self.modrm(0, RCX, 4);
        self.sib(0, RAX, RDX);
    }

    /// `mov word ptr [rdx + rax], cx`
    fn store_mem_u16_rdx_rax_cx(&mut self) {
        self.emit(0x66);
        self.emit(0x89);
        self.modrm(0, RCX, 4);
        self.sib(0, RAX, RDX);
    }

    // --- SSE2 scalar float helpers (xmm0, xmm1) ---

    /// `movd xmm0, eax`
    fn movd_xmm0_eax(&mut self) {
        self.code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]);
    }

    /// `movd ecx, xmm0`
    fn movd_ecx_xmm0(&mut self) {
        self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC1]);
    }

    /// `cvtss2sd xmm0, xmm0`
    fn cvtss2sd_xmm0(&mut self) {
        self.code.extend_from_slice(&[0xF3, 0x0F, 0x5A, 0xC0]);
    }

    /// `cvtsd2ss xmm0, xmm0`
    fn cvtsd2ss_xmm0(&mut self) {
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x5A, 0xC0]);
    }

    /// `movsd xmm, qword ptr [rbx + disp]`
    fn load_state_f64(&mut self, xmm: u8, disp: i32) {
        self.emit(0xF2);
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// `movsd qword ptr [rbx + disp], xmm`
    fn store_state_f64(&mut self, disp: i32, xmm: u8) {
        self.emit(0xF2);
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// `cvtsd2ss xmm, qword ptr [rbx + disp]`
    fn load_state_f64_as_f32(&mut self, xmm: u8, disp: i32) {
        self.emit(0xF2);
        self.emit(0x0F);
        self.emit(0x5A);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// `addss/subss/mulss/divss xmm0, xmm1` (`op`: 0x58 add, 0x5C sub, 0x59 mul, 0x5E div)
    fn sse_ss_op(&mut self, op: u8, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(op);
        self.modrm(3, dst, src);
    }

    /// `addsd/subsd/mulsd/divsd xmm0, xmm1` (`op`: 0x58 add, 0x5C sub, 0x59 mul, 0x5E div)
    fn sse_sd_op(&mut self, op: u8, dst: u8, src: u8) {
        self.emit(0xF2);
        self.emit(0x0F);
        self.emit(op);
        self.modrm(3, dst, src);
    }

    fn ucomisd_xmm0_xmm1(&mut self) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x2E);
        self.modrm(3, 0, 1);
    }
}

// x86-64 condition codes
const CC_B: u8 = 0x2;
const CC_AE: u8 = 0x3;
const CC_E: u8 = 0x4;
const CC_NE: u8 = 0x5;
const CC_A: u8 = 0x7;
const CC_S: u8 = 0x8;
const CC_L: u8 = 0xC;
const CC_G: u8 = 0xF;

/// Updates CR0 from signed 64-bit value in `RAX` (preserves `RAX`).
fn emit_update_cr0(e: &mut X64Emitter) {
    e.mov_r32_imm32(RCX, 0x2000_0000); // EQ
    e.mov_r32_imm32(R10, 0x8000_0000); // LT
    e.mov_r32_imm32(R11, 0x4000_0000); // GT
    e.test_r64_r64(RAX, RAX);
    e.cmov_r32_r32(CC_S, RCX, R10);
    e.cmov_r32_r32(CC_G, RCX, R11);
    // OR in XER.SO (bit 31 -> CR0 bit 28)
    e.load_state_u32(R10, OFF_XER);
    e.shr_r32_imm8(R10, 31);
    e.shl_r32_imm8(R10, 28);
    e.or_r32_r32(RCX, R10);
    e.load_state_u32(R10, OFF_CR);
    e.and_r32_imm32(R10, 0x0FFF_FFFF);
    e.or_r32_r32(R10, RCX);
    e.store_state_u32(OFF_CR, R10);
}

/// Writes compare result (`RAX` vs `RCX`) into CR field `bf` (`0..7`).
fn emit_cmp_cr(e: &mut X64Emitter, bf: u32, is_64: bool, signed: bool) {
    let shift = ((7 - (bf & 7)) * 4) as u8;
    e.mov_r32_imm32(R10, 0b0010); // EQ
    e.mov_r32_imm32(R11, 0b1000); // LT
    if is_64 {
        e.cmp_r64_r64(RAX, RCX);
    } else {
        e.cmp_r32_r32(RAX, RCX);
    }
    e.cmov_r32_r32(if signed { CC_L } else { CC_B }, R10, R11);
    e.mov_r32_imm32(R11, 0b0100); // GT
    e.cmov_r32_r32(if signed { CC_G } else { CC_A }, R10, R11);
    // OR in XER.SO (bit 31 -> bit 0 of field)
    e.load_state_u32(R11, OFF_XER);
    e.shr_r32_imm8(R11, 31);
    e.or_r32_r32(R10, R11);
    if shift > 0 {
        e.shl_r32_imm8(R10, shift);
    }
    let mask = !(0xFu32 << shift);
    e.load_state_u32(R11, OFF_CR);
    e.and_r32_imm32(R11, mask);
    e.or_r32_r32(R11, R10);
    e.store_state_u32(OFF_CR, R11);
}

/// Updates `XER_CA` (bit 29 of `state.xer`) from current x86 CPU flags (`cc`).
/// Preserves `RAX`; clobbers `RCX` and `R10`.
fn emit_set_xer_ca_from_flags(e: &mut X64Emitter, cc: u8) {
    e.setcc_ecx(cc);
    e.shl_r32_imm8(RCX, 29);
    e.load_state_u32(R10, OFF_XER);
    e.and_r32_imm32(R10, !(1u32 << 29));
    e.or_r32_r32(R10, RCX);
    e.store_state_u32(OFF_XER, R10);
}

#[inline]
fn mask64(mb: u32, me: u32) -> u64 {
    let m1 = u64::MAX >> mb;
    let m2 = u64::MAX << (63 - me);
    if mb <= me { m1 & m2 } else { m1 | m2 }
}

/// Validates EA already in `RAX`: `(ea >> 32) == 0`, same-page for `len` bytes,
/// page committed, and (if `is_store`) `*active_res == 0`.
fn emit_ea_checks_rax(
    e: &mut X64Emitter,
    len: u32,
    is_store: bool,
    step_idx: u32,
    bails: &mut Vec<(usize, u32)>,
) {
    // Check (ea >> 32) == 0: `mov r10d, eax` zero-extends into `r10`, then `cmp rax, r10`
    e.mov_r32_r32(R10, RAX);
    e.cmp_r64_r64(RAX, R10);
    let b1 = e.jcc_rel32(CC_NE);
    bails.push((b1, step_idx));

    // Check cross-page for len > 1 in a single instruction: `cmp ax, (0x10000 - len)`
    if len > 1 {
        e.cmp_ax_imm16((0x10000 - len) as u16);
        let b2 = e.jcc_rel32(CC_A);
        bails.push((b2, step_idx));
    }

    // Check page committed: `r10d` already holds `eax` -> `shr r10d, 16; cmp byte [r8 + r10], 0`
    e.shr_r32_imm8(R10, 16);
    e.cmp_page_zero();
    let b3 = e.jcc_rel32(CC_E);
    bails.push((b3, step_idx));

    // For stores, bail to interpreter if any LL/SC reservation is active
    if is_store {
        e.cmp_active_res_zero();
        let b4 = e.jcc_rel32(CC_NE);
        bails.push((b4, step_idx));
    }
}

/// Emits a direct chained block exit (or patchable chain site if `target_pc` isn't compiled yet).
/// Assumes `RDI` has already been decremented by this block's step count.
#[allow(clippy::too_many_arguments)]
fn emit_chain_exit(
    e: &mut X64Emitter,
    target_pc: u64,
    blocks: &HashMap<u32, CompiledBlock>,
    arena_base: usize,
    direct_jumps: &mut Vec<(usize, usize)>,
    dispatch_jumps: &mut Vec<usize>,
    exit_jumps: &mut Vec<usize>,
    new_pending: &mut Vec<(u32, usize, usize, usize)>,
) {
    if (target_pc >> 32) == 0 {
        let t32 = target_pc as u32;
        if let Some(tb) = blocks.get(&t32).filter(|b| !b.entry.is_null()) {
            let target_off = (tb.entry as usize) - arena_base;
            e.cmp_r64_imm32(RDI, tb.max_steps as i32);
            direct_jumps.push((e.jcc_rel32(CC_AE), target_off));
            e.mov_m64_imm64(OFF_PC, target_pc);
            exit_jumps.push(e.jmp_rel32_placeholder());
            return;
        }
        // Emit patchable chain site: `cmp rdi, i32::MAX; jae 0; mov [rbx+OFF_PC], target; jmp dispatcher`
        let cmp_imm_off = e.cmp_r64_imm32_placeholder(RDI, i32::MAX);
        let jae_rel_off = e.jcc_rel32(CC_AE);
        e.mov_m64_imm64(OFF_PC, target_pc);
        let slow_jmp_off = e.jmp_rel32_placeholder();
        dispatch_jumps.push(slow_jmp_off);
        new_pending.push((t32, cmp_imm_off, jae_rel_off, slow_jmp_off));
    } else {
        e.mov_m64_imm64(OFF_PC, target_pc);
        dispatch_jumps.push(e.jmp_rel32_placeholder());
    }
}

/// Computes `ea = (ra == 0 ? 0 : gpr[ra]) + disp` into `RAX` (and `R11` if `keep_ea_r11`),
/// validates `(ea >> 32) == 0`, same-page for `len` bytes, page committed, and (if `is_store`)
/// `*active_res == 0`. On any failure, jumps to the cold bailout stub for `step_idx`.
fn emit_ea_and_checks(
    e: &mut X64Emitter,
    ra: usize,
    disp: i32,
    len: u32,
    is_store: bool,
    keep_ea_r11: bool,
    step_idx: u32,
    bails: &mut Vec<(usize, u32)>,
) {
    if ra == 0 {
        e.mov_r64_imm64(RAX, disp as i64 as u64);
    } else {
        e.load_state_u64(RAX, gpr_off(ra));
        if disp != 0 {
            e.add_r64_imm32(RAX, disp);
        }
    }
    if keep_ea_r11 {
        e.mov_r64_r64(R11, RAX);
    }
    emit_ea_checks_rax(e, len, is_store, step_idx, bails);
}

/// Computes indexed `ea = (ra == 0 ? 0 : gpr[ra]) + gpr[rb]` into `RAX` and validates.
fn emit_ea_indexed_and_checks(
    e: &mut X64Emitter,
    ra: usize,
    rb: usize,
    len: u32,
    is_store: bool,
    step_idx: u32,
    bails: &mut Vec<(usize, u32)>,
) {
    e.load_state_u64(RAX, gpr_off(rb));
    if ra != 0 {
        e.load_state_u64(RCX, gpr_off(ra));
        e.add_r64_r64(RAX, RCX);
    }
    emit_ea_checks_rax(e, len, is_store, step_idx, bails);
}

#[allow(clippy::too_many_arguments)]
fn lower_insn(
    e: &mut X64Emitter,
    pc: u32,
    insn: u32,
    step_idx: u32,
    bails: &mut Vec<(usize, u32)>,
    loop_ctx: Option<(u32, usize)>,
    dispatch_jumps: &mut Vec<usize>,
    exit_jumps: &mut Vec<usize>,
    direct_jumps: &mut Vec<(usize, usize)>,
    new_pending: &mut Vec<(u32, usize, usize, usize)>,
    blocks: &HashMap<u32, CompiledBlock>,
    arena_base: usize,
) -> LowerResult {
    let op = bits(insn, 0, 5);
    let next_pc = u64::from(pc.wrapping_add(4));

    match op {
        // op 4: hot VMX/AltiVec 128-bit SIMD ops lowered directly to SSE2
        4 => {
            let vd = bits(insn, 6, 10) as usize;
            let va = bits(insn, 11, 15) as usize;
            let vb = bits(insn, 16, 20) as usize;
            let vc = bits(insn, 21, 25) as usize;
            let xo6 = bits(insn, 26, 31);
            let xo11 = bits(insn, 21, 31);
            let vr_off = |v: usize| OFF_VR + (v as i32) * 16;
            match xo6 {
                // vmaddfp (46): vd = va * vc + vb
                46 => {
                    e.load_state_v128(0, vr_off(va));
                    e.load_state_v128(1, vr_off(vc));
                    e.sse_ps_op(0x59, 0, 1); // mulps
                    e.load_state_v128(1, vr_off(vb));
                    e.sse_ps_op(0x58, 0, 1); // addps
                    e.store_state_v128(vr_off(vd), 0);
                    return LowerResult::Continue;
                }
                // vnmsubfp (47): vd = -(va * vc - vb) = vb - va * vc
                47 => {
                    e.load_state_v128(0, vr_off(vb));
                    e.load_state_v128(1, vr_off(va));
                    e.load_state_v128(2, vr_off(vc));
                    e.sse_ps_op(0x59, 1, 2); // mulps xmm1, xmm2
                    e.sse_ps_op(0x5C, 0, 1); // subps xmm0, xmm1
                    e.store_state_v128(vr_off(vd), 0);
                    return LowerResult::Continue;
                }
                _ => {}
            }
            match xo11 {
                // vaddfp (10)
                10 => {
                    e.load_state_v128(0, vr_off(va));
                    e.load_state_v128(1, vr_off(vb));
                    e.sse_ps_op(0x58, 0, 1);
                    e.store_state_v128(vr_off(vd), 0);
                    LowerResult::Continue
                }
                // vsubfp (74)
                74 => {
                    e.load_state_v128(0, vr_off(va));
                    e.load_state_v128(1, vr_off(vb));
                    e.sse_ps_op(0x5C, 0, 1);
                    e.store_state_v128(vr_off(vd), 0);
                    LowerResult::Continue
                }
                // vspltw (652)
                652 => {
                    let lane = (va & 3) as u8;
                    let imm = lane | (lane << 2) | (lane << 4) | (lane << 6);
                    e.load_state_v128(0, vr_off(vb));
                    e.pshufd(0, 0, imm);
                    e.store_state_v128(vr_off(vd), 0);
                    LowerResult::Continue
                }
                // vspltisw (908)
                908 => {
                    let simm5 = ((va as i32) << 27) >> 27;
                    e.mov_r32_imm32(RAX, simm5 as u32);
                    e.movd_xmm0_eax();
                    e.pshufd(0, 0, 0);
                    e.store_state_v128(vr_off(vd), 0);
                    LowerResult::Continue
                }
                // vand (1028), vor (1156), vxor (1220)
                1028 | 1156 | 1220 => {
                    let op_byte = match xo11 {
                        1028 => 0x54,
                        1156 => 0x56,
                        _ => 0x57,
                    };
                    e.load_state_v128(0, vr_off(va));
                    e.load_state_v128(1, vr_off(vb));
                    e.sse_ps_op(op_byte, 0, 1);
                    e.store_state_v128(vr_off(vd), 0);
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        // mulli
        7 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let si = sign_extend(u64::from(bits(insn, 16, 31)), 16);
            e.load_state_u64(RAX, gpr_off(ra));
            e.mov_r64_imm64(RCX, si);
            e.imul_r64_r64(RAX, RCX);
            e.store_state_u64(gpr_off(rt), RAX);
            LowerResult::Continue
        }
        // subfic
        8 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let si = sign_extend(u64::from(bits(insn, 16, 31)), 16);
            e.mov_r64_imm64(RAX, si);
            e.load_state_u64(RCX, gpr_off(ra));
            e.sub_r64_r64(RAX, RCX);
            emit_set_xer_ca_from_flags(e, CC_AE); // CA = !borrow
            e.store_state_u64(gpr_off(rt), RAX);
            LowerResult::Continue
        }
        // cmpli
        10 => {
            let bf = bits(insn, 6, 8);
            let l = bits(insn, 10, 10) != 0;
            let ra = bits(insn, 11, 15) as usize;
            let ui = u64::from(bits(insn, 16, 31));
            e.load_state_u64(RAX, gpr_off(ra));
            e.mov_r64_imm64(RCX, ui);
            emit_cmp_cr(e, bf, l, false);
            LowerResult::Continue
        }
        // cmpi
        11 => {
            let bf = bits(insn, 6, 8);
            let l = bits(insn, 10, 10) != 0;
            let ra = bits(insn, 11, 15) as usize;
            let si = sign_extend(u64::from(bits(insn, 16, 31)), 16);
            e.load_state_u64(RAX, gpr_off(ra));
            e.mov_r64_imm64(RCX, si);
            emit_cmp_cr(e, bf, l, true);
            LowerResult::Continue
        }
        // addic / addic.
        12 | 13 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let si = sign_extend(u64::from(bits(insn, 16, 31)), 16);
            e.load_state_u64(RAX, gpr_off(ra));
            e.mov_r64_imm64(RCX, si);
            e.add_r64_r64(RAX, RCX);
            emit_set_xer_ca_from_flags(e, CC_B); // CA = carry
            e.store_state_u64(gpr_off(rt), RAX);
            if op == 13 {
                emit_update_cr0(e);
            }
            LowerResult::Continue
        }
        // addi / li
        14 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let si = sign_extend(u64::from(bits(insn, 16, 31)), 16);
            if ra == 0 {
                e.mov_r64_imm64(RAX, si);
            } else {
                e.load_state_u64(RAX, gpr_off(ra));
                if si != 0 {
                    e.add_r64_imm32(RAX, si as i32);
                }
            }
            e.store_state_u64(gpr_off(rt), RAX);
            LowerResult::Continue
        }
        // addis / lis
        15 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let si = sign_extend(u64::from(bits(insn, 16, 31)) << 16, 32);
            if ra == 0 {
                e.mov_r64_imm64(RAX, si);
            } else {
                e.load_state_u64(RAX, gpr_off(ra));
                if si != 0 {
                    e.add_r64_imm32(RAX, si as i32);
                }
            }
            e.store_state_u64(gpr_off(rt), RAX);
            LowerResult::Continue
        }
        // bc (conditional branch — ends block)
        16 => {
            let bo = bits(insn, 6, 10);
            let bi = bits(insn, 11, 15);
            let bd = sign_extend(u64::from(bits(insn, 16, 29)) << 2, 16);
            let aa = bits(insn, 30, 30) != 0;
            let lk = bits(insn, 31, 31) != 0;
            // Only lower common non-CTR-decrementing CR branches + unconditional CTR branches
            let ignore_ctr = (bo & 0b00100) != 0;
            let ignore_cr = (bo & 0b10000) != 0;
            if !ignore_ctr && !ignore_cr {
                return LowerResult::Unsupported;
            }
            let target = if aa { bd } else { u64::from(pc).wrapping_add(bd) };
            if let Some((start_pc, loop_top)) = loop_ctx {
                if !lk && target == u64::from(start_pc) {
                    // Native intra-block self-loop! Stays in x86-64 at 1000+ MIPS!
                    let iter_steps = (step_idx + 1) as i32;
                    e.sub_r64_imm32(RDI, iter_steps);
                    let j_not_taken = if !ignore_ctr {
                        e.load_state_u64(R10, OFF_CTR);
                        e.add_r64_imm32(R10, -1);
                        e.store_state_u64(OFF_CTR, R10);
                        e.test_r64_r64(R10, R10);
                        let want_zero = (bo & 0b00010) != 0;
                        Some(e.jcc_rel32(if want_zero { CC_NE } else { CC_E }))
                    } else if ignore_cr {
                        None
                    } else {
                        let expected = (bo & 0b01000) != 0;
                        let shift = (31 - (bi & 31)) as u8;
                        e.test_r32_imm32(R15, 1u32 << shift);
                        Some(e.jcc_rel32(if expected { CC_E } else { CC_NE }))
                    };
                    // Taken: if `rem_steps >= iter_steps` -> jump straight to `loop_top`!
                    e.cmp_r64_imm32(RDI, iter_steps);
                    e.jcc_rel32_to(CC_AE, loop_top);
                    // Budget exhausted at loop top -> exit to Rust
                    e.mov_m64_imm64(OFF_PC, target);
                    exit_jumps.push(e.jmp_rel32_placeholder());
                    if let Some(patch_nt) = j_not_taken {
                        let nt_lbl = e.code.len();
                        e.patch_rel32(patch_nt, nt_lbl);
                        emit_chain_exit(
                            e,
                            next_pc,
                            blocks,
                            arena_base,
                            direct_jumps,
                            dispatch_jumps,
                            exit_jumps,
                            new_pending,
                        );
                    }
                    return LowerResult::EndBlock;
                }
            }
            if lk {
                e.mov_m64_imm64(OFF_LR, next_pc);
            }
            e.sub_r64_imm32(RDI, (step_idx + 1) as i32);
            if ignore_ctr && ignore_cr {
                // Unconditional `bc` -> direct chain to `target`
                emit_chain_exit(
                    e,
                    target,
                    blocks,
                    arena_base,
                    direct_jumps,
                    dispatch_jumps,
                    exit_jumps,
                    new_pending,
                );
            } else {
                let j_taken = if !ignore_ctr {
                    e.load_state_u64(R10, OFF_CTR);
                    e.add_r64_imm32(R10, -1);
                    e.store_state_u64(OFF_CTR, R10);
                    e.test_r64_r64(R10, R10);
                    let want_zero = (bo & 0b00010) != 0;
                    e.jcc_rel32(if want_zero { CC_E } else { CC_NE })
                } else {
                    let expected = (bo & 0b01000) != 0;
                    let shift = (31 - (bi & 31)) as u8;
                    e.test_r32_imm32(R15, 1u32 << shift);
                    e.jcc_rel32(if expected { CC_NE } else { CC_E })
                };
                // Not-taken path: direct chain to `next_pc`!
                emit_chain_exit(
                    e,
                    next_pc,
                    blocks,
                    arena_base,
                    direct_jumps,
                    dispatch_jumps,
                    exit_jumps,
                    new_pending,
                );
                // Taken path: direct chain to `target`!
                let taken_lbl = e.code.len();
                e.patch_rel32(j_taken, taken_lbl);
                emit_chain_exit(
                    e,
                    target,
                    blocks,
                    arena_base,
                    direct_jumps,
                    dispatch_jumps,
                    exit_jumps,
                    new_pending,
                );
            }
            LowerResult::EndBlock
        }
        // b / bl / ba / bla (ends block -> direct block chain with backpatching!)
        18 => {
            let li = sign_extend(u64::from(bits(insn, 6, 29)) << 2, 26);
            let aa = bits(insn, 30, 30) != 0;
            let lk = bits(insn, 31, 31) != 0;
            let target = if aa { li } else { u64::from(pc).wrapping_add(li) };
            if lk {
                e.mov_m64_imm64(OFF_LR, next_pc);
            }
            e.sub_r64_imm32(RDI, (step_idx + 1) as i32);
            emit_chain_exit(
                e,
                target,
                blocks,
                arena_base,
                direct_jumps,
                dispatch_jumps,
                exit_jumps,
                new_pending,
            );
            LowerResult::EndBlock
        }
        // op 19: bclr / bcctr / CR logical ops
        19 => {
            let bo = bits(insn, 6, 10);
            let bi = bits(insn, 11, 15);
            let xo = bits(insn, 21, 30);
            let lk = bits(insn, 31, 31) != 0;
            let ignore_ctr = (bo & 0b00100) != 0;
            let ignore_cr = (bo & 0b10000) != 0;
            match xo {
                16 | 528 => {
                    if xo == 16 && !ignore_ctr {
                        return LowerResult::Unsupported;
                    }
                    let src_off = if xo == 16 { OFF_LR } else { OFF_CTR };
                    e.load_state_u64(RCX, src_off);
                    e.mov_r64_imm64(R11, !3u64);
                    e.and_r64_r64(RCX, R11);
                    if lk {
                        e.mov_m64_imm64(OFF_LR, next_pc);
                    }
                    if ignore_cr {
                        e.store_state_u64(OFF_PC, RCX);
                    } else {
                        let expected = (bo & 0b01000) != 0;
                        let shift = (31 - (bi & 31)) as u8;
                        e.mov_r64_imm64(RAX, next_pc);
                        e.load_state_u32(R10, OFF_CR);
                        e.and_r32_imm32(R10, 1u32 << shift);
                        e.cmp_r32_imm32(R10, 0);
                        e.cmov_r64_r64(if expected { CC_NE } else { CC_E }, RAX, RCX);
                        e.store_state_u64(OFF_PC, RAX);
                    }
                    e.sub_r64_imm32(RDI, (step_idx + 1) as i32);
                    dispatch_jumps.push(e.jmp_rel32_placeholder());
                    LowerResult::EndBlock
                }
                // CR logical ops: crnor(33), crandc(129), crxor(193), crnand(225), crand(257), creqv(289), crorc(417), cror(449)
                33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                    let bt = bits(insn, 6, 10) as u8;
                    let ba = bits(insn, 11, 15) as u8;
                    let bb = bits(insn, 16, 20) as u8;
                    let sa = 31 - (ba & 31);
                    let sb = 31 - (bb & 31);
                    let st = 31 - (bt & 31);
                    e.load_state_u32(R10, OFF_CR);
                    e.mov_r32_r32(RAX, R10);
                    if sa != 0 {
                        e.shr_r32_imm8(RAX, sa);
                    }
                    e.and_r32_imm32(RAX, 1);
                    e.mov_r32_r32(RCX, R10);
                    if sb != 0 {
                        e.shr_r32_imm8(RCX, sb);
                    }
                    e.and_r32_imm32(RCX, 1);
                    // Simple bit-0 boolean op in RAX:
                    match xo {
                        33 => { e.or_r32_r32(RAX, RCX); e.not_r64(RAX); e.and_r32_imm32(RAX, 1); }
                        129 => { e.not_r64(RCX); e.and_r32_r32(RAX, RCX); e.and_r32_imm32(RAX, 1); }
                        193 => { e.xor_r64_r64(RAX, RCX); }
                        225 => { e.and_r32_r32(RAX, RCX); e.not_r64(RAX); e.and_r32_imm32(RAX, 1); }
                        257 => { e.and_r32_r32(RAX, RCX); }
                        289 => { e.xor_r64_r64(RAX, RCX); e.not_r64(RAX); e.and_r32_imm32(RAX, 1); }
                        417 => { e.not_r64(RCX); e.and_r32_imm32(RCX, 1); e.or_r32_r32(RAX, RCX); }
                        449 => { e.or_r32_r32(RAX, RCX); }
                        _ => unreachable!(),
                    }
                    if st != 0 {
                        e.shl_r32_imm8(RAX, st);
                    }
                    e.and_r32_imm32(R10, !(1u32 << st));
                    e.or_r32_r32(R10, RAX);
                    e.store_state_u32(OFF_CR, R10);
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        // rlwimi / rlwimi.
        20 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let sh = bits(insn, 16, 20) as u8;
            let mb = bits(insn, 21, 25);
            let me = bits(insn, 26, 30);
            let rc = bits(insn, 31, 31) != 0;
            let m32 = mask32(mb, me);
            let m64 = if mb <= me {
                u64::from(m32)
            } else {
                (u64::from(u32::MAX) << 32) | u64::from(m32)
            };
            e.load_state_u32(RAX, gpr_off(rs));
            if sh != 0 {
                e.rol_r32_imm8(RAX, sh);
            }
            if mb > me {
                e.mov_r32_r32(RCX, RAX);
                e.shl_r64_imm8(RCX, 32);
                e.or_r64_r64(RAX, RCX);
            }
            e.mov_r64_imm64(R10, m64);
            e.and_r64_r64(RAX, R10);
            e.load_state_u64(RCX, gpr_off(ra));
            e.mov_r64_imm64(R10, !m64);
            e.and_r64_r64(RCX, R10);
            e.or_r64_r64(RAX, RCX);
            e.store_state_u64(gpr_off(ra), RAX);
            if rc {
                emit_update_cr0(e);
            }
            LowerResult::Continue
        }
        // rlwinm / rlwinm.
        21 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let sh = bits(insn, 16, 20) as u8;
            let mb = bits(insn, 21, 25);
            let me = bits(insn, 26, 30);
            let rc = bits(insn, 31, 31) != 0;
            let m = mask32(mb, me);
            e.load_state_u32(RAX, gpr_off(rs));
            if sh != 0 {
                e.rol_r32_imm8(RAX, sh);
            }
            if mb <= me {
                e.and_r32_imm32(RAX, m);
            } else {
                // Upper 32 bits = rot, lower 32 bits = rot & m
                e.mov_r32_r32(RCX, RAX);
                e.shl_r64_imm8(RCX, 32);
                e.and_r32_imm32(RAX, m);
                e.or_r64_r64(RAX, RCX);
            }
            e.store_state_u64(gpr_off(ra), RAX);
            if rc {
                emit_update_cr0(e);
            }
            LowerResult::Continue
        }
        // ori / oris / xori / xoris / andi. / andis.
        24 | 25 | 26 | 27 | 28 | 29 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let imm = u64::from(bits(insn, 16, 31));
            let val = if matches!(op, 25 | 27 | 29) { imm << 16 } else { imm };
            // Fast NOP (`ori r0, r0, 0`)
            if op == 24 && rs == 0 && ra == 0 && val == 0 {
                return LowerResult::Continue;
            }
            e.load_state_u64(RAX, gpr_off(rs));
            e.mov_r64_imm64(RCX, val);
            match op {
                24 | 25 => e.or_r64_r64(RAX, RCX),
                26 | 27 => e.xor_r64_r64(RAX, RCX),
                28 | 29 => e.and_r64_r64(RAX, RCX),
                _ => unreachable!(),
            }
            e.store_state_u64(gpr_off(ra), RAX);
            if matches!(op, 28 | 29) {
                emit_update_cr0(e);
            }
            LowerResult::Continue
        }
        // op 30: rldicl / rldicr / rldic / rldimi
        30 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let mb_me_raw = bits(insn, 21, 26);
            let m = ((mb_me_raw & 1) << 5) | (mb_me_raw >> 1);
            let xo = bits(insn, 27, 29);
            let rc = bits(insn, 31, 31) != 0;
            let sh = (bits(insn, 16, 20) | (bits(insn, 30, 30) << 5)) as u8;
            match xo {
                0 | 1 | 2 => {
                    let mask = match xo {
                        0 => u64::MAX >> m,
                        1 => u64::MAX << (63 - m),
                        2 => mask64(m, 63 - u32::from(sh)),
                        _ => unreachable!(),
                    };
                    e.load_state_u64(RAX, gpr_off(rs));
                    if sh != 0 {
                        e.rol_r64_imm8(RAX, sh);
                    }
                    if mask != u64::MAX {
                        e.mov_r64_imm64(RCX, mask);
                        e.and_r64_r64(RAX, RCX);
                    }
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                3 => {
                    let mask = mask64(m, 63 - u32::from(sh));
                    e.load_state_u64(RAX, gpr_off(rs));
                    if sh != 0 {
                        e.rol_r64_imm8(RAX, sh);
                    }
                    e.mov_r64_imm64(R10, mask);
                    e.and_r64_r64(RAX, R10);
                    e.load_state_u64(RCX, gpr_off(ra));
                    e.mov_r64_imm64(R10, !mask);
                    e.and_r64_r64(RCX, R10);
                    e.or_r64_r64(RAX, RCX);
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        // op 31: integer ALU, compares, shifts, SPRs
        31 => {
            let xo = bits(insn, 21, 30);
            let rc = bits(insn, 31, 31) != 0;
            match xo {
                // cmp / cmpl
                0 | 32 => {
                    let bf = bits(insn, 6, 8);
                    let l = bits(insn, 10, 10) != 0;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u64(RAX, gpr_off(ra));
                    e.load_state_u64(RCX, gpr_off(rb));
                    emit_cmp_cr(e, bf, l, xo == 0);
                    LowerResult::Continue
                }
                // slw / srw
                24 | 536 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u32(RAX, gpr_off(rs));
                    e.load_state_u32(RCX, gpr_off(rb));
                    e.and_r32_imm32(RCX, 0x3F);
                    e.mov_r32_imm32(R10, 0);
                    if xo == 24 {
                        e.shl_r32_cl(RAX);
                    } else {
                        e.shr_r32_cl(RAX);
                    }
                    e.cmp_r32_imm32(RCX, 32);
                    e.cmov_r32_r32(CC_AE, RAX, R10); // if shift >= 32 -> 0
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // and / andc / nor / xor / or
                28 | 60 | 124 | 316 | 444 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u64(RAX, gpr_off(rs));
                    if xo == 444 && rs == rb {
                        // mr ra, rs
                    } else {
                        e.load_state_u64(RCX, gpr_off(rb));
                        match xo {
                            28 => e.and_r64_r64(RAX, RCX),
                            60 => {
                                e.not_r64(RCX);
                                e.and_r64_r64(RAX, RCX);
                            }
                            124 => {
                                e.or_r64_r64(RAX, RCX);
                                e.not_r64(RAX);
                            }
                            316 => e.xor_r64_r64(RAX, RCX),
                            444 => e.or_r64_r64(RAX, RCX),
                            _ => unreachable!(),
                        }
                    }
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // subf / add
                40 | 266 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    if xo == 40 {
                        e.load_state_u64(RAX, gpr_off(rb));
                        e.load_state_u64(RCX, gpr_off(ra));
                        e.sub_r64_r64(RAX, RCX);
                    } else {
                        e.load_state_u64(RAX, gpr_off(ra));
                        e.load_state_u64(RCX, gpr_off(rb));
                        e.add_r64_r64(RAX, RCX);
                    }
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // neg
                104 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    e.load_state_u64(RAX, gpr_off(ra));
                    e.neg_r64(RAX);
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // mullw
                235 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u32(RAX, gpr_off(ra));
                    e.movsxd_r64_r32(RAX, RAX);
                    e.load_state_u32(RCX, gpr_off(rb));
                    e.movsxd_r64_r32(RCX, RCX);
                    e.imul_r64_r64(RAX, RCX);
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // mfspr (LR=8, CTR=9)
                339 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let spr = (bits(insn, 16, 20) << 5) | bits(insn, 11, 15);
                    let src_off = match spr {
                        8 => OFF_LR,
                        9 => OFF_CTR,
                        _ => return LowerResult::Unsupported,
                    };
                    e.load_state_u64(RAX, src_off);
                    e.store_state_u64(gpr_off(rt), RAX);
                    LowerResult::Continue
                }
                // mtspr (LR=8, CTR=9)
                467 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let spr = (bits(insn, 16, 20) << 5) | bits(insn, 11, 15);
                    let dst_off = match spr {
                        8 => OFF_LR,
                        9 => OFF_CTR,
                        _ => return LowerResult::Unsupported,
                    };
                    e.load_state_u64(RAX, gpr_off(rs));
                    e.store_state_u64(dst_off, RAX);
                    LowerResult::Continue
                }
                // extsh / extsb / extsw
                922 | 954 | 986 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    e.load_state_u32(RAX, gpr_off(rs));
                    match xo {
                        922 => e.movsx_r64_r16(RAX, RAX),
                        954 => e.movsx_r64_r8(RAX, RAX),
                        986 => e.movsxd_r64_r32(RAX, RAX),
                        _ => unreachable!(),
                    }
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // subfc / addc
                8 | 10 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    if xo == 8 {
                        e.load_state_u64(RAX, gpr_off(rb));
                        e.load_state_u64(RCX, gpr_off(ra));
                        e.sub_r64_r64(RAX, RCX);
                        emit_set_xer_ca_from_flags(e, CC_AE);
                    } else {
                        e.load_state_u64(RAX, gpr_off(ra));
                        e.load_state_u64(RCX, gpr_off(rb));
                        e.add_r64_r64(RAX, RCX);
                        emit_set_xer_ca_from_flags(e, CC_B);
                    }
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // mulhwu / mulhw
                11 | 75 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u32(RAX, gpr_off(ra));
                    e.load_state_u32(RCX, gpr_off(rb));
                    if xo == 75 {
                        e.movsxd_r64_r32(RAX, RAX);
                        e.movsxd_r64_r32(RCX, RCX);
                        e.imul_r64_r64(RAX, RCX);
                        e.sar_r64_imm8(RAX, 32);
                    } else {
                        e.imul_r64_r64(RAX, RCX);
                        e.shr_r64_imm8(RAX, 32);
                    }
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // addze
                202 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    e.load_state_u32(RCX, OFF_XER);
                    e.shr_r32_imm8(RCX, 29);
                    e.and_r32_imm32(RCX, 1);
                    e.load_state_u64(RAX, gpr_off(ra));
                    e.add_r64_r64(RAX, RCX);
                    emit_set_xer_ca_from_flags(e, CC_B);
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // srawi
                824 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let sh = bits(insn, 16, 20) as u8;
                    e.load_state_u32(RAX, gpr_off(rs));
                    if sh == 0 {
                        e.movsxd_r64_r32(RAX, RAX);
                        e.load_state_u32(R10, OFF_XER);
                        e.and_r32_imm32(R10, !(1u32 << 29));
                        e.store_state_u32(OFF_XER, R10);
                    } else {
                        e.mov_r32_r32(RCX, RAX);
                        e.sar_r32_imm8(RAX, sh);
                        e.movsxd_r64_r32(RAX, RAX);
                        e.mov_r32_r32(R10, RCX);
                        e.sar_r32_imm8(R10, 31);
                        e.and_r32_imm32(RCX, (1u32 << sh) - 1);
                        e.and_r32_r32(RCX, R10);
                        e.cmp_r32_imm32(RCX, 0);
                        emit_set_xer_ca_from_flags(e, CC_NE);
                    }
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // Cache & barrier hints: dcbst, dcbf, dcbtst, dcbt, sync/lwsync, eieio, icbi
                54 | 86 | 246 | 278 | 598 | 854 | 982 => LowerResult::Continue,
                // Indexed loads: ldx(21), lwzx(23), lbzx(87), lhzx(279), lhax(343), lfsx(535)
                21 | 23 | 87 | 279 | 343 | 535 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    let len = match xo {
                        87 => 1,
                        279 | 343 => 2,
                        23 | 535 => 4,
                        21 => 8,
                        _ => unreachable!(),
                    };
                    emit_ea_indexed_and_checks(e, ra, rb, len, false, step_idx, bails);
                    match xo {
                        87 => {
                            e.load_mem_u8_rdx_rax();
                            e.store_state_u64(gpr_off(rt), RAX);
                        }
                        279 => {
                            e.load_mem_u16_rdx_rax();
                            e.rol_r16_8(RAX);
                            e.store_state_u64(gpr_off(rt), RAX);
                        }
                        343 => {
                            e.load_mem_u16_rdx_rax();
                            e.rol_r16_8(RAX);
                            e.movsx_r64_r16(RAX, RAX);
                            e.store_state_u64(gpr_off(rt), RAX);
                        }
                        23 => {
                            e.load_mem_u32_rdx_rax();
                            e.bswap_r32(RAX);
                            e.store_state_u64(gpr_off(rt), RAX);
                        }
                        21 => {
                            e.load_mem_u64_rdx_rax();
                            e.bswap_r64(RAX);
                            e.store_state_u64(gpr_off(rt), RAX);
                        }
                        535 => {
                            e.load_mem_u32_rdx_rax();
                            e.bswap_r32(RAX);
                            e.movd_xmm0_eax();
                            e.cvtss2sd_xmm0();
                            e.store_state_f64(fpr_off(rt), 0);
                        }
                        _ => unreachable!(),
                    }
                    LowerResult::Continue
                }
                // Indexed stores: stdx(149), stwx(151), stbx(215), sthx(407), stfsx(663)
                149 | 151 | 215 | 407 | 663 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    let len = match xo {
                        215 => 1,
                        407 => 2,
                        151 | 663 => 4,
                        149 => 8,
                        _ => unreachable!(),
                    };
                    emit_ea_indexed_and_checks(e, ra, rb, len, true, step_idx, bails);
                    match xo {
                        215 => {
                            e.load_state_u32(RCX, gpr_off(rs));
                            e.store_mem_u8_rdx_rax_cl();
                        }
                        407 => {
                            e.load_state_u32(RCX, gpr_off(rs));
                            e.rol_r16_8(RCX);
                            e.store_mem_u16_rdx_rax_cx();
                        }
                        151 => {
                            e.load_state_u32(RCX, gpr_off(rs));
                            e.bswap_r32(RCX);
                            e.store_mem_u32_rdx_rax_rcx();
                        }
                        149 => {
                            e.load_state_u64(RCX, gpr_off(rs));
                            e.bswap_r64(RCX);
                            e.store_mem_u64_rdx_rax_rcx();
                        }
                        663 => {
                            e.load_state_f64(0, fpr_off(rs));
                            e.cvtsd2ss_xmm0();
                            e.movd_ecx_xmm0();
                            e.bswap_r32(RCX);
                            e.store_mem_u32_rdx_rax_rcx();
                        }
                        _ => unreachable!(),
                    }
                    LowerResult::Continue
                }
                // cntlzw (26) / cntlzd (58)
                26 | 58 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    if xo == 26 {
                        e.load_state_u32(RAX, gpr_off(rs));
                        e.test_r32_r32(RAX, RAX);
                        let jz = e.jcc_rel32(CC_E);
                        e.bsr_r32_r32(RAX, RAX);
                        e.xor_r32_imm8(RAX, 31);
                        let jdone = e.jmp_rel32_placeholder();
                        let z_lbl = e.code.len();
                        e.patch_rel32(jz, z_lbl);
                        e.mov_r32_imm32(RAX, 32);
                        let d_lbl = e.code.len();
                        e.patch_rel32(jdone, d_lbl);
                    } else {
                        e.load_state_u64(RAX, gpr_off(rs));
                        e.test_r64_r64(RAX, RAX);
                        let jz = e.jcc_rel32(CC_E);
                        e.bsr_r64_r64(RAX, RAX);
                        e.xor_r32_imm8(RAX, 63);
                        let jdone = e.jmp_rel32_placeholder();
                        let z_lbl = e.code.len();
                        e.patch_rel32(jz, z_lbl);
                        e.mov_r32_imm32(RAX, 64);
                        let d_lbl = e.code.len();
                        e.patch_rel32(jdone, d_lbl);
                    }
                    e.store_state_u64(gpr_off(ra), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // divwu (459) / divw (491)
                459 | 491 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u32(RCX, gpr_off(rb));
                    e.test_r32_r32(RCX, RCX);
                    let jz = e.jcc_rel32(CC_E);
                    e.load_state_u32(RAX, gpr_off(ra));
                    let mut jovf = None;
                    if xo == 491 {
                        // Guard i32::MIN / -1 (raises #DE on x86 idiv; PPC returns 0)
                        e.cmp_r32_imm32(RCX, u32::MAX);
                        let jnotm1 = e.jcc_rel32(CC_NE);
                        e.cmp_r32_imm32(RAX, 0x8000_0000);
                        jovf = Some(e.jcc_rel32(CC_E));
                        let cont = e.code.len();
                        e.patch_rel32(jnotm1, cont);
                    }
                    // Preserve RDX (mem_base) in R11 across x86 div/idiv
                    e.mov_r64_r64(R11, RDX);
                    if xo == 459 {
                        e.xor_r32_r32(RDX, RDX);
                        e.div_r32(RCX);
                    } else {
                        e.cdq();
                        e.idiv_r32(RCX);
                        e.movsxd_r64_r32(RAX, RAX);
                    }
                    e.mov_r64_r64(RDX, R11);
                    let jdone = e.jmp_rel32_placeholder();
                    let z_lbl = e.code.len();
                    e.patch_rel32(jz, z_lbl);
                    if let Some(j) = jovf {
                        e.patch_rel32(j, z_lbl);
                    }
                    e.xor_r32_r32(RAX, RAX);
                    let d_lbl = e.code.len();
                    e.patch_rel32(jdone, d_lbl);
                    e.store_state_u64(gpr_off(rt), RAX);
                    if rc {
                        emit_update_cr0(e);
                    }
                    LowerResult::Continue
                }
                // lvx (103) — 16-byte aligned VMX vector load
                103 => {
                    let rt = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u64(RAX, gpr_off(rb));
                    if ra != 0 {
                        e.load_state_u64(RCX, gpr_off(ra));
                        e.add_r64_r64(RAX, RCX);
                    }
                    e.and_r64_imm8(RAX, 0xF0);
                    emit_ea_checks_rax(e, 16, false, step_idx, bails);
                    e.mov_r64_r64(R11, RAX);
                    let voff = OFF_VR + (rt as i32) * 16;
                    for w in 0..4i32 {
                        if w > 0 {
                            e.add_r64_imm8(R11, 4);
                            e.mov_r64_r64(RAX, R11);
                        }
                        e.load_mem_u32_rdx_rax();
                        e.bswap_r32(RAX);
                        e.store_state_u32(voff + w * 4, RAX);
                    }
                    LowerResult::Continue
                }
                // stvx (231) — 16-byte aligned VMX vector store
                231 => {
                    let rs = bits(insn, 6, 10) as usize;
                    let ra = bits(insn, 11, 15) as usize;
                    let rb = bits(insn, 16, 20) as usize;
                    e.load_state_u64(RAX, gpr_off(rb));
                    if ra != 0 {
                        e.load_state_u64(RCX, gpr_off(ra));
                        e.add_r64_r64(RAX, RCX);
                    }
                    e.and_r64_imm8(RAX, 0xF0);
                    emit_ea_checks_rax(e, 16, true, step_idx, bails);
                    let voff = OFF_VR + (rs as i32) * 16;
                    for w in 0..4i32 {
                        if w > 0 {
                            e.add_r64_imm8(RAX, 4);
                        }
                        e.load_state_u32(RCX, voff + w * 4);
                        e.bswap_r32(RCX);
                        e.store_mem_u32_rdx_rax_rcx();
                    }
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        // lwz / lwzu
        32 | 33 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let update = op == 33;
            if update && (ra == 0 || ra == rt) {
                return LowerResult::Unsupported;
            }
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 4, false, update, step_idx, bails);
            e.load_mem_u32_rdx_rax();
            e.bswap_r32(RAX);
            e.store_state_u64(gpr_off(rt), RAX);
            if update {
                e.store_state_u64(gpr_off(ra), R11);
            }
            LowerResult::Continue
        }
        // lbz / lbzu
        34 | 35 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let update = op == 35;
            if update && (ra == 0 || ra == rt) {
                return LowerResult::Unsupported;
            }
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 1, false, update, step_idx, bails);
            e.load_mem_u8_rdx_rax();
            e.store_state_u64(gpr_off(rt), RAX);
            if update {
                e.store_state_u64(gpr_off(ra), R11);
            }
            LowerResult::Continue
        }
        // stw / stwu
        36 | 37 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let update = op == 37;
            if update && ra == 0 {
                return LowerResult::Unsupported;
            }
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 4, true, update, step_idx, bails);
            e.load_state_u32(RCX, gpr_off(rs));
            e.bswap_r32(RCX);
            e.store_mem_u32_rdx_rax_rcx();
            if update {
                e.store_state_u64(gpr_off(ra), R11);
            }
            LowerResult::Continue
        }
        // stb / stbu
        38 | 39 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let update = op == 39;
            if update && ra == 0 {
                return LowerResult::Unsupported;
            }
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 1, true, update, step_idx, bails);
            e.load_state_u32(RCX, gpr_off(rs));
            e.store_mem_u8_rdx_rax_cl();
            if update {
                e.store_state_u64(gpr_off(ra), R11);
            }
            LowerResult::Continue
        }
        // lhz / lha
        40 | 42 => {
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 2, false, false, step_idx, bails);
            e.load_mem_u16_rdx_rax();
            e.rol_r16_8(RAX);
            if op == 42 {
                e.movsx_r64_r16(RAX, RAX);
            }
            e.store_state_u64(gpr_off(rt), RAX);
            LowerResult::Continue
        }
        // sth
        44 => {
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 2, true, false, step_idx, bails);
            e.load_state_u32(RCX, gpr_off(rs));
            e.rol_r16_8(RCX);
            e.store_mem_u16_rdx_rax_cx();
            LowerResult::Continue
        }
        // lfs
        48 => {
            let frt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 4, false, false, step_idx, bails);
            e.load_mem_u32_rdx_rax();
            e.bswap_r32(RAX);
            e.movd_xmm0_eax();
            e.cvtss2sd_xmm0();
            e.store_state_f64(fpr_off(frt), 0);
            LowerResult::Continue
        }
        // lfd
        50 => {
            let frt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 8, false, false, step_idx, bails);
            e.load_mem_u64_rdx_rax();
            e.bswap_r64(RAX);
            e.store_state_u64(fpr_off(frt), RAX);
            LowerResult::Continue
        }
        // stfs
        52 => {
            let frs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 4, true, false, step_idx, bails);
            e.load_state_f64(0, fpr_off(frs));
            e.cvtsd2ss_xmm0();
            e.movd_ecx_xmm0();
            e.bswap_r32(RCX);
            e.store_mem_u32_rdx_rax_rcx();
            LowerResult::Continue
        }
        // stfd
        54 => {
            let frs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 31)), 16) as i32;
            emit_ea_and_checks(e, ra, disp, 8, true, false, step_idx, bails);
            e.load_state_u64(RCX, fpr_off(frs));
            e.bswap_r64(RCX);
            e.store_mem_u64_rdx_rax_rcx();
            LowerResult::Continue
        }
        // ld / ldu / lwa
        58 => {
            let sub = insn & 3;
            let rt = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let disp = sign_extend(u64::from(bits(insn, 16, 29)) << 2, 16) as i32;
            match sub {
                0 | 1 => {
                    let update = sub == 1;
                    if update && (ra == 0 || ra == rt) {
                        return LowerResult::Unsupported;
                    }
                    emit_ea_and_checks(e, ra, disp, 8, false, update, step_idx, bails);
                    e.load_mem_u64_rdx_rax();
                    e.bswap_r64(RAX);
                    e.store_state_u64(gpr_off(rt), RAX);
                    if update {
                        e.store_state_u64(gpr_off(ra), R11);
                    }
                    LowerResult::Continue
                }
                2 => {
                    emit_ea_and_checks(e, ra, disp, 4, false, false, step_idx, bails);
                    e.load_mem_u32_rdx_rax();
                    e.bswap_r32(RAX);
                    e.movsxd_r64_r32(RAX, RAX);
                    e.store_state_u64(gpr_off(rt), RAX);
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        // op 59: single-precision FP arithmetic (Rc=0)
        59 => {
            if (insn & 1) != 0 {
                return LowerResult::Unsupported;
            }
            let frt = bits(insn, 6, 10) as usize;
            let fra = bits(insn, 11, 15) as usize;
            let frb = bits(insn, 16, 20) as usize;
            let frc = bits(insn, 21, 25) as usize;
            let xo = bits(insn, 26, 30);
            match xo {
                18 | 20 | 21 => {
                    e.load_state_f64_as_f32(0, fpr_off(fra));
                    e.load_state_f64_as_f32(1, fpr_off(frb));
                    let op_byte = match xo {
                        18 => 0x5E,
                        20 => 0x5C,
                        _ => 0x58,
                    };
                    e.sse_ss_op(op_byte, 0, 1);
                    e.cvtss2sd_xmm0();
                    e.store_state_f64(fpr_off(frt), 0);
                    LowerResult::Continue
                }
                22 => {
                    // fsqrts
                    e.load_state_f64_as_f32(0, fpr_off(frb));
                    e.sqrtss_xmm0();
                    e.cvtss2sd_xmm0();
                    e.store_state_f64(fpr_off(frt), 0);
                    LowerResult::Continue
                }
                25 => {
                    e.load_state_f64_as_f32(0, fpr_off(fra));
                    e.load_state_f64_as_f32(1, fpr_off(frc));
                    e.sse_ss_op(0x59, 0, 1);
                    e.cvtss2sd_xmm0();
                    e.store_state_f64(fpr_off(frt), 0);
                    LowerResult::Continue
                }
                28 | 29 | 30 | 31 => {
                    e.load_state_f64_as_f32(0, fpr_off(fra));
                    e.load_state_f64_as_f32(1, fpr_off(frc));
                    e.sse_ss_op(0x59, 0, 1);
                    e.load_state_f64_as_f32(1, fpr_off(frb));
                    e.sse_ss_op(if xo == 29 || xo == 31 { 0x58 } else { 0x5C }, 0, 1);
                    e.cvtss2sd_xmm0();
                    if xo == 30 || xo == 31 {
                        // fnmsubs / fnmadds: negate result
                        e.store_state_f64(fpr_off(frt), 0);
                        e.load_state_u64(RAX, fpr_off(frt));
                        e.mov_r64_imm64(RCX, 1u64 << 63);
                        e.xor_r64_r64(RAX, RCX);
                        e.store_state_u64(fpr_off(frt), RAX);
                    } else {
                        e.store_state_f64(fpr_off(frt), 0);
                    }
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        // std / stdu
        62 => {
            let sub = insn & 3;
            if sub > 1 {
                return LowerResult::Unsupported;
            }
            let rs = bits(insn, 6, 10) as usize;
            let ra = bits(insn, 11, 15) as usize;
            let update = sub == 1;
            if update && ra == 0 {
                return LowerResult::Unsupported;
            }
            let disp = sign_extend(u64::from(bits(insn, 16, 29)) << 2, 16) as i32;
            emit_ea_and_checks(e, ra, disp, 8, true, update, step_idx, bails);
            e.load_state_u64(RCX, gpr_off(rs));
            e.bswap_r64(RCX);
            e.store_mem_u64_rdx_rax_rcx();
            if update {
                e.store_state_u64(gpr_off(ra), R11);
            }
            LowerResult::Continue
        }
        // op 63: double-precision FP arithmetic & fmr/fneg/fabs (Rc=0)
        63 => {
            if (insn & 1) != 0 {
                return LowerResult::Unsupported;
            }
            let frt = bits(insn, 6, 10) as usize;
            let fra = bits(insn, 11, 15) as usize;
            let frb = bits(insn, 16, 20) as usize;
            let frc = bits(insn, 21, 25) as usize;
            let xo10 = bits(insn, 21, 30);
            let xo5 = bits(insn, 26, 30);
            match xo10 {
                0 | 32 => {
                    // fcmpu / fcmpo
                    let bf = bits(insn, 6, 8);
                    let shift = ((7 - bf) * 4) as u8;
                    let cr_mask = !(0xFu32 << shift);
                    e.load_state_f64(0, fpr_off(fra));
                    e.load_state_f64(1, fpr_off(frb));
                    e.ucomisd_xmm0_xmm1();
                    e.mov_r32_imm32(R10, 0b0100); // GT
                    e.mov_r32_imm32(R11, 0b0010); // EQ
                    e.cmov_r32_r32(CC_E, R10, R11);
                    e.mov_r32_imm32(R11, 0b1000); // LT
                    e.cmov_r32_r32(CC_B, R10, R11);
                    e.mov_r32_imm32(R11, 0b0001); // FU (NaN -> PF=1)
                    e.cmov_r32_r32(0xA, R10, R11); // CC_P = 0xA
                    // Update FPSCR[12..16]
                    e.mov_r32_r32(RCX, R10);
                    e.shl_r32_imm8(RCX, 12);
                    e.load_state_u32(R11, OFF_FPSCR);
                    e.and_r32_imm32(R11, !(0x1Fu32 << 12));
                    e.or_r32_r32(R11, RCX);
                    e.store_state_u32(OFF_FPSCR, R11);
                    // Update CR field bf
                    if shift != 0 {
                        e.shl_r32_imm8(R10, shift);
                    }
                    e.load_state_u32(R11, OFF_CR);
                    e.and_r32_imm32(R11, cr_mask);
                    e.or_r32_r32(R11, R10);
                    e.store_state_u32(OFF_CR, R11);
                    return LowerResult::Continue;
                }
                12 => {
                    // frsp
                    e.load_state_f64(0, fpr_off(frb));
                    e.cvtsd2ss_xmm0();
                    e.cvtss2sd_xmm0();
                    e.store_state_f64(fpr_off(frt), 0);
                    return LowerResult::Continue;
                }
                15 => {
                    // fctiwz: trunc f64 -> i32; bail on 0x8000_0000 (NaN/overflow/MIN) for exact PPC saturation
                    e.load_state_f64(0, fpr_off(frb));
                    e.cvttsd2si_eax_xmm0();
                    e.cmp_r32_imm32(RAX, 0x8000_0000);
                    bails.push((e.jcc_rel32(CC_E), step_idx));
                    e.store_state_u64(fpr_off(frt), RAX);
                    return LowerResult::Continue;
                }
                814 | 815 => {
                    // fctid (814, round ties even) / fctidz (815, trunc): f64 -> i64; bail on i64::MIN for exact PPC saturation
                    e.load_state_f64(0, fpr_off(frb));
                    if xo10 == 814 {
                        e.cvtsd2si_rax_xmm0();
                    } else {
                        e.cvttsd2si_rax_xmm0();
                    }
                    e.mov_r64_imm64(RCX, i64::MIN as u64);
                    e.cmp_r64_r64(RAX, RCX);
                    bails.push((e.jcc_rel32(CC_E), step_idx));
                    e.store_state_u64(fpr_off(frt), RAX);
                    return LowerResult::Continue;
                }
                72 => {
                    // fmr
                    e.load_state_u64(RAX, fpr_off(frb));
                    e.store_state_u64(fpr_off(frt), RAX);
                    return LowerResult::Continue;
                }
                40 => {
                    // fneg
                    e.load_state_u64(RAX, fpr_off(frb));
                    e.mov_r64_imm64(RCX, 1u64 << 63);
                    e.xor_r64_r64(RAX, RCX);
                    e.store_state_u64(fpr_off(frt), RAX);
                    return LowerResult::Continue;
                }
                136 => {
                    // fnabs
                    e.load_state_u64(RAX, fpr_off(frb));
                    e.mov_r64_imm64(RCX, 1u64 << 63);
                    e.or_r64_r64(RAX, RCX);
                    e.store_state_u64(fpr_off(frt), RAX);
                    return LowerResult::Continue;
                }
                264 => {
                    // fabs
                    e.load_state_u64(RAX, fpr_off(frb));
                    e.mov_r64_imm64(RCX, !(1u64 << 63));
                    e.and_r64_r64(RAX, RCX);
                    e.store_state_u64(fpr_off(frt), RAX);
                    return LowerResult::Continue;
                }
                846 => {
                    // fcfid
                    e.load_state_u64(RAX, fpr_off(frb));
                    e.cvtsi2sd_xmm0_rax();
                    e.store_state_f64(fpr_off(frt), 0);
                    return LowerResult::Continue;
                }
                _ => {}
            }
            match xo5 {
                23 => {
                    // fsel frt, fra, frc, frb -> if fra >= 0.0 { frc } else { frb }
                    e.load_state_f64(0, fpr_off(fra));
                    e.xorpd_xmm1();
                    e.load_state_u64(RAX, fpr_off(frb));
                    e.load_state_u64(RCX, fpr_off(frc));
                    e.ucomisd_xmm0_xmm1();
                    e.cmov_r64_r64(CC_AE, RAX, RCX);
                    e.store_state_u64(fpr_off(frt), RAX);
                    LowerResult::Continue
                }
                18 | 20 | 21 => {
                    e.load_state_f64(0, fpr_off(fra));
                    e.load_state_f64(1, fpr_off(frb));
                    let op_byte = match xo5 {
                        18 => 0x5E,
                        20 => 0x5C,
                        _ => 0x58,
                    };
                    e.sse_sd_op(op_byte, 0, 1);
                    e.store_state_f64(fpr_off(frt), 0);
                    LowerResult::Continue
                }
                22 => {
                    // fsqrts
                    e.load_state_f64_as_f32(0, fpr_off(frb));
                    e.sqrtss_xmm0();
                    e.cvtss2sd_xmm0();
                    e.store_state_f64(fpr_off(frt), 0);
                    LowerResult::Continue
                }
                25 => {
                    e.load_state_f64(0, fpr_off(fra));
                    e.load_state_f64(1, fpr_off(frc));
                    e.sse_sd_op(0x59, 0, 1);
                    e.store_state_f64(fpr_off(frt), 0);
                    LowerResult::Continue
                }
                28 | 29 | 30 | 31 => {
                    e.load_state_f64(0, fpr_off(fra));
                    e.load_state_f64(1, fpr_off(frc));
                    e.sse_sd_op(0x59, 0, 1);
                    e.load_state_f64(1, fpr_off(frb));
                    e.sse_sd_op(if xo5 == 29 || xo5 == 31 { 0x58 } else { 0x5C }, 0, 1);
                    e.store_state_f64(fpr_off(frt), 0);
                    if xo5 == 30 || xo5 == 31 {
                        e.load_state_u64(RAX, fpr_off(frt));
                        e.mov_r64_imm64(RCX, 1u64 << 63);
                        e.xor_r64_r64(RAX, RCX);
                        e.store_state_u64(fpr_off(frt), RAX);
                    }
                    LowerResult::Continue
                }
                _ => LowerResult::Unsupported,
            }
        }
        _ => LowerResult::Unsupported,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PpuBackend, PpuInterpreter};
    use cellforge_memory::PAGE_SIZE;

    fn run_diff(insns: &[u32], init_state: impl Fn(&mut PpuThreadState), max_steps: u64) {
        let mem_interp = MemoryBus::new().unwrap();
        let mem_jit = MemoryBus::new().unwrap();
        let code_base = 0x0001_0000u32;
        let data_base = 0x0002_0000u32;
        for m in [&mem_interp, &mem_jit] {
            m.map_region(code_base, PAGE_SIZE).unwrap();
            m.map_region(data_base, PAGE_SIZE).unwrap();
            for (i, &w) in insns.iter().enumerate() {
                m.write_u32(code_base + (i as u32) * 4, w).unwrap();
            }
            m.write_u32(data_base, 0x1234_5678).unwrap();
            m.write_u64(data_base + 8, 0xDEAD_BEEF_CAFE_BABE).unwrap();
            m.write_u32(data_base + 16, 3.5f32.to_bits()).unwrap();
            m.write_u32(data_base + 20, (-1.25f32).to_bits()).unwrap();
        }

        let mut st_i = PpuThreadState::new(1);
        let mut st_j = PpuThreadState::new(1);
        st_i.pc = u64::from(code_base);
        st_j.pc = u64::from(code_base);
        init_state(&mut st_i);
        init_state(&mut st_j);

        let mut interp = PpuInterpreter;
        for _ in 0..max_steps {
            let _ = interp.step(&mut st_i, &mem_interp).unwrap();
        }

        let mut jit = PpuJit::new();
        let mut ran = 0u64;
        mem_jit.with_batch_read_lock(|| {
            while ran < max_steps {
                let s = unsafe { jit.run_block(&mut st_j, &mem_jit, max_steps - ran) };
                if s > 0 {
                    ran += s;
                } else {
                    let _ = interp.step(&mut st_j, &mem_jit).unwrap();
                    ran += 1;
                }
            }
        });

        assert_eq!(st_j.pc, st_i.pc, "PC mismatch");
        assert_eq!(st_j.lr, st_i.lr, "LR mismatch");
        assert_eq!(st_j.ctr, st_i.ctr, "CTR mismatch");
        assert_eq!(st_j.cr, st_i.cr, "CR mismatch (jit={:#010X} interp={:#010X})", st_j.cr, st_i.cr);
        assert_eq!(st_j.timebase, st_i.timebase, "TB mismatch");
        assert_eq!(st_j.gpr, st_i.gpr, "GPR mismatch");
        assert_eq!(st_j.vr, st_i.vr, "VR mismatch");
        for i in 0..32 {
            assert_eq!(
                st_j.fpr[i].to_bits(),
                st_i.fpr[i].to_bits(),
                "FPR[{i}] mismatch: jit={} interp={}",
                st_j.fpr[i],
                st_i.fpr[i]
            );
        }
        let mut b_i = [0u8; 64];
        let mut b_j = [0u8; 64];
        mem_interp.read_bytes(data_base, &mut b_i).unwrap();
        mem_jit.read_bytes(data_base, &mut b_j).unwrap();
        assert_eq!(b_j, b_i, "Data memory mismatch");
    }

    #[test]
    fn test_jit_matches_interpreter_alu_mem_fp_and_branches() {
        let insns = [
            // lis r3, 2 ; ori r3, r3, 0 -> r3 = 0x20000
            (15 << 26) | (3 << 21) | 2,
            // lwz r4, 0(r3)
            (32 << 26) | (4 << 21) | (3 << 16),
            // ld r5, 8(r3)
            (58 << 26) | (5 << 21) | (3 << 16) | 8,
            // rlwinm. r6, r4, 4, 28, 3 (wrap mask MB > ME!)
            (21 << 26) | (4 << 21) | (6 << 16) | (4 << 11) | (28 << 6) | (3 << 1) | 1,
            // stw r6, 32(r3)
            (36 << 26) | (6 << 21) | (3 << 16) | 32,
            // std r5, 40(r3)
            (62 << 26) | (5 << 21) | (3 << 16) | 40,
            // lfs f1, 16(r3); lfs f2, 20(r3); fadds f3, f1, f2; stfs f3, 48(r3)
            (48 << 26) | (1 << 21) | (3 << 16) | 16,
            (48 << 26) | (2 << 21) | (3 << 16) | 20,
            (59 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (21 << 1),
            (52 << 26) | (3 << 21) | (3 << 16) | 48,
            // li r7, 5; mtctr r7
            (14 << 26) | (7 << 21) | 5,
            (31 << 26) | (7 << 21) | (9 << 16) | (467 << 1),
            // loop: addi r8, r8, 3; cmpwi cr2, r8, 12; bdnz loop (-8)
            (14 << 26) | (8 << 21) | (8 << 16) | 3,
            (11 << 26) | (2 << 23) | (8 << 16) | 12,
            (16 << 26) | (16 << 21) | (((-8i32 as u32) >> 2) & 0x3FFF) << 2,
            // nop
            0x6000_0000,
        ];
        run_diff(
            &insns,
            |s| {
                s.xer = 1u64 << 31; // test XER.SO propagation into CR!
                s.gpr[8] = 0;
            },
            28,
        );
    }

    #[test]
    fn test_jit_matches_interpreter_shifts_ext_logic_and_indirect_branches() {
        let insns = [
            // slw r4, r3, r5 (shift 4); srw r6, r3, r7 (shift 32 -> must be 0!)
            (31 << 26) | (3 << 21) | (4 << 16) | (5 << 11) | (24 << 1),
            (31 << 26) | (3 << 21) | (6 << 16) | (7 << 11) | (536 << 1) | 1,
            // extsb r8, r3; extsh r9, r3; extsw r10, r3
            (31 << 26) | (3 << 21) | (8 << 16) | (954 << 1),
            (31 << 26) | (3 << 21) | (9 << 16) | (922 << 1),
            (31 << 26) | (3 << 21) | (10 << 16) | (986 << 1),
            // andc r11, r3, r5; nor r12, r3, r5; neg r13, r5; mullw r14, r5, r13
            (31 << 26) | (3 << 21) | (11 << 16) | (5 << 11) | (60 << 1),
            (31 << 26) | (3 << 21) | (12 << 16) | (5 << 11) | (124 << 1),
            (31 << 26) | (13 << 21) | (5 << 16) | (104 << 1),
            (31 << 26) | (14 << 21) | (5 << 16) | (13 << 11) | (235 << 1) | 1,
            // bl +8 (skip next insn, set LR)
            (18 << 26) | (8) | 1,
            // skipped: li r15, 999
            (14 << 26) | (15 << 21) | 999,
            // target: li r16, 42; blr (returns to skipped insn!)
            (14 << 26) | (16 << 21) | 42,
            (19 << 26) | (20 << 21) | (16 << 1),
        ];
        run_diff(
            &insns,
            |s| {
                s.gpr[3] = 0xFFFF_FF85;
                s.gpr[5] = 4;
                s.gpr[7] = 32;
            },
            13,
        );
    }

    #[test]
    fn test_jit_bails_cleanly_when_reservation_active() {
        let mem = MemoryBus::new().unwrap();
        let code_base = 0x0001_0000u32;
        let data_base = 0x0002_0000u32;
        mem.map_region(code_base, PAGE_SIZE).unwrap();
        mem.map_region(data_base, PAGE_SIZE).unwrap();
        // addi r3, r0, 0x20000 (lis r3, 2); stw r4, 0(r3)
        mem.write_u32(code_base, (15 << 26) | (3 << 21) | 2).unwrap();
        mem.write_u32(code_base + 4, (36 << 26) | (4 << 21) | (3 << 16)).unwrap();

        let _ = mem.reserve_line(99, data_base).unwrap();
        let mut st = PpuThreadState::new(1);
        st.pc = u64::from(code_base);
        st.gpr[4] = 0xAABB_CCDD;

        let mut jit = PpuJit::new();
        let steps = mem.with_batch_read_lock(|| unsafe { jit.run_block(&mut st, &mem, 10) });
        // Should execute lis (1 step) and bail right before stw so interpreter invalidates reservation!
        assert_eq!(steps, 1);
        assert_eq!(st.pc, u64::from(code_base + 4));
        assert_eq!(st.gpr[3], 0x20000);
        assert_eq!(mem.read_u32(data_base).unwrap(), 0);
    }

    #[test]
    fn test_jit_matches_interpreter_rld_carry_srawi_mulhw_and_indexed_mem() {
        let enc_md = |rs: u32, ra: u32, sh: u32, m: u32, xo: u32, rc: u32| -> u32 {
            let mb_me_raw = ((m & 0x1F) << 1) | ((m >> 5) & 1);
            (30 << 26)
                | (rs << 21)
                | (ra << 16)
                | ((sh & 0x1F) << 11)
                | (mb_me_raw << 5)
                | (xo << 2)
                | (((sh >> 5) & 1) << 1)
                | rc
        };
        let prog = [
            // rldicl r4, r3, 0, 32 (zero-extend 32-bit)
            enc_md(3, 4, 0, 32, 0, 0),
            // rldicr r5, r3, 4, 59 (shift left 4)
            enc_md(3, 5, 4, 59, 1, 1),
            // rldimi r6, r3, 8, 48
            enc_md(3, 6, 8, 48, 3, 0),
            // rlwimi r7, r3, 4, 16, 27
            (20 << 26) | (3 << 21) | (7 << 16) | (4 << 11) | (16 << 6) | (27 << 1) | 1,
            // addic. r8, r9, 5 (triggers carry from 0xFFFF_FFFF_FFFF_FFFD + 5)
            (13 << 26) | (8 << 21) | (9 << 16) | 5,
            // addze r10, r11 (adds carry=1)
            (31 << 26) | (10 << 21) | (11 << 16) | (202 << 1),
            // subfc r12, r13, r14 (b - a, sets CA = !borrow)
            (31 << 26) | (12 << 21) | (13 << 16) | (14 << 11) | (8 << 1) | 1,
            // subfic r15, r14, 10
            (8 << 26) | (15 << 21) | (14 << 16) | 10,
            // addc r16, r9, r14
            (31 << 26) | (16 << 21) | (9 << 16) | (14 << 11) | (10 << 1),
            // mulhw r17, r18, r19 (signed high 32)
            (31 << 26) | (17 << 21) | (18 << 16) | (19 << 11) | (75 << 1) | 1,
            // mulhwu r20, r18, r19 (unsigned high 32)
            (31 << 26) | (20 << 21) | (18 << 16) | (19 << 11) | (11 << 1),
            // srawi r21, r18, 3 (negative with non-zero shifted-out bits -> CA=1)
            (31 << 26) | (18 << 21) | (21 << 16) | (3 << 11) | (824 << 1) | 1,
            // dcbt r0, r22 (NOP)
            (31 << 26) | (22 << 11) | (278 << 1),
            // stwx r3, r22, r23; lwzx r24, r22, r23
            (31 << 26) | (3 << 21) | (22 << 16) | (23 << 11) | (151 << 1),
            (31 << 26) | (24 << 21) | (22 << 16) | (23 << 11) | (23 << 1),
            // stbx r3, r22, r25; lbzx r26, r22, r25
            (31 << 26) | (3 << 21) | (22 << 16) | (25 << 11) | (215 << 1),
            (31 << 26) | (26 << 21) | (22 << 16) | (25 << 11) | (87 << 1),
            // stfsx f1, r22, r27; lfsx f2, r22, r27
            (31 << 26) | (1 << 21) | (22 << 16) | (27 << 11) | (663 << 1),
            (31 << 26) | (2 << 21) | (22 << 16) | (27 << 11) | (535 << 1),
        ];
        run_diff(
            &prog,
            |s| {
                s.gpr[3] = 0xDEAD_BEEF_1234_5678;
                s.gpr[6] = 0xFFFF_0000_FFFF_0000;
                s.gpr[7] = 0xAAAA_BBBB_CCCC_DDDD;
                s.gpr[9] = 0xFFFF_FFFF_FFFF_FFFD;
                s.gpr[11] = 100;
                s.gpr[13] = 50;
                s.gpr[14] = 20;
                s.gpr[18] = (-1234567i32 as i64) as u64;
                s.gpr[19] = 0x4000_0003;
                s.gpr[22] = 0x0002_0000;
                s.gpr[23] = 16;
                s.gpr[25] = 24;
                s.gpr[27] = 32;
                s.fpr[1] = 3.25;
            },
            prog.len() as u64,
        );
    }

    #[test]
    fn test_jit_matches_interpreter_fcmpu_frsp_fnabs_and_fma() {
        let prog = [
            // fcmpu cr1, f1, f2 (1.5 < 2.5 -> LT)
            (63 << 26) | (1 << 23) | (1 << 16) | (2 << 11) | (0 << 1),
            // fcmpu cr2, f2, f2 (2.5 == 2.5 -> EQ)
            (63 << 26) | (2 << 23) | (2 << 16) | (2 << 11) | (0 << 1),
            // fcmpu cr3, f2, f1 (2.5 > 1.5 -> GT)
            (63 << 26) | (3 << 23) | (2 << 16) | (1 << 11) | (0 << 1),
            // fcmpu cr4, f3, f1 (NaN -> FU)
            (63 << 26) | (4 << 23) | (3 << 16) | (1 << 11) | (0 << 1),
            // frsp f4, f5
            (63 << 26) | (4 << 21) | (5 << 11) | (12 << 1),
            // fnabs f6, f1
            (63 << 26) | (6 << 21) | (1 << 11) | (136 << 1),
            // fmadd f7, f1, f2, f4 (f1*f4 + f2)
            (63 << 26) | (7 << 21) | (1 << 16) | (2 << 11) | (4 << 6) | (29 << 1),
            // fnmadds f8, f1, f2, f4 (-(f1*f4 + f2))
            (59 << 26) | (8 << 21) | (1 << 16) | (2 << 11) | (4 << 6) | (31 << 1),
        ];
        run_diff(
            &prog,
            |s| {
                s.fpr[1] = 1.5;
                s.fpr[2] = 2.5;
                s.fpr[3] = f64::NAN;
                s.fpr[5] = 1.2345678901234567;
            },
            prog.len() as u64,
        );
    }

    #[test]
    fn test_jit_native_self_loop_matches_interpreter_full_and_partial_budget() {
        // 3-instruction tight loop: addi r3, r3, 7; add r4, r4, r3; bdnz -8 (jumps to insn 0)
        let prog = [
            (14 << 26) | (3 << 21) | (3 << 16) | 7,
            (31 << 26) | (4 << 21) | (4 << 16) | (3 << 11) | (266 << 1),
            (16 << 26) | (16 << 21) | (((-8i16) as u16) as u32), // bo=16 (dec CTR, branch if != 0), bd=-8
        ];
        // Full 200 iterations = 600 instructions
        run_diff(&prog, |s| { s.ctr = 200; s.gpr[3] = 1; s.gpr[4] = 0; }, 600);
        // Partial budget: stop mid-loop after 100 instructions (33 iters + 1 insn)
        run_diff(&prog, |s| { s.ctr = 200; s.gpr[3] = 1; s.gpr[4] = 0; }, 100);
    }

    #[test]
    fn test_jit_matches_interpreter_cntlz_div_lvx_stvx_and_fcti() {
        let prog = [
            // cntlzw r10, r3
            (31 << 26) | (3 << 21) | (10 << 16) | (26 << 1) | 1,
            // cntlzw r11, r4 (zero)
            (31 << 26) | (4 << 21) | (11 << 16) | (26 << 1),
            // cntlzd r12, r5
            (31 << 26) | (5 << 21) | (12 << 16) | (58 << 1) | 1,
            // cntlzd r13, r4 (zero)
            (31 << 26) | (4 << 21) | (13 << 16) | (58 << 1),
            // divwu r14, r3, r6
            (31 << 26) | (14 << 21) | (3 << 16) | (6 << 11) | (459 << 1) | 1,
            // divwu r15, r3, r4 (div by zero -> 0)
            (31 << 26) | (15 << 21) | (3 << 16) | (4 << 11) | (459 << 1),
            // divw r16, r7, r8 (negative / positive)
            (31 << 26) | (16 << 21) | (7 << 16) | (8 << 11) | (491 << 1) | 1,
            // divw r17, r9, r20 (i32::MIN / -1 -> 0)
            (31 << 26) | (17 << 21) | (9 << 16) | (20 << 11) | (491 << 1),
            // stvx v2, r0, r21 (unaligned EA masked to 16 bytes)
            (31 << 26) | (2 << 21) | (0 << 16) | (21 << 11) | (231 << 1),
            // lvx v3, r0, r21
            (31 << 26) | (3 << 21) | (0 << 16) | (21 << 11) | (103 << 1),
            // fctiwz f10, f1 (-42.9 -> -42)
            (63 << 26) | (10 << 21) | (1 << 11) | (15 << 1),
            // fctidz f11, f2 (123456789012.7 -> 123456789012)
            (63 << 26) | (11 << 21) | (2 << 11) | (815 << 1),
            // fctiwz f12, f3 (NaN -> bails to interpreter -> i32::MIN)
            (63 << 26) | (12 << 21) | (3 << 11) | (15 << 1),
            // fctid f13, f4 (round_ties_even: 2.5 -> 2)
            (63 << 26) | (13 << 21) | (4 << 11) | (814 << 1),
            // vspltisw v4, -3 (simm5 = 29)
            (4 << 26) | (4 << 21) | (29 << 16) | 908,
            // vspltw v5, v2, 2
            (4 << 26) | (5 << 21) | (2 << 16) | (2 << 11) | 652,
            // vor v6, v2, v4
            (4 << 26) | (6 << 21) | (2 << 16) | (4 << 11) | 1156,
            // vxor v7, v2, v5
            (4 << 26) | (7 << 21) | (2 << 16) | (5 << 11) | 1220,
            // vand v8, v2, v4
            (4 << 26) | (8 << 21) | (2 << 16) | (4 << 11) | 1028,
            // vaddfp v9, v10, v11
            (4 << 26) | (9 << 21) | (10 << 16) | (11 << 11) | 10,
            // vsubfp v12, v10, v11
            (4 << 26) | (12 << 21) | (10 << 16) | (11 << 11) | 74,
            // vmaddfp v13, v10, v11, v14 (v10*v14 + v11)
            (4 << 26) | (13 << 21) | (10 << 16) | (11 << 11) | (14 << 6) | 46,
            // vnmsubfp v15, v10, v11, v14 (v11 - v10*v14)
            (4 << 26) | (15 << 21) | (10 << 16) | (11 << 11) | (14 << 6) | 47,
        ];
        run_diff(
            &prog,
            |s| {
                s.gpr[3] = 0x0012_3456;
                s.gpr[4] = 0;
                s.gpr[5] = 0x0000_0000_0080_0000;
                s.gpr[6] = 17;
                s.gpr[7] = (-1000i64) as u64;
                s.gpr[8] = 33;
                s.gpr[9] = 0x8000_0000;
                s.gpr[20] = u64::MAX;
                s.gpr[21] = 0x0002_0107; // unaligned -> masked to 0x0002_0100
                s.vr[2] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
                s.vr[10] = [1.5f32.to_bits(), (-2.0f32).to_bits(), 3.25f32.to_bits(), 0.5f32.to_bits()];
                s.vr[11] = [0.5f32.to_bits(), 4.0f32.to_bits(), (-1.25f32).to_bits(), 2.0f32.to_bits()];
                s.vr[14] = [2.0f32.to_bits(), 3.0f32.to_bits(), 4.0f32.to_bits(), (-1.0f32).to_bits()];
                s.fpr[1] = -42.9;
                s.fpr[2] = 123_456_789_012.7;
                s.fpr[3] = f64::NAN;
                s.fpr[4] = 2.5;
            },
            prog.len() as u64,
        );
    }
}
