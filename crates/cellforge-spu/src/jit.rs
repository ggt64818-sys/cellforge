//! Native x86-64 SSE2 basic-block JIT compiler for the Cell Broadband Engine SPU.
//!
//! Compiles hot SPU 128-bit SIMD basic blocks directly into Windows x86-64 machine code in an
//! executable `VirtualAlloc` arena. Every SPU load/store (`lqd`/`stqd`/`lqx`/`stqx`/`lqa`/`stqa`)
//! accesses the contiguous 256 KiB Local Store directly via `[r12 + (ea & 0x3FFF0)]` with zero
//! bounds checks or page-table lookups. Any instruction not yet lowered (such as MFC channel I/O
//! `rdch`/`wrch` or `stop`) exits cleanly with exact `pc` and step count so `SpuInterpreter`
//! executes it with 100% architectural fidelity.

use std::mem::offset_of;
use std::ptr;

use cellforge_memory::{MemoryBus, MemoryError};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE,
};

use crate::{SpuBackend, SpuInterpreter, SpuStepOutcome, SpuThreadState, SPU_LS_MASK};

const SPU_JIT_ARENA_SIZE: usize = 32 * 1024 * 1024; // 32 MiB RWX code cache
const SPU_MAX_BLOCK_INSNS: usize = 64;
const SPU_L1_ENTRIES: usize = 65_536; // Covers entire 256 KiB LS (4-byte aligned) with zero collisions!

const OFF_GPR: i32 = offset_of!(SpuThreadState, gpr) as i32;
const OFF_PC: i32 = offset_of!(SpuThreadState, pc) as i32;

/// Native arena trampoline signature (Windows x64 ABI):
/// `rcx = state`, `rdx = ls_ptr`, `r8 = l1_ptr`, `r9 = max_steps` -> `rax = total steps executed`.
type SpuJitEnterFn = unsafe extern "C" fn(
    state: *mut SpuThreadState,
    ls_ptr: *mut u8,
    l1_ptr: *const SpuL1Entry,
    max_steps: u64,
) -> u64;

#[repr(C)]
#[derive(Clone, Copy)]
struct SpuL1Entry {
    entry: *const u8, // offset 0 (null = uncompiled or unlowerable -> exit to Rust)
    max_steps: u32,   // offset 8
    _pad: u32,        // offset 12
}

impl SpuL1Entry {
    const EMPTY: Self = Self {
        entry: ptr::null(),
        max_steps: 0,
        _pad: 0,
    };
}

pub struct SpuJit {
    arena: *mut u8,
    used: usize,
    enter_fn: Option<SpuJitEnterFn>,
    dispatcher_off: usize,
    exit_off: usize,
    /// Direct-mapped table covering every 4-byte PC in the 256 KiB Local Store (`pc >> 2`).
    l1: Box<[SpuL1Entry]>,
    /// 256-bit bitmap of 1 KiB LS pages that currently contain compiled code.
    code_pages: [u64; 4],
    /// Tracks slots known to start with an unlowerable instruction so we never re-compile them.
    unlowerable: Box<[u8]>,
}

// SAFETY: `SpuJit` owns its RWX arena exclusively and is only mutated via `&mut self`
// on the single thread driving that SPU instance.
unsafe impl Send for SpuJit {}

impl Drop for SpuJit {
    fn drop(&mut self) {
        if !self.arena.is_null() {
            unsafe {
                VirtualFree(self.arena.cast(), 0, MEM_RELEASE);
            }
        }
    }
}

impl Default for SpuJit {
    fn default() -> Self {
        Self::new()
    }
}

impl SpuJit {
    pub fn new() -> Self {
        let arena = unsafe {
            VirtualAlloc(
                ptr::null(),
                SPU_JIT_ARENA_SIZE,
                MEM_RESERVE | MEM_COMMIT,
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
            l1: vec![SpuL1Entry::EMPTY; SPU_L1_ENTRIES].into_boxed_slice(),
            code_pages: [0; 4],
            unlowerable: vec![0u8; SPU_L1_ENTRIES].into_boxed_slice(),
        };
        if !arena.is_null() {
            jit.emit_trampoline_and_dispatcher();
        }
        jit
    }

    /// Invalidates all compiled blocks overlapping any 1 KiB LS page dirtied by MFC DMA GET.
    #[inline]
    fn sync_dma_coherence(&mut self, state: &mut SpuThreadState) {
        let dirty = state.ls_dma_dirty;
        if (dirty[0] | dirty[1] | dirty[2] | dirty[3]) == 0 {
            return;
        }
        state.ls_dma_dirty = [0; 4];
        let overlap = [
            dirty[0] & self.code_pages[0],
            dirty[1] & self.code_pages[1],
            dirty[2] & self.code_pages[2],
            dirty[3] & self.code_pages[3],
        ];
        if (overlap[0] | overlap[1] | overlap[2] | overlap[3]) == 0 {
            return;
        }
        // Invalidate only the dirty 1 KiB pages (256 instructions per 1 KiB page)
        for (word_idx, &bits) in overlap.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                let page = word_idx * 64 + b;
                let start = page * 256;
                let end = (start + 256).min(SPU_L1_ENTRIES);
                for i in start..end {
                    self.l1[i] = SpuL1Entry::EMPTY;
                    self.unlowerable[i] = 0;
                }
                self.code_pages[word_idx] &= !(1u64 << b);
            }
        }
    }

    fn flush_arena(&mut self) {
        self.used = 0;
        self.l1.fill(SpuL1Entry::EMPTY);
        self.unlowerable.fill(0);
        self.code_pages = [0; 4];
        self.emit_trampoline_and_dispatcher();
    }

    /// Runs up to `max_steps` SPU instructions using the native x86-64 JIT, falling back to
    /// `SpuInterpreter` seamlessly on MFC channel I/O, `stop`, or unlowered opcodes.
    pub fn run_batch(
        &mut self,
        state: &mut SpuThreadState,
        mem: &MemoryBus,
        max_steps: usize,
        stop_on_audio_pair: bool,
    ) -> Result<(u64, SpuStepOutcome), MemoryError> {
        static STATS_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stats_on = *STATS_ON.get_or_init(|| std::env::var_os("CELLFORGE_SPU_JIT_STATS").is_some());
        static BAIL_PRINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut bail_counts: Option<std::collections::HashMap<u32, u64>> = if stats_on {
            Some(std::collections::HashMap::new())
        } else {
            None
        };
        let mut jit_steps = 0u64;
        let mut interp_steps = 0u64;
        let mut ran = 0u64;
        let mut post_put_steps = 0usize;
        let mut interp = SpuInterpreter;

        while (ran as usize) < max_steps {
            if state.stopped {
                return Ok((ran, SpuStepOutcome::Stop(state.stop_code)));
            }
            if stop_on_audio_pair && state.audio_dma_puts >= 2 {
                // Finish final 4096 post-DMA steps with interpreter/short budget so we stop accurately
                let rem = (4096usize.saturating_sub(post_put_steps)).min(max_steps - ran as usize);
                if rem == 0 {
                    break;
                }
                let executed = self.run_jit_slice(state, rem as u64);
                if executed > 0 {
                    ran += executed;
                    jit_steps += executed;
                    post_put_steps += executed as usize;
                    continue;
                }
                ran += 1;
                interp_steps += 1;
                post_put_steps += 1;
                match interp.step(state, mem)? {
                    SpuStepOutcome::Continue => {
                        if post_put_steps >= 4096 {
                            break;
                        }
                    }
                    other => return Ok((ran, other)),
                }
                continue;
            }

            let budget = (max_steps - ran as usize) as u64;
            let executed = self.run_jit_slice(state, budget);
            if executed > 0 {
                ran += executed;
                jit_steps += executed;
                continue;
            }

            if let Some(map) = bail_counts.as_mut() {
                let insn = state.ls_read_u32(state.pc);
                *map.entry(insn >> 21).or_insert(0) += 1;
            }
            // Single-step unlowered instruction (e.g. wrch/rdch/stop/shufb) in interpreter
            ran += 1;
            interp_steps += 1;
            match interp.step(state, mem)? {
                SpuStepOutcome::Continue => {}
                other => return Ok((ran, other)),
            }
        }
        if let Some(map) = bail_counts {
            if ran > 1_500_000 && !BAIL_PRINTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let mut v: Vec<(u32, u64)> = map.into_iter().collect();
                v.sort_by(|a, b| b.1.cmp(&a.1));
                eprintln!(
                    "[SPU-JIT-STATS] total={ran} jit={jit_steps} ({:.1}%) interp={interp_steps} ({:.1}%)",
                    100.0 * (jit_steps as f64) / (ran as f64),
                    100.0 * (interp_steps as f64) / (ran as f64),
                );
                for (op11, c) in v.iter().take(25) {
                    eprintln!(
                        "  bail op11=0x{op11:03X} (op4=0x{:X} op8=0x{:02X} op9=0x{:03X}): {c:>8}",
                        op11 >> 7, op11 >> 3, op11 >> 2
                    );
                }
            }
        }
        Ok((ran, SpuStepOutcome::Continue))
    }

    #[inline]
    pub fn run_jit_slice(&mut self, state: &mut SpuThreadState, max_steps: u64) -> u64 {
        let Some(enter) = self.enter_fn else {
            return 0;
        };
        if max_steps == 0
            || state.stopped
            || (state.interrupts_enabled && (state.event_stat & state.event_mask) != 0)
        {
            return 0;
        }
        self.sync_dma_coherence(state);

        let pc = state.pc & SPU_LS_MASK & !3;
        let slot = (pc >> 2) as usize;
        let entry = self.l1[slot];
        if entry.entry.is_null() {
            if self.unlowerable[slot] != 0 {
                return 0;
            }
            if !self.compile_block(state, pc) {
                self.unlowerable[slot] = 1;
                return 0;
            }
            if max_steps < u64::from(self.l1[slot].max_steps) {
                return 0;
            }
        } else if max_steps < u64::from(entry.max_steps) {
            return 0;
        }

        // SAFETY: `enter` is valid RWX code emitted by `emit_trampoline_and_dispatcher`,
        // `state` and `l1` are valid for the duration of the call.
        unsafe { enter(state, state.ls.as_mut_ptr(), self.l1.as_ptr(), max_steps) }
    }

    fn emit_trampoline_and_dispatcher(&mut self) {
        let mut e = X64Emitter::new();
        // Windows x64 ABI: rcx=state, rdx=ls_ptr, r8=l1_ptr, r9=max_steps
        // Save callee-saved GPRs: rbx, r12, r13, r14, r15 (5 pushes = 40 bytes; +8 ret = 48 = 16-aligned)
        // Reserve 32 bytes of Windows x64 shadow space so JIT blocks can `call` C helpers directly.
        e.push_r64(RBX);
        e.push_r64(R12);
        e.push_r64(R13);
        e.push_r64(R14);
        e.push_r64(R15);
        e.sub_rsp_imm8(32);

        e.mov_r64_r64(RBX, RCX); // rbx = state
        e.mov_r64_r64(R12, RDX); // r12 = ls_ptr (256 KiB)
        e.mov_r64_r64(R13, R8);  // r13 = l1_ptr (65536 * 16 bytes)
        e.mov_r64_r64(R14, R9);  // r14 = remaining_steps
        e.xor_r32_r32(R15, R15); // r15 = total_ran

        // Dispatcher entry: load state.pc, look up l1[pc >> 2], verify entry != null && r14 >= max_steps
        let dispatcher_off = e.code.len();
        e.load_state_u32(RAX, OFF_PC);
        e.and_r32_imm32(RAX, SPU_LS_MASK & !3);
        // slot_byte_off = (pc >> 2) * 16 = pc << 2
        e.shl_r32_imm8(RAX, 2);
        // rdx = l1[slot].entry ([r13 + rax])
        e.mov_r64_sib_r13_rax_disp(RDX, 0);
        e.test_r64_r64(RDX, RDX);
        let j_null = e.jcc_rel32(CC_E);
        // ecx = l1[slot].max_steps ([r13 + rax + 8])
        e.mov_r32_sib_r13_rax_disp(RCX, 8);
        e.cmp_r64_r64(R14, RCX);
        let j_budget = e.jcc_rel32(CC_B);
        e.jmp_r64(RDX);

        let exit_off = e.code.len();
        e.patch_rel32(j_null, exit_off);
        e.patch_rel32(j_budget, exit_off);

        e.mov_r64_r64(RAX, R15);
        e.add_rsp_imm8(32);
        e.pop_r64(R15);
        e.pop_r64(R14);
        e.pop_r64(R13);
        e.pop_r64(R12);
        e.pop_r64(RBX);
        e.ret();

        let len = e.code.len();
        unsafe {
            ptr::copy_nonoverlapping(e.code.as_ptr(), self.arena, len);
            self.enter_fn = Some(std::mem::transmute::<*const u8, SpuJitEnterFn>(self.arena));
        }
        self.used = (len + 15) & !15;
        self.dispatcher_off = dispatcher_off;
        self.exit_off = exit_off;
    }

    fn compile_block(&mut self, state: &SpuThreadState, start_pc: u32) -> bool {
        if self.used + 64 * 1024 > SPU_JIT_ARENA_SIZE {
            self.flush_arena();
        }
        let mut e = X64Emitter::new();
        let mut pc = start_pc;
        let mut steps: u32 = 0;
        let mut dispatch_jumps: Vec<usize> = Vec::new();
        let mut terminated = false;

        while (steps as usize) < SPU_MAX_BLOCK_INSNS {
            let insn = state.ls_read_u32(pc);
            let next_pc = pc.wrapping_add(4) & SPU_LS_MASK & !3;
            match lower_spu_insn(&mut e, pc, next_pc, insn, steps + 1, &mut dispatch_jumps) {
                LowerOutcome::Continue => {
                    steps += 1;
                    pc = next_pc;
                }
                LowerOutcome::EndBlock => {
                    steps += 1;
                    terminated = true;
                    break;
                }
                LowerOutcome::Unsupported => {
                    break;
                }
            }
        }

        if steps == 0 {
            return false;
        }

        if !terminated {
            e.mov_r32_imm32(RAX, pc);
            e.store_state_u32(OFF_PC, RAX);
            e.sub_r64_imm32(R14, steps);
            e.add_r64_imm32(R15, steps);
            dispatch_jumps.push(e.jmp_rel32_placeholder());
        }

        let block_off = self.used;
        let len = e.code.len();
        if block_off + len > SPU_JIT_ARENA_SIZE {
            self.flush_arena();
            return self.compile_block(state, start_pc);
        }

        // Patch all jumps to the shared native arena dispatcher
        for joff in dispatch_jumps {
            let next_rip = block_off + joff + 4;
            let rel = (self.dispatcher_off as isize - next_rip as isize) as i32;
            e.code[joff..joff + 4].copy_from_slice(&rel.to_le_bytes());
        }

        unsafe {
            let dst = self.arena.add(block_off);
            ptr::copy_nonoverlapping(e.code.as_ptr(), dst, len);
            let slot = (start_pc >> 2) as usize;
            self.l1[slot] = SpuL1Entry {
                entry: dst,
                max_steps: steps,
                _pad: 0,
            };
        }
        self.used = (block_off + len + 15) & !15;

        // Mark all 1 KiB LS pages touched by this block for DMA coherence
        let p0 = (start_pc >> 10) as usize & 0xFF;
        let end_pc = start_pc.wrapping_add(steps * 4).wrapping_sub(1) & SPU_LS_MASK;
        let p1 = (end_pc >> 10) as usize & 0xFF;
        if p0 <= p1 {
            for p in p0..=p1 {
                self.code_pages[p >> 6] |= 1u64 << (p & 63);
            }
        } else {
            for p in p0..=255 {
                self.code_pages[p >> 6] |= 1u64 << (p & 63);
            }
            for p in 0..=p1 {
                self.code_pages[p >> 6] |= 1u64 << (p & 63);
            }
        }
        true
    }
}

enum LowerOutcome {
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
fn sext(val: u32, width: u32) -> i32 {
    let shift = 32 - width;
    ((val << shift) as i32) >> shift
}

#[inline]
fn gpr_off(r: usize) -> i32 {
    OFF_GPR + (r as i32) * 16
}

/// Emits a 16-byte big-endian Local Store load from `[r12 + (RAX & 0x3FFF0)]` into `state.gpr[rt]`.
fn emit_ls_load_qword(e: &mut X64Emitter, rt: usize) {
    e.and_r32_imm32(RAX, SPU_LS_MASK & !0xF);
    let dst_off = gpr_off(rt);
    for w in 0..4i32 {
        e.mov_r32_sib_r12_rax_disp(RCX, w * 4);
        e.bswap_r32(RCX);
        e.store_state_u32(dst_off + w * 4, RCX);
    }
}

/// Emits a 16-byte big-endian Local Store store from `state.gpr[rt]` into `[r12 + (RAX & 0x3FFF0)]`.
fn emit_ls_store_qword(e: &mut X64Emitter, rt: usize) {
    e.and_r32_imm32(RAX, SPU_LS_MASK & !0xF);
    let src_off = gpr_off(rt);
    for w in 0..4i32 {
        e.load_state_u32(RCX, src_off + w * 4);
        e.bswap_r32(RCX);
        e.store_sib_r12_rax_disp_r32(w * 4, RCX);
    }
}

fn emit_end_branch(
    e: &mut X64Emitter,
    steps_done: u32,
    dispatch_jumps: &mut Vec<usize>,
) {
    e.store_state_u32(OFF_PC, RAX);
    e.sub_r64_imm32(R14, steps_done);
    e.add_r64_imm32(R15, steps_done);
    dispatch_jumps.push(e.jmp_rel32_placeholder());
}

fn lower_spu_insn(
    e: &mut X64Emitter,
    pc: u32,
    next_pc: u32,
    insn: u32,
    steps_done: u32,
    dispatch_jumps: &mut Vec<usize>,
) -> LowerOutcome {
    // 1. 4-bit RRR-form opcodes (bits 0..3)
    let op4 = bits(insn, 0, 3);
    match op4 {
        // selb (0x8): rt = (a & !c) | (b & c)
        0x8 => {
            let rt = bits(insn, 4, 10) as usize;
            let rb = bits(insn, 11, 17) as usize;
            let ra = bits(insn, 18, 24) as usize;
            let rc = bits(insn, 25, 31) as usize;
            e.load_v128(0, gpr_off(rc));
            e.load_v128(1, gpr_off(ra));
            e.sse_ps(0x55, 0, 1); // andnps xmm0, xmm1 => (!c) & a
            e.load_v128(1, gpr_off(rb));
            e.load_v128(2, gpr_off(rc));
            e.sse_ps(0x54, 1, 2); // andps xmm1, xmm2 => b & c
            e.sse_ps(0x56, 0, 1); // orps xmm0, xmm1
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // fnms (0xD): rt = c - a * b
        0xD => {
            let rt = bits(insn, 4, 10) as usize;
            let rb = bits(insn, 11, 17) as usize;
            let ra = bits(insn, 18, 24) as usize;
            let rc = bits(insn, 25, 31) as usize;
            e.load_v128(0, gpr_off(rc));
            e.load_v128(1, gpr_off(ra));
            e.load_v128(2, gpr_off(rb));
            e.sse_ps(0x59, 1, 2); // mulps xmm1, xmm2
            e.sse_ps(0x5C, 0, 1); // subps xmm0, xmm1
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // fma (0xE): rt = a * b + c
        0xE => {
            let rt = bits(insn, 4, 10) as usize;
            let rb = bits(insn, 11, 17) as usize;
            let ra = bits(insn, 18, 24) as usize;
            let rc = bits(insn, 25, 31) as usize;
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x59, 0, 1); // mulps
            e.load_v128(1, gpr_off(rc));
            e.sse_ps(0x58, 0, 1); // addps
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // fms (0xF): rt = a * b - c
        0xF => {
            let rt = bits(insn, 4, 10) as usize;
            let rb = bits(insn, 11, 17) as usize;
            let ra = bits(insn, 18, 24) as usize;
            let rc = bits(insn, 25, 31) as usize;
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x59, 0, 1); // mulps
            e.load_v128(1, gpr_off(rc));
            e.sse_ps(0x5C, 0, 1); // subps
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // shufb (0xB): invoke fast C helper directly without leaving the JIT arena
        0xB => {
            let rt = bits(insn, 4, 10) as usize;
            let rb = bits(insn, 11, 17) as usize;
            let ra = bits(insn, 18, 24) as usize;
            let rc = bits(insn, 25, 31) as usize;
            let packed = (rt as u32) | ((ra as u32) << 8) | ((rb as u32) << 16) | ((rc as u32) << 24);
            e.mov_r64_r64(RCX, RBX);
            e.mov_r32_imm32(RDX, packed);
            e.mov_r64_imm64(RAX, helper_shufb as *const () as usize as u64);
            e.call_r64(RAX);
            return LowerOutcome::Continue;
        }
        // mpya (0xC): rt[i] = (a[i] as i16 * b[i] as i16) + c[i]
        0xC => {
            let rt = bits(insn, 4, 10) as usize;
            let rb = bits(insn, 11, 17) as usize;
            let ra = bits(insn, 18, 24) as usize;
            let rc = bits(insn, 25, 31) as usize;
            let packed = (rt as u32) | ((ra as u32) << 8) | ((rb as u32) << 16) | ((rc as u32) << 24);
            e.mov_r64_r64(RCX, RBX);
            e.mov_r32_imm32(RDX, packed);
            e.mov_r64_imm64(RAX, helper_mpya as *const () as usize as u64);
            e.call_r64(RAX);
            return LowerOutcome::Continue;
        }
        _ => {}
    }

    // 1b. 10-bit RI8 float/int conversions: cflts(0x1D8), cfltu(0x1D9), csflt(0x1DA), cuflt(0x1DB)
    let op10 = bits(insn, 0, 9);
    if matches!(op10, 0x1D8 | 0x1D9 | 0x1DA | 0x1DB) {
        let i8_u = bits(insn, 10, 17);
        let ra = bits(insn, 18, 24);
        let rt = bits(insn, 25, 31);
        let packed = rt | (ra << 8) | (i8_u << 16) | ((op10 & 3) << 24);
        e.mov_r64_r64(RCX, RBX);
        e.mov_r32_imm32(RDX, packed);
        e.mov_r64_imm64(RAX, helper_cflt as *const () as usize as u64);
        e.call_r64(RAX);
        return LowerOutcome::Continue;
    }

    // 2. 7-bit forms (`ila` = 0x21, `hbra`/`hbrr` = 0x08/0x09)
    let op7 = bits(insn, 0, 6);
    if op7 == 0x21 {
        let i18 = bits(insn, 7, 24);
        let rt = bits(insn, 25, 31) as usize;
        e.mov_r32_imm32(RAX, i18);
        e.movd_xmm0_eax();
        e.pshufd(0, 0, 0);
        e.store_v128(gpr_off(rt), 0);
        return LowerOutcome::Continue;
    }
    if op7 == 0x08 || op7 == 0x09 {
        return LowerOutcome::Continue;
    }

    // 3. 8-bit RI10-form (bits 0..7)
    let op8 = bits(insn, 0, 7);
    let i10 = sext(bits(insn, 8, 17), 10);
    let ra = bits(insn, 18, 24) as usize;
    let rt = bits(insn, 25, 31) as usize;
    match op8 {
        // ori
        0x04 => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.sse_ps(0x56, 0, 1); // orps
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // sfi: rt = i10 - ra
        0x0C => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm0_eax();
            e.pshufd(0, 0, 0);
            e.load_v128(1, gpr_off(ra));
            e.psubd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // andi
        0x14 => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.sse_ps(0x54, 0, 1); // andps
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // ai: rt = ra + i10
        0x1C => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.paddd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // stqd
        0x24 => {
            e.load_state_u32(RAX, gpr_off(ra));
            let disp = (i10 << 4) as u32;
            if disp != 0 {
                e.add_r32_imm32(RAX, disp);
            }
            emit_ls_store_qword(e, rt);
            return LowerOutcome::Continue;
        }
        // lqd
        0x34 => {
            e.load_state_u32(RAX, gpr_off(ra));
            let disp = (i10 << 4) as u32;
            if disp != 0 {
                e.add_r32_imm32(RAX, disp);
            }
            emit_ls_load_qword(e, rt);
            return LowerOutcome::Continue;
        }
        // xori
        0x44 => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.sse_ps(0x57, 0, 1); // xorps
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // cgti
        0x4C => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.pcmpgtd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // clgti (0x5C): 4x u32 unsigned greater-than immediate via sign-bit flip + pcmpgtd
        0x5C => {
            e.load_v128(0, gpr_off(ra));
            e.mov_r32_imm32(RAX, 0x8000_0000);
            e.movd_xmm_eax(2);
            e.pshufd(2, 2, 0);
            e.xorps(0, 2);
            e.mov_r32_imm32(RAX, (i10 as u32) ^ 0x8000_0000);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.pcmpgtd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // ceqi
        0x7C => {
            e.mov_r32_imm32(RAX, i10 as u32);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.pcmpeqd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // ceqhi (0x7D): 8x u16 equal immediate
        0x7D => {
            let h = (i10 as u16) as u32;
            e.mov_r32_imm32(RAX, (h << 16) | h);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.pcmpeqw(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // ceqbi (0x7E): 16x u8 equal immediate
        0x7E => {
            let b = (i10 as u8) as u32;
            e.mov_r32_imm32(RAX, b * 0x0101_0101);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(ra));
            e.pcmpeqb(0, 1);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // Other RI10 opcodes handled by interpreter
        0x05 | 0x06 | 0x0D | 0x15 | 0x16 | 0x1D | 0x45 | 0x46 | 0x4D | 0x4E | 0x4F
        | 0x5D | 0x5E | 0x5F | 0x74 | 0x75 | 0x7F => {
            return LowerOutcome::Unsupported;
        }
        _ => {}
    }

    // 4. 9-bit RI16-form (bits 0..8)
    let op9 = bits(insn, 0, 8);
    let i16_u = bits(insn, 9, 24);
    let i16_s = sext(i16_u, 16);
    match op9 {
        // brz
        0x040 => {
            let target = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            e.load_state_u32(RCX, gpr_off(rt));
            e.mov_r32_imm32(RAX, next_pc);
            e.mov_r32_imm32(RDX, target);
            e.test_r32_r32(RCX, RCX);
            e.cmov_r32_r32(CC_E, RAX, RDX);
            emit_end_branch(e, steps_done, dispatch_jumps);
            return LowerOutcome::EndBlock;
        }
        // stqa (fallback to interpreter so self-modifying LS[0x0000] interrupt vectors invalidate JIT cache)
        0x041 => {
            return LowerOutcome::Unsupported;
        }
        // brnz
        0x042 => {
            let target = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            e.load_state_u32(RCX, gpr_off(rt));
            e.mov_r32_imm32(RAX, next_pc);
            e.mov_r32_imm32(RDX, target);
            e.test_r32_r32(RCX, RCX);
            e.cmov_r32_r32(CC_NE, RAX, RDX);
            emit_end_branch(e, steps_done, dispatch_jumps);
            return LowerOutcome::EndBlock;
        }
        // brhz / brhnz (test upper 16 bits of word 0 — bits 16..31)
        0x044 | 0x046 => {
            let target = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            e.load_state_u32(RCX, gpr_off(rt));
            e.and_r32_imm32(RCX, 0x0000_FFFF);
            e.mov_r32_imm32(RAX, next_pc);
            e.mov_r32_imm32(RDX, target);
            e.test_r32_r32(RCX, RCX);
            e.cmov_r32_r32(if op9 == 0x044 { CC_E } else { CC_NE }, RAX, RDX);
            emit_end_branch(e, steps_done, dispatch_jumps);
            return LowerOutcome::EndBlock;
        }
        // stqr
        0x047 => {
            let ea = pc.wrapping_add((i16_s << 2) as u32);
            e.mov_r32_imm32(RAX, ea);
            emit_ls_store_qword(e, rt);
            return LowerOutcome::Continue;
        }
        // bra
        0x060 => {
            let target = ((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            e.mov_r32_imm32(RAX, target);
            emit_end_branch(e, steps_done, dispatch_jumps);
            return LowerOutcome::EndBlock;
        }
        // lqa
        0x061 => {
            e.mov_r32_imm32(RAX, (i16_s << 2) as u32);
            emit_ls_load_qword(e, rt);
            return LowerOutcome::Continue;
        }
        // br
        0x064 => {
            let target = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            e.mov_r32_imm32(RAX, target);
            emit_end_branch(e, steps_done, dispatch_jumps);
            return LowerOutcome::EndBlock;
        }
        // brsl
        0x066 => {
            let target = pc.wrapping_add((i16_s << 2) as u32) & SPU_LS_MASK & !3;
            e.mov_r32_imm32(RAX, next_pc);
            e.movd_xmm0_eax(); // sets [next_pc, 0, 0, 0]
            e.store_v128(gpr_off(rt), 0);
            e.mov_r32_imm32(RAX, target);
            emit_end_branch(e, steps_done, dispatch_jumps);
            return LowerOutcome::EndBlock;
        }
        // lqr
        0x067 => {
            let ea = pc.wrapping_add((i16_s << 2) as u32);
            e.mov_r32_imm32(RAX, ea);
            emit_ls_load_qword(e, rt);
            return LowerOutcome::Continue;
        }
        // il
        0x081 => {
            e.mov_r32_imm32(RAX, i16_s as u32);
            e.movd_xmm0_eax();
            e.pshufd(0, 0, 0);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // ilhu
        0x082 => {
            e.mov_r32_imm32(RAX, i16_u << 16);
            e.movd_xmm0_eax();
            e.pshufd(0, 0, 0);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // ilh
        0x083 => {
            e.mov_r32_imm32(RAX, (i16_u << 16) | i16_u);
            e.movd_xmm0_eax();
            e.pshufd(0, 0, 0);
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        // iohl
        0x0C1 => {
            e.mov_r32_imm32(RAX, i16_u);
            e.movd_xmm1_eax();
            e.pshufd(1, 1, 0);
            e.load_v128(0, gpr_off(rt));
            e.sse_ps(0x56, 0, 1); // orps
            e.store_v128(gpr_off(rt), 0);
            return LowerOutcome::Continue;
        }
        _ => {}
    }

    // 5. 11-bit RR-form (bits 0..10)
    let op11 = bits(insn, 0, 10);
    let rb = bits(insn, 11, 17) as usize;
    match op11 {
        // lnop / nop / sync / dsync / hbr
        0x001 | 0x002 | 0x003 | 0x1AC | 0x201 => LowerOutcome::Continue,
        // sf: rt = rb - ra
        0x040 => {
            e.load_v128(0, gpr_off(rb));
            e.load_v128(1, gpr_off(ra));
            e.psubd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // or
        0x041 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x56, 0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // rotmi (0x079): logical shift right word by (-i7) & 0x3F
        0x079 => {
            let i7 = sext(rb as u32, 7);
            let sh = (0i32.wrapping_sub(i7) as u32) & 0x3F;
            if sh >= 32 {
                e.xorps(0, 0);
            } else {
                e.load_v128(0, gpr_off(ra));
                if sh > 0 {
                    e.psrld_imm8(0, sh as u8);
                }
            }
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // rotmai (0x07A): arithmetic shift right word by (-i7) & 0x3F
        0x07A => {
            let i7 = sext(rb as u32, 7);
            let sh = ((0i32.wrapping_sub(i7) as u32) & 0x3F).min(31);
            e.load_v128(0, gpr_off(ra));
            if sh > 0 {
                e.psrad_imm8(0, sh as u8);
            }
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // shli (0x07B): logical shift left word by i7 & 0x3F
        0x07B => {
            let sh = (rb as u32) & 0x3F;
            if sh >= 32 {
                e.xorps(0, 0);
            } else {
                e.load_v128(0, gpr_off(ra));
                if sh > 0 {
                    e.pslld_imm8(0, sh as u8);
                }
            }
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // a: rt = ra + rb
        0x0C0 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.paddd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // and
        0x0C1 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x54, 0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // biz (0x128) / binz (0x129) — fallback to interpreter if E/D interrupt bits are set
        0x128 | 0x129 => {
            if (insn & 0x000C_0000) != 0 {
                return LowerOutcome::Unsupported;
            }
            e.load_state_u32(RDX, gpr_off(ra));
            e.and_r32_imm32(RDX, SPU_LS_MASK & !3);
            e.load_state_u32(RCX, gpr_off(rt));
            e.mov_r32_imm32(RAX, next_pc);
            e.test_r32_r32(RCX, RCX);
            e.cmov_r32_r32(if op11 == 0x128 { CC_E } else { CC_NE }, RAX, RDX);
            emit_end_branch(e, steps_done, dispatch_jumps);
            LowerOutcome::EndBlock
        }
        // stqx
        0x144 => {
            e.load_state_u32(RAX, gpr_off(ra));
            e.load_state_u32(RCX, gpr_off(rb));
            e.add_r32_r32(RAX, RCX);
            emit_ls_store_qword(e, rt);
            LowerOutcome::Continue
        }
        // bi (fallback to interpreter if E/D interrupt-enable/disable bits are set)
        0x1A8 => {
            if (insn & 0x000C_0000) != 0 {
                return LowerOutcome::Unsupported;
            }
            e.load_state_u32(RAX, gpr_off(ra));
            e.and_r32_imm32(RAX, SPU_LS_MASK & !3);
            emit_end_branch(e, steps_done, dispatch_jumps);
            LowerOutcome::EndBlock
        }
        // bisl (fallback to interpreter if E/D interrupt-enable/disable bits are set)
        0x1A9 => {
            if (insn & 0x000C_0000) != 0 {
                return LowerOutcome::Unsupported;
            }
            e.load_state_u32(RAX, gpr_off(ra));
            e.and_r32_imm32(RAX, SPU_LS_MASK & !3);
            e.mov_r32_imm32(RCX, next_pc);
            e.movd_xmm0_ecx();
            e.store_v128(gpr_off(rt), 0);
            emit_end_branch(e, steps_done, dispatch_jumps);
            LowerOutcome::EndBlock
        }
        // lqx
        0x1C4 => {
            e.load_state_u32(RAX, gpr_off(ra));
            e.load_state_u32(RCX, gpr_off(rb));
            e.add_r32_r32(RAX, RCX);
            emit_ls_load_qword(e, rt);
            LowerOutcome::Continue
        }
        // cbx/chx/cwx/cdx (0x1D4..=0x1D7): generate insertion control mask from (ra[0] + rb[0])
        0x1D4..=0x1D7 => {
            let elem_sz = 1u32 << (op11 - 0x1D4);
            let packed = (rt as u32) | ((ra as u32) << 8) | ((rb as u32) << 16) | (elem_sz << 24);
            e.mov_r64_r64(RCX, RBX);
            e.mov_r32_imm32(RDX, packed);
            e.mov_r64_imm64(RAX, helper_ctrl_x as *const () as usize as u64);
            e.call_r64(RAX);
            LowerOutcome::Continue
        }
        // rotqby (0x1DC), rotqmby (0x1DD), shlqby (0x1DF)
        0x1DC | 0x1DD | 0x1DF => {
            let kind = match op11 {
                0x1DC => 0u32,
                0x1DD => 1u32,
                _ => 2u32,
            };
            let packed = (rt as u32) | ((ra as u32) << 8) | ((rb as u32) << 16) | (kind << 24);
            e.mov_r64_r64(RCX, RBX);
            e.mov_r32_imm32(RDX, packed);
            e.mov_r64_imm64(RAX, helper_qby_reg as *const () as usize as u64);
            e.call_r64(RAX);
            LowerOutcome::Continue
        }
        // cbd/chd/cwd/cdd (0x1F4..=0x1F7): generate insertion control mask from (ra[0] + i7_u)
        0x1F4..=0x1F7 => {
            let elem_sz = 1u32 << (op11 - 0x1F4);
            let packed = (rt as u32) | ((ra as u32) << 8) | ((rb as u32) << 16) | (elem_sz << 24);
            e.mov_r64_r64(RCX, RBX);
            e.mov_r32_imm32(RDX, packed);
            e.mov_r64_imm64(RAX, helper_ctrl_d as *const () as usize as u64);
            e.call_r64(RAX);
            LowerOutcome::Continue
        }
        // rotqbyi (0x1FC)
        0x1FC => {
            let sh = (rb as u32) & 0xF;
            if sh % 4 == 0 {
                let s = (sh / 4) as u8;
                let imm = (s & 3)
                    | (((s + 1) & 3) << 2)
                    | (((s + 2) & 3) << 4)
                    | (((s + 3) & 3) << 6);
                e.load_v128(0, gpr_off(ra));
                if imm != 0xE4 {
                    e.pshufd(0, 0, imm);
                }
                e.store_v128(gpr_off(rt), 0);
            } else {
                let packed = (rt as u32) | ((ra as u32) << 8) | (sh << 16) | (0u32 << 24);
                e.mov_r64_r64(RCX, RBX);
                e.mov_r32_imm32(RDX, packed);
                e.mov_r64_imm64(RAX, helper_qby_imm as *const () as usize as u64);
                e.call_r64(RAX);
            }
            LowerOutcome::Continue
        }
        // shlqbyi (0x1FF)
        0x1FF => {
            let sh = (rb as u32) & 0x1F;
            if sh % 4 == 0 {
                if sh >= 16 {
                    e.xorps(0, 0);
                } else {
                    e.load_v128(0, gpr_off(ra));
                    if sh > 0 {
                        e.psrldq_imm8(0, sh as u8);
                    }
                }
                e.store_v128(gpr_off(rt), 0);
            } else {
                let packed = (rt as u32) | ((ra as u32) << 8) | (sh << 16) | (2u32 << 24);
                e.mov_r64_r64(RCX, RBX);
                e.mov_r32_imm32(RDX, packed);
                e.mov_r64_imm64(RAX, helper_qby_imm as *const () as usize as u64);
                e.call_r64(RAX);
            }
            LowerOutcome::Continue
        }
        // rotqmbyi (0x1FD)
        0x1FD => {
            let sh = (0i32.wrapping_sub(sext(rb as u32, 7)) as u32) & 0x1F;
            if sh % 4 == 0 {
                if sh >= 16 {
                    e.xorps(0, 0);
                } else {
                    e.load_v128(0, gpr_off(ra));
                    if sh > 0 {
                        e.pslldq_imm8(0, sh as u8);
                    }
                }
                e.store_v128(gpr_off(rt), 0);
            } else {
                let packed = (rt as u32) | ((ra as u32) << 8) | (sh << 16) | (1u32 << 24);
                e.mov_r64_r64(RCX, RBX);
                e.mov_r32_imm32(RDX, packed);
                e.mov_r64_imm64(RAX, helper_qby_imm as *const () as usize as u64);
                e.call_r64(RAX);
            }
            LowerOutcome::Continue
        }
        // xshw (0x2AE): sign-extend low 16 bits of each 32-bit word
        0x2AE => {
            e.load_v128(0, gpr_off(ra));
            e.pslld_imm8(0, 16);
            e.psrad_imm8(0, 16);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // xsbh (0x2B6): sign-extend low byte of each 16-bit halfword
        0x2B6 => {
            e.load_v128(0, gpr_off(ra));
            e.psllw_imm8(0, 8);
            e.psraw_imm8(0, 8);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // clgt (0x2C0): 4x u32 unsigned greater-than compare via sign-bit flip + pcmpgtd
        0x2C0 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.mov_r32_imm32(RAX, 0x8000_0000);
            e.movd_xmm_eax(2);
            e.pshufd(2, 2, 0);
            e.xorps(0, 2);
            e.xorps(1, 2);
            e.pcmpgtd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // fcgt (0x2C2) & fceq (0x3C2): exact Cell SPU extended-range single-precision compare in SSE2
        // (no NaN/Inf, 0x7FFF_FFFF is max finite, denormals flushed to +0).
        0x2C2 | 0x3C2 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            // xmm2 = [0x7FFF_FFFF; 4], xmm3 = [0x007F_FFFF; 4]
            e.mov_r32_imm32(RAX, 0x7FFF_FFFF);
            e.movd_xmm_eax(2);
            e.pshufd(2, 2, 0);
            e.mov_r32_imm32(RAX, 0x007F_FFFF);
            e.movd_xmm_eax(3);
            e.pshufd(3, 3, 0);
            for dst in [0u8, 1u8] {
                // xmm4 = abs(dst); xmm5 = (xmm4 > 0x007FFFFF); xmm4 &= xmm5
                e.movdqa(4, dst);
                e.sse_ps(0x54, 4, 2); // andps xmm4, xmm2
                e.movdqa(5, 4);
                e.pcmpgtd(5, 3);
                e.sse_ps(0x54, 4, 5); // andps xmm4, xmm5
                // dst = sign mask (dst >> 31 arithmetic)
                e.psrad_imm8(dst, 31);
                // xmm4 = (xmm4 ^ dst) - dst  => -abs if negative else +abs
                e.sse_ps(0x57, 4, dst); // xorps xmm4, dst
                e.psubd(4, dst);
                e.movdqa(dst, 4);
            }
            if op11 == 0x2C2 {
                e.pcmpgtd(0, 1);
            } else {
                e.pcmpeqd(0, 1);
            }
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // cgt
        0x240 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.pcmpgtd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // xor
        0x241 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x57, 0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // andc: rt = ra & !rb
        0x2C1 => {
            e.load_v128(0, gpr_off(rb));
            e.load_v128(1, gpr_off(ra));
            e.sse_ps(0x55, 0, 1); // andnps xmm0, xmm1 => (!rb) & ra
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // fa
        0x2C4 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x58, 0, 1); // addps
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // fs
        0x2C5 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x5C, 0, 1); // subps
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // fm
        0x2C6 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.sse_ps(0x59, 0, 1); // mulps
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        // ceq
        0x3C0 => {
            e.load_v128(0, gpr_off(ra));
            e.load_v128(1, gpr_off(rb));
            e.pcmpeqd(0, 1);
            e.store_v128(gpr_off(rt), 0);
            LowerOutcome::Continue
        }
        _ => LowerOutcome::Unsupported,
    }
}

// --- Minimal self-contained x86-64 + SSE2 machine code emitter ---

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const R8: u8 = 8;
const R9: u8 = 9;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

const CC_B: u8 = 0x2;
const CC_E: u8 = 0x4;
const CC_NE: u8 = 0x5;

struct X64Emitter {
    code: Vec<u8>,
}

impl X64Emitter {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(1024),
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
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let val = 0x40
            | if w { 8 } else { 0 }
            | if (r & 8) != 0 { 4 } else { 0 }
            | if (x & 8) != 0 { 2 } else { 0 }
            | if (b & 8) != 0 { 1 } else { 0 };
        if val != 0x40 {
            self.emit(val);
        }
    }

    #[inline]
    fn modrm(&mut self, m: u8, reg: u8, rm: u8) {
        self.emit((m << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    fn push_r64(&mut self, r: u8) {
        self.rex(false, 0, 0, r);
        self.emit(0x50 | (r & 7));
    }

    fn pop_r64(&mut self, r: u8) {
        self.rex(false, 0, 0, r);
        self.emit(0x58 | (r & 7));
    }

    fn ret(&mut self) {
        self.emit(0xC3);
    }

    fn sub_rsp_imm8(&mut self, imm: u8) {
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, imm]);
    }

    fn add_rsp_imm8(&mut self, imm: u8) {
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, imm]);
    }

    fn mov_r64_imm64(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, 0, dst);
        self.emit(0xB8 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    fn call_r64(&mut self, target: u8) {
        self.rex(false, 0, 0, target);
        self.emit(0xFF);
        self.modrm(3, 2, target);
    }

    #[allow(dead_code)]
    fn cmpps(&mut self, dst: u8, src: u8, pred: u8) {
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm(3, dst, src);
        self.emit(pred);
    }

    fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x89);
        self.modrm(3, src, dst);
    }

    fn mov_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0xB8 | (dst & 7));
        self.emit_u32(imm);
    }

    fn xor_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x31);
        self.modrm(3, src, dst);
    }

    fn add_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x01);
        self.modrm(3, src, dst);
    }

    fn add_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 0, dst);
        self.emit_u32(imm);
    }

    fn and_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 4, dst);
        self.emit_u32(imm);
    }

    fn shl_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 4, dst);
        self.emit(imm);
    }

    fn add_r64_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(true, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 0, dst);
        self.emit_u32(imm);
    }

    fn sub_r64_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(true, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 5, dst);
        self.emit_u32(imm);
    }

    fn test_r32_r32(&mut self, a: u8, b: u8) {
        self.rex(false, b, 0, a);
        self.emit(0x85);
        self.modrm(3, b, a);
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

    fn cmov_r32_r32(&mut self, cc: u8, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x40 | cc);
        self.modrm(3, dst, src);
    }

    fn bswap_r32(&mut self, dst: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0x0F);
        self.emit(0xC8 | (dst & 7));
    }

    fn jmp_r64(&mut self, target: u8) {
        self.rex(false, 0, 0, target);
        self.emit(0xFF);
        self.modrm(3, 4, target);
    }

    fn jmp_rel32_placeholder(&mut self) -> usize {
        self.emit(0xE9);
        let pos = self.code.len();
        self.emit_u32(0);
        pos
    }

    fn jcc_rel32(&mut self, cc: u8) -> usize {
        self.emit(0x0F);
        self.emit(0x80 | cc);
        let pos = self.code.len();
        self.emit_u32(0);
        pos
    }

    fn patch_rel32(&mut self, off: usize, target: usize) {
        let rel = (target as isize - (off as isize + 4)) as i32;
        self.code[off..off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    /// `mov dst32, [rbx + disp32]`
    fn load_state_u32(&mut self, dst: u8, disp: i32) {
        self.rex(false, dst, 0, RBX);
        self.emit(0x8B);
        self.modrm(2, dst, RBX);
        self.emit_u32(disp as u32);
    }

    /// `mov [rbx + disp32], src32`
    fn store_state_u32(&mut self, disp: i32, src: u8) {
        self.rex(false, src, 0, RBX);
        self.emit(0x89);
        self.modrm(2, src, RBX);
        self.emit_u32(disp as u32);
    }

    /// `mov dst64, [r13 + rax + disp8]`
    fn mov_r64_sib_r13_rax_disp(&mut self, dst: u8, disp: i8) {
        self.rex(true, dst, RAX, R13);
        self.emit(0x8B);
        self.modrm(1, dst, 4); // SIB + disp8
        self.emit((0 << 6) | ((RAX & 7) << 3) | (R13 & 7));
        self.emit(disp as u8);
    }

    /// `mov dst32, [r13 + rax + disp8]`
    fn mov_r32_sib_r13_rax_disp(&mut self, dst: u8, disp: i8) {
        self.rex(false, dst, RAX, R13);
        self.emit(0x8B);
        self.modrm(1, dst, 4);
        self.emit((0 << 6) | ((RAX & 7) << 3) | (R13 & 7));
        self.emit(disp as u8);
    }

    /// `mov dst32, [r12 + rax + disp8]`
    fn mov_r32_sib_r12_rax_disp(&mut self, dst: u8, disp: i32) {
        self.rex(false, dst, RAX, R12);
        self.emit(0x8B);
        self.modrm(1, dst, 4);
        self.emit((0 << 6) | ((RAX & 7) << 3) | (R12 & 7));
        self.emit(disp as u8);
    }

    /// `mov [r12 + rax + disp8], src32`
    fn store_sib_r12_rax_disp_r32(&mut self, disp: i32, src: u8) {
        self.rex(false, src, RAX, R12);
        self.emit(0x89);
        self.modrm(1, src, 4);
        self.emit((0 << 6) | ((RAX & 7) << 3) | (R12 & 7));
        self.emit(disp as u8);
    }

    /// `movups xmm, [rbx + disp32]`
    fn load_v128(&mut self, xmm: u8, disp: i32) {
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// `movups [rbx + disp32], xmm`
    fn store_v128(&mut self, disp: i32, xmm: u8) {
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm(2, xmm, RBX);
        self.emit_u32(disp as u32);
    }

    /// `movd xmm0, eax`
    fn movd_xmm0_eax(&mut self) {
        self.code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]);
    }

    /// `movd xmm0, ecx`
    fn movd_xmm0_ecx(&mut self) {
        self.code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC1]);
    }

    /// `movd xmm, eax` (xmm in 0..7)
    fn movd_xmm_eax(&mut self, xmm: u8) {
        self.code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0 | ((xmm & 7) << 3)]);
    }

    /// `movdqa dst, src` (dst, src in 0..7)
    fn movdqa(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x6F);
        self.modrm(3, dst, src);
    }

    /// `movd xmm1, eax`
    fn movd_xmm1_eax(&mut self) {
        self.code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC8]);
    }

    /// `xorps dst, src`
    fn xorps(&mut self, dst: u8, src: u8) {
        self.sse_ps(0x57, dst, src);
    }

    /// 0F <op_byte> modrm(3, dst, src)
    fn sse_ps(&mut self, op_byte: u8, dst: u8, src: u8) {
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

    /// `paddd dst, src`
    fn paddd(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xFE);
        self.modrm(3, dst, src);
    }

    /// `psubd dst, src`
    fn psubd(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xFA);
        self.modrm(3, dst, src);
    }

    /// `pcmpeqb dst, src`
    fn pcmpeqb(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x74);
        self.modrm(3, dst, src);
    }

    /// `pcmpeqw dst, src`
    fn pcmpeqw(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x75);
        self.modrm(3, dst, src);
    }

    /// `pcmpeqd dst, src`
    fn pcmpeqd(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x76);
        self.modrm(3, dst, src);
    }

    /// `psllw xmm, imm8`
    fn psllw_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x71);
        self.modrm(3, 6, xmm);
        self.emit(imm8);
    }

    /// `psraw xmm, imm8`
    fn psraw_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x71);
        self.modrm(3, 4, xmm);
        self.emit(imm8);
    }

    /// `pcmpgtd dst, src`
    fn pcmpgtd(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x66);
        self.modrm(3, dst, src);
    }

    /// `pslld xmm, imm8`
    fn pslld_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm(3, 6, xmm);
        self.emit(imm8);
    }

    /// `psrld xmm, imm8`
    fn psrld_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm(3, 2, xmm);
        self.emit(imm8);
    }

    /// `psrad xmm, imm8`
    fn psrad_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm(3, 4, xmm);
        self.emit(imm8);
    }

    /// `pslldq xmm, imm8`
    fn pslldq_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x73);
        self.modrm(3, 7, xmm);
        self.emit(imm8);
    }

    /// `psrldq xmm, imm8`
    fn psrldq_imm8(&mut self, xmm: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x73);
        self.modrm(3, 3, xmm);
        self.emit(imm8);
    }
}

// --- Fast in-arena C helpers for byte-granularity SPU SIMD ops ---

#[inline(always)]
fn gpr_to_be_bytes(v: [u32; 4]) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&v[0].to_be_bytes());
    b[4..8].copy_from_slice(&v[1].to_be_bytes());
    b[8..12].copy_from_slice(&v[2].to_be_bytes());
    b[12..16].copy_from_slice(&v[3].to_be_bytes());
    b
}

#[inline(always)]
fn be_bytes_to_gpr(b: [u8; 16]) -> [u32; 4] {
    [
        u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_be_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_be_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_be_bytes([b[12], b[13], b[14], b[15]]),
    ]
}

unsafe extern "C" fn helper_shufb(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let rb = ((packed >> 16) & 0x7F) as usize;
    let rc = ((packed >> 24) & 0x7F) as usize;
    let ab_hi = gpr_to_be_bytes(s.gpr[ra]);
    let ab_lo = gpr_to_be_bytes(s.gpr[rb]);
    let sel = gpr_to_be_bytes(s.gpr[rc]);
    let mut out = [0u8; 16];
    for i in 0..16 {
        let ctl = sel[i];
        out[i] = if (ctl & 0x80) == 0 {
            let idx = (ctl & 0x1F) as usize;
            if idx < 16 { ab_hi[idx] } else { ab_lo[idx - 16] }
        } else if (ctl & 0xE0) == 0x80 {
            0x00
        } else if (ctl & 0xE0) == 0xC0 {
            0xFF
        } else {
            0x80
        };
    }
    s.gpr[rt] = be_bytes_to_gpr(out);
}

unsafe extern "C" fn helper_mpya(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let rb = ((packed >> 16) & 0x7F) as usize;
    let rc = ((packed >> 24) & 0x7F) as usize;
    let a = s.gpr[ra];
    let b = s.gpr[rb];
    let c = s.gpr[rc];
    s.gpr[rt] = [
        ((a[0] as i16 as i32).wrapping_mul(b[0] as i16 as i32)).wrapping_add(c[0] as i32) as u32,
        ((a[1] as i16 as i32).wrapping_mul(b[1] as i16 as i32)).wrapping_add(c[1] as i32) as u32,
        ((a[2] as i16 as i32).wrapping_mul(b[2] as i16 as i32)).wrapping_add(c[2] as i32) as u32,
        ((a[3] as i16 as i32).wrapping_mul(b[3] as i16 as i32)).wrapping_add(c[3] as i32) as u32,
    ];
}

#[inline(always)]
fn apply_qby(a: [u32; 4], kind: u32, sh: usize) -> [u32; 4] {
    let b = gpr_to_be_bytes(a);
    let mut out = [0u8; 16];
    match kind {
        0 => {
            let s = sh & 15;
            for i in 0..16 {
                out[i] = b[(i + s) & 15];
            }
        }
        1 => {
            if sh < 16 {
                out[sh..16].copy_from_slice(&b[..(16 - sh)]);
            }
        }
        _ => {
            if sh < 16 {
                out[..(16 - sh)].copy_from_slice(&b[sh..16]);
            }
        }
    }
    be_bytes_to_gpr(out)
}

unsafe extern "C" fn helper_qby_reg(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let rb = ((packed >> 16) & 0x7F) as usize;
    let kind = packed >> 24;
    let b0 = s.gpr[rb][0];
    let sh = match kind {
        0 => (b0 & 0xF) as usize,
        1 => (0u32.wrapping_sub(b0) & 0x1F) as usize,
        _ => (b0 & 0x1F) as usize,
    };
    s.gpr[rt] = apply_qby(s.gpr[ra], kind, sh);
}

unsafe extern "C" fn helper_qby_imm(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let sh = ((packed >> 16) & 0x1F) as usize;
    let kind = packed >> 24;
    s.gpr[rt] = apply_qby(s.gpr[ra], kind, sh);
}

#[inline(always)]
fn gen_ctrl(addr: usize, elem_size: usize) -> [u32; 4] {
    let mut out = [
        0x10u8, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D,
        0x1E, 0x1F,
    ];
    let pos = (addr & 15) & !(elem_size - 1);
    let src_start = 4 - elem_size.min(4);
    for i in 0..elem_size {
        if pos + i < 16 {
            out[pos + i] = (src_start + i) as u8;
        }
    }
    be_bytes_to_gpr(out)
}

unsafe extern "C" fn helper_ctrl_x(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let rb = ((packed >> 16) & 0x7F) as usize;
    let elem_sz = (packed >> 24) as usize;
    let addr = s.gpr[ra][0].wrapping_add(s.gpr[rb][0]) as usize;
    s.gpr[rt] = gen_ctrl(addr, elem_sz);
}

unsafe extern "C" fn helper_ctrl_d(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let i7_u = (packed >> 16) & 0x7F;
    let elem_sz = (packed >> 24) as usize;
    let addr = s.gpr[ra][0].wrapping_add(i7_u) as usize;
    s.gpr[rt] = gen_ctrl(addr, elem_sz);
}

unsafe extern "C" fn helper_cflt(state: *mut SpuThreadState, packed: u32) {
    let s = &mut *state;
    let rt = (packed & 0x7F) as usize;
    let ra = ((packed >> 8) & 0x7F) as usize;
    let i8_u = ((packed >> 16) & 0xFF) as i32;
    let op = packed >> 24;
    let a = s.gpr[ra];
    let scale = 2.0f64.powi(match op {
        0 | 1 => 173 - i8_u,
        _ => i8_u - 155,
    });
    s.gpr[rt] = std::array::from_fn(|i| match op {
        0 => {
            let f = f32::from_bits(a[i]);
            if f.is_nan() {
                0
            } else {
                let v = f64::from(f) * scale;
                if v >= f64::from(i32::MAX) {
                    i32::MAX as u32
                } else if v <= f64::from(i32::MIN) {
                    i32::MIN as u32
                } else {
                    (v as i32) as u32
                }
            }
        }
        1 => {
            let f = f32::from_bits(a[i]);
            if f.is_nan() || f <= 0.0 {
                0
            } else {
                let v = f64::from(f) * scale;
                if v >= f64::from(u32::MAX) {
                    u32::MAX
                } else {
                    v as u32
                }
            }
        }
        2 => ((((a[i] as i32) as f64) * scale) as f32).to_bits(),
        _ => (((a[i] as f64) * scale) as f32).to_bits(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm;

    fn run_spu_diff(insns: &[u32], init: impl Fn(&mut SpuThreadState), max_steps: usize) {
        let mem = MemoryBus::new().unwrap();
        let mut st_i = SpuThreadState::new(0);
        let mut st_j = SpuThreadState::new(0);
        for (idx, &w) in insns.iter().enumerate() {
            st_i.ls_write_u32((idx as u32) * 4, w);
            st_j.ls_write_u32((idx as u32) * 4, w);
        }
        init(&mut st_i);
        init(&mut st_j);

        let mut interp = SpuInterpreter;
        let (ran_i, out_i) = interp.run_batch(&mut st_i, &mem, max_steps, false).unwrap();
        let mut jit = SpuJit::new();
        let (ran_j, out_j) = jit.run_batch(&mut st_j, &mem, max_steps, false).unwrap();

        assert_eq!(ran_j, ran_i, "step count mismatch");
        assert_eq!(out_j, out_i, "outcome mismatch");
        assert_eq!(st_j.pc, st_i.pc, "PC mismatch");
        assert_eq!(st_j.gpr, st_i.gpr, "GPR mismatch");
        assert_eq!(&st_j.ls[0x1000..0x1100], &st_i.ls[0x1000..0x1100], "LS mismatch");
    }

    #[test]
    fn test_spu_jit_matches_interpreter_simd_alu_mem_and_branches() {
        let rrr = |op4: u32, rt: u32, rb: u32, ra: u32, rc: u32| {
            (op4 << 28) | ((rt & 127) << 21) | ((rb & 127) << 14) | ((ra & 127) << 7) | (rc & 127)
        };
        let ri10 = |op8: u32, i10: i32, ra: u32, rt: u32| {
            (op8 << 24) | (((i10 as u32) & 0x3FF) << 14) | ((ra & 127) << 7) | (rt & 127)
        };
        let prog = [
            // ila r1, 0x1000
            asm::ila(0x1000, 1),
            // stqd r2, 0(r1) ; lqd r3, 0(r1)
            ri10(0x24, 0, 1, 2),
            ri10(0x34, 0, 1, 3),
            // fa r4, r3, r5 ; fs r6, r3, r5 ; fm r7, r3, r5
            asm::rr(0x2C4, 5, 3, 4),
            asm::rr(0x2C5, 5, 3, 6),
            asm::rr(0x2C6, 5, 3, 7),
            // fma r8, r3, r5, r9 ; fms r10, r3, r5, r9 ; fnms r11, r3, r5, r9
            rrr(0xE, 8, 5, 3, 9),
            rrr(0xF, 10, 5, 3, 9),
            rrr(0xD, 11, 5, 3, 9),
            // selb r12, r13, r14, r15
            rrr(0x8, 12, 14, 13, 15),
            // ai r16, r13, -7 ; sfi r17, r13, 100 ; a r18, r13, r14 ; sf r19, r13, r14
            ri10(0x1C, -7, 13, 16),
            ri10(0x0C, 100, 13, 17),
            asm::rr(0x0C0, 14, 13, 18),
            asm::rr(0x040, 14, 13, 19),
            // and/or/xor/andc/ceq/cgt
            asm::rr(0x0C1, 14, 13, 20),
            asm::rr(0x041, 14, 13, 21),
            asm::rr(0x241, 14, 13, 22),
            asm::rr(0x2C1, 14, 13, 23),
            asm::rr(0x3C0, 14, 13, 24),
            asm::rr(0x240, 14, 13, 25),
            // rotqbyi r26, r13, 4 ; shlqbyi r27, r13, 8 ; rotqmbyi r28, r13, -4 (i7=124)
            asm::rr(0x1FC, 4, 13, 26),
            asm::rr(0x1FF, 8, 13, 27),
            asm::rr(0x1FD, 124, 13, 28),
            // shli r29, r13, 3 ; rotmi r30, r13, -2 (i7=126) ; rotmai r31, r13, -2 (i7=126)
            asm::rr(0x07B, 3, 13, 29),
            asm::rr(0x079, 126, 13, 30),
            asm::rr(0x07A, 126, 13, 31),
            // shufb r32, r13, r14, r15 ; mpya r33, r13, r14, r15
            rrr(0xB, 32, 14, 13, 15),
            rrr(0xC, 33, 14, 13, 15),
            // xshw r34, r13 ; fcgt r35, r3, r5 ; fceq r36, r3, r3
            asm::rr(0x2AE, 0, 13, 34),
            asm::rr(0x2C2, 5, 3, 35),
            asm::rr(0x3C2, 3, 3, 36),
            // cwd r37, 4(r13) ; chd r38, 2(r13) ; cwx r39, r13, r14
            asm::rr(0x1F6, 4, 13, 37),
            asm::rr(0x1F5, 2, 13, 38),
            asm::rr(0x1D6, 14, 13, 39),
            // rotqby r41, r13, r14 ; rotqbyi r42, r13, 3 (non-aligned)
            asm::rr(0x1DC, 14, 13, 41),
            asm::rr(0x1FC, 3, 13, 42),
            // cflts r43, r3, 173 ; csflt r44, r14, 155
            (0x1D8 << 22) | (173 << 14) | (3 << 7) | 43,
            (0x1DA << 22) | (155 << 14) | (14 << 7) | 44,
            // Simple loop: il r40, 5 ; ai r40, r40, -1 ; brnz r40, -4
            asm::ri16(0x081, 5, 40),
            ri10(0x1C, -1, 40, 40),
            asm::ri16(0x042, (-1i16) as u16 as u32, 40),
            asm::stop(0x123),
        ];
        run_spu_diff(
            &prog,
            |s| {
                s.gpr[2] = [1.5f32.to_bits(), (-2.0f32).to_bits(), 3.25f32.to_bits(), 0.5f32.to_bits()];
                s.gpr[5] = [2.0f32.to_bits(), 3.0f32.to_bits(), (-1.0f32).to_bits(), 4.0f32.to_bits()];
                s.gpr[9] = [0.25f32.to_bits(), 1.0f32.to_bits(), 2.5f32.to_bits(), (-0.5f32).to_bits()];
                s.gpr[13] = [0x8000_0010, 42, 0xFFFF_FFF0, 7];
                s.gpr[14] = [10, 42, 5, 100];
                s.gpr[15] = [0xFFFF_0000, 0x0F0F_0F0F, 0xFFFF_FFFF, 0x0000_0000];
            },
            200,
        );
    }
}
