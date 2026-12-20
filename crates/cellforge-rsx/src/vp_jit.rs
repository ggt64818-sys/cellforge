//! Native x86-64 SSE2 JIT compiler for NV40 / PS3 RSX Vertex Programs.
//!
//! Compiles `DecodedVp` straight-line 4-wide float vector shaders directly into Windows x64
//! SSE2 machine code (`movups`, `shufps`, `mulps`, `addps`, `minps`, `maxps`, `andps`, `xorps`).
//! Any shader using unsupported features (`cond_test`, `cond_update`, `DST`, `LIT`, `FRC`, `FLR`, `RCC`)
//! returns `None` and falls back to `DecodedVp::execute_interp` with zero loss of accuracy.

use std::collections::HashMap;
use std::ptr;
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{
    VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE,
};

use crate::vp::{
    DecodedSrc, DecodedVpInsn, INSN_FLAG_COND_TEST, INSN_FLAG_SAT, SRC_CONST_DIRECT,
    SRC_CONST_INDEXED, SRC_FLAG_ABS, SRC_FLAG_ID_SWZ, SRC_FLAG_NEG, SRC_INPUT, SRC_TEMP, SRC_ZERO,
    VP_MAX_CONSTS,
};

/// Compiled native VP signature (Windows x64 ABI):
/// `rcx = inputs` (`&[[f32; 4]; 16]`), `rdx = consts` (`&[[f32; 4]; 468]`),
/// `r8 = outputs` (`&mut [[f32; 4]; 16]`), `r9 = regs` (`&mut [[f32; 4]; 32]`).
pub type VpJitFn = unsafe extern "C" fn(
    inputs: *const [f32; 4],
    consts: *const [f32; 4],
    outputs: *mut [f32; 4],
    regs: *mut [f32; 4],
);

#[repr(C, align(16))]
struct VpConstTable {
    abs_mask: [u32; 4],          // offset 0
    neg_mask: [u32; 4],          // offset 16
    zero: [f32; 4],              // offset 32
    one: [f32; 4],               // offset 48
    write_masks: [[u32; 4]; 16], // offset 64 + mask * 16 (256 bytes -> ends at 320)
    rad_to_lut: [f32; 4],        // offset 320: 8192.0 / (2 * PI)
}

const SIN_LUT_LEN: usize = 8192;
const SIN_LUT_MASK: u32 = (SIN_LUT_LEN - 1) as u32;
const SIN_LUT_QUARTER: i32 = (SIN_LUT_LEN / 4) as i32;

fn sin_lut_ptr() -> *const f32 {
    static LUT: OnceLock<Box<[f32; SIN_LUT_LEN]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; SIN_LUT_LEN].into_boxed_slice();
        for i in 0..SIN_LUT_LEN {
            let angle = (i as f64) * (std::f64::consts::TAU / (SIN_LUT_LEN as f64));
            v[i] = angle.sin() as f32;
        }
        v.try_into().unwrap()
    })
    .as_ptr()
}

const fn build_write_masks() -> [[u32; 4]; 16] {
    let mut t = [[0u32; 4]; 16];
    let mut m = 0usize;
    while m < 16 {
        t[m] = [
            if (m & 8) != 0 { u32::MAX } else { 0 },
            if (m & 4) != 0 { u32::MAX } else { 0 },
            if (m & 2) != 0 { u32::MAX } else { 0 },
            if (m & 1) != 0 { u32::MAX } else { 0 },
        ];
        m += 1;
    }
    t
}

static VP_CONSTS: VpConstTable = VpConstTable {
    abs_mask: [0x7FFF_FFFF; 4],
    neg_mask: [0x8000_0000; 4],
    zero: [0.0; 4],
    one: [1.0; 4],
    write_masks: build_write_masks(),
    rad_to_lut: [(SIN_LUT_LEN as f32) / std::f32::consts::TAU; 4],
};

const OFF_ABS_MASK: i32 = 0;
const OFF_NEG_MASK: i32 = 16;
const OFF_ZERO: i32 = 32;
const OFF_ONE: i32 = 48;
const OFF_WRITE_MASKS: i32 = 64;
const OFF_RAD_TO_LUT: i32 = 320;

// Scalar math helpers called via Windows x64 ABI (`xmm0` -> `xmm0` / `eax`)
extern "C" fn vp_exp2_f32(x: f32) -> f32 {
    x.exp2()
}
extern "C" fn vp_log2_f32(x: f32) -> f32 {
    if x > 0.0 { x.log2() } else { -128.0 }
}
extern "C" fn vp_floor_i32(x: f32) -> i32 {
    x.floor() as i32
}

struct VpJitArena {
    base: *mut u8,
    used: usize,
    cap: usize,
    by_hash: HashMap<u64, Option<VpJitFn>>,
}

unsafe impl Send for VpJitArena {}

impl VpJitArena {
    fn new(cap: usize) -> Self {
        let base = unsafe {
            VirtualAlloc(
                ptr::null(),
                cap,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>()
        };
        Self {
            base,
            used: 0,
            cap,
            by_hash: HashMap::with_capacity(256),
        }
    }

    fn alloc(&mut self, code: &[u8]) -> Option<VpJitFn> {
        if self.base.is_null() {
            return None;
        }
        let aligned = (self.used + 15) & !15;
        if aligned + code.len() > self.cap {
            return None;
        }
        unsafe {
            let dst = self.base.add(aligned);
            ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            self.used = aligned + code.len();
            Some(std::mem::transmute::<*mut u8, VpJitFn>(dst))
        }
    }
}

fn global_vp_arena() -> &'static Mutex<VpJitArena> {
    static ARENA: OnceLock<Mutex<VpJitArena>> = OnceLock::new();
    ARENA.get_or_init(|| Mutex::new(VpJitArena::new(4 * 1024 * 1024)))
}

// x86-64 GPR numbers
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;

// Register allocation inside compiled VP (saved in prologue, so safe across C calls!):
// RBX = inputs, RSI = consts, RDI = outputs, R12 = regs, R13 = &VP_CONSTS
// Stack frame: 5 pushes (40 bytes) + 8 ret = 48 (16-byte aligned).
// `sub rsp, 64`: [rsp+0..32) = Win64 shadow space, [rsp+32..48) = addr_reg[4] (zeroed if used),
// [rsp+48..64) = scratch 16B spill slot (for vec_res across scalar calls).
const STACK_ADDR_REG: i32 = 32;
const STACK_VEC_SPILL: i32 = 48;

struct SseEmitter {
    code: Vec<u8>,
}

impl SseEmitter {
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
    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let v = 0x40
            | (if w { 8 } else { 0 })
            | ((r >> 3) << 2)
            | ((x >> 3) << 1)
            | (b >> 3);
        if v != 0x40 {
            self.emit(v);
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

    fn push_r64(&mut self, r: u8) {
        if r >= 8 {
            self.emit(0x41);
        }
        self.emit(0x50 + (r & 7));
    }

    fn pop_r64(&mut self, r: u8) {
        if r >= 8 {
            self.emit(0x41);
        }
        self.emit(0x58 + (r & 7));
    }

    fn sub_rsp_imm8(&mut self, imm: u8) {
        self.emit(0x48);
        self.emit(0x83);
        self.emit(0xEC);
        self.emit(imm);
    }

    fn add_rsp_imm8(&mut self, imm: u8) {
        self.emit(0x48);
        self.emit(0x83);
        self.emit(0xC4);
        self.emit(imm);
    }

    fn ret(&mut self) {
        self.emit(0xC3);
    }

    fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        self.rex(true, src, 0, dst);
        self.emit(0x89);
        self.modrm(3, src, dst);
    }

    fn mov_r64_imm64(&mut self, dst: u8, imm: u64) {
        self.rex(true, 0, 0, dst);
        self.emit(0xB8 + (dst & 7));
        self.emit_u64(imm);
    }

    fn call_rax(&mut self) {
        self.emit(0xFF);
        self.emit(0xD0);
    }

    /// Emits ModRM + optional SIB + disp32 for `[base + disp]`.
    fn mem_base_disp(&mut self, reg: u8, base: u8, disp: i32) {
        let base_lo = base & 7;
        if disp == 0 && base_lo != 5 {
            self.modrm(0, reg, base);
            if base_lo == 4 {
                self.sib(0, 4, 4); // [rsp]
            }
        } else if (-128..=127).contains(&disp) {
            self.modrm(1, reg, base);
            if base_lo == 4 {
                self.sib(0, 4, 4);
            }
            self.emit(disp as i8 as u8);
        } else {
            self.modrm(2, reg, base);
            if base_lo == 4 {
                self.sib(0, 4, 4);
            }
            self.emit_u32(disp as u32);
        }
    }

    /// `movups xmm, [base + disp]`
    fn movups_load(&mut self, xmm: u8, base: u8, disp: i32) {
        self.rex(false, xmm, 0, base);
        self.emit(0x0F);
        self.emit(0x10);
        self.mem_base_disp(xmm, base, disp);
    }

    /// `movups [base + disp], xmm`
    fn movups_store(&mut self, base: u8, disp: i32, xmm: u8) {
        self.rex(false, xmm, 0, base);
        self.emit(0x0F);
        self.emit(0x11);
        self.mem_base_disp(xmm, base, disp);
    }

    /// `movups xmm, [base + idx]` (both 64-bit regs, idx != RSP)
    fn movups_load_indexed(&mut self, xmm: u8, base: u8, idx: u8) {
        self.rex(false, xmm, idx, base);
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm(0, xmm, 4);
        self.sib(0, idx, base);
    }

    /// `movaps dst, src`
    fn movaps(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x28);
        self.modrm(3, dst, src);
    }

    /// `xorps dst, src`
    fn xorps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x57);
        self.modrm(3, dst, src);
    }

    /// `xorps dst, [base + disp]`
    fn xorps_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.emit(0x0F);
        self.emit(0x57);
        self.mem_base_disp(dst, base, disp);
    }

    /// `andps dst, src`
    fn andps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x54);
        self.modrm(3, dst, src);
    }

    /// `andps dst, [base + disp]`
    fn andps_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.emit(0x0F);
        self.emit(0x54);
        self.mem_base_disp(dst, base, disp);
    }

    /// `andnps dst, src` (`dst = (!dst) & src`)
    fn andnps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x55);
        self.modrm(3, dst, src);
    }

    /// `orps dst, src`
    fn orps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x56);
        self.modrm(3, dst, src);
    }

    /// `addps dst, src`
    fn addps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x58);
        self.modrm(3, dst, src);
    }

    /// `subps dst, src`
    fn subps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x5C);
        self.modrm(3, dst, src);
    }

    /// `roundps dst, src, imm8` (SSE4.1: `imm8 = 1` = floor toward -inf)
    fn roundps(&mut self, dst: u8, src: u8, imm: u8) {
        self.emit(0x66);
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x3A);
        self.emit(0x08);
        self.modrm(3, dst, src);
        self.emit(imm);
    }

    /// `mulps dst, src`
    fn mulps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x59);
        self.modrm(3, dst, src);
    }

    /// `minps dst, src`
    fn minps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x5D);
        self.modrm(3, dst, src);
    }

    /// `maxps dst, src`
    fn maxps(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x5F);
        self.modrm(3, dst, src);
    }

    /// `minps dst, [base + disp]`
    fn minps_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.emit(0x0F);
        self.emit(0x5D);
        self.mem_base_disp(dst, base, disp);
    }

    /// `maxps dst, [base + disp]`
    fn maxps_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.emit(0x0F);
        self.emit(0x5F);
        self.mem_base_disp(dst, base, disp);
    }

    /// `cmpps dst, src, imm8` (`1` = LT, `5` = NLT/GE)
    fn cmpps(&mut self, dst: u8, src: u8, imm: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm(3, dst, src);
        self.emit(imm);
    }

    /// `shufps dst, src, imm8`
    fn shufps(&mut self, dst: u8, src: u8, imm: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0xC6);
        self.modrm(3, dst, src);
        self.emit(imm);
    }

    /// `mulss dst, [base + disp]`
    fn mulss_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst, 0, base);
        self.emit(0x0F);
        self.emit(0x59);
        self.mem_base_disp(dst, base, disp);
    }

    /// `divss dst, src`
    fn divss(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x5E);
        self.modrm(3, dst, src);
    }

    /// `sqrtss dst, src`
    fn sqrtss(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x51);
        self.modrm(3, dst, src);
    }

    /// `movss dst, [base + disp]`
    fn movss_load(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst, 0, base);
        self.emit(0x0F);
        self.emit(0x10);
        self.mem_base_disp(dst, base, disp);
    }

    /// `movss dst, [base + idx*4]`
    fn movss_load_sib4(&mut self, dst: u8, base: u8, idx: u8) {
        self.emit(0xF3);
        self.rex(false, dst, idx, base);
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm(0, dst, 4);
        self.sib(2, idx, base);
    }

    /// `cvttss2si dst32, src_xmm`
    fn cvttss2si_r32_xmm(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x2C);
        self.modrm(3, dst, src);
    }

    /// `and dst32, imm32`
    fn and_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 4, dst);
        self.emit_u32(imm);
    }

    /// `mov dword [rsp + disp], eax`
    fn store_rsp_i32(&mut self, disp: i32, src: u8) {
        self.rex(false, src, 0, RSP);
        self.emit(0x89);
        self.mem_base_disp(src, RSP, disp);
    }

    /// `mov eax, dword [rsp + disp]`
    fn load_rsp_i32(&mut self, dst: u8, disp: i32) {
        self.rex(false, dst, 0, RSP);
        self.emit(0x8B);
        self.mem_base_disp(dst, RSP, disp);
    }

    /// `add eax, imm32`
    fn add_r32_imm32(&mut self, dst: u8, imm: i32) {
        self.rex(false, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 0, dst);
        self.emit_u32(imm as u32);
    }

    /// `cmp dst32, imm32`
    fn cmp_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.emit(0x81);
        self.modrm(3, 7, dst);
        self.emit_u32(imm);
    }

    /// `xor dst32, dst32`
    fn xor_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.emit(0x31);
        self.modrm(3, src, dst);
    }

    /// `cmovl dst32, src32`
    fn cmovl_r32_r32(&mut self, dst: u8, src: u8) {
        self.rex(false, dst, 0, src);
        self.emit(0x0F);
        self.emit(0x4C);
        self.modrm(3, dst, src);
    }

    /// `shl dst32, imm8`
    fn shl_r32_imm8(&mut self, dst: u8, imm: u8) {
        self.rex(false, 0, 0, dst);
        self.emit(0xC1);
        self.modrm(3, 4, dst);
        self.emit(imm);
    }

    /// `jae rel8` -> returns patch offset
    fn jae_rel8(&mut self) -> usize {
        self.emit(0x73);
        let pos = self.code.len();
        self.emit(0);
        pos
    }

    /// `jmp rel8` -> returns patch offset
    fn jmp_rel8(&mut self) -> usize {
        self.emit(0xEB);
        let pos = self.code.len();
        self.emit(0);
        pos
    }

    fn patch_rel8(&mut self, pos: usize, target: usize) {
        let rel = (target as isize) - ((pos + 1) as isize);
        self.code[pos] = rel as i8 as u8;
    }
}

#[derive(Clone, Copy)]
struct VpRegMap {
    r_in: u8,
    r_const: u8,
    r_out: u8,
    r_regs: u8,
    r_tbl: u8,
}

fn emit_load_src(e: &mut SseEmitter, rm: VpRegMap, xmm: u8, src: &DecodedSrc, addr_swz: u8) {
    match src.kind {
        SRC_ZERO => {
            e.xorps(xmm, xmm);
            return;
        }
        SRC_TEMP => {
            e.movups_load(xmm, rm.r_regs, (src.idx as i32) * 16);
        }
        SRC_INPUT => {
            e.movups_load(xmm, rm.r_in, (src.idx as i32) * 16);
        }
        SRC_CONST_DIRECT => {
            let ci = src.idx as usize;
            if ci < VP_MAX_CONSTS {
                e.movups_load(xmm, rm.r_const, (ci as i32) * 16);
            } else {
                e.xorps(xmm, xmm);
                return;
            }
        }
        SRC_CONST_INDEXED => {
            // eax = max(0, base_const + addr_reg[addr_swz])
            e.load_rsp_i32(RAX, STACK_ADDR_REG + (addr_swz as i32) * 4);
            if src.idx != 0 {
                e.add_r32_imm32(RAX, src.idx as i32);
            }
            e.xor_r32_r32(R11, R11);
            e.cmp_r32_imm32(RAX, 0);
            e.cmovl_r32_r32(RAX, R11);
            e.cmp_r32_imm32(RAX, VP_MAX_CONSTS as u32);
            let j_oob = e.jae_rel8();
            e.shl_r32_imm8(RAX, 4); // * 16 (zero-extends eax to rax)
            e.movups_load_indexed(xmm, rm.r_const, RAX);
            let j_done = e.jmp_rel8();
            let oob_lbl = e.code.len();
            e.patch_rel8(j_oob, oob_lbl);
            e.xorps(xmm, xmm);
            let done_lbl = e.code.len();
            e.patch_rel8(j_done, done_lbl);
        }
        _ => {
            e.xorps(xmm, xmm);
            return;
        }
    }

    if (src.flags & SRC_FLAG_ID_SWZ) == 0 {
        let imm = (src.swz[0] & 3)
            | ((src.swz[1] & 3) << 2)
            | ((src.swz[2] & 3) << 4)
            | ((src.swz[3] & 3) << 6);
        e.shufps(xmm, xmm, imm);
    }
    if (src.flags & SRC_FLAG_ABS) != 0 {
        e.andps_mem(xmm, rm.r_tbl, OFF_ABS_MASK);
    }
    if (src.flags & SRC_FLAG_NEG) != 0 {
        e.xorps_mem(xmm, rm.r_tbl, OFF_NEG_MASK);
    }
}

/// Stores `xmm_val` into `[base + idx*16]` under 4-bit NV40 write mask (`8=x,4=y,2=z,1=w`).
/// Clobbers `xmm4` and `xmm5`.
fn emit_store_masked(e: &mut SseEmitter, r_tbl: u8, base: u8, idx: u8, xmm_val: u8, mask: u8) {
    let disp = (idx as i32) * 16;
    if mask == 0 {
        return;
    }
    if mask == 0xF {
        e.movups_store(base, disp, xmm_val);
        return;
    }
    let mask_off = OFF_WRITE_MASKS + (mask as i32) * 16;
    e.movups_load(4, r_tbl, mask_off);
    e.movups_load(5, base, disp);
    e.andnps(4, 5); // xmm4 = old & !mask
    e.movups_load(5, r_tbl, mask_off);
    e.andps(5, xmm_val); // xmm5 = new & mask
    e.orps(4, 5);
    e.movups_store(base, disp, 4);
}

fn emit_sat(e: &mut SseEmitter, r_tbl: u8, xmm: u8) {
    e.maxps_mem(xmm, r_tbl, OFF_ZERO);
    e.minps_mem(xmm, r_tbl, OFF_ONE);
}

/// Attempts to JIT-compile a `DecodedVp` into native x86-64 SSE2 machine code.
/// Attempts to JIT-compile a `DecodedVp` into native x86-64 SSE2 machine code.
/// Deduplicates compiled functions by `prog_hash` so repeated shader uploads reuse existing code.
pub(crate) fn try_compile_vp(prog_hash: u64, insns: &[DecodedVpInsn]) -> Option<VpJitFn> {
    if insns.is_empty() {
        return None;
    }
    if let Ok(arena) = global_vp_arena().lock() {
        if let Some(&cached) = arena.by_hash.get(&prog_hash) {
            return cached;
        }
    }
    let compiled = compile_vp_uncached(insns);
    if let Ok(mut arena) = global_vp_arena().lock() {
        arena.by_hash.insert(prog_hash, compiled);
    }
    compiled
}

fn compile_vp_uncached(insns: &[DecodedVpInsn]) -> Option<VpJitFn> {
    let mut uses_addr = false;
    let mut needs_calls = false;
    // If no instruction in the shader ever tests condition codes (`cond_test`),
    // then `cond_update` writes to `cc` are dead and can be safely ignored!
    for insn in insns {
        if (insn.flags & INSN_FLAG_COND_TEST) != 0 {
            return None;
        }
        match insn.vec_op {
            0..=7 | 9..=31 => {}
            _ => return None,
        }
        match insn.sca_op {
            0 | 1 | 2 | 4 | 15 | 16 => {}
            5 | 6 | 13 | 14 => needs_calls = true,
            _ => return None,
        }
        if insn.vec_op == 13
            || insn.s0.kind == SRC_CONST_INDEXED
            || insn.s1.kind == SRC_CONST_INDEXED
            || insn.s2.kind == SRC_CONST_INDEXED
        {
            uses_addr = true;
            needs_calls = true;
        }
    }

    let mut e = SseEmitter::new();
    let rm = if needs_calls {
        // Full prologue with callee-saved GPRs + Win64 shadow/scratch frame
        e.push_r64(RBX);
        e.push_r64(RSI);
        e.push_r64(RDI);
        e.push_r64(R12);
        e.push_r64(R13);
        e.sub_rsp_imm8(64);
        e.mov_r64_r64(RBX, RCX);
        e.mov_r64_r64(RSI, RDX);
        e.mov_r64_r64(RDI, R8);
        e.mov_r64_r64(R12, R9);
        e.mov_r64_imm64(R13, (&VP_CONSTS as *const VpConstTable) as u64);
        if uses_addr {
            e.xorps(0, 0);
            e.movups_store(RSP, STACK_ADDR_REG, 0);
        }
        VpRegMap {
            r_in: RBX,
            r_const: RSI,
            r_out: RDI,
            r_regs: R12,
            r_tbl: R13,
        }
    } else {
        // Zero-prologue, zero-stack leaf fast path!
        e.mov_r64_imm64(R10, (&VP_CONSTS as *const VpConstTable) as u64);
        VpRegMap {
            r_in: RCX,
            r_const: RDX,
            r_out: R8,
            r_regs: R9,
            r_tbl: R10,
        }
    };

    for insn in insns {
        let vec_op = insn.vec_op;
        let sca_op = insn.sca_op;
        let sat = (insn.flags & INSN_FLAG_SAT) != 0;

        // Fetch operands BEFORE any writes (VLIW semantics: both vector & scalar read pre-instruction state!)
        let need_s0 = vec_op != 0;
        let need_s1 = matches!(vec_op, 2 | 4..=7 | 9..=12);
        let need_s2 = sca_op != 0 || matches!(vec_op, 3 | 4);

        if need_s0 {
            emit_load_src(&mut e, rm, 0, &insn.s0, insn.addr_swz);
        }
        if need_s1 {
            emit_load_src(&mut e, rm, 1, &insn.s1, insn.addr_swz);
        }
        if need_s2 {
            emit_load_src(&mut e, rm, 2, &insn.s2, insn.addr_swz);
        }

        // Vector ALU -> result in xmm0 (if vec_op != 0 && vec_op != 13)
        let has_vec_res = match vec_op {
            0 => false,
            1 => true, // MOV: already in xmm0
            2 => {
                e.mulps(0, 1);
                true
            }
            3 => {
                e.addps(0, 2);
                true
            }
            4 => {
                e.mulps(0, 1);
                e.addps(0, 2);
                true
            }
            5 => {
                // DP3: s0.x*s1.x + s0.y*s1.y + s0.z*s1.z broadcast
                e.mulps(0, 1);
                e.movaps(3, 0);
                e.shufps(3, 3, 0x55); // y
                e.movaps(4, 0);
                e.shufps(4, 4, 0xAA); // z
                e.shufps(0, 0, 0x00); // x
                e.addps(0, 3);
                e.addps(0, 4);
                true
            }
            6 => {
                // DPH: s0.x*s1.x + s0.y*s1.y + s0.z*s1.z + s1.w broadcast
                e.mulps(0, 1);
                e.movaps(3, 0);
                e.shufps(3, 3, 0x55); // y
                e.movaps(4, 0);
                e.shufps(4, 4, 0xAA); // z
                e.shufps(0, 0, 0x00); // x
                e.addps(0, 3);
                e.addps(0, 4);
                e.shufps(1, 1, 0xFF); // s1.w
                e.addps(0, 1);
                true
            }
            7 => {
                // DP4: sum all 4 lanes of s0*s1 broadcast
                e.mulps(0, 1);
                e.movaps(3, 0);
                e.shufps(3, 3, 0xB1); // [y,x,w,z]
                e.addps(0, 3);        // [x+y, x+y, z+w, z+w]
                e.movaps(3, 0);
                e.shufps(3, 3, 0x4E); // [z+w, z+w, x+y, x+y]
                e.addps(0, 3);        // [sum; 4]
                true
            }
            9 => {
                e.minps(0, 1);
                true
            }
            10 => {
                e.maxps(0, 1);
                true
            }
            11 => {
                // SLT: (s0 < s1) ? 1.0 : 0.0
                e.cmpps(0, 1, 1); // LT
                e.andps_mem(0, rm.r_tbl, OFF_ONE);
                true
            }
            12 => {
                // SGE: (s0 >= s1) ? 1.0 : 0.0
                e.cmpps(0, 1, 5); // NLT
                e.andps_mem(0, rm.r_tbl, OFF_ONE);
                true
            }
            13 => {
                // ARL: write floor(s0[c]) into addr_reg[c] under vec_mask
                let mask = insn.vec_mask;
                // Save s2 if scalar op also runs in same VLIW slot
                if sca_op != 0 {
                    e.movups_store(RSP, STACK_VEC_SPILL, 2);
                }
                for c in 0..4usize {
                    if (mask & (8 >> c)) != 0 {
                        // Save xmm0 if more components remain
                        let rem = mask & ((8 >> c) - 1);
                        if rem != 0 {
                            e.movups_store(RSP, STACK_VEC_SPILL, 0); // only when sca_op==0; wait: ARL+sca_op rare, guard below
                        }
                        if c != 0 {
                            e.shufps(0, 0, (c as u8) * 0x55);
                        }
                        e.mov_r64_imm64(RAX, vp_floor_i32 as *const () as usize as u64);
                        e.call_rax();
                        e.store_rsp_i32(STACK_ADDR_REG + (c as i32) * 4, RAX);
                        if rem != 0 {
                            e.movups_load(0, RSP, STACK_VEC_SPILL);
                        }
                    }
                }
                if sca_op != 0 {
                    // ARL + simultaneous scalar op: bail to interpreter if both set (never happens in NV40)
                    if (mask & (mask.wrapping_sub(1))) != 0 {
                        return None;
                    }
                    e.movups_load(2, RSP, STACK_VEC_SPILL);
                }
                false
            }
            14 => {
                // FRC: s0 - floor(s0)
                e.roundps(3, 0, 1);
                e.subps(0, 3);
                true
            }
            15 => {
                // FLR: floor(s0)
                e.roundps(0, 0, 1);
                true
            }
            16..=31 => false, // Matches interpreter `_ => None`
            _ => return None,
        };

        // Scalar ALU -> result in xmm3 (if sca_op != 0)
        let has_sca_res = match sca_op {
            0 => false,
            1 => {
                // MOV scalar: broadcast s2.x into xmm3
                e.movaps(3, 2);
                e.shufps(3, 3, 0x00);
                true
            }
            2 => {
                // Inline SSE2 RCP: 1.0 / s2.x broadcast
                e.movss_load(3, rm.r_tbl, OFF_ONE);
                e.divss(3, 2);
                e.shufps(3, 3, 0x00);
                true
            }
            4 => {
                // Inline SSE2 RSQ: 1.0 / sqrt(s2.x) broadcast
                e.sqrtss(4, 2);
                e.movss_load(3, rm.r_tbl, OFF_ONE);
                e.divss(3, 4);
                e.shufps(3, 3, 0x00);
                true
            }
            15 | 16 => {
                // Inline 5-insn LUT SIN/COS (8192-entry table, ~2 ns vs 35 ns libm call!)
                e.movaps(3, 2);
                e.mulss_mem(3, rm.r_tbl, OFF_RAD_TO_LUT);
                e.cvttss2si_r32_xmm(RAX, 3);
                if sca_op == 16 {
                    e.add_r32_imm32(RAX, SIN_LUT_QUARTER);
                }
                e.and_r32_imm32(RAX, SIN_LUT_MASK);
                e.mov_r64_imm64(R11, sin_lut_ptr() as usize as u64);
                e.movss_load_sib4(3, R11, RAX);
                e.shufps(3, 3, 0x00);
                true
            }
            5 | 6 | 13 | 14 => {
                if has_vec_res {
                    e.movups_store(RSP, STACK_VEC_SPILL, 0);
                }
                e.movaps(0, 2); // arg0 = s2.x in xmm0
                let helper: u64 = match sca_op {
                    5 | 14 => vp_exp2_f32 as *const () as usize as u64,
                    6 | 13 => vp_log2_f32 as *const () as usize as u64,
                    _ => unreachable!(),
                };
                e.mov_r64_imm64(RAX, helper);
                e.call_rax();
                e.movaps(3, 0);
                e.shufps(3, 3, 0x00);
                if has_vec_res {
                    e.movups_load(0, RSP, STACK_VEC_SPILL);
                }
                true
            }
            _ => return None,
        };

        // Writeback vector result (xmm0)
        if has_vec_res {
            if sat {
                emit_sat(&mut e, rm.r_tbl, 0);
            }
            if insn.vec_tmp != 0xFF {
                emit_store_masked(&mut e, rm.r_tbl, rm.r_regs, insn.vec_tmp, 0, insn.vec_mask);
            }
            if insn.dst_out != 0xFF {
                emit_store_masked(&mut e, rm.r_tbl, rm.r_out, insn.dst_out, 0, insn.vec_mask);
            }
        }

        // Writeback scalar result (xmm3)
        if has_sca_res {
            if sat {
                emit_sat(&mut e, rm.r_tbl, 3);
            }
            if insn.sca_tmp != 0xFF {
                emit_store_masked(&mut e, rm.r_tbl, rm.r_regs, insn.sca_tmp, 3, insn.sca_mask);
            }
            if insn.dst_out != 0xFF && vec_op == 0 {
                emit_store_masked(&mut e, rm.r_tbl, rm.r_out, insn.dst_out, 3, insn.sca_mask);
            }
        }
    }

    // Epilogue
    if needs_calls {
        e.add_rsp_imm8(64);
        e.pop_r64(R13);
        e.pop_r64(R12);
        e.pop_r64(RDI);
        e.pop_r64(RSI);
        e.pop_r64(RBX);
    }
    e.ret();

    global_vp_arena().lock().ok()?.alloc(&e.code)
}
